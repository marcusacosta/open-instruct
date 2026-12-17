"""CPU-testable control and accounting for the proposed SLCO training pilot."""

import json
import math
import signal
import time
import zipfile
from dataclasses import asdict, dataclass
from time import perf_counter_ns

import torch
from scripts.research.slco_cpu_preflight import archived_transition, informational_redundancy_stop
from scripts.research.slco_shadow_collect import COLLECTION_SEEDS, RESERVED_SEEDS

from open_instruct import cdpo_stage1
from open_instruct import knowledge_work_v3 as kw


@dataclass(frozen=True)
class Exposure:
    task_seed: int
    sampling_seed: int


def exposure_at(tasks: tuple[int, ...], paired_seed: int, index: int) -> Exposure:
    return Exposure(tasks[index % len(tasks)], paired_seed * 1_000_000 + index)


class RolloutController:
    """Consumes completed public transitions incrementally, before the next action."""

    def __init__(self, active: bool):
        self.active = active
        self.history = []
        self.first_stop = None
        self.controller_ns = 0

    def after_turn(self, turn, *, done: bool) -> bool:
        started = perf_counter_ns()
        try:
            self.history.append(archived_transition(turn))
            if self.first_stop is not None or done:
                return False
            count = len(self.history)
            if informational_redundancy_stop(tuple(self.history), count):
                self.first_stop = count
                return self.active
            return False
        finally:
            self.controller_ns += perf_counter_ns() - started


def outcome_backward(model, turns, reward, baseline):
    """Use the existing outcome-only learner for full or stopped trajectories."""
    return cdpo_stage1._backward_trajectory(
        model, turns, [reward] * len(turns), baseline, kw.TEMPERATURE
    )


@dataclass(frozen=True)
class ComputeLedger:
    # All times include blocking work on the allocated training worker.
    next_exposure: int = 0
    elapsed_ns: int = 0

    def admits(self, budget_ns: int, reserved_exposure_ns: int) -> bool:
        if reserved_exposure_ns <= 0:
            raise ValueError("An exposure reservation must be positive")
        return self.elapsed_ns + reserved_exposure_ns <= budget_ns

    def completed(self, exposure_ns: int, checkpoint_ns: int) -> "ComputeLedger":
        if exposure_ns < 0 or checkpoint_ns < 0 or exposure_ns + checkpoint_ns == 0:
            raise ValueError("Expected positive measured elapsed time")
        return ComputeLedger(self.next_exposure + 1, self.elapsed_ns + exposure_ns + checkpoint_ns)


def matched(left: ComputeLedger, right: ComputeLedger, budget_ns: int, tolerance_ns: int) -> bool:
    return (
        budget_ns - tolerance_ns <= left.elapsed_ns <= budget_ns
        and budget_ns - tolerance_ns <= right.elapsed_ns <= budget_ns
        and abs(left.elapsed_ns - right.elapsed_ns) <= tolerance_ns
    )


TRAIN = tuple(range(87_000, 87_032))
HELDOUT = tuple(range(87_100, 87_132))
PAIRED_SEED = 42
TRAIN_NS = 600_000_000_000
TOLERANCE_NS = 30_000_000_000
REMOTE_SECONDS = 3600
WORKER_SECONDS = 3450
RATE = kw.MODAL_L4_USD_PER_SECOND + 4 * kw.MODAL_CPU_USD_PER_CORE_SECOND + 16 * kw.MODAL_MEMORY_USD_PER_GIB_SECOND
SPEND_LIMIT = 2.0


def preflight(discovery_path):
    """Validate the frozen configuration without loading weights or running inference."""
    kw.verify_protocol()
    discovery = [json.loads(line)["episode"] for line in discovery_path.read_text().splitlines() if line.strip()]
    if len(discovery) != 16:
        raise ValueError("Expected the original 16 discovery records")
    reserved = set(RESERVED_SEEDS) | set(COLLECTION_SEEDS) | set(cdpo_stage1.TRAINING_SEEDS) | set(cdpo_stage1.HELDOUT_SEEDS)
    manifest = kw.PROTOCOL_PATH.parent / "cdpo_v3_llm_manifest.json"
    # Research manifests carry additional cohort declarations beyond the native defaults.
    def declared_seeds(node):
        if isinstance(node, dict):
            for key, value in node.items():
                if "seed" in key and isinstance(value, list) and all(type(x) is int for x in value):
                    yield from value
                yield from declared_seeds(value)
        elif isinstance(node, list):
            for value in node:
                yield from declared_seeds(value)

    for path in sorted(kw.PROTOCOL_PATH.parent.glob("knowledge_work*.json")) + [manifest]:
        reserved.update(declared_seeds(json.loads(path.read_text())))
    reserved.update(e["task_seed"] for e in discovery)
    excluded = {kw.dataset_fingerprint(kw.make_task(s)) for s in reserved}
    excluded.update(e["dataset_sha256"] for e in discovery)
    seeds = TRAIN + HELDOUT
    hashes = [kw.dataset_fingerprint(kw.make_task(s)) for s in seeds]
    if len(set(seeds)) != 64 or len(set(hashes)) != 64 or set(seeds) & reserved or set(hashes) & excluded:
        raise ValueError("Pilot cohorts overlap or contain duplicate tasks")
    if (kw.MAX_TURNS, kw.MAX_ACTION_TOKENS, kw.MAX_CONTEXT_TOKENS, kw.TEMPERATURE) != (6, 48, 2048, 0.7):
        raise ValueError("Native KWA configuration changed")
    if REMOTE_SECONDS * RATE >= SPEND_LIMIT:
        raise ValueError("Configured container cap exceeds spend ceiling")
    return dict(training=list(TRAIN), heldout=list(HELDOUT), fingerprints=hashes,
                revision=kw.MODEL_REVISION, protocol=kw.PROTOCOL_SHA256,
                paired_seed=PAIRED_SEED, optimizer=json.loads(json.dumps(kw.ADAMW_CONFIG)),
                container_cap_usd=REMOTE_SECONDS * RATE)


def read_checkpoint(root, *, required=False):
    pointer = root / "latest.json"
    if not required and not pointer.exists():
        return ComputeLedger(), None
    meta = json.loads(pointer.read_text())
    index, elapsed = meta["next_exposure"], meta["elapsed_ns"]
    if (type(index) is not int or index <= 0 or type(elapsed) is not int or not 0 < elapsed < TRAIN_NS
            or meta["file"] != f"state-{index % 2}.pt"):
        raise ValueError(f"Invalid checkpoint pointer: {pointer}")
    path = root / meta["file"]
    if required:
        with zipfile.ZipFile(path) as archive:
            if archive.testzip() is not None:
                raise ValueError(f"Checkpoint checksum failed: {path}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["next_exposure"] != index:
        raise ValueError("Incompatible SLCO checkpoint")
    ledger = ComputeLedger(index, elapsed)
    if len(state["records"]) != ledger.next_exposure or sum(r["correct"] for r in state["records"]) != state["prior_correct"]:
        raise ValueError("Inconsistent checkpoint baseline or exposure index")
    return ledger, state


def exposure_reservation(records):
    return max(20_000_000_000, max((row["elapsed_ns"] for row in records), default=0))


def read_evaluation(path):
    outcomes = json.loads(path.read_text())
    if set(outcomes) != {str(seed) for seed in HELDOUT} or any(
        type(value) is not int or value not in (0, 1) for value in outcomes.values()
    ):
        raise ValueError(f"Invalid saved evaluation: {path}")
    return outcomes


def resume_plan(root, manifest, *, prior_cost_upper_usd, reference_eval_seconds):
    """Read the interrupted run without changing any artifacts or acquiring a GPU."""
    status = json.loads((root / "status.json").read_text())
    if (status.get("complete") is not False or status.get("status") != "interrupted"
            or (root / "report.json").exists() or (root / "resume-attempt.json").exists()):
        raise ValueError("Expected an interrupted run with no report or prior resume attempt")
    if json.loads((root / "manifest.json").read_text()) != manifest:
        raise ValueError("Resume manifest differs from the saved manifest")
    read_evaluation(root / "eval-initial.json")
    arms, blockers = {}, []
    initial_hashes = set()
    adapter_layouts = []
    for arm in ("standard", "slco"):
        ledger, state = read_checkpoint(root / arm, required=True)
        signature = state["signature"]
        if signature["arm"] != arm or signature["manifest"] != manifest:
            raise ValueError(f"{arm}: checkpoint signature does not match the saved run")
        initial_hashes.add(signature["initial_hash"])
        records = state["records"]
        for index, row in enumerate(records):
            expected = exposure_at(tuple(manifest["training"]), manifest["paired_seed"], index)
            if (
                (row["task_seed"], row["sampling_seed"]) != (expected.task_seed, expected.sampling_seed)
                or type(row["correct"]) is not int or row["correct"] not in (0, 1)
                or type(row["elapsed_ns"]) is not int or row["elapsed_ns"] <= 0
            ):
                raise ValueError(f"{arm}: invalid record at exposure {index}")
        if sum(row["elapsed_ns"] for row in records) > ledger.elapsed_ns:
            raise ValueError(f"{arm}: checkpoint timing is inconsistent")
        adapter = state["adapter"]
        optimizer = state["optimizer"]
        ids = [i for group in optimizer["param_groups"] for i in group["params"]]
        if not adapter or len(ids) != len(adapter) or len(set(ids)) != len(ids) or set(ids) != set(optimizer["state"]):
            raise ValueError(f"{arm}: mismatched adapter and optimizer state")
        if any(not torch.isfinite(tensor).all() for tensor in adapter.values()):
            raise ValueError(f"{arm}: nonfinite adapter state")
        moments = []
        for slot in optimizer["state"].values():
            avg, avg_sq = slot["exp_avg"], slot["exp_avg_sq"]
            if (slot["step"].item() != ledger.next_exposure or avg.shape != avg_sq.shape
                    or not torch.isfinite(avg).all() or not torch.isfinite(avg_sq).all()):
                raise ValueError(f"{arm}: invalid AdamW state")
            moments.append(tuple(avg.shape))
        if sorted(moments) != sorted(tuple(tensor.shape) for tensor in adapter.values()):
            raise ValueError(f"{arm}: optimizer moment shapes do not match adapter")
        adapter_layouts.append({name: (tensor.shape, tensor.dtype) for name, tensor in adapter.items()})
        reservation = exposure_reservation(records)
        remaining = TRAIN_NS - ledger.elapsed_ns
        deficit = max(0, remaining - TOLERANCE_NS)
        arms[arm] = dict(**asdict(ledger), remaining_ns=remaining,
                         to_matching_floor_ns=deficit, next_reservation_ns=reservation)
        if deficit and not ledger.admits(TRAIN_NS, reservation):
            blockers.append(f"{arm}: {remaining / 1e9:.3f}s remaining, next exposure requires "
                            f"{reservation / 1e9:.3f}s, and {deficit / 1e9:.3f}s is needed to match")
    if len(initial_hashes) != 1 or adapter_layouts[0] != adapter_layouts[1]:
        raise ValueError("Resume checkpoints disagree on the initial adapter or tensor layout")
    if not math.isfinite(reference_eval_seconds) or reference_eval_seconds <= 0:
        raise ValueError("Provide a positive measured duration for one full held-out evaluation")
    # Reserve cold startup and up to two comparable evaluations with 25% headroom.
    estimated_seconds = sum(arm["remaining_ns"] for arm in arms.values()) / 1e9 + 120 + 2.5 * reference_eval_seconds
    if estimated_seconds > WORKER_SECONDS:
        blockers.append(f"Estimated remaining work takes {estimated_seconds:.1f}s "
                        f"against a {WORKER_SECONDS}s worker deadline")
    if not 0 <= prior_cost_upper_usd < SPEND_LIMIT - REMOTE_SECONDS * RATE:
        blockers.append("Prior spend plus the full resumed container bound exceeds the run budget")
    return dict(arms=arms, estimated_seconds=estimated_seconds, blockers=blockers,
                projected_cost_ceiling_usd=prior_cost_upper_usd + REMOTE_SECONDS * RATE)


def restore_checkpoint(root, signature, model, optimizer, *, required=False):
    ledger, state = read_checkpoint(root, required=required)
    if state is None:
        return ledger, 0, []
    if state["signature"] != signature:
        raise ValueError("Incompatible SLCO checkpoint")
    kw._load_adapter_state(model, state["adapter"])
    optimizer.load_state_dict(state["optimizer"])
    return ledger, state["prior_correct"], state["records"]


def save_checkpoint(root, signature, model, optimizer, ledger, prior_correct, records, started_ns):
    """Publish an adapter/optimizer snapshot with its measured compute in an atomic pointer."""
    root.mkdir(parents=True, exist_ok=True)
    index = ledger.next_exposure + 1
    name = f"state-{index % 2}.pt"
    tmp = root / (name + ".tmp")
    torch.save(dict(signature=signature, adapter=kw._adapter_state(model),
                    optimizer=optimizer.state_dict(), next_exposure=index,
                    prior_correct=prior_correct, records=records), tmp)
    tmp.replace(root / name)
    elapsed = perf_counter_ns() - started_ns
    updated = ledger.completed(elapsed, 0)
    if updated.elapsed_ns >= TRAIN_NS:
        raise ArmDeadline
    kw.atomic_write_json(root / "latest.json", dict(file=name, **asdict(updated)))
    return updated


class ArmDeadline(Exception):
    pass


def require_cuda():
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("SLCO training requires exactly one visible CUDA device")
    device = torch.device("cuda:0")
    name = torch.cuda.get_device_name(device)
    if not name.endswith(" L4"):
        raise RuntimeError(f"Expected an NVIDIA L4, got {name}")
    torch.empty(1, device=device)
    torch.cuda.synchronize(device)
    print(json.dumps({"device": str(device), "device_name": name}), flush=True)
    return device


def load_pilot_policy():
    device = require_cuda()
    model, tokenizer = kw._load_policy(device)
    if any(p.device != device for p in model.parameters()):
        raise RuntimeError("Model and learner parameters must all reside on cuda:0")
    return model, tokenizer


def deadline_alarm(*_):
    raise ArmDeadline


def evaluate_policy(model, tokenizer, label, *, overall_deadline):
    results = {}
    for seed in HELDOUT:
        remaining = overall_deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Pilot wall budget exhausted")
        rollout_started = time.monotonic()
        print(json.dumps({"event": "eval_start", "phase": label, "seed": seed}), flush=True)
        previous = signal.signal(signal.SIGALRM, deadline_alarm)
        signal.setitimer(signal.ITIMER_REAL, min(90, remaining))
        try:
            episode = kw.rollout(model, tokenizer, kw.make_task(seed), seed=kw.attempt_seed(seed, 0))
        except ArmDeadline as exc:
            raise TimeoutError(f"Evaluation deadline exceeded: {label}, seed {seed}") from exc
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)
        results[str(seed)] = int(episode["reward"] == 10)
        print(json.dumps({"event": "eval_done", "phase": label, "seed": seed,
                          "elapsed_seconds": time.monotonic() - rollout_started}), flush=True)
    return results


def run_pilot(root, manifest, *, overall_deadline, resume=False, training_only=False, tolerance_ns=TOLERANCE_NS):
    """Run a paired experiment on one accelerator."""
    started = time.monotonic()
    model, tokenizer = load_pilot_policy()
    initial = kw._adapter_state(model)
    startup = time.monotonic() - started
    initial_hash = kw._adapter_fingerprint(initial)
    evaluations = {}
    training = {}
    eval_seconds = {}

    def evaluate(label):
        then = time.monotonic()
        results = evaluate_policy(model, tokenizer, label, overall_deadline=overall_deadline)
        eval_seconds[label] = time.monotonic() - then
        evaluations[label] = results
        prefix = "eval-resumed" if resume else "eval"
        kw.atomic_write_json(root / f"{prefix}-{label}.json", results)

    if resume:
        evaluations["initial"] = read_evaluation(root / "eval-initial.json")
    elif not training_only:
        evaluate("initial")
    for arm in ("standard", "slco"):
        arm_started = time.monotonic()
        kw._load_adapter_state(model, initial)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, **kw.ADAMW_CONFIG)
        arm_root = root / arm
        signature = dict(manifest=manifest, arm=arm, initial_hash=initial_hash)
        ledger, prior, records = restore_checkpoint(arm_root, signature, model, opt, required=resume)
        startup += time.monotonic() - arm_started
        initial_elapsed_ns = ledger.elapsed_ns
        initial_exposure = ledger.next_exposure
        training_started_ns = perf_counter_ns()
        # Same admission formula in both arms, using the longest completed exposure in that arm.
        reservation = exposure_reservation(records)
        expired = False
        discarded_ns = 0
        while ledger.admits(TRAIN_NS, reservation):
            before = perf_counter_ns()
            remaining = min((TRAIN_NS - ledger.elapsed_ns) / 1e9, overall_deadline - time.monotonic())
            if remaining <= 0:
                raise TimeoutError("Pilot wall budget exhausted")
            previous = signal.signal(signal.SIGALRM, deadline_alarm)
            signal.setitimer(signal.ITIMER_REAL, remaining)
            try:
                index = ledger.next_exposure
                item = exposure_at(TRAIN, PAIRED_SEED, index)
                controller = RolloutController(active=arm == "slco")
                timings = []
                last = perf_counter_ns()

                def after_turn(turn, *, done, timings=timings, controller=controller):
                    nonlocal last
                    now = perf_counter_ns()
                    timings.append(now - last)
                    stop = controller.after_turn(turn, done=done)
                    last = perf_counter_ns()
                    return stop

                episode = kw.rollout(model, tokenizer, kw.make_task(item.task_seed),
                                     seed=item.sampling_seed, profile_timing=True, after_turn=after_turn)
                verified_at = perf_counter_ns()
                kw._require_episode_parity(episode)
                correct = int(episode["reward"] == 10)
                if (arm == "slco" and controller.first_stop is not None
                        and (episode["reward"] != 0 or not episode["truncated"])):
                    raise RuntimeError("SLCO did not receive native unsubmitted failure")
                verify_ns = perf_counter_ns() - verified_at
                opt.zero_grad(set_to_none=True)
                _, forward, backward, _, _ = outcome_backward(
                    model, episode["turns"], correct, prior / index if index else 0.0
                )
                step_start = perf_counter_ns()
                norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
                if not torch.isfinite(norm):
                    raise RuntimeError("Nonfinite learner gradient")
                opt.step()
                torch.cuda.synchronize()
                stop = controller.first_stop
                suffix = episode["turns"][stop:] if stop is not None else []
                row = dict(task_seed=item.task_seed, sampling_seed=item.sampling_seed,
                           correct=correct, stop=stop, controller_ns=controller.controller_ns,
                           suffix_ns=sum(timings[stop:]) if stop is not None else 0,
                           suffix_tokens=sum(len(t["sample"]) for t in suffix),
                           tokens=sum(len(t["sample"]) for t in episode["turns"]),
                           verifier_ns=verify_ns, profiling=episode["profiling"],
                           learner_forward_seconds=forward, backward_seconds=backward,
                           optimizer_ns=perf_counter_ns() - step_start,
                           elapsed_ns=perf_counter_ns() - before)
                new_records = records + [row]
                old = ledger.elapsed_ns
                ledger = save_checkpoint(arm_root, signature, model, opt, ledger,
                                         prior + correct, new_records, before)
                reservation = max(reservation, ledger.elapsed_ns - old)
                records, prior = new_records, prior + correct
                if training_only:
                    print(json.dumps(dict(event="checkpoint_published", arm=arm, **asdict(ledger))), flush=True)
            except ArmDeadline:
                expired = True
                discarded_ns = perf_counter_ns() - before
                break
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
                signal.signal(signal.SIGALRM, previous)
        measured_training_ns = initial_elapsed_ns + perf_counter_ns() - training_started_ns
        if expired:
            # An interrupted update may have changed the in-memory adapter.
            ledger, prior, records = restore_checkpoint(arm_root, signature, model, opt, required=resume)
            if not records:
                kw._load_adapter_state(model, initial)
        training[arm] = dict(ledger=asdict(ledger), measured_training_ns=measured_training_ns,
                             exposures=len(records), successes=prior,
                             stops=sum(r["stop"] is not None for r in records),
                             observed_success_after_stop=sum(r["correct"] for r in records if r["stop"] is not None)
                             if arm == "standard" else None,
                             gross_suffix_ns=sum(r["suffix_ns"] for r in records) if arm == "standard" else None,
                             gross_suffix_tokens=sum(r["suffix_tokens"] for r in records) if arm == "standard" else None,
                             controller_ns=sum(r["controller_ns"] for r in records),
                             checkpoint_write_ns=ledger.elapsed_ns - sum(r["elapsed_ns"] for r in records),
                             deadline_interrupted=expired, discarded_exposure_ns=discarded_ns,
                             records=records)
        if resume and (expired or ledger.elapsed_ns < TRAIN_NS - TOLERANCE_NS):
            raise RuntimeError(f"{arm} could not reach the matching window within the original admission rule")
        saved_evaluation = root / f"eval-{arm}.json"
        if resume and ledger.next_exposure == initial_exposure and saved_evaluation.is_file():
            evaluations[arm] = read_evaluation(saved_evaluation)
        elif not training_only:
            evaluate(arm)
    ledgers = [ComputeLedger(training[a]["exposures"], training[a]["measured_training_ns"])
               for a in ("standard", "slco")]
    is_matched = matched(*ledgers, TRAIN_NS, tolerance_ns) and not any(
        v["deadline_interrupted"] for v in training.values()
    )
    if resume and not is_matched:
        raise RuntimeError("Resumed arms did not meet the measured compute matching window")
    return dict(status="exploratory", matched=is_matched, initial_adapter_sha256=initial_hash,
                train=training, paired_task_outcomes=evaluations,
                correct_counts={k: sum(v.values()) for k, v in evaluations.items()},
                startup_seconds=startup, evaluation_seconds=eval_seconds)
