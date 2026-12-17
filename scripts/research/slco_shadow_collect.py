"""Collect fixed-cohort KWA trajectories and score SLCO stops in shadow mode."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from scripts.research.slco_cpu_preflight import archived_transition, informational_redundancy_stop
from transformers import AutoModelForCausalLM, AutoTokenizer

from open_instruct import knowledge_work_v3 as kw

COLLECTION_SEEDS = tuple(range(60_000, 60_160))
RESERVED_SEEDS = (
    *kw.FEASIBILITY_TASK_SEEDS,
    *kw.TRAIN_TASK_SEEDS,
    *kw.DEVELOPMENT_TASK_SEEDS,
    *kw.EVAL_TASK_SEEDS,
    *(seed for cohort in kw.ARCHIVED_TASK_SEED_COHORTS.values() for seed in cohort),
)


def collect(output: Path, device: str, commit=None) -> None:
    if len(set(COLLECTION_SEEDS)) != 160:
        raise ValueError("Collection cohort must contain 160 unique seeds")
    reserved_fingerprints = {kw.dataset_fingerprint(kw.make_task(seed)) for seed in RESERVED_SEEDS}
    tasks = [kw.make_task(seed) for seed in COLLECTION_SEEDS]
    if any(kw.dataset_fingerprint(task) in reserved_fingerprints for task in tasks):
        raise ValueError("Collection tasks overlap a reserved cohort")
    model = AutoModelForCausalLM.from_pretrained(
        kw.MODEL_NAME, revision=kw.MODEL_REVISION, torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32
    ).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(kw.MODEL_NAME, revision=kw.MODEL_REVISION)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as stream:
        for index, task in enumerate(tasks):
            start = time.perf_counter()
            episode = kw.rollout(
                model, tokenizer, task, seed=60_202_612_17 + task.seed,
                max_turns=kw.MAX_TURNS, context_limit=kw.MAX_CONTEXT_TOKENS,
            )
            elapsed = time.perf_counter() - start
            turns = episode["turns"]
            evidence = tuple(archived_transition(turn) for turn in turns)
            stop = next((turn_no for turn_no in range(1, len(evidence) + 1)
                         if informational_redundancy_stop(evidence[:turn_no], turn_no)), None)
            generated = sum(len(turn["sample"]) for turn in turns)
            processed = sum(len(turn["prefix"]) + len(turn["sample"]) for turn in turns)
            suffix = sum(len(turn["sample"]) for turn in turns[stop:]) if stop is not None else 0
            record = {
                "task_seed": task.seed,
                "dataset_sha256": kw.dataset_fingerprint(task),
                "model": kw.MODEL_NAME,
                "model_revision": kw.MODEL_REVISION,
                "terminal_reward": episode["reward"],
                "generated_tokens": generated,
                "processed_tokens": processed,
                "rollout_seconds": elapsed,
                "turn_count": len(turns),
                "shadow_stop_after_turn": stop,
                "shadow_suffix_generated_tokens": suffix,
                "episode": episode,
            }
            stream.write(json.dumps(record, sort_keys=True) + "\n")
            stream.flush()
            print(json.dumps({k: record[k] for k in record if k != "episode"}, sort_keys=True), flush=True)
            if index % 10 == 9:
                if commit is not None:
                    commit()
                print(f"completed={index + 1}/160", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    collect(args.output, args.device)


if __name__ == "__main__":
    main()
