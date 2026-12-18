# Staged SLCO pilot

This is the KWA reference integration of the [standalone SLCO method](../algorithms/slco.md).

Use a new staged run ID. The interrupted legacy run remains under `/slco/training/slco-g1-paired-v2`. Staged runs use `/slco/staged/<run-id>` and leave the legacy artifacts intact.

The experiment compares outcome-only Standard G=1 against SLCO from the same pinned base model and initial adapter. Both arms use the same optimizer, exposure order, seed schedule, native outcome reward, and learner. Standard records shadow stops and continues. SLCO can stop only on the frozen informational-redundancy predicate, and a stopped rollout receives the native unsubmitted outcome. Regression termination is disabled. The 32 held-out tasks are disjoint from training, discovery, and the declared reserved cohorts. Evaluation uses the same seeds and ordinary unassisted inference for both adapters.

## Completed pilot

The completed `slco-g1-staged-v1` evaluation recorded **8/32 correct for SLCO** and **5/32 for Standard G=1**. Both arms answered five tasks correctly, SLCO alone answered three correctly, and both missed 24. Training used 561.281 measured seconds for SLCO and 552.423 for Standard, an 8.858-second gap. The arms completed 22 and 21 exposures, respectively. SLCO stopped four rollouts, and Standard recorded four shadow stop boundaries. Estimated total container compute was $0.774. The report did not include posted billing.

This is one paired pilot on one model, training seed, and held-out cohort. The three discordant tasks are too few to establish a general performance improvement. The comparison matches training time, so the arms can see different numbers of exposures. The evaluation used ordinary inference without the stopping controller. The [completed Modal evaluation](https://modal.com/apps/bettorca-llc/main/ap-wsKSuFNEIQqvZf6cHv4OJj) used the frozen run sources before this branch's standalone extraction and packaging edits.

## Cost and matching

At the repository rates, one L4 with four CPU cores and 16 GiB costs $0.00029392 per second. The previous L4 run took about four seconds from CUDA verification to its first evaluation rollout and spent 735–776 seconds on each full 32-task evaluation. The estimate reserves 25 seconds for each staged startup, including model load, and budgets 95 seconds total for the smoke worker. Training includes its checkpoint writes and is capped at 600 seconds per arm. Evaluation budgets 1,600 seconds for 64 rollouts and 35 seconds for startup, restore, and report writes.

| Gate | GPU time estimate | Hard container timeout | Estimated compute |
| --- | ---: | ---: | ---: |
| CPU | 0 s | 120 s for local tests, 180 s per remote preflight | $0 GPU |
| Smoke | 95 s | 200 s | $0.03 |
| Training | 1,225 s | 1,380 s | $0.36 |
| Evaluation | 1,635 s | 2,050 s | $0.48 |
| Total | 2,955 s | 3,630 s across the GPU containers | $0.87 |

Three remote CPU preflights at their timeouts add about $0.02 in estimated compute. With an additional $0.10 planning margin, the estimate is about $0.99. Full GPU timeouts would cost about $1.07 at these rates. Separate jobs and reloads fit the $1.34 planning allowance. Costs are estimates. Modal billing can include storage, transfer, and other charges. The launch commands impose wall-clock limits and leave the dollar figures as estimates.

Before smoke, the manifest fixes 600 seconds per arm and a 65-second tolerance. Each arm must finish in the 535–600-second window, and the arms must be within 65 seconds of each other. Both the published checkpoint ledger and measured loop time must meet those criteria. The tolerance allows room for a complete exposure at the observed durations without changing exposure admission after seeing outcomes. A deadline-interrupted exposure disqualifies training. The final report includes the actual gap through the two timing records, even when the gap is smaller than the tolerance.

## Commands

Run from the repository root. These commands use the repository virtual environment and the configured Modal workspace. Supply the original 16-record discovery archive out of tree with `SLCO_DISCOVERY_JSONL`. The archive used for the completed pilot had SHA-256 `cfdf7cdcf6cd700686ffee082f8b1c7b6e457c67ce83c2e4c56485e29c5009b6`. Model weights and stage artifacts live on the configured Modal volumes.

```bash
RUN_ID=slco-g1-staged-v2
export SLCO_DISCOVERY_JSONL=/absolute/path/to/original-discovery-trajectories.jsonl
.venv/bin/python -m scripts.modal.slco_training_pilot --stage cpu --run-id "$RUN_ID"
```

The offline CPU gate runs the focused tests, checks cohorts and native configuration, and prints the frozen manifest. The GPU commands rerun the local gate and perform a remote CPU-only artifact and hydration check before submission. GPU workers verify one visible NVIDIA L4 and CUDA allocation before loading local model weights. Each stage has a hard timeout and zero retries. Modal runs each submitted GPU call detached.

```bash
.venv/bin/python -m scripts.modal.slco_training_pilot --stage smoke --run-id "$RUN_ID"
```

Smoke runs one rollout per arm on the same training task and sampling seed with no optimizer step. Review startup, per-arm rollout time, parity, controller overhead, outcome, and cost in `smoke.json`. A smoke with no predicate firing can pass if the entire paired rollout matches. The focused CPU fixtures exercise the stop behavior directly.

```bash
.venv/bin/modal volume get knowledge-work-v3-poc "/slco/staged/$RUN_ID/smoke.json" -
.venv/bin/modal volume get knowledge-work-v3-poc "/slco/staged/$RUN_ID/smoke-status.json" -
```

After reviewing the smoke artifacts, copy `artifact_sha256` from its passed status into the separate training command. The worker verifies that digest and the frozen manifest before loading the GPU model. No stage submits the next stage.

```bash
.venv/bin/python -m scripts.modal.slco_training_pilot --stage train --run-id "$RUN_ID" \
  --reviewed-smoke-sha256 "$REVIEWED_SMOKE_SHA256"
.venv/bin/modal volume get knowledge-work-v3-poc "/slco/staged/$RUN_ID/train.json" -
.venv/bin/modal volume get knowledge-work-v3-poc "/slco/staged/$RUN_ID/train-status.json" -
```

Submit evaluation only after both training arms pass the matching check. The evaluation gate rechecks the final checkpoint hashes and evaluates the two trained adapters on all 32 held-out tasks.
Use `--attach` to keep the terminal open, stream Modal logs, and wait for the report commit. Modal still protects the remote evaluation from local-client disconnection.

```bash
.venv/bin/python -m scripts.modal.slco_training_pilot --stage evaluate --run-id "$RUN_ID" --attach
.venv/bin/modal volume get knowledge-work-v3-poc "/slco/staged/$RUN_ID/evaluate.json" -
.venv/bin/modal volume get knowledge-work-v3-poc "/slco/staged/$RUN_ID/evaluate-status.json" -
.venv/bin/modal billing report --for today --resolution h --show-resources
```

The result contains raw correct counts, per-task paired outcomes, actual committed and measured compute, stops, controller and checkpoint overhead, startup and evaluation times, and estimated stage and total container cost. Match posted billing rows by the stage app IDs recorded in the artifacts. Billed cost in the generated report is null if the invoice data has not posted to the run. Completion requires `evaluate-status.json` to record both `status: passed` and `complete: true`. An interrupted or failed stage keeps the comparison incomplete.
