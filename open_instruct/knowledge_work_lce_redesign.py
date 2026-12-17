"""CPU qualification of the proposed early-submit and column-projection interface."""

import hashlib
import itertools
import json
import statistics
from decimal import Decimal

from open_instruct import knowledge_work_v3 as kw

PROMPT = kw.PROMPT.replace(
    "You have exactly six response turns. Use turns 1-5 for retrieval and calculation. "
    "Turn 6 is reserved for an explicit numeric submission using the submit tool. Do not submit before turn 6.",
    "You have at most six response turns. A valid submission ends the task.",
).replace(
    "an empty filters list retrieves every row.",
    'an empty filters list retrieves every row. Optional "columns" is a nonempty list of column names; '
    "omitting it returns all columns. Row ID is always included.",
)
COHORTS = {"training": range(61000, 61016), "development": range(62000, 62008), "holdout": range(63000, 63032)}


class ProjectedAnalysisEnv(kw.DataAnalysisEnv):
    """Project the tool output while keeping selected rows intact for calculation."""

    require_verified_calculation_before_submit = True
    schema_specific_calculation_feedback = True
    actionable_prerequisite_feedback = True

    def step(self, action, *, submission_turn=None):
        try:
            obj = json.loads(action) if isinstance(action, str) else action
        except ValueError:
            obj = None
        args = obj.get("arguments") if isinstance(obj, dict) else None
        if not (isinstance(args, dict) and obj.get("tool") == "retrieve" and "columns" in args):
            return super().step(action, submission_turn=submission_turn)
        columns = args["columns"]
        valid = (isinstance(columns, list) and bool(columns) and
                 all(isinstance(col, str) and col in self.task.rows[0] for col in columns) and
                 len(set(columns)) == len(columns))
        if not valid:
            return super().step(action, submission_turn=submission_turn)
        action = {**obj, "arguments": {key: value for key, value in args.items() if key != "columns"}}
        observation, reward, done, info = super().step(action, submission_turn=submission_turn)
        if observation.startswith("Retrieved "):
            rows = [{key: row[key] for key in ("row_id", *columns)} for row in self.retrieved]
            observation = self.last_observation = f"Retrieved {len(rows)} rows: {json.dumps(rows, sort_keys=True)}"
        return observation, reward, done, info


def cohort_fingerprints():
    historical = set(itertools.chain(kw.FEASIBILITY_TASK_SEEDS, kw.DEVELOPMENT_TASK_SEEDS,
                                     *kw.ARCHIVED_TASK_SEED_COHORTS.values()))
    for low, high in ((44000, 44064), (52000, 52064), (54000, 54040), (55000, 55016),
                      (56000, 56064), (57000, 57040), (58000, 58064), (59000, 59008), (60000, 60032)):
        historical.update(range(low, high))
    prior = {kw.dataset_fingerprint(kw.make_task(seed)) for seed in historical}
    result = {}
    for name, seeds in COHORTS.items():
        assert len({sum(seed % 4 == family for seed in seeds) for family in range(4)}) == 1
        fingerprints = [kw.dataset_fingerprint(kw.make_task(seed)) for seed in seeds]
        assert len(set(fingerprints)) == len(seeds) and not (set(fingerprints) & prior)
        prior.update(fingerprints)
        result[name] = hashlib.sha256("".join(fingerprints).encode()).hexdigest()
    return result


def trace(task, tokenizer, columns, *, failed=False):
    env = ProjectedAnalysisEnv(task)
    rows = [row for row in task.rows if row["row_id"] in task.relevant_ids]
    filters = [] if len(rows) == len(task.rows) else [{"column": "region", "value": rows[0]["region"]}]
    args = {"filters": filters}
    if columns is not None:
        args["columns"] = columns
    actions = [("retrieve", args), ("calculate", task.calculation),
               ("submit", {"answer": str(task.answer + Decimal(1) if failed else task.answer)})]
    messages = [{"role": "system", "content": PROMPT}, {"role": "user", "content": env.last_observation}]
    turns = []
    for tool, arguments in actions:
        prefix = kw._render_prefix(tokenizer, messages)
        text = json.dumps({"tool": tool, "arguments": arguments}, separators=(",", ":"))
        sample = tokenizer.encode(text, add_special_tokens=False) + [tokenizer.eos_token_id]
        assert len(sample) <= kw.MAX_ACTION_TOKENS and len(prefix) + kw.MAX_ACTION_TOKENS <= kw.MAX_CONTEXT_TOKENS
        observation, reward, done, info = env.step(text)
        assert done == (tool == "submit")
        turns.append({"prefix": prefix, "sample": sample, "observation": observation})
        messages.extend([{"role": "assistant", "content": text}, {"role": "user", "content": observation}])
    assert reward == (0 if failed else 10) and info["milestones"] == [1.0, True]
    return {"turns": turns, "reward": reward}


def qualify(tokenizer):
    print("cohort fingerprints", cohort_fingerprints())
    for family in range(4):
        totals = []
        equal = reversals = 0
        mixed, uniform = [], []
        for seed in list(COHORTS["training"])[family::4]:
            task = kw.make_task(seed)
            columns = list(task.calculation.get("columns", [task.calculation.get("column")]))
            if "group_column" in task.calculation:
                columns.append(task.calculation["group_column"])
            extra = [c for c in ("region", "period", "units", "revenue_cents") if c not in columns]
            alternatives = [None, columns, [*columns, extra[0]], [*columns, extra[1]]]
            successes = [trace(task, tokenizer, cols) for cols in alternatives]
            counts = [(sum(len(t["prefix"]) for t in e["turns"]), sum(len(t["sample"]) for t in e["turns"]))
                      for e in successes]
            totals.append(counts)
            for (i, o), (j, p) in itertools.combinations(counts, 2):
                equal += o == p and i != j
                reversals += (o - p) * (i + o - j - p) < 0
            failure = trace(task, tokenizer, None, failed=True)
            for group, result in (([*successes[:3], failure], mixed), (successes, uniform)):
                a, b = [kw._group_advantages_with_info(group, v3=False, cost_mode=mode)[0]
                        for mode in ("sol", "lce")]
                result.append(float((a - b).abs().max()))
        print(task.family, "mean input/output by strategy", list(map(
            lambda pairs: tuple(map(statistics.mean, zip(*pairs, strict=True))), zip(*totals, strict=True))),
            "equal-output pairs", equal, "reversed pairs", reversals,
            "max absolute advantage deltas mixed/all-correct", max(mixed), max(uniform))
