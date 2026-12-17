"""CPU tests for the minimal data-analysis GRPO/Safety Net V3 path."""

import hashlib
import json
from types import SimpleNamespace

import pytest
import torch

from open_instruct import knowledge_work_v3 as kw
from open_instruct.incorrect_signal_recovery import RecoveryConfig, apply_incorrect_signal_recovery


def test_lce_cost_rank_reversal_and_binary_failures():
    episodes = [{"reward": reward, "turns": [{"prefix": [0] * p, "sample": [1] * n}]}
                for reward, p, n in [(10, 100, 2), (10, 10, 4), (0, 2, 1), (0, 20, 3)]]
    sol, sol_info = kw._group_advantages_with_info(episodes, v3=False, cost_mode="sol")
    lce, lce_info = kw._group_advantages_with_info(episodes, v3=False, cost_mode="lce")
    assert sol[0] > sol[1] and lce[0] < lce[1]
    assert lce_info["efficiency"]["costs"] == [102, 14, 3, 23]
    assert sol_info["efficiency"]["shaped_rewards"] == [10, 9.5, 0, 0]
    assert lce[2] == lce[3] < 0
    assert float(lce.sum()) == pytest.approx(0, abs=1e-6)
    for episode in episodes:
        episode["reward"] = 0
    for mode in ("sol", "lce"):
        advantages, _ = kw._group_advantages_with_info(episodes, v3=False, cost_mode=mode)
        assert torch.equal(advantages, torch.zeros(4))


def test_lce_frozen_cohorts(tmp_path, monkeypatch):
    def initial(_output, *, task_seeds, **_kwargs):
        assert len(task_seeds) == 32
        assert len(kw.TRAIN_TASK_SEEDS) == 16
        assert _kwargs["artifact_name"] == "sealed/initial-holdout.json"
        for seeds in (kw.TRAIN_TASK_SEEDS, task_seeds):
            assert len({sum(seed % 4 == family for seed in seeds) for family in range(4)}) == 1
        raise RuntimeError("verified before model load")

    monkeypatch.setattr(kw, "_evaluate_initial_cached", initial)
    original = kw.PROTOCOL_SHA256
    with pytest.raises(RuntimeError, match="verified before model load"):
        kw.run_lce_experiment(tmp_path, stage="G1", persist=lambda: None)
    assert original == kw.PROTOCOL_SHA256


@pytest.mark.parametrize("mode", ["sol", "lce"])
def test_lce_grpo_weights_unequal_responses_equally(mode):
    lengths = (2, 4, 8, 16)
    denominators = [kw._loss_denominator(sum(lengths), length, cost_mode=mode) for length in lengths]
    assert [n / d for n, d in zip(lengths, denominators, strict=True)] == [0.25] * 4
    assert kw._loss_denominator(sum(lengths), lengths[0], cost_mode=None) == sum(lengths)


@pytest.mark.parametrize("stage,missing", [("G2", "G1"), ("G3", "G2")])
def test_lce_requires_previous_gate(tmp_path, stage, missing):
    with pytest.raises(FileNotFoundError, match=f"{missing}-result"):
        kw.run_lce_experiment(tmp_path, stage=stage, persist=lambda: None)


@pytest.mark.parametrize("correct", [[0, 0, 0, 0], [1, 0, 0, 0], [1, 1, 1, 0]])
def test_v4_verified_progress_invariants(correct):
    values = torch.tensor(correct, dtype=torch.float32)
    scale = 1 / (float(values.std(unbiased=False)) or 1)
    rows = [{"milestones": milestones, "prediction": None}
            for milestones in ([0, False], [0, False], [0.5, False], [1, True])]
    after, info = kw._v4_advantages(values, scale, rows)
    baseline = (values - values.mean()) * scale
    assert torch.isfinite(after).all()
    torch.testing.assert_close(after[values == 1], baseline[values == 1], atol=0, rtol=0)
    assert sum(info["delta"]) == pytest.approx(0, abs=1e-7)
    assert info["applied"] == (sum(correct) <= 2)
    if any(correct):
        assert (after[values == 0] < 0).all()
    if info["applied"]:
        assert after[-1] > after[-2] > after[-3]
    flat = [{"milestones": [0, False]}] * 4
    after_flat, flat_info = kw._v4_advantages(values, scale, flat)
    assert not flat_info["applied"]
    torch.testing.assert_close(after_flat, baseline, atol=0, rtol=0)


def test_deterministic_tasks_and_layout_disjoint_split():
    assert kw.make_task(7) == kw.make_task(7)
    train, evaluation = kw.split_task_seeds()
    assert not set(train) & set(evaluation)
    assert not set(kw.DEVELOPMENT_TASK_SEEDS) & (set(train) | set(evaluation))
    assert not set(kw.FEASIBILITY_TASK_SEEDS) & (set(train) | set(evaluation))
    assert not ({kw.dataset_fingerprint(kw.make_task(seed)) for seed in train} &
                {kw.dataset_fingerprint(kw.make_task(seed)) for seed in evaluation})
    assert {kw.make_task(seed).family for seed in train} == {
        "regional_total", "regional_mean", "unit_rate", "period_change",
    }
    assert kw._validate_cohort_balance() == {
        "training": {"regional_total": 10, "regional_mean": 10, "unit_rate": 10, "period_change": 10},
        "development": {"regional_total": 4, "regional_mean": 4, "unit_rate": 4, "period_change": 4},
        "evaluation": {"regional_total": 16, "regional_mean": 16, "unit_rate": 16, "period_change": 16},
    }
    archived = {kw.dataset_fingerprint(kw.make_task(seed))
                for seeds in kw.ARCHIVED_TASK_SEED_COHORTS.values() for seed in seeds}
    current = {kw.dataset_fingerprint(kw.make_task(seed))
               for seed in train + kw.DEVELOPMENT_TASK_SEEDS + evaluation}
    assert not archived & current


def test_tools_verify_exact_rows_calculation_and_binary_terminal_reward():
    task = kw.make_task(0)
    env = kw.DataAnalysisEnv(task)
    retrieve = {"tool": "retrieve", "arguments": {"filters": [{"column": "region", "value": "North"}]}}
    _, reward, done, evidence = env.step(retrieve)
    assert (reward, done, evidence["milestones"]) == (0, False, [1.0, False])
    _, reward, done, evidence = env.step({"tool": "calculate", "arguments": task.calculation})
    assert (reward, done, evidence["milestones"]) == (0, False, [True, True])
    _, reward, done, _ = env.step({"tool": "submit", "arguments": {"answer": str(task.answer)}})
    assert (reward, done) == (10, True)

    wrong = kw.DataAnalysisEnv(task)
    _, _, _, evidence = wrong.step(
        {"tool": "retrieve", "arguments": {"filters": [{"column": "region", "value": "South"}]}}
    )
    assert evidence["milestones"] == [0.0, False]
    _, _, _, evidence = wrong.step({"tool": "calculate", "arguments": task.calculation})
    assert evidence["milestones"] == [0.0, False]
    _, reward, done, _ = wrong.step({"tool": "submit", "arguments": {"answer": str(task.answer)}})
    assert (reward, done) == (10, True)  # terminal correctness remains independent of process evidence


def test_invalid_tool_actions_do_not_mutate_progress_or_reward():
    env = kw.DataAnalysisEnv(kw.make_task(0))
    before = list(env.milestones)
    _, reward, done, evidence = env.step('{"tool":"retrieve","arguments":{"filters":[{"column":"secret","value":1}]}}')
    assert reward == 0 and not done and evidence["milestones"] == before
    _, reward, done, evidence = env.step("not json")
    assert reward == 0 and not done and evidence["milestones"] == before


def test_unique_required_row_evidence_accumulates_without_double_credit():
    task = kw.make_task(0)
    env = kw.DataAnalysisEnv(task)
    first_id, second_id = task.relevant_ids

    def retrieve(row_id):
        row = next(row for row in task.rows if row["row_id"] == row_id)
        return {"tool": "retrieve", "arguments": {"filters": [
            {"column": "region", "value": row["region"]},
            {"column": "period", "value": row["period"]},
        ]}}

    _, _, _, first = env.step(retrieve(first_id))
    assert first["retrieved_required_row_ids"] == [first_id]
    assert first["retrieved_fraction"] == pytest.approx(0.5)
    _, _, _, duplicate = env.step(retrieve(first_id))
    assert duplicate["retrieved_required_row_ids"] == [first_id]
    assert duplicate["milestones"][0] == pytest.approx(0.5)
    _, _, _, second = env.step(retrieve(second_id))
    assert second["retrieved_required_row_ids"] == sorted(task.relevant_ids)
    assert second["retrieved_fraction"] == 1.0
    # Milestone 2 still requires the complete relevant table in the current result.
    _, _, _, calc = env.step({"tool": "calculate", "arguments": task.calculation})
    assert calc["milestones"] == [1.0, False]
    _, _, _, full = env.step({"tool": "retrieve", "arguments": {"filters": [
        {"column": "region", "value": "North"},
    ]}})
    assert full["milestones"][0] == 1.0
    _, _, _, verified = env.step({"tool": "calculate", "arguments": task.calculation})
    assert verified["milestones"] == [1.0, True]


def test_submission_is_reserved_for_last_decoder_turn():
    task = kw.make_task(0)
    env = kw.DataAnalysisEnv(task)
    submit = {"tool": "submit", "arguments": {"answer": str(task.answer)}}
    observation, reward, done, _ = env.step(submit, submission_turn=False)
    assert "reserved for the final" in observation
    assert reward == 0 and not done
    observation, reward, done, _ = env.step(
        {"tool": "retrieve", "arguments": {"filters": []}}, submission_turn=True
    )
    assert "reserved for numeric submission" in observation
    assert reward == 0 and not done
    _, reward, done, _ = env.step(submit, submission_turn=True)
    assert reward == 10 and done


@pytest.mark.parametrize(
    "action",
    [
        "not json", "1", "1.5", '"text"', "null", "true", "false", "[]", "[1]", "{}",
        '{"tool":"retrieve"}',
        '{"tool":"retrieve","arguments":1}',
        '{"tool":"retrieve","arguments":{"filters":1}}',
        '{"tool":"retrieve","arguments":{"filters":[7]}}',
        '{"tool":"retrieve","arguments":{"filters":[{"column":[],"value":"North"}]}}',
        '{"tool":"retrieve","arguments":{"filters":[{"column":"units","value":true}]}}',
        '{"tool":"calculate","arguments":null}',
        '{"tool":"calculate","arguments":{"operation":[],"column":"units"}}',
        '{"tool":"calculate","arguments":{"operation":"mean","column":[]}}',
        '{"tool":"calculate","arguments":{"operation":"unknown","column":"units"}}',
        '{"tool":"unknown","arguments":{}}',
        '{"tool":"submit"}',
        '{"tool":"submit","arguments":[]}',
    ],
)
def test_malformed_model_outputs_are_rejected_without_crashing_or_progress(action):
    env = kw.DataAnalysisEnv(kw.make_task(0))
    original_milestones = list(env.milestones)
    observation, reward, done, info = env.step(action)
    assert observation.startswith("Action rejected.")
    assert reward == 0 and not done
    assert info["milestones"] == original_milestones
    assert info["tool"] is None or isinstance(info["tool"], str)


@pytest.mark.parametrize("answer", [None, True, [], {}, "not numeric", 1, 1.5])
def test_submit_envelope_keeps_terminal_zero_reward_for_invalid_or_wrong_answers(answer):
    env = kw.DataAnalysisEnv(kw.make_task(0))
    action = json.dumps({"tool": "submit", "arguments": {"answer": answer}})
    observation, reward, done, info = env.step(action)
    assert observation.startswith("Submitted.")
    assert reward == 0 and done and info["tool"] == "submit"


def test_v3_advantages_delegate_to_existing_recovery_math():
    group = [
        {"reward": 0, "prediction": str(value), "ground_truth": "100.0"}
        for value in (20, 40, 80, 120)
    ]
    expected, info = apply_incorrect_signal_recovery(
        [False] * 4, [row["prediction"] for row in group], "100.0",
        config=RecoveryConfig(recover_all_incorrect=True, refine_mixed=False), baseline_scale=1.0,
    )
    actual = kw.group_advantages(group, v3=True)
    assert actual.tolist() == pytest.approx(expected.tolist())
    assert info["applied"] and sum(actual.tolist()) == pytest.approx(0)
    assert kw.group_advantages(group, v3=False).tolist() == [0, 0, 0, 0]

    mixed = [{**group[0], "reward": 10, "prediction": "100.0"}, *group[1:]]
    assert kw.group_advantages(mixed, v3=True).tolist() == pytest.approx(
        kw.group_advantages(mixed, v3=False).tolist()
    )


class TinyTokenizer:
    eos_token_id = None

    def __init__(self, answer):
        self.actions = {
            10: json.dumps({"tool": "retrieve", "arguments": {"filters": [{"column": "region", "value": "North"}]}}),
            11: json.dumps({"tool": "calculate", "arguments": {"operation": "sum", "column": "revenue_cents"}}),
            12: json.dumps({"tool": "submit", "arguments": {"answer": str(answer)}}),
            13: json.dumps({"tool": "submit", "arguments": {"answer": "0"}}),
        }
        self.messages_seen = []

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, return_dict=False):
        assert tokenize and add_generation_prompt
        self.messages_seen.append([dict(message) for message in messages])
        content_ids = [20 + sum(map(ord, message["content"])) % 30 for message in messages]
        return [1, *content_ids, 100 + len(messages)]

    def decode(self, token_ids, *, skip_special_tokens):
        assert skip_special_tokens
        return self.actions[token_ids[0]] if len(token_ids) == 1 else ""


class TinyPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.logits_by_token = torch.nn.Parameter(torch.zeros(128, 32))
        with torch.no_grad():
            self.logits_by_token[102, 10] = 12
            self.logits_by_token[104, 11] = 12
            self.logits_by_token[106, 12] = 12
            self.logits_by_token[106, 13] = 2

    def forward(self, input_ids, attention_mask=None, position_ids=None, use_cache=False):
        assert use_cache is False
        assert torch.equal(attention_mask, torch.ones_like(input_ids))
        return SimpleNamespace(logits=self.logits_by_token[input_ids])


def test_multiturn_rollout_conditions_on_observations_and_parity_is_exact():
    task = kw.make_task(0)
    tokenizer = TinyTokenizer(task.answer)
    model = TinyPolicy()
    episode = kw.rollout(model, tokenizer, task, seed=81, max_turns=3)
    assert episode["reward"] == 10 and episode["milestones"] == [1.0, True]
    assert episode["turn_count"] == 3 and episode["parity"]["passed"]
    assert [turn["sample"] for turn in episode["turns"]] == [[10], [11], [12]]
    assert all(turn["action_mask"] == [1] for turn in episode["turns"])
    assert episode["turns"][0]["prefix"] != episode["turns"][1]["prefix"]
    assert "Retrieved 2 rows" in tokenizer.messages_seen[1][-1]["content"]
    assert "Calculation result:" in tokenizer.messages_seen[2][-1]["content"]
    assert "FINAL TURN 3 OF 3" in tokenizer.messages_seen[2][-1]["content"]
    for turn in episode["turns"]:
        assert kw.score_response(model, turn).tolist() == pytest.approx(turn["behavior_logprobs"])


def test_pinned_qwen_tokenizer_produces_integer_causal_multiturn_prefixes():
    tokenizer = kw.AutoTokenizer.from_pretrained(kw.MODEL_NAME, revision=kw.MODEL_REVISION)
    task = kw.make_task(0)
    first_messages = [
        {"role": "system", "content": kw.PROMPT},
        {"role": "user", "content": kw.DataAnalysisEnv(task).last_observation},
    ]
    first_prefix = kw._render_prefix(tokenizer, first_messages)
    default_result = tokenizer.apply_chat_template(
        first_messages, tokenize=True, add_generation_prompt=True
    )
    assert hasattr(default_result, "keys") and "input_ids" in default_result  # Default return_dict=True.
    assert first_prefix == default_result["input_ids"]
    assert first_prefix and all(type(token) is int for token in first_prefix)

    later_messages = [
        *first_messages,
        {"role": "assistant", "content": '{"tool":"retrieve","arguments":{"filters":[]}}'},
        {"role": "user", "content": "Retrieved 4 rows."},
    ]
    later_prefix = kw._render_prefix(tokenizer, later_messages)
    assert all(type(token) is int for token in later_prefix)
    assert later_prefix == tokenizer.apply_chat_template(
        later_messages, tokenize=True, add_generation_prompt=True, return_dict=False
    )
    assert later_prefix != first_prefix and len(later_prefix) > len(first_prefix)

    sample = tokenizer.encode(" answer", add_special_tokens=False)
    assert sample

    class CausalAlignmentPolicy(torch.nn.Module):
        def __init__(self, vocab_size):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(()))
            self.vocab_size = vocab_size

        def forward(self, input_ids, attention_mask=None, position_ids=None, use_cache=False):
            logits = torch.zeros((*input_ids.shape, self.vocab_size), device=input_ids.device)
            logits[..., 0] = 1.0 + self.anchor
            return SimpleNamespace(logits=logits)

    model = CausalAlignmentPolicy(max(sample) + 1)
    generator = torch.Generator().manual_seed(19)
    generated = kw.sample_response(
        model, tokenizer, first_prefix, generator=generator, max_new_tokens=len(sample)
    )
    assert all(type(token) is int for token in generated["sample"])
    scored = kw.score_response(model, {**generated, "action_mask": [1] * len(generated["sample"])})
    expected = []
    for token_id in generated["sample"]:
        logits = torch.zeros(model.vocab_size)
        logits[0] = 1.0 / kw.TEMPERATURE
        expected.append(torch.log_softmax(logits, dim=0)[token_id])
    assert torch.allclose(scored, torch.stack(expected), atol=1e-6, rtol=1e-6)


def test_real_tokenizer_rollout_environment_scoring_and_optimizer_end_to_end():
    tokenizer = kw.AutoTokenizer.from_pretrained(kw.MODEL_NAME, revision=kw.MODEL_REVISION)
    task = kw.make_task(0)
    retrieve = {"tool": "retrieve", "arguments": {"filters": [{"column": "region", "value": "North"}]}}
    actions_by_answer = []
    for answer in ("0", str(task.answer - 1), str(task.answer + 100), "1000000"):
        actions_by_answer.append([
            retrieve,
            {"tool": "calculate", "arguments": task.calculation},
            {"tool": "submit", "arguments": {"answer": answer}},
        ])

    def make_plan(actions):
        env = kw.DataAnalysisEnv(task)
        messages = [
            {"role": "system", "content": kw.PROMPT},
            {"role": "user", "content": env.last_observation},
        ]
        plan = []
        for action_index, action in enumerate(actions):
            if action_index == len(actions) - 1:
                messages[-1]["content"] += "\n" + kw._final_turn_instruction(action_index, len(actions))
            prefix = kw._render_prefix(tokenizer, messages)
            encoded = tokenizer.encode(json.dumps(action, separators=(",", ":")), add_special_tokens=False)
            text = tokenizer.decode(encoded, skip_special_tokens=True)
            assert json.loads(text) == action
            plan.append((prefix, encoded))
            observation, _, _, _ = env.step(text)
            messages.extend([{"role": "assistant", "content": text}, {"role": "user", "content": observation}])
        return plan

    class LazySequenceLogits:
        def __init__(self, model, input_ids, plan):
            self.model = model
            self.input_ids = input_ids[0].tolist()
            self.plan = plan

        def __getitem__(self, positions):
            positions = list(range(*positions.indices(len(self.input_ids)))) if isinstance(positions, slice) else [positions]
            return self.model.score_positions(self.input_ids, self.plan, positions)

    class LazyLogits:
        def __init__(self, model, input_ids):
            self.model = model
            self.input_ids = input_ids
            self.plan = model.generation_plan

        def __getitem__(self, index):
            if isinstance(index, tuple):
                batch, position = index
                assert batch == 0
                position = position if position >= 0 else self.input_ids.shape[1] + position
                return self.model.score_positions(self.input_ids[0].tolist(), self.plan, [position])[0]
            assert index == 0
            return LazySequenceLogits(self.model, self.input_ids, self.plan)

    class TinyScriptedPolicy(torch.nn.Module):
        """Tiny causal policy that lazily materializes only requested vocabulary rows."""

        def __init__(self, vocab_size):
            super().__init__()
            self.logit_bias = torch.nn.Parameter(torch.zeros(vocab_size))
            self.vocab_size = vocab_size
            self.generation_plan = None

        def forward(self, input_ids, attention_mask=None, position_ids=None, use_cache=False):
            return SimpleNamespace(logits=LazyLogits(self, input_ids))

        def score_positions(self, input_ids, plan, positions):
            logits = torch.full((len(positions), self.vocab_size), -40.0)
            selected_plan = None
            if plan is not None:
                candidates = []
                for prefix, tokens in plan:
                    suffix = input_ids[len(prefix):]
                    if input_ids[:len(prefix)] == prefix and suffix == tokens[:len(suffix)]:
                        candidates.append((len(prefix), tokens))
                if candidates:
                    selected_plan = max(candidates, key=lambda candidate: candidate[0])
            for row, position in enumerate(positions):
                token = None
                if selected_plan is not None:
                    prefix_length, tokens = selected_plan
                    token_index = position - prefix_length + 1
                    if 0 <= token_index < len(tokens):
                        token = tokens[token_index]
                elif position + 1 < len(input_ids):
                    token = input_ids[position + 1]
                if token is not None and token < self.vocab_size:
                    logits[row, 1 if token == 0 else 0] = -8.0
                    logits[row, token] = self.logit_bias[token]
            return logits

    plans = [make_plan(actions) for actions in actions_by_answer]
    vocab_size = max(token for plan in plans for _, tokens in plan for token in tokens) + 1
    model = TinyScriptedPolicy(vocab_size)
    episodes = []
    for attempt, plan in enumerate(plans):
        model.generation_plan = plan
        episode = kw.rollout(model, tokenizer, task, seed=kw.attempt_seed(task.seed, attempt), max_turns=3)
        episodes.append(episode)
    assert [episode["reward"] for episode in episodes] == [0, 0, 0, 0]
    assert all(episode["turn_count"] == 3 for episode in episodes)
    assert all(episode["milestones"] == [1.0, True] for episode in episodes)
    assert kw.group_advantages(episodes, v3=True).abs().sum() > 0
    assert all(episode["parity"]["passed"] for episode in episodes)
    assert all(all(type(token) is int for token in turn["prefix"] + turn["sample"])
               for episode in episodes for turn in episode["turns"])
    for episode, plan in zip(episodes, plans, strict=True):
        model.generation_plan = plan
        assert kw.response_parity(model, episode["turns"])["passed"]
    model.generation_plan = plans[0]

    model.zero_grad(set_to_none=True)
    probe_scores = kw.score_response(model, episodes[0]["turns"][-1])
    assert probe_scores.requires_grad, "production scorer returned detached token logprobs"
    probe_scores.sum().backward()
    scorer_grad_norm = model.logit_bias.grad.norm().item()
    model.zero_grad(set_to_none=True)
    assert scorer_grad_norm > 0, (
        f"scorer gradient vanished: enabled={torch.is_grad_enabled()}, scores={probe_scores.detach().tolist()}, "
        f"sample={episodes[0]['turns'][-1]['sample']}"
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0)
    before = model.logit_bias.detach().clone()
    # The fixture scripts a different response for each attempt. Replay that same script
    # at each episode boundary while leaving production scoring and loss intact.
    first_prefix = plans[0][0][0]
    next_plan = iter(plans)

    def select_plan(_module, args, kwargs):
        if kwargs["input_ids"][0].tolist() == first_prefix:
            model.generation_plan = next(next_plan)

    hook = model.register_forward_pre_hook(select_plan, with_kwargs=True)
    try:
        update = kw.update_group(model, optimizer, episodes, v3=True)
    finally:
        hook.remove()
    assert update["optimizer_steps"] == 1 and update["grad_norm"] > 0, (
        f"expected nonzero GRPO gradient; grad={model.logit_bias.grad.norm().item()}, "
        f"nonzero={torch.count_nonzero(model.logit_bias.grad).item()}"
    )
    assert torch.isfinite(torch.tensor(update["loss"]))
    assert not torch.equal(model.logit_bias.detach(), before)


def test_lora_preserves_initial_function_and_adamw_updates_only_adapter():
    class TinyBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = torch.nn.Linear(3, 4)
            self.output = torch.nn.Linear(4, 2)

        def forward(self, x):
            return self.output(self.q_proj(x))

    model = TinyBlock()
    inputs = torch.randn(2, 3)
    before = model(inputs).detach()
    base = model.q_proj.weight.detach().clone()
    assert kw.inject_lora(model, rank=2, alpha=4, targets=("q_proj",)) == 1
    assert torch.allclose(model(inputs), before)
    adapter = [parameter for name, parameter in model.named_parameters() if "lora_" in name]
    assert adapter and all(parameter.requires_grad for parameter in adapter)
    assert torch.equal(model.q_proj.base.weight, base)
    optimizer = torch.optim.AdamW(adapter, lr=0.01, weight_decay=0)
    optimizer.zero_grad(set_to_none=True)
    model(inputs).square().mean().backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in adapter)
    optimizer.step()
    assert not torch.equal(model.q_proj.lora_B, torch.zeros_like(model.q_proj.lora_B))
    assert torch.equal(model.q_proj.base.weight, base)


def test_matched_arms_have_identical_initial_adapter_tensors():
    class TinyBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = torch.nn.Linear(3, 4)

    torch.manual_seed(91)
    baseline, v3 = TinyBlock(), TinyBlock()
    v3.load_state_dict(baseline.state_dict())
    states = []
    for model in (baseline, v3):
        torch.manual_seed(kw.LORA_INITIALIZATION_SEED)
        kw.inject_lora(model, rank=2, alpha=4, targets=("q_proj",))
        states.append(kw._adapter_state(model))
    assert states[0].keys() == states[1].keys()
    assert all(torch.equal(states[0][name], states[1][name]) for name in states[0])
    expected = kw._adapter_fingerprint(states[0])
    assert expected == kw._require_adapter_match(states[1], expected)
    with pytest.raises(ValueError, match="initial adapter differs"):
        kw._require_adapter_match({**states[1], "q_proj.lora_B": torch.ones_like(states[1]["q_proj.lora_B"])},
                                  expected)


def test_bounded_cpu_pretraining_training_posttraining_evaluation_path(tmp_path):
    task = kw.make_task(0)
    tokenizer = TinyTokenizer(task.answer)
    model = TinyPolicy()
    pre = kw.evaluate_policy(model, tokenizer, (0,), seed_offset=101, max_turns=3)
    episodes = [kw.rollout(model, tokenizer, task, seed=kw.attempt_seed(0, i), max_turns=3)
                for i in range(4)]
    wrong = episodes[-1]
    wrong["turns"][-1]["sample"] = [13]
    wrong["turns"][-1]["text"] = tokenizer.decode([13], skip_special_tokens=True)
    wrong["turns"][-1]["behavior_logprobs"] = kw.score_response(model, wrong["turns"][-1]).detach().tolist()
    wrong["prediction"], wrong["reward"] = "0", 0
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0)
    update = kw.update_group(model, optimizer, episodes, v3=False)
    post = kw.evaluate_policy(model, tokenizer, (0,), seed_offset=101, max_turns=3)
    kw.atomic_write_json(tmp_path / "pretraining-evaluation.json", pre)
    kw.atomic_write_json(tmp_path / "posttraining-evaluation.json", post)
    assert update["optimizer_steps"] == 1 and update["grad_norm"] > 0
    assert pre["seeds"] == post["seeds"] == [0]
    assert len(pre["episodes"]) == len(post["episodes"]) == 1
    assert (tmp_path / "pretraining-evaluation.json").is_file()
    assert (tmp_path / "posttraining-evaluation.json").is_file()


def test_grpo_optimizer_path_uses_real_loss_and_masks_and_steps():
    task = kw.make_task(0)
    tokenizer = TinyTokenizer(task.answer)
    model = TinyPolicy()
    episodes = [kw.rollout(model, tokenizer, task, seed=kw.attempt_seed(0, i), max_turns=3) for i in range(4)]
    wrong = episodes[-1]
    wrong["turns"][-1]["sample"] = [13]
    wrong["turns"][-1]["text"] = tokenizer.decode([13], skip_special_tokens=True)
    wrong["turns"][-1]["behavior_logprobs"] = kw.score_response(model, wrong["turns"][-1]).detach().tolist()
    wrong["prediction"] = "0"
    wrong["reward"] = 0
    before = model.logits_by_token.detach().clone()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0)
    result = kw.update_group(model, optimizer, episodes, v3=False)
    assert result["optimizer_steps"] == 1 and result["scored_tokens"] == 12
    assert result["nonzero_gradient_step"] and not result["v3_activated"]
    assert result["grad_norm"] > 0 and torch.isfinite(torch.tensor(result["loss"]))
    assert not torch.equal(model.logits_by_token, before)


def test_v3_all_failed_recovery_takes_a_real_tiny_model_optimizer_step():
    task = kw.make_task(0)
    tokenizer = TinyTokenizer(task.answer)
    model = TinyPolicy()
    episodes = [kw.rollout(model, tokenizer, task, seed=kw.attempt_seed(0, i), max_turns=3)
                for i in range(4)]
    predictions = ("0", "1", "2", "3")
    milestones = ([False, False], [True, False], [True, True], [False, False])
    for episode, prediction, progress in zip(episodes, predictions, milestones, strict=True):
        episode["reward"] = 0
        episode["prediction"] = prediction
        episode["milestones"] = list(progress)
    assert kw.group_advantages(episodes, v3=True).abs().sum() > 0
    before = model.logits_by_token.detach().clone()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0)
    result = kw.update_group(model, optimizer, episodes, v3=True)
    assert result["optimizer_steps"] == 1
    assert result["grad_norm"] > 0 and torch.isfinite(torch.tensor(result["loss"]))
    assert not torch.equal(model.logits_by_token, before)


def test_complete_group_checkpoint_is_atomic_and_validated(tmp_path):
    task = kw.make_task(0)
    tokenizer = TinyTokenizer(task.answer)
    model = TinyPolicy()
    episodes = [kw.rollout(model, tokenizer, task, seed=kw.attempt_seed(0, attempt), max_turns=3)
                for attempt in range(4)]
    path = tmp_path / "groups" / "task.json"
    kw.save_complete_group(path, episodes)
    assert kw.load_complete_group(path) == episodes
    record = json.loads(path.read_text())
    record["episodes"].pop()
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="Incomplete"):
        kw.load_complete_group(path)


def test_complete_group_rejects_corrupted_row_evidence(tmp_path):
    task = kw.make_task(0)
    tokenizer = TinyTokenizer(task.answer)
    model = TinyPolicy()
    episodes = [kw.rollout(model, tokenizer, task, seed=kw.attempt_seed(0, attempt), max_turns=3)
                for attempt in range(4)]
    path = tmp_path / "groups" / "task.json"
    kw.save_complete_group(path, episodes)
    record = json.loads(path.read_text())
    record["episodes"][0]["turns"][0]["retrieved_required_row_ids"] = [999]
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="row evidence"):
        kw.load_complete_group(path)


def test_atomic_training_checkpoint_resumes_adapter_optimizer_and_rng_exactly(tmp_path, monkeypatch):
    class TinyAdapter(torch.nn.Module):
        def __init__(self, value):
            super().__init__()
            self.lora_weight = torch.nn.Parameter(torch.tensor([value], dtype=torch.float32))

    torch.manual_seed(71)
    model_a = TinyAdapter(0.25)
    optimizer_a = torch.optim.AdamW(model_a.parameters(), lr=0.03)
    x = torch.randn(3)
    ((model_a.lora_weight * x).sum() - 0.5).square().backward()
    optimizer_a.step()
    checkpoint = tmp_path / "checkpoints" / "baseline" / "latest.pt"
    cuda_rng = torch.tensor([0, 255, 128, 1], dtype=torch.uint8)
    with monkeypatch.context() as patch:
        patch.setattr(torch.cuda, "is_available", lambda: True)
        patch.setattr(torch.cuda, "get_rng_state_all", lambda: [cuda_rng])
        kw._save_training_state(checkpoint, model_a, optimizer_a, "baseline", 8)

    next_x = torch.randn(3)
    optimizer_a.zero_grad(set_to_none=True)
    ((model_a.lora_weight * next_x).sum() - 0.5).square().backward()
    optimizer_a.step()
    expected_parameter = model_a.lora_weight.detach().clone()
    expected_state = optimizer_a.state_dict()

    model_b = TinyAdapter(-9.0)
    optimizer_b = torch.optim.AdamW(model_b.parameters(), lr=0.03)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    restored_cuda_rng = []
    with monkeypatch.context() as patch:
        patch.setattr(torch.cuda, "is_available", lambda: True)
        patch.setattr(torch.cuda, "set_rng_state_all", restored_cuda_rng.extend)
        assert kw._restore_training_state(state, model_b, optimizer_b, arm="baseline", target_updates=20) == 8
    for rng in (torch.get_rng_state(), *restored_cuda_rng):
        assert rng.device.type == "cpu" and rng.dtype == torch.uint8
    assert len(restored_cuda_rng) == 1
    assert torch.equal(restored_cuda_rng[0], cuda_rng)
    assert torch.equal(torch.get_rng_state(), state["cpu_rng"])
    resumed_x = torch.randn(3)
    torch.testing.assert_close(resumed_x, next_x, rtol=0, atol=0)
    optimizer_b.zero_grad(set_to_none=True)
    ((model_b.lora_weight * resumed_x).sum() - 0.5).square().backward()
    optimizer_b.step()
    torch.testing.assert_close(model_b.lora_weight, expected_parameter, rtol=0, atol=0)
    assert optimizer_b.state_dict()["state"].keys() == expected_state["state"].keys()
    for parameter_id, values in expected_state["state"].items():
        for key, value in values.items():
            if torch.is_tensor(value):
                torch.testing.assert_close(optimizer_b.state_dict()["state"][parameter_id][key], value)
            else:
                assert optimizer_b.state_dict()["state"][parameter_id][key] == value


def test_staged_protocol_boundaries_budget_and_gate_decisions():
    assert kw.verify_protocol() == kw.PROTOCOL_SHA256
    assert kw.PROTOCOL_PATH.name == "knowledge_work_v3_research_scale_protocol_v3.json"
    assert kw.STAGE_UPDATES == {"G1": 8, "G2": 20, "G3": 40}
    assert kw.MAX_EXPERIMENT_SAMPLED_TOKENS == 170_496
    assert len(kw.DEVELOPMENT_TASK_SEEDS) == 16

    eligible = kw.staged_budget_decision(elapsed_seconds=100, work_completed=10,
                                         projected_total_seconds=12 * 60 * 60, sampled_tokens=170_496)
    assert eligible["eligible"] and eligible["sampled_tokens"] == 170_496
    over_tokens = kw.staged_budget_decision(elapsed_seconds=0, work_completed=0,
                                            projected_total_seconds=60, sampled_tokens=170_497)
    assert not over_tokens["eligible"]
    over_cost = kw.staged_budget_decision(elapsed_seconds=100, work_completed=10,
                                          projected_total_seconds=13 * 60 * 60)
    assert not over_cost["eligible"]

    assert kw.staged_continuation_decision("G1", harm_detected=False, active_recovery_groups=0,
                                           budget_eligible=True)["eligible_to_continue"]
    assert not kw.staged_continuation_decision("G1", harm_detected=True, active_recovery_groups=8,
                                               budget_eligible=True)["eligible_to_continue"]
    assert kw.staged_continuation_decision("G2", harm_detected=False, active_recovery_groups=1,
                                           budget_eligible=True)["status"] == "inconclusive_recovery_exposure"
    assert kw.staged_continuation_decision("G2", harm_detected=False, active_recovery_groups=2,
                                           budget_eligible=True)["eligible_to_continue"]
    assert not kw.staged_continuation_decision("G2", harm_detected=False, active_recovery_groups=2,
                                               budget_eligible=False)["eligible_to_continue"]


def test_development_harm_screen_is_exact_paired_mcnemar():
    baseline = {"episodes": [{"task_seed": 1, "dataset_sha256": "a", "reward": 10}]}
    v3 = {"episodes": [{"task_seed": 1, "dataset_sha256": "a", "reward": 0}]}
    assert kw._exact_mcnemar_v3_harm(baseline, v3)["one_sided_exact_p_value"] == pytest.approx(0.5)

    baseline["episodes"] = [{"task_seed": i, "dataset_sha256": str(i), "reward": 10} for i in range(6)]
    v3["episodes"] = [{"task_seed": i, "dataset_sha256": str(i), "reward": 0} for i in range(6)]
    result = kw._exact_mcnemar_v3_harm(baseline, v3)
    assert result["one_sided_exact_p_value"] == pytest.approx(1 / 64)
    assert result["harm_detected"]


def test_protocol_is_frozen_and_turn_cap_is_explicit():
    assert kw.verify_protocol() == kw.PROTOCOL_SHA256
    assert kw.MAX_TURNS == 6 and kw.MAX_CONTEXT_TOKENS == 2048
    assert kw.MODEL_REVISION == "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
    assert kw.PROTOCOL_PATH.name == "knowledge_work_v3_research_scale_protocol_v3.json"
    assert kw.SCALAR_SUBMISSION_INSTRUCTION in kw._final_turn_instruction(5, 6)
    assert tuple(range(42_000, 42_008)) == kw.FEASIBILITY_TASK_SEEDS
    assert tuple(range(44_000, 44_040)) == kw.TRAIN_TASK_SEEDS
    assert tuple(range(53_000, 53_016)) == kw.DEVELOPMENT_TASK_SEEDS
    assert tuple(range(52_000, 52_064)) == kw.EVAL_TASK_SEEDS
    assert "123.45" not in kw.PROMPT and "123.45" not in kw._final_turn_instruction(5, 6)
    assert "answer field" in kw._final_turn_instruction(5, 6)
    assert len(kw.TRAIN_TASK_SEEDS) == 40 and len(kw.EVAL_TASK_SEEDS) == 64
    assert kw.UPDATES_PER_ARM == 40 and kw.TRAINING_EPISODES_TOTAL == 320
    assert kw.EVALUATION_EPISODES_TOTAL == 192
    assert kw.MAX_EPISODE_SAMPLED_TOKENS == 288
    assert kw.MAX_EXPERIMENT_SAMPLED_TOKENS == 170_496
    assert kw.MAX_TURNS == 6


def test_paired_accuracy_interval_is_fixed_cohort_family_stratified_and_deterministic():
    left_episodes = []
    right_episodes = []
    for index, task_seed in enumerate(kw.EVAL_TASK_SEEDS):
        task = kw.make_task(task_seed)
        left_reward = 10 if index % 8 == 0 else 0
        right_reward = 10 if index % 8 == 0 or index % 16 == 1 else 0
        common = {"task_seed": task_seed, "dataset_sha256": kw.dataset_fingerprint(task),
                  "task_family": task.family}
        left_episodes.append({**common, "reward": left_reward})
        right_episodes.append({**common, "reward": right_reward})
    left = {"episodes": left_episodes}
    right = {"episodes": right_episodes}
    first = kw.paired_accuracy_interval(left, right, samples=500)
    second = kw.paired_accuracy_interval(left, right, samples=500)
    assert first == second
    assert first["difference_right_minus_left"] == pytest.approx(4 / 64)
    assert first["ci_95"][0] <= first["difference_right_minus_left"] <= first["ci_95"][1]
    assert first["training_seed_variability"] == "not estimable: one training seed per arm"


def test_incomplete_evidence_cannot_start_or_be_reported_as_complete(tmp_path):
    output = tmp_path / "research-scale-v1"
    wrong_evidence = tmp_path / "wrong-evidence.json"
    wrong_evidence.write_text("{}")
    with pytest.raises(ValueError, match="checksum"):
        kw.run_experiment(output, qualification_evidence_path=wrong_evidence)
    assert not (output / "experiment-result.json").exists()


def test_archived_qualification_evidence_is_checksum_and_model_verified(tmp_path, monkeypatch):
    evidence = {
        "passed": True, "protocol_sha256": "frozen-parent", "model": kw.MODEL_NAME,
        "revision": kw.MODEL_REVISION, "groups": 8, "attempts": 32, "terminal_successes": 1,
        "mixed_groups": 1, "eligible_all_failed_milestone_contrast_groups": 1, "parity_passed": True,
    }
    path = tmp_path / "feasibility-result.json"
    path.write_text(json.dumps(evidence, sort_keys=True, separators=(",", ":")))
    monkeypatch.setattr(kw, "QUALIFICATION_ARTIFACT_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    monkeypatch.setattr(kw, "QUALIFICATION_PROTOCOL_SHA256", "frozen-parent")
    result = kw.verify_qualification_evidence(path)
    assert result["passed"] and result["attempts"] == 32
    path.write_text(path.read_text() + " ")
    with pytest.raises(ValueError, match="checksum"):
        kw.verify_qualification_evidence(path)


def test_replay_scores_each_token_with_the_generation_input_shape():
    class ShapeSensitivePolicy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(0.5))
            self.inputs = []

        def forward(self, input_ids, **kwargs):
            self.inputs.append(input_ids[0].tolist())
            assert kwargs["position_ids"].tolist() == [list(range(input_ids.shape[1]))]
            values = self.weight * input_ids.shape[1] * torch.ones_like(input_ids)
            return SimpleNamespace(logits=torch.stack((values, torch.zeros_like(values)), dim=-1))

    model = ShapeSensitivePolicy()
    turn = {"prefix": [1, 1], "sample": [0, 1], "action_mask": [1, 1], "behavior_logprobs": [0., 0.]}
    scores = kw.score_response(model, turn)
    expected = torch.stack((
        torch.tensor([1., 0.]).div(kw.TEMPERATURE).log_softmax(0)[0],
        torch.tensor([1.5, 0.]).div(kw.TEMPERATURE).log_softmax(0)[1],
    ))
    assert model.inputs == [[1, 1], [1, 1, 0]]
    torch.testing.assert_close(scores, expected)
    scores.sum().backward()
    assert model.weight.grad.abs() > 0
