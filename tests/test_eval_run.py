import json
import os
import urllib.error
from dataclasses import replace
from collections import Counter, defaultdict
from datetime import datetime
from itertools import groupby
from threading import Barrier, Lock, get_ident
from unittest.mock import Mock

import pytest

from kab import cli, eval_run, models, providers, testlock
from kab.eval_run import plan_run, run, select_items
from kab.items import ITEMS_DIR, Item


MODEL = "claude-haiku-5-5"


def fixture_item(n, task="T1", decision=1):
    no = f"의결2099-{decision:03d}"
    answers = {
        "T1": {"articles": ["40-1-8"]},
        "T2": {"start": "2024-01-01", "end": "2024-02-01", "start_basis": "기타", "end_basis": "기타"},
        "T3L1": {"gravity": "중대한", "base_rate_pct": 3},
    }
    return Item(
        f"{task}-2099-{decision:03d}-r{n:02d}", task, no, "2026-01-08", no,
        {"facts": f"가상 입찰의 사실 {decision}", "decision_date": "2026-01-08", "respondent": "가상회사"},
        answers[task], {"split": "dev", "source_pages": [no]},
    )


def two_decisions_three_tasks():
    return [fixture_item(1, task, decision) for task in ("T1", "T2", "T3L1") for decision in (2, 1)]


def rows(out):
    return [json.loads(line) for line in (out / "results.jsonl").read_text(encoding="utf-8").splitlines()]


def spent(out):
    return sum(row["budget_cost_usd"] for row in rows(out))


def first_call_reservation(item):
    prompt = eval_run.eval_prompts.build_prompt(item, "A")
    return providers.cost_usd(models.REGISTRY[MODEL], (len(prompt.system) + len(prompt.question)) * 1.1,
                              16000, cache_write_tokens=len(prompt.cached_prefix) * 1.1)


def manifest(out):
    return json.loads((out / "manifest.json").read_text(encoding="utf-8"))


def run_with_fake_provider(monkeypatch, tmp_path, *, items=None, cost_each=None, budget=1.00, n=None, fail_after=None):
    prompts = []
    by_prompt = {eval_run.eval_prompts.build_prompt(item, "A"): item for item in items or ()}
    monkeypatch.setattr(eval_run, "RUNS_DIR", tmp_path)
    if cost_each is not None:
        monkeypatch.setitem(models.REGISTRY, MODEL, replace(models.REGISTRY[MODEL], price_out=25))
    plan = plan_run(MODEL, items if items is not None else [fixture_item(i) for i in range(n)], variants=("A",))

    def fake(spec, prompt, max_tokens=16000, *, retry=True):
        assert retry is False
        if fail_after is not None and len(prompts) == fail_after:
            raise InterruptedError
        prompts.append(prompt)
        return providers.Completion('{"articles":["40-1-8"]}', spec.model_id, "end_turn", 10, 20, 0, 0,
                                    0.1, cost_each if cost_each is not None else 0.001)

    monkeypatch.setattr(providers, "call", fake)
    if fail_after is not None:
        with pytest.raises(InterruptedError):
            run(plan, budget, workers=1)
        return
    out = run(plan, budget, workers=1)
    if cost_each is not None:
        return out
    if items is not None:
        return [by_prompt[prompt] for prompt in prompts]
    return len(prompts)


def capture_prompts(monkeypatch, tmp_path):
    sent = []
    monkeypatch.setattr(eval_run, "RUNS_DIR", tmp_path)

    def fake(spec, prompt, max_tokens=16000, *, retry=True):
        assert retry is False
        sent.append(prompt)
        return providers.Completion("", spec.model_id, "refusal", 0, 0, 0, 0, 0.1, 0.001)

    monkeypatch.setattr(providers, "call", fake)
    run(plan_run(MODEL, [fixture_item(1)]), 1.00, workers=1)
    return sent



@pytest.fixture
def real_items():
    if not all((ITEMS_DIR / f'{task}.jsonl').is_file() for task in eval_run.TASKS):
        pytest.skip('data/items/v0 문항 파일 필요')

def test_select_items_excludes_long_and_is_stable(real_items):
    a = select_items("dev", ["T1","T3L1"], per_task=20); b = select_items("dev", ["T1","T3L1"], per_task=20)
    assert [i.item_id for i in a] == [i.item_id for i in b]
    assert not any(i.meta.get("long") for i in a) and all(i.meta["split"] == "dev" for i in a)
    assert len(a) == 40


def test_pilot_sample_is_100_and_covers_every_task(real_items):
    s = eval_run.pilot_sample(100)
    # 캐시 재사용을 재려면 한 의결서의 문항을 함께 뽑아야 하므로 정확히 100개로 자르지 않는다.
    assert 90 <= len(s) <= 110 and {i.task for i in s} == {"T1","T2","T3L1","T3L2","T4","T5syn","T5orig"}
    assert min(Counter(i.task for i in s).values()) >= 5


def test_pilot_sample_keeps_non_long_development_decisions_together(real_items):
    sample = eval_run.pilot_sample()
    decisions = {item.decision_no for item in sample}
    eligible = select_items("dev", list(eval_run.TASKS), None)
    ids = [item.item_id for item in sample]
    assert set(ids) == {item.item_id for item in eligible if item.decision_no in decisions}
    assert len(ids) == len(set(ids))
    assert len({item.decision_date[:4] for item in sample}) > 1
    assert any({"T1", "T2", "T3L1"} <= {item.task for item in sample if item.decision_no == decision}
               for decision in decisions)
    assert ids == [item.item_id for item in eval_run.pilot_sample(seed=20261125)]


def test_pilot_sample_leaves_room_for_rare_tasks_with_different_seed(real_items):
    sample = eval_run.pilot_sample(100, seed=5)
    count = len(sample)
    assert 90 <= count <= 110
    assert min(Counter(item.task for item in sample).values()) >= 5


def test_pilot_cli_selects_development_clusters_and_defaults_to_one_variant(monkeypatch, tmp_path, real_items):
    monkeypatch.setattr(eval_run, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(models, "available", lambda: [models.REGISTRY[MODEL]])
    fake = Mock(return_value=providers.Completion("", MODEL, "refusal", 1, 2, 0, 0, 0.1, 0))
    monkeypatch.setattr(providers, "call", fake)
    args = ["eval", "--model", MODEL, "--pilot", "100", "--budget-usd", "0"]
    assert cli.main(args) == 0
    assert fake.call_count == 0
    out, = tmp_path.iterdir()
    data = manifest(out)
    assert data["split"] == "dev" and data["variants"] == ["A"] and data["pilot_n"] == 100
    assert 90 <= data["planned_calls"] <= 110 and data["stopped"] == "budget_preflight"
    with pytest.raises(SystemExit, match="개발 세트"):
        cli.main([*args, "--split", "test"])
    with pytest.raises(SystemExit):
        cli.main([*args, "--per-task", "5"])


def test_reservation_prices_cached_prefix_at_cache_write_rate(monkeypatch, tmp_path):
    monkeypatch.setattr(eval_run, "RUNS_DIR", tmp_path)
    spec = models.REGISTRY[MODEL]
    item = fixture_item(1)
    prompt = eval_run.eval_prompts.build_prompt(item, "A")
    prefix = len(prompt.cached_prefix)
    uncached = len(prompt.system) + len(prompt.question)
    # 평소 입력 요금이면 시작할 수 있지만 캐시 쓰기까지 예약하면 멈춰야 한다.
    budget = (1.1 * ((uncached + prefix) * spec.price_in) + 16000 * spec.price_out) / 1_000_000
    fake = Mock(return_value=providers.Completion("", MODEL, "refusal", 1, 2, 0, 0, 0.1, 0))
    monkeypatch.setattr(providers, "call", fake)
    out = run(plan_run(MODEL, [item], ("A",)), budget, workers=1)
    assert fake.call_count == 0
    assert manifest(out)["stopped"] == "budget" and rows(out) == []


def test_eval_cost_uses_attempt_costs_and_projects_from_run_measurements(monkeypatch, tmp_path):
    runs = tmp_path / "runs"
    monkeypatch.setattr(eval_run, "RUNS_DIR", runs)
    monkeypatch.setattr(eval_run.time, "sleep", lambda _: None)
    items = [fixture_item(i) for i in range(3)]
    long_item = replace(fixture_item(4), meta={"split": "dev", "long": True})
    monkeypatch.setattr(eval_run.grader, "iter_items", lambda **kw: iter([*items, long_item]))
    monkeypatch.setattr(eval_run, "load_split", lambda: {"split": {items[0].decision_no: "dev"}})
    outcomes = iter([
        providers.ProviderError("HTTP 503", cost_usd=0.01, usage=providers.Usage(5, 2500, 0, 0)),
        providers.Completion("가상 정답 원문", MODEL, "end_turn", 40, 100, 10, 0, 0.2, 0.02),
        providers.Completion("", MODEL, "refusal", 10, 300, 30, 10, 0.4, 0.03),
    ])

    def fake(*args, **kwargs):
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(providers, "call", fake)
    folder = run(plan_run(MODEL, items[:2], ("A",)), 1, workers=1)
    call_rows = rows(folder)
    original = next(row for row in call_rows if row.get("raw") == "가상 정답 원문")
    original.update(raw='{"articles":["제40조"]}')
    (folder / "results.jsonl").write_bytes(b"".join(eval_run._json_line(row) for row in call_rows))
    eval_run.rescore(folder)
    no_call = Mock(return_value=providers.Completion("", MODEL, "refusal", 1, 2, 0, 0, 0.1, 0))
    monkeypatch.setattr(providers, "call", no_call)
    out = tmp_path / "비용.md"
    assert cli.main(["eval-cost", str(folder), "--out", str(out)]) == 0
    assert no_call.call_count == 0
    report = out.read_text(encoding="utf-8")
    spec = models.REGISTRY[MODEL]
    measured, missed = [], []
    prompt = eval_run.eval_prompts.build_prompt(items[0], "A")
    ratio = 100 / (2 * sum(map(len, (prompt.system, prompt.cached_prefix, prompt.question))))
    for item in items:
        for variant in "ABC":
            prompt = eval_run.eval_prompts.build_prompt(item, variant)
            size = sum(map(len, (prompt.system, prompt.cached_prefix, prompt.question)))
            measured.append(providers.cost_usd(spec, size * ratio * 0.5, 200, size * ratio * 0.4, size * ratio * 0.1))
            missed.append(providers.cost_usd(spec, size * ratio * 0.5, 200, 0, size * ratio * 0.5))
    end = f"${sum(measured):.4f}~${sum(missed):.4f}"
    assert f"| $0.0600 | 55 | 40 | 10 | 2,900 | 40.0% | 0.300초 | 0 | 1 | 1 | {ratio:.3f} | {end} |" in report
    assert "실측~적중 0%" in report
    assert "표본 실행의 캐시 적중률" not in report
    assert "3문항 × 3판" in report and "긴 문항 1개" in report
    assert items[0].decision_no not in report and "가상 정답 원문" not in report and "40-1-8" not in report


def test_openai_reservation_prices_system_and_prefix_at_cache_write_rate():
    spec = models.REGISTRY["gpt-6.1-sol"]
    groups = eval_run._requests(spec, [fixture_item(1)], ("A",), "closed")
    request = groups[0][0]
    prompt = request.prompt
    written = len(prompt.system) + len(prompt.cached_prefix)
    expected = (1.1 * (len(prompt.question) * 2.0 + written * 2.5) + 16_000 * 10.0) / 1_000_000
    assert request.reservation == pytest.approx(expected)


def test_calls_are_grouped_by_decision(monkeypatch, tmp_path):
    order = run_with_fake_provider(monkeypatch, tmp_path, items=two_decisions_three_tasks())
    assert order == sorted(order, key=lambda k: k.decision_no)   # 한 의결서가 끝난 뒤 다음 의결서
    assert len(order) == 6


def test_budget_cap_stops_before_exceeding(monkeypatch, tmp_path):
    out = run_with_fake_provider(monkeypatch, tmp_path, cost_each=0.40, budget=1.00, n=10)
    assert spent(out) <= 1.00 and manifest(out)["stopped"] == "budget"
    assert len(rows(out)) == 2


def test_resume_skips_done(monkeypatch, tmp_path):
    run_with_fake_provider(monkeypatch, tmp_path, n=6, fail_after=3)
    calls = run_with_fake_provider(monkeypatch, tmp_path, n=6)
    assert calls == 3


def test_prompt_never_gets_meta(monkeypatch, tmp_path):
    sent = capture_prompts(monkeypatch, tmp_path)
    assert all("의결20" not in (p.cached_prefix + p.question) for p in sent)
    assert len(sent) == 3


def test_test_split_checks_lock_before_selecting_items(monkeypatch, tmp_path):
    monkeypatch.setattr(testlock, "LOCK_PATH", tmp_path / "lock.json")
    with pytest.raises(testlock.TestLocked):
        select_items("test", ["T1"], per_task=5)


def test_unknown_error_cost_uses_long_tier_and_stops_after_five(monkeypatch, tmp_path):
    monkeypatch.setattr(eval_run, "RUNS_DIR", tmp_path)
    items = [fixture_item(n) for n in range(8)]
    for item in items:
        item.input["facts"] = "가" * 100_001
    usage = providers.Usage(None, 1, 0, 0)

    def fake(spec, prompt, max_tokens=16000, *, retry=True):
        raise providers.ProviderError("알 수 없는 응답 오류", usage=usage)

    monkeypatch.setattr(providers, "call", fake)
    out = run(plan_run(MODEL, items, variants=("A",)), 2.00, workers=1)
    result = rows(out)
    assert len(result) == 5 and manifest(out)["stopped"] == "errors"
    prefix_and_other = eval_run.eval_prompts.build_prompt(items[0], "A")
    uncached = len(prefix_and_other.system) + len(prefix_and_other.question)
    prefix = len(prefix_and_other.cached_prefix)
    for row in result:
        assert row["cost_usd"] is None and row["cost_basis"] == "worst_case"
        assert row["budget_cost_usd"] == pytest.approx(
            (1.1 * (uncached * 0.50 + prefix * 0.625) + 16000 * 2.50) / 1_000_000)
        assert row["usage"]["output_tokens"] == 1 and row["score"] is None


def test_unbilled_error_and_refusal_are_separate(monkeypatch, tmp_path):
    monkeypatch.setattr(eval_run, "RUNS_DIR", tmp_path)
    outcomes = iter([providers.ProviderError("HTTP 400"),
                     providers.Completion("", MODEL, "refusal", 1, 2, 3, 4, 0.1, 0.002)])

    def fake(spec, prompt, max_tokens=16000, *, retry=True):
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(providers, "call", fake)
    out = run(plan_run(MODEL, [fixture_item(1), fixture_item(2)], variants=("A",)), 1.00, workers=1)
    error, refusal = rows(out)
    assert error["cost_usd"] is None and error["budget_cost_usd"] == 0 and error["cost_basis"] == "unbilled"
    assert refusal["error"] is None and refusal["stop_reason"] == "refusal" and refusal["score"] is None
    assert refusal["retries"] == 0 and refusal["usage"]["cache_write_tokens"] == 4
    assert len(eval_run.done_keys(out)) == 2



@pytest.mark.parametrize("error", [
    'HTTP 400 {"type":"error","error":{"type":"invalid_request_error",'
    '"message":"Your credit balance is too low to access the Anthropic API."}}',
    'HTTP 400 {"error":{"code":"insufficient_quota"}}',
])
def test_account_level_errors_are_called_again_on_resume(monkeypatch, tmp_path, error):
    monkeypatch.setattr(eval_run, "RUNS_DIR", tmp_path)
    outcomes = iter([providers.ProviderError(error),
                     providers.Completion("답", MODEL, "end_turn", 1, 2, 3, 4, 0.1, 0.002)])

    def fake(spec, prompt, max_tokens=16000, *, retry=True):
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(providers, "call", fake)
    plan = plan_run(MODEL, [fixture_item(1)], variants=("A",))
    out = run(plan, 1.00, workers=1)
    assert rows(out)[0]["cost_basis"] == "unbilled" and not eval_run.done_keys(out)
    run(plan, 1.00, workers=1)
    assert len(rows(out)) == 2 and rows(out)[1]["error"] is None
    assert len(eval_run.done_keys(out)) == 1

def test_plan_estimates_cache_reads_only_for_matching_prefix():
    a, b, c = [fixture_item(n) for n in range(3)]
    b.input["facts"] += " 다른 사실"
    prompt_a, prompt_b = [eval_run.eval_prompts.build_prompt(item, "A") for item in (a, b)]
    plan = plan_run(MODEL, [c, b, a], variants=("A", "B"))
    assert plan.est_cached_tokens == 3 * len(prompt_a.cached_prefix) + len(prompt_b.cached_prefix)
    assert plan.est_input_tokens > plan.est_cached_tokens


def test_parallel_decisions_share_budget_reservations(monkeypatch, tmp_path):
    monkeypatch.setattr(eval_run, "RUNS_DIR", tmp_path)
    monkeypatch.setitem(models.REGISTRY, MODEL, replace(models.REGISTRY[MODEL], price_cache_write=0))
    items = [fixture_item(1, decision=n) for n in range(6)]
    spec = models.REGISTRY[MODEL]
    waits = Barrier(2)
    calls = []
    lock = Lock()

    def fake(spec, prompt, max_tokens=16000, *, retry=True):
        with lock:
            calls.append(prompt)
            call_no = len(calls)
        if call_no <= 2:
            waits.wait(timeout=5)
        size = sum(len(text) for text in (prompt.system, prompt.cached_prefix, prompt.question))
        cost = providers.cost_usd(spec, size * 1.1, max_tokens)
        return providers.Completion("{}", MODEL, "end_turn", size, max_tokens, 0, 0, 0.1, cost)

    prompt = eval_run.eval_prompts.build_prompt(items[0], "A")
    budget = 2.1 * providers.cost_usd(spec, len(prompt.system + prompt.cached_prefix + prompt.question) * 1.1, 16000)
    monkeypatch.setattr(providers, "call", fake)
    out = run(plan_run(MODEL, items, variants=("A",)), budget, workers=4)
    assert len(calls) == len(rows(out)) == 2
    assert spent(out) <= budget and manifest(out)["stopped"] == "budget"


def test_connection_retry_is_charged_even_when_last_attempt_is_unbilled(monkeypatch, tmp_path):
    monkeypatch.setattr(eval_run, "RUNS_DIR", tmp_path)
    monkeypatch.setenv(models.REGISTRY[MODEL].key_env, tmp_path.name)
    monkeypatch.setattr(providers.time, "sleep", lambda _: None)
    failures = iter([urllib.error.URLError("연결 실패"), urllib.error.HTTPError("", 400, "", {}, None)])

    def urlopen(request, timeout):
        raise next(failures)

    monkeypatch.setattr(providers.urllib.request, "urlopen", urlopen)
    plan = plan_run(MODEL, [fixture_item(1)], variants=("A",))
    out = run(plan, 1.00)
    first, last = rows(out)
    assert first["cost_basis"] == "worst_case" and last["cost_basis"] == "unbilled"
    assert last["billable_retries"] == last["retries"] == 1
    assert last["budget_cost_usd"] == 0
    assert spent(out) == pytest.approx(first_call_reservation(plan.items[0]))
    assert len(eval_run.done_keys(out)) == 1


def test_each_retry_checks_budget_before_calling(monkeypatch, tmp_path):
    monkeypatch.setattr(eval_run, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(eval_run.time, "sleep", lambda _: None)
    calls = []

    def fake(spec, prompt, max_tokens=16000, *, retry=True):
        calls.append(retry)
        raise providers.ProviderError("HTTP 503")

    monkeypatch.setattr(providers, "call", fake)
    plan = plan_run(MODEL, [fixture_item(1)], variants=("A",))
    budget = first_call_reservation(plan.items[0])
    out = run(plan, budget, workers=1)
    assert calls == [False]
    assert spent(out) == pytest.approx(budget)
    assert manifest(out)["stopped"] == "budget"
    assert not eval_run.done_keys(out)


def test_preflight_uses_estimated_output_and_distinguishes_budget_stops(monkeypatch, tmp_path):
    monkeypatch.setattr(eval_run, "RUNS_DIR", tmp_path)
    calls = []

    def fake(spec, prompt, max_tokens=16000, *, retry=True):
        calls.append(prompt)
        return providers.Completion("", MODEL, "refusal", 1, 2, 0, 0, 0.1, 0.0001)

    monkeypatch.setattr(providers, "call", fake)
    plan = plan_run(MODEL, [fixture_item(i) for i in range(10)], variants=("A",))
    budget = providers.cost_usd(models.REGISTRY[MODEL], plan.est_input_tokens / 10 * 1.1, 16000) * 1.5
    out = run(plan, plan.est_cost_usd / 2, workers=1)
    assert not calls and manifest(out)["stopped"] == "budget_preflight"
    assert eval_run.DEFAULT_OUTPUT_TOKENS == 1500
    run(plan, budget, workers=1)
    assert len(calls) == 10 and manifest(out)["stopped"] is None


def test_estimate_uses_finished_model_task_median_and_first_cache_write(monkeypatch, tmp_path):
    monkeypatch.setattr(eval_run, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(eval_run.time, "sleep", lambda _: None)
    outcomes = iter([100, 401, 700, 9999, 9999, 9999])

    def fake(spec, prompt, max_tokens=16000, *, retry=True):
        return providers.Completion("{}", spec.model_id, "end_turn", 10, next(outcomes), 0, 0, 0.1, 0.001)

    monkeypatch.setattr(providers, "call", fake)
    for model, decision, tasks in [(MODEL, 1, ("T1", "T1", "T2")),
                                   ("claude-opus-5-5", 2, ("T1", "T1", "T1"))]:
        run(plan_run(model, [fixture_item(i, task, decision) for i, task in enumerate(tasks)], ("A",)), 1)

    item = fixture_item(1, decision=5)
    spec = models.REGISTRY[MODEL]
    prompt = eval_run.eval_prompts.build_prompt(item, "A")
    write = len(prompt.cached_prefix)
    base = len(prompt.system) + len(prompt.question)
    plan = plan_run(MODEL, [item], ("A",))
    assert plan.est_cost_usd == pytest.approx(
        (base * spec.price_in + write * spec.price_cache_write + 250.5 * spec.price_out) / 1_000_000)
    out = run(plan, 0)
    assert manifest(out)["output_token_estimates"] == {"T1": {"tokens": 250.5, "source": "median"}}
    assert plan_run(MODEL, [fixture_item(1, "T2", 5)]).output_token_estimates["T2"]["tokens"] == 700
    assert plan_run(MODEL, [fixture_item(1, "T3L1", 5)]).output_token_estimates["T3L1"] == {
        "tokens": 1500, "source": "default"}


def test_incomplete_run_does_not_calibrate_output_estimate(monkeypatch, tmp_path):
    monkeypatch.setattr(eval_run, "RUNS_DIR", tmp_path)
    attempts = iter([providers.Completion("{}", MODEL, "end_turn", 1, 9000, 0, 0, 0.1, 0.01),
                     providers.ProviderError("읽을 수 없는 응답")])

    def fake(spec, prompt, max_tokens=16000, *, retry=True):
        result = next(attempts)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(providers, "call", fake)
    out = run(plan_run(MODEL, [fixture_item(1), fixture_item(2)], ("A",)), 1)
    assert manifest(out)["completed_calls"] == 1
    plan = plan_run(MODEL, [fixture_item(3)], ("A",))
    assert plan.output_token_estimates["T1"] == {"tokens": 1500, "source": "default"}


def test_deep_json_preserves_billed_rows(monkeypatch, tmp_path):
    monkeypatch.setattr(eval_run, "RUNS_DIR", tmp_path)
    raw = '{"a":' * 5000 + '1' + '}' * 5000

    def fake(spec, prompt, max_tokens=16000, *, retry=True):
        return providers.Completion(raw, MODEL, "end_turn", 10, 1500, 0, 0, 0.1, 0.005)

    monkeypatch.setattr(providers, "call", fake)
    out = run(plan_run(MODEL, [fixture_item(1), fixture_item(2)], variants=("A",)), 1)
    assert len(rows(out)) == len(eval_run.done_keys(out)) == 2
    for row in rows(out):
        assert row["raw"] == raw and row["usage"]["output_tokens"] == 1500
        assert row["cost_usd"] == 0.005 and row["score"] is None and row["error"] is None
        assert "RecursionError" in row["grade_error"]
    assert manifest(out)["budget_cost_usd"] == pytest.approx(0.01)


def test_outage_retries_failed_keys_on_resume_and_keeps_attempt_costs(monkeypatch, tmp_path):
    monkeypatch.setattr(eval_run, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(eval_run.time, "sleep", lambda _: None)
    plan = plan_run(MODEL, [fixture_item(i) for i in range(8)], variants=("A",))
    calls = []

    def fail(spec, prompt, max_tokens=16000, *, retry=True):
        calls.append(prompt)
        raise providers.ProviderError("HTTP 503")

    monkeypatch.setattr(providers, "call", fail)
    out = run(plan, 10, workers=1)
    assert manifest(out)["stopped"] == "errors"
    assert len(rows(out)) == len(calls) == 20 and not eval_run.done_keys(out)
    failed_spend = spent(out)

    def recover(spec, prompt, max_tokens=16000, *, retry=True):
        return providers.Completion('{"articles":["40-1-8"]}', MODEL, "end_turn", 10, 20, 0, 0, 0.1, 0.01)

    monkeypatch.setattr(providers, "call", recover)
    run(plan, failed_spend, workers=1)
    assert manifest(out)["stopped"] == "budget_preflight"
    assert len(rows(out)) == 20
    run(plan, 10, workers=1)
    assert len(eval_run.done_keys(out)) == len(eval_run.latest_results(out)) == 8
    assert all(row["score"]["correct"] for row in eval_run.latest_results(out))
    assert len(rows(out)) == 28
    assert manifest(out)["budget_cost_usd"] == pytest.approx(failed_spend + 0.08)
    assert manifest(out)["completed_calls"] == 8


def test_resume_classifies_latest_row_per_key(monkeypatch, tmp_path):
    monkeypatch.setattr(eval_run, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(eval_run.time, "sleep", lambda _: None)
    outcomes = iter([providers.ModelMismatch("다른 모델", may_be_billed=True),
                     providers.ProviderError("읽을 수 없는 응답", cost_usd=0.01),
                     providers.ProviderError("HTTP 403"),
                     *[providers.ProviderError("HTTP 429")] * 4,
                     providers.Completion("JSON 없음", MODEL, "end_turn", 1, 2, 0, 0, 0.1, 0.001)])

    def fake(spec, prompt, max_tokens=16000, *, retry=True):
        result = next(outcomes)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(providers, "call", fake)
    plan = plan_run(MODEL, [fixture_item(i) for i in range(5)], ("A",))
    out = run(plan, 1, workers=1)
    final = eval_run.done_keys(out)
    assert {key[0] for key in final} == {plan.items[i].item_id for i in (0, 2, 4)}
    assert rows(out)[-1]["score"]["parse_fail"]
    with (out / "results.jsonl").open("a", encoding="utf-8") as dest:
        dest.write(json.dumps({**rows(out)[-1], "error": "ProviderError · HTTP 503",
                               "cost_basis": "worst_case"}) + "\n")
    assert eval_run.done_keys(out) == final - {(plan.items[4].item_id, "A", "closed")}


def test_calls_stay_grouped_with_four_workers(monkeypatch, tmp_path):
    monkeypatch.setattr(eval_run, "RUNS_DIR", tmp_path)
    items = [fixture_item(i, task, decision) for decision in range(6)
             for i, task in enumerate(("T1", "T2", "T3L1"))]
    prompts = {eval_run.eval_prompts.build_prompt(item, v): item.decision_no for item in items for v in "ABC"}
    by_thread = defaultdict(list)
    by_decision = defaultdict(set)
    barrier = Barrier(4)
    lock = Lock()

    def fake(spec, prompt, max_tokens=16000, *, retry=True):
        tid = get_ident()
        decision = prompts[prompt]
        with lock:
            by_thread[tid].append(decision)
            by_decision[decision].add(tid)
        if len(by_thread[tid]) == 1:
            barrier.wait(timeout=5)
        return providers.Completion("", MODEL, "refusal", 1, 2, 0, 0, 0.1, 0.001)

    monkeypatch.setattr(providers, "call", fake)
    out = run(plan_run(MODEL, items), 1, workers=4)
    assert len(rows(out)) == 54 and len(by_thread) == 4
    assert all(len(threads) == 1 for threads in by_decision.values())
    assert all(all(len(list(group)) == 9 for _, group in groupby(decisions)) for decisions in by_thread.values())


def test_run_checks_v0_test_split_even_if_item_says_dev(monkeypatch, tmp_path):
    monkeypatch.setattr(testlock, "LOCK_PATH", tmp_path / "lock.json")
    monkeypatch.setattr(eval_run, "RUNS_DIR", tmp_path)
    item = fixture_item(1)
    plan = plan_run(MODEL, [item])
    monkeypatch.setattr(eval_run, "load_split", lambda: {"split": {item.decision_no: "test"}})
    with pytest.raises(testlock.TestLocked):
        run(plan, 1)
    assert not (tmp_path / plan.run_id).exists()


def test_manifest_selection_provenance_and_cli_preflight(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(eval_run, "RUNS_DIR", tmp_path)
    a, b = fixture_item(1), fixture_item(2, decision=2)
    b.meta["long"] = True
    monkeypatch.setattr(eval_run.grader, "iter_items", lambda **kwargs: iter([a, b]))
    monkeypatch.setattr(eval_run, "load_split", lambda: {"split": {i.decision_no: "dev" for i in (a, b)}})
    monkeypatch.setattr(models, "available", lambda: [models.REGISTRY[MODEL]])
    commits = iter([{"commit": "first", "dirty": True}, {"commit": "second", "dirty": False}])
    monkeypatch.setattr(eval_run, "_git_version", lambda: next(commits))

    def fake(spec, prompt, max_tokens=16000, *, retry=True):
        output = capsys.readouterr().out
        assert "끝남 0회" in output and "남음 1회" in output and "예상 비용 $" in output
        return providers.Completion("", MODEL, "refusal", 1, 2, 0, 0, 0.1, 0.001)

    monkeypatch.setattr(providers, "call", fake)
    args = ["eval", "--model", MODEL, "--tasks", "T1", "--per-task", "3", "--variants", "A", "--budget-usd", "1"]
    assert cli.main(args) == 0
    capsys.readouterr()
    assert cli.main(args) == 0
    assert "끝남 1회 · 남음 0회 · 예상 비용 $0.0000" in capsys.readouterr().out
    out, = tmp_path.iterdir()
    data = manifest(out)
    expected = dict(split="dev", tasks=["T1"], per_task=3, seed=20261125, exclude_long=True,
                    excluded_long_count=1, max_tokens=16000)
    assert {key: data[key] for key in expected} == expected
    assert data["git_commits"] == [{"commit": "first", "dirty": True}, {"commit": "second", "dirty": False}]
    assert len(rows(out)) == 1


def test_run_id_ignores_gold_and_item_order_but_tracks_max_tokens(monkeypatch, tmp_path):
    monkeypatch.setattr(eval_run, "RUNS_DIR", tmp_path)
    items = [fixture_item(1), fixture_item(2, decision=2)]
    plan = plan_run(MODEL, items)
    changed = replace(items[0], answer={"articles": ["40-1-4"]})
    assert plan_run(MODEL, [items[1], changed]).run_id == plan.run_id
    assert plan_run(MODEL, items, max_tokens=15000).run_id != plan.run_id


def test_run_id_changes_with_template_hash(monkeypatch, tmp_path):
    monkeypatch.setattr(eval_run, "RUNS_DIR", tmp_path)
    items = [fixture_item(1)]
    monkeypatch.setattr(eval_run.eval_prompts, "template_hash", lambda: "before")
    before = plan_run(MODEL, items)
    monkeypatch.setattr(eval_run.eval_prompts, "template_hash", lambda: "after")
    assert plan_run(MODEL, items).run_id != before.run_id


def test_eval_rescore_uses_current_gold_and_preserves_original_rows(monkeypatch, tmp_path):
    monkeypatch.setattr(eval_run, "RUNS_DIR", tmp_path)
    item = fixture_item(1)

    def fake(spec, prompt, max_tokens=16000, *, retry=True):
        return providers.Completion('{"articles":["40-1-8"]}', MODEL, "end_turn", 1, 2, 0, 0, 0.1, 0.001)

    monkeypatch.setattr(providers, "call", fake)
    out = run(plan_run(MODEL, [item], ("A",)), 1)
    original = (out / "results.jsonl").read_bytes()
    updated = replace(item, answer={"articles": ["40-1-4"]})
    monkeypatch.setattr(eval_run.grader, "iter_items", lambda **kwargs: iter([updated]))
    monkeypatch.setattr(providers, "call", lambda *a, **kw: pytest.fail("재채점은 API를 부르지 않습니다."))
    assert cli.main(["eval-rescore", str(out)]) == 0
    assert (out / "results.jsonl").read_bytes() == original and rows(out)[0]["score"]["correct"]
    assert eval_run.latest_results(out)[0]["score"]["correct"] is False
    assert json.loads((out / "rescored.jsonl").read_text())["score"]["correct"] is False


@pytest.mark.parametrize("changed", ["input", "prompt"])
def test_resume_and_rescore_reject_stale_rows_without_changing_run_id(monkeypatch, tmp_path, changed):
    monkeypatch.setattr(eval_run, "RUNS_DIR", tmp_path)
    item = fixture_item(1)
    fake = Mock(return_value=providers.Completion('{"articles":["40-1-8"]}', MODEL, "end_turn",
                                                  1, 25, 0, 0, 0.1, 0.001, reasoning_tokens=20))
    monkeypatch.setattr(providers, "call", fake)
    plan = plan_run(MODEL, [item], ("A",))
    out = run(plan, 1)
    first, = rows(out)
    assert first["reasoning_tokens"] == 20
    assert len(first["input_sha256"]) == len(first["prompt_sha256"]) == 64

    if changed == "input":
        # An input key can change even if the prompt builder never reads it.
        item = replace(item, input=dict(item.input, unused="changed"))
    else:
        build = eval_run.eval_prompts.build_prompt

        def revised(*args, **kwargs):
            prompt = build(*args, **kwargs)
            return replace(prompt, system=prompt.system + " 추가 지시.")

        monkeypatch.setattr(eval_run.eval_prompts, "build_prompt", revised)
    monkeypatch.setattr(eval_run.grader, "iter_items", lambda **kwargs: iter([item]))
    assert eval_run.rescore(out).read_text(encoding="utf-8") == ""
    resumed = plan_run(MODEL, [item], ("A",))
    assert resumed.run_id == plan.run_id
    assert run(resumed, 1) == out
    assert fake.call_count == 2
    latest = rows(out)[-1]
    assert first[f"{changed}_sha256"] != latest[f"{changed}_sha256"]
    assert eval_run.rescore(out).read_text(encoding="utf-8")
    run(resumed, 1)
    assert fake.call_count == 2


@pytest.mark.parametrize("time_source", ["created_at", "mtime"])
def test_backfill_legacy_hashes_is_repeatable_and_preserves_row_numbers(monkeypatch, tmp_path, time_source):
    item = fixture_item(1)
    monkeypatch.setattr(eval_run.grader, "iter_items", lambda **kwargs: iter([item]))
    monkeypatch.setattr(eval_run, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(eval_run, "ITEMS_DIR", tmp_path)
    fake = Mock(return_value=providers.Completion('{"articles":["40-1-8"]}', MODEL, "end_turn",
                                                  1, 2, 0, 0, 0.1, 0.001))
    monkeypatch.setattr(providers, "call", fake)
    plan = plan_run(MODEL, [item], ("A",))
    out = run(plan, 1)
    run_manifest = out / "manifest.json"
    run_manifest.write_text(json.dumps(dict(manifest(out), date="2026-11-25T01:00:00+00:00")), encoding="utf-8")
    item_manifest = tmp_path / "manifest.json"
    metadata = {"created_at": "2026-11-25T09:00:00+09:00"} if time_source == "created_at" else {}
    item_manifest.write_text(json.dumps(metadata), encoding="utf-8")
    mtime = "2026-11-25T02:00:00+00:00" if metadata else "2026-11-25T00:00:00+00:00"
    stamp = datetime.fromisoformat(mtime).timestamp()
    os.utime(item_manifest, (stamp, stamp))
    path = out / "results.jsonl"
    expected, = rows(out)
    legacy = {key: value for key, value in expected.items()
              if key not in ("input_sha256", "prompt_sha256", "reasoning_tokens")}
    legacy_bytes = eval_run._json_line(legacy)
    path.write_bytes(legacy_bytes)
    assert cli.main(["eval-backfill-hashes", str(out)]) == 0
    assert path.read_bytes() == legacy_bytes
    assert cli.main(["eval-backfill-hashes", str(out), "--write"]) == 0
    assert rows(out) == [expected]
    assert eval_run.backfill_hashes(out, write=True) == {"updated": 0, "missing": 0}
    assert json.loads(eval_run.rescore(out).read_text(encoding="utf-8"))["source_row"] == 1
    run(plan, 1)
    assert fake.call_count == 1


@pytest.mark.parametrize("time_source", ["created_at", "mtime"])
def test_backfill_rejects_item_manifest_newer_than_run(monkeypatch, tmp_path, time_source):
    monkeypatch.setattr(eval_run, "ITEMS_DIR", tmp_path)
    monkeypatch.setattr(eval_run.grader, "iter_items", lambda **kwargs: pytest.fail("문항 읽기 전에 거부해야 합니다."))
    item_manifest = tmp_path / "manifest.json"
    metadata = {"created_at": "2026-11-25T11:00:00+09:00"} if time_source == "created_at" else {}
    item_manifest.write_text(json.dumps(metadata), encoding="utf-8")
    mtime = "2026-11-25T00:00:00+00:00" if metadata else "2026-11-25T02:00:00+00:00"
    stamp = datetime.fromisoformat(mtime).timestamp()
    os.utime(item_manifest, (stamp, stamp))
    out = tmp_path / "old-run"
    out.mkdir()
    (out / "manifest.json").write_text('{"date": "2026-11-25T01:00:00+00:00"}', encoding="utf-8")
    path = out / "results.jsonl"
    legacy_bytes = b'{"task": "T1"}\n'
    path.write_bytes(legacy_bytes)
    for flags in ([], ["--write"]):
        with pytest.raises(SystemExit, match="문항 매니페스트가 평가 실행보다 나중"):
            cli.main(["eval-backfill-hashes", str(out), *flags])
        assert path.read_bytes() == legacy_bytes


def test_git_version_checks_only_kab(monkeypatch, tmp_path):
    import subprocess

    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.test",
                    "commit", "--allow-empty", "-qm", "base"], cwd=tmp_path, check=True)
    monkeypatch.setattr(eval_run.paths, "REPO", tmp_path)
    (tmp_path / "untracked.md").touch()
    assert eval_run._git_version()["dirty"] is False
    (tmp_path / "kab").mkdir()
    (tmp_path / "kab" / "changed.py").touch()
    assert eval_run._git_version()["dirty"] is True


def test_eval_cost_shows_provider_specific_token_ratios_for_selected_samples(monkeypatch, tmp_path):
    item = fixture_item(1)
    monkeypatch.setattr(eval_run.grader, "iter_items", lambda **kw: iter([item]))
    monkeypatch.setattr(eval_run, "load_split", lambda: {"split": {item.decision_no: "dev"}})
    monkeypatch.setattr(eval_run, "RUNS_DIR", tmp_path)
    prompt = eval_run.eval_prompts.build_prompt(item, "A")
    chars = len(prompt.system) + len(prompt.cached_prefix) + len(prompt.question)

    def fake(spec, prompt, **kwargs):
        multiplier = 1 if spec.provider == "anthropic" else 2
        return providers.Completion('{"articles":["40-1-8"]}', spec.model_id, "end_turn",
                                    chars * multiplier, 20, 0, 0, 0.1, 0.001)

    monkeypatch.setattr(providers, "call", fake)
    runs = [run(plan_run(model, [item], ("A",), per_task=1), 1, workers=1)
            for model in (MODEL, "gpt-6.1-terra")]
    out = tmp_path / "cost.md"
    assert cli.main(["eval-cost", *map(str, runs), "--out", str(out)]) == 0
    report = out.read_text(encoding="utf-8")
    assert "표본 실행의 캐시 적중률" in report
    for model, expected in ((MODEL, "1.000"), ("gpt-6.1-terra", "2.000")):
        line = next(line for line in report.splitlines() if line.startswith(f"| {model} |"))
        assert line.split("|")[-3].strip() == expected


def test_a_row_saved_before_its_item_was_masked_matches_the_as_run_prompt_only():
    # the release masks names the source left unmasked after the runs: the saved row keeps its as-run hashes
    item = Item('T1-2099-001-r01', 'T1', '의결2099-001', '2099-05-01', '가상회사',
                {'decision_date': '2099-05-01', 'respondent': '가상회사', 'facts': '가상회사 직원 홍길동은 입찰에 참여하였다.'},
                {'articles': ['40-1-8']}, {'split': 'dev'})
    row = dict(item_id=item.item_id, task='T1', decision_no=item.decision_no, variant='A', mode='closed')
    row.update(eval_run._row_fingerprints(row, item))
    masked_input = {**item.input, 'facts': item.input['facts'].replace('홍길동', '○○○')}
    masked = replace(item, input=masked_input, meta={**item.meta, 'masked_after_run': True,
                                                     'input_sha256_as_run': row['input_sha256'],
                                                     'prompt_sha256_as_run': [row['prompt_sha256']]})
    assert eval_run.current_prompt(row, {item.item_id: masked}) is not None
    assert eval_run.current_prompt(dict(row, prompt_sha256='0' * 64), {item.item_id: masked}) is None
    assert eval_run.current_prompt(row, {item.item_id: replace(masked, meta=item.meta)}) is None
    assert eval_run.current_prompt(row, {item.item_id: item}) is not None
