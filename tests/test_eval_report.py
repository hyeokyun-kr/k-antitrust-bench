import json
from math import sqrt
from dataclasses import replace

import pytest

from kab import cli, eval_report, eval_run, eval_selection
from test_eval_prompts import fixture_item
from kab.eval_report import cluster_se, paired_diff, summarize, unit_of, write_markdown
from kab.report import wilson


@pytest.fixture(autouse=True)
def empty_split(monkeypatch):
    monkeypatch.setattr(eval_report, "load_split", lambda: {"units": []})


def fake_rows(correct=0, wrong=0, parse_fail=0, refusal=0, error=0, variant="A"):
    rows = []
    counts = dict(correct=correct, wrong=wrong, parse_fail=parse_fail, refusal=refusal, error=error)
    for status, count in counts.items():
        for _ in range(count):
            n = len(rows)
            score = None if status in ("refusal", "error") else {
                "correct": status == "correct", "parse_fail": status == "parse_fail", "parts": {},
            }
            rows.append(dict(model_id="model-a", task="T2", mode="closed", variant=variant,
                             item_id=f"item-{n}", decision_no=f"의결2099-{n:03d}", split="dev",
                             score=score, stop_reason="refusal" if status == "refusal" else "end_turn",
                             error="실행 오류" if status == "error" else None, grade_error=None,
                             cost_usd=0.01))
    return rows


def fake_rows_by_variant(rates):
    return [row for variant, rate in rates.items()
            for row in fake_rows(correct=round(rate * 10), wrong=10 - round(rate * 10), variant=variant)]


def test_cluster_se_known_value():
    # 문항 평균은 0.5, 군집별 잔차합은 1과 -1이다.
    expected = sqrt(2 * (1**2 + (-1)**2)) / 4
    assert cluster_se([1, 1, 0, 0], ["a", "a", "b", "b"]) == pytest.approx(expected)


def test_cluster_se_unequal_clusters():
    assert cluster_se([1, 1, 1, 0], ["a", "a", "a", "b"]) == pytest.approx(0.375)


def test_cluster_se_single_cluster_is_unavailable(tmp_path):
    assert cluster_se([1, 0], ["a", "a"]) is None
    out = tmp_path / "r.md"
    write_markdown(summarize(fake_rows(correct=1)), out)
    report = out.read_text(encoding="utf-8")
    assert "의결서 묶음 단위 군집 표준오차(문항 가중)" in report
    assert "| — | [1 / 1] |" in report


def test_summary_counts_parse_fail_and_refusal_separately():
    s = summarize(fake_rows(correct=3, parse_fail=1, refusal=1))
    row = s[0]; assert (row["n"], row["parse_fail"], row["refusal"]) == (5, 1, 1)


def test_variant_mean_and_range():
    s = summarize(fake_rows_by_variant({"A": 0.5, "B": 0.7, "C": 0.6}))[0]
    assert abs(s["acc_mean"] - 0.6) < 1e-9 and (s["acc_min"], s["acc_max"]) == (0.5, 0.7)


def test_variant_mean_and_range_use_common_items_when_one_variant_is_short(tmp_path):
    rows = (fake_rows(correct=1, wrong=2, variant="A") + fake_rows(correct=2, variant="B")
            + fake_rows(correct=1, wrong=2, variant="C"))
    summary = summarize(rows)
    cell = summary[0]
    assert tuple(metric["n_items"] for metric in cell["variants"].values()) == (3, 2, 3)
    assert cell["variants"]["A"]["acc"] == pytest.approx(1 / 3)
    assert cell["acc"] == pytest.approx(4 / 9)
    assert cell["acc_mean"] == pytest.approx(2 / 3)
    assert (cell["acc_min"], cell["acc_max"]) == (0.5, 1.0)
    out = tmp_path / "r.md"
    write_markdown(summary, out)
    report = out.read_text(encoding="utf-8")
    assert cell["variant_mean"]["se"] == pytest.approx(1 / 3)
    assert cell["variant_mean"]["n_items"] == cell["variant_mean"]["n_decisions"] == 2
    assert "66.7% (Wilson 95%" in report
    assert "(50.0%~100.0%) · 불완전 | 33.3%p | [2 / 2]" in report
    assert "[3 / 3]<br>B" in report and "[2 / 2]<br>C" in report


def test_variant_mean_and_range_are_unavailable_without_common_items(tmp_path):
    rows = [fake_rows(correct=1, variant="A")[0],
            dict(fake_rows(wrong=1, variant="B")[0], item_id="other-item")]
    summary = summarize(rows)
    cell = summary[0]
    assert (cell["acc_mean"], cell["acc_min"], cell["acc_max"]) == (None, None, None)
    out = tmp_path / "r.md"
    write_markdown(summary, out)
    assert "| — · 불완전" in out.read_text(encoding="utf-8")


def test_pooled_wilson_uses_item_count():
    rows = (fake_rows(correct=1, wrong=1, variant="A") + fake_rows(wrong=2, variant="B")
            + fake_rows(correct=1, wrong=1, variant="C"))
    cell = summarize(rows)[0]
    assert (cell["n"], cell["n_items"], cell["n_correct"]) == (6, 2, 2)
    assert cell["wilson95"] == pytest.approx(wilson(2 / 3, 2))
    assert cell["answered"]["wilson95"] == pytest.approx(wilson(2 / 3, 2))
    assert cell["variants"]["A"]["wilson95"] == pytest.approx(wilson(1, 2))


def test_markdown_has_no_decision_numbers(tmp_path):
    write_markdown(summarize(fake_rows(correct=2)), tmp_path / "r.md")
    assert "의결20" not in (tmp_path / "r.md").read_text(encoding="utf-8")


def test_task_scores_use_all_questions_and_report_answered_accuracy():
    rows = fake_rows(correct=1, wrong=1, parse_fail=1, refusal=1, error=1)
    for row in rows:
        row["task"] = "T1"
    rows[0]["score"]["parts"] = {"exact": True, "mapped": True}
    rows[1]["score"]["parts"] = {"exact": False, "mapped": True}
    rows[2]["score"]["parts"] = {"exact": True, "mapped": True}
    rows.append(dict(fake_rows(correct=1)[0], item_id="grading-error", task="T1",
                     score=None, grade_error="채점 오류"))
    aggregate = summarize(rows)[0]
    assert aggregate["error"] == 2
    assert aggregate["parts"]["exact"]["acc"] == 1 / 6
    assert aggregate["parts"]["mapped"]["acc"] == 2 / 6
    assert aggregate["answered"]["acc"] == 1
    assert aggregate["acc_mean"] == 2 / 6
    assert aggregate["variants"]["A"]["wilson95"] is not None

    rows = fake_rows(correct=1, wrong=1, refusal=1)
    for row in rows:
        row["task"] = "T5syn"
    rows[0]["score"].update(parts=dict(base=True, after_adj1=True, after_adj2=True, final=True), log_dist=0)
    rows[1]["score"].update(parts=dict(base=True, after_adj1=False, after_adj2=False, final=False), log_dist=2)
    aggregate = summarize(rows)[0]
    assert aggregate["parts"]["base"]["acc"] == 2 / 3
    assert aggregate["parts"]["final"]["acc"] == 1 / 3
    assert aggregate["log_dist_median"] == 1


def test_pairs_match_item_variant_and_mode_in_split_units():
    rows = fake_rows(correct=2, wrong=1)
    peers = [dict(row, model_id="model-b", score=dict(row["score"], correct=False)) for row in rows]
    peers[2]["mode"] = "open"
    rows.extend(peers)
    rows.extend([dict(rows[0], variant="B"), dict(peers[0], variant="C")])
    split = {"units": [[rows[0]["decision_no"], rows[1]["decision_no"]]]}
    assert unit_of(rows[1]["decision_no"], split) == unit_of(rows[0]["decision_no"], split)
    assert unit_of(rows[2]["decision_no"], split) == rows[2]["decision_no"]
    diff = paired_diff(rows, "model-a", "model-b", "T2", split_file=split)
    assert (diff["n"], diff["n_items"], diff["n_decisions"], diff["n_clusters"]) == (2, 2, 2, 1)
    assert (diff["mean"], diff["se"]) == (1, None)


def test_paired_diff_uses_item_weighted_cluster_se():
    rows = fake_rows(correct=3, wrong=1)
    split = {"units": [[row["decision_no"] for row in rows[:3]]]}
    rows.append(dict(rows[0], variant="B"))
    peers = [dict(row, model_id="model-b", score=dict(row["score"], correct=False)) for row in rows]
    diff = paired_diff(rows + peers, "model-a", "model-b", "T2", split_file=split)
    assert (diff["n"], diff["n_items"], diff["mean"], diff["se"]) == (5, 4, 0.75, 0.375)


T2_ANSWER = {"start": "1999-01-03", "start_basis": "합의일", "end": "1999-02-28", "end_basis": "현장조사일"}


def _item_for(row):
    item = replace(fixture_item(row["task"]), item_id=row["item_id"], decision_no=row["decision_no"])
    return replace(item, answer=T2_ANSWER) if row["task"] == "T2" else item


def _run_folder(tmp_path, name, rows, **overrides):
    folder = tmp_path / name
    folder.mkdir()
    manifest = dict(run_id=name, model_id="model-a", mode="closed", split="dev", variants=["A"],
                    template_hash=eval_run.eval_prompts.template_hash(), planned_calls=len(rows),
                    seed=17, max_tokens=16000, effort="medium", excluded_long_count=7, exclude_long=True)
    manifest.update(overrides)
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    attempts = [dict(row, **eval_run._row_fingerprints(row, _item_for(row))) for row in rows]
    (folder / "results.jsonl").write_bytes(b"".join(map(eval_run._json_line, attempts)))
    return folder


def test_cli_marks_variant_with_no_recorded_items_in_incomplete_run(monkeypatch, tmp_path):
    row = fake_rows(correct=1)[0]
    monkeypatch.setattr(eval_run.grader, "iter_items", lambda **kw: iter([_item_for(row)]))
    run_dir = _run_folder(tmp_path, "run", [row], variants=["A", "B"], planned_calls=2)
    out = tmp_path / "report.md"
    assert cli.main(["eval-report", str(run_dir), "--out", str(out)]) == 0
    report = out.read_text(encoding="utf-8")
    assert "B — · — · [0 / 0]" in report
    assert "| — · 불완전" in report


def test_cli_uses_latest_matching_rescore_and_keeps_attempt_costs(monkeypatch, tmp_path):
    old = fake_rows(error=1)[0]
    latest = dict(fake_rows(wrong=1)[0], raw=json.dumps(T2_ANSWER) + " 숨길 원문과 피심인")
    other = dict(fake_rows(correct=1)[0], item_id="other", decision_no="의결2099-002")
    test = dict(other, item_id="test", decision_no="의결2099-003")
    rows = [old, latest, other, test]
    monkeypatch.setattr(eval_run.grader, "iter_items", lambda **kw: map(_item_for, rows))
    run_dir = _run_folder(tmp_path, "run", rows, planned_calls=3)
    rescored = [
        dict(item_id=latest["item_id"], variant="A", mode="closed", source_row=2,
             score=dict(latest["score"], correct=True), grade_error=None),
        dict(item_id=other["item_id"], variant="A", mode="closed", source_row=2,
             score=dict(other["score"], correct=False), grade_error=None),
    ]
    (run_dir / "rescored.jsonl").write_bytes(b"".join(map(eval_run._json_line, rescored)))
    monkeypatch.setattr(eval_report, "load_split",
                        lambda: {"split": {old["decision_no"]: "dev", other["decision_no"]: "dev",
                                           test["decision_no"]: "test"}, "units": []})
    out = tmp_path / "report.md"
    assert cli.main(["eval-report", str(run_dir), "--out", str(out)]) == 0
    report = out.read_text(encoding="utf-8")
    assert report.count("기준선 실행은 입력이 긴 문항") == 1 and "기록 없음" not in report
    assert "100.0%" in report and "Wilson" in report
    assert "[2 / 2]" in report and "$0.0300" in report
    assert "의결2099" not in report and "숨길 원문과 피심인" not in report


@pytest.mark.parametrize("command", ["eval-report", "eval-cost"])
@pytest.mark.parametrize(("extras", "message"), [
    ({"template_hash": "other-template"}, "template_hash"),
    ({"pilot_n": 100}, "비용 시험 또는 smoke"),
    ({"smoke": True}, "비용 시험 또는 smoke"),
])
def test_publication_rejects_incompatible_runs(tmp_path, command, extras, message):
    first = _run_folder(tmp_path, "baseline", [], per_task=45)
    second = _run_folder(tmp_path, "incompatible", [], **extras)
    with pytest.raises(SystemExit, match=message):
        cli.main([command, str(first), str(second), "--out", str(tmp_path / "report.md")])


@pytest.mark.parametrize(("overrides", "field"), [
    ({"effort": "medium"}, "effort"),
    ({"max_tokens": 8000}, "max_tokens"),
    ({"effort": "medium", "mode": "open"}, "effort"),
], ids=["gpt-none-vs-medium", "max-tokens", "across-modes"])
def test_read_runs_rejects_mixed_settings_for_same_model(tmp_path, overrides, field):
    settings = dict(model_id="gpt-6.1-sol", per_task=45, effort=None)
    old = _run_folder(tmp_path, "old-sample", [], **settings)
    new = _run_folder(tmp_path, "new-sample", [], **(settings | overrides))
    with pytest.raises(ValueError, match=rf"gpt-6\.1-sol.*{field}.*old-sample.*new-sample"):
        eval_selection.read_runs([old, new])


def test_publication_requires_explicit_runs_or_json_list(monkeypatch, tmp_path):
    config = tmp_path / "평가_실행목록.json"
    monkeypatch.setattr(eval_selection, "RUN_LIST", config)
    monkeypatch.setattr(eval_run, "RUNS_DIR", tmp_path)
    selected = _run_folder(tmp_path, "selected", [])
    _run_folder(tmp_path, "unselected", [])
    for command in ("eval-report", "eval-cost"):
        with pytest.raises(SystemExit, match="평가_실행목록.json"):
            cli.main([command])
    config.write_text(json.dumps(["selected"]), encoding="utf-8")
    assert [folder for folder, _ in eval_selection.read_runs([])] == [selected]
    config.write_text(json.dumps({"runs": ["selected"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="JSON 배열"):
        eval_selection.read_runs([])


def test_report_common_items_warns_and_lists_provenance(monkeypatch, tmp_path):
    full = fake_rows(correct=1, wrong=1)
    sampled = dict(full[1], model_id="model-b", score=dict(full[1]["score"], correct=True))
    monkeypatch.setattr(eval_run.grader, "iter_items", lambda **kw: map(_item_for, full))
    first = _run_folder(tmp_path, "full", full, date="2026-11-25T00:00:00+00:00", git_commit="abcdef12")
    second = _run_folder(tmp_path, "sample", [sampled], model_id="model-b", per_task=1, seed=42)
    out = tmp_path / "report.md"
    assert cli.main(["eval-report", str(first), str(second), "--out", str(out)]) == 0
    report = out.read_text(encoding="utf-8")
    common = report[:report.index("## 실행별 점수")]
    assert "**경고** 모델별 문항 집합이 다르" in common
    assert "| model-a | 전체 · 시드 17 | 0.0% (Wilson" in common
    assert "| model-b | 과제별 1문항 표본 · 시드 42 | 100.0% (Wilson" in common
    assert common.count("기준선 실행은 입력이 긴 문항") == 1 and "기록 없음" not in common
    assert "## 실행 목록" in report
    assert f'| full | {eval_run.eval_prompts.template_hash()} | abcdef12 | 2026-11-25T00:00:00+00:00 | medium | 16000 |' in report


def test_report_filters_stale_excluded_and_removed_items_and_prior_run_cost(monkeypatch, tmp_path):
    scored, wrong, stale, removed, excluded = fake_rows(correct=1, wrong=4)
    changed = dict(scored, score=wrong["score"], cost_usd=0.02)
    modified = _item_for(stale)
    modified.input["facts"] += "입력 변경"
    excluded_item = replace(_item_for(excluded), meta={"split": "dev", "excluded_by_review": ["excluded"]})
    items = [_item_for(scored), modified, excluded_item]
    monkeypatch.setattr(eval_run.grader, "iter_items", lambda **kw: iter(items))
    early = _run_folder(tmp_path, "early", [scored], date="2026-11-25T00:00:00+00:00")
    late = _run_folder(tmp_path, "late", [changed, stale, removed, excluded], date="2026-11-25T00:01:00+00:00")
    out = tmp_path / "report.md"
    assert cli.main(["eval-report", str(early), str(late), "--out", str(out)]) == 0
    report = out.read_text(encoding="utf-8")
    assert "0.0% (Wilson" in report
    score_line = next(line for line in report.splitlines() if line.startswith("| model-a | T2"))
    assert "| [1 / 1] | 1 |" in score_line and "$0.0200" in score_line
    assert "$0.0300" not in report
    assert "| 4/4 | 3 |" in report


@pytest.mark.parametrize("correct", [0, 34])
def test_single_variant_extreme_rate_has_wilson_without_range(tmp_path, correct):
    out = tmp_path / "report.md"
    write_markdown(summarize(fake_rows(correct=correct, wrong=34 - correct)), out)
    line = next(line for line in out.read_text(encoding="utf-8").splitlines() if "| model-a | T2" in line)
    assert line.split("|")[5].strip().startswith(f"{correct / 34:.1%} (Wilson 95%")
    assert line.split("|")[5].count("~") == 1


def test_report_marks_off_table_t3_items(monkeypatch, tmp_path):
    row = dict(fake_rows(correct=1)[0], task="T3L1")
    item = _item_for(row)
    item = replace(item, decision_date="2026-04-30", answer={"gravity": "중대", "base_rate_pct": 4})
    monkeypatch.setattr(eval_run.grader, "iter_items", lambda **kw: iter([item]))
    run_dir = _run_folder(tmp_path, "run", [row])
    out = tmp_path / "report.md"
    assert cli.main(["eval-report", str(run_dir), "--out", str(out)]) == 0
    report = out.read_text(encoding="utf-8")
    assert "공통 문항 중 구간 없이 정확 일치로 채점 † 1문항" in report
    assert "| 1문항 † |" in report and "| T3 구간 없음 |" in report
    assert "율까지 정확히 맞아야 정답이다(†)" in report
    # 각주는 옛 의결일 판 점검 기록(docs/T3_기준표_점검.md)으로 가지 않는다(† = 구간 없는 T3 문항)
    assert "† 정답 등급의 구간이 없어" in report and "T3_기준표_점검" not in report
    _assert_tables_are_rectangular(report)


def _assert_tables_are_rectangular(report):
    for block in report.split("\n\n"):
        rows = [line for line in block.splitlines() if line.startswith("|")]
        assert len({line.count(" | ") for line in rows}) <= 1, rows[:3]


def test_report_does_not_mark_t3_items_with_a_band(monkeypatch, tmp_path):
    row = dict(fake_rows(correct=1)[0], task="T3L1")
    band = {"version": "제2021-50호", "low": 3.0, "high": 10.5, "high_inclusive": False, "basis": "violation_end"}
    item = replace(_item_for(row), decision_date="2026-04-30", answer={"gravity": "중대", "base_rate_pct": 4},
                   meta={"split": "dev", "rate_band": band})
    monkeypatch.setattr(eval_run.grader, "iter_items", lambda **kw: iter([item]))
    out = tmp_path / "report.md"
    assert cli.main(["eval-report", str(_run_folder(tmp_path, "run", [row])), "--out", str(out)]) == 0
    report = out.read_text(encoding="utf-8")
    # † 문항이 없으면 †·'T3 구간 없음' 열·각주·채점 규칙의 † 문장이 모두 없다(빈 열 없이)
    assert "†" not in report and "T3 구간 없음" not in report and "T3_기준표_점검" not in report
    assert "기준율이 정답 등급의 고시 구간 안" in report
    assert "| 모델 | 과제 | 방식 |" in report and "| 확인된 비용 |\n" in report
    _assert_tables_are_rectangular(report)


def _t3_rows(parts_list, task="T3L1"):
    rows = []
    for n, parts in enumerate(parts_list):
        row = fake_rows(correct=1)[0]
        correct = parts["gravity"] and parts["base_rate_in_band"]
        rows.append(dict(row, task=task, item_id=f"t3-{n}", decision_no=f"의결2099-{n:03d}", run_id="run",
                         score={"correct": correct, "parse_fail": False, "parts": parts}))
    return rows


def test_t3_reports_in_band_score_with_exact_rate_as_reference(tmp_path):
    hit = {"gravity": True, "base_rate_in_band": True, "base_rate_exact": True}
    band_only = {"gravity": True, "base_rate_in_band": True, "base_rate_exact": False}
    miss = {"gravity": False, "base_rate_in_band": True, "base_rate_exact": True}
    rows = _t3_rows([hit, band_only, band_only, miss])
    summary = summarize(rows, split_file={})
    assert summary[0]["acc"] == .75
    assert summary[0]["parts"]["exact"]["acc"] == .25 and summary[0]["parts"]["gravity"]["acc"] == .75
    run = dict(run_id="run", model_id="model-a", mode="closed", template_hash="h", seed=17)
    common = list(eval_report._common_comparisons(rows, {}, [run]))
    out = tmp_path / "report.md"
    write_markdown(summary, out, common=common)
    report = out.read_text(encoding="utf-8")
    assert "| 모델 | 표집 설계 | 정답률 | 표준오차 | 문항·의결서 | 참고: 율까지 정확히 |" in report
    assert "| 75.0% (Wilson" in report and "| 25.0% (Wilson" in report
    assert "참고: 등급과 기준율까지 정확히" in report and "기준율이 정답 등급 구간 안" in report


def test_report_regrades_saved_responses_against_the_current_items(monkeypatch, tmp_path):
    # 검토 결과: 재채점 기록이 없는 옛 줄(구간 채점 전, 율 정확 일치로 오답)도 지금 문항으로 다시 채점한다.
    band = {"version": "제2017-21호", "low": 3.0, "high": 7.0, "high_inclusive": False, "basis": "violation_end"}
    row = dict(fake_rows(wrong=1)[0], task="T3L1", raw='{"gravity": "중대", "base_rate_pct": 4}',
               score={"correct": False, "parse_fail": False, "parts": {"gravity": True, "base_rate_pct": False}})
    item = replace(_item_for(row), answer={"gravity": "중대", "base_rate_pct": 5.0},
                   meta={"split": "dev", "rate_band": band})
    monkeypatch.setattr(eval_run.grader, "iter_items", lambda **kw: iter([item]))
    run_dir = _run_folder(tmp_path, "run", [row])
    out = tmp_path / "report.md"
    assert cli.main(["eval-report", str(run_dir), "--out", str(out)]) == 0
    report = out.read_text(encoding="utf-8")
    assert "이 보고서에서 다시 매긴 응답은 1개다(eval-rescore로 저장할 수 있음)." in report
    assert "| 100.0% (Wilson" in report
    # 머리말도 다시 채점한다고 적는다(재채점 기록의 점수를 쓴다고 적지 않음).
    assert "저장된 응답은 모두 지금 문항(정답·구간)으로 다시 채점한다." in report.split("\n## ")[0]
    assert "재채점 기록이 있으면 그 점수를 쓴다" not in report
    # 저장(재채점)한 점수가 지금 기준과 같으면 0개
    rescored = dict(item_id=row["item_id"], variant="A", mode="closed", source_row=1, grade_error=None,
                    score=json.loads(json.dumps(eval_run.asdict(eval_run.eval_tasks.score(item, row["raw"])))))
    (run_dir / "rescored.jsonl").write_bytes(eval_run._json_line(rescored))
    assert cli.main(["eval-report", str(run_dir), "--out", str(out)]) == 0
    assert "이 보고서에서 다시 매긴 응답은 0개다." in out.read_text(encoding="utf-8")


RUN_MANIFEST = dict(run_id="run", model_id="model-a", mode="closed", split="dev", variants=["A"],
                    template_hash=eval_run.eval_prompts.template_hash())


def _fingerprinted(row):
    return dict(row, **eval_run._row_fingerprints(row, _item_for(row)))


def test_current_scores_regrades_only_saved_responses_with_a_current_item(tmp_path):
    rows = [_fingerprinted(dict(fake_rows(wrong=1)[0], raw=json.dumps(T2_ANSWER))),   # 다시 채점: 맞음
            dict(fake_rows(error=1)[0], item_id="item-1"),                              # 응답 없음: 그대로
            _fingerprinted(dict(fake_rows(wrong=1)[0], item_id="gone", raw=json.dumps(T2_ANSWER)))]   # 문항 없음
    items = {row["item_id"]: _item_for(row) for row in rows[:2]}
    latest, changed = eval_run.current_scores(tmp_path, eval_run._latest_rows(rows), items, RUN_MANIFEST)
    assert latest[0]["score"]["correct"] is True and changed == {("item-0", "A", "closed")}
    assert latest[1] == rows[1] and latest[2]["score"] == rows[2]["score"]


def _stale(kind, row):
    """A saved row that is not admissible in the way an independent review reproduced (and split, variant)."""
    if kind == "input":                 # 문항 입력의 피심인 표시가 바뀜
        return row, {row["item_id"]: replace(_item_for(row), input=dict(_item_for(row).input, respondent="다른 표시"))}
    if kind == "prompt":                # 저장된 지시문 지문이 다름
        return dict(row, prompt_sha256="0" * 64), {row["item_id"]: _item_for(row)}
    if kind == "split":
        return dict(row, split="test"), {row["item_id"]: _item_for(row)}
    other = _fingerprinted(dict(row, variant="B"))   # manifest가 계획하지 않은 판(지문은 맞음)
    return other, {row["item_id"]: _item_for(row)}


@pytest.mark.parametrize("kind", ["input", "prompt", "split", "variant"])
def test_current_scores_leaves_rows_that_are_not_admissible(tmp_path, kind):
    # 독립 재검토: 함수 단독으로도 지문·분할·manifest 허용 판을 통과한 응답만 다시 채점한다.
    row, items = _stale(kind, _fingerprinted(dict(fake_rows(wrong=1)[0], raw=json.dumps(T2_ANSWER))))
    latest, changed = eval_run.current_scores(tmp_path, eval_run._latest_rows([row]), items, RUN_MANIFEST)
    assert latest == [row] and changed == set()
    assert not eval_run.admissible(row, items, None, RUN_MANIFEST)


def test_dev_run_rows_count_only_the_manifest_variants(tmp_path):
    # 독립 재검토의 재현: 같은 A행에 manifest의 variants만 ['B']로 바꾸면 A행이 남았다. 이제 0건.
    row = fake_rows(wrong=1)[0]
    run_dir = _run_folder(tmp_path, "run", [row])
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    items = {row["item_id"]: _item_for(row)}
    rows, *_ = eval_report._dev_run_rows(run_dir, manifest, {}, items)
    assert len(rows) == 1
    rows, _, dropped, rescored = eval_report._dev_run_rows(run_dir, dict(manifest, variants=["B"]), {}, items)
    assert rows == [] and dropped == 1 and rescored == 0


def test_report_marks_a_null_rate_band_as_no_band(monkeypatch, tmp_path):
    row = dict(fake_rows(correct=1)[0], task="T3L1")
    item = replace(_item_for(row), answer={"gravity": "중대", "base_rate_pct": 4}, meta={"split": "dev", "rate_band": None})
    monkeypatch.setattr(eval_run.grader, "iter_items", lambda **kw: iter([item]))
    run_dir = _run_folder(tmp_path, "run", [row])
    out = tmp_path / "report.md"
    assert cli.main(["eval-report", str(run_dir), "--out", str(out)]) == 0
    assert "공통 문항 중 구간 없이 정확 일치로 채점 † 1문항" in out.read_text(encoding="utf-8")


def test_t3_reference_exact_uses_old_part_name_for_unrescored_rows():
    rows = _t3_rows([{"gravity": True, "base_rate_in_band": True, "base_rate_exact": False}])
    rows[0]["score"]["parts"] = {"gravity": True, "base_rate_pct": True}
    assert summarize(rows, split_file={})[0]["parts"]["exact"]["acc"] == 1


# ---------------------------------------------------------------- T3 기준선과 등급 쏠림

def _band(low, high, inclusive=False):
    return {"version": "제2017-21호", "low": low, "high": high, "high_inclusive": inclusive, "basis": "violation_end"}


def _t3_items():
    from kab.items import Item
    golds = [("중대", 5.0, _band(3, 7)), ("중대", 5.0, _band(3, 7)), ("중대", 3.0, _band(3, 7)),
             ("매우중대", 10.0, _band(7, 10, True))]
    return {f"T3L1-b-r{n:02d}": Item(f"T3L1-b-r{n:02d}", "T3L1", f"의결2099-{n:03d}", "2099-01-01", "가",
                                     {}, {"gravity": g, "base_rate_pct": r}, {"split": "dev", "rate_band": b})
            for n, (g, r, b) in enumerate(golds)}


def _t3_answers(items, preds, model="model-a", mode="closed"):
    from dataclasses import asdict
    from kab import grader
    rows = []
    for (item_id, item), pred in zip(items.items(), preds):
        raw = json.dumps({"gravity": pred[0], "base_rate_pct": pred[1]}, ensure_ascii=False) if pred else "모름"
        score = asdict(grader.score(item, raw))
        rows.append(dict(model_id=model, task="T3L1", mode=mode, variant="A", item_id=item_id, run_id="run",
                         decision_no=item.decision_no, split="dev", score=score, stop_reason="end_turn", error=None,
                         grade_error=None, parsed={"gravity": pred[0], "base_rate_pct": pred[1]} if pred else None))
    return rows


def test_t3_baseline_is_the_most_frequent_dev_grade_and_its_most_frequent_rate():
    items = _t3_items()
    assert eval_report.t3_baseline(items.values(), "T3L1") == ("중대", 5.0)
    rows = _t3_answers(items, [("매우중대", 8), ("중대", 6), ("중대", 3), ("매우중대", 10)])
    run = dict(run_id="run", model_id="model-a", mode="closed", template_hash="h", seed=17)
    (common,) = list(eval_report._common_comparisons(rows, {}, [run], items=items))
    cells = common[-1]
    assert cells[0][0] == "model-a" and cells[0][2]["acc"] == .75
    assert cells[-1][0] == "기준선: 늘 중대 + 5%" and cells[-1][2]["acc"] == .75 and cells[-1][3]["acc"] == .5


def test_grade_bias_counts_predicted_against_gold_grades(tmp_path):
    items = _t3_items()
    rows = _t3_answers(items, [("매우중대", 8), ("중대", 6), None, ("매우 중대", 10)])
    bias = eval_report.grade_bias(rows, items)
    assert bias[("T3L1", "closed")]["model-a"] == {("중대", "매우중대"): 1, ("중대", "중대"): 1, ("중대", None): 1,
                                                   ("매우중대", "매우중대"): 1}
    out = tmp_path / "report.md"
    write_markdown(summarize(rows, split_file={}), out, bias=bias)
    report = out.read_text(encoding="utf-8")
    assert "## T3 등급 쏠림" in report
    assert ("| model-a | 1 / 0 / 0 / 0 | 1 / 1 / 0 / 1 | 0 / 0 / 0 / 0 | 2 / 1 / 0 / 1 | 1 / 3 / 0 |"
            in report)


def test_failure_breakdown_table(tmp_path):
    # 한 응답은 한 칸에만 든다: 오류·거부·파싱 실패·형식 오류·키 빠짐·틀림·맞음.
    rows = fake_rows(correct=2, wrong=3, parse_fail=1, refusal=1, error=1)
    for row in rows:
        row["task"] = "T1"
    for row in rows[:2]:
        row["score"]["parts"] = {"exact": False, "mapped": True}      # T1 주 점수는 mapped
    rows[2]["score"]["parts"] = {"exact": False, "mapped": False}
    rows[3]["score"].update(format_error=True, parts={"exact": False, "mapped": False})
    rows[4]["score"]["parts"] = {"exact": False, "mapped": False, "missing:articles": True}
    t5 = fake_rows(correct=1, wrong=1, variant="B")
    for row in t5:
        row.update(task="T5syn", mode="open", model_id="model-b")
    t5[0]["score"]["parts"] = dict(base=False, after_adj1=False, after_adj2=False, final=True,
                                   **{"missing:base": True})            # 최종액이 맞으면 맞음
    t5[1]["score"]["parts"] = dict(base=False, after_adj1=False, after_adj2=False, final=False,
                                   **{"missing:final": True})
    other_split = dict(t5[1], item_id="test-item", split="test")
    table = eval_report.failure_breakdown(rows + t5 + [other_split])
    assert table == [
        dict(model_id="model-a", task="T1", mode="closed", n=8, correct=2, wrong=1, missing=1,
             format_error=1, parse_fail=1, refusal=1, error=1),
        dict(model_id="model-b", task="T5syn", mode="open", n=2, correct=1, wrong=0, missing=1,
             format_error=0, parse_fail=0, refusal=0, error=0),
    ]
    out = tmp_path / "r.md"
    write_markdown(summarize(rows + t5), out, failures=table)
    report = out.read_text(encoding="utf-8")
    assert "## 틀린 까닭" in report
    assert "| model-a | T1 | 닫힌책 | 8 | 2 | 1 | 1 | 1 | 1 | 1 | 1 |" in report
    assert "| model-b | T5syn | 열린책 | 2 | 1 | 0 | 1 | 0 | 0 | 0 | 0 |" in report
    plain = tmp_path / "plain.md"
    write_markdown(summarize(rows), plain)
    assert "## 틀린 까닭" not in plain.read_text(encoding="utf-8")


def test_report_states_unscored_responses_and_sample_note(monkeypatch, tmp_path):
    rows = fake_rows(correct=1, wrong=1)
    gone = dict(rows[0], item_id="T1-2099-099-r18")
    monkeypatch.setattr(eval_run.grader, "iter_items", lambda **kw: map(_item_for, rows))
    folder = _run_folder(tmp_path, "full", rows + [gone], date="2026-11-25T00:00:00+00:00", git_commit="abcdef12")
    out = tmp_path / "report.md"
    assert cli.main(["eval-report", str(folder), "--out", str(out)]) == 0
    report = out.read_text(encoding="utf-8")
    assert "집계에서 빠진 응답은 모두 1개다(1개 실행의 1문항: T1-2099-099-r18)." in report
    assert "그중" not in report and "문항 세트에서 빠져" in report
    lines = eval_report._unscored_note([dict(stale_calls=0, absent_items=[])])
    assert lines == []
    assert eval_report._long_note([dict(exclude_long=False)]) is None
    assert eval_report._long_note([dict(exclude_long=True)], 32) == (
        "기준선 실행은 입력이 긴 문항 32개를 뺐다(평가 비용 보고서와 같은 기준).")
    assert eval_report._sample_note([dict(per_task=45)], 12).count("12건") == 1
    assert eval_report._sample_note([dict(per_task=None)], 12) is None and eval_report._sample_note([dict(per_task=45)], 0) is None


def test_unscored_note_names_one_reason_once():
    ids = ["T3L1-2099-001-r18", "T3L2-2099-001-r18"]
    gone = [dict(stale_calls=2, absent_items=ids) for _ in range(3)]
    assert eval_report._unscored_note(gone) == [
        "", "집계에서 빠진 응답은 모두 6개다(3개 실행에서 2문항씩: T3L1-2099-001-r18, T3L2-2099-001-r18). "
            "그 문항이 검토 뒤 문항 세트에서 빠져 지금 문항이 없으므로 저장된 응답을 채점하지 않았다."]
    uneven = [dict(stale_calls=1, absent_items=ids[:1]), dict(stale_calls=2, absent_items=ids)]
    assert "2개 실행에서 1~2문항씩: " in eval_report._unscored_note(uneven)[1]
    stale = [dict(stale_calls=4, absent_items=[])]
    assert eval_report._unscored_note(stale) == [
        "", "집계에서 빠진 응답은 모두 4개다. 지금 문항·지시문과 입력·지시문 해시가 달라 채점하지 않았다."]
    mixed = eval_report._unscored_note(gone[:1] + [dict(stale_calls=3, absent_items=[])])
    assert mixed == [
        "", "집계에서 빠진 응답은 모두 5개다. 그중 2개(1개 실행의 2문항: T3L1-2099-001-r18, T3L2-2099-001-r18)는 "
            "저장된 응답이 있지만 그 문항이 검토 뒤 문항 세트에서 빠져 지금 문항이 없으므로 채점하지 않았다. "
            "나머지 3개는 지금 문항·지시문과 입력·지시문 해시가 달라 채점하지 않았다."]


def test_unscored_note_counts_calls_of_items_gone_in_every_variant(monkeypatch, tmp_path):
    rows = [dict(row, variant=variant) for variant in ("B", "C") for row in fake_rows(correct=1, wrong=1)]
    gone = [dict(row, item_id="T1-2099-099-r18") for row in rows[:1] + rows[2:3]]
    monkeypatch.setattr(eval_run.grader, "iter_items", lambda **kw: map(_item_for, rows[:2]))
    folder = _run_folder(tmp_path, "bc", rows + gone, variants=["B", "C"], date="2026-11-25T00:00:00+00:00",
                         git_commit="abcdef12")
    out = tmp_path / "report.md"
    assert cli.main(["eval-report", str(folder), "--out", str(out)]) == 0
    report = out.read_text(encoding="utf-8")
    assert "집계에서 빠진 응답은 모두 2개다(1개 실행의 1문항: T1-2099-099-r18)." in report
    assert "나머지" not in report and "해시가 달라" not in report.split("집계에서 빠진 응답", 1)[1].split("\n", 1)[0]
    mixed = eval_report._unscored_note([dict(stale_calls=3, absent_items=["T1-2099-099-r18"], absent_calls=2)])
    assert mixed[1].startswith("집계에서 빠진 응답은 모두 3개다. 그중 2개(1개 실행의 1문항: T1-2099-099-r18)는 ")
    assert mixed[1].endswith("나머지 1개는 지금 문항·지시문과 입력·지시문 해시가 달라 채점하지 않았다.")


def test_t3_samples_count_stated_grades_and_the_l1_l2_overlap(tmp_path):
    from dataclasses import replace
    items = _t3_items()
    first = list(items)[0]
    items[first] = replace(items[first], answer={"gravity": "중대", "base_rate_pct": 5.0},
                           meta={**items[first].meta, "stated_gravity": "매우중대", "gravity_from_rate": True})
    rows = _t3_answers(items, [("중대", 5), ("중대", 5), ("중대", 3), ("매우중대", 10)])
    l2 = {}
    for n, (item_id, item) in enumerate(list(items.items())[:3]):
        other = replace(item, item_id=item_id.replace("T3L1", "T3L2"), task="T3L2",
                        respondent="가" if n < 2 else "나")
        l2[other.item_id] = other
    l2_rows = [dict(row, task="T3L2", item_id=row["item_id"].replace("T3L1", "T3L2")) for row in rows[:3]]
    samples = eval_report.t3_samples(rows + l2_rows, {**items, **l2})
    g = samples["grades"][("T3L1", "closed")]
    assert g["n"] == 4 and g["relabelled"] == 1
    assert g["stated"] == {"중대": 2, "매우중대": 2}
    assert samples["overlap"] == {"closed": {"decisions": 3, "pairs": 2}}
    out = tmp_path / "report.md"
    all_rows = rows + l2_rows
    write_markdown(summarize(all_rows, split_file={}), out, bias=eval_report.grade_bias(all_rows, {**items, **l2}),
                   samples=samples)
    report = out.read_text(encoding="utf-8")
    assert "의결서 문장에 적힌 등급으로 세면 이 4문항은 매/중/약 2 / 2 / 0이고" in report
    assert "같은 의결은 3건, 같은 의결·피심인은 2쌍만 겹친다" in report


def test_t3_samples_count_how_the_band_version_was_found(tmp_path):
    from dataclasses import replace
    items = _t3_items()
    bases = ["listed", "violation_end", "decision_date", "decision_date"]
    versions = ["v1", "v1", "v1, v2", "v2"]
    for (item_id, item), basis, version in zip(list(items.items()), bases, versions):
        band = dict(item.meta["rate_band"], basis=basis, version=version)
        items[item_id] = replace(item, meta={**item.meta, "rate_band": band,
                                             **({"band_ambiguous": True} if "," in version else {})})
    rows = _t3_answers(items, [("중대", 5), ("중대", 5), ("중대", 3), ("매우중대", 10)])
    samples = eval_report.t3_samples(rows, items)
    assert samples["bands"]["T3L1"] == {"n": 4, "listed": 1, "violation_end": 1, "decision_date": 2, "none": 0,
                                        "several": {"decision_date": 1}, "ambiguous": {"decision_date": 1}}
    out = tmp_path / "report.md"
    write_markdown(summarize(rows, split_file={}), out, bias=eval_report.grade_bias(rows, items), samples=samples)
    report = out.read_text(encoding="utf-8")
    assert ("T3L1 개발 문항 4개의 정답 구간을 정한 고시 판은 의결서에서 읽어 판 지정 목록에 적은 판이 1개, "
            "확정된 위반 종료일과 의결일로 부칙이 고른 한 판이 1개, 의결일만으로 부칙이 고를 수 있는 판 모두가 2개다") in report
    assert ("판이 둘 이상인 1개(의결일만으로 정한 판 1개)는 그 판들의 등급 구간이 겹치는 부분을 쓰며, "
            "판마다 구간이 다른 것은 1개(의결일만으로 정한 판 1개)다") in report
