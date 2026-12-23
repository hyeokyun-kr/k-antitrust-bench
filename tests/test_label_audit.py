import json
from dataclasses import replace
from pathlib import Path

import pytest

from kab import cli, label_audit
from kab.reconcile import FinalField
from test_eval_prompts import fixture_item


@pytest.fixture(autouse=True)
def no_real_split(monkeypatch):
    monkeypatch.setattr(label_audit, "load_split", lambda: {})


def make(n, task="T1", unit_of_no=lambda i: f"의결2020-{i:03d}", split="dev"):
    base = fixture_item(task)
    return [replace(base, item_id=f"{task}-{i:03d}", decision_no=unit_of_no(i), meta={"split": split})
            for i in range(n)]


def test_sample_is_reproducible():
    items = make(40)
    a = [i.item_id for i in label_audit.sample_items(items, per_task=10, seed="s1")]
    b = [i.item_id for i in label_audit.sample_items(list(reversed(items)), per_task=10, seed="s1")]
    assert a == b and len(a) == 10
    assert a != [i.item_id for i in label_audit.sample_items(items, per_task=10, seed="s2")]


def test_sample_skips_dropped_and_test_split():
    items = make(10) + make(3, split="test", unit_of_no=lambda i: f"의결2021-{i:03d}")
    items = [replace(i, item_id=i.item_id + "x") if i.meta["split"] == "test" else i for i in items]
    out = label_audit.sample_items(items, per_task=50, drop={"의결2020-000", "의결2020-001"})
    ids = {i.decision_no for i in out}
    assert "의결2020-000" not in ids and "의결2020-001" not in ids
    assert len(out) == 8 and all(i.meta["split"] == "dev" for i in out)


def test_sample_caps_per_unit():
    items = make(20, unit_of_no=lambda i: f"의결2020-{i % 2:03d}")
    out = label_audit.sample_items(items, per_task=30)
    assert len(out) == 6
    split_file = {"units": [["의결2020-000", "의결2020-001"]]}
    out = label_audit.sample_items(items, per_task=30, split_file=split_file)
    assert len(out) == 3


def row(i, v, **kw):
    base = {"item_id": i, "verdict": v, "field": None, "correct_value": None, "page": None,
            "quote": None, "note": ""}
    if v == "extract_error":
        base.update(field="f", correct_value="v", page=1, quote="가" * 40)
    return {**base, **kw}


def test_summarize_uses_adjudication():
    c = [row("T1-1", "ok"), row("T1-2", "extract_error"), row("T1-3", "ok")]
    x = [row("T1-1", "ok"), row("T1-2", "ok"), row("T1-3", "ok")]
    s = label_audit.summarize(c, x, [])
    assert s["T1"]["pending"] == 1 and s["T1"]["extract_error"] == 0
    s = label_audit.summarize(c, x, [row("T1-2", "extract_error")])
    assert s["T1"]["pending"] == 0 and s["T1"]["extract_error"] == 1
    assert s["T1"]["agreement"] == 2 / 3 and s["T1"]["n"] == 3


def test_extract_rate_counts_only_extract_error():
    c = [row("T2-1", "underdetermined"), row("T2-2", "extract_error"), row("T2-3", "multiple_answers"),
         row("T2-4", "ok")]
    s = label_audit.summarize(c, [dict(r) for r in c], [])["T2"]
    assert s["underdetermined"] == 1 and s["multiple"] == 1 and s["extract_error"] == 1
    assert s["extract_rate"] == 0.25
    lo, hi = s["extract_wilson95"]
    assert 0 < lo < 0.25 < hi < 1


def test_write_packets(tmp_path):
    item = fixture_item("T1")
    item = replace(item, respondent="가상회사", item_id="T1-9", decision_no="의결2020-009")
    text = "=== p.1 ===\n머리말\n=== p.2 ===\n피심인의 행위는 법 제40조 제1항 제8호에 위반된다."
    ff = [FinalField("의결2020-009", "가상회사", "articles", ["40-1-8"], "auto",
                     "법 제40조 제1항 제8호에 위반된다")]
    label_audit.write_packets([item], {"의결2020-009": type("D", (), {"text": text})()}, ff, tmp_path)
    p = json.loads((tmp_path / "packets.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert p["gold_evidence"][0]["field"] == "articles" and p["gold_evidence"][0]["page"] == 2
    assert "models" not in p
    assert (tmp_path / "inputs" / "T1-9.txt").read_text(encoding="utf-8").strip()
    assert (tmp_path / "texts" / "의결2020-009.txt").read_text(encoding="utf-8") == text
    assert (tmp_path / "batches" / "B1.txt").read_text(encoding="utf-8").split() == ["T1-9"]
    assert (tmp_path / "results" / "claude").is_dir() and (tmp_path / "results" / "codex").is_dir()


def test_report_without_results(tmp_path, monkeypatch):
    out = tmp_path / "audit"
    out.mkdir()
    (out / "packets.jsonl").write_text(
        json.dumps({"item_id": "T1-1", "task": "T1", "decision_no": "의결2020-001"}) + "\n", encoding="utf-8")
    doc = tmp_path / "label_audit.md"
    assert cli.main(["label-audit-report", "--dir", str(out), "--out", str(doc)]) == 0
    text = doc.read_text(encoding="utf-8")
    assert "T1" in text and "의결2020-001" not in text


def test_report_runs_in_a_public_clone_without_the_private_lists(tmp_path, monkeypatch):
    # a public clone has no private drop list and none of the removed decisions' items: nothing to leave out
    from kab import release
    monkeypatch.setattr(release, "RELEASE_DATA", tmp_path / "absent")
    out = tmp_path / "audit"
    out.mkdir()
    (out / "packets.jsonl").write_text(
        json.dumps({"item_id": "T1-1", "task": "T1", "decision_no": "의결2020-001"}) + "\n", encoding="utf-8")
    doc = tmp_path / "label_audit.md"
    assert cli.main(["label-audit-report", "--dir", str(out), "--out", str(doc)]) == 0
    (tmp_path / "partial").mkdir()
    (tmp_path / "partial" / "drop_manual.json").write_text('{"decisions": []}', encoding="utf-8")
    monkeypatch.setattr(release, "RELEASE_DATA", tmp_path / "partial")
    with pytest.raises((ValueError, SystemExit)):
        cli.main(["label-audit-report", "--dir", str(out), "--out", str(doc)])


def test_sample_default_loads_split(monkeypatch):
    items = make(20, unit_of_no=lambda i: f"의결2020-{i % 2:03d}")
    monkeypatch.setattr(label_audit, "load_split", lambda: {"units": [["의결2020-000", "의결2020-001"]]})
    assert len(label_audit.sample_items(items, per_task=30)) == 3


def test_summarize_validates_results():
    packets = [{"item_id": "T1-1", "task": "T1"}, {"item_id": "T1-2", "task": "T1"}]
    ok = [row("T1-1", "ok")]
    with pytest.raises(ValueError):
        label_audit.summarize([row("T1-1", "multiple")], ok, [], packets)
    with pytest.raises(ValueError):
        label_audit.summarize([row("T1-9", "ok")], ok, [], packets)
    with pytest.raises(ValueError):
        label_audit.summarize([row("T1-1", "ok"), row("T1-1", "ok")], ok, [], packets)
    with pytest.raises(ValueError):   # extract_error without field/correct_value/page/quote
        label_audit.summarize([row("T1-1", "extract_error", field=None, correct_value=None, page=None,
                                   quote=None)], ok, [], packets)
    with pytest.raises(ValueError):   # quote too short
        label_audit.summarize([row("T1-1", "extract_error", field="articles", correct_value=["1"], page=2,
                                   quote="짧음")], ok, [], packets)
    good = row("T1-1", "extract_error", field="articles", correct_value=["1"], page=2, quote="가" * 40)
    assert label_audit.summarize([good], ok, [], packets)["T1"]["pending"] == 2


def test_packet_carries_derivation_flags(tmp_path):
    t3 = replace(fixture_item("T3L1"), item_id="T3L1-9", decision_no="의결2020-009",
                 answer={"gravity": "중대", "base_rate_pct": 8},
                 meta={"split": "dev", "stated_gravity": "매우중대", "gravity_from_rate": True})
    t5 = replace(fixture_item("T5syn"), item_id="T5syn-9", decision_no="의결2020-009",
                 answer={"base": 1, "final": 2, "base_alt": [1]},
                 meta={"split": "dev", "synthetic_sales": True, "synthetic_base_fixed": False})
    label_audit.write_packets([t3, t5], {"의결2020-009": "=== p.1 ===\n본문"}, [], tmp_path)
    rows = {json.loads(x)["item_id"]: json.loads(x)
            for x in (tmp_path / "packets.jsonl").read_text(encoding="utf-8").splitlines()}
    assert rows["T3L1-9"]["derivation"] == {"stated_gravity": "매우중대", "gravity_from_rate": True}
    assert rows["T5syn-9"]["derivation"] == {"synthetic_sales": True}
    assert "base_alt" not in rows["T5syn-9"]["gold"] and rows["T5syn-9"]["accepted_alternatives"] == {"base_alt": [1]}


def test_evidence_has_no_source(tmp_path):
    item = replace(fixture_item("T1"), item_id="T1-9", decision_no="의결2020-009", respondent="가상회사")
    ff = [FinalField("의결2020-009", "가상회사", "articles", ["40-1-8"], "resolved", "제8호")]
    label_audit.write_packets([item], {"의결2020-009": "=== p.1 ===\n제8호"}, ff, tmp_path)
    ev = json.loads((tmp_path / "packets.jsonl").read_text(encoding="utf-8"))["gold_evidence"]
    assert ev and all("source" not in e for e in ev)


def test_instruction_example_is_not_a_real_item():
    text = (Path(label_audit.__file__).parent / "prompts" / "label_audit_v1.md").read_text(encoding="utf-8")
    assert "T2-2016-083" not in text and "0000-000" in text
    assert "label_audit/` 밖의 파일은 열지 않는다" in text and "`사유문구없음`" in text


def test_t3_packet_carries_rate_band(tmp_path):
    band = {"version": "제2015-14호", "low": 7.0, "high": 10.0, "high_inclusive": True, "basis": "decision_date"}
    t3 = replace(fixture_item("T3L1"), item_id="T3L1-8", decision_no="의결2020-008",
                 answer={"gravity": "중대", "base_rate_pct": 8}, meta={"split": "dev", "rate_band": band})
    label_audit.write_packets([t3], {"의결2020-008": "=== p.1 ===\n본문"}, [], tmp_path)
    row_ = json.loads((tmp_path / "packets.jsonl").read_text(encoding="utf-8"))
    assert row_["derivation"]["rate_band"]["low"] == 7.0


def test_instructions_lack_old_wrong_phrase():
    text = (Path(label_audit.__file__).parent / "prompts" / "label_audit_v1.md").read_text(encoding="utf-8")
    assert "하루를 더한" not in text and "정답 `start_basis_alt`" not in text


# ---------------------------------------------------------------- 감사 보고서: 감사 방법·입력 결함·안 정해짐·고친 것

def test_method_counts_rereads_every_disagreement_and_error_claim():
    c = [row("T1-1", "ok"), row("T1-2", "ok"), row("T1-3", "underdetermined"), row("T1-4", "ok")]
    x = [row("T1-1", "ok"), row("T1-2", "extract_error"), row("T1-3", "ok"), row("T1-4", "ok")]
    m = label_audit.method_counts(c, x, [row("T1-2", "ok"), row("T1-3", "ok")])
    assert m == {"items": 4, "disagreements": 2, "extract_error_claims": 1, "reread": 2, "adjudicated": 2,
                 "reread_not_adjudicated": 0}
    assert label_audit.method_counts(c, x, [row("T1-2", "ok")])["reread_not_adjudicated"] == 1


def t2(item_id, basis, alt=None, split="dev", no="의결2098-001", who="가"):
    answer = {"start": "2020-01-01", "start_basis": "합의일", "end": "2020-02-01", "end_basis": basis}
    if alt:
        answer["end_basis_alt"] = alt
    return replace(fixture_item("T2"), item_id=item_id, decision_no=no, respondent=who, answer=answer,
                   meta={"split": split})


def t4(item_id, alt, split="dev", no="의결2098-002", who="나"):
    rows = [{"code": "시장경제여건악화", "direction": "-", "pct": 10.0}]
    answer = {"adj1": [], "adj2": [], "final_adj": rows}
    if alt:
        answer["final_adj_alt"] = [[dict(rows[0], code="부당이득미미")]]
    return replace(fixture_item("T4"), item_id=item_id, decision_no=no, respondent=who, answer=answer,
                   meta={"split": split})


def test_fix_counts_by_cause_and_sample():
    items = [t2("T2-a", "실행종료일", ["기타"]), t2("T2-b", "실행종료일", ["기타"]),
             t2("T2-c", "실행종료일", ["기타"], split="test"), t2("T2-d", "기타", ["합의파기일"]),
             t2("T2-e", "실행종료일"), t2("T2-f", "현장조사일"),
             t4("T4-a", True), t4("T4-b", True, split="test", who="다"), t4("T4-c", True, who="라"), t4("T4-d", False)]
    designated = {("의결2098-002", "나"), ("의결2098-002", "다")}       # 라: an earlier designation, not this audit's
    fixes = label_audit.fix_counts(items, {"T2-a", "T2-d", "T4-a"}, designated)
    assert fixes == {"A": {"in_sample": 1, "dev_outside": 1, "test": 1},
                     "B": {"in_sample": 1, "dev_outside": 0, "test": 0},
                     "C": {"in_sample": 1, "dev_outside": 0, "test": 1}}


def test_t5_version_counts_use_the_listed_then_the_decision_definition():
    def t5(item_id, version, split="dev", no="의결2098-003", who="가"):
        return replace(fixture_item("T5orig"), item_id=item_id, decision_no=no, respondent=who,
                       input=dict(fixture_item("T5orig").input, rules_version=version), meta={"split": split})
    items = [t5("T5orig-1", "제2024-21호"), t5("T5orig-2", "제2021-50호", no="의결2098-004"),
             t5("T5orig-3", "제2017-21호", split="test", no="의결2098-005"), t5("T5orig-4", "제2017-21호", no="의결2098-006"),
             t5("T5orig-5", "제2015-14호", split="test", no="의결2098-007")]
    listed = {("의결2098-003", ""): ("제2021-50호",)}
    texts = {"의결2098-004": "과징금 부과 세부기준 등에 관한 고시(2021. 12. 29. 공정거래위원회 고시 제2021-50호로 "
                             "개정된 것, 이하 ‘과징금고시’라 한다)",
             "의결2098-005": "33) 2016. 12. 30. 공정거래위원회 고시 제2016-22호로 개정된 것을 말하며, 이하 ‘과징금 고시’라 한다.",
             "의결2098-006": "고시 제2015-4호로 개정된 것, 이하 ‘과징금고시’라 한다",      # 없는 판(오기): 모름
             # 보관은 했지만 계산기에 없는 판: 다르다고는 세되 같은지 다시 계산하지 못한다
             "의결2098-007": "공정거래위원회 고시 제2010-9호로 개정된 것, 이하 ‘과징금고시’라 한다"}
    got = label_audit.t5_version_counts(items, listed, texts)
    assert got == {"dev": {"items": 3, "known_listed": 1, "known_text": 1, "differs": 1, "differs_same_steps": 1,
                           "differs_uncomputable": 0, "uncomputable_versions": []},
                   "test": {"items": 2, "known_listed": 0, "known_text": 2, "differs": 2, "differs_same_steps": 1,
                            "differs_uncomputable": 1, "uncomputable_versions": ["제2010-9호"]}}


def test_same_steps_sees_a_version_that_changes_the_amount():
    base = fixture_item("T5syn")
    up = [{"code": "기타", "direction": "+", "pct": 150.0}]       # 1차 조정 상한: 제2016-22호 없음, 제2017-21호 100%
    item = replace(base, input=dict(base.input, rules_version="제2017-21호", law_regime="old19", adj1=up))
    assert not label_audit._same_steps(item, ("제2016-22호",))
    assert label_audit._same_steps(item, ("제2017-21호",))
    assert label_audit._same_steps(replace(item, input=dict(item.input, adj1=[])), ("제2016-22호",))
    # 계산기에 없는 판은 같다고도 다르다고도 하지 않는다(빈 비교를 '같음'으로 세지 않기)
    assert label_audit._same_steps(item, ("제1999-1호",)) is None
    assert label_audit._same_steps(item, ("제2010-9호",)) is None
    assert label_audit._same_steps(item, ("제2017-21호", "제1999-1호")) is None


def test_version_defects_are_recomputed_under_the_decisions_version():
    base = fixture_item("T5syn")
    up = [{"code": "기타", "direction": "+", "pct": 150.0}]
    a = replace(base, item_id="T5syn-a", input=dict(base.input, rules_version="제2017-21호", law_regime="old19", adj1=up))
    b = replace(a, item_id="T5syn-b", input=dict(a.input, adj1=[]))
    rows = [{"item_id": i, "field": "rules_version", "text_value": "제2016-22호"} for i in ("T5syn-a", "T5syn-b")]
    old = {"item_id": "T5syn-b", "field": "rules_version", "text_value": "제2010-9호"}
    assert label_audit.version_defects_same_steps(rows + [{"item_id": "T5syn-a", "field": "rounding_unit_krw"}, old],
                                                  [a, b]) == (1, 1, 3)


def details_example():
    return {"method": {"items": 190, "disagreements": 32, "extract_error_claims": 7, "reread": 32, "adjudicated": 32,
                       "reread_not_adjudicated": 0},
            "defects": {"rules_version": 6}, "version_defects_same_steps": (6, 0, 6),
            "t5_versions": {"dev": {"items": 86, "known_listed": 23, "known_text": 31, "differs": 20,
                                    "differs_same_steps": 20, "differs_uncomputable": 0, "uncomputable_versions": []},
                            "test": {"items": 230, "known_listed": 7, "known_text": 150, "differs": 22,
                                     "differs_same_steps": 6, "differs_uncomputable": 15,
                                     "uncomputable_versions": ["제2010-9호"]}},
            "fixes": {"A": {"in_sample": 3, "dev_outside": 2, "test": 100},
                      "B": {"in_sample": 3, "dev_outside": 0, "test": 3},
                      "C": {"in_sample": 6, "dev_outside": 26, "test": 46}}}


def test_report_has_method_defects_underdetermined_and_fixes():
    c = [row("T3L1-1", "underdetermined"), row("T2-1", "multiple_answers")]
    summary = label_audit.summarize(c, [dict(r) for r in c], [])
    text = label_audit.report_markdown(summary, details_example())
    for heading in ("## 감사 방법", "## 입력 결함", "## 안 정해짐", "## 고친 것"):
        assert heading in text
    assert "Claude Opus 5.5" in text and "gpt-6.2-astra" in text and "판단이 반반이면 정답을 의심하는 쪽" in text
    assert "32" in text and "rules_version" in text and "42개다" in text
    assert "다시 계산할 수 있는 것은 27개이고, 그중 단계 금액이 같은 것은 26개다" in text
    assert "15개는 계산기에 없는 판(제2010-9호)이라 다시 계산하지 못했다" in text
    assert "같은 것이 6/6개다. 정답에 주는 영향은 없다" in text
    assert "| A |" in text and "| 3 | 2 | 100 | 105 |" in text and "| C |" in text and "| 6 | 26 | 46 | 78 |" in text
    assert "10%" in text and "다시 재지 않았다" in text
    assert "의결20" not in text
    # details 없이도 표만 그대로
    assert "## 고친 것" not in label_audit.report_markdown(summary)


def test_report_says_an_ai_model_adjudicated_and_gives_no_pooled_interval():
    c = [row("T1-1", "ok"), row("T2-1", "ok")]
    text = label_audit.report_markdown(label_audit.summarize(c, [dict(r) for r in c], []), details_example())
    assert "직접 읽고" not in text and "AI 모델이 원문을 다시 읽어 최종 판정했다" in text
    total = next(line for line in text.splitlines() if line.startswith("| 전체 |"))
    assert total.endswith("| 0.0% | — | |") and "단순 무작위 표본으로 볼 수 없으므로" in text
    method = text.split("## 감사 방법", 1)[1].split("##", 1)[0]
    assert "AI 모델이 원문으로 다시 읽어 최종 판정했다" in method


def test_report_does_not_call_uncomputable_versions_the_same():
    summary = label_audit.summarize([row("T5syn-1", "ok")], [row("T5syn-1", "ok")], [])
    d = details_example()
    d["version_defects_same_steps"] = (4, 2, 6)
    text = label_audit.report_markdown(summary, d)
    assert "같은 것이 4/6개" in text and "2개는 계산기에 없는 판이라 다시 계산하지 못했다" in text
    assert "정답에 주는 영향은 없다" not in text


def test_report_cli_writes_the_new_sections(tmp_path, monkeypatch):
    out = tmp_path / "audit"
    (out / "results" / "claude").mkdir(parents=True)
    (out / "results" / "codex").mkdir(parents=True)
    (out / "packets.jsonl").write_text(json.dumps({"item_id": "T2-a", "task": "T2"}) + "\n", encoding="utf-8")
    for who in ("claude", "codex"):
        (out / "results" / who / "B2.jsonl").write_text(json.dumps(row("T2-a", "multiple_answers")) + "\n",
                                                         encoding="utf-8")
    (out / "input_defects.jsonl").write_text(json.dumps({"item_id": "T5syn-1", "field": "rules_version"}) + "\n",
                                             encoding="utf-8")
    monkeypatch.setattr(label_audit, "_report_items", lambda items_dir: [t2("T2-a", "실행종료일", ["기타"])])
    monkeypatch.setattr(label_audit, "t4_release_designations", lambda: set())
    monkeypatch.setattr(label_audit, "_decision_texts", lambda nos: {})
    doc = tmp_path / "label_audit.md"
    assert cli.main(["label-audit-report", "--dir", str(out), "--out", str(doc), "--items", str(tmp_path)]) == 0
    text = doc.read_text(encoding="utf-8")
    assert "## 고친 것" in text and "| A | 1 | 0 | 0 | 1 |" in text and "## 입력 결함" in text
    assert "의결20" not in text


def test_underdetermined_split_separates_the_rate_within_the_band_from_the_scored_answer():
    banded = replace(fixture_item("T3L1"), item_id="T3L1-1", meta={"split": "dev", "rate_band": {"low": 3, "high": 7}})
    unbanded = replace(banded, item_id="T3L1-2", meta={"split": "dev", "rate_band_none": "off_table"})
    grade = replace(banded, item_id="T3L1-3")
    rate = dict(row("T3L1-1", "underdetermined"), field="base_rate_pct")
    claude = [rate, dict(rate, item_id="T3L1-2"), dict(row("T3L1-3", "underdetermined"), field="gravity"),
              dict(row("T3L1-4", "ok"))]
    codex = [dict(r) for r in claude[:3]] + [dict(row("T3L1-4", "underdetermined"), field="base_rate_pct")]
    adjudicated = [dict(row("T3L1-4", "underdetermined"), field="base_rate_pct")]
    items = [banded, unbanded, grade, replace(banded, item_id="T3L1-4")]
    split = label_audit.underdetermined_split(claude, codex, adjudicated, items)
    assert split == {"rate_only": 2, "scored": 2, "adjudicated": 1, "agreed": 3,
                     "disagreements": 1, "disagreements_ok": 0, "disagreements_rate_only": 1}
    summary = label_audit.summarize(claude, codex, adjudicated)
    text = label_audit.report_markdown(summary, {**details_example(), "under_t3l1": split})
    assert "T3L1의 안 정해짐 4개(최종 판정 1개, 두 감사자가 같게 판정한 것 3개) 가운데 2개는" in text
    assert "등급이나 채점에 쓰는 구간·율이 정해지지 않은 것은 2개다" in text


def test_report_states_final_verdicts_first_claims_and_what_the_intervals_ignore():
    claude = [row("T1-1", "extract_error"), row("T2-1", "ok")]
    codex = [row("T1-1", "ok"), row("T2-1", "ok")]
    adjudicated = [row("T1-1", "ok")]
    summary = label_audit.summarize(claude, codex, adjudicated)
    d = {**details_example(), "method": label_audit.method_counts(claude, codex, adjudicated)}
    text = label_audit.report_markdown(summary, d)
    notes = text.split("| 전체 |", 1)[1].split("## 감사 방법", 1)[0]
    assert "추출 오류 열은 최종 판정이다" in notes
    assert "처음에 두 감사자 가운데 하나라도 정답 추출 오류로 본 문항은 1개이고, 최종 판정에서 추출 오류로 남은 것은 0개다" in notes
    assert "문항을 서로 독립으로 본다" in notes and "한 의결 묶음에서 뽑은 문항" in notes
    assert "두 감사자가 함께 놓친 오류" in notes
    assert text.split("## 고친 것", 1)[1].lstrip().startswith("AI 감사자들이 찾은 정답 추출 오류는 0개였다")
    assert "감사에서 정답 추출 오류는 0개였다" not in text


def test_report_says_how_the_t3l1_disagreements_ended_and_that_no_score_depends_on_them():
    split = {"rate_only": 11, "scored": 0, "adjudicated": 7, "agreed": 4,
             "disagreements": 14, "disagreements_ok": 7, "disagreements_rate_only": 7}
    summary = label_audit.summarize([row("T3L1-1", "ok")], [row("T3L1-1", "ok")], [])
    text = label_audit.report_markdown(summary, {**details_example(), "under_t3l1": split})
    assert "T3L1에서 두 감사자의 판정이 갈린 14개는 최종 판정에서 정상 7개, 정확한 율만 정해지지 않은 안 정해짐 7개가 되었다" in text
    assert "안 정해짐 판정이 점수에 영향을 주는 T3L1 문항은 없다" in text
    split = {**split, "scored": 1}
    text = label_audit.report_markdown(summary, {**details_example(), "under_t3l1": split})
    assert "점수에 영향을 주는 T3L1 문항은 없다" not in text


def _verdict(item_id, verdict, field=None, note=''):
    return {"item_id": item_id, "verdict": verdict, "field": field, "correct_value": None, "page": None,
            "quote": None, "note": note}


def test_verdict_table_lists_the_third_pass_items_left_in_the_release():
    items = [t2("T2-2098-001-r01", "기타", ["합의파기일"], no="의결2098-001"),
             t2("T2-2098-009-r01", "기타", ["합의파기일"], no="의결2098-009"),
             replace(fixture_item("T3L1"), item_id="T3L1-2098-001-r02", decision_no="의결2098-001",
                     meta={"split": "dev", "rate_band": [1.0, 3.0]}),
             replace(fixture_item("T5orig"), item_id="T5orig-2098-001-r03", decision_no="의결2098-001",
                     meta={"split": "dev"})]
    claude = [_verdict("T2-2098-001-r01", "ok"), _verdict("T2-2098-009-r01", "ok"),
              _verdict("T3L1-2098-001-r02", "ok"), _verdict("T5orig-2098-001-r03", "ok")]
    codex = [_verdict("T2-2098-001-r01", "multiple_answers", "end_basis"),
             _verdict("T2-2098-009-r01", "multiple_answers", "end_basis"),
             _verdict("T3L1-2098-001-r02", "underdetermined", "base_rate_pct"),
             _verdict("T5orig-2098-001-r03", "extract_error", "과징금 고시")]
    adjudicated = [_verdict("T2-2098-001-r01", "multiple_answers", "end_basis", note="이름 홍길동 대표 같은 글"),
                   _verdict("T2-2098-009-r01", "multiple_answers", "end_basis"),
                   _verdict("T3L1-2098-001-r02", "underdetermined", "base_rate_pct"),
                   _verdict("T5orig-2098-001-r03", "ok", "rules_version")]
    rows = label_audit.verdict_rows(claude, codex, adjudicated, items, drop={"의결2098-009"}, t4_designated=set())
    assert [r["item_id"] for r in rows] == ["T2-2098-001-r01", "T3L1-2098-001-r02", "T5orig-2098-001-r03"]
    assert rows[0] == {"item_id": "T2-2098-001-r01", "field": "end_basis", "claude": "정상", "codex": "답 여럿",
                       "final": "답 여럿", "reason": label_audit.ROW_REASONS["fix"].format(cause="B")}
    assert rows[1]["reason"] == label_audit.ROW_REASONS["rate_only"]
    assert rows[2]["field"] == "rules_version" and rows[2]["reason"] == label_audit.ROW_REASONS["rules_version"]
    text = "\n".join(label_audit.verdict_table_markdown(rows))
    assert "홍길동" not in text and "의결2098-009" not in text and "| T5orig-2098-001-r03 | rules_version |" in text


def test_report_says_who_made_the_third_pass_and_what_the_auditors_saw():
    summary = label_audit.summarize([_verdict("T1-1", "ok")], [_verdict("T1-1", "ok")], [],
                                    [{"item_id": "T1-1", "task": "T1"}])
    details = {"method": label_audit.method_counts([_verdict("T1-1", "ok")], [_verdict("T1-1", "ok")], []),
               "defects": {}, "fixes": {}, "kept": {"T1": 1}, "verdict_rows": []}
    text = label_audit.report_markdown(summary, details)
    assert "만든 사람의 AI 작업 세션" in text and "눈가림" in text and "gold_evidence" in text
    assert "| 과제 | 문항 | 공개판에 남음 |" in text and "| T1 | 1 | 1 |" in text
