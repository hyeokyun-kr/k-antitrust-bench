import json
from kab.reconcile import (FieldStatus, adjustment_quote_status, compare, drop_over_cap, finalize, overflow_over_cap,
                           pair_respondents, parse_value, same_value, settle, shows_value, written_forms)
from kab.schema import Adj, GoldRecord, RespondentGold
from kab.verify_codex import Verdict

SOURCE = ("1) 동양레미콘 주식회사 : 312,000,000원\n부과기준율은 2.0%를 적용한다.\n"
          "피심인은 조사에 협력한 점을 고려하여 1차 조정 산정기준의 100분의 20을 감경한다.\n"
          "1차 조정: 해당사항 없음")


def make_rec(base_rate_pct=None, final=None, name="동양레미콘 주식회사", extractor="rules", **more):
    """One-respondent record; every value given gets its evidence key (so it counts as known)."""
    r = RespondentGold(name=name, base_rate_pct=base_rate_pct, final_amount_krw=final, **more)
    ev = {"respondents[0].name": name}
    for f, v in (("base_rate_pct", base_rate_pct), ("final_amount_krw", final), *more.items()):
        if v is not None:
            ev[f"respondents[0].{f}"] = f"인용 {f}"
    return GoldRecord("의결2026-002", "new40", None, [r], ev, extractor)


def by_field(statuses):
    return {s.field: s for s in statuses if s.respondent}


# --- the brief's tests ------------------------------------------------------

def test_compare_agree_and_disagree():
    a = make_rec(base_rate_pct=2.0, final=312_000_000); b = make_rec(base_rate_pct=2.0, final=321_000_000)
    st = {s.field: s.status for s in compare(a, b)}
    assert st["base_rate_pct"] == "agree" and st["final_amount_krw"] == "disagree"


def test_finalize_auto_requires_verifier():
    s = [FieldStatus("의결2026-002", "동양레미콘 주식회사", "base_rate_pct", 2.0, 2.0, "agree")]
    v = [Verdict("의결2026-002", "동양레미콘 주식회사", "base_rate_pct", "wrong", 3.0, "…")]
    final, queue = finalize(s, v)
    assert final == [] and len(queue) == 1


def many_disagreements(n_decisions, per_decision):
    statuses, verdicts = [], []
    for d in range(n_decisions):
        no = f"의결2020-{d + 1:03d}"
        for k in range(per_decision):
            statuses.append(FieldStatus(no, f"회사{k}", "final_amount_krw", 1_000_000 * (k + 1), 2_000_000 * (k + 1),
                                        "disagree"))
            verdicts.append(Verdict(no, f"회사{k}", "final_amount_krw", "wrong", 7, "인용"))
    return statuses, verdicts


def test_finalize_cap_drops_whole_decision():
    statuses, verdicts = many_disagreements(n_decisions=40, per_decision=5)  # 200건
    final, queue = finalize(statuses, verdicts, cap=150)
    assert len(queue) <= 150
    assert len({q.decision_no for q in queue}) * 5 == len(queue)   # 의결서 단위로 뺌


# --- value equality (one place) ---------------------------------------------

def test_same_value_per_field_type():
    assert same_value("final_amount_krw", 312_000_000, "312,000,000원")
    assert same_value("rounding_unit_krw", "1000000", 1_000_000)
    assert same_value("base_rate_pct", 2, "2.0%") and not same_value("base_rate_pct", 2.0, 2.5)
    assert same_value("start", "2021-05-17", "2021. 5. 17.") and not same_value("start", "2021-05-17", "2021-05-18")
    assert same_value("articles", ["40-1-3", "40-1-1"], ["40-1-1", "40-1-3"])
    assert not same_value("articles", ["40-1-1"], ["40-1-1", "40-1-3"])
    assert same_value("gravity", "중대", "중대") and parse_value("gravity", "아주 중대") is None
    assert parse_value("gravity", "중대성 약함") == "중대성약함" and parse_value("articles", "40-1-1") == ["40-1-1"]
    assert parse_value("articles", ["법 제40조 제1항 제1호 및 제3호"]) == ["40-1-1", "40-1-3"]
    assert not same_value("base_rate_pct", None, None)          # unknown never equals unknown


def test_same_value_adjustments_by_code_direction_pct():
    """R3: the rule side keeps reason_code '' on disk; both sides are coded with classify_reason."""
    rule = [Adj("피심인은 조사에 협력한 점을 고려하여 1차 조정 산정기준의 100분의 20을 감경한다.", "", "-", 20.0)]
    llm = [{"reason_text": "조사에 협력한 점을 고려하여 1차 조정 산정기준의 100분의 20을 감경한다.",
            "reason_code": "조사협력", "direction": "-", "pct": 20}]
    assert same_value("adj2", rule, llm)
    assert not same_value("adj2", rule, [{**llm[0], "pct": 10}])
    assert not same_value("adj2", rule, [{**llm[0], "direction": "+"}])
    fragment = [Adj("1차 조정 산정기준의 100분의 20을 감경한다.", "", "-", 20.0)]   # no reason words
    assert not same_value("adj2", rule, fragment)
    assert same_value("adj1", [], []) and not same_value("adj1", [], rule)
    assert parse_value("adj2", [{"reason_text": "x", "direction": "?", "pct": 5}]) is None


def test_same_value_adjustments_are_multisets_not_sets():
    """R19: no order, but a repeated item counts (two 10% items are not one 10% item)."""
    a = {"reason_text": "조사에 협력한 점을 고려하여 100분의 10을 감경한다.", "direction": "-", "pct": 10}
    b = {"reason_text": "위반기간이 1년 초과 2년 이내인 점을 고려하여 100분의 10을 가중한다.", "direction": "+", "pct": 10}
    assert not same_value("adj2", [a], [a, a]) and not same_value("adj2", [a, a], [a])
    assert same_value("adj2", [a, a], [a, a]) and same_value("adj1", [a, b], [b, a])


def test_saved_adjustment_verdict_is_rechecked_without_a_new_reader():
    reason = '조사에 적극 협력하고 추가적 자료를 제출하였으므로 100분의 20을 감경한다.'
    candidate = [{'reason_text': SOURCE.splitlines()[2], 'direction': '-', 'pct': 20}]
    saved = [{'reason_text': reason, 'reason_code': '현실적부담능력', 'direction': '-', 'pct': 20}]
    no, who = '의결2026-002', '동양레미콘 주식회사'
    status = FieldStatus(no, who, 'adj2', candidate, None, 'llm_missing')
    verdict = Verdict(no, who, 'adj2', 'wrong', saved, reason)
    final, queue = finalize([status], [verdict], sources={no: reason})
    assert not queue and final[0].value[0]['reason_code'] == '조사협력'


def test_same_sentence_check_uses_the_reason_for_each_rate():
    sentence = '조사에 협력하고 추가적 자료를 제출하여 20%를 감경하고, 영업적자로 10%를 감경한다.'
    value = parse_value('adj2', [{'reason_text': sentence, 'direction': '-', 'pct': pct} for pct in (20, 10)])
    assert [a['reason_code'] for a in value] == ['조사협력', '현실적부담능력']
    assert adjustment_quote_status(value, sentence) == 'match'
    value[0]['reason_code'] = '현실적부담능력'
    assert adjustment_quote_status(value, sentence) == 'mismatch'


def test_adjustment_quote_uses_only_the_named_respondents_sentences():
    hearing = 'A는 심의 단계에서 행위사실을 인정하여 10%를 감경한다.'
    investigation = 'B는 조사 단계부터 일관되게 사실을 인정하고 조사에 적극 협력하여 10%를 감경한다.'
    quote = hearing + ' ' + investigation
    value = parse_value('adj2', [{'reason_text': investigation, 'pct': 10, 'direction': '-'}])
    assert adjustment_quote_status(value, quote, respondent='A') == 'mismatch'
    assert adjustment_quote_status(value, quote, respondent='B') == 'match'
    assert adjustment_quote_status(value, quote) == 'undetermined'
    assert adjustment_quote_status(value, investigation + ' ' + investigation) == 'match'
    remainder = hearing.replace('A는', '나머지 피심인들은')
    assert adjustment_quote_status(value, remainder + ' ' + investigation, respondent='C') == 'mismatch'


def test_adjustment_quote_links_directions_to_their_own_rates():
    increase = '위반 전력 때문에 10%를 가중한다.'
    decrease = '조사에 협력한 점을 고려하여 10%를 감경한다.'
    value = parse_value('adj2', [{'reason_text': increase, 'pct': 10, 'direction': '-'}])
    assert adjustment_quote_status(value, increase) == 'undetermined'
    assert adjustment_quote_status(value, increase + ' ' + decrease) == 'mismatch'
    value[0]['direction'] = '+'
    assert adjustment_quote_status(value, increase + ' ' + decrease) == 'match'
    assert adjustment_quote_status(value, '위반 전력 때문에 10%를 가중하고, ' + decrease) == 'match'
    assert adjustment_quote_status(value, '위반 전력으로 +10%') == 'match'


def test_adjustment_quote_keeps_the_named_sentence_across_dates_and_citations():
    sentence = ('A는 현장조사일(XXXX. XX. XX.)까지 조사에 협력하여 '
                '위 2. 가. 1) 행위에 대해 10%를 추가적으로 감경한다.')
    value = parse_value('adj2', [{'reason_text': sentence, 'pct': 10, 'direction': '-'}])
    assert adjustment_quote_status(value, sentence, respondent='A') == 'match'


# --- compare ------------------------------------------------------------------

def test_compare_codes_list_fields_on_both_sides():
    rule = make_rec(adj2=[Adj("피심인은 조사에 협력한 점을 고려하여 100분의 20을 감경한다.", "", "-", 20.0)])
    llm = make_rec(adj2=[Adj("피심인은 조사에 협력한 점을 고려하여 100분의 20을 감경한다.", "조사협력", "-", 20.0)],
                   extractor="llm")
    s = by_field(compare(rule, llm))["adj2"]
    assert s.status == "agree"
    assert s.rule_value[0]["reason_code"] == "조사협력"           # coded for comparison and display


def test_compare_empty_list_without_evidence_key_is_unknown():
    """R13: [] means 'no adjustment' only with its evidence key; without it the list is unknown."""
    rule = make_rec()
    rule.respondents[0].final_adj = []                         # no evidence key
    llm = make_rec(final_adj=[], extractor="llm")              # evidence key present
    st = by_field(compare(rule, llm))
    assert st["final_adj"].status == "rule_missing" and st["final_adj"].llm_value == []
    assert st["adj1"].status == "both_missing"                 # [] on both sides, no keys


def test_compare_missing_sides_and_quotes():
    rule = make_rec(final=312_000_000)
    llm = make_rec(base_rate_pct=2.0, extractor="llm")
    st = by_field(compare(rule, llm))
    assert st["final_amount_krw"].status == "llm_missing" and st["final_amount_krw"].rule_quote == "인용 final_amount_krw"
    assert st["base_rate_pct"].status == "rule_missing" and st["base_rate_pct"].llm_quote == "인용 base_rate_pct"
    assert st["gravity"].status == "both_missing"


def test_compare_decision_level_fields():
    rule = make_rec()
    rule.evidence["law_regime"] = "법 제40조 제1항"
    llm = make_rec(extractor="llm")
    llm.law_regime, llm.rounding_unit_krw = "new40", 1_000_000
    llm.evidence.update({"law_regime": "법 제40조 제1항", "rounding_unit_krw": "백만 원 미만"})
    top = {s.field: s.status for s in compare(rule, llm) if s.respondent == ""}
    assert top == {"law_regime": "agree", "rounding_unit_krw": "rule_missing"}


def two_sided(rule_names, llm_names):
    def rec(names, ext):
        return GoldRecord("의결2026-001", "new40", None, [RespondentGold(n) for n in names], {}, ext)
    return rec(rule_names, "rules"), rec(llm_names, "llm")


def test_pair_respondents_by_normalized_name():
    rule, llm = two_sided(["주식회사 가나", "다라 주식회사", "마바(주)"], ["㈜마바", "다라 주식회사", "가나 주식회사"])
    p = pair_respondents(rule, llm)
    assert [(ri, li) for ri, li, _ in p.pairs] == [(0, 2), (1, 1), (2, 0)]
    assert [label for *_, label in p.pairs] == ["주식회사 가나", "다라 주식회사", "마바(주)"]
    assert p.unpaired_rule == [] and p.unpaired_llm == []


def test_pair_respondents_reports_unpaired_and_labels_repeated_names():
    rule, llm = two_sided(["이ㅇㅇ", "가나 주식회사", "이ㅇㅇ"], ["이ㅇㅇ", "이ㅇㅇ", "사아 주식회사"])
    p = pair_respondents(rule, llm)
    assert p.pairs == [(0, 0, "이ㅇㅇ #1"), (1, None, "가나 주식회사"), (2, 1, "이ㅇㅇ #2"), (None, 2, "사아 주식회사")]
    assert p.unpaired_rule == ["가나 주식회사"] and p.unpaired_llm == ["사아 주식회사"]


def test_pair_respondents_ignores_a_bracket_note_or_dots_only_for_leftovers():
    rule, llm = two_sided(["넵스", "넵스(신설법인)", "윤○○(아이비)", "로터스 파마수티컬 씨오., 엘티디"],
                          ["넵스(신설법인)", "넵스", "윤○○", "로터스 파마수티컬 씨오., 엘티디."])
    p = pair_respondents(rule, llm)
    assert [(ri, li) for ri, li, _ in p.pairs] == [(0, 1), (1, 0), (2, 2), (3, 3)]


def test_pair_respondents_loose_pass_only_one_to_one():
    """R20: masked names that differ only in a bracket note are not paired by order alone."""
    rule, llm = two_sided(["윤○○(A)", "윤○○(B)", "가나 주식회사"], ["윤○○", "윤○○", "가나 주식회사"])
    p = pair_respondents(rule, llm)
    assert [(ri, li) for ri, li, _ in p.pairs] == [(0, None), (1, None), (2, 2), (None, 0), (None, 1)]
    assert p.unpaired_rule == ["윤○○(A)", "윤○○(B)"] and p.unpaired_llm == ["윤○○", "윤○○"]
    rule, llm = two_sided(["윤○○(A)", "윤○○"], ["윤○○", "윤○○(B)"])     # exact pair first, then A vs B
    assert [(ri, li) for ri, li, _ in pair_respondents(rule, llm).pairs] == [(0, None), (1, 0), (None, 1)]


def test_pair_respondents_nameless_llm_by_index_only_when_counts_match():
    rule, llm = two_sided(["가나 주식회사", "다라 주식회사"], ["가나 주식회사", "x"])
    llm.respondents[1].name = None
    assert [(ri, li) for ri, li, _ in pair_respondents(rule, llm).pairs] == [(0, 0), (1, 1)]
    rule, llm = two_sided(["가나 주식회사", "다라 주식회사", "마바 주식회사"], ["가나 주식회사", "x"])
    llm.respondents[1].name = None
    p = pair_respondents(rule, llm)
    assert [(ri, li) for ri, li, _ in p.pairs] == [(0, 0), (1, None), (2, None)]
    assert p.unpaired_llm == ["(이름 없음, LLM 2번째)"]
    # the nameless LLM respondent cannot be told apart, so its fields are not compared
    assert {s.respondent for s in compare(rule, llm)} == {"", "가나 주식회사", "다라 주식회사", "마바 주식회사"}


# --- settle / finalize --------------------------------------------------------

NO, WHO = "의결2026-002", "동양레미콘 주식회사"
SRC = {NO: SOURCE}


def st(field, rule, llm, status, rq="", lq=""):
    return FieldStatus(NO, WHO, field, rule, llm, status, rq, lq)


def vd(field, verdict, value, quote):
    return Verdict(NO, WHO, field, verdict, value, quote)


def test_agree_and_verifier_same_value_with_real_quote_is_auto():
    s = [st("base_rate_pct", 2.0, 2.0, "agree", "부과기준율은 2.0%", "부과기준율은 2.0%를 적용한다")]
    final, queue = finalize(s, [vd("base_rate_pct", "correct", 2.0, "부과기준율은 2.0%를 적용한다.")], sources=SRC)
    assert queue == [] and len(final) == 1
    f = final[0]
    assert (f.value, f.source, f.quote) == (2.0, "auto", "부과기준율은 2.0%를 적용한다.")
    assert f.key == f"{NO}|{WHO}|base_rate_pct"


def test_auto_needs_the_verifier_quote_in_the_source():
    s = [st("base_rate_pct", 2.0, 2.0, "agree")]
    v = [vd("base_rate_pct", "correct", 2.0, "부과기준율은 2.0%로 정한다.")]          # not in the text
    final, queue = finalize(s, v, sources=SRC)
    assert final == [] and len(queue) == 1
    final, queue = finalize(s, [vd("base_rate_pct", "correct", 2.0, "부과기준율은 2.0%를 적용한다.")])
    assert final == [] and len(queue) == 1                     # no source text: nothing can be checked


def test_single_side_value_auto_only_if_verifier_reads_the_same():
    s = [st("final_amount_krw", 312_000_000, 321_000_000, "disagree", "1) 동양레미콘 주식회사 : 312,000,000원", "표 행")]
    good = vd("final_amount_krw", "correct", 312_000_000, "동양레미콘 주식회사 : 312,000,000원")
    final, queue = finalize(s, [good], sources=SRC)
    assert [f.value for f in final] == [312_000_000] and queue == []
    # a 'correct' label is not enough: the verifier's own value must equal the candidate
    lying = vd("final_amount_krw", "correct", 999, "동양레미콘 주식회사 : 312,000,000원")
    final, queue = finalize(s, [lying], sources=SRC)
    assert final == [] and len(queue) == 1


def test_one_sided_field_confirmed_and_unclear_goes_to_queue():
    s = [st("base_rate_pct", None, 2.0, "rule_missing", "", "부과기준율은 2.0%"),
         st("gravity", "중대", None, "llm_missing", "중대한 위반행위", "")]
    v = [vd("base_rate_pct", "correct", 2.0, "부과기준율은 2.0%를 적용한다."),
         vd("gravity", "unclear", None, "")]
    final, queue = finalize(s, v, sources=SRC)
    assert [(f.field, f.value) for f in final] == [("base_rate_pct", 2.0)]
    assert [(q.field, q.candidates, q.quotes) for q in queue] == [("gravity", ["중대"], ["중대한 위반행위"])]


def test_adjustment_auto_checks_every_reason_quote():
    adj = [{"reason_text": "피심인은 조사에 협력한 점을 고려하여 1차 조정 산정기준의 100분의 20을 감경한다.",
            "reason_code": "조사협력", "direction": "-", "pct": 20.0}]
    s = [st("adj2", None, adj, "rule_missing")]
    final, _ = finalize(s, [vd("adj2", "correct", adj, adj[0]["reason_text"])], sources=SRC)
    assert len(final) == 1 and final[0].value == adj
    fake = [{**adj[0], "reason_text": "조사에 적극 협력하여 100분의 20을 감경한다."}]
    final, queue = finalize(s, [vd("adj2", "correct", fake, adj[0]["reason_text"])], sources=SRC)
    assert final == [] and len(queue) == 1


def test_finalize_rejects_matching_rate_when_sentence_has_another_reason():
    quote = "별빛산업은 과징금 고시 Ⅳ. 3. 다. (3) (가)에 따라 조사협력으로 20%를 감경한다."
    other = "별빛산업은 영업적자 누적을 고려하여 20%를 감경한다."
    misleading = [{"reason_text": other, "direction": "-", "pct": 20}]
    good = [{**misleading[0], "reason_text": quote}]
    for value, expected in [(misleading, []), (good, ["조사협력"])]:
        final, queue = finalize([st("adj2", value, value, "agree")],
                                [vd("adj2", "correct", value, quote)], sources={NO: f"{other}\n{quote}"})
        assert [a["reason_code"] for f in final for a in f.value] == expected
        assert bool(queue) == (not expected)
    assert parse_value("adj2", misleading)[0]["reason_code"] == "현실적부담능력"


def test_finalize_needs_a_sentence_for_each_adjustment_instead_of_a_table_heading():
    reason = "별빛산업이 조사에 적극 협력하여 20%를 감경한다."
    other = "별빛산업의 재무구조를 고려하여 10%를 감경한다."
    table = "피심인 기준금액 현실적 부담능력 조정금액\n별빛산업 100,000 △10% 90,000"
    values = [{"reason_text": reason, "direction": "-", "pct": 20},
              {"reason_text": other, "direction": "-", "pct": 10}]
    src = {NO: f"{reason}\n{table}\n{other}"}
    final, _ = finalize([st("final_adj", values, values, "agree")],
                        [vd("final_adj", "correct", values, f"{reason}\n{table}")], sources=src)
    assert final == []
    final, _ = finalize([st("final_adj", values, values, "agree")],
                        [vd("final_adj", "correct", values, src[NO])], sources=src)
    assert len(final[0].value) == 2


def test_both_missing_is_neither_confirmed_nor_queued():
    final, queue = finalize([st("gravity", None, None, "both_missing")], [], sources=SRC)
    assert final == [] and queue == []


def test_agreeing_field_without_a_verdict_goes_to_queue():
    final, queue = finalize([st("gravity", "중대", "중대", "agree", "중대한 위반행위", "중대한 위반행위")], [], sources=SRC)
    assert final == [] and [(q.candidates, q.quotes) for q in queue] == [(["중대"], ["중대한 위반행위"])]


def test_wrong_verdict_queues_every_value_unlabelled():
    s = [st("final_amount_krw", 312_000_000, 321_000_000, "disagree", "q-rule", "q-llm")]
    final, queue = finalize(s, [vd("final_amount_krw", "wrong", 400_000_000, "1) 동양레미콘 주식회사 : 312,000,000원")],
                            sources=SRC)
    q = queue[0]
    assert sorted(q.candidates) == [312_000_000, 321_000_000, 400_000_000]
    assert sorted(q.quotes) == sorted(["q-rule", "q-llm", "1) 동양레미콘 주식회사 : 312,000,000원"])
    assert q.key == f"{NO}|{WHO}|final_amount_krw"
    again = finalize(s, [vd("final_amount_krw", "wrong", 400_000_000, "1) 동양레미콘 주식회사 : 312,000,000원")],
                     sources=SRC)[1][0]
    assert again.candidates == q.candidates                    # shuffled with a fixed seed


def test_drop_over_cap_removes_largest_decisions_first_and_lists_them():
    statuses, verdicts = [], []
    for no, n in (("의결2020-001", 4), ("의결2020-002", 1), ("의결2020-003", 2)):
        for k in range(n):
            statuses.append(FieldStatus(no, f"회사{k}", "final_amount_krw", 1, 2, "disagree"))
    statuses.append(FieldStatus("의결2020-001", "회사9", "base_rate_pct", 2.0, 2.0, "agree", "부과기준율 2%를 적용"))
    verdicts.append(Verdict("의결2020-001", "회사9", "base_rate_pct", "correct", 2.0, "부과기준율 2%를 적용"))
    final, queue = settle(statuses, verdicts, sources={"의결2020-001": "부과기준율 2%를 적용한다"})
    assert len(final) == 1 and len(queue) == 7
    final, queue, dropped = drop_over_cap(final, queue, cap=3)
    assert dropped == [{"decision_no": "의결2020-001", "queue_items": 4, "auto_fields": 1}]
    assert final == [] and sorted({q.decision_no for q in queue}) == ["의결2020-002", "의결2020-003"]


# --- R22: the verifier's quote must show the value ----------------------------

def test_written_forms_of_amounts_rates_dates_and_rounding():
    assert {"312,000,000", "312000000", "3억1,200만", "3억1200만", "312백만"} <= set(written_forms("final_amount_krw", 312_000_000))
    assert {"12억", "1,200백만"} <= set(written_forms("base_fixed_krw", 1_200_000_000))
    assert {"2%", "2.0%", "100분의2"} <= set(written_forms("base_rate_pct", 2.0))
    assert {"2021.5.17", "2021.05.17", "2021년5월17일"} <= set(written_forms("start", "2021-05-17"))
    assert {"백만원", "1백만원", "100만원", "1,000,000원"} <= set(written_forms("rounding_unit_krw", 1_000_000))


def test_shows_value_needs_the_whole_number():
    assert shows_value("final_amount_krw", 312_000_000, "1) 동양레미콘 주식회사 : 312,000,000원")
    assert shows_value("final_amount_krw", 312_000_000, "과징금 3억 1,200만 원을 부과한다")
    assert not shows_value("final_amount_krw", 312_000_000, "1,312,000,000원")       # inside a longer number
    assert not shows_value("base_rate_pct", 2.0, "부과기준율 12%를 적용한다")
    assert not shows_value("base_rate_pct", 5.0, "부과기준율 0.5%를 적용한다")
    assert shows_value("pct", 20, "1차 조정 산정기준의 100분의 20을 감경한다")
    assert not shows_value("pct", 2, "1차 조정 산정기준의 100분의 20을 감경한다")
    assert shows_value("start", "2021-05-17", "개시일은 2021. 5. 17.이다")
    assert shows_value("end", "2022년 2월 3일", "2022년 2월 3일에 공동행위를 종료했다")
    assert parse_value("end", "2022. 2. 30.") is None
    assert shows_value("end", "2013-03-28", "티알의 종기는 \u201913. 3. 28.이 된다")
    assert not shows_value("end", "2011-05-02", "종기는 2011. 5. 24.이 된다")
    assert shows_value("rounding_unit_krw", 1_000_000, "1백만 원 단위 미만의 금액을 버린")
    assert shows_value("rounding_unit_krw", 1_000_000, "백만 원 미만은 절사한다")
    assert not shows_value("rounding_unit_krw", 10_000, "백만 원 미만은 절사한다")
    assert not shows_value("rounding_unit_krw", 1_000_000, "5백만 원 미만은 절사한다")


def test_shows_value_reads_table_rows_and_spacing_as_written():
    """Table columns stand apart by spaces only; squashing them would glue '…116' to '5%'."""
    assert shows_value("related_sales_krw", 3_310_540_116, "광진선박 3,310,540,116 5% 165,527,006")
    assert shows_value("base_rate_pct", 5.0, "금강 9,946,773,963 10% 5% 447,604,828")
    assert shows_value("base_rate_pct", 7.0, "‘중대한 위반행위’에 해당되는바,7.0%의 부과기준율")
    assert shows_value("final_amount_krw", 312_000_000, "312,000,\n000원")             # broken across a line
    assert not shows_value("base_fixed_krw", 1_200_000_000, "12억 5천만 원을 산정기준으로")
    assert not shows_value("rounding_unit_krw", 10_000, "백 만원 미만")


def test_degenerate_or_valueless_quote_goes_to_queue():
    src = {NO: SOURCE + "\n시장에서 경쟁이 제한되었다.\n부과과징금 단계 조정 없음"}
    s = [st("final_adj", [], [], "agree", "조정 없음", "조정 없음"),
         st("final_amount_krw", 312_000_000, 312_000_000, "agree", "q", "q")]
    v = [vd("final_adj", "correct", [], "시장에서"),                           # 4 characters: proves nothing
         vd("final_amount_krw", "correct", 312_000_000, "1) 동양레미콘 주식회사")]  # no amount in the quote
    final, queue = finalize(s, v, sources=src)
    assert final == [] and [q.field for q in queue] == ["final_adj", "final_amount_krw"]
    assert "시장에서" not in queue[0].quotes                                  # a quote that short would mislead
    ok = [vd("final_adj", "correct", [], "부과과징금 단계 조정 없음")]
    assert [f.value for f in finalize(s[:1], ok, sources=src)[0]] == [[]]


def test_adjustment_needs_each_pct_in_its_own_reason_and_stores_the_verifiers_reasons():
    text = ("피심인은 조사 단계부터 일관되게 행위 사실을 인정하는 등 조사에 협력한 점을 고려하여\n- 3 -\n=== p.4 ===\n"
            "1차 조정 산정기준의 100분의 20을 감경한다.")
    cand = [{"reason_text": "조사에 협력한 점을 고려하여", "direction": "-", "pct": 20}]
    s = [st("adj2", cand, cand, "agree", "조사에 협력한 점을 고려하여", "조사에 협력한 점을 고려하여")]
    cut = [{"reason_text": "피심인은 조사 단계부터 일관되게 행위 사실을 인정하는 등 조사에 협력한 점을 고려하여",
            "direction": "-", "pct": 20}]                                    # the 20 is not in its quote
    final, queue = finalize(s, [vd("adj2", "correct", cut, cut[0]["reason_text"])], sources={NO: text})
    assert final == [] and len(queue) == 1
    whole = [{"reason_text": "조사에 협력한 점을 고려하여 - 3 - === p.4 === 1차 조정 산정기준의 100분의 20을 감경한다.",
              "direction": "-", "pct": 20}]
    final, _ = finalize(s, [vd("adj2", "correct", whole, whole[0]["reason_text"])], sources={NO: text})
    assert len(final) == 1 and final[0].value[0]["reason_text"] == whole[0]["reason_text"]   # verifier's quote kept


# --- R33: field-level overflow -------------------------------------------------

def _overflow_case():
    statuses, verdicts = [], []
    for no, n in (("의결2020-001", 4), ("의결2020-002", 1), ("의결2020-003", 2)):
        for k in range(n):
            statuses.append(FieldStatus(no, f"회사{k}", "final_amount_krw", 1, 2, "disagree"))
    statuses.append(FieldStatus("의결2020-001", "회사9", "base_rate_pct", 2.0, 2.0, "agree", "부과기준율 2%를 적용"))
    verdicts.append(Verdict("의결2020-001", "회사9", "base_rate_pct", "correct", 2.0, "부과기준율 2%를 적용"))
    return settle(statuses, verdicts, sources={"의결2020-001": "부과기준율 2%를 적용한다"})


def test_overflow_over_cap_keeps_final_and_same_queue_as_dropping():
    final, queue = _overflow_case()
    _, dq, _ = drop_over_cap(final, queue, cap=3)
    f2, q2, over = overflow_over_cap(final, queue, cap=3)
    assert f2 == final and len(f2) == 1                       # every auto field stays
    assert q2 == dq                                           # the same selection as decisions mode
    assert sorted(x.key for x in q2 + over) == sorted(x.key for x in queue)
    assert {x.decision_no for x in over} == {"의결2020-001"} and len(over) == 4


def test_overflow_over_cap_under_cap_is_a_no_op():
    final, queue = _overflow_case()
    f2, q2, over = overflow_over_cap(final, queue, cap=50)
    assert (f2, q2, over) == (final, queue, [])


def test_finalize_overflow_modes():
    statuses, verdicts = many_disagreements(n_decisions=40, per_decision=5)
    _, q_dec = finalize(statuses, verdicts, cap=150, overflow="decisions")
    _, q_fld = finalize(statuses, verdicts, cap=150)
    assert q_fld == q_dec and len(q_fld) <= 150


def _cli_finalize_setup(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from kab import cli, paths, verify_codex
    statuses, verdicts = [], []
    for no, n in (("의결2020-001", 4), ("의결2020-002", 1), ("의결2020-003", 2)):
        for k in range(n):
            statuses.append(FieldStatus(no, f"회사{k}", "final_amount_krw", 1, 2, "disagree"))
    statuses.append(FieldStatus("의결2020-001", "회사9", "base_rate_pct", 2.0, 2.0, "agree", "부과기준율 2%를 적용"))
    verdicts.append(Verdict("의결2020-001", "회사9", "base_rate_pct", "correct", 2.0, "부과기준율 2%를 적용"))
    nos = ["의결2020-001", "의결2020-002", "의결2020-003"]
    vdir = tmp_path / "verify"
    vdir.mkdir()
    prompt = "synthetic verifier prompt"
    sha = verify_codex._sha(prompt)
    (vdir / "batch_01.md").write_text(prompt, encoding="utf-8")
    (vdir / "batch_01.json").write_text(json.dumps({"decisions": nos, "items": [
        {"decision_no": v.decision_no, "respondent": v.respondent, "field": v.field} for v in verdicts
    ], "prompt_sha256": sha}), encoding="utf-8")
    (vdir / "out_01.meta.json").write_text(json.dumps({"prompt_sha256": sha}), encoding="utf-8")
    (vdir / "out_01.jsonl").write_text("", encoding="utf-8")
    monkeypatch.setattr(verify_codex, "VERIFY_DIR", vdir)
    monkeypatch.setattr(verify_codex, "parse_verdicts", lambda p: verdicts)
    monkeypatch.setattr(paths, "DATA", tmp_path)
    monkeypatch.setattr(cli, "load_working_copy",
                        lambda p: [SimpleNamespace(decision_no=n, text="부과기준율 2%를 적용한다") for n in nos])
    monkeypatch.setattr(cli, "_gold_statuses", lambda decs: (statuses, [], [], []))
    monkeypatch.setattr(cli, "_print_compare", lambda *a: None)


def test_cli_finalize_overflow_fields_and_stale_files(monkeypatch, tmp_path, capsys):
    from kab import cli
    _cli_finalize_setup(monkeypatch, tmp_path)
    rev = tmp_path / "review"
    rev.mkdir()
    (rev / "dropped_decisions.json").write_text('[{"decision_no": "stale"}]', encoding="utf-8")
    assert cli.main(["finalize", "--cap", "3"]) == 0
    rows = lambda p: [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
    assert len(rows(tmp_path / "gold" / "final_auto.jsonl")) == 1
    assert len(rows(rev / "queue.jsonl")) == 3 and len(rows(rev / "overflow.jsonl")) == 4
    assert json.loads((rev / "dropped_decisions.json").read_text(encoding="utf-8")) == []
    assert "넘친 칸 4" in capsys.readouterr().out
    assert cli.main(["finalize", "--cap", "3", "--overflow", "decisions"]) == 0
    assert not (rev / "overflow.jsonl").exists()
    assert len(rows(tmp_path / "gold" / "final_auto.jsonl")) == 0
    assert len(json.loads((rev / "dropped_decisions.json").read_text(encoding="utf-8"))) == 1


def test_settle_queues_wrong_amount_unit_percent_date_role_and_empty_adjustment():
    cases = [
        ("final_amount_krw", 312, "부과과징금은 312천원이다."),
        ("base_rate_pct", 7.04, "부과기준율 7.0%를 적용한다."),
        ("base_rate_pct", 7.0, "부과기준율 7.04%를 적용한다."),
        ("start", "2021-05-17", "공동행위는 2021. 5. 17.에 종료하였다."),
        ("adj2", [], "조사협력을 고려하여 20%를 감경한다."),
    ]
    for field, value, quote in cases:
        statuses = [st(field, value, value, "agree")]
        verdicts = [vd(field, "correct", value, quote)]
        final, queue = settle(statuses, verdicts, {NO: quote})
        assert final == [] and [q.candidates for q in queue] == [[value]], field
        assert overflow_over_cap(final, queue, 0)[2] == queue


def test_settle_date_roles_within_sentence():
    cases = [
        ("start", "2010-05-25", "일부 업체가 최초로 합의한 2010년 5월 25일을 시기로 보며, 나머지는 별도로 판단한다."),
        ("end", "2012-03-21", "종기는 이 사건 관련 사정을 종합하여 위원회가 실시한 직권조사일의 전날인 2012년 3월 21일로 본다."),
        ("end", "2019-06-04", "종기는 현장조사 개시일인 2019. 6. 4.로 본다."),
        ("end", "2019-06-04", "종기는 현장조사 개시일인 2019.\n6. 4.로 본다."),
        ("start", "2010-05-25", "개시일은 2010. 5. 25.이고, 종기는 2019. 6. 4.로 본다."),
        ("end", "2019-06-04", "개시일은 2010. 5. 25.이고, 종기는 2019. 6. 4.로 본다."),
        ("start", "2010-05-25", "담당자들이 합의한 2010년 5월 25일\n을 시기로 본다."),
    ]
    for field, value, quote in cases:
        other = "end" if field == "start" else "start"
        statuses = [st(field, value, value, "agree"), st(other, value, value, "agree")]
        verdicts = [vd(f, "correct", value, quote) for f in (field, other)]
        final, queue = settle(statuses, verdicts, {NO: quote})
        assert [(f.field, f.value) for f in final] == [(field, value)], quote
        assert [q.field for q in queue] == [other]
    assert not shows_value("start", "2019-06-04", "개시일은 별도로 판단한다. 2019. 6. 4. 자료를 제출했다.")


def test_settle_uses_date_table_headers():
    who = "새빛산업 주식회사"
    for header, dates in [
        ("피심인 시기 종기", ("2010. 5. 25.", "2012. 3. 21.")),
        ("피심인 이름 | 시작일 | 종료일", ("2010. 5. 25.", "2012. 3. 21.")),
        ("구 분\n파기일·합의일", ("2012. 3. 21.", "2010. 5. 25.")),
        ("피심인 시기 종기", ("2010. 5. 25.", "\n(합의일)\n2012. 3. 21.\n(종료일)")),
    ]:
        quote = f"{who} {dates[0]} {dates[1]}"
        source = f"<표 3> 업체별 위반행위 기간\n{header}\n다른업체 {dates[0]} {dates[1]}\n{quote}"
        values = {"start": "2010-05-25", "end": "2012-03-21"}
        statuses = [FieldStatus(NO, who, f, v, v, "agree") for f, v in values.items()]
        verdicts = [Verdict(NO, who, f, "correct", v, quote) for f, v in values.items()]
        final, queue = settle(statuses, verdicts, {NO: source})
        assert {f.field: f.value for f in final} == values, header
        assert queue == []
        swapped = {"start": values["end"], "end": values["start"]}
        statuses = [FieldStatus(NO, who, f, v, v, "agree") for f, v in swapped.items()]
        verdicts = [Verdict(NO, who, f, "correct", v, quote) for f, v in swapped.items()]
        assert settle(statuses, verdicts, {NO: source})[0] == []


def test_settle_rejects_missing_or_unrelated_date_table_headers():
    who = "새빛산업 주식회사"
    quote = f"{who} 2010. 5. 25. (개시일) 2012. 3. 21. (종료일)"
    statuses = [FieldStatus(NO, who, "start", "2010-05-25", "2010-05-25", "agree")]
    verdicts = [Verdict(NO, who, "start", "correct", "2010-05-25", quote)]
    earlier_rows = "다른업체 2009. 4. 25. 2011. 2. 21.\n" * 20
    for prefix in ("", "시기 종기\n표 4 (날짜 목록)\n", f"시기 종기\n{earlier_rows}"):
        final, queue = settle(statuses, verdicts, {NO: prefix + quote})
        assert final == [] and [q.field for q in queue] == ["start"]
    final, queue = settle(statuses, verdicts, {NO: "시기 종기\n" + earlier_rows.split("\n", 1)[1] + quote})
    assert [f.field for f in final] == ["start"] and queue == []


def test_settle_requires_the_named_respondent_and_adjustment_stage():
    other = "가나다 주식회사"
    quote = f"{WHO} 91,000원\n{other} 312,000원"
    field = "final_amount_krw"
    checked = st(field, 312_000, 312_000, "agree")
    statuses = [checked, FieldStatus(NO, other, field, None, None, "both_missing")]
    final, queue = settle(statuses, [vd(field, "correct", 312_000, quote)], {NO: quote})
    assert final == [] and [q.key for q in queue] == [checked.key]
    for evidence, expected in [
        ("2차 조정 단계: 가중·감경 사유 없음", True),
        ("1차 조정 단계: 가중·감경 사유 없음", False),
        (f"2차 조정 비율\n{WHO} | 0%", True),
        (f"2차 조정 비율\n{other} | 0%", False),
    ]:
        final, _ = settle([st("adj2", [], [], "agree")],
                          [vd("adj2", "correct", [], evidence)], {NO: evidence})
        assert bool(final) is expected


def test_amount_evidence_converts_scaled_and_table_units_exactly():
    assert shows_value("final_amount_krw", 312_000, "부과과징금 312천 원")
    assert shows_value("base_fixed_krw", 312_000_000, "정액 과징금은 3.12억 원")
    assert shows_value("related_sales_krw", 312_000, "(단위: 천원)\n새빛기업 312")
    assert not shows_value("related_sales_krw", 312, "(단위: 천원)\n새빛기업 312")


def test_settle_verifies_explicit_absence_and_local_amount_scope():
    field = 'final_amount_krw'
    other = '새빛상사'
    checked = st(field, 312, 312, 'agree')
    statuses = [checked, FieldStatus(NO, other, field, None, None, 'both_missing')]
    for quote in (f'{WHO}의 부과과징금은 90원이고 {other}의 부과과징금은 312원이다.',
                  f'{WHO}의 관련매출액은 312원이고 부과과징금은 90원이다.'):
        final, _ = settle(statuses, [vd(field, 'correct', 312, quote)], {NO: quote})
        assert not final
    for no_adjustment in ('1차 조정 관련 해당 사유가 없다.', '1차 조정: 해당 사항 없음',
                          '1차 조정 사유에 해당하는 사항이 없으므로',
                          f'{other}를 제외한 피심인들은 1차 조정 사유가 없으므로'):
        statuses = [st('adj1', [], [], 'agree'), FieldStatus(NO, other, 'adj1', None, None, 'both_missing')]
        final, _ = settle(statuses, [vd('adj1', 'correct', [], no_adjustment)], {NO: no_adjustment})
        assert len(final) == 1, no_adjustment
def test_cli_finalize_recomposes_correction_unknown_on_every_run(monkeypatch, tmp_path):
    from kab import cli
    _cli_finalize_setup(monkeypatch, tmp_path)
    # Exercise correction overflow with the same known automatic result as the finalize fixture.
    folder = tmp_path / "gold" / "corrections"
    folder.mkdir(parents=True)
    row = {"key": "의결2020-001|회사9|base_rate_pct", "action": "unknown", "old_value": 2,
           "llm_value": 2, "verifier_value": 3, "llm_quotes": ["부과기준율 2%를 적용한다", "없는 문장"]}
    (folder / "test.jsonl").write_text(json.dumps(row), encoding="utf-8")
    overflow = tmp_path / "review" / "overflow.jsonl"
    for _ in range(2):
        assert cli.main(["finalize", "--cap", "3"]) == 0
        rows = [json.loads(l) for l in overflow.read_text().splitlines()]
        restored = [r for r in rows if r["key"] == row["key"]]
        assert len(rows) == 5 and len(restored) == 1
        assert sorted(restored[0]["candidates"]) == [2, 3]
        assert restored[0]["quotes"] == ["부과기준율 2%를 적용한다"]


def test_cli_finalize_rejects_mismatched_verification_hash(monkeypatch, tmp_path):
    import pytest
    from kab import cli
    _cli_finalize_setup(monkeypatch, tmp_path)
    (tmp_path / "verify" / "batch_01.md").write_text("changed prompt")
    with pytest.raises(ValueError, match="hash mismatch"):
        cli.main(["finalize"])
    assert not (tmp_path / "gold" / "final_auto.jsonl").exists()


def test_adjustment_quote_naming_only_other_respondents_is_undetermined():
    quote = '다라산업은 조사에 적극 협조하여 10%를 감경한다.'
    value = parse_value('adj2', [{'reason_text': quote, 'pct': 10, 'direction': '-'}])
    names = {'가나산업', '다라산업'}
    assert adjustment_quote_status(value, quote, respondent='가나산업', decision_names=names) == 'undetermined'
    assert adjustment_quote_status(value, quote, respondent='다라산업', decision_names=names) == 'match'
    anonymous = '조사에 적극 협조하여 10%를 감경한다.'
    assert adjustment_quote_status(value, anonymous, respondent='가나산업', decision_names=names) == 'match'
    remainder = '나머지 피심인들은 조사에 적극 협조하여 10%를 감경한다.'
    assert adjustment_quote_status(value, quote + ' ' + remainder, respondent='가나산업',
                                   decision_names=names) == 'match'
