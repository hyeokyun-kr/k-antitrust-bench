import json
import math
from dataclasses import replace

import pytest

from kab.grader import load_items, parse_answer, score, self_check
from kab.items import Item


def item(task, answer):
    return Item(f'{task}-x-r01', task, '의결2026-002', '2026-01-08', 'X', {}, answer, {})


def test_parse_answer_fenced_and_units():
    raw = '설명…\n```json\n{"final": "312,000,000원", "base": 1, "after_adj1": 1, "after_adj2": 1}\n```'
    assert parse_answer(raw, "T5syn")["final"] == 312_000_000


def test_parse_answer_korean_amount_and_rate_forms():
    a = parse_answer('{"final": "3억 1,200만 원", "base": "312,000,000"}', 'T5syn')
    assert a["final"] == 312_000_000 and a["base"] == 312_000_000
    assert parse_answer('{"gravity": "중대", "base_rate_pct": "100분의 2"}', 'T3L1')["base_rate_pct"] == 2.0
    assert parse_answer('{"gravity": "중대", "base_rate_pct": "2%"}', 'T3L1')["base_rate_pct"] == 2.0


def test_parse_answer_first_object_trailing_text_and_none():
    assert parse_answer('앞 {깨짐} 그리고 {"a": 1} 뒤 {"b": 2} 끝', 'T1') == {"a": 1}
    assert parse_answer('{"articles": ["40-1-1"]} 이상입니다', 'T1') == {"articles": ["40-1-1"]}
    assert parse_answer('답할 수 없습니다', 'T1') is None
    assert parse_answer('[1, 2]', 'T1') is None


def test_score_t1_set_order_free():
    it = item("T1", answer={"articles": ["40-1-1", "40-1-3"]})
    s = score(it, '{"articles": ["40-1-3", "40-1-1"]}')
    assert s.correct and s.parts["exact"] and s.parts["mapped"] and not s.parts["lossy"]
    assert not score(it, '{"articles": ["40-1-1"]}').correct


@pytest.mark.parametrize('article', [
    '제19조-제1항-제1호', '19조-1항-1호', '제19조제1항제1호', '19-1-1', '제19조 제1항 제1호',
    '제19조-1-1', '19조-1-1',
])
def test_t1_equivalent_article_formats(article):
    it = item('T1', {'articles': ['19-1-1']})
    result = score(it, json.dumps({'articles': [article]}, ensure_ascii=False))
    assert result.correct and result.parts['mapped'] and not result.parse_fail


def test_score_t1_old_new_numbering_mapped_not_exact():
    it = item("T1", answer={"articles": ["19-1-1"]})
    s = score(it, '{"articles": ["40-1-1"]}')
    assert not s.correct and not s.parts["exact"] and s.parts["mapped"]


def test_score_t1_lossy_flag():
    it = item("T1", answer={"articles": ["19-1-9"]})
    assert score(it, '{"articles": ["19-1-9"]}').parts["lossy"]
    it2 = item("T1", answer={"articles": ["40-1-1"]})
    assert score(it2, '{"articles": ["19-1-9"]}').parts["lossy"]


def test_score_t2_date_notations_and_bases():
    it = item("T2", {"start": "2021-05-17", "start_basis": "합의일", "end": "2022-01-05", "end_basis": "실행종료일"})
    s = score(it, json.dumps({"start": "2021. 5. 17.", "start_basis": "합의일",
                              "end": "2022년 1월 5일", "end_basis": "실행종료일"}, ensure_ascii=False))
    assert s.correct
    s = score(it, json.dumps({"start": "2021-05-17", "start_basis": "합의일",
                              "end": "2022-01-05", "end_basis": "기타"}, ensure_ascii=False))
    assert not s.correct and s.parts["end"] and not s.parts["end_basis"] and s.parts["start"]


def test_score_t3_rate_tolerance():
    it = item("T3L1", answer={"gravity": "중대성약함", "base_rate_pct": 2.0})
    assert score(it, '{"gravity": "중대성약함", "base_rate_pct": "2.0%"}').correct
    assert not score(it, '{"gravity": "중대", "base_rate_pct": 2.0}').correct
    assert score(it, '{"gravity": " 중대성약함 ", "base_rate_pct": 2.001}').correct
    assert not score(it, '{"gravity": "중대성약함", "base_rate_pct": 2.01}').correct


def test_score_t4_multiset_and_order():
    a = {"adj1": [{"code": "조사협력", "direction": "-", "pct": 10.0}, {"code": "조사협력", "direction": "-", "pct": 10.0}],
         "adj2": [], "final_adj": [{"code": "자진시정", "direction": "-", "pct": 20.0}]}
    it = item("T4", a)
    assert score(it, json.dumps(a, ensure_ascii=False)).correct
    single = dict(a, adj1=[a["adj1"][0]])
    s = score(it, json.dumps(single, ensure_ascii=False))
    assert not s.correct and not s.parts["adj1"] and s.parts["adj2"] and s.parts["final_adj"]
    two = [{"code": "자진시정", "direction": "-", "pct": 20.0}, {"code": "조사협력", "direction": "+", "pct": 5}]
    it2 = item("T4", {"adj1": two, "adj2": [], "final_adj": []})
    rev = {"adj1": two[::-1], "adj2": [], "final_adj": []}
    assert score(it2, json.dumps(rev, ensure_ascii=False)).correct
    pct_str = {"adj1": [dict(two[0], pct="20%"), two[1]], "adj2": [], "final_adj": []}
    assert score(it2, json.dumps(pct_str, ensure_ascii=False)).correct


def test_score_t5_parts_and_logdist():
    it = item("T5syn", answer={"base": 100, "after_adj1": 100, "after_adj2": 80, "final": 80})
    s = score(it, '{"base": 100, "after_adj1": 100, "after_adj2": 80, "final": 90}')
    assert not s.correct and s.parts["after_adj2"] and s.log_dist > 0
    assert s.log_dist == pytest.approx(abs(math.log10(90) - math.log10(80)))


def test_score_t5_tolerance_only_for_intermediate_steps():
    it = item("T5orig", answer={"base": 100, "after_adj1": 100, "after_adj2": 80, "final": 80})
    s = score(it, '{"base": 101, "after_adj1": 99, "after_adj2": 82, "final": 80}')
    assert s.correct and s.parts["base"] and s.parts["after_adj1"] and not s.parts["after_adj2"]
    s = score(it, '{"base": 100, "after_adj1": 100, "after_adj2": 80, "final": 81}')
    assert not s.correct and not s.parts["final"]


def test_t5_logdist_none_when_nonpositive_or_missing():
    it = item("T5syn", answer={"base": 100, "after_adj1": 100, "after_adj2": 80, "final": 80})
    assert score(it, '{"base": 1, "after_adj1": 1, "after_adj2": 1, "final": 0}').log_dist is None
    assert score(it, '{"base": 1}').log_dist is None
    zero = item("T5syn", answer={"base": 0, "after_adj1": 0, "after_adj2": 0, "final": 0})
    assert score(zero, '{"final": 5}').log_dist is None
    assert score(it, '{"final": 80}').log_dist == 0


def test_missing_keys_scored_false_not_parse_fail():
    s = score(item("T3L1", {"gravity": "중대", "base_rate_pct": 2.0}), '{"gravity": "중대"}')
    assert not s.parse_fail and not s.correct
    assert s.parts["gravity"] and not s.parts["base_rate_in_band"] and not s.parts["base_rate_exact"]
    assert s.parts["missing:base_rate_pct"]


def test_parse_fail_counted():
    s = score(item("T1", answer={"articles": ["40-1-1"]}), "답할 수 없습니다")
    assert s.parse_fail and not s.correct


def test_self_check_small(tmp_path):
    rows = [item("T1", {"articles": ["40-1-1"]}), item("T5syn", {"base": 5, "after_adj1": 5, "after_adj2": 5, "final": 5})]
    p = tmp_path / "T1.jsonl"
    from dataclasses import asdict
    p.write_text(json.dumps(asdict(rows[0]), ensure_ascii=False) + "\n", encoding="utf-8")
    (tmp_path / "T5syn.jsonl").write_text(json.dumps(asdict(rows[1]), ensure_ascii=False) + "\n", encoding="utf-8")
    res = self_check(load_items(tmp_path))
    assert res["plain"]["T1"]["correct"] == 1 and res["plain"]["T5syn"]["correct"] == 1
    assert res["plain"]["T1"]["mapped"] == res["plain"]["T1"]["exact"] == 1
    assert res["wrapped"]["T5syn"]["correct"] == 1 and res["t5_off_by_one"]["T5syn"]["correct"] == 0


def test_t5_fractional_final_is_wrong_not_truncated():
    it = item("T5syn", {"base": 80, "after_adj1": 80, "after_adj2": 80, "final": 80})
    for v in ('80.9', '"80.9"', '312000000.9'):
        s = score(it, '{"base": 80, "after_adj1": 80, "after_adj2": 80, "final": %s}' % v)
        assert not s.correct and s.log_dist is None, v
    assert score(it, '{"base": 80.9, "after_adj1": 80, "after_adj2": 80, "final": 80}').parts["base"] is False
    s = score(it, '{"base": 80, "after_adj1": 80, "after_adj2": 80, "final": 80.0}')
    assert s.correct and s.log_dist == 0


def test_t5_intermediate_tolerance_boundary():
    it = item("T5syn", {"base": 100, "after_adj1": 100, "after_adj2": 80, "final": 80})
    s = score(it, '{"base": 101, "after_adj1": 102, "after_adj2": 79, "final": 81}')
    assert s.parts["base"] and not s.parts["after_adj1"] and s.parts["after_adj2"]
    assert not s.parts["final"] and not s.correct


def test_t1_extra_article_fails():
    it = item("T1", {"articles": ["40-1-1"]})
    s = score(it, '{"articles": ["40-1-1", "40-1-3"]}')
    assert not s.correct and not s.parts["exact"]


def test_t4_duplicated_row_in_one_step_fails():
    row = {"code": "조사협력", "direction": "-", "pct": 10.0}
    it = item("T4", {"adj1": [row], "adj2": [], "final_adj": []})
    s = score(it, json.dumps({"adj1": [row, row], "adj2": [], "final_adj": []}, ensure_ascii=False))
    assert not s.correct and not s.parts["adj1"] and s.parts["adj2"] and s.parts["final_adj"]


def test_t1_string_reads_every_article_and_rejects_unconsumed_tokens():
    single = item('T1', {'articles': ['19-1-8']})
    both = item('T1', {'articles': ['19-1-8', '40-1-9']})
    raw = json.dumps({'articles': '제19조 제1항 제8호 및 제40조 제1항 제9호'}, ensure_ascii=False)
    wrong = score(single, raw)
    assert not wrong.correct and not wrong.parse_fail and not wrong.parts['mapped']
    assert score(both, raw).correct
    for text in ('제19조 제1항 제8호 임의 문구', '19-1-8 garbage', '제19조 제1항 제8호 및',
                 '제19조 제1항 제8호, 제40조', '제19조-제1항-제8호 위반', '제19조--제1항-제8호',
                 '제19조-1-8 위반'):
        bad = score(single, json.dumps({'articles': text}, ensure_ascii=False))
        assert bad.format_error and not bad.parse_fail and not bad.correct
    chain = item('T1', {'articles': ['19-1-1', '19-1-2', '19-1-3']})
    assert score(chain, '{"articles":"구법 제19조 제1항 제1호 내지 제3호"}').correct


def test_t5_requires_grouped_commas_and_accepts_scaled_amount_without_won():
    small = item('T5orig', {'base': 800, 'after_adj1': 800, 'after_adj2': 800, 'final': 800})
    assert not score(small, '{"final": "80,0원"}').correct
    assert not score(small, '{"base": "80,0원", "final": 800}').parts['base']
    large = item('T5syn', {'base': 312_000_000, 'after_adj1': 312_000_000, 'after_adj2': 312_000_000,
                           'final': 312_000_000})
    assert score(large, '{"final": "3억 1200만"}').correct
    assert score(large, '{"final": "312,000,000원"}').correct


# ---------------------------------------------------------------- 등급 + 구간

def banded(answer, low, high, inclusive=False, task="T3L1"):
    band = {"version": "제2021-50호", "low": low, "high": high, "high_inclusive": inclusive, "basis": "violation_end"}
    return Item(f'{task}-x-r01', task, '의결2026-002', '2026-01-08', 'X', {}, answer, {"rate_band": band})


def test_t3_correct_is_grade_and_rate_inside_the_gold_band():
    it = banded({"gravity": "중대", "base_rate_pct": 3.0}, 3.0, 10.5)
    s = score(it, '{"gravity": "중대", "base_rate_pct": 8}')
    assert s.correct and s.parts == {"gravity": True, "base_rate_in_band": True, "base_rate_exact": False}
    exact = score(it, '{"gravity": "중대", "base_rate_pct": "3%"}')
    assert exact.correct and exact.parts["base_rate_exact"]
    assert not score(it, '{"gravity": "매우중대", "base_rate_pct": 8}').correct
    assert not score(it, '{"gravity": "중대", "base_rate_pct": 2.9}').correct


@pytest.mark.parametrize(("rate", "inclusive", "ok"), [(10.5, False, False), (10.499, False, True),
                                                     (20, True, True), (20.001, True, False)])
def test_t3_band_upper_end_follows_the_notice_words(rate, inclusive, ok):
    it = banded({"gravity": "중대", "base_rate_pct": 3.0}, 3.0, 20.0 if inclusive else 10.5, inclusive)
    assert score(it, json.dumps({"gravity": "중대", "base_rate_pct": rate})).parts["base_rate_in_band"] is ok


def test_t3_without_band_is_scored_on_the_exact_rate():
    it = item("T3L2", {"gravity": "중대", "base_rate_pct": 40.0})
    it.meta["rate_off_table"] = True
    s = score(it, '{"gravity": "중대", "base_rate_pct": 40}')
    assert s.correct and s.parts["base_rate_in_band"] and s.parts["base_rate_exact"]
    assert not score(it, '{"gravity": "중대", "base_rate_pct": 5}').correct


def test_self_check_is_full_marks_with_and_without_bands(tmp_path):
    from dataclasses import asdict
    rows = [banded({"gravity": "중대", "base_rate_pct": 3.0}, 3.0, 7.0),
            banded({"gravity": "매우중대", "base_rate_pct": 10.0}, 7.0, 10.0, True),
            item("T3L1", {"gravity": "중대", "base_rate_pct": 40.0})]
    (tmp_path / "T3L1.jsonl").write_text(''.join(
        json.dumps(asdict(replace(r, item_id=f'T3L1-x-r{i:02d}')), ensure_ascii=False) + "\n"
        for i, r in enumerate(rows)), encoding="utf-8")
    res = self_check(load_items(tmp_path))
    assert res["plain"]["T3L1"] == {"items": 3, "correct": 3, "parse_fail": 0}
    assert res["wrapped"]["T3L1"]["correct"] == 3


# ---------------------------------------------------------------- T2 시작 근거 복수 인정

def test_t2_start_basis_accepts_the_alternative():
    gold = {"start": "2015-03-03", "start_basis": "실행개시일", "start_basis_alt": ["기타"],
            "end": "2016-07-07", "end_basis": "실행종료일"}
    it = item("T2", gold)
    for basis in ("실행개시일", "기타"):
        s = score(it, json.dumps({**{k: v for k, v in gold.items() if k != "start_basis_alt"}, "start_basis": basis}))
        assert s.correct and s.parts["start_basis"]
    assert not score(it, json.dumps({**gold, "start_basis": "합의일"})).correct
    plain = item("T2", {k: v for k, v in gold.items() if k != "start_basis_alt"})
    assert not score(plain, json.dumps({**gold, "start_basis": "기타"})).correct


def test_t2_null_start_basis_alt_is_no_alternative():
    gold = {"start": "2015-03-03", "start_basis": "실행개시일", "start_basis_alt": None,
            "end": "2016-07-07", "end_basis": "실행종료일"}
    it = item("T2", gold)
    assert score(it, json.dumps({**gold, "start_basis": "실행개시일"})).correct
    assert not score(it, json.dumps({**gold, "start_basis": "기타"})).correct


# ---------------------------------------------------------------- 검토 결과: T4 복수 정답(한 문장에 두 사유)

def test_t4_accepts_a_designated_alternative_list_only_in_its_step():
    gold = {"adj1": [], "adj2": [{"code": "조사협력", "direction": "-", "pct": 20.0}],
            "final_adj": [{"code": "부당이득미미", "direction": "-", "pct": 10.0}],
            "final_adj_alt": [[{"code": "비주도", "direction": "-", "pct": 10.0}]]}
    it = item("T4", gold)
    answer = {k: gold[k] for k in ("adj1", "adj2", "final_adj")}
    assert score(it, json.dumps(answer, ensure_ascii=False)).correct
    alt = dict(answer, final_adj=[{"code": "비주도", "direction": "-", "pct": 10.0}])
    assert score(it, json.dumps(alt, ensure_ascii=False)).correct
    # 율이 다르거나 다른 단계에 쓰면 틀림
    assert not score(it, json.dumps(dict(alt, final_adj=[{"code": "비주도", "direction": "-", "pct": 20.0}]),
                                    ensure_ascii=False)).correct
    wrong_step = dict(answer, adj2=[{"code": "비주도", "direction": "-", "pct": 20.0}])
    assert not score(it, json.dumps(wrong_step, ensure_ascii=False)).parts["adj2"]
    plain = item("T4", answer)
    assert not score(plain, json.dumps(alt, ensure_ascii=False)).correct
    assert score(item("T4", dict(answer, final_adj_alt=None)), json.dumps(answer, ensure_ascii=False)).correct


# T1: 결론의 '법령의 적용' 문장이 위반 조문과 함께 '적용'하는 시정조치·과징금 조문은 정답에 없으면 무시한다.
@pytest.mark.parametrize('gold, answer', [
    (['19-1-8'], ['19-1-8', '22']),                      # 옛 법: 과징금 제22조
    (['19-1-8'], ['19-1-8', '21', '22']),                # 옛 법: 시정조치 제21조 + 과징금
    (['19-1-8'], ['19-1-8', '제22조']),
    (['19-1-8'], ['19-1-8', '43']),                      # 옛 법 위반에도 '법 제43조 또는 구법 제22조'를 적용한 의결
    (['19-1-8'], '제19조 제1항 제8호 및 제22조'),           # 문자열 한 줄 안의 과징금 조문
    (['40-1-8'], ['40-1-8', '43']),                      # 지금 법: 과징금 제43조
    (['40-1-8'], ['40-1-8', '42', '43-1']),              # 지금 법: 시정조치 제42조
    (['26-1-1'], ['26-1-1', '27', '28']),                # 옛 법 사업자단체: 제27조·제28조
])
def test_t1_ignores_remedy_and_fine_articles(gold, answer):
    s = score(item('T1', {'articles': gold}), json.dumps({'articles': answer}, ensure_ascii=False))
    assert s.correct and s.parts['exact'] and s.parts['mapped'] and not s.format_error


def test_t1_ignored_articles_keep_old_new_numbering_mapped_not_exact():
    s = score(item('T1', {'articles': ['19-1-8']}), '{"articles": ["40-1-8", "43"]}')
    assert s.parts['mapped'] and not s.parts['exact'] and not s.correct and not s.format_error


def test_t1_new_law_gold_does_not_ignore_old_law_sanction_numbers():
    # 현행법 제21조·제22조는 상호출자·순환출자 금지(위반 조문)라 현행법 정답에서는 빼지 않는다.
    new = item('T1', {'articles': ['40-1-8']})
    bare = score(new, '{"articles": ["40-1-8", "22"]}')
    assert bare.format_error and not bare.correct
    for extra in ('21-1', '22-1'):
        s = score(new, json.dumps({'articles': ['40-1-8', extra]}))
        assert not s.correct and not s.parts['mapped'] and not s.format_error
    assert not score(new, '{"articles": ["19-1-8", "22"]}').parts['mapped']
    assert score(new, '{"articles": ["40-1-8", "42", "43"]}').correct


def test_t1_strict_scoring_keeps_sanction_articles():
    old = item('T1', {'articles': ['19-1-8']})
    strict = score(old, '{"articles": ["19-1-8", "22"]}', ignore_sanctions=False)
    assert strict.format_error and not strict.correct
    readable = score(old, '{"articles": ["19-1-8", "22-1"]}', ignore_sanctions=False)
    assert not readable.correct and not readable.format_error
    assert score(old, '{"articles": ["19-1-8", "22"]}').correct
    assert score(old, '{"articles": ["19-1-8"]}', ignore_sanctions=False).correct


@pytest.mark.parametrize('answer', [['22'], ['21', '22'], '제22조', ['43']])
def test_t1_remedy_and_fine_articles_alone_are_wrong_not_format_errors(answer):
    s = score(item('T1', {'articles': ['19-1-8']}), json.dumps({'articles': answer}, ensure_ascii=False))
    assert not s.correct and not s.parts['exact'] and not s.parts['mapped'] and not s.format_error


def test_t1_violation_articles_still_match_exactly_beside_ignored_ones():
    both = item('T1', {'articles': ['19-1-1', '19-1-3']})
    assert not score(both, '{"articles": ["19-1-1", "22"]}').parts['mapped']          # 위반 조문 하나 빠짐
    wrong = score(item('T1', {'articles': ['19-1-8']}), '{"articles": ["19-1-7", "22"]}')
    assert not wrong.correct and not wrong.parts['mapped'] and not wrong.format_error
    extra = score(item('T1', {'articles': ['19-1-8']}), '{"articles": ["19-1-8", "19-1-1", "22"]}')
    assert not extra.correct and not extra.parts['mapped']


def test_t1_other_unreadable_articles_stay_format_errors():
    for answer in (['19-1-8', '24'], ['19-1-8', '22의2'], ['26-1-1', '22'], '제22조 내지 제3호'):
        gold = ['26-1-1'] if answer[0] == '26-1-1' else ['19-1-8']
        s = score(item('T1', {'articles': gold}), json.dumps({'articles': answer}, ensure_ascii=False))
        assert s.format_error and not s.correct, answer


def test_t1_gold_with_a_remedy_or_fine_article_still_requires_it():
    # 지금 정답에는 이런 문항이 없다(위반 조문만 둠). 생기면 그 조문은 무시하지 않는다.
    it = item('T1', {'articles': ['19-1-8', '22-1']})
    assert not score(it, '{"articles": ["19-1-8"]}').correct
    assert score(it, '{"articles": ["19-1-8", "22-1"]}').correct
    assert score(it, '{"articles": ["19-1-8", "22-1", "21"]}').correct
