import hashlib
import json

import pytest

from kab import paths
from kab.calculator import VERSIONS, PenaltySteps, compute_penalty, ruleset_for
from kab.repro_cases import CASES_PATH
from kab.repro_cases import load_disclosed_cases as _load_cases
from kab.schema import Adj

RULES_DIR = paths.DATA / 'rules'


def load_disclosed_cases():
    """Step 4 cases (data/rules/재현사례.jsonl, git-ignored: it holds real final amounts)."""
    if not CASES_PATH.exists():
        pytest.skip(f'{CASES_PATH.name} 없음: 정답 기록(data/gold)이 있는 곳에서 `python3 -m kab calc-cases`로 만듦')
    return _load_cases()


def cut(pct, reason='감경'):
    return Adj(reason, '', '-', pct)


def add(pct, reason='가중'):
    return Adj(reason, '', '+', pct)


# ---------------------------------------------------------------- brief Step 2 (verbatim)

def test_mercedes_korea_reproduces_actual():
    r = ruleset_for("2017-10-13")
    s = compute_penalty(None, None, 1_200_000_000, [Adj("위반기간 1년 초과 2년 이내", "위반기간", "+", 10.0)], [], [], r)
    assert (s.after_adj1, s.final) == (1_320_000_000, 1_320_000_000)


def test_rounding_down_to_million():
    r = ruleset_for("2026-01-08")
    s = compute_penalty(1_234_567_890, 2.0, None, [], [Adj("조사협력", "조사협력", "-", 20.0)], [], r)
    assert s.final % 1_000_000 == 0 and s.final <= s.after_final_adj


def _rules_of(c):
    """Rules as the decision applies them: version and law by 부칙 when the end date is known, and the
    rounding unit the decision states."""
    from dataclasses import replace
    r = ruleset_for(c.date, violation_end=c.violation_end) if c.violation_end else ruleset_for(c.date)
    return replace(r, rounding_unit_krw=c.rounding_unit_krw) if c.rounding_unit_krw else r


def test_disclosed_sales_cases_reproduce():
    cases = load_disclosed_cases()   # Step 4에서 만든 data/rules/재현사례.jsonl
    assert len(cases) >= 10
    ok = [c for c in cases if compute_penalty(**c.inputs, rules=_rules_of(c)).final == c.final_amount_krw]
    assert len(ok) == len(cases), [c.key for c in cases if c not in ok]


def test_end_date_path_is_exercised_but_never_changes_a_real_result():
    # In 50 real cases the end date picks another 고시 version or law than the decision date does, and the
    # decision's own version reproduces. But the final amount is the same under the date-only RuleSet in
    # all 50: no real case has a version choice that changes the result. Only the constructed tests below
    # (cap by law of the violation, 1차 limit by version, 2021-12-30 boundary) check that behaviour.
    cases = [c for c in load_disclosed_cases() if c.violation_end]
    assert len(cases) >= 50
    moved = [c for c in cases if (ruleset_for(c.date).version, ruleset_for(c.date).law_regime)
             != (ruleset_for(c.date, c.violation_end).version, ruleset_for(c.date, c.violation_end).law_regime)]
    assert len(moved) >= 10, 'no real case where the end date picks another version or law'
    assert all(compute_penalty(**c.inputs, rules=_rules_of(c)).final == c.final_amount_krw for c in moved)
    differs = [c.key for c in moved
               if compute_penalty(**c.inputs, rules=ruleset_for(c.date)).final != compute_penalty(**c.inputs, rules=_rules_of(c)).final]
    assert differs == []   # if this ever fails, a real case now binds the version choice: update the docs


# ---------------------------------------------------------------- constructed: what no real case binds
# (In the 180 real cases neither the statutory cap nor the 1차 limit binds; these inputs make them bind.)

def test_statutory_cap_binds_and_follows_the_law_of_the_violation():
    inputs = dict(related_sales_krw=1_000_000_000, base_rate_pct=10.0, base_fixed_krw=None,
                  adj1=[add(100.0)], adj2=[], final_adj=[])     # base 100M -> 200M after 1차
    old = compute_penalty(**inputs, rules=ruleset_for('2022-03-01', violation_end='2021-12-29'))
    new = compute_penalty(**inputs, rules=ruleset_for('2022-03-01', violation_end='2021-12-30'))
    assert (old.after_final_adj, old.final) == (200_000_000, 100_000_000)      # 옛 제22조: 매출의 10%
    assert (new.after_final_adj, new.final) == (200_000_000, 200_000_000)      # 제43조: 20%, not binding
    inputs['adj1'] = [add(100.0)]
    inputs['base_rate_pct'] = 25.0                                              # 250M -> 500M, new cap 200M
    assert compute_penalty(**inputs, rules=ruleset_for('2022-03-01', violation_end='2022-01-05')).final == 200_000_000


def test_fixed_amount_cap_binds_old_and_new_law_by_end_date():
    inputs = dict(related_sales_krw=None, base_rate_pct=None, base_fixed_krw=3_000_000_000, adj1=[], adj2=[], final_adj=[])
    assert compute_penalty(**inputs, rules=ruleset_for("2020-01-01")).final == 2_000_000_000
    assert compute_penalty(**inputs, rules=ruleset_for('2022-01-01')).final == 3_000_000_000
    inputs['base_fixed_krw'] = 5_000_000_000
    assert compute_penalty(**inputs, rules=ruleset_for('2022-01-01')).final == 4_000_000_000


def test_first_step_limit_of_100_percent_binds_from_2017_21():
    inputs = dict(related_sales_krw=10_000_000_000, base_rate_pct=2.0, base_fixed_krw=None,
                  adj1=[add(100.0), add(50.0)], adj2=[], final_adj=[])  # base 200M, +150% asked
    assert compute_penalty(**inputs, rules=ruleset_for('2016-06-01')).after_adj1 == 500_000_000   # 2015-14호: no limit
    assert compute_penalty(**inputs, rules=ruleset_for('2017-12-01')).after_adj1 == 400_000_000   # 2017-21호: at most +100%
    assert compute_penalty(**inputs, rules=ruleset_for('2023-01-01')).after_adj1 == 400_000_000


def test_version_boundary_2021_12_30():
    assert ruleset_for('2022-03-01').version == '제2021-50호'
    assert ruleset_for('2022-03-01', violation_end='2021-12-29').version == '제2017-21호'
    assert ruleset_for('2022-03-01', violation_end='2021-12-30').version == '제2021-50호'
    assert ruleset_for('2021-12-29').version == '제2017-21호'          # decided the day before: old version


# ---------------------------------------------------------------- bid_cut_cues (R28)

def _decision_texts(*nos):
    """Texts of the given decisions from the 42 MB working copy (only these lines are parsed)."""
    f = paths.DATA / 'work' / 'decisions.jsonl'
    if not f.exists():
        pytest.skip('data/work/decisions.jsonl 없음')
    out = {}
    with open(f, encoding='utf-8') as fh:
        for line in fh:
            no = next((n for n in nos if f'"{n}"' in line[:300]), None)
            if no:
                out[no] = json.loads(line)['text']
                if len(out) == len(nos):
                    break
    return out


def test_bid_cut_cues_on_real_decisions():
    from kab.calculator import bid_cut_cues
    t = _decision_texts('의결2019-222', '의결2024-048', '의결2020-091', '의결2017-152', '의결2026-002')
    assert {'들러리', 'Ⅳ.1.다.(1)(마)'} <= set(bid_cut_cues(t['의결2019-222']))
    assert {'들러리', '감액 적용', 'Ⅳ.1.다.(1)(마)'} <= set(bid_cut_cues(t['의결2024-048']))
    assert {'탈락자', 'Ⅳ.1.다.(1)(마)'} <= set(bid_cut_cues(t['의결2020-091']))
    assert {'공동수급', 'Ⅳ.1.다.(1)(마)'} <= set(bid_cut_cues(t['의결2017-152']))   # written 'Ⅳ.1.다.(1).(마).1).'
    assert bid_cut_cues(t['의결2026-002']) == []


def test_bid_cut_cues_variants_and_whitespace():
    from kab.calculator import bid_cut_cues
    assert bid_cut_cues('탈락 사업자에 대해서는 산정기준을 감액 적용') == ['탈락 사업자', '감액 적용']
    assert bid_cut_cues('과징금고시 IV. 1. 다. (1) (마) 2)') == ['Ⅳ.1.다.(1)(마)']
    assert bid_cut_cues('Ⅳ.1.다.(1).(마).1).') == ['Ⅳ.1.다.(1)(마)']
    assert bid_cut_cues('Ⅳ.1.라.1)다)(1)') == ['Ⅳ.1.라.1)다)']
    assert bid_cut_cues('공동\n수급체를 구성') == ['공동수급']
    assert bid_cut_cues('') == [] and bid_cut_cues('관련매출액에 부과기준율을 곱하여') == []


# ---------------------------------------------------------------- 고시 versions

def test_version_list_matches_saved_texts():
    listed = json.loads((RULES_DIR / '고시_판목록.json').read_text(encoding='utf-8'))['versions']
    assert [(v['version'], v['effective_from']) for v in listed] == [(v.version, v.effective_from) for v in VERSIONS]
    for v in listed:
        f = RULES_DIR / v['file']
        assert hashlib.sha256(f.read_bytes()).hexdigest() == v['sha256'], v['file']
        head = f.read_text(encoding='utf-8').splitlines()[1]   # "[시행 2017. 11. 30.] [공정거래위원회고시 제2017-21호, …]"
        y, m, d = (int(x) for x in v['effective_from'].split('-'))
        assert f'[시행 {y}. {m}. {d}.]' in head and f'공정거래위원회고시 {v["version"]}' in head
        assert v['url'].startswith('https://www.law.go.kr/')


def test_ruleset_is_the_version_in_force_on_the_decision_date():
    assert ruleset_for('2016-02-15').version == '제2015-14호'
    assert ruleset_for('2017-10-13').version == '제2016-22호'      # 벤츠 건이 인용한 판
    assert ruleset_for('2017-11-30').version == '제2017-21호'      # 시행일 당일부터
    assert ruleset_for('2026-01-08').version == '제2024-21호'
    assert ruleset_for('2026-10-01').version == '제2026-3호'
    with pytest.raises(ValueError):
        ruleset_for('2015-10-06')
    with pytest.raises(ValueError):
        ruleset_for('2017.10.13')          # dates are compared as ISO strings


def test_ruleset_follows_transition_clauses_when_violation_end_is_given():
    # 의결2026-002: 2023-09-13 종료 → 2021-50호 + 현행 법 제43조 (의결서 각주 30·결론과 같음)
    r = ruleset_for('2026-01-08', violation_end='2023-09-13')
    assert (r.version, r.law_regime, r.cap_pct_of_sales, r.cap_fixed_krw) == ('제2021-50호', 'new40', 20.0, 4_000_000_000)
    # 의결2025-033: 2020-05-12 종료 → 2017-21호 + 옛 법 제22조 (의결서 <표 8>과 같음)
    r = ruleset_for('2025-02-27', violation_end='2020-05-12')
    assert (r.version, r.law_regime, r.cap_pct_of_sales, r.cap_fixed_krw) == ('제2017-21호', 'old19', 10.0, 2_000_000_000)
    # 2017-21호 부칙 ③: 시행 뒤 심의하는 모든 사건에 적용 → 더 거슬러 올라가지 않음
    assert ruleset_for('2018-03-01', violation_end='2010-01-01').version == '제2017-21호'
    # 2026-3호 부칙 제2조: 시행 전 종료 → 종전(2024-21호)
    assert ruleset_for('2026-10-01', violation_end='2025-12-31').version == '제2024-21호'
    assert ruleset_for('2026-10-01', violation_end='2026-05-01').version == '제2026-3호'


def test_old_and_new_law_caps_by_date():
    old, new = ruleset_for('2021-12-29'), ruleset_for('2021-12-30')
    assert (old.law_regime, old.cap_pct_of_sales, old.cap_fixed_krw) == ('old19', 10.0, 2_000_000_000)
    assert (new.law_regime, new.cap_pct_of_sales, new.cap_fixed_krw) == ('new40', 20.0, 4_000_000_000)


# ---------------------------------------------------------------- arithmetic

def test_mercedes_dealers_match_decision_tables():
    """의결2017-317 <표 30> 산정기준(원 미만 버림)과 <표 31> 부과과징금(1백만 원 미만 버림)."""
    r = ruleset_for('2017-10-13')
    rows = [(4_972_056_889, 248_602_844, 248_000_000), (2_230_439_339, 111_521_966, 111_000_000),
            (293_213_800, 14_660_690, 14_000_000), (909_998_666, 45_499_933, 45_000_000),
            (393_970_731, 19_698_536, 19_000_000), (367_953_690, 18_397_684, 18_000_000),
            (160_037_240, 8_001_862, 8_000_000), (111_061_630, 5_553_081, 5_000_000)]
    for sales, base, final in rows:
        s = compute_penalty(sales, 5.0, None, [], [], [], r)
        assert (s.base, s.after_adj1, s.after_adj2, s.after_final_adj, s.final) == (base, base, base, base, final)


def test_no_float_drift():
    # 100,000,000 × 4.35 / 100 in floats is 4349999.999999999
    s = compute_penalty(100_000_000, 4.35, None, [], [], [], ruleset_for('2020-01-01'))
    assert s.base == 4_350_000 and isinstance(s.base, int) and s.final == 4_000_000


def test_percentages_in_one_step_are_summed_on_the_same_base():
    s = compute_penalty(None, None, 100_000_000, [], [cut(20.0, '조사협력'), cut(10.0, '심의협조')], [],
                        ruleset_for('2023-01-01'))
    assert s.after_adj2 == 70_000_000          # not 100M × 0.8 × 0.9 = 72M


def test_increase_and_decrease_net_out_in_step_two():
    s = compute_penalty(None, None, 100_000_000, [], [add(10.0), cut(20.0)], [], ruleset_for('2023-01-01'))
    assert s.after_adj2 == 90_000_000


def test_each_step_starts_from_the_previous_result():
    s = compute_penalty(None, None, 100_000_000, [add(50.0)], [cut(20.0)], [cut(10.0)], ruleset_for('2023-01-01'))
    assert (s.base, s.after_adj1, s.after_adj2, s.after_final_adj, s.final) == (
        100_000_000, 150_000_000, 120_000_000, 108_000_000, 108_000_000)


def test_step_one_increase_limited_to_100_percent():
    s = compute_penalty(None, None, 100_000_000, [add(80.0), add(60.0)], [], [], ruleset_for('2023-01-01'))
    assert s.after_adj1 == 200_000_000


def test_step_two_change_limited_to_half():
    r = ruleset_for('2023-01-01')
    assert compute_penalty(None, None, 100_000_000, [], [cut(40.0), cut(30.0)], [], r).after_adj2 == 50_000_000
    assert compute_penalty(None, None, 100_000_000, [], [add(30.0), add(30.0)], [], r).after_adj2 == 150_000_000


def test_final_reduction_of_100_percent_or_more_gives_zero_not_negative():
    s = compute_penalty(None, None, 100_000_000, [], [], [cut(60.0), cut(50.0)], ruleset_for('2023-01-01'))
    assert (s.after_final_adj, s.final) == (0, 0)


def test_cap_then_rounding():
    # old law: cap 10% of related sales = 123,456,789; capped first, then cut below 1백만 원
    s = compute_penalty(1_234_567_890, 10.0, None, [add(50.0)], [], [], ruleset_for('2020-01-01'))
    assert s.after_final_adj == 185_185_183
    assert s.final == 123_000_000


def test_fixed_amount_cap_old_and_new_law():
    adj1 = [add(10.0, '위반기간 1년 초과 2년 이내')]
    old = compute_penalty(None, None, 1_900_000_000, adj1, [], [], ruleset_for('2020-01-01'))
    new = compute_penalty(None, None, 1_900_000_000, adj1, [], [], ruleset_for('2023-01-01'))
    assert (old.after_adj1, old.final) == (2_090_000_000, 2_000_000_000)
    assert (new.after_adj1, new.final) == (2_090_000_000, 2_090_000_000)


def test_rounding_unit_from_rules():
    from dataclasses import replace
    r = replace(ruleset_for('2020-01-01'), rounding_unit_krw=100_000)
    assert compute_penalty(12_345_678, 10.0, None, [], [], [], r).final == 1_200_000
    with pytest.raises(ValueError):
        compute_penalty(12_345_678, 10.0, None, [], [], [], replace(r, rounding_unit_krw=0))


def test_steps_are_plain_ints():
    s = compute_penalty(1_234_567_890, 2.0, None, [], [cut(20.0)], [], ruleset_for('2026-01-08'))
    assert isinstance(s, PenaltySteps)
    assert all(type(v) is int for v in (s.base, s.after_adj1, s.after_adj2, s.after_final_adj, s.final))
    assert (s.base, s.after_adj2, s.final) == (24_691_357, 19_753_086, 19_000_000)   # 24,691,357.8 × 0.8


def test_no_rounding_between_steps():
    # 6,666,667 × 10% = 666,666.7; +50% = 1,000,000.05 -> 1백만 원. Cutting each step to whole won
    # first would give 666,666 × 1.5 = 999,999 -> 0 원. The 고시 sets no rounding before IV.4.바.
    s = compute_penalty(6_666_667, 10.0, None, [add(50.0)], [], [], ruleset_for('2023-01-01'))   # cap 20%
    assert (s.base, s.after_adj1, s.final) == (666_666, 1_000_000, 1_000_000)


@pytest.mark.parametrize('args', [
    (None, None, None),                      # neither fixed nor rate-based
    (1_000_000, None, None),                 # sales without a rate
    (1_000_000, 2.0, 5_000_000),             # both kinds at once
    (None, 2.0, 5_000_000),
])
def test_rejects_unclear_base(args):
    with pytest.raises(ValueError):
        compute_penalty(*args, [], [], [], ruleset_for('2023-01-01'))


def test_rejects_bad_adjustment():
    r = ruleset_for('2023-01-01')
    with pytest.raises(ValueError):
        compute_penalty(None, None, 1_000_000, [Adj('x', '', '', 10.0)], [], [], r)
    with pytest.raises(ValueError):
        compute_penalty(None, None, 1_000_000, [add(-10.0)], [], [], r)


# ---------------------------------------------------------------- Step 4 case builder

def _rec(extractor, adj2, final_adj=None, sales_quote='가나 1,000,000,000 2%'):
    from kab.schema import GoldRecord, RespondentGold
    r = RespondentGold('주식회사 가나', related_sales_krw=1_000_000_000, base_rate_pct=2.0,
                       final_amount_krw=16_000_000, adj1=[], adj2=adj2, final_adj=final_adj or [])
    ev = {f'respondents[0].{k}': q for k, q in (
        ('related_sales_krw', sales_quote), ('base_rate_pct', '부과기준율 2%를 적용한다'),
        ('final_amount_krw', '가나 : 16,000,000원'), ('adj1', '1차 조정 사유가 없으므로'),
        ('adj2', '조사에 적극 협력한 점을 감안하여 100분의 20을 감경한다'),
        ('final_adj', '부과과징금 조정 사유가 없으므로'))}
    ev['rounding_unit_krw'] = '백만 원 미만의 금액을 버린'
    return GoldRecord('의결2099-001', 'new40', 1_000_000, [r], ev, extractor)


SRC = ('가나 1,000,000,000 2% 부과기준율 2%를 적용한다 1차 조정 사유가 없으므로 조사에 적극 협력한 점을 감안하여 '
       '100분의 20을 감경한다 부과과징금 조정 사유가 없으므로 백만 원 미만의 금액을 버린 가나 : 16,000,000원')


def test_build_case_from_agreeing_records_and_round_trip(tmp_path):
    from kab.repro_cases import build_disclosed_cases, load_disclosed_cases as load, write_cases
    rule, llm = _rec('rules', [cut(20.0, '조사에 적극 협력')]), _rec('llm', [cut(20.0, '조사협력 감경')])
    cases, left = build_disclosed_cases([(rule, llm)], {'의결2099-001': SRC}, {'의결2099-001': '2099-01-01'}, {})
    assert not left and len(cases) == 1
    c = cases[0]
    assert (c.key, c.date, c.source, c.rounding_unit_krw) == (
        '의결2099-001|주식회사 가나', '2099-01-01', {'adj1': 'agree', 'adj2': 'agree', 'final_adj': 'agree'}, 1_000_000)
    assert compute_penalty(**c.inputs, rules=ruleset_for('2026-01-08')).final == c.final_amount_krw
    write_cases(cases + [replace_excluded(c)], tmp_path / 'c.jsonl')
    assert load(tmp_path / 'c.jsonl') == cases
    assert len(load(tmp_path / 'c.jsonl', include_excluded=True)) == 2


def replace_excluded(c):
    from dataclasses import replace
    return replace(c, key=c.key + ' #2', excluded='사유')


def test_build_case_needs_source_reading_when_lists_differ():
    from kab.repro_cases import build_disclosed_cases
    rule, llm = _rec('rules', [cut(20.0), cut(10.0)]), _rec('llm', [cut(20.0)])
    args = ([(rule, llm)], {'의결2099-001': SRC}, {'의결2099-001': '2099-01-01'})
    cases, left = build_disclosed_cases(*args, {})
    assert cases == [] and left['not_read'] == 1
    read = {'의결2099-001|주식회사 가나': {'adj2': [{'direction': '-', 'pct': 20.0, 'reason_text': '원문 확인'}],
                                      'excluded': '사유'}}
    cases, left = build_disclosed_cases(*args, read)
    assert len(cases) == 1 and cases[0].source['adj2'] == 'read' and cases[0].excluded == '사유'
    assert [(a.direction, a.pct) for a in cases[0].inputs['adj2']] == [('-', 20.0)]


def test_build_case_drops_quotes_not_in_source():
    from kab.repro_cases import build_disclosed_cases
    rule = _rec('rules', [cut(20.0)], sales_quote='없는 인용 1,000,000,000')
    cases, left = build_disclosed_cases([(rule, _rec('llm', [cut(20.0)]))], {'의결2099-001': SRC},
                                        {'의결2099-001': '2099-01-01'}, {})
    assert cases == [] and left['quote_not_in_source'] == 1


def test_bid_cut_cues_whole_decision_is_not_a_respondent_passage():
    # 의결2020-171 is not a bid-rigging cut case for its respondents, yet its whole text carries a cue;
    # the respondent's own sales row does not. Apply bid_cut_cues to the latter only.
    from kab.calculator import bid_cut_cues
    text = _decision_texts('의결2020-171')['의결2020-171']
    assert bid_cut_cues(text) != []
    case = next(c for c in load_disclosed_cases() if c.decision_no == '의결2020-171')
    assert bid_cut_cues(case.quotes['related_sales_krw'][0]) == []


# ---------------------------------------------------------------- R31: unknown end date

def test_candidate_rulesets_are_every_version_the_transition_clauses_can_pick():
    from datetime import date, timedelta
    from kab.calculator import candidate_rulesets
    assert candidate_rulesets('2017-10-13') == [ruleset_for('2017-10-13')]      # no 부칙 hands it back
    c = candidate_rulesets('2026-01-08')
    assert c[0] == ruleset_for('2026-01-08')                                     # decision-date version first
    assert [(r.version, r.law_regime) for r in c] == [
        ('제2024-21호', 'new40'), ('제2021-50호', 'new40'), ('제2017-21호', 'old19')]
    assert [(r.version, r.law_regime) for r in candidate_rulesets('2026-05-01')] == [
        ('제2026-3호', 'new40'), ('제2024-21호', 'new40'), ('제2021-50호', 'new40'), ('제2017-21호', 'old19')]
    for day in ('2022-03-01', '2026-05-01'):
        picks, d = set(), date(2014, 1, 1)                 # every end date up to the decision picks one of them
        while d.isoformat() <= day:
            picks.add(ruleset_for(day, violation_end=d.isoformat()))
            d += timedelta(days=1)
        assert picks == set(candidate_rulesets(day))
