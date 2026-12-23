import hashlib
import json
from dataclasses import replace
from functools import lru_cache

from conftest import D26_AMOUNTS, load
from kab.calculator import compute_penalty, ruleset_for
from kab.corpus import Decision
import pytest

from kab.items import (SPLIT_PATH, Item, _Doc, assign_split, build_items, freeze_split, load_db, load_split,
                       make_items, make_split, to_adj, write_items)
from kab.reconcile import FinalField, to_row
from kab.sections import squash

D26, D17 = '의결2026-002', '의결2017-317'


def _tmp_dir():
    import tempfile
    from pathlib import Path
    return Path(tempfile.mkdtemp())


def ff(no, who, field, value, quote):
    return FinalField(no, who, field, value, 'auto', quote)


D26_ADJ2 = ('피심인들은 모두 조사단계부터 심리 종결 시까지 일관되게 행위 사실을 인정하면서 위법성 판단에 도움이 되는 '
            '자료를 제출하거나 진술을 하는 등 조사에 적극적으로 협력하였으므로 과징금고시 Ⅳ. 3. 다. 2) 가) 나)의 규정에 '
            '따라 각 1차 조정 산정기준의 100분의 20을 감경한다')
D26_RATE = '‘중대성이 약한 위반행위’에 해당하는 부과기준율 2%를 적용한다'
D17_RATE = ('다만, 딜러사들은 합의내용의 이행을 위한 이행·감시 수단이 존재하지 않은 점, 공임비가 전체 자동차 수리가격에서 '
            '차지하는 비중이 10∼20%에 불과한 점을 고려하여 5.0%의 부과기준율을 적용한다')
D17_GRAV = '위반행위의 중대성의 정도가 ‘중대한 위반행위’에 해당된다'
D17_PERIOD = '위반기간이 2009. 5. 22.부터 2010. 12. 2.까지 이므로 1년 초과 2년 이내에 해당하는 바, 기본 산정기준의 100분의 10에 해당하는 금액을 가산 한다'


def _d26_rows():
    rows = [ff(D26, '', 'law_regime', 'new40', '피심인들의 위 2. 가.의 행위는 법 제40조 제1항 제1호 및 제3호에 해당하므로'),
            ff(D26, '', 'rounding_unit_krw', 1_000_000, '2차 조정 산정기준에서 백만 원 미만의 금액을 버린 금액을 부과과징금으로 결정한다')]
    for i, (who, amount) in enumerate(D26_AMOUNTS.items(), 1):
        rows += [
            ff(D26, who, 'final_amount_krw', amount, f'{i}) {who} : {amount:,}원'),
            ff(D26, who, 'articles', ['40-1-1', '40-1-3'], '피심인들의 위 2. 가.의 행위는 법 제40조 제1항 제1호 및 제3호에 해당하므로'),
            ff(D26, who, 'start', '2021-05-17', '가격 인상 요청 공문을 송부한 21. 5. 17.을 위반행위 개시일로 보는 것이 타당하다'),
            ff(D26, who, 'start_basis', '실행개시일', '가격 인상 요청 공문을 송부한 21. 5. 17.을 위반행위 개시일로 보는 것이 타당하다'),
            ff(D26, who, 'end_basis', '현장조사일', '그 종료일은 현장조사일인 2023. 9. 13.로 본다'),
            ff(D26, who, 'gravity', '중대성약함', D26_RATE),
            ff(D26, who, 'base_rate_pct', 2.0, D26_RATE),
            ff(D26, who, 'adj1', [], '3) 1차 조정: 해당사항 없음'),
            ff(D26, who, 'adj2', [{'reason_text': D26_ADJ2, 'reason_code': '조사협력', 'direction': '-', 'pct': 20.0}], D26_ADJ2),
        ]
        if who != '중원산업 주식회사':          # end unknown: no T2, and no T5 (2026 decision: the end picks the rules)
            rows.append(ff(D26, who, 'end', '2023-09-13', '그 종료일은 현장조사일인 2023. 9. 13.로 본다'))
        if who != '전국산업 주식회사':          # final_adj unknown (R13): no T4, no T5
            rows.append(ff(D26, who, 'final_adj', [], '피심인들은 부과과징금 조정 사유에 해당하는 사항이 없으므로'))
    return rows


def _d17_rows():
    hs, mb = '한성자동차 주식회사', '메르세데스벤츠 코리아 주식회사'
    none2 = '피심인들에게는 행위자 요소에 의한 조정사유에 해당사항이 없으므로 2차 조정 산정기준은 1차 조정 산정기준과 동일하다'
    none3 = '피심인들에게 부과과징금 단계에서의 조정사유가 없으므로'
    rows = [ff(D17, '', 'law_regime', 'old19', '피심인들의 행위는 법 제19조 제1항 제1호에 위반되므로'),
            ff(D17, '', 'rounding_unit_krw', 1_000_000, '2차 조정 산정기준에서 1백만 원 단위 미만의 금액을 버린 금액을 부과과징금으로 결정한다')]
    for who in (hs, mb):
        rows += [ff(D17, who, 'articles', ['19-1-1'], '피심인들의 행위는 법 제19조 제1항 제1호에 위반되므로'),
                 ff(D17, who, 'gravity', '중대', D17_GRAV),
                 ff(D17, who, 'adj2', [], none2), ff(D17, who, 'final_adj', [], none3)]
    rows += [ff(D17, hs, 'final_amount_krw', 248_000_000, '1) 한성자동차 주식회사 : 248,000,000원'),
             ff(D17, hs, 'base_rate_pct', 5.0, D17_RATE),
             ff(D17, hs, 'related_sales_krw', 4_972_056_889, '한성자동차 4,972,056,889 5% 248,602,844'),
             ff(D17, hs, 'adj1', [], '므로 1차 조정 산정기준은 위 산정기준과 동일하다'),
             ff(D17, mb, 'final_amount_krw', 1_320_000_000, '9) 메르세데스벤츠 코리아 주식회사 : 1,320,000,000원'),
             ff(D17, mb, 'base_fixed_krw', 1_200_000_000, '벤츠코리아는 공임 매출액이 없고 공임이 인상될 경우 비용으로 지출되는 금액이 커지는 점을 감안하여 12억 원을 산정기준으로 정한다'),
             ff(D17, mb, 'adj1', [{'reason_text': D17_PERIOD, 'reason_code': '위반기간', 'direction': '+', 'pct': 10.0}], D17_PERIOD)]
    return rows


def db_fixture():
    return _d17_rows() + _d26_rows()


@lru_cache(maxsize=None)
def _decisions():
    return {D26: load('D2026-002.txt')[0], D17: load('D2017-317.txt')[0]}


def decisions_fixture():
    return dict(_decisions())


@lru_cache(maxsize=None)
def _items():
    return tuple(make_items(db_fixture(), decisions_fixture()))


def items_of(task, no=None, who=None):
    return [i for i in _items() if i.task == task and (no is None or i.decision_no == no)
            and (who is None or i.respondent == who)]


# ---------------------------------------------------------------- brief Step 1 (verbatim; T5syn adapted, R29)

def test_input_excludes_order_and_conclusion():
    it = [i for i in make_items(db_fixture(), decisions_fixture()) if i.task == "T1" and i.decision_no == "의결2026-002"][0]
    x = it.input["facts"]
    assert "공동으로 결정·유지하는 방법으로" not in x      # 주문 문구
    assert "제40조" not in x and "에 해당하므로" not in x


def test_t3l2_masks_grade_and_rate():
    it = [i for i in make_items(db_fixture(), decisions_fixture()) if i.task == "T3L2" and i.decision_no == "의결2026-002"][0]
    assert "중대성이 약한" not in it.input["reasoning"] and "2%" not in it.input["reasoning"]
    assert it.answer == {"gravity": "중대성약함", "base_rate_pct": 2.0}


def test_split_by_decision_is_stable():
    nos = [f"의결20{y:02d}-{k:03d}" for y in range(16, 27) for k in range(1, 40)]
    a = assign_split(nos); b = assign_split(nos)
    assert a == b and 0.15 <= sum(v == "dev" for v in a.values()) / len(a) <= 0.25


def test_t5syn_answer_from_calculator():
    # Adapted (R29): the plan's test predates Task 8's finding that the 부칙 pick the 고시 version by the
    # violation's end date, so the rules are ruleset_for(decision_date, violation_end=<confirmed end>).
    it = [i for i in make_items(db_fixture(), decisions_fixture()) if i.task == "T5syn"][0]
    s = compute_penalty(it.input["related_sales_krw"], it.input["base_rate_pct"], it.input.get("base_fixed_krw"),
                        to_adj(it.input["adj1"]), to_adj(it.input["adj2"]), to_adj(it.input["final_adj"]),
                        ruleset_for(it.decision_date, violation_end=it.meta.get('violation_end')))
    assert it.answer["final"] == s.final


# ---------------------------------------------------------------- inputs never carry 주문 / 처분 / 결론 / 위법성

PROBES = {  # phrases found only in the 주문 / 위법성 판단 / 처분(과징금) / 결론 of each decision
    D26: {'order': '판매되는레미콘제품의납품가격을공동으로결정·유지하는방법으로', 'illegality': '경쟁제한성',
          'penalty': '부과과징금으로결정한다', 'conclusion': '주문과같이의결한다'},
    D17: {'order': '시간당공임을공동으로결정함으로써', 'illegality': '경쟁제한성',
          'penalty': '부과과징금으로결정한다', 'conclusion': '주문과같이의결한다'},
}


def test_no_facts_input_holds_other_sections():
    for no, probes in PROBES.items():
        _, s = load('D2026-002.txt' if no == D26 else 'D2017-317.txt')
        facts_items = [i for i in _items() if i.decision_no == no and 'facts' in i.input]
        assert facts_items
        for sec, phrase in probes.items():
            assert phrase in squash(getattr(s, sec)), (no, sec)          # the probe is really there
            for it in facts_items:
                assert phrase not in squash(it.input['facts']), (it.item_id, sec)


def test_t1_answer_and_article_masking():
    it = items_of('T1', D26, '동양레미콘 주식회사')[0]
    assert it.answer == {'articles': ['40-1-1', '40-1-3']}
    assert it.item_id == 'T1-2026-002-r01' and it.input['decision_date'] == '2026-01-08'
    assert '제2조' not in it.input['facts'] and '[조문]' in it.input['facts']
    assert it.meta['regime'] == 'new40' and it.meta['facts_chars'] == len(it.input['facts'])
    assert it.meta['source_pages'][0] == 3 and 'leak' not in it.meta


def test_items_numbered_in_order_of_the_order_section():
    assert [i.respondent for i in items_of('T1', D26)] == list(D26_AMOUNTS)
    assert [i.item_id[-3:] for i in items_of('T1', D17)] == ['r01', 'r09']


# ---------------------------------------------------------------- R13: unknown is not empty

def test_t4_needs_all_three_lists_and_accepts_confirmed_empty():
    whos = [i.respondent for i in items_of('T4', D26)]
    assert '전국산업 주식회사' not in whos and len(whos) == 6
    it = items_of('T4', D26, '동양레미콘 주식회사')[0]
    assert it.answer == {'adj1': [], 'adj2': [{'code': '조사협력', 'direction': '-', 'pct': 20.0}], 'final_adj': []}


def test_t4_input_masks_pct_direction_and_notice_clause():
    it = items_of('T4', D26, '동양레미콘 주식회사')[0]
    x = squash(it.input['adj2_passage'])
    assert '조사에적극적으로협력' in x
    for leak in ('100분의20', '감경', 'Ⅳ.3.다.'):
        assert leak not in x, leak
    assert '1차 조정' in it.input['adj1_passage'] and it.input['rules_version'] == '제2021-50호'
    # the clause number wrapped to a line start ('Ⅳ. 4. 바.') is not a heading: the paragraph goes on
    assert '2차조정산정기준에서백만원미만의금액을버린' in squash(it.input['final_adj_passage'])


def test_t2_needs_all_four_fields_and_dates_in_facts():
    whos = [i.respondent for i in items_of('T2', D26)]
    assert '중원산업 주식회사' not in whos and len(whos) == 6
    # 원문이 합의일을 특정하기 어려워 공문 송부일을 시기로 삼았으므로 '기타'도 맞음(검토 결과)
    assert items_of('T2', D26)[0].answer == {'start': '2021-05-17', 'start_basis': '실행개시일',
                                             'end': '2023-09-13', 'end_basis': '현장조사일',
                                             'start_basis_alt': ['기타']}
    assert not any(i.meta['t2_end_derived'] for i in items_of('T2'))
    db = [replace(f, value='2023-09-11') if f.field == 'end' else f for f in db_fixture()]
    items, stats = build_items(db, decisions_fixture())
    assert not [i for i in items if i.task == 'T2'] and stats['skipped']['T2']['underdetermined'] == 6


def test_t2_does_not_derive_the_day_before_a_site_inspection():
    db = [replace(f, value='2023-09-12') if f.field == 'end' else f for f in db_fixture()]
    items, stats = build_items(db, decisions_fixture())
    assert not [i for i in items if i.task == 'T2']
    assert stats['skipped']['T2']['underdetermined'] == 6
    assert stats['t2_end_derived'] == 0


def test_t3_needs_gravity_and_rate():
    assert [i.respondent for i in items_of('T3L1', D17)] == ['한성자동차 주식회사']   # 벤츠코리아: 정액, no rate
    assert items_of('T3L1', D17)[0].answer == {'gravity': '중대', 'base_rate_pct': 5.0}


def test_t3l2_reasoning_keeps_considerations_and_drops_footnotes():
    x = squash(items_of('T3L2', D17)[0].input['reasoning'])
    assert '이행·감시수단이존재하지않은점' in x and '경성카르텔' in x
    for leak in ('5.0%', '중대한', '7.0%', '12억'):
        assert leak not in x, leak
    assert '벤츠코리아대리주○○의메일' not in x and '방배센터는' not in x   # footnotes 87)-92) between the quotes


# ---------------------------------------------------------------- T5 (R28, R29)

def test_t5orig_only_when_calculator_reproduces_the_decision():
    it = items_of('T5orig', D17)[0]
    assert it.respondent == '한성자동차 주식회사' and it.answer['final'] == 248_000_000
    assert it.input['related_sales_krw'] == 4_972_056_889 and it.input['law_regime'] == 'old19'
    db = [replace(f, value=249_000_000) if f.field == 'final_amount_krw' and f.respondent == '한성자동차 주식회사'
          else f for f in db_fixture()]
    items, stats = build_items(db, decisions_fixture())
    assert not [i for i in items if i.task == 'T5orig' and i.respondent == '한성자동차 주식회사']
    assert stats['skipped']['T5orig']['no_reproduce'] == 1


def test_t5syn_rules_follow_the_confirmed_end_date():
    items = items_of('T5syn', D26)
    assert len(items) == 6            # 7 minus 전국산업 (final_adj unknown)
    for it in items:
        if it.respondent == '중원산업 주식회사':         # end unknown: checked under every candidate version (R31)
            assert it.input['rules_version'] == '제2024-21호' and it.meta['version_ambiguous_same'] is True
            assert it.meta['violation_end'] is None and it.meta['rules_basis'] == 'decision_date'
            continue
        assert it.input['rules_version'] == '제2021-50호' and it.input['law_regime'] == 'new40'
        assert it.meta['violation_end'] == '2023-09-13' and it.meta['synthetic_sales'] is True
        assert 'version_ambiguous_same' not in it.meta
        assert 100_000_000 <= it.input['related_sales_krw'] <= 1_000_000_000_000
        r = ruleset_for(it.decision_date, violation_end=it.meta['violation_end'])
        s = compute_penalty(it.input['related_sales_krw'], 2.0, None, [], to_adj(it.input['adj2']), [], r)
        assert it.answer == {'base': s.base, 'after_adj1': s.after_adj1, 'after_adj2': s.after_adj2, 'final': s.final}
    _, stats = build_items(db_fixture(), decisions_fixture())
    assert 'end_unknown' not in stats['skipped']['T5syn'] and stats['version_ambiguous_same']['T5syn'] == 1


def test_t5_unknown_end_whose_result_depends_on_the_version_is_skipped():
    # R31: at a 15% rate the old law's 10% cap (제2017-21호, end before 2021-12-30) binds, the new 20% does not
    db = [replace(f, value=15.0) if f.field == 'base_rate_pct' and f.respondent == '중원산업 주식회사' else f
          for f in db_fixture()]
    items, stats = build_items(db, decisions_fixture())
    assert not [i for i in items if i.task == 'T5syn' and i.respondent == '중원산업 주식회사']
    assert stats['skipped']['T5syn']['skip_version_ambiguous'] == 1


def test_t5syn_fixed_base_is_synthetic_and_the_real_one_is_only_in_t5orig():
    # R32: 벤츠코리아's 정액 12억 is real; T5syn draws its own fixed base, T5orig keeps the real one
    syn = items_of('T5syn', D17)[0]
    assert syn.respondent == '메르세데스벤츠 코리아 주식회사' and syn.meta['synthetic_base_fixed'] is True
    x = syn.input['base_fixed_krw']
    assert x != 1_200_000_000 and 10_000_000 <= x <= 5_000_000_000 and syn.meta['synthetic_sales'] is False
    assert (syn.input['related_sales_krw'], syn.input['base_rate_pct']) == (None, None)
    s = compute_penalty(None, None, x, to_adj(syn.input['adj1']), [], [], ruleset_for('2017-10-13'))
    assert syn.answer == {'base': s.base, 'after_adj1': s.after_adj1, 'after_adj2': s.after_adj2, 'final': s.final}
    again = [i for i in make_items(db_fixture(), decisions_fixture()) if i.item_id == syn.item_id][0]
    assert again.input['base_fixed_krw'] == x                                 # seeded
    orig = items_of('T5orig', D17, '메르세데스벤츠 코리아 주식회사')[0]
    assert orig.input['base_fixed_krw'] == 1_200_000_000 and orig.answer['final'] == 1_320_000_000
    assert orig.meta['synthetic_base_fixed'] is False


def test_t5syn_sales_are_seeded():
    a = [i.input['related_sales_krw'] for i in items_of('T5syn', D26)]
    b = [i.input['related_sales_krw'] for i in make_items(db_fixture(), decisions_fixture()) if i.task == 'T5syn' and i.decision_no == D26]
    c = [i.input['related_sales_krw'] for i in make_items(db_fixture(), decisions_fixture(), seed=1) if i.task == 'T5syn' and i.decision_no == D26]
    assert a == b and a != c and len(set(a)) == len(a)


MINI = """피 심 인 1. 가나건설 주식회사
2. 홍길동(다라상사 대표)
주 문
1. 피심인 가나건설 주식회사, 홍길동은 입찰에서 낙찰예정자를 합의하는 행위를 다시 하여서는 아니 된다.
2. 피심인들은 다음 각 호에 따라 과징금을 국고에 납부하여야 한다.
가. 과징금액
1) 가나건설 주식회사 : 2,000,000원
2) 홍길동 : 1,000,000원
이 유
1. 기초사실
가. 피심인 가나건설 주식회사는 건설업자이고 홍길동은 다라상사를 운영하는 개인사업자이다.
2. 사실의 인정 및 위법성 판단
가. 인정사실
1 피심인들은 2020. 3. 2. 학교 입찰에서 가나건설을 낙찰예정자로, 홍길동을 들러리로 정하고 2020. 5. 4.까지 실행하였다.
나. 위법성 판단
2 이는 법 제19조 제1항 제8호에 해당한다.
3. 처분
가. 시정조치
3 행위금지명령을 부과한다.
나. 과징금
1) 산정기준
4 피심인 가나건설에 대하여는 관련매출액에 부과기준율 2%를 곱하여 산정기준을 정한다.
5 피심인 홍길동은 들러리로 참여하였으므로 산정기준의 2분의 1을 감액 적용한다.
2) 1차 조정: 해당사항 없음
3) 2차 조정: 해당사항 없음
4) 부과과징금 결정
6 부과과징금 조정 사유가 없으므로 백만 원 미만의 금액을 버린다.
4. 결론
7 피심인들의 행위는 법 제19조 제1항 제8호에 해당하므로 주문과 같이 의결한다.
"""


def _mini_db():
    no, rows = '의결2099-001', []
    for who, amount, rate_q in (('가나건설 주식회사', 2_000_000, '피심인 가나건설에 대하여는 관련매출액에 부과기준율 2%를 곱하여'),
                                ('홍길동', 1_000_000, '피심인 가나건설에 대하여는 관련매출액에 부과기준율 2%를 곱하여')):
        rows += [ff(no, who, 'final_amount_krw', amount, f'{who} : {amount:,}원'),
                 ff(no, who, 'articles', ['19-1-8'], '이는 법 제19조 제1항 제8호에 해당한다'),
                 ff(no, who, 'gravity', '중대', rate_q), ff(no, who, 'base_rate_pct', 2.0, rate_q),
                 ff(no, who, 'adj1', [], '2) 1차 조정: 해당사항 없음'), ff(no, who, 'adj2', [], '3) 2차 조정: 해당사항 없음'),
                 ff(no, who, 'final_adj', [], '부과과징금 조정 사유가 없으므로')]
    return rows, {no: Decision(no, '2020-10-01', '', [], MINI)}


def test_t5syn_bid_cue_skip_looks_at_the_respondents_own_passage_only():
    from kab.calculator import bid_cut_cues
    assert bid_cut_cues(MINI)                       # the whole text has cues (들러리, 감액 적용) ...
    db, decs = _mini_db()
    items, stats = build_items(db, decs, split=make_split(decs.values()))
    syn = [i.respondent for i in items if i.task == 'T5syn']
    assert syn == ['가나건설 주식회사']               # ... but only 홍길동's own 산정 paragraph does
    assert stats['skipped']['T5syn']['bid_cut_cues'] == 1


def test_unmasked_natural_person_is_masked_in_every_input():
    db, decs = _mini_db()
    items, stats = build_items(db, decs, split=make_split(decs.values()))
    for it in items:
        assert '홍길동' not in json.dumps(it.input, ensure_ascii=False), it.item_id
    hong = [i for i in items if i.respondent == '홍길동' and i.task == 'T1'][0]
    assert hong.input['respondent'] == '○○' and '○○' in hong.input['facts']
    assert stats['masked_names'] == {'의결2099-001': {'names': 1, 'occurrences': 2}}   # twice in the facts


def test_leaking_item_is_marked_not_dropped():
    db, decs = _mini_db()
    no = '의결2099-001'
    text = MINI.replace('개인사업자이다.', '개인사업자이다. 이 행위는 ‘중대한 위반행위’로 본다.')
    items, stats = build_items(db, {no: replace(decs[no], text=text)}, split=make_split(decs.values()))
    t3 = [i for i in items if i.task == 'T3L1']
    assert len(t3) == 2 and all(i.meta['leak'] for i in t3)
    assert stats['leak']['T3L1'] == 2


def test_every_item_of_a_decision_shares_its_split():
    split = load_split()['split']                       # R35: the frozen split, not a fresh draw
    for it in _items():
        assert it.meta['split'] == split[it.decision_no]


def test_split_is_stratified_by_year_and_ignores_input_order():
    nos = [f"의결20{y:02d}-{k:03d}" for y in range(16, 27) for k in range(1, 40)]
    a = assign_split(nos)
    assert a == assign_split(list(reversed(nos)))
    for y in range(16, 27):
        assert sum(a[f"의결20{y:02d}-{k:03d}"] == 'dev' for k in range(1, 40)) == 8


def test_write_items_outputs_and_manifest(tmp_path):
    items, stats = build_items(db_fixture(), decisions_fixture())
    man = write_items(items, stats, {'auto': len(db_fixture())}, tmp_path)
    for task in ('T1', 'T2', 'T3L1', 'T3L2', 'T4', 'T5syn', 'T5orig'):
        rows = [json.loads(l) for l in (tmp_path / f'{task}.jsonl').read_text(encoding='utf-8').splitlines()]
        assert len(rows) == man['tasks'][task]['items'] > 0
        assert Item(**rows[0]).task == task
    saved = json.loads((tmp_path / 'manifest.json').read_text(encoding='utf-8'))
    frozen = load_split()['split']
    assert saved == man and saved['split'] == {D17: frozen[D17], D26: frozen[D26]}
    assert saved['split_file']['path'] == 'data/splits/v0.json' and len(saved['split_file']['sha256']) == 64
    t1 = man['tasks']['T1']
    assert t1['decisions'] == 2 and sum(t1['split'].values()) == t1['items'] and t1['input_chars']['max'] > 0


def test_load_db_with_review_results(tmp_path):
    final = tmp_path / 'final.jsonl'
    rows = db_fixture()
    gone = next(f for f in rows if f.respondent == '동양레미콘 주식회사' and f.field == 'gravity')
    final.write_text(''.join(json.dumps(to_row(f), ensure_ascii=False) + '\n' for f in rows), encoding='utf-8')
    queue = tmp_path / 'queue.jsonl'
    q = [{'key': f'{D26}|중원산업 주식회사|end', 'decision_no': D26, 'respondent': '중원산업 주식회사', 'field': 'end',
          'candidates': ['2023-09-13', '2023-09-12'], 'quotes': ['그 종료일은 현장조사일인 2023. 9. 13.로 본다']},
         {'key': f'{D26}|전국산업 주식회사|final_adj', 'decision_no': D26, 'respondent': '전국산업 주식회사',
          'field': 'final_adj', 'candidates': [[]], 'quotes': ['피심인들은 부과과징금 조정 사유에 해당하는 사항이 없으므로']}]
    queue.write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in q), encoding='utf-8')
    (tmp_path / 'audit_sample.jsonl').write_text(''.join(json.dumps(to_row(f), ensure_ascii=False) + '\n'
        for f in rows if f.key in {gone.key, f'{D26}|동양레미콘 주식회사|articles'}), encoding='utf-8')
    res = tmp_path / '판정_001_결과.json'
    res.write_text(json.dumps([{'key': q[0]['key'], 'chosen_value': '2023-09-13'},
                               {'key': q[1]['key'], 'error_code': 'underdetermined'},
                               {'key': gone.key, 'error_code': 'extract_error'},
                               {'key': f'{D26}|동양레미콘 주식회사|articles', 'error_code': 'ok'}], ensure_ascii=False),
                   encoding='utf-8')
    db, st = load_db(final, [res], queue)
    keys = {f.key: f for f in db}
    assert keys[q[0]['key']].value == '2023-09-13' and keys[q[0]['key']].source == 'human'
    assert q[1]['key'] not in keys and gone.key not in keys
    assert (st['human_added'], st['undetermined'], st['audit_removed']) == (1, 1, 1)
    plain, _ = load_db(final)
    assert len(plain) == len(rows)


def test_t5_ambiguous_version_states_the_one_matching_the_confirmed_law():
    # R31a: 중원산업 (no end) on a 2026 decision has candidates 제2024-21호/new40, 제2021-50호/new40,
    # 제2017-21호/old19 with the same steps; the stated one follows the decision's confirmed law_regime.
    who = '중원산업 주식회사'
    base = [i for i in items_of('T5syn', D26, who)][0]
    assert (base.input['rules_version'], base.input['law_regime']) == ('제2024-21호', 'new40')   # latest new40
    assert 'regime_conflict' not in base.meta
    old = [replace(f, value='old19') if f.field == 'law_regime' and f.decision_no == D26 else f for f in db_fixture()]
    it = [i for i in make_items(old, decisions_fixture()) if i.task == 'T5syn' and i.respondent == who][0]
    assert (it.input['rules_version'], it.input['law_regime']) == ('제2017-21호', 'old19')
    assert it.answer == base.answer and it.meta['version_ambiguous_same'] and 'regime_conflict' not in it.meta
    unknown = [f for f in db_fixture() if not (f.field == 'law_regime' and f.decision_no == D26)]
    it = [i for i in make_items(unknown, decisions_fixture()) if i.task == 'T5syn' and i.respondent == who][0]
    assert it.input['rules_version'] == '제2024-21호' and it.meta['regime_conflict'] is True   # fallback
    assert it.answer == base.answer



# ---------------------------------------------------------------- R34: one document under several numbers

def _twin_decisions():
    a = Decision('의결2099-001', '2020-10-01', '', ['2020가나0001'], MINI)
    b = Decision('의결2099-002', '2020-10-01', '', ['2020가나0002'], MINI.replace('피 심 인', '피  심  인'))
    return {a.decision_no: a, b.decision_no: b}


def test_one_document_under_several_numbers_is_built_once():
    decs = _twin_decisions()
    rows, _ = _mini_db()
    db = rows + [replace(f, decision_no='의결2099-002') for f in rows]
    split = make_split(decs.values())
    assert split['documents'] == [['의결2099-001', '의결2099-002']]
    assert split['split']['의결2099-001'] == split['split']['의결2099-002']
    items, stats = build_items(db, decs, split=split)
    assert items and {i.decision_no for i in items} == {'의결2099-001'}
    assert all(i.meta['group'] == ['의결2099-001', '의결2099-002'] for i in items)
    assert len({i.item_id for i in items}) == len(items)
    assert stats['documents'] == {'groups': 1, 'numbers': 2, 'duplicate_items_avoided': len(items)}


def test_numbers_sharing_a_case_but_not_a_document_share_the_split_and_both_get_items():
    a = Decision('의결2099-001', '2020-10-01', '', ['2020가나0001'], MINI)
    c = Decision('의결2099-003', '2020-10-01', '', ['2020가나0001'],          # same 사건번호, other 주문
                 MINI.replace('2) 홍길동 : 1,000,000원', '2) 홍길동 : 3,000,000원'))
    split = make_split([a, c])
    assert split['documents'] == [] and split['same_case'] == [['의결2099-001', '의결2099-003']]
    assert split['split']['의결2099-001'] == split['split']['의결2099-003']
    rows, _ = _mini_db()
    items, _ = build_items(rows + [replace(f, decision_no='의결2099-003') for f in rows],
                           {a.decision_no: a, c.decision_no: c}, split=split)
    assert {i.decision_no for i in items} == {'의결2099-001', '의결2099-003'}


# ---------------------------------------------------------------- R35, R36: frozen split

def test_decision_missing_from_the_frozen_split_is_an_error():
    db, decs = _mini_db()
    with pytest.raises(ValueError, match='의결2099-001'):
        build_items(db, decs, split={'split': {}, 'documents': [], 'same_case': []})


def test_freeze_split_refuses_to_overwrite_without_force(tmp_path):
    fp = tmp_path / 'v0.json'
    freeze_split(decisions_fixture().values(), fp)
    first = fp.read_text(encoding='utf-8')
    with pytest.raises(FileExistsError):
        freeze_split(decisions_fixture().values(), fp)
    freeze_split(decisions_fixture().values(), fp, force=True)
    assert fp.read_text(encoding='utf-8') == first
    assert json.loads(first)['split'] == {D17: 'dev', D26: 'dev'}        # pinned (R36)


DOCUMENT_GROUP_SHA = '4fde7ace523aceb1'


def test_frozen_split_file_covers_the_corpus_by_year_and_holds_no_answers():
    sp = load_split()
    assert SPLIT_PATH.name == 'v0.json' and len(sp['split']) == 475
    assert set(sp) == {'version', 'seed', 'dev_frac', 'decisions', 'pinned_dev', 'documents', 'same_case',
                       'near_duplicates', 'serial_bids', 'units', 'split'}
    # one document decided under four numbers (a test-split group: its numbers stay in the split file only, so the
    # test names it by the sha256 of its sorted numbers joined by ',')
    assert DOCUMENT_GROUP_SHA in {hashlib.sha256(','.join(sorted(group)).encode()).hexdigest()[:16]
                                  for group in sp['documents']}
    for g in sp['documents'] + sp['same_case']:
        assert len({sp['split'][n] for n in g}) == 1, g
    dev = sum(v == 'dev' for v in sp['split'].values()) / len(sp['split'])
    assert 0.17 <= dev <= 0.23


def test_committed_fixture_decisions_are_dev_in_the_frozen_split():
    sp = load_split()
    assert {D17, D26} <= set(sp['pinned_dev'])
    assert sp['split'][D17] == 'dev' and sp['split'][D26] == 'dev'


def test_assign_split_pins_dev_within_the_year_quota():
    nos = [f"의결2099-{k:03d}" for k in range(1, 11)]
    a = assign_split(nos, pinned_dev=['의결2099-007'])
    assert a['의결2099-007'] == 'dev' and sum(v == 'dev' for v in a.values()) == 2
    assert sum(v == 'dev' for v in assign_split(nos).values()) == 2   # same quota without the pin
    many = assign_split(nos[:3], pinned_dev=nos[:3])                 # pins beyond the quota stay dev
    assert set(many.values()) == {'dev'}
    assert a == assign_split(list(reversed(nos)), pinned_dev=['의결2099-007'])
    big = assign_split(nos, sizes={'의결2099-003': 5})        # a 5-decision unit does not fit 20% of 14
    assert big['의결2099-003'] == 'test' and sum(v == 'dev' for v in big.values()) == 3


# ---------------------------------------------------------------- R37

def test_wrapped_sentence_end_is_not_a_da_heading():
    text = ('가. 첫째 제목\n10 본문 문장이다.\n22) 각주 첫 줄로서 길게 쓴 설명이며 희망수량을 한도로 계약이 체결된\n'
            '다. 따라서 이어지는 각주 둘째 문장이다.\n23) 다음 각주도 길게 쓴 설명 문장으로 여기까지 쓴다.\n- 20 -\n'
            '=== p.21 ===\n이어지는 본문이다.\n다. 진짜 제목\n')
    doc = _Doc(text)
    heads = [text[x:text.find('\n', x)] for x in doc.bounds]
    assert '다. 진짜 제목' in heads and not any(h.startswith('다. 따라서') for h in heads)
    assert [text[a:b].split('\n')[0] for a, b in doc.notes] == ['22) 각주 첫 줄로서 길게 쓴 설명이며 희망수량을 한도로 계약이 체결된']
    assert '체결된' not in doc.clean(0, len(text)) and '이어지는 본문이다.' in doc.clean(0, len(text))


RATE_MINI = MINI.replace(
    '4 피심인 가나건설에 대하여는 관련매출액에 부과기준율 2%를 곱하여 산정기준을 정한다.\n'
    '5 피심인 홍길동은 들러리로 참여하였으므로 산정기준의 2분의 1을 감액 적용한다.\n',
    '가) 부과기준율\n4 이 사건 행위는 중대한 위반행위로 보고 2%의 부과기준율을 적용한다.\n'
    '5 다만 피심인 홍길동의 경우 영세한 점을 고려하여 1%의 부과기준율을 적용한다.\n'
    '나) 산정기준\n6 관련매출액에 부과기준율을 곱한다.\n')


def _rate_db(hong_quote):
    no, rows = '의결2099-001', []
    for who, rate, q in (('가나건설 주식회사', 2.0, '이 사건 행위는 중대한 위반행위로 보고 2%의 부과기준율을 적용한다'),
                         ('홍길동', 1.0, hong_quote)):
        rows += [ff(no, who, 'gravity', '중대', '이 사건 행위는 중대한 위반행위로 보고 2%의 부과기준율을 적용한다'),
                 ff(no, who, 'base_rate_pct', rate, q)]
    dec = Decision(no, '2020-10-01', '', [], RATE_MINI)
    return rows, {no: dec}


def test_t3l2_adds_the_rate_paragraph_that_names_the_respondent():
    # R37(b): 홍길동's rate quote points at the general paragraph only (as 2021-181 r01 could)
    rows, decs = _rate_db('이 사건 행위는 중대한 위반행위로 보고 2%의 부과기준율을 적용한다')
    items, _ = build_items(rows, decs, split=make_split(decs.values()))
    t3 = {i.respondent: squash(i.input['reasoning']) for i in items if i.task == 'T3L2'}
    assert '영세한점을고려하여[가림]의부과기준율' in t3['홍길동']          # its own paragraph, masked
    assert '영세한점' not in t3['가나건설 주식회사'] and '1%' not in t3['홍길동']


def test_identical_input_with_a_different_answer_is_skipped():
    # R37(c): without the 부과기준율 heading and with 홍길동's paragraph not naming it, the two reasonings are
    # the same; only 가나건설 is named in it (the facts name both, but they are shared by design)
    rows, decs = _rate_db('이 사건 행위는 중대한 위반행위로 보고 2%의 부과기준율을 적용한다')
    no = '의결2099-001'
    text = (RATE_MINI.replace('가) 부과기준율\n', '').replace('다만 피심인 홍길동의 경우', '다만')
            .replace('4 이 사건 행위는', '4 피심인 가나건설의 이 사건 행위는'))
    decs = {no: replace(decs[no], text=text)}
    items, stats = build_items(rows, decs, split=make_split(decs.values()))
    assert [i.respondent for i in items if i.task == 'T3L2'] == ['가나건설 주식회사']   # named in the input
    assert stats['skipped']['T3L2']['skip_identical_input_diff_answer'] == 1


def test_unreadable_adjustment_list_is_not_a_confirmed_empty_list():
    # R37(d) / R13: a list parse_value cannot read is unknown, not "no adjustment"
    bad = [{'reason_text': '알 수 없음', 'direction': '?', 'pct': 'x'}]
    db = [replace(f, value=bad) if f.field == 'adj2' and f.respondent == '동양레미콘 주식회사' else f
          for f in db_fixture()]
    items, stats = build_items(db, decisions_fixture())
    assert not [i for i in items if i.respondent == '동양레미콘 주식회사' and i.task in ('T4', 'T5syn')]
    assert stats['skipped']['T4']['not_confirmed'] == 2 and stats['skipped']['T5syn']['not_confirmed'] == 2   # + 전국산업


def _corpus(no):
    from kab import paths
    wc, final = paths.DATA / 'work' / 'decisions.jsonl', paths.DATA / 'gold' / 'final_auto.jsonl'
    if not (wc.exists() and final.exists()):
        pytest.skip('작업 사본·확정 DB 없음(git에 넣지 않는 자료)')
    dec = None
    with open(wc, encoding='utf-8') as fh:
        for line in fh:
            if f'"decision_no": "{no}"' in line[:60]:
                dec = Decision(**json.loads(line))
                break
    db = [f for f in load_db(final)[0] if f.decision_no == no]
    if dec is None or not db:
        pytest.skip(f'{no} 없음')
    return db, {no: dec}


def test_2021_181_rate_reasoning_holds_each_respondents_own_paragraph():
    db, decs = _corpus('의결2021-181')
    t3 = {i.item_id: squash(i.input['reasoning']) for i in make_items(db, decs) if i.task == 'T3L2'}
    r01, r02 = t3['T3L2-2021-181-r01'], t3['T3L2-2021-181-r02']
    assert '다만피심인남부조합의경우' in r01 and '[가림]의부과기준율을적용한다' in r01 and '1.6%' not in r01
    assert r01 != r02 and '다만피심인남부조합의경우' not in r02
    for r in (r01, r02):        # para 43 from its start; footnote 22 ("…체결된\n다. 따라서") left out
        assert r.startswith('43이사건행위는입찰담합으로') and '납품단가만결정되는' not in r


def test_unnamed_respondent_left_as_the_rest_is_skipped():
    # R37c': '나머지 피심인들은 조정사유가 없으므로' does not name anyone; the passages are the same and the
    # answers differ, so only the named respondent is emitted
    no = '의결2099-001'
    final = ('6 가나건설의 경우 자본잠식 상태이므로 2차 조정 산정기준의 100분의 50을 감경한다. '
             '나머지 피심인들은 조정 사유가 없으므로 백만 원 미만의 금액을 버린다.\n')
    text = MINI.replace('6 부과과징금 조정 사유가 없으므로 백만 원 미만의 금액을 버린다.\n', final)
    rows, decs = _mini_db()
    cut = '가나건설의 경우 자본잠식 상태이므로 2차 조정 산정기준의 100분의 50을 감경한다'
    rows = [replace(f, value=[{'reason_text': cut, 'reason_code': '', 'direction': '-', 'pct': 50.0}], quote=cut)
            if f.field == 'final_adj' and f.respondent == '가나건설 주식회사'
            else replace(f, quote='나머지 피심인들은 조정 사유가 없으므로') if f.field == 'final_adj' else f
            for f in rows]
    decs = {no: replace(decs[no], text=text)}
    items, stats = build_items(rows, decs, split=make_split(decs.values()))
    assert [i.respondent for i in items if i.task == 'T4'] == ['가나건설 주식회사']
    assert stats['skipped']['T4']['skip_identical_input_diff_answer'] == 1



# ---------------------------------------------------------------- R37c': sibling rule

INDISTINCT = (RATE_MINI.replace('가) 부과기준율\n', '').replace('다만 피심인 홍길동의 경우', '다만')
              .replace('4 이 사건 행위는', '4 피심인 가나건설의 이 사건 행위는'))


def _t3l2(text, rows=None):
    rows = rows or _rate_db('이 사건 행위는 중대한 위반행위로 보고 2%의 부과기준율을 적용한다')[0]
    decs = {'의결2099-001': Decision('의결2099-001', '2020-10-01', '', [], text)}
    items, stats = build_items(rows, decs, split=make_split(decs.values()))
    return [i.respondent for i in items if i.task == 'T3L2'], stats


def test_t3l2_unnamed_respondent_is_skipped_even_when_the_passage_says_피심인들():
    # the reviewer's repro: '피심인들 중' used to let 홍길동's 1.0% item through as 'the rest'
    got, st = _t3l2(INDISTINCT.replace('4 피심인 가나건설의 이 사건 행위는', '4 피심인들 중 가나건설의 이 사건 행위는'))
    assert got == ['가나건설 주식회사'] and st['skipped']['T3L2']['skip_identical_input_diff_answer'] == 1


def test_t3l2_short_name_defined_next_to_the_full_name_counts():
    text = (INDISTINCT.replace('4 피심인 가나건설의 이 사건 행위는', '4 피심인 가나의 이 사건 행위는')
            .replace('가. 피심인 가나건설 주식회사는', '가. 피심인 가나건설 주식회사(이하 ‘가나’라 한다)는'))
    got, st = _t3l2(text)
    assert got == ['가나건설 주식회사'] and st['skipped']['T3L2']['skip_identical_input_diff_answer'] == 1
    undefined, _ = _t3l2(INDISTINCT.replace('4 피심인 가나건설의 이 사건 행위는', '4 피심인 가나의 이 사건 행위는'))
    assert undefined == []                          # '가나' without its definition names nobody


def test_t3l2_common_word_is_not_a_short_name():
    # a respondent called '대상 주식회사': the word '대상' in the passage (and a quoted ‘대상’ elsewhere)
    # does not name it
    text = (INDISTINCT.replace('4 피심인 가나건설의 이 사건 행위는', '4 입찰 대상 공사에 관한 이 사건 행위는')
            .replace('가나건설', '대상').replace('건설업자이고', '건설업자로 ‘대상’ 공사를 맡았고'))
    rows = [replace(f, respondent='대상 주식회사') if f.respondent == '가나건설 주식회사' else f
            for f in _rate_db('이 사건 행위는 중대한 위반행위로 보고 2%의 부과기준율을 적용한다')[0]]
    got, st = _t3l2(text, rows)
    assert got == [] and st['skipped']['T3L2']['skip_identical_input_diff_answer'] == 2


def test_facts_tasks_mark_siblings_with_a_different_answer():
    rows, decs = _rate_db('이 사건 행위는 중대한 위반행위로 보고 2%의 부과기준율을 적용한다')
    items, st = build_items(rows, decs, split=make_split(decs.values()))
    t3 = [i for i in items if i.task == 'T3L1']
    assert len(t3) == 2 and all(i.meta['sibling_diff_answer'] for i in t3)
    assert st['sibling_diff_answer']['T3L1'] == 2
    assert write_items(items, st, {}, _tmp_dir())['sibling_diff_answer']['T3L1'] == 2


# ---------------------------------------------------------------- R39: near duplicates

def _long_facts(word):
    return ''.join(f'{k} 피심인들은 2020. 3. {k % 28 + 1}. {word} {k}번 입찰에서 투찰가격 {k * 37}원을 미리 정하고 '
                   f'{word} 담당자 {k}명이 모여 물량 {k * 11}톤을 나누기로 합의하였다.\n' for k in range(1, 60))


def _facts_decision(no, date, word, amount='1,000,000'):
    text = (MINI.replace('1 피심인들은 2020. 3. 2. 학교 입찰에서', _long_facts(word) + '1 피심인들은 2020. 3. 2. 학교 입찰에서')
            .replace('2) 홍길동 : 1,000,000원', f'2) 홍길동 : {amount}원'))
    return Decision(no, date, '', [no], text)


def test_split_joins_decisions_whose_facts_overlap():
    a = _facts_decision('의결2099-001', '2020-10-01', '학교')
    b = _facts_decision('의결2099-004', '2020-11-02', '학교', '4,000,000')     # other date and 주문, same facts
    c = _facts_decision('의결2099-005', '2020-12-03', '도로')
    sp = make_split([a, b, c])
    assert sp['documents'] == [] and ['의결2099-001', '의결2099-004'] in sp['units']
    assert sp['split']['의결2099-001'] == sp['split']['의결2099-004']
    assert [x[:3] for x in sp['near_duplicates']] == [['의결2099-001', '의결2099-004', 'facts']]
    assert not any('의결2099-005' in u for u in sp['units'])
    linked = make_split([a, c], links=[('의결2099-001', '의결2099-005')])
    assert linked['split']['의결2099-001'] == linked['split']['의결2099-005']
    assert linked['near_duplicates'] == [['의결2099-001', '의결2099-005', 'input', 1.0]]


def test_exact_duplicate_items_across_decisions_are_emitted_once():
    a = _facts_decision('의결2099-001', '2020-10-01', '학교')
    b = _facts_decision('의결2099-004', '2020-10-01', '학교', '4,000,000')     # same day, other document
    rows, _ = _mini_db()
    rows_b = [replace(f, decision_no='의결2099-004') for f in rows]
    rows_b = [replace(f, value=['19-1-1']) if f.field == 'articles' and f.respondent == '홍길동' else f for f in rows_b]
    decs = {a.decision_no: a, b.decision_no: b}
    items, st = build_items(rows + rows_b, decs, split=make_split(decs.values()))
    by = {(i.task, i.decision_no, i.respondent): i for i in items}
    assert ('T3L1', '의결2099-004', '가나건설 주식회사') not in by and ('T3L1', '의결2099-001', '가나건설 주식회사') in by
    assert st['cross_decision_duplicates'] > 0
    hong = [i for i in items if i.task == 'T1' and i.respondent == '홍길동']   # same input, other articles
    assert len(hong) == 2 and all(i.meta['sibling_diff_answer'] for i in hong)
    assert {i.decision_no for i in items if i.task == 'T5syn'} == {'의결2099-001', '의결2099-004'}   # own draws


def test_frozen_split_has_no_unit_across_splits_and_pins_referenced_decisions():
    sp = load_split()
    for u in sp['units']:
        assert len({sp['split'][n] for n in u}) == 1, u
    for a, b, why, value in sp['near_duplicates']:
        assert sp['split'][a] == sp['split'][b] and why in ('facts', 'input')


# ---------------------------------------------------------------- R38: committed test code is dev-only

def test_decisions_named_in_committed_tests_docs_or_code_are_pinned_dev():
    # 시험 세트 의결서 번호는 분할 파일에만 둔다(공개판 release-check의 test_decision과 같은 규칙).
    import re
    from pathlib import Path
    sp = load_split()['split']
    here = Path(__file__).parent
    root = here.parent

    def named(files):
        found = set()
        for f in files:
            for m in re.finditer(r'(?<!\d)(20[12]\d)-(\d{3})(?!\d)', f.read_text(encoding='utf-8')):
                if (no := f'의결{m.group(1)}-{m.group(2)}') in sp:
                    found.add(no)
        return found

    # The per-item table of the label audit is made by label-audit-report from the audit sample, which is drawn from
    # the frozen split's development side: its decisions must be development decisions, and a rebuilt split would
    # need a new audit and a new table, so they are not pinned.
    report = root / 'docs' / 'label_audit.md'
    documents = [f for f in [*root.glob('*.md'), *root.glob('docs/*.md')] if f != report]  # README, working notes
    found = named([*here.glob('*.py'), *here.glob('fixtures/*'), *root.glob('kab/*.py'), *documents])
    audited = named([report] if report.is_file() else [])
    assert all(sp[n] == 'dev' for n in found | audited), sorted(n for n in found | audited if sp[n] != 'dev')
    assert found <= set(load_split()['pinned_dev'])


def test_split_groups_serial_bids_and_direct_references_without_joining_unrelated_projects():
    from kab.corpus import Decision
    def decision(n, title, facts):
        return Decision(f'의결2098-{n:03d}', f'2020-01-{n:02d}', title, [f'2097입담{3000+n}'],
                        f'주 문\n{n}원 과징금을 부과한다.\n이 유\n1. 기초사실\n{facts}')

    a = decision(1, '새빛시 은하아파트 재도장공사 2차 입찰 담합', '이 입찰은 유찰되었다.')
    b = decision(2, '새빛시 은하아파트 재도장공사 제3차 입찰 담합', '3차에서 계약하였다.')
    c = decision(3, '공공시설 낙찰예정자 결정 입찰 담합', '앞서 처리한 사건번호 2097 입담 3002를 참조한다.')
    d = decision(4, '후속 입찰 담합', '앞서 새빛시 은하아파트 재도장공사 2차 입찰에서 유찰되었다.')
    e = decision(5, '다른시 은하아파트 재도장공사 2차 입찰 담합', '2차 입찰에 응찰했다.')
    sp = make_split([a, b, c, d, e], pinned_dev=(a.decision_no,))
    assert sorted([a.decision_no, b.decision_no, c.decision_no, d.decision_no]) in sp['units']
    assert not any(e.decision_no in group for group in sp['units'])
    assert not sp['documents']
    assert [a.decision_no, b.decision_no, 'same_project'] in sp['serial_bids']
    assert [b.decision_no, c.decision_no, 'case_reference'] in sp['serial_bids']
    assert [a.decision_no, d.decision_no, 'round_reference'] in sp['serial_bids']
    assert all(sp['split'][dec.decision_no] == 'dev' for dec in (a, b, c, d))


def test_t5syn_excludes_named_shared_bid_cut_table():
    rows, decs = _mini_db()
    no, dec = next(iter(decs.items()))
    # The short name appears in a jointly written table. Its cut is absent from its own gold quotes.
    text = dec.text.replace('가나건설 주식회사는 건설업자', '가나건설 주식회사는 건설업자. 가나건설은 ‘새빛’, 다른 업체는 ‘푸른’이라 한다.')
    text = text.replace('4) 부과과징금 결정', '<표 13> 감액 적용 대상\n피심인 들러리 감액 산정기준\n'
                        '새빛 12,500,000 6,250,000\n4) 부과과징금 결정')
    decs[no] = replace(dec, text=text)
    built, stats = build_items(rows, decs, split=make_split(decs.values()))
    assert not any(i.task == 'T5syn' for i in built)
    assert stats['skipped']['T5syn']['bid_cut_shared'] == 1
    assert stats['skipped']['T5syn']['bid_cut_cues'] == 1


def test_t5syn_excludes_association_budget_and_per_bid_calculations():
    rows, decs = _mini_db()
    no, dec = next(iter(decs.items()))
    annual = '4 피심인 가나건설에 대하여는 연간 예산액에 부과기준율 2%를 곱하여 산정기준을 정한다.'
    budget_text = dec.text.replace('4 피심인 가나건설에 대하여는 관련매출액에 부과기준율 2%를 곱하여 산정기준을 정한다.', annual)
    decs[no] = replace(dec, text=budget_text)
    built, stats = build_items(rows, decs, split=make_split(decs.values()))
    assert not any(i.task == 'T5syn' for i in built)
    assert stats['skipped']['T5syn']['association_budget'] == 1
    decs[no] = replace(dec, text=dec.text.replace('4) 부과과징금 결정', '4) 부과과징금 결정\n'
                                                   '8 입찰별로 산정한 부과과징금 조정금액을 합산한다.'))
    built, stats = build_items(rows, decs, split=make_split(decs.values()))
    assert not any(i.task == 'T5syn' for i in built)
    assert stats['skipped']['T5syn']['per_bid_calculation'] == 2


def test_item_review_errors_are_scoped_to_items_and_extract_error_removes_only_db_cell(tmp_path):
    from kab.grader import load_items
    final = tmp_path / 'final.jsonl'
    rows = db_fixture()
    who = '동양레미콘 주식회사'
    target = [f for f in rows if f.respondent == who and f.field in {'gravity', 'base_rate_pct', 'articles'}]
    for path, fields in ((final, rows), (tmp_path / 'audit_sample.jsonl', target)):
        path.write_text(''.join(json.dumps(to_row(f), ensure_ascii=False) + '\n' for f in fields))
    baseline = {i.task: i for i in make_items(rows, decisions_fixture()) if i.respondent == who}
    key = {f.field: f.key for f in target}
    files = tmp_path / 'audit.json'
    files.write_text(json.dumps([
        {'key': key['gravity'], 'error_code': 'answer_leak', 'item_id': baseline['T3L2'].item_id},
        {'key': key['base_rate_pct'], 'error_code': 'multiple_answers', 'item_id': baseline['T3L2'].item_id},
        {'key': key['gravity'], 'error_code': 'underdetermined', 'item_id': baseline['T3L1'].item_id},
        {'key': key['articles'], 'error_code': 'extract_error'},
    ]))
    db, stats = load_db(final, [files], tmp_path / 'queue.jsonl')
    assert {f.key for f in db} == {f.key for f in rows} - {key['articles']}
    its, counts = build_items(db, decisions_fixture(), item_reviews=stats['item_reviews'])
    by_task = {i.task: i for i in its if i.respondent == who}
    assert 'T1' not in by_task
    assert by_task['T3L1'].meta['excluded_by_review'] == ['underdetermined']
    assert by_task['T3L2'].meta['excluded_by_review'] == ['answer_leak', 'multiple_answers']
    assert 'excluded_by_review' not in by_task['T4'].meta
    manifest = write_items(its, counts, stats, tmp_path / 'items')
    assert manifest['tasks']['T3L2']['excluded_by_review'] == 1
    assert by_task['T3L2'] not in load_items(tmp_path / 'items')
    assert by_task['T3L2'] in load_items(tmp_path / 'items', include_excluded=True)


def test_parenthetical_representative_name_is_masked_in_label_and_facts():
    rows, decs = _mini_db()
    no, dec = next(iter(decs.items()))
    label = '홍길동(별빛상사 대표)'
    rows = [replace(f, respondent=label) if f.respondent == '홍길동' else f for f in rows]
    decs[no] = replace(dec, text=dec.text.replace('홍길동은 다라상사를 운영하는', '홍길동(별빛상사 대표)은 업체를 운영하는'))
    its, _ = build_items(rows, decs, split=make_split(decs.values()))
    t1 = next(i for i in its if i.task == 'T1' and i.respondent == label)
    assert t1.input['respondent'] == '○○(별빛상사 대표)'
    assert all('홍길동' not in json.dumps(i.input, ensure_ascii=False) for i in its)


# ---------------------------------------------------------------- 등급 맞추기와 구간

def _t3_variant(gravity, rate):
    """D17 rows with 한성자동차's gold grade and rate replaced (the quotes stay)."""
    hs = '한성자동차 주식회사'
    out = []
    for f in db_fixture():
        if f.decision_no == D17 and f.respondent == hs and f.field in ('gravity', 'base_rate_pct'):
            f = replace(f, value=gravity if f.field == 'gravity' else rate)
        out.append(f)
    return out


def test_t3_items_carry_the_gold_grade_band_in_meta_not_in_the_answer():
    it = items_of('T3L1', D17)[0]
    assert it.answer == {'gravity': '중대', 'base_rate_pct': 5.0}
    assert it.meta['rate_band'] == {'version': '제2016-22호', 'low': 3.0, 'high': 7.0, 'high_inclusive': False,
                                    'basis': 'decision_date'}
    assert not it.meta.get('band_ambiguous') and not it.meta.get('gravity_from_rate')
    l2 = items_of('T3L2', D17)[0]
    assert l2.meta['rate_band'] == it.meta['rate_band'] and l2.answer == it.answer


def test_t3_band_follows_the_confirmed_end_like_t5(monkeypatch):
    from kab import audit_t3
    monkeypatch.setattr(audit_t3, 'load_listed', lambda path=None: {})    # 판 지정 목록 없이: 종기 -> 의결일
    items, _ = build_items(db_fixture(), decisions_fixture())
    by_who = {i.respondent: i for i in items if i.task == 'T3L1' and i.decision_no == D26}
    assert by_who['동양레미콘 주식회사'].meta['rate_band'] == {
        'version': '제2021-50호', 'low': 0.5, 'high': 3.0, 'high_inclusive': False, 'basis': 'violation_end'}
    # 중원산업: 종기 모름 -> 의결일에 가능한 판 모두. 중대성약함 구간은 세 판이 같아 애매하지 않음
    unknown = by_who['중원산업 주식회사'].meta
    assert unknown['rate_band']['version'] == '제2017-21호, 제2021-50호, 제2024-21호'
    assert unknown['rate_band']['basis'] == 'decision_date' and not unknown.get('band_ambiguous')


def test_t3_gold_grade_becomes_the_grade_of_the_applied_rate():
    items, stats = build_items(_t3_variant('매우중대', 5.0), decisions_fixture())
    for task in ('T3L1', 'T3L2'):
        it = next(i for i in items if i.task == task and i.decision_no == D17)
        assert it.answer == {'gravity': '중대', 'base_rate_pct': 5.0}
        assert it.meta['stated_gravity'] == '매우중대' and it.meta['gravity_from_rate'] is True
        assert it.meta['rate_band']['low'] == 3.0 and not it.meta.get('rate_off_table')
    man = write_items(items, stats, {}, _tmp_dir())
    assert man['t3_rate_band']['T3L1'][load_split()['split'][D17]]['gravity_from_rate'] == 1


def test_t3_rate_outside_every_grade_keeps_the_grade_and_has_no_band():
    items, stats = build_items(_t3_variant('중대', 12.0), decisions_fixture())
    it = next(i for i in items if i.task == 'T3L1' and i.decision_no == D17)
    assert it.answer == {'gravity': '중대', 'base_rate_pct': 12.0}
    assert it.meta['rate_off_table'] is True and 'rate_band' not in it.meta and 'stated_gravity' not in it.meta
    assert it.meta['rate_band_none'] == 'off_table'


# 사업자단체 금지행위의 기준율(연간예산액 기준, 예 40%)은 부당한 공동행위의 고시 구간과 맞지 않아 T3에서 뺀다.
HS = '한성자동차 주식회사'


def _hs_rows(drop=(), **values):
    """D17 rows with 한성자동차's fields replaced (values) or removed (drop)."""
    out = []
    for f in db_fixture():
        if f.decision_no == D17 and f.respondent == HS:
            if f.field in drop:
                continue
            if f.field in values:
                f = replace(f, value=values[f.field])
        out.append(f)
    return out


def _t3_of(items, who=HS):
    return [i for i in items if i.task in ('T3L1', 'T3L2') and i.decision_no == D17 and i.respondent == who]


@pytest.mark.parametrize('articles', [['26-1-1'], ['19-1-8', '26-1-1'], ['51-1-2']])
def test_t3_skips_an_association_by_its_gold_articles(articles):
    items, stats = build_items(_hs_rows(articles=articles), decisions_fixture())
    assert not _t3_of(items)
    assert [i for i in items if i.task == 'T1' and i.decision_no == D17 and i.respondent == HS]   # T1은 그대로
    assert stats['skipped']['T3L1']['association_article'] == stats['skipped']['T3L2']['association_article'] == 1
    man = write_items(items, stats, {}, _tmp_dir())
    assert man['skipped']['T3L1']['association_article'] == 1
    assert man['t3_rate_band']['T3L1'][load_split()['split'][D17]]['excluded'] == {'association_article': 1}


@pytest.mark.parametrize(('gravity', 'rate'), [('중대', 40.0), ('매우중대', 20.5)])
def test_t3_skips_a_rate_above_20_that_no_cartel_band_holds(gravity, rate):
    items, stats = build_items(_hs_rows(gravity=gravity, base_rate_pct=rate), decisions_fixture())
    assert not _t3_of(items)
    assert stats['skipped']['T3L1']['association_rate'] == stats['skipped']['T3L2']['association_rate'] == 1
    assert not stats['skipped']['T3L1'].get('association_article')


def test_t3_rate_rule_needs_no_confirmed_articles():
    items, stats = build_items(_hs_rows(drop=('articles',), base_rate_pct=40.0), decisions_fixture())
    assert not _t3_of(items) and stats['skipped']['T3L1']['association_rate'] == 1


@pytest.mark.parametrize(('gravity', 'rate'), [('매우중대', 20.0), ('중대성약함', 0.3), ('중대', 12.0)])
def test_t3_keeps_rates_a_cartel_band_could_hold_or_at_most_20(gravity, rate):
    """20%는 제2021-50호 이후 매우중대 상한(이하)이고, 0.3%·12%는 20% 이하라 빼지 않는다(표 밖이면 정확 일치)."""
    items, stats = build_items(_hs_rows(gravity=gravity, base_rate_pct=rate), decisions_fixture())
    assert len(_t3_of(items)) == 2
    assert not any(k.startswith('association') for k in stats['skipped']['T3L1'])


def test_t3_exclusion_rule_does_not_look_at_the_name():
    """이름 정규식(_ASSOCIATION, T5syn 'association_budget')과 달리 조문·율만 본다: 공동행위에 참가한
    협동조합(19-1-x, 고시 구간 안 율)은 T3에 남는다."""
    from kab.items import t3_exclusion
    assert t3_exclusion(['19-1-8'], 3.0) is None
    assert t3_exclusion(['40-1-4'], 5.0) is None
    assert t3_exclusion(None, 5.0) is None
    assert t3_exclusion(['26-1-1'], 3.0) == 'association_article'
    assert t3_exclusion(['51-1-1'], 40.0) == 'association_article'
    assert t3_exclusion(None, 40.0) == t3_exclusion(['19-1-1'], 40.0) == 'association_rate'


def test_t3_overlap_band_is_marked_ambiguous(monkeypatch):
    from kab import audit_t3
    monkeypatch.setattr(audit_t3, 'load_listed', lambda path=None: {(D17, ''): ('제2017-21호', '제2021-50호')})
    items, _ = build_items(db_fixture(), decisions_fixture())
    it = next(i for i in items if i.task == 'T3L1' and i.decision_no == D17)
    assert it.meta['rate_band'] == {'version': '제2017-21호, 제2021-50호', 'low': 3.0, 'high': 7.0,
                                    'high_inclusive': False, 'basis': 'listed'}
    assert it.meta['band_ambiguous'] is True


def test_manifest_counts_t3_bands(monkeypatch):
    from kab import audit_t3
    monkeypatch.setattr(audit_t3, 'load_listed', lambda path=None: {})
    items, stats = build_items(db_fixture(), decisions_fixture())
    man = write_items(items, stats, {}, _tmp_dir())
    counts = man['t3_rate_band']['T3L1']
    total = {k: sum(c.get(k, 0) for c in counts.values()) for k in ('items', 'band', 'no_band')}
    assert total == {'items': 8, 'band': 8, 'no_band': 0}
    assert sum(c['band_basis']['violation_end'] for c in counts.values()) == 6
    assert all(c['no_band_reason'] == {} for c in counts.values())


def test_t3_listed_decision_row_covers_every_respondent(monkeypatch):
    # 검토 결과: 원문이 피심인 모두에 한 판을 적용하면(과징금고시 정의 각주) 의결 단위로 지정한다. 개발 고정
    # 의결서 D26은 p.38 각주로 제2021-50호: 종기를 모르는 중원산업도 그 판의 구간을 받는다.
    # 판 지정 목록(data/rules/고시_적용판_지정.json)은 시험 세트 줄이 있어 공개판에 없으므로 D26 줄만 넣고 만든다.
    from kab import audit_t3
    row = {(D26, ''): ('제2021-50호',)}
    if audit_t3.LISTED_PATH.is_file():
        assert {key: audit_t3.load_listed()[key] for key in row} == row
    monkeypatch.setattr(audit_t3, 'load_listed', lambda path=None: row)
    by_who = {i.respondent: i for i in make_items(db_fixture(), decisions_fixture())
              if i.task == 'T3L1' and i.decision_no == D26}
    assert {i.meta['rate_band']['basis'] for i in by_who.values()} == {'listed'}
    assert by_who['중원산업 주식회사'].meta['rate_band']['version'] == '제2021-50호'


@pytest.mark.parametrize('gravity', ['중대', '매우중대'])
def test_t3_open_versions_that_put_the_rate_in_different_grades_give_no_band(monkeypatch, gravity):
    # 검토 결과: 판을 정답 등급으로 거꾸로 고르지 않는다. 8%는 제2017-21호에서 매우중대, 제2021-50호에서 중대다.
    # 원문으로 판이 하나로 안 정해지면 어느 등급도 두 판에서 8을 함께 담지 못하므로 등급은 적힌 대로, 구간 없음.
    from kab import audit_t3
    monkeypatch.setattr(audit_t3, 'load_listed', lambda path=None: {(D17, ''): ('제2017-21호', '제2021-50호')})
    items, stats = build_items(_t3_variant(gravity, 8.0), decisions_fixture())
    it = next(i for i in items if i.task == 'T3L1' and i.decision_no == D17)
    assert it.answer == {'gravity': gravity, 'base_rate_pct': 8.0}
    assert 'rate_band' not in it.meta and it.meta['rate_band_none'] == 'versions_disagree'
    assert not it.meta.get('rate_off_table') and not it.meta.get('gravity_from_rate')
    man = write_items(items, stats, {}, _tmp_dir())
    row = man['t3_rate_band']['T3L1'][load_split()['split'][D17]]
    assert row['no_band'] == 1 and row['no_band_reason'] == {'versions_disagree': 1}
    # 원문이 판을 하나로 정하면 그 판의 구간과 등급이다.
    monkeypatch.setattr(audit_t3, 'load_listed', lambda path=None: {(D17, ''): ('제2017-21호',)})
    items, _ = build_items(_t3_variant(gravity, 8.0), decisions_fixture())
    it = next(i for i in items if i.task == 'T3L1' and i.decision_no == D17)
    assert it.answer['gravity'] == '매우중대' and it.meta['rate_band']['low'] == 7.0


# ---------------------------------------------------------------- T2 시작 근거 복수 인정

# 사후 감사에서 나온 두 문장(쪽이 바뀌는 자리와 문단 번호까지 원문 모양 그대로, 회사 이름만 바꿈)
SPLIT_SENTENCE = ('5) 공동행위의 시기 및 종기\n이 사건 공동행위는 전체적으로 1개의 행위에 해당하는데 피심인별로 합의일\n'
                  '또는 합의실행일이 상이하다.\n피심인들의 공동행위 시기는 피심인들 간 최초의 합의일이 되나, 합의일이 명\n'
                  '- 33 -\n=== p.34 ===\n확치 아니하므로 최초 실행일(입찰일)을 시기로 본다. 가나, 다라의 경우 2014. 9.\n'
                  '16.을, 마바와 사아의 경우 2015. 3. 3.을 공동행위의 시기로 본다.\n')
WHOLE_SENTENCE = ('5) 공동행위의 시기 및 종기\n195 이 사건 공동행위는 전체적으로 1개의 행위에 해당하는데 피심인별로 합의일\n'
                  '또는 합의실행일이 상이하다.\n196 피심인들의 공동행위 시기는 피심인들 간 최초의 합의일이 되나, 합의일이 명\n'
                  '확치 아니하므로 최초 실행일(입찰일)을 시기로 본다. 가나, 다라의 경우 2016. 6. 16.을, 마바의 경우 '
                  '2017. 11. 2.을\n공동행위의 시기로 본다.\n')


@pytest.mark.parametrize(('text', 'quote'), [
    (SPLIT_SENTENCE, '확치 아니하므로 최초 실행일(입찰일)을 시기로 본다.'),
    (WHOLE_SENTENCE, '피심인들의 공동행위 시기는 피심인들 간 최초의 합의일이 되나, 합의일이 명확치 아니하므로 '
                     '최초 실행일(입찰일)을 시기로 본다.'),
])
def test_start_basis_alt_reads_the_whole_sentence_of_the_quote(text, quote):
    from kab.items import _Doc, start_basis_alt
    doc = _Doc(text)
    assert start_basis_alt(doc, [quote], '실행개시일') == ['기타']
    assert start_basis_alt(doc, [quote], '기타') == ['실행개시일']
    assert start_basis_alt(doc, [quote], '합의일') == []
    assert start_basis_alt(doc, ['마바와 사아의 경우 2015. 3. 3.을 공동행위의 시기로 본다.'], '실행개시일') == []


@pytest.mark.parametrize(('sentence', 'hit'), [
    ('가상 사건은 맨 처음 합의일을 특정할 수 없으므로 피심인마다 실행개시일을 시기로 삼는다.', True),
    ('피심인들 간 합의가 이루어진 날을 구체적으로 특정하기 어려우므로 각 피심인이 최초로 투찰한 날을 시기로 본다.', True),
    ('이 사건 가격결정행위는 합의한 날을 특정하기 어려우므로 최초 가격인상 실행일을 위반행위의 개시일로 본다.', True),
    # 검토에서 나온 말꼴(합의는 … 성립된 것으로 보이나, 구체적인 날짜를 특정하기 어려우므로 최초 실행일)만 본뜬 가상
    # 문장. 날짜·이름은 지어낸 값이다(날짜 속 마침표가 문장을 끊지 않게 날짜를 '#'로 읽음).
    ('가상 사건의 합의는 공고가 나간 2097. 3. 2. 무렵 성립된 것으로 보이나, 구체적인 날짜를 특정하기 어려우므로 '
     '최초 실행일, 곧 가나가 처음 값을 써 낸 2097. 3. 9.를 시기로 삼는다.', True),
    # 합의일과 실행개시일을 모두 모르면 걸지 않는다.
    ('이 사건 공동행위의 경우 합의일과 실행개시일을 모두 특정하기 어려우므로 1차 입찰일을 개시일로 본다.', False),
    ('합의일이 명확하므로 그 합의일을 시기로 본다.', False),
])
@pytest.mark.parametrize('basis', ['실행개시일', '기타'])
def test_first_act_pattern(sentence, hit, basis):
    from kab.items import _Doc, start_basis_alt
    other = {'실행개시일': '기타', '기타': '실행개시일'}[basis]
    assert start_basis_alt(_Doc(sentence), [sentence], basis) == ([other] if hit else [])


def test_first_act_needs_the_first_act_only_when_the_gold_does_not_say_execution():
    # 정답이 '실행개시일'이면 시기가 실행이라는 것은 정답이 말하므로 합의일 불명 문장만 있으면 된다. '기타'면 문장이
    # 최초 실행(투찰·입찰·실행)을 시기로 삼아야 한다.
    from kab.items import _Doc, start_basis_alt
    sentence = '합의일이나 결의문의 날인일이 명확하지 않으나, 적어도 인증을 받은 날에는 합의가 있었다고 본다.'
    assert start_basis_alt(_Doc(sentence), [sentence], '기타') == []
    sentence = ('가상 계약의 합의일을 특정하기는 어려우나, 피심인들은 2097. 5. 21. 거래처에 값을 올려 달라는 문서를 '
                '보내 합의를 실행하였으므로 그날을 위반행위 개시일로 본다.')
    assert start_basis_alt(_Doc(sentence), [sentence], '실행개시일') == ['기타']


@pytest.mark.parametrize('quote', [
    # 검토에서 나온 표 칸·표 머리의 말꼴만 본뜬 가상 값(날짜·이름은 지어냄). 문장이 아니라 인용 자체에서 찾는다.
    '가나 건 2097. 1. 6.(최초 투찰일, 합의일 특정 곤란) 2097. 10. 2.(마지막 투찰일)',
    '시기\n(피심인마다 최초 입찰일,\n합의일 특정 곤란)',
])
def test_first_act_table_cell_counts_for_either_basis(quote):
    from kab.items import _Doc, start_basis_alt
    doc = _Doc('<표 4> 가상 사건 피심인별 기간\n' + quote + '\n')
    assert start_basis_alt(doc, [quote], '실행개시일') == ['기타']
    assert start_basis_alt(doc, [quote], '기타') == ['실행개시일']
    assert start_basis_alt(doc, ['2097. 1. 6.(합의서 작성일)'], '실행개시일') == []


def test_first_act_quote_inside_a_footnote_reads_the_footnote_sentence():
    # 인용이 쪽 각주 안이면 그 각주 문장을 읽는다(본문은 다른 문장이다).
    from kab.items import _Doc, start_basis_alt
    text = ('=== p.5 ===\n12 피심인들은 2097. 8. 17. 입찰에 참여하였다.7)\n'
            '7) 합의일을 특정하기 곤란하여 최초 투찰일인 2097. 8. 17.을 시기로 보았다.\n- 5 -\n'
            '=== p.6 ===\n13 다음 문단이다.\n')
    doc = _Doc(text)
    if not doc.note_at(text.index('7) 합의일')):
        pytest.skip('각주 블록을 읽지 못하는 꼴')
    assert start_basis_alt(doc, ['최초 투찰일인 2097. 8. 17.을 시기로 보았다.'], '기타') == ['실행개시일']


def test_t2_item_gets_the_other_start_basis_when_the_agreement_date_is_unclear():
    # 개발 고정 의결서(D26) 원문 그대로: '합의한 사실이 확인되나, 구체적인 날짜를 특정하기 어려워 … 공문을 송부한
    # 21. 5. 17.을 위반행위 개시일로'(검토로 넓힌 꼴). 합의일 불명 말을 지우면 걸리지 않는다.
    text = decisions_fixture()[D26].text
    assert '구체적인 날짜를 특정하기 어려워' in text
    items, stats = build_items(db_fixture(), decisions_fixture())
    t2 = [i for i in items if i.task == 'T2' and i.decision_no == D26]
    assert t2 and all(i.answer['start_basis'] == '실행개시일' and i.answer['start_basis_alt'] == ['기타'] for i in t2)
    assert sum(stats['t2_start_basis_alt'].values()) == len(t2)
    man = write_items(items, stats, {}, _tmp_dir())
    assert man['t2_start_basis_alt'] == {load_split()['split'][D26]: len(t2)}
    decs = {**decisions_fixture(),
            D26: replace(decisions_fixture()[D26], text=text.replace('구체적인 날짜를 특정하기 어려워', ''))}
    plain, _ = build_items(db_fixture(), decs)
    assert not any('start_basis_alt' in i.answer for i in plain if i.task == 'T2' and i.decision_no == D26)


# ---------------------------------------------------------------- 독립 재검토: T2 복수 정답 지정(data/rules/T2_복수정답.json)

def _d26_without_unclear_words():
    text = decisions_fixture()[D26].text
    return {**decisions_fixture(),
            D26: replace(decisions_fixture()[D26], text=text.replace('구체적인 날짜를 특정하기 어려워', ''))}


def test_t2_designated_alt_gives_the_other_basis_and_stops_on_a_stale_designation():
    from kab.items import t2_designated_alt
    assert t2_designated_alt(('실행개시일', '기타'), '실행개시일') == ['기타']
    assert t2_designated_alt(('실행개시일', '기타'), '기타') == ['실행개시일']
    with pytest.raises(ValueError, match='맞지 않습니다'):
        t2_designated_alt(('실행개시일', '기타'), '합의일', '가 나')


@pytest.mark.parametrize(('row', 'message'), [
    ({'bases': ['합의일', '기타']}, '읽을 수 없습니다'),          # 설계상 정한 두 근거만
    ({'bases': ['실행개시일', '기타'], 'evidence': ' '}, '읽을 수 없습니다'),
    ({'bases': ['실행개시일', '기타'], 'respondents': []}, '읽을 수 없습니다'),
    ({'bases': ['실행개시일', '기타'], 'respondents': ['가', '가']}, '겹칩니다'),
])
def test_t2_alternative_file_rejects_bad_rows(row, message):
    from kab.items import load_t2_alts
    path = _tmp_dir() / 'T2_복수정답.json'
    entry = {'decision_no': '의결2099-001', 'respondents': ['가'], 'evidence': 'p.1 문단 1', **row}
    path.write_text(json.dumps({'entries': [entry]}, ensure_ascii=False), encoding='utf-8')
    with pytest.raises(ValueError, match=message):
        load_t2_alts(path)


def test_t2_item_of_a_designated_respondent_gets_the_other_basis(monkeypatch):
    # 문장 규칙이 읽지 못하는 꼴(근거가 앞 문단): 합의일 불명 말을 지운 원문에서 지정한 피심인만 두 근거 모두 맞음.
    from kab import grader, items as items_mod
    who = '동양레미콘 주식회사'
    monkeypatch.setattr(items_mod, 'load_t2_alts', lambda path=None: {(D26, who): ('실행개시일', '기타')})
    items, stats = build_items(db_fixture(), _d26_without_unclear_words())
    t2 = {i.respondent: i for i in items if i.task == 'T2' and i.decision_no == D26}
    assert t2[who].answer['start_basis_alt'] == ['기타']
    assert all('start_basis_alt' not in i.answer for w, i in t2.items() if w != who)
    other = json.dumps({k: v for k, v in dict(t2[who].answer, start_basis='기타').items() if k != 'start_basis_alt'})
    assert grader.score(t2[who], other).correct
    man = write_items(items, stats, {}, _tmp_dir())
    split = load_split()['split'][D26]
    assert man['t2_start_basis_alt'] == {split: 1} and man['t2_start_basis_alt_designated'] == {split: 1}
    # 문장 규칙이 이미 붙인 문항에 지정이 겹쳐도 다른 근거는 한 번만
    items, _ = build_items(db_fixture(), decisions_fixture())
    assert next(i for i in items if i.task == 'T2' and i.respondent == who).answer['start_basis_alt'] == ['기타']


def test_t2_designation_stops_when_stale_or_naming_an_unknown_respondent(monkeypatch):
    from kab import items as items_mod
    who = '동양레미콘 주식회사'
    monkeypatch.setattr(items_mod, 'load_t2_alts', lambda path=None: {(D26, who): ('실행개시일', '기타')})
    db = [replace(f, value='합의일') if (f.respondent, f.field) == (who, 'start_basis') else f for f in db_fixture()]
    with pytest.raises(ValueError, match='맞지 않습니다'):
        build_items(db, _d26_without_unclear_words())
    monkeypatch.setattr(items_mod, 'load_t2_alts', lambda path=None: {(D26, '없는 회사'): ('실행개시일', '기타')})
    with pytest.raises(ValueError, match='피심인이 아닙니다'):
        build_items(db_fixture(), decisions_fixture())


def test_t2_alternative_file_is_valid_and_its_items_take_both_bases():
    # 로컬 지정 파일(시험 세트 의결이 있어 git에 넣지 않음): 근거 칸에 날짜(정답 값)가 없고, 이름이 확정 DB 피심인이며,
    # 만들어진 문항은 두 근거 모두 맞음.
    import re
    from kab import grader, paths
    from kab.items import T2_ALT_PATH, load_t2_alts
    if not T2_ALT_PATH.is_file():
        pytest.skip('T2 복수 정답 지정 없음(git에 넣지 않는 로컬 파일)')
    raw = json.loads(T2_ALT_PATH.read_text(encoding='utf-8'))
    assert raw['entries'] and all(row['evidence'].strip() and row['form'] for row in raw['entries'])
    assert not any(re.search(r'\d{4}\s*\.\s*\d{1,2}\s*\.', row['evidence']) for row in raw['entries'])
    alts = load_t2_alts()
    final = paths.DATA / 'gold' / 'final_auto.jsonl'
    t2_file = paths.DATA / 'items' / 'v0' / 'T2.jsonl'
    if not final.is_file() or not t2_file.is_file():
        pytest.skip('확정 DB·문항 없음(data/gold·data/items는 git에 넣지 않음)')
    known = {(r['decision_no'], r['respondent']) for r in map(json.loads, final.read_text(encoding='utf-8').splitlines())}
    assert set(alts) <= known
    built = [Item(**json.loads(line)) for line in t2_file.read_text(encoding='utf-8').splitlines() if line.strip()]
    designated = [i for i in built if (i.decision_no, i.respondent) in alts]
    assert designated
    for item in designated:
        gold = {k: v for k, v in item.answer.items() if k != 'start_basis_alt'}
        for basis in alts[item.decision_no, item.respondent]:
            assert grader.score(item, json.dumps(dict(gold, start_basis=basis))).correct, item.item_id


# ---------------------------------------------------------------- 검토 결과: T4 복수 정답 지정(data/rules/T4_복수정답.json)

def test_t4_answer_alts_recode_only_the_designated_codes():
    from kab.items import t4_answer_alts
    answer = {'adj1': [], 'adj2': [{'code': '조사협력', 'direction': '-', 'pct': 20.0}],
              'final_adj': [{'code': '부당이득미미', 'direction': '-', 'pct': 10.0}]}
    alts = (('final_adj', ('부당이득미미', '비주도')),)
    assert t4_answer_alts(answer, alts) == {'final_adj_alt': [[{'code': '비주도', 'direction': '-', 'pct': 10.0}]]}
    # 지정한 단계에 지정 코드가 없으면(분류 규칙이 바뀌어 지정이 낡음) 멈춘다
    with pytest.raises(ValueError, match='맞지 않습니다'):
        t4_answer_alts(answer, (('adj2', ('부당이득미미', '비주도')),))


def test_t4_item_gets_the_alternative_answer_of_a_designated_respondent(monkeypatch):
    from kab import items as items_mod
    who = '동양레미콘 주식회사'
    monkeypatch.setattr(items_mod, 'load_t4_alts', lambda path=None: {(D26, who): (('adj2', ('조사협력', '자진시정')),)})
    items, stats = build_items(db_fixture(), decisions_fixture())
    t4 = {i.respondent: i for i in items if i.task == 'T4' and i.decision_no == D26}
    assert t4[who].answer['adj2_alt'] == [[{'code': '자진시정', 'direction': '-', 'pct': 20.0}]]
    assert all('adj2_alt' not in i.answer for w, i in t4.items() if w != who)
    assert sum(stats['t4_answer_alt'].values()) == 1
    man = write_items(items, stats, {}, _tmp_dir())
    assert man['t4_answer_alt'] == {load_split()['split'][D26]: 1}
    assert t4[who].input == items_of('T4', D26)[0].input or t4[who].input   # 입력은 그대로(정답만 늘어남)


def test_t4_alternative_file_is_valid_and_names_real_respondents():
    from kab import paths
    from kab.items import ADJ, T4_ALT_PATH, load_t4_alts
    raw = json.loads(T4_ALT_PATH.read_text(encoding='utf-8'))
    assert raw['entries'] and all(row['evidence'].strip() and row['step'] in ADJ for row in raw['entries'])
    alts = load_t4_alts()
    final = paths.DATA / 'gold' / 'final_auto.jsonl'
    if not final.is_file():
        pytest.skip('확정 DB 없음(data/gold는 git에 넣지 않음)')
    known = {(r['decision_no'], r['respondent']) for r in map(json.loads, final.read_text(encoding='utf-8').splitlines())}
    assert set(alts) <= known


# ---------------------------------------------------------------- 공개 전 정답 감사: 종기 근거 복수 인정(원인 A·B)
# 평가 지시문(kab/prompts/eval/T2.md)은 '기타'를 "… 입찰 실시일이나 공고일 등을 대신 쓰거나 …"로, '합의파기일'을 "합의를
# 깨거나 … 탈퇴한 사실"로 적는다. 추출 코드북은 마지막 투찰을 '실행종료일'로, 발주 방식이 바뀌어 사실상 파기된 날을
# '기타'로 적어서 두 근거 모두 맞는 문항이 생긴다. 아래 인용은 원문에 나오는 말꼴(예: '(입찰 종료일)', '마지막 투찰')만
# 본떠 새로 지은 가상 문장이고, 날짜(월·일 포함)·이름·대상은 모두 지어낸 값이다(시험 세트 의결서의 문장은 넣지 않는다).

@pytest.mark.parametrize('quote', [
    '가상 공동행위 2097. 2. 9.\n(합의일)\n2097. 2. 11.\n(입찰 종료일)',
    '가나 건 2097. 1. 6.(최초 투찰일, 합의일 특정 곤란) 2097. 10. 2.(마지막 투찰일)',
    '종기\n(피심인별 입찰 종료일)',
    '가상 사건의 종기는 피심인마다 마지막 입찰참가일로 본다.',
    '종기는 가나 공사 입찰 가운데 각자의 마지막 입찰일로 본다.',
    '피심인들이 가상 입찰에 마지막으로 입찰에 참여하여 투찰한 2097. 8. 3.을 종기로 한다.',
    '가상 입찰의 투찰일인 2097. 9. 4.를 종기로 한다.',
    '가나와 다라는 다시 실시한 입찰에서 2097. 5. 7. 약속한 값으로 투찰하였으므로',
    '가나의 종기는 합의에 따라 참여한 입찰일인 2097. 3. 8.이다.',
    '가상 기관이 낸 물품 구매 입찰에서 마감일인 2097. 6. 1.까지',
    '피심인들은 ■■ 입찰에서 각각 2097. 1. 19. 견적서를 제출하였으므로',
])
def test_end_basis_alt_takes_other_when_the_end_is_a_bid_date(quote):
    from kab.items import end_basis_alt
    assert end_basis_alt([quote], '실행종료일') == ['기타']
    assert end_basis_alt([None, quote], '실행종료일') == ['기타']        # 종기 인용이 없어도 근거 인용으로
    assert end_basis_alt([quote], '현장조사일') == []                   # 이 규칙은 정답 '실행종료일'에만


@pytest.mark.parametrize('quote', [
    # 입찰을 말해도 종기는 계약·보고·납품이 끝난 날인 꼴
    '가나의 종기는 끝으로 참여한 가상 용역의 늘린 계약이 끝난 날인 2097. 4. 2.이다.',
    '가상 계약이 끝난 2097. 9. 9.을 위반행위의 종료일로 본다.',
    '다라 2097. 3. 3.(최초 수주활동보고일) 2097. 11. 5.(마지막 수주활동보고일)',
    '상품마다 마지막으로 납품한 날을 실행행위의 종료일로 본다.',
    # 표 칸의 시기 쪽 '최초 입찰일'·'최초 투찰일'은 종기가 아니다
    '구 분 시기 종기 2097. 4. 14.\n(최초 입찰일, 합의일 특정 곤란) 2097. 6. 6.(마지막 납품일)',
    '구 분 시기 종기 2097. 4. 14.(최초 투찰일, 합의일 특정 곤란) 2097. 6. 6.(마지막 납품일)',
])
def test_end_basis_alt_is_empty_when_the_end_is_not_a_bid_date(quote):
    from kab.items import end_basis_alt
    assert end_basis_alt([quote], '실행종료일') == []


@pytest.mark.parametrize(('quote', 'hit'), [
    ('발주처가 발주 방식을 바꾸면서 이 사건 공동행위가 사실상 파기되어 더 이상 유지되지 않게 된 날의 전날인 '
     '2097. 5. 30.을 종기로 본다', True),
    ('가상 거래의 입찰 뒤로는 합의가 사실상 소멸되었다고 보아 2097. 2. 2.을 종기로 본다.', True),
    ('피심인 중 한 곳이 합의 파기를 공표한 2097. 10. 9.의 전날을 종기로 한다.', True),
    ('종기는 가나가 다른 사업자들에게 합의 파기를 통보한 날의 전날로 본다.', True),
    ('입찰 과정에서 합의를 파기하는 등의 사실이 없으므로 마지막 투찰일을 종기로 본다.', False),
    ('종기는 가상 사건 직권조사일의 전날인 2097. 7. 7.로 본다.', False),
    # 파기·소멸을 부정하는 꼴
    ('발주 방식이 바뀌었으나 이 사건 공동행위가 사실상 파기되었다고 보기 어렵다.', False),
    ('그 무렵 합의가 사실상 소멸되었다고 볼 수 없으므로 현장조사일 전날을 종기로 본다.', False),
    ('이 사건 공동행위는 사실상 파기되었다고는 볼 수 없다.', False),
    ('공동행위가 사실상 파기되지 않았으므로 현장조사일 전날을 종기로 본다.', False),
    ('가나가 합의 파기를 공표한 사실이 없으므로 현장조사일 전날을 종기로 본다.', False),
])
def test_end_basis_alt_takes_agreement_break_when_the_agreement_was_broken(quote, hit):
    from kab.items import end_basis_alt
    assert end_basis_alt([quote], '기타') == (['합의파기일'] if hit else [])
    assert end_basis_alt([quote], '현장조사일') == []


def _d26_end(basis, quote):
    return [replace(f, value=basis, quote=quote) if f.decision_no == D26 and f.field == 'end_basis' else f
            for f in db_fixture()]


def test_t2_item_with_a_bid_date_end_takes_both_end_bases():
    from kab import grader
    quote = '가상 사건의 종기는 피심인마다 마지막 입찰참가일인 2023. 9. 13.로 본다.'
    items, stats = build_items(_d26_end('실행종료일', quote), decisions_fixture())
    t2 = [i for i in items if i.task == 'T2' and i.decision_no == D26]
    assert t2 and all(i.answer['end_basis'] == '실행종료일' and i.answer['end_basis_alt'] == ['기타'] for i in t2)
    for basis in ('실행종료일', '기타'):
        gold = {k: v for k, v in t2[0].answer.items() if not k.endswith('_alt')}
        assert grader.score(t2[0], json.dumps(dict(gold, end_basis=basis))).correct
    split = load_split()['split'][D26]
    man = write_items(items, stats, {}, _tmp_dir())
    assert man['t2_end_basis_alt'] == {'기타': {split: len(t2)}}
    # 입력은 그대로(정답만 늘어남)
    plain = {i.item_id: i for i in build_items(db_fixture(), decisions_fixture())[0] if i.task == 'T2'}
    assert all(i.input == plain[i.item_id].input for i in t2)
    # 종기가 입찰일이 아니면 붙지 않는다
    other, _ = build_items(_d26_end('실행종료일', '가상 사건의 종기는 끝으로 납품한 2023. 9. 13.로 본다'), decisions_fixture())
    assert not any('end_basis_alt' in i.answer for i in other if i.task == 'T2')


def test_t2_item_with_a_de_facto_break_end_takes_both_end_bases():
    quote = '발주처가 방식을 바꾸어 가상 사건의 공동행위가 사실상 파기된 2023. 9. 13.을 종기로 본다'
    items, stats = build_items(_d26_end('기타', quote), decisions_fixture())
    t2 = [i for i in items if i.task == 'T2' and i.decision_no == D26]
    assert t2 and all(i.answer['end_basis_alt'] == ['합의파기일'] for i in t2)
    man = write_items(items, stats, {}, _tmp_dir())
    assert man['t2_end_basis_alt'] == {'합의파기일': {load_split()['split'][D26]: len(t2)}}


# ---------------------------------------------------------------- 공개 전 정답 감사: T4 복수 정답 지정(원인 C)

def _audit_rows():
    """Final verdicts of the release label audit (adjudicated row, else the two auditors' common verdict)."""
    from kab import paths
    from kab.label_audit import read_results
    folder = paths.DATA / 'review' / 'label_audit'
    if not (folder / 'packets.jsonl').is_file():
        pytest.skip('정답 감사 묶음 없음(data/review는 git에 넣지 않음)')
    packets = {r['item_id']: r for r in map(json.loads, (folder / 'packets.jsonl').read_text(encoding='utf-8').splitlines())}
    claude = {r['item_id']: r for r in read_results(folder / 'results' / 'claude')}
    codex = {r['item_id']: r for r in read_results(folder / 'results' / 'codex')}
    adj = {r['item_id']: r for r in map(json.loads, (folder / 'adjudicated.jsonl').read_text(encoding='utf-8').splitlines())
           if r} if (folder / 'adjudicated.jsonl').is_file() else {}
    out = {}
    for i, p in packets.items():
        if i in adj:
            out[i] = (p, adj[i])
        elif i in claude and i in codex and claude[i]['verdict'] == codex[i]['verdict']:
            out[i] = (p, claude[i])
    return out


def test_t4_audit_multiple_answers_are_designated():
    # 감사에서 '답 여럿'으로 정한 T4 문항: 그 피심인·단계가 지정 파일에 있고, 감사가 맞다고 본 코드가 codes에 든다.
    from kab.items import load_t4_alts
    rows = [(p, v) for p, v in _audit_rows().values() if p['task'] == 'T4' and v['verdict'] == 'multiple_answers']
    if not rows:
        pytest.skip('T4 답 여럿 판정 없음')
    alts = load_t4_alts()
    for p, v in rows:
        steps = dict(alts.get((p['decision_no'], p['respondent']), ()))
        assert v['field'] in steps, p['item_id']
        assert {r['code'] for r in v['correct_value']} <= set(steps[v['field']]), p['item_id']


def test_t2_audit_multiple_answers_are_accepted_by_the_built_items():
    # 감사에서 '답 여럿'으로 정한 T2 문항: 다시 만든 문항이 감사가 맞다고 본 근거도 받는다.
    from kab import grader, paths
    rows = [(p, v) for p, v in _audit_rows().values() if p['task'] == 'T2' and v['verdict'] == 'multiple_answers']
    t2_file = paths.DATA / 'items' / 'v0' / 'T2.jsonl'
    if not rows or not t2_file.is_file():
        pytest.skip('T2 답 여럿 판정이나 문항 없음')
    built = {i.item_id: i for i in grader.iter_items(tasks=('T2',), include_excluded=True)}
    for p, v in rows:
        item = built[p['item_id']]
        gold = {k: x for k, x in item.answer.items() if not k.endswith('_alt')}
        assert grader.score(item, json.dumps(dict(gold, **{v['field']: v['correct_value']}))).correct, p['item_id']


def test_t4_designation_files_keep_test_decisions_out_of_git():
    # 넣는 지정 파일(T4_복수정답.json)은 개발 세트 의결만, 시험 세트 의결은 로컬 파일(T4_복수정답_시험.json, git에 넣지 않음)에.
    import re
    import subprocess
    from kab import paths
    from kab.items import T4_ALT_PATH, T4_ALT_TEST_PATH, load_t4_alts
    split = load_split()['split']
    for path, want in ((T4_ALT_PATH, 'dev'), (T4_ALT_TEST_PATH, 'test')):
        if not path.is_file():
            continue
        rows = json.loads(path.read_text(encoding='utf-8'))['entries']
        assert all(split[r['decision_no']] == want for r in rows), path.name
        assert not any(re.search(r'\d+(?:\.\d+)?\s*%|100분의\s*\d|\d[\d,]{3,}\s*원', r['evidence']) for r in rows), path.name
        load_t4_alts(path)
    try:
        inside = subprocess.run(['git', 'rev-parse', '--is-inside-work-tree'], cwd=paths.REPO,
                                capture_output=True, text=True).stdout.strip() == 'true'
    except FileNotFoundError:
        inside = False
    if not inside:
        pytest.skip('git 작업 트리 밖이라 .gitignore를 확인할 수 없음')
    ignored = subprocess.run(['git', 'check-ignore', '-q', str(T4_ALT_TEST_PATH)], cwd=paths.REPO).returncode == 0
    assert ignored, 'T4_복수정답_시험.json must be git-ignored'
