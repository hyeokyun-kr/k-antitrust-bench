from dataclasses import replace

import pytest

from kab import audit_t3, cli, grader
from test_eval_prompts import fixture_item


@pytest.mark.parametrize(("date", "gravity", "rate", "flag"), [
    ("2017-11-30", "중대성약함", 3, True),
    ("2017-11-30", "중대", 3, False),
    ("2017-11-30", "매우중대", 10, False),
    ("2017-11-30", "매우중대", 10.001, True),
    ("2026-04-29", "중대", 4, False),
    ("2026-04-30", "중대", 4, True),
    ("2026-04-30", "중대", 15, False),
    ("2026-04-30", "중대", 18, True),
])
def test_audit_uses_decision_date_and_table_endpoints(date, gravity, rate, flag):
    item = replace(fixture_item("T3L1"), decision_date=date, answer={"gravity": gravity, "base_rate_pct": rate})
    assert bool(list(audit_t3.off_table([item]))) == flag


def test_audit_cli_writes_only_off_table_dev_and_test_items(monkeypatch, capsys):
    dev = replace(fixture_item("T3L1"), decision_date="2026-04-30",
                  answer={"gravity": "중대", "base_rate_pct": 4})
    test = replace(dev, task="T3L2", item_id="example-test", meta={"split": "test"})
    good = replace(test, item_id="on-table-test", answer={"gravity": "중대", "base_rate_pct": 15})
    monkeypatch.setattr(grader, "iter_items", lambda **kw: iter([dev, test, good]))
    assert cli.main(["audit-t3"]) == 0
    output = capsys.readouterr().out
    assert "dev T3L1 · 표 밖 1문항" in output
    assert "test T3L2 · 표 밖 1문항" in output
    assert "example-test" in output and "on-table-test" not in output
    assert cli.main(["audit-t3", "--split", "dev"]) == 0
    assert "example-test" not in capsys.readouterr().out


# ---------------------------------------------------------------- 적용 판과 정답 등급 구간

from decimal import Decimal

from kab.audit_t3 import Band


def test_grade_bands_join_the_score_rows_of_one_grade():
    old = audit_t3.grade_bands('제2017-21호')
    assert old == {'매우중대': Band(Decimal('7.0'), Decimal('10.0'), True),
                   '중대': Band(Decimal('3.0'), Decimal('7.0'), False),
                   '중대성약함': Band(Decimal('0.5'), Decimal('3.0'), False)}
    new = audit_t3.grade_bands('제2021-50호')
    assert new['매우중대'] == Band(Decimal('10.5'), Decimal('20.0'), True)
    assert new['중대'] == Band(Decimal('3.0'), Decimal('10.5'), False)
    assert audit_t3.grade_bands('제2026-3호')['중대'] == Band(Decimal('15.0'), Decimal('18.0'), False)


@pytest.mark.parametrize(("rate", "inside"), [(3, True), (6.999, True), (7, False), (2.999, False)])
def test_band_endpoints_follow_the_notice_words(rate, inside):
    assert audit_t3.grade_bands('제2017-21호')['중대'].contains(rate) is inside
    assert audit_t3.grade_bands('제2017-21호')['매우중대'].contains(10) is True


def test_applied_versions_use_the_end_date_like_t5():
    assert audit_t3.applied_versions('의결2099-002', 'A', '2026-01-08', '2023-09-13', listed={}) == (
        ('제2021-50호',), 'violation_end')
    assert audit_t3.applied_versions('의결2099-088', 'A', '2023-06-05', None, listed={}) == (
        ('제2017-21호', '제2021-50호'), 'decision_date')
    assert audit_t3.applied_versions('의결2099-161', 'A', '2016-03-01', None, listed={}) == (
        ('제2015-14호',), 'decision_date')
    assert audit_t3.applied_versions('의결2099-151', 'A', '2015-03-01', None, listed={}) == ((), 'no_rules')


def test_applied_versions_listed_respondent_first_then_decision():
    listed = {('의결2099-069', ''): ('제2017-21호',), ('의결2099-069', '가나 주식회사'): ('제2021-50호',)}
    assert audit_t3.applied_versions('의결2099-069', '가나 주식회사', '2024-03-14', None, listed=listed) == (
        ('제2021-50호',), 'listed')
    assert audit_t3.applied_versions('의결2099-069', '다라 주식회사', '2024-03-14', '2022-05-20', listed=listed) == (
        ('제2017-21호',), 'listed')


def test_band_for_one_version_or_versions_that_agree():
    band = audit_t3.band_for('중대', 5.0, ('제2017-21호',))
    assert band == (Band(Decimal('3.0'), Decimal('7.0'), False), ('제2017-21호',), False)
    assert audit_t3.band_for('중대성약함', 2, ('제2017-21호', '제2021-50호'))[2] is False


def test_band_for_uses_the_overlap_when_the_versions_differ():
    band, versions, ambiguous = audit_t3.band_for('중대', 3, ('제2017-21호', '제2021-50호'))
    assert band == Band(Decimal('3.0'), Decimal('7.0'), False) and ambiguous
    assert versions == ('제2017-21호', '제2021-50호')


def test_band_for_keeps_every_evidence_version_and_has_no_band_when_their_overlap_misses_the_rate():
    # 검토 결과: 판을 정답 등급으로 거꾸로 고르지 않는다. 중대 8%는 제2017-21호 표에서 매우중대(7~10%),
    # 제2021-50호 표에서 중대(3~10.5%)다. 근거로 판이 하나로 안 정해지면 두 판의 겹친 구간 [3,7)에 8이 없으므로
    # 구간 없음(정확 일치)이다. 제2021-50호만 남기던 옛 동작은 정답 등급이 판을 고른 셈이었다.
    assert audit_t3.band_for('중대', 8, ('제2017-21호', '제2021-50호')) is None
    assert audit_t3.band_for('매우중대', 8, ('제2017-21호', '제2021-50호')) is None
    assert audit_t3.grade_of_rate(8, ('제2017-21호', '제2021-50호')) == {'제2017-21호': '매우중대', '제2021-50호': '중대'}
    # 원문이 판을 하나로 정하면 그 판의 구간이다.
    assert audit_t3.band_for('중대', 8, ('제2021-50호',)) == (
        Band(Decimal('3.0'), Decimal('10.5'), False), ('제2021-50호',), False)
    # 제2026-3호의 중대는 15~18%: 제2026-3호가 후보로 남으면 3%의 중대 구간은 겹치지 않는다(빈 교집합 = 구간 없음).
    assert audit_t3.band_for('중대', 3, ('제2017-21호', '제2021-50호', '제2024-21호', '제2026-3호')) is None
    band, versions, ambiguous = audit_t3.band_for('중대', 3, ('제2017-21호', '제2021-50호', '제2024-21호'))
    assert versions == ('제2017-21호', '제2021-50호', '제2024-21호') and ambiguous
    assert band == Band(Decimal('3.0'), Decimal('7.0'), False)


def test_band_for_none_when_no_version_holds_the_rate_in_that_grade():
    assert audit_t3.band_for('매우중대', 5, ('제2017-21호',)) is None
    assert audit_t3.band_for('중대', 7, ('제2017-21호',)) is None
    assert audit_t3.band_for('중대', 3, ()) is None


def test_listed_versions_file_is_valid():
    if not audit_t3.LISTED_PATH.is_file():
        pytest.skip('판 지정 목록 없음(시험 세트 줄이 있어 git에 넣지 않음)')
    listed = audit_t3.load_listed()
    assert listed, '판 지정 목록이 비어 있음'
    known = {v.version for v in audit_t3.calculator.VERSIONS}
    for (no, who), versions in listed.items():
        assert no.startswith('의결') and versions and set(versions) <= known
    raw = audit_t3.json.loads(audit_t3.LISTED_PATH.read_text(encoding='utf-8'))
    assert all(row['evidence'].strip() for row in raw['entries'])


def test_listed_respondents_are_respondents_of_the_db():
    # 검토 결과: 피심인 줄의 이름은 확정 DB 이름과 글자까지 같아야 한다(다르면 의결 줄이나 종기로 조용히 넘어감).
    final = audit_t3.paths.DATA / 'gold' / 'final_auto.jsonl'
    if not final.is_file():
        pytest.skip('확정 DB 없음(data/gold는 git에 넣지 않음)')
    known = {(r['decision_no'], r['respondent'])
             for r in map(audit_t3.json.loads, final.read_text(encoding='utf-8').splitlines())}
    decisions = {no for no, _ in known}
    for no, who in audit_t3.load_listed():
        assert no in decisions, no
        assert not who or (no, who) in known, (no, who)
