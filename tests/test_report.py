import csv

from kab.reconcile import FinalField
from kab.report import audit_error_rate, build_db_csv, wilson
from kab.review import ReviewResult


def rr(code, field='final_amount_krw', peeked=False, i=0):
    return ReviewResult(key=f'의결2020-001|갑|{field}|{i}', error_code=code, peeked=peeked)


def test_wilson_zero_errors_300():
    lo, hi = wilson(0, 300)
    assert lo == 0.0 and 0.011 < hi < 0.013        # 상한 약 1.2%


def test_wilson_zero_errors_50():
    assert 0.06 < wilson(0, 50)[1] < 0.08          # 상한 약 7%


def test_audit_error_rate_counts_codes():
    rs = [rr("ok")] * 297 + [rr("extract_error"), rr("answer_leak"), rr("underdetermined")]
    out = audit_error_rate(rs)
    assert out["overall"]["errors"] == 3 and out["by_code"]["answer_leak"] == 1


def test_audit_error_rate_by_field_and_peeked():
    rs = [rr('ok', 'start', True), rr('extract_error', 'start', True), rr('ok', 'end', False),
          rr('ok', 'end', False), rr('answer_leak', 'end', False)]
    out = audit_error_rate(rs)
    assert out['overall']['n'] == 5 and out['by_field']['start']['errors'] == 1
    assert out['by_field']['end']['n'] == 3
    assert out['by_peeked']['true']['n'] == 2 and out['by_peeked']['true']['errors'] == 1
    assert out['by_peeked']['false']['n'] == 3 and out['by_peeked']['false']['errors'] == 1
    assert out['overall']['wilson95'][0] < out['overall']['rate'] < out['overall']['wilson95'][1]


def test_audit_error_rate_empty():
    assert audit_error_rate([])['overall'] == {'errors': 0, 'n': 0, 'rate': None, 'wilson95': None}


def test_build_db_csv_one_row_per_respondent_with_pages(tmp_path):
    text = '=== p.1 ===\n공 정\n=== p.2 ===\n과징금은 갑에게 10\n억 원이다.\n'
    final = [
        FinalField('의결2020-001', '', 'law_regime', 'old19', 'auto', '공정'),
        FinalField('의결2020-001', '갑', 'final_amount_krw', 1000000000, 'auto', '갑에게 10억 원'),
        FinalField('의결2020-001', '을', 'start', '2019-01-02', 'human', ''),
    ]
    out = tmp_path / 'db.csv'
    build_db_csv(final, out, texts={'의결2020-001': text}, dates={'의결2020-001': '2020-02-03'})
    rows = list(csv.DictReader(out.open(encoding='utf-8-sig')))
    assert [r['피심인'] for r in rows] == ['갑', '을']
    a, b = rows
    assert a['의결번호'] == '의결2020-001' and a['의결일'] == '2020-02-03'
    assert a['final_amount_krw'] == '1000000000' and a['final_amount_krw_page'] == '2'
    assert a['final_amount_krw_source'] == 'auto'
    assert a['law_regime'] == 'old19' and a['law_regime_page'] == '1'     # 의결 단위 칸은 모든 피심인 줄에
    assert b['law_regime'] == 'old19' and b['start'] == '2019-01-02' and b['start_source'] == 'human'
    assert b['start_page'] == '' and b['final_amount_krw'] == ''


def test_human_sections_wait_then_fill():
    from kab.report import WAITING, _human_section
    assert _human_section([]) == (WAITING, WAITING)
    rows = [{'key': f'의결2099-001|갑{i}|start', 'kind': 'audit',
             'error_code': 'ok' if i else 'extract_error', 'peeked': False, 'reviewed_at': ''} for i in range(4)]
    audit, adj = _human_section(rows)
    assert '1/4' in audit and adj == WAITING


def test_fix_section_gives_counts_without_decisions_or_respondents(tmp_path):
    import json
    from kab.report import _fix_numbers, _fix_section
    gold = tmp_path / 'gold'
    (gold / 'corrections').mkdir(parents=True)
    rows = [{'key': f'의결2099-001|갑{k}|articles', 'decision_no': '의결2099-001', 'respondent': f'갑{k}',
             'field': 'articles', 'action': a, 'reason': r, 'old_value': ['19-1-8', '40-1-8'], 'new_value': v}
            for k, (a, r, v) in enumerate([('replace', 'agree', ['19-1-8']), ('replace', 'agree', ['40-1-8']),
                                           ('keep', 'agree', ['19-1-8', '40-1-8']), ('unknown', 'disagree', None)])]
    (gold / 'corrections' / 'articles_mixed_v1.jsonl').write_text(
        ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
    (gold / 'corrections' / 'articles_mixed_v1.run.json').write_text(json.dumps({'llm_usd': 1.5, 'llm_usage': {'calls': 2}}),
                                                                    encoding='utf-8')
    fx = _fix_numbers(gold)
    text = '\n'.join(_fix_section(fx))
    assert '고친 유형: 적용 조문 구법·현행법 섞임' in text and '4칸(의결 1건)' in text
    assert '바꿈 2칸' in text and '유지 1칸' in text and '모름으로 돌림 1칸' in text
    assert '두 읽기의 조문이 다름 1' in text and '$1.50' in text
    assert '의결2099' not in text and '갑' not in text
    assert fx['unknown_keys'] == {'의결2099-001|갑3|articles'}
    (gold / 'corrections' / 'articles_mixed_v2.jsonl').write_text(
        json.dumps({**rows[3], 'action': 'replace', 'reason': 'agree'}), encoding='utf-8')
    revised = _fix_numbers(gold)
    assert revised['unknown_keys'] == set()
    assert 'v1: 4칸' in '\n'.join(_fix_section(revised)) and 'v2: 1칸' in '\n'.join(_fix_section(revised))
    assert '아직 없음' in '\n'.join(_fix_section(_fix_numbers(tmp_path / 'none')))
    post = {'key': '의결2099-002|병|articles', 'decision_no': '의결2099-002', 'respondent': '병', 'field': 'articles',
            'action': 'replace', 'reason': 'post_audit', 'old_value': ['19-1-1', '19-1-8'], 'new_value': ['19-1-1']}
    post_adj = dict(post, key='의결2099-002|병|final_adj', field='final_adj')
    (gold / 'corrections' / 'post_audit_v1.jsonl').write_text(
        ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in (post, post_adj)), encoding='utf-8')
    with_post = _fix_numbers(gold)
    text = '\n'.join(_fix_section(with_post))
    assert '4칸(의결 1건)' in text and 'v1: 4칸' in text and 'v2: 1칸' in text
    assert '사후 감사로 고친 칸 2칸(의결 1건, articles 1 · final_adj 1)' in text and '의결2099' not in text


def test_report_shows_both_t1_metrics(tmp_path):
    import json
    from dataclasses import asdict
    from kab.items import Item
    from kab.report import _t1_score_summary
    item = Item('T1-synthetic', 'T1', '의결2099-001', '2099-01-01', '새빛산업', {},
                {'articles': ['19-1-8']}, {})
    (tmp_path / 'T1.jsonl').write_text(json.dumps(asdict(item)) + '\n')
    text = '\n'.join(_t1_score_summary(tmp_path))
    assert 'mapped) 1/1 (100.0%)' in text and 'exact) 1/1 (100.0%)' in text


def test_report_explains_adjustment_quote_check_and_independent_audit(monkeypatch, tmp_path):
    import json
    from kab import paths, report

    monkeypatch.setattr(paths, 'DATA', tmp_path)
    monkeypatch.setattr(report, 'SPOTCHECK_PATH', tmp_path / 'spotcheck.md')
    manifest = tmp_path / 'items' / 'v0' / 'manifest.json'
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({'tasks': {}, 'split_counts': {'dev': 0, 'test': 0}}))
    section = report.build_report().split('## 7. 사람 감사 오류율\n\n', 1)[1]
    paragraph = section.split('\n\n', 1)[0]
    assert '저장된 인용이 사유 문장과 같아서 사실상 자기 확인' in paragraph
    assert '두 독자가 검토하는 재확인층과 사람 감사' in paragraph


def test_report_summarizes_t3_grade_bands_from_the_manifest():
    from kab.report import _t3_band_summary
    row = {'items': 10, 'band': 9, 'no_band': 1, 'band_ambiguous': 2, 'gravity_from_rate': 3, 'rate_off_table': 1,
           'rate_grade_ambiguous': 0, 'band_basis': {'decision_date': 5, 'violation_end': 3, 'listed': 1}}
    man = {'t3_rate_band': {'T3L1': {'dev': row, 'test': dict(row, items=20)}, 'T3L2': {'dev': row}}}
    text = '\n'.join(_t3_band_summary(man))
    assert 'T3L1 개발 10문항: 구간 9 · 등급을 율에 맞춰 바꿈 3 · 판이 여럿이라 겹친 구간 2 · 구간 없음(정확 일치) 1' in text
    assert 'T3L1 시험 20문항' in text and 'T3L2 개발 10문항' in text
    assert '확정 종기 3 · 의결일에 가능한 판 5 · 판 지정 목록 1' in text
    assert '사업자단체' not in text
    assert _t3_band_summary({}) == []


def test_report_counts_t3_items_left_out_as_association_rates():
    from kab.report import _t3_band_summary
    row = {'items': 10, 'band': 10, 'no_band': 0, 'band_ambiguous': 0, 'gravity_from_rate': 0, 'rate_off_table': 0,
           'rate_grade_ambiguous': 0, 'band_basis': {'decision_date': 10},
           'excluded': {'association_article': 3, 'association_rate': 1}}
    text = '\n'.join(_t3_band_summary({'t3_rate_band': {'T3L1': {'test': row}}}))
    assert 'T3L1 시험 10문항: 구간 10' in text
    assert '사업자단체 금지행위 기준율이라 뺀 피심인 4 (조문 3 · 20% 넘는 표 밖 율 1)' in text
