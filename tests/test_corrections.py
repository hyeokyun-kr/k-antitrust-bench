import json

import pytest

from kab.corrections import apply_corrections, load_final
from kab.reconcile import FinalField, to_row

NO = '의결2099-001'


def ff(who, field='articles', value=('19-1-8', '40-1-8'), quote='피심인들의 위 행위는 법 제40조 또는 구법 제19조'):
    return FinalField(NO, who, field, list(value) if isinstance(value, tuple) else value, 'auto', quote)


def corr(who, action, new, quote='', old=('19-1-8', '40-1-8')):
    return {'key': f'{NO}|{who}|articles', 'decision_no': NO, 'respondent': who, 'field': 'articles',
            'action': action, 'old_value': list(old), 'new_value': new, 'quote': quote}


def test_apply_replace_keep_and_unknown_removes():
    final = [ff('갑'), ff('을'), ff('병'), ff('갑', 'start', '2020-01-02', '2020. 1. 2.')]
    rows = [corr('갑', 'replace', ['19-1-8'], '갑에 대하여는 구법을 적용한다'),
            corr('을', 'keep', ['40-1-8', '19-1-8'], '을에 대하여는 법 및 구법을 각각 적용한다'),
            corr('병', 'unknown', None)]
    out, st = apply_corrections(final, rows)
    by = {f.key: f for f in out}
    assert [f.key for f in out] == [f'{NO}|갑|articles', f'{NO}|을|articles', f'{NO}|갑|start']   # order kept
    assert by[f'{NO}|갑|articles'].value == ['19-1-8']
    assert by[f'{NO}|갑|articles'].quote == '갑에 대하여는 구법을 적용한다' and by[f'{NO}|갑|articles'].source == 'auto'
    assert by[f'{NO}|을|articles'].value == ['19-1-8', '40-1-8']          # standard (sorted) form
    assert by[f'{NO}|갑|start'].value == '2020-01-02'
    assert (st['corrected_replaced'], st['corrected_kept'], st['corrected_removed']) == (1, 1, 1)
    assert final[0].value == ['19-1-8', '40-1-8']                           # input not changed


def test_corrections_never_add_a_field():
    out, st = apply_corrections([ff('갑')], [corr('없는피심인', 'replace', ['19-1-8'], '인용')])
    assert [f.key for f in out] == [f'{NO}|갑|articles'] and out[0].value == ['19-1-8', '40-1-8']
    assert st['corrections_unmatched'] == 1


def test_load_final_applies_the_corrections_folder_next_to_final(tmp_path):
    final = tmp_path / 'final_auto.jsonl'
    final.write_text(''.join(json.dumps(to_row(f), ensure_ascii=False) + '\n' for f in (ff('갑'), ff('을'))),
                     encoding='utf-8')
    plain, st = load_final(final)
    assert [f.value for f in plain] == [['19-1-8', '40-1-8']] * 2 and st['corrections'] == 0
    folder = tmp_path / 'corrections'
    folder.mkdir()
    (folder / 'articles_mixed_v1.jsonl').write_text(
        json.dumps(corr('갑', 'replace', ['19-1-8'], '갑 인용'), ensure_ascii=False) + '\n'
        + json.dumps(corr('을', 'unknown', None), ensure_ascii=False) + '\n', encoding='utf-8')
    (folder / 'articles_mixed_v1.run.json').write_text('{"not": "a correction"}', encoding='utf-8')
    fixed, st = load_final(final)
    assert [(f.respondent, f.value) for f in fixed] == [('갑', ['19-1-8'])]
    assert st['corrections'] == 2 and st['corrected_removed'] == 1
    assert json.loads(final.read_text(encoding='utf-8').splitlines()[0])['value'] == ['19-1-8', '40-1-8']


def test_items_load_db_sees_the_corrections(tmp_path):
    from kab.items import load_db
    final = tmp_path / 'final_auto.jsonl'
    final.write_text(json.dumps(to_row(ff('갑')), ensure_ascii=False) + '\n', encoding='utf-8')
    (tmp_path / 'corrections').mkdir()
    (tmp_path / 'corrections' / 'x.jsonl').write_text(
        json.dumps(corr('갑', 'replace', ['19-1-8'], '갑 인용'), ensure_ascii=False) + '\n', encoding='utf-8')
    db, st = load_db(final)
    assert db[0].value == ['19-1-8'] and st['corrected_replaced'] == 1


def test_stale_correction_marks_cell_unknown_and_counts_warning():
    import pytest
    final = [ff('갑', value=('40-1-1',))]
    with pytest.warns(RuntimeWarning, match='old_value mismatch'):
        db, stats = apply_corrections(final, [corr('갑', 'replace', ['19-1-8'], '근거 인용')])
    assert db == [] and stats['corrections_stale'] == 1 and stats['corrected_replaced'] == 0
    assert stats['correction_unknown_keys'] == [final[0].key]


# ---------------------------------------------------------------- 사후 감사 정답 고치기

@pytest.mark.filterwarnings('ignore:.*overflow resolution')
def test_post_audit_corrections_replace_the_auto_value_and_survive_the_quote_checks():
    from kab import paths
    from kab.corrections import corrections_dir
    from kab.reconcile import same_value
    final = paths.DATA / 'gold' / 'final_auto.jsonl'
    path = corrections_dir(final) / 'post_audit_v1.jsonl'
    if not path.is_file():
        pytest.skip('사후 감사 고침 파일 없음(data/gold는 git에 넣지 않음)')
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    auto = {}
    for line in final.read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        auto[row['key']] = row
    db, stats = load_final(final)
    got = {f.key: f for f in db}
    assert rows and len({r['key'] for r in rows}) == len(rows)
    for r in rows:
        who = r['respondent']
        assert r['action'] == 'replace' and r['reason'] == 'post_audit' and r['quote'] and r['source_page']
        assert r['key'] == f"{r['decision_no']}|{who}|{r['field']}" and r['key'] in auto
        assert same_value(r['field'], auto[r['key']]['value'], r['old_value'], respondent=who)
        assert not same_value(r['field'], r['old_value'], r['new_value'], respondent=who)
        assert r['key'] in got, '고친 칸이 확정 DB에서 빠짐(조정 사유 인용 점검 등)'
        assert same_value(r['field'], got[r['key']].value, r['new_value'], respondent=who)
    assert not {r['key'] for r in rows} & set(stats['correction_unknown_keys'])
