import json
from collections import Counter
from pathlib import Path

import pytest

from kab.corpus import Decision
from kab.reconcile import FinalField, QueueItem
from kab.review import (source_blocks, ERROR_CODES, FIELD_LABELS, ReviewResult, format_value, import_results,
                        make_review_html, sample_audit, write_bundles)

FIELDS = ('articles', 'start', 'gravity', 'adj1')


def fake_final(n=3, years=(2017, 2023)):
    out = []
    for i in range(n):
        no = f'의결{years[i % 2]}-{i:03d}'
        out.append(FinalField(no, f'회사{i}', FIELDS[i % 4], '값', 'auto', '인용'))
    return out


TEXT = '=== p.1 ===\n첫 쪽 내용입니다.\n=== p.2 ===\n둘째 쪽에 광현레미\n콘이 있다.\n과징금 312,000,000원을 부과한다.\n=== p.3 ===\n셋째 쪽'


class _Decisions(dict):
    def __missing__(self, no):
        return Decision(no, '', '', [], TEXT)


def fake_decisions():
    return _Decisions()


def test_sample_audit_excludes_and_is_reproducible():
    final = fake_final(n=2000)
    ex = {final[0].key, final[1].key}
    a = sample_audit(final, n=300, exclude=ex)
    b = sample_audit(list(reversed(final)), n=300, exclude=ex)
    assert [x.key for x in a] == [x.key for x in b] and len(a) == 300
    assert not ({x.key for x in a} & ex)


def test_sample_audit_proportional_and_exact_total():
    final = fake_final(n=1000)                      # 4 kinds x 2 periods, 125 each
    final += [FinalField(f'의결2019-{i:03d}', 'x', 'base_fixed_krw', 5, 'auto', 'q') for i in range(40)]
    s = sample_audit(final, n=101)
    assert len(s) == 101 and len({x.key for x in s}) == 101
    by = Counter(x.field for x in s)
    assert by['base_fixed_krw'] in (3, 4)           # 40/1040 of 101 = 3.9
    assert sample_audit(final[:10], n=100) and len(sample_audit(final[:10], n=100)) == 10


def test_allocate_gives_all_of_a_small_stratum_and_shares_the_rest():
    from kab.review import _allocate
    a = _allocate({'a': 1, 'b': 100, 'c': 100}, 200)           # 200 of 201: a's share rounds up to 1
    assert a['a'] == 1 and sum(a.values()) == 200 and a['b'] <= 100 and a['c'] <= 100
    a = _allocate({'a': 3, 'b': 1000}, 10)                      # largest remainder, total exact
    assert sum(a.values()) == 10 and a['a'] <= 3


def test_review_html_contains_page_and_codes(tmp_path):
    out = tmp_path / "audit.html"
    items = [FinalField('의결2017-000', '회사', 'final_amount_krw', 312000000, 'auto', '광현레미콘이 있다.')]
    make_review_html(items, fake_decisions(), out, mode="audit")
    html = out.read_text(encoding="utf-8")
    assert "사실만으로 답이 안 정해짐" in html and "결과 내려받기" in html
    data = json.loads(html.split('const DATA = ')[1].split(';\nconst $')[0])
    page = data['items'][0]['blocks'][0]['html']
    assert '<span class="q">광현레미\n콘이 있다.</span>' in page and "<mark>" not in page and "둘째 쪽에" in page
    assert "첫 쪽 내용" not in page and "셋째 쪽" not in page      # only the page holding the quote
    assert "312,000,000원" in html and "최종 과징금" in html


def test_adjudicate_html_has_choices_without_sources(tmp_path):
    out = tmp_path / "adj.html"
    q = QueueItem('의결2017-000', '회사', 'start_basis', ['합의일', '기타'], ['광현레미\n콘이 있다.'])
    make_review_html([q], fake_decisions(), out, mode="adjudicate")
    html = out.read_text(encoding="utf-8")
    assert "원문으로 정할 수 없음" in html and "직접 입력" in html and "underdetermined" in html
    assert "시작일 근거" in html and "합의일" in html


def test_format_value():
    assert format_value('final_amount_krw', 312000000) == '312,000,000원'
    assert format_value('law_regime', 'old19') == '옛 제19조'
    adj = [{'reason_text': '조사 협력', 'reason_code': 'x', 'direction': '-', 'pct': 20.0}]
    assert format_value('adj1', adj) == '조사 협력 · 감경 · 20%'
    assert format_value('adj1', []) == '없음'
    assert FIELD_LABELS['law_regime'].startswith('적용 법')


def test_write_bundles_removes_stale(tmp_path):
    (tmp_path / '감사_009.html').write_text('old')
    (tmp_path / '판정_001.html').write_text('keep')
    paths = write_bundles(fake_final(n=120), fake_decisions(), tmp_path, 'audit', per=50)
    assert [p.name for p in paths] == ['감사_001.html', '감사_002.html', '감사_003.html']
    assert not (tmp_path / '감사_009.html').exists() and (tmp_path / '판정_001.html').exists()


def test_import_results_roundtrip(tmp_path):
    p = tmp_path / "r.json"
    p.write_text(json.dumps([{"key": "k1", "error_code": "ok"},
                             {"key": "k2", "chosen_value": 5, "note": "n", "reviewed_at": "t",
                              "custom": True, "peeked": True}]), encoding="utf-8")
    r = import_results(p)
    assert r[0].error_code == "ok" and r[1].chosen_value == 5 and r[1].note == "n"
    assert (r[0].custom, r[0].peeked) == (False, False) and (r[1].custom, r[1].peeked) == (True, True)
    assert ERROR_CODES == ('ok', 'extract_error', 'answer_leak', 'underdetermined', 'multiple_answers')
    assert isinstance(r[0], ReviewResult)


def test_audit_default_view_has_no_highlight_and_full_text_once(tmp_path):
    out = tmp_path / "a.html"
    items = [FinalField('의결2017-000', 'a', 'final_amount_krw', 1, 'auto', '광현레미콘이 있다.'),
             FinalField('의결2017-000', 'b', 'gravity', '중대', 'auto', '광현레미콘이 있다.')]
    make_review_html(items, fake_decisions(), out, mode="audit")
    page = out.read_text(encoding="utf-8")
    assert '<mark' not in page.split('const DATA = ')[1].split(';\nconst $')[0]
    assert '.peek .q' in page          # the class highlights only under body.peek
    assert "원문과 비교해 이 값을 판정하세요" in page and "인용 위치 보기" in page and "전체 원문 보기" in page
    data = json.loads(page.split('const DATA = ')[1].split(';\nconst $')[0])
    assert list(data['texts']) == ['의결2017-000'] and len(data['bundle_id']) == 8


def test_audit_highlights_every_item_of_an_adjustment_list():
    text = TEXT + '\n=== p.4 ===\n가중 사유 가나다라마바 있음.'
    adj = [{'reason_text': '광현레미콘이 있다.', 'direction': '+', 'pct': 10.0},
           {'reason_text': '가중사유가나다라마바있음.', 'direction': '+', 'pct': 5.0}]
    from kab.review import _item_data
    d = _item_data(FinalField('의결2017-000', 'a', 'adj1', adj, 'auto', '광현레미콘이 있다.'),
                   text, 'audit')
    assert [b['html'].count('class="q"') for b in d['blocks']] == [1, 1]


def test_quote_occurring_twice_on_different_pages_shows_both():
    text = '=== p.1 ===\n가나다라마바사\n=== p.2 ===\n다른 내용\n=== p.3 ===\n가나다라\n마바사 끝'
    blocks, n = source_blocks(text, ['가나다라마바사'])
    assert n == 2 and len(blocks) == 2
    assert blocks[0]['html'].count('<mark>') == 1 and '다른 내용' not in blocks[0]['html']
    assert '<mark>가나다라\n마바사</mark>' in blocks[1]['html']
    d_html = [b['html'] for b in blocks]
    assert all('다른 내용' not in h for h in d_html)


def test_bundle_id_changes_with_items(tmp_path):
    def bid(items):
        out = tmp_path / 'b.html'
        make_review_html(items, fake_decisions(), out, mode='audit')
        return json.loads(out.read_text(encoding='utf-8').split('const DATA = ')[1].split(';\nconst $')[0])['bundle_id']
    f = fake_final(n=4)
    assert bid(f[:2]) != bid(f[:3]) and bid(f[:2]) == bid(f[:2])


def test_import_review_unifies_aliases_and_propagates_latest_human_values(monkeypatch, tmp_path):
    import csv
    from kab import cli, paths, report
    from kab.corpus import Decision
    from kab.corrections import load_final, load_human
    from kab.items import build_items
    from kab.reconcile import FinalField, QueueItem, to_row

    rep, alias, who = '의결2098-001', '의결2098-002', '새빛산업'
    quotes = {
        'articles': '새빛산업에 법 제40조 제1항 제1호를 적용한다.',
        'final_adj': '새빛산업의 부과과징금 조정 사유 없음.',
        'final_amount_krw': '새빛산업은 3억 1,200만 원을 국고에 납부하여야 한다.',
        'end': '새빛산업의 공동행위는 2022년 2월 3일에 종료했다.',
    }
    text = '주 문\n과징금을 국고에 납부한다.\n이 유\n1. 기초사실\n공동 입찰에 응했다.\n' + '\n'.join(quotes.values())
    decs = {n: Decision(n, '2098-01-02', '입찰 사건', [], text) for n in (rep, alias)}
    auto = FinalField(alias, who, 'articles', ['40-1-1'], 'auto', quotes['articles'])
    hide = FinalField(alias, who, 'adj1', [], 'auto', '1차 조정 없음')
    source = tmp_path / 'gold' / 'final_auto.jsonl'
    rev = tmp_path / 'review'
    split = {'documents': [[rep, alias]], 'split': {rep: 'dev', alias: 'dev'}}
    (tmp_path / 'splits').mkdir()
    (tmp_path / 'splits' / 'v0.json').write_text(json.dumps(split))
    (rev / 'results').mkdir(parents=True)
    source.parent.mkdir()
    write = lambda p, vv: p.write_text(''.join(json.dumps(to_row(v), ensure_ascii=False) + '\n' for v in vv))
    write(source, [auto, hide])
    queue = [QueueItem(alias, who, field, [[]] if field == 'adj1' else [], [q])
             for field, q in {**quotes, 'adj1': '1차 조정 없음'}.items() if field != 'articles']
    write(rev / 'queue.jsonl', queue)
    write(rev / 'audit_sample.jsonl', [auto])
    newer = [{"key": f'{rep}|{who}|adj1', "error_code": "underdetermined", "reviewed_at": "2026-11-24T03:00:00Z"},
             {"key": f'{rep}|{who}|articles', "error_code": "ok", "reviewed_at": "2026-11-24T03:01:00Z"}]
    older = [{"key": hide.key, "chosen_value": [], "reviewed_at": "2026-11-24T10:00:00+09:00"},
             {"key": f'{alias}|{who}|final_adj', "chosen_value": "[]", "custom": True},
             {"key": f'{alias}|{who}|final_amount_krw', "chosen_value": "3억 1200만", "custom": True},
             {"key": f'{alias}|{who}|end', "chosen_value": "2022년 2월 3일", "custom": True},
             {"key": f'{alias}|{who}|adj2', "chosen_value": [], "custom": True}]
    for filename, rows in (('a.json', newer), ('z.json', older)):
        (rev / 'results' / filename).write_text(json.dumps(rows))
    monkeypatch.setattr(paths, 'DATA', tmp_path)
    monkeypatch.setattr(cli, 'load_working_copy', lambda _: list(decs.values()))
    assert cli.main(['import-review']) == 0
    db, stats = load_final(source)
    by_field = {f.field: f for f in db}
    assert 'adj1' not in by_field and stats['undetermined'] == 1
    assert by_field['final_adj'].value == [] and by_field['final_adj'].decision_no == rep
    assert by_field['final_amount_krw'].value == 312_000_000 and by_field['end'].value == '2022-02-03'
    assert {f.field for f in sample_audit(db, documents=split['documents'])} == {'articles'}
    assert [i.answer for i in build_items(db, decs, split=split)[0] if i.task == 'T1'] == [{'articles': ['40-1-1']}]
    csv_path = tmp_path / 'db.csv'
    report.build_db_csv(db, csv_path, {n: d.text for n, d in decs.items()})
    with csv_path.open(encoding='utf-8-sig') as fh:
        rows = {r['의결번호']: r for r in csv.DictReader(fh)}
    assert rows[rep]['final_adj'] == '[]' and rows[rep]['final_adj_source'] == 'human'
    assert all(not r['adj1'] for r in rows.values())
    audit, adj = report._human_section(load_human(source))
    assert '0/1' in audit and '직접 입력 3' in adj and '정할 수 없음 1' in adj


def test_audit_displays_actual_item_input_and_scored_fields(tmp_path):
    from kab.items import Item
    from kab.reconcile import FinalField
    from kab.review import audit_item_inputs
    no, rep = '의결2098-002', '의결2098-001'
    who = '새빛'
    field = FinalField(no, who, 'articles', ['19-1-8'], 'auto', '원문 인용')
    item = Item('T1-synthetic', 'T1', rep, '2098-01-01', who, {'facts': '모델에게 보낸 실제 입력'},
                {'articles': ['19-1-8']})
    groups = [[rep, no]]
    examples = audit_item_inputs([item], groups)
    out = tmp_path / 'audit.html'
    from types import SimpleNamespace
    make_review_html([field], {no: SimpleNamespace(text='원문 인용')}, out, 'audit',
                     item_inputs=examples, reps={no: rep})
    html = out.read_text()
    data = json.loads(html.split('const DATA = ', 1)[1].split(';\n', 1)[0])
    assert data['items'][0]['examples'] == [
        {'task': 'T1', 'item_id': item.item_id, 'input': item.input, 'fields': ['articles']}]
    assert "el('details')" in html and '채점 필드' in html


def test_review_cli_keeps_frozen_bundles_and_allows_adjudication_from_frozen_rows(monkeypatch, tmp_path, capsys):
    from dataclasses import replace
    from kab import cli, grader, paths, review
    from kab.items import Item
    from kab.reconcile import to_row

    no, quote = '의결2099-001', '광현레미콘이 있다.'
    a = FinalField(no, 'A', 'articles', ['19-1-8'], 'auto', quote)
    b = replace(a, respondent='B')
    q = QueueItem(no, 'C', 'articles', [['19-1-8']], [quote])
    missing = replace(q, respondent='D')
    new = replace(q, respondent='E')
    audit_path = tmp_path / 'review' / review.AUDIT_SAMPLE
    queue_path = audit_path.with_name('queue.jsonl')
    final_path = tmp_path / 'gold' / 'final_auto.jsonl'
    for path, vals in ((audit_path, [b, a]), (queue_path, [q, missing]), (final_path, [a, b])):
        review.write_human(path, [to_row(v) for v in vals])
    monkeypatch.setattr(paths, 'DATA', tmp_path)
    monkeypatch.setattr(cli, 'load_working_copy', lambda _: [fake_decisions()[no]])
    item = Item('T1-fake', 'T1', no, '2099-01-01', 'B', {'facts': '이전 입력'}, {'articles': b.value})
    monkeypatch.setattr(grader, 'load_items', lambda *args, **kwargs: [item])
    rev = audit_path.parent

    def render(mode):
        assert cli.main(['review-html', '--mode', mode, '--n', '1']) == 0
        [path] = review.bundle_files(rev, mode)
        payload = path.read_text().split('const DATA = ', 1)[1].split(';\n', 1)[0]
        return path, json.loads(payload)

    adj, before_adj = render('adjudicate')
    aud, before_aud = render('audit')
    old_id = 'abcdef01'
    adj.write_text(adj.read_text().replace(before_adj['bundle_id'], old_id, 1))
    frozen_queue = queue_path.with_name(review.QUEUE_FROZEN).read_bytes()
    frozen_audit = audit_path.read_bytes()

    review.write_human(queue_path, [to_row(new)])
    changed = replace(b, value=['40-1-8'], quote='둘째 쪽에')
    settled = replace(a, respondent=q.respondent)
    review.write_human(final_path, [to_row(changed), to_row(settled)])
    item.input['facts'] = '지금 입력'
    for mode, path, before in (('adjudicate', adj, before_adj), ('audit', aud, before_aud)):
        new_path, after = render(mode)
        assert new_path == path
        assert before['bundle_id'] == after['bundle_id']
        assert [x['key'] for x in before['items']] == [x['key'] for x in after['items']]
        first, second = after['items']
        if mode == 'adjudicate':
            assert first['status'] == '이미 자동 확정됨'
            assert 'status' not in second and second['cands'][0]['value'] == missing.candidates[0]
            assert second['blocks'][0]['found'] and '<mark>광현레미\n콘이 있다.</mark>' in second['blocks'][0]['html']
            assert after['previous_bundle_ids'] == [old_id]
            assert render(mode)[1]['previous_bundle_ids'] == [old_id]
        else:
            assert second['status'] == '현재 DB에 없음'
            assert first['value'] == '제40조 제1항 제8호'
            assert '둘째 쪽에</span>' in first['blocks'][0]['html']
            assert first['examples'][0]['input']['facts'] == '지금 입력'
    assert queue_path.with_name(review.QUEUE_FROZEN).read_bytes() == frozen_queue
    assert audit_path.read_bytes() == frozen_audit
    assert '현재 DB에 없음 1건' in capsys.readouterr().out

    result_dir = rev / 'results'
    result_dir.mkdir()
    (result_dir / 'a.json').write_text(json.dumps([
        {'key': q.key, 'mode': 'adjudicate', 'chosen_value': q.candidates[0]},
        {'key': missing.key, 'mode': 'adjudicate', 'chosen_value': missing.candidates[0]},
        {'key': a.key, 'mode': 'audit', 'error_code': 'ok'},
        {'key': new.key, 'mode': 'adjudicate', 'error_code': 'underdetermined'},
    ]))
    assert cli.main(['import-review']) == 0
    assert '키 불일치 1건' in capsys.readouterr().out
    assert {r['key'] for r in map(json.loads, final_path.with_name('human.jsonl').read_text().splitlines())} == {
        q.key, missing.key, a.key}
    assert cli.main(['review-html', '--mode', 'audit', '--n', '1', '--resample']) == 0
    assert len(review.load_rows(audit_path, FinalField)) == 1


@pytest.mark.parametrize('mode', ['adjudicate', 'audit', 'audit-resolved'])
def test_review_cli_requires_frozen_file_when_bundles_exist(monkeypatch, tmp_path, mode):
    from kab import cli, paths, review
    from kab.corrections import RESOLVED_FILE
    from kab.reconcile import to_row

    rev = tmp_path / 'review'
    final = tmp_path / 'gold' / 'final_auto.jsonl'
    cell = fake_final(1)[0]
    queue = QueueItem(cell.decision_no, '판정대상', cell.field, [], [])
    review.write_human(final, [to_row(cell)])
    review.write_human(final.parent / 'corrections' / RESOLVED_FILE, [
        {'key': queue.key, 'value': ['19-1-8'], 'codex_quote': '조문 인용'},
    ])
    queue.respondent = '대기열'
    review.write_human(rev / 'queue.jsonl', [to_row(queue)])
    monkeypatch.setattr(paths, 'DATA', tmp_path)
    monkeypatch.setattr(cli, 'load_working_copy', lambda _: [fake_decisions()[cell.decision_no]])
    sample = rev / {'adjudicate': review.QUEUE_FROZEN, 'audit': review.AUDIT_SAMPLE,
                    'audit-resolved': review.RESOLVED_SAMPLE}[mode]
    args = ['review-html', '--mode', mode]

    assert cli.main(args) == 0
    [bundle] = review.bundle_files(rev, mode)
    assert sample.stat().st_size > 0
    sample.unlink()
    before = {p.name: p.read_bytes() for p in rev.iterdir()}
    with pytest.raises(SystemExit, match=rf'{sample.name}.*--resample'):
        cli.main(args)
    assert {p.name: p.read_bytes() for p in rev.iterdir()} == before

    assert cli.main([*args, '--resample']) == 0
    assert sample.stat().st_size > 0 and bundle.is_file()


@pytest.mark.parametrize('existing', [False, True])
def test_review_cli_empty_queue_keeps_bundles_and_does_not_freeze(monkeypatch, tmp_path, capsys, existing):
    from kab import cli, paths, review

    rev = tmp_path / 'review'
    review.write_human(tmp_path / 'gold' / 'final_auto.jsonl', [])
    review.write_human(rev / 'queue.jsonl', [])
    monkeypatch.setattr(paths, 'DATA', tmp_path)
    if existing:
        (rev / '판정_001.html').write_text('기존 묶음')
    before = {p.name: p.read_bytes() for p in rev.iterdir()}
    args = ['review-html', '--mode', 'adjudicate']
    assert cli.main([*args, '--resample'] if existing else args) == 0
    assert {p.name: p.read_bytes() for p in rev.iterdir()} == before
    assert '0건' in capsys.readouterr().out


# ---------------------------------------------------------------- user spot check

def _spot_fixture(n_dec=30):
    from kab.items import Item
    sample, final = [], []
    for d in range(n_dec):
        no, who = f'의결2020-{d:03d}', f'회사{d}'
        for task in ('T1', 'T3L1', 'T4', 'T5orig'):
            sample.append(Item(f'{task}-2020-{d:03d}-r01', task, no, '2020-01-01', who,
                               {'base_rate_pct': 1.0}, {}))
        adj = [{'reason_text': '사유', 'direction': '-', 'pct': 10.0}]
        vals = {'articles': ['19-1-1'], 'gravity': '중대한 위반행위', 'base_rate_pct': 1.0,
                'adj1': adj, 'adj2': adj, 'final_adj': adj, 'final_amount_krw': 1000000}
        final += [FinalField(no, who, f, v, 'auto', '인용') for f, v in vals.items()]
    return sample, final


def test_spot_cells_mix_kinds():
    from kab.review import SPOT_FIELDS, spot_cells
    sample, final = _spot_fixture()
    cells = spot_cells(sample, final)
    assert len(cells) == 30
    assert len({c.field for c in cells}) >= 5 and {c.field for c in cells} <= set(SPOT_FIELDS)
    assert max(Counter(c.decision_no for c in cells).values()) <= 2
    assert [c.key for c in cells] == [c.key for c in spot_cells(sample, final)]


def test_spot_cells_short_kind_and_cap():
    from kab.review import spot_cells
    sample, final = _spot_fixture(6)
    cells = spot_cells(sample, final, n=30)
    assert len(cells) == 12 and max(Counter(c.decision_no for c in cells).values()) == 2


def test_spot_html_has_three_buttons(tmp_path):
    from kab.review import SPOT_CODES, spot_cells
    sample, final = _spot_fixture(8)
    cells = spot_cells(sample, final, n=10)
    out = tmp_path / '확인_001.html'
    make_review_html(cells, fake_decisions(), out, 'spot')
    page = out.read_text(encoding='utf-8')
    data = json.loads(page.split('const DATA = ', 1)[1].split(';\n', 1)[0])
    assert tuple(e['code'] for e in data['errors']) == SPOT_CODES
    assert '원문에서 못 찾음' in page and data['intro'][0].startswith('정답 칸의 값이')
    assert 'auto' not in json.dumps(data['items'], ensure_ascii=False)


def test_spot_agreement_field_aware():
    from kab.review import spot_agreement
    rows = [{'key': 'a', 'field': 'adj1', 'error_code': 'ok', 'item_id': 'i1'},
            {'key': 'b', 'field': 'adj1', 'error_code': 'extract_error', 'item_id': 'i2'},
            {'key': 'c', 'field': 'adj1', 'error_code': 'extract_error', 'item_id': 'i3'},
            {'key': 'd', 'field': 'adj1', 'error_code': 'ok', 'item_id': 'i4'},
            {'key': 'e', 'field': 'adj1', 'error_code': 'ok', 'item_id': 'zz'}]
    ai = {'i1': {'verdict': 'ok', 'field': None},
          'i2': {'verdict': 'extract_error', 'field': 'adj1'},
          'i3': {'verdict': 'extract_error', 'field': 'gravity'},
          'i4': {'verdict': 'underdetermined', 'field': None}}
    r = spot_agreement(rows, ai)
    got = [(x['comparable'], x['agree']) for x in r['rows']]
    assert got == [(True, True), (True, True), (False, None), (False, None), (False, None)]
    assert (r['cells'], r['compared'], r['agree']) == (5, 2, 2)
    r = spot_agreement([{'key': 'b', 'field': 'adj1', 'error_code': 'ok', 'item_id': 'i2'}], ai)
    assert r['rows'][0]['agree'] is False


def _adj_fixture(n_dec=12):
    sample, final = _spot_fixture(n_dec)
    heads = {'adj1': '2) 1차 조정', 'adj2': '3) 2차 조정', 'final_adj': '4) 부과과징금의 결정'}
    texts = {}
    for f in final:
        texts[f.decision_no] = '=== p.1 ===\n' + '\n'.join(f'{h}\n내용1\n내용2\n내용3' for h in heads.values())
    for f in final:
        if f.field in heads and int(f.decision_no[-3:]) % 2:
            f.value = []
    return sample, final, texts, heads


def test_spot_includes_empty_adjustments(tmp_path):
    from kab.review import spot_cells
    sample, final, texts, heads = _adj_fixture()
    cells = spot_cells(sample, final, n=30, texts=texts)
    out = tmp_path / '확인_001.html'
    make_review_html(cells, fake_decisions(), out, 'spot')
    page = out.read_text(encoding='utf-8')
    data = json.loads(page.split('const DATA = ', 1)[1].split(';\n', 1)[0])
    by_key = {i['key']: i for i in data['items']}
    assert all(i['respondent'] and i['respondent'] != '(결정 전체)' for i in data['items'])
    for kind, head in heads.items():
        empties = [c for c in cells if c.field == kind and c.value == []]
        assert len(empties) >= 2
        assert all(c.quote == head for c in empties)
        assert len({c.decision_no for c in empties}) == len(empties)
        assert all(f"'{c.respondent}'" in by_key[c.key]['question'] for c in empties)
    assert max(Counter(c.decision_no for c in cells).values()) <= 2
    # no heading in the text -> the empty candidate is skipped
    cells = spot_cells(sample, final, n=30, texts={no: 'x' for no in texts})
    assert not [c for c in cells if c.value == []]


def test_spot_adj_shows_code_not_sentence(tmp_path):
    adj = [{'reason_text': '과거 3년간 법 위반 횟수 7회에 해당하므로 가중한다.', 'reason_code': '반복위반',
            'direction': '+', 'pct': 20.0}]
    cells = [FinalField('의결2020-001', '회사', 'adj1', adj, 'auto', adj[0]['reason_text']),
             FinalField('의결2020-001', '회사', 'adj2', [], 'auto', '=== p.1 ===')]
    out = tmp_path / '확인_001.html'
    make_review_html(cells, fake_decisions(), out, 'spot')
    page = out.read_text(encoding='utf-8')
    data = json.loads(page.split('const DATA = ', 1)[1].split(';\n', 1)[0])
    first, second = data['items']
    assert '가중 20%' in first['value'] and '반복위반' in first['value'] and '벌점' in first['value']
    assert adj[0]['reason_text'] not in first['value']
    assert '방향' in first['question'] and "'회사'" in first['question']
    from kab.review import CODE_GLOSS
    assert all(g.count('(') == 0 for g in CODE_GLOSS.values())
    assert second['value'] == '조정 없음' and '없는가' in second['question']



def test_spot_import_validates_and_writes(tmp_path, capsys):
    from kab import cli
    import argparse
    cells = [{'cell': 'C01', 'key': 'k1', 'field': 'gravity', 'value': 'x', 'item_id': 'i1'},
             {'cell': 'C02', 'key': 'k2', 'field': 'adj1', 'value': 'y', 'item_id': 'i2'}]
    (tmp_path / '확인_001_cells.json').write_text(json.dumps(cells, ensure_ascii=False), encoding='utf-8')
    good = tmp_path / 'r.json'
    good.write_text(json.dumps([{'key': 'k1', 'error_code': 'ok'}, {'key': 'k2', 'error_code': 'not_found'}]))
    cli.cmd_spot_import(argparse.Namespace(file=good, dir=tmp_path, round=1))
    rows = [json.loads(l) for l in (tmp_path / 'spot_results' / '확인_001.jsonl').read_text(encoding='utf-8').splitlines()]
    assert [r['error_code'] for r in rows] == ['ok', 'not_found'] and rows[0]['item_id'] == 'i1'
    for bad in ([{'key': 'zz', 'error_code': 'ok'}], [{'key': 'k1', 'error_code': 'answer_leak'}]):
        good.write_text(json.dumps(bad))
        with pytest.raises(SystemExit):
            cli.cmd_spot_import(argparse.Namespace(file=good, dir=tmp_path, round=1))


def test_spot_import_empty_timestamp_does_not_override(tmp_path):
    from kab import cli
    import argparse
    (tmp_path / '확인_001_cells.json').write_text(json.dumps(
        [{'cell': 'C01', 'key': 'k1', 'field': 'gravity', 'value': 'x', 'item_id': 'i1'}]), encoding='utf-8')
    f = tmp_path / 'r.json'
    f.write_text(json.dumps([{'key': 'k1', 'error_code': 'ok', 'reviewed_at': '2026-12-21T10:00:00Z'},
                             {'key': 'k1', 'error_code': 'extract_error'},
                             {'key': 'k1', 'error_code': 'not_found', 'reviewed_at': None}]))
    cli.cmd_spot_import(argparse.Namespace(file=f, dir=tmp_path, round=1))
    row = json.loads((tmp_path / 'spot_results' / '확인_001.jsonl').read_text(encoding='utf-8'))
    assert row['error_code'] == 'ok'


def test_spot_empty_excerpt_includes_body(tmp_path):
    from kab.review import spot_cells
    text = ('=== p.1 ===\n서론\n=== p.2 ===\n표\n1) 1차 조정\n- 2 -\n=== p.3 ===\n'
            '위 피심인들의 위반행위에는 1차 조정사유가 없으므로 산정기준과 같다.\n'
            '2) 2차 조정\n=== p.4 ===\n끝')
    sample, final = _spot_fixture(2)
    for f in final:
        f.value = [] if f.field == 'adj1' else f.value
    cells = spot_cells(sample, final, n=30, texts={f.decision_no: text for f in final})
    empty = [c for c in cells if c.value == []]
    assert empty
    class D(dict):
        def __missing__(self, no):
            return Decision(no, '', '', [], text)
    out = tmp_path / '확인_001.html'
    make_review_html(empty, D(), out, 'spot')
    data = json.loads(out.read_text(encoding='utf-8').split('const DATA = ', 1)[1].split(';\n', 1)[0])
    shown = ''.join(b['html'] for b in data['items'][0]['blocks'])
    assert '위 피심인들의 위반행위에는' in shown and '<span class="q">' in shown and '1) 1차 조정' in shown
    assert '끝' not in shown
    # a heading with nothing after it is skipped
    bare = '=== p.1 ===\n1) 1차 조정\n=== p.2 ===\n'
    assert not [c for c in spot_cells(sample, final, n=30, texts={f.decision_no: bare for f in final})
                if c.value == []]


def test_spot_respondent_variant():
    from kab.review import text_name_variant
    assert text_name_variant('주식회사 스쿨룩스', '피심인 스쿨룩스는') == '스쿨룩스'
    assert text_name_variant('스쿨룩스 주식회사', '피심인 스쿨룩스는') == '스쿨룩스'
    assert text_name_variant('가나다 주식회사', '가나다 주식회사') is None
    assert text_name_variant('전혀다른', '본문') is None


def test_spot_pack_and_label_audit_pack_leave_out_every_removed_decision(tmp_path, monkeypatch):
    # both drop lists (the finder's and the manual one): a removed decision must not reach the screens
    from kab import cli, grader, label_audit, release
    monkeypatch.setattr(release, 'has_private_lists', lambda *a, **k: True)   # as in the source repository
    monkeypatch.setattr(release, 'load_drop', lambda *a, **k: {'의결2099-001', '의결2099-002'})
    seen = []

    def sample(items, per_task, seed, drop):
        seen.append(set(drop))
        raise ValueError('멈춤')

    monkeypatch.setattr(label_audit, 'sample_items', sample)
    monkeypatch.setattr(cli, 'load_working_copy', lambda *a, **k: [])
    monkeypatch.setattr(grader, 'load_items', lambda *a, **k: [])
    for command in (['spot-pack', '--out', str(tmp_path)], ['label-audit-pack', '--out', str(tmp_path)]):
        with pytest.raises(SystemExit):
            cli.main(command)
    assert seen == [{'의결2099-001', '의결2099-002'}] * 2


def _fake_spot(monkeypatch):
    from types import SimpleNamespace
    from kab import cli, grader, items, label_audit, release, review
    cell = SimpleNamespace(key='k1', field='gravity', value='중대', decision_no='의결2099-001')
    monkeypatch.setattr(release, 'has_private_lists', lambda *a, **k: True)   # as in the source repository
    monkeypatch.setattr(release, 'load_drop', lambda *a, **k: set())
    monkeypatch.setattr(label_audit, 'sample_items', lambda *a, **k: [])
    monkeypatch.setattr(cli, 'load_working_copy', lambda *a, **k: [])
    monkeypatch.setattr(grader, 'load_items', lambda *a, **k: [])
    monkeypatch.setattr(items, 'load_db', lambda *a, **k: ({}, None))
    monkeypatch.setattr(review, 'spot_cells', lambda *a, **k: [cell])
    monkeypatch.setattr(review, 'spot_item_ids', lambda *a, **k: {'k1': 'T3L1-1'})
    monkeypatch.setattr(release, 'load_mask_names', lambda *a, **k: {'의결2099-001': ['홍길동']})
    monkeypatch.setattr(review, 'make_review_html',
                        lambda cells, decs, out, mode, mask_names=(): Path(out).write_text(f'새 화면 {list(mask_names)}'))


def test_spot_pack_writes_the_round_it_is_given_and_keeps_earlier_rounds(tmp_path, monkeypatch):
    from kab import cli
    _fake_spot(monkeypatch)
    for name in ('확인_001.html', '확인_001_cells.json'):
        (tmp_path / name).write_text('지난 화면', encoding='utf-8')
    assert cli.main(['spot-pack', '--out', str(tmp_path), '--round', '2']) == 0
    assert (tmp_path / '확인_002.html').read_text(encoding='utf-8') == "새 화면 ['홍길동']"   # masked as released
    assert json.loads((tmp_path / '확인_002_cells.json').read_text(encoding='utf-8'))[0]['item_id'] == 'T3L1-1'
    assert all((tmp_path / n).read_text(encoding='utf-8') == '지난 화면' for n in ('확인_001.html', '확인_001_cells.json'))
    with pytest.raises(SystemExit):                       # an existing round is rewritten only when asked
        cli.main(['spot-pack', '--out', str(tmp_path), '--round', '1'])
    assert cli.main(['spot-pack', '--out', str(tmp_path), '--round', '2', '--replace']) == 0
    (tmp_path / 'spot_results').mkdir()
    (tmp_path / 'spot_results' / '확인_002.jsonl').write_text('', encoding='utf-8')
    with pytest.raises(SystemExit):                       # never a round whose answers were imported
        cli.main(['spot-pack', '--out', str(tmp_path), '--round', '2', '--replace'])


def test_spot_import_reads_the_round_it_is_given(tmp_path):
    from kab import cli
    (tmp_path / '확인_002_cells.json').write_text(json.dumps(
        [{'cell': 'C01', 'key': 'k1', 'field': 'gravity', 'value': 'x', 'item_id': 'i1'}]), encoding='utf-8')
    f = tmp_path / '확인_002_결과.json'
    f.write_text(json.dumps([{'key': 'k1', 'error_code': 'ok'}]), encoding='utf-8')
    assert cli.main(['spot-import', '--file', str(f), '--dir', str(tmp_path), '--round', '2']) == 0
    assert json.loads((tmp_path / 'spot_results' / '확인_002.jsonl').read_text(encoding='utf-8'))['item_id'] == 'i1'


def test_review_html_masks_the_names_it_is_given(tmp_path):
    # the spot screen shows the names the release masks as the release shows them, across a line break too
    out = tmp_path / "spot.html"
    items = [FinalField('의결2017-000', '회사', 'final_amount_krw', 312000000, 'auto', '광현레미콘이 있다.')]
    make_review_html(items, fake_decisions(), out, mode="audit", mask_names=['미콘이'])
    html = out.read_text(encoding="utf-8")
    data = json.loads(html.split('const DATA = ')[1].split(';\nconst $')[0])
    page = data['items'][0]['blocks'][0]['html']
    assert '<span class="q">광현레○\n○○ 있다.</span>' in page
    assert '미\n콘이' not in json.dumps(data, ensure_ascii=False).replace('\\n', '\n')
