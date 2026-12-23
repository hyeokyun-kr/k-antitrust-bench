import json
from dataclasses import asdict
from pathlib import Path

import pytest

from kab import cli, eval_report, grader, items as items_mod
from kab.items import Item
from kab.score_preds import score_file

REPO = Path(__file__).resolve().parents[1]
GOOD = {'articles': ['40-1-8']}


def t1(n, decision='의결2099-001', split='dev', answer=GOOD):
    return Item(f'T1-2099-{n:03d}-r01', 'T1', decision, '2099-01-01', 'X', {}, answer, {'split': split})


def t3(n, grade='중대', rate=5.0, task='T3L1'):
    return Item(f'{task}-2099-{n:03d}-r01', task, f'의결2099-{n:03d}', '2099-01-01', 'X', {},
                {'gravity': grade, 'base_rate_pct': rate}, {'split': 'dev'})


def write(path, rows):
    path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
    return path


def as_map(*items):
    return {item.item_id: item for item in items}


SPLIT = {'units': []}


def test_raw_with_prose_scores_like_eval(tmp_path):
    item = t1(1)
    raw = '분석 결과입니다.\n```json\n' + json.dumps(GOOD) + '\n```\n{참고}'
    result = score_file(write(tmp_path / 'p.jsonl', [dict(item_id=item.item_id, variant='A', raw=raw)]),
                        as_map(item), SPLIT)
    row = result['tasks']['T1']
    assert grader.score(item, raw).correct
    assert (row['accuracy'], row['answered'], row['parse_fail']) == (1.0, 1, 0)


def test_missing_items_count_wrong(tmp_path):
    items = [t1(n, decision=f'의결2099-{n:03d}') for n in range(10)]
    preds = write(tmp_path / 'p.jsonl', [dict(item_id=i.item_id, variant='A', raw=json.dumps(GOOD))
                                         for i in items[:3]])
    row = score_file(preds, as_map(*items), SPLIT)['tasks']['T1']
    assert row['accuracy'] == pytest.approx(0.3)
    assert (row['answered'], row['items']) == (3, 10)


def test_duplicates_and_unknown_reported(tmp_path):
    item = t1(1)
    good = dict(item_id=item.item_id, variant='A', raw=json.dumps(GOOD))
    bad = dict(good, raw=json.dumps({'articles': ['40-1-1']}))
    result = score_file(write(tmp_path / 'p.jsonl', [good, bad, dict(good, item_id='T1-2099-777-r01')]),
                        as_map(item), SPLIT)
    assert result['duplicates'] == [f'{item.item_id}/A']
    assert result['unknown_ids'] == ['T1-2099-777-r01']
    assert result['tasks']['T1']['accuracy'] == 1.0          # the first line counts


def test_test_split_ids_rejected(tmp_path):
    dev, test = t1(1), t1(2, decision='의결2099-002', split='test')
    split = {'units': [], 'split': {'의결2099-001': 'dev', '의결2099-002': 'test', '의결2099-003': 'test'}}
    raw = json.dumps(GOOD)
    rows = [dict(item_id=dev.item_id, variant='A', raw=raw), dict(item_id=test.item_id, variant='A', raw=raw),
            dict(item_id='T1-2099-003-r01', variant='A', raw=raw)]     # test item not in the item folder
    result = score_file(write(tmp_path / 'p.jsonl', rows), as_map(dev, test), split)
    assert result['test_ids'] == [test.item_id, 'T1-2099-003-r01']
    assert result['unknown_ids'] == []
    assert result['tasks']['T1']['items'] == 1 and result['tasks']['T1']['answered'] == 1


def test_answer_dict_form(tmp_path):
    item = t1(1)
    result = score_file(write(tmp_path / 'p.jsonl', [dict(item_id=item.item_id, variant='A', answer=GOOD)]),
                        as_map(item), SPLIT)
    assert result['tasks']['T1']['accuracy'] == 1.0


def test_bad_line_names_line_number(tmp_path):
    path = tmp_path / 'p.jsonl'
    path.write_text('{"item_id": "a", "variant": "A", "raw": ""}\nnot json\n', encoding='utf-8')
    with pytest.raises(ValueError, match='2번째 줄'):
        score_file(path, as_map(t1(1)), SPLIT)


def test_parse_fail_and_baseline(tmp_path):
    items = [t3(1), t3(2), t3(3, grade='매우중대', rate=7.0)]
    rows = [dict(item_id=items[0].item_id, variant='A', raw='답 없음')]
    result = score_file(write(tmp_path / 'p.jsonl', rows), as_map(*items), SPLIT)
    assert result['tasks']['T3L1']['parse_fail'] == 1
    assert result['baselines']['T3L1'] == dict(grade='중대', rate=5.0, accuracy=pytest.approx(2 / 3))


def test_cli_json_and_table(tmp_path, capsys, monkeypatch):
    item = t1(1)
    monkeypatch.setattr(items_mod, 'load_split', lambda: SPLIT)
    monkeypatch.setattr(grader, 'load_items', lambda d, **k: [item])
    preds = write(tmp_path / 'p.jsonl', [dict(item_id=item.item_id, variant='A', raw=json.dumps(GOOD))])
    cli.main(['score', '--preds', str(preds), '--json'])
    assert json.loads(capsys.readouterr().out)['tasks']['T1']['accuracy'] == 1.0
    cli.main(['score', '--preds', str(preds)])
    assert 'T1' in capsys.readouterr().out


def test_score_file_matches_eval_report(tmp_path):
    """Per-task accuracy of score_file equals eval_report.summarize for the same responses (two variants,
    wrong, parse-fail and old-law-number answers)."""
    items = [t1(n, decision=f'의결2099-{n:03d}') for n in range(1, 5)]
    items += [t3(n, task='T3L1') for n in range(5, 9)] + [t3(n, task='T3L2') for n in range(9, 11)]
    answers = {
        items[0].item_id: {'A': json.dumps(GOOD), 'B': json.dumps({'articles': ['19-1-8']})},   # mapped
        items[1].item_id: {'A': json.dumps({'articles': ['40-1-1']}), 'B': json.dumps(GOOD)},
        items[2].item_id: {'A': 'no json', 'B': json.dumps(GOOD)},
        items[3].item_id: {'A': json.dumps({'articles': 'x'}), 'B': json.dumps(GOOD)},
        items[4].item_id: {'A': json.dumps({'gravity': '중대', 'base_rate_pct': 5}),
                           'B': json.dumps({'gravity': '중대성약함', 'base_rate_pct': 1})},
        items[5].item_id: {'A': json.dumps({'gravity': '중대', 'base_rate_pct': 5}), 'B': 'x'},
        items[6].item_id: {'A': json.dumps({'gravity': '중대', 'base_rate_pct': 5}),
                           'B': json.dumps({'gravity': '중대', 'base_rate_pct': 5})},
        items[7].item_id: {'A': json.dumps({'gravity': '중대', 'base_rate_pct': 5}),
                           'B': json.dumps({'gravity': '중대', 'base_rate_pct': 5})},
        items[8].item_id: {'A': json.dumps({'gravity': '중대', 'base_rate_pct': 5}),
                           'B': json.dumps({'gravity': '매우중대', 'base_rate_pct': 5})},
        items[9].item_id: {'A': json.dumps({'gravity': '중대', 'base_rate_pct': 5}),
                           'B': json.dumps({'gravity': '중대', 'base_rate_pct': 5})},
    }
    by_id = as_map(*items)
    lines, rows = [], []
    for item_id, variants in answers.items():
        for variant, raw in variants.items():
            lines.append(dict(item_id=item_id, variant=variant, raw=raw))
            item = by_id[item_id]
            rows.append(dict(model_id='m', task=item.task, mode='closed', variant=variant, item_id=item_id,
                             decision_no=item.decision_no, split='dev', stop_reason='end_turn',
                             score=asdict(grader.score(item, raw))))
    split = {'units': [], 'split': {item.decision_no: 'dev' for item in items}}
    result = score_file(write(tmp_path / 'p.jsonl', lines), by_id, split)
    summary = {row['task']: row for row in eval_report.summarize(rows, split_file=split)}
    assert set(summary) == set(result['tasks'])
    for task, row in result['tasks'].items():
        assert row['accuracy'] == pytest.approx(summary[task]['acc'])
        assert row['cluster_se'] == pytest.approx(summary[task]['se'])
        assert (row['parse_fail'], row['format_error']) == (summary[task]['parse_fail'], summary[task]['format_error'])


ITEMS_DIR = items_mod.ITEMS_DIR
needs_items = pytest.mark.skipif(not (ITEMS_DIR / 'T1.jsonl').exists(), reason='development items are absent')


@needs_items
def test_example_file_scores():
    items = {item.item_id: item for item in grader.load_items(ITEMS_DIR)}
    result = score_file(REPO / 'examples' / 'preds_example.jsonl', items, items_mod.load_split())
    assert sum(row['parse_fail'] for row in result['tasks'].values()) == 0
    assert sum(row['answered'] for row in result['tasks'].values()) == 10
    assert sum(row['answered'] > 0 for row in result['tasks'].values()) >= 3
    assert not result['unknown_ids'] and not result['test_ids'] and not result['duplicates']


@needs_items
def test_score_file_matches_saved_run(tmp_path):
    """On a saved baseline run, the per-task number of correct items equals eval_report's."""
    runs = sorted((REPO / 'data' / 'runs').glob('claude-opus-5-5-closed-*/results.jsonl'))
    # a run on the base items (not a derived set); the public tree keeps it without the removed decisions
    runs = [path for path in runs if json.loads((path.parent / 'manifest.json').read_text(encoding='utf-8'))
            .get('item_set', 'v0') == 'v0']
    if not runs:
        pytest.skip('saved run is absent')
    items = {item.item_id: item for item in grader.load_items(ITEMS_DIR)}
    split = items_mod.load_split()
    lines, rows = [], []
    for line in runs[0].read_text(encoding='utf-8').splitlines():
        saved = json.loads(line)
        item = items.get(saved['item_id'])
        if item is None or item.meta.get('split') != 'dev' or not saved.get('raw'):
            continue
        lines.append(dict(item_id=saved['item_id'], variant=saved['variant'], raw=saved['raw']))
        rows.append(dict(saved, score=asdict(grader.score(item, saved['raw'])), error=None, grade_error=None,
                         stop_reason='end_turn'))
    result = score_file(write(tmp_path / 'p.jsonl', lines), items, split)
    summary = {row['task']: row for row in eval_report.summarize(rows, split_file=split)}
    for task, row in summary.items():
        assert result['tasks'][task]['correct'] == pytest.approx(row['acc'] * row['n_items'])


def test_release_layout(tmp_path):
    """Public folder holds dev items only; the split file also names a test and a dropped decision."""
    dev = [t1(1), t1(2, decision='의결2099-002')]
    split = {'units': [], 'split': {'의결2099-001': 'dev', '의결2099-002': 'dev', '의결2099-003': 'test'}}
    raw = json.dumps(GOOD)
    rows = [dict(item_id=dev[0].item_id, variant='A', raw=raw),
            dict(item_id='T1-2099-003-r01', variant='A', raw=raw),     # test decision
            dict(item_id='T1-2099-004-r01', variant='A', raw=raw)]     # dropped decision (not in split)
    result = score_file(write(tmp_path / 'p.jsonl', rows), as_map(*dev), split)
    assert result['test_ids'] == ['T1-2099-003-r01']
    assert result['unknown_ids'] == ['T1-2099-004-r01']
    assert (result['tasks']['T1']['answered'], result['tasks']['T1']['items']) == (1, 2)
    assert result['tasks']['T1']['accuracy'] == 0.5


def test_bom_file(tmp_path):
    item = t1(1)
    path = tmp_path / 'p.jsonl'
    path.write_text(json.dumps(dict(item_id=item.item_id, variant='A', raw=json.dumps(GOOD))) + '\n',
                    encoding='utf-8-sig')
    assert path.read_bytes().startswith(b'\xef\xbb\xbf')
    assert score_file(path, as_map(item), SPLIT)['tasks']['T1']['accuracy'] == 1.0


def test_nothing_graded_exits(tmp_path, monkeypatch):
    item = t1(1)
    monkeypatch.setattr(items_mod, 'load_split', lambda: SPLIT)
    monkeypatch.setattr(grader, 'load_items', lambda d, **k: [item])
    for rows in ([], [dict(item_id='T1-2099-777-r01', variant='A', raw='{}')]):
        with pytest.raises(SystemExit, match='채점한 줄이 없음'):
            cli.main(['score', '--preds', str(write(tmp_path / 'p.jsonl', rows))])


def test_common_counts_only_the_common_items_and_wording_a(tmp_path):
    """--common: the denominator is the given item ids of each task, and only wording A answers count."""
    items = [t1(n, decision=f'의결2099-{n:03d}') for n in range(1, 5)]
    items += [t3(5), t3(6, grade='매우중대', rate=7.0), t3(7)]       # the guess (중대 5%) comes from every dev item
    rows = [dict(item_id=items[0].item_id, variant='A', raw=json.dumps(GOOD)),
            dict(item_id=items[1].item_id, variant='B', raw=json.dumps(GOOD)),      # not wording A: left out
            dict(item_id=items[2].item_id, variant='A', raw=json.dumps(GOOD)),      # not a common item
            dict(item_id=items[4].item_id, variant='A', raw=json.dumps({'gravity': '중대', 'base_rate_pct': 5}))]
    common = {'T1': {items[0].item_id, items[1].item_id}, 'T3L1': {items[4].item_id, items[5].item_id}}
    result = score_file(write(tmp_path / 'p.jsonl', rows), as_map(*items), SPLIT, common=common)
    assert (result['tasks']['T1']['answered'], result['tasks']['T1']['items']) == (1, 2)
    assert result['tasks']['T1']['accuracy'] == 0.5 and set(result['tasks']) == {'T1', 'T3L1'}
    assert result['other_variants'] == 1 and result['denominator'] == 'common'
    assert result['baselines']['T3L1'] == dict(grade='중대', rate=5.0, accuracy=0.5)


def test_common_items_are_the_items_every_model_of_the_mode_answered(tmp_path, monkeypatch):
    from test_eval_report import _item_for, _run_folder, fake_rows

    rows = fake_rows(correct=2, wrong=2)
    monkeypatch.setattr(eval_report, 'load_split', lambda: {'units': []})
    monkeypatch.setattr(eval_report.eval_run.grader, 'iter_items', lambda **kw: map(_item_for, rows))
    full = _run_folder(tmp_path, 'a', rows, date='2026-11-25T00:00:00+00:00', git_commit='abcdef12')
    part = _run_folder(tmp_path, 'b', [dict(row, model_id='model-b') for row in rows[1:3]], model_id='model-b',
                       date='2026-11-25T00:00:00+00:00', git_commit='abcdef12')
    assert eval_report.common_items([full, part], 'closed') == {'T2': {rows[1]['item_id'], rows[2]['item_id']}}
    assert eval_report.common_items([full, part], 'open') == {}


def test_cli_score_common_states_its_denominator(tmp_path, capsys, monkeypatch):
    item, other = t1(1), t1(2, decision='의결2099-002')
    monkeypatch.setattr(items_mod, 'load_split', lambda: SPLIT)
    monkeypatch.setattr(grader, 'load_items', lambda d, **k: [item, other])
    seen = []
    monkeypatch.setattr(eval_report, 'common_items', lambda run_dirs, mode: seen.append(mode) or {'T1': {item.item_id}})
    preds = write(tmp_path / 'p.jsonl', [dict(item_id=item.item_id, variant='A', raw=json.dumps(GOOD))])
    cli.main(['score', '--preds', str(preds), '--common'])
    out = capsys.readouterr().out
    assert seen == ['closed'] and '1/1' in out and '모든 기준 모델이 답한 공통 문항(닫힌책, A판)' in out
    cli.main(['score', '--preds', str(preds), '--common', 'open', '--json'])
    assert seen == ['closed', 'open'] and json.loads(capsys.readouterr().out)['denominator'] == 'common'


def test_cli_eval_prompt_all_writes_every_published_dev_item(tmp_path, monkeypatch):
    from kab import eval_run, refs
    from test_eval_prompts import fixture_item

    def item(n, **meta):
        base = fixture_item('T1')
        return Item(f'T1-2099-{n:03d}-r01', 'T1', f'의결2099-{n:03d}', base.decision_date, base.respondent,
                    base.input, base.answer, {'split': 'dev', **meta})

    folder = tmp_path / 'items'
    folder.mkdir()
    rows = [item(1), item(2, long=True), item(3, split='test'), item(4, excluded_by_review=True)]
    write(folder / 'T1.jsonl', [asdict(row) for row in rows])
    monkeypatch.setattr(items_mod, 'ITEMS_DIR', folder)
    monkeypatch.setattr(refs, 'refs_for', lambda it: '참고 법령 발췌')
    out = tmp_path / 'prompts.jsonl'
    assert cli.main(['eval-prompt', '--task', 'T1', '--all', '--out', str(out)]) == 0
    lines = [json.loads(line) for line in out.read_text(encoding='utf-8').splitlines()]
    assert [(line['item_id'], line['variant'], line['mode'], line['long']) for line in lines] == [
        ('T1-2099-001-r01', 'A', 'closed', False), ('T1-2099-002-r01', 'A', 'closed', True)]
    prompt = eval_run.eval_tasks.prompt(rows[0], 'A', 'closed')
    assert lines[0]['system'] == prompt.system and prompt.question in lines[0]['user']
    assert lines[0]['prompt_sha256'] == eval_run._fingerprints('', prompt)['prompt_sha256']
    assert cli.main(['eval-prompt', '--task', 'T1', '--all', '--mode', 'open', '--out', str(out)]) == 0
    first = json.loads(out.read_text(encoding='utf-8').splitlines()[0])
    assert first['mode'] == 'open' and '참고 법령 발췌' in first['system'] + first['user']
    with pytest.raises(SystemExit, match='--out'):
        cli.main(['eval-prompt', '--task', 'T1', '--all'])


def test_cli_score_common_names_the_skipped_other_wordings(tmp_path, monkeypatch):
    item = t1(1)
    monkeypatch.setattr(items_mod, 'load_split', lambda: SPLIT)
    monkeypatch.setattr(grader, 'load_items', lambda d, **k: [item])
    monkeypatch.setattr(eval_report, 'common_items', lambda run_dirs, mode: {'T1': {item.item_id}})
    preds = write(tmp_path / 'p.jsonl', [dict(item_id=item.item_id, variant=v, raw=json.dumps(GOOD)) for v in 'BC'])
    with pytest.raises(SystemExit, match='A판이 아닌 줄 2개'):
        cli.main(['score', '--preds', str(preds), '--common'])


def test_cli_eval_prompt_show_honours_the_mode(tmp_path, monkeypatch, capsys):
    from kab import refs
    from test_eval_prompts import fixture_item

    base = fixture_item('T1')
    row = Item('T1-2099-001-r01', 'T1', '의결2099-001', base.decision_date, base.respondent, base.input, base.answer,
               {'split': 'dev'})
    folder = tmp_path / 'items'
    folder.mkdir()
    write(folder / 'T1.jsonl', [asdict(row)])
    monkeypatch.setattr(items_mod, 'ITEMS_DIR', folder)
    monkeypatch.setattr(refs, 'refs_for', lambda it: '참고 법령 발췌')
    cli.main(['eval-prompt', '--task', 'T1', '--show'])
    assert '참고 법령 발췌' not in capsys.readouterr().out
    cli.main(['eval-prompt', '--task', 'T1', '--show', '--mode', 'open'])
    assert '참고 법령 발췌' in capsys.readouterr().out


def test_cli_score_common_names_the_lines_outside_the_common_items(tmp_path, monkeypatch, capsys):
    item, other = t1(1), t1(2, decision='의결2099-002')
    monkeypatch.setattr(items_mod, 'load_split', lambda: SPLIT)
    monkeypatch.setattr(grader, 'load_items', lambda d, **k: [item, other])
    monkeypatch.setattr(eval_report, 'common_items', lambda run_dirs, mode: {'T1': {item.item_id}})
    preds = write(tmp_path / 'p.jsonl', [dict(item_id=other.item_id, variant='A', raw=json.dumps(GOOD))])
    with pytest.raises(SystemExit, match='공통 문항 밖 줄 1개'):
        cli.main(['score', '--preds', str(preds), '--common'])
    both = write(tmp_path / 'q.jsonl', [dict(item_id=i.item_id, variant='A', raw=json.dumps(GOOD)) for i in (item, other)])
    cli.main(['score', '--preds', str(both), '--common'])
    assert '공통 문항 밖 줄 1개는 채점하지 않음' in capsys.readouterr().out
    assert score_file(both, as_map(item, other), SPLIT, common={'T1': {item.item_id}})['outside_common'] == 1


def test_unknown_wordings_and_malformed_lines_are_reported_not_graded(tmp_path, capsys, monkeypatch):
    item = t1(1)
    good = dict(item_id=item.item_id, variant='A', raw=json.dumps(GOOD))
    rows = [dict(good, variant='Z'), dict(good, variant='a'), dict(good, raw={'articles': ['40-1-8']}),
            dict(item_id=item.item_id, variant='B', answer=json.dumps(GOOD)), dict(good, raw=None)]
    result = score_file(write(tmp_path / 'p.jsonl', rows), as_map(item), SPLIT)
    assert result['invalid_variants'] == 2 and result['malformed'] == 3
    assert result['tasks']['T1']['answered'] == 0 and result['tasks']['T1']['parse_fail'] == 0
    rows.append(good)
    result = score_file(write(tmp_path / 'p.jsonl', rows), as_map(item), SPLIT)
    assert result['tasks']['T1']['accuracy'] == 1.0
    from kab.score_preds import format_table
    text = format_table(result)
    assert '알 수 없는 variant 2줄' in text and '형식이 틀린 줄 3개' in text
