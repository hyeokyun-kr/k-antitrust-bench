import json
import os
import re
import shutil
import unicodedata
from dataclasses import asdict, astuple, replace
from pathlib import Path

import pytest

from kab import eval_prompts, eval_run, release, testlock
from kab.items import Item

A, B, C = '의결2099-001', '의결2099-002', '의결2099-003'      # development kept, development removed, test
RUN = 'model-closed-0000aaaa'
FACTS_A = ('피심인 가상전기는 한빛시가 발주한 가로등 교체공사 입찰에서 다른 사업자들과 모여 낙찰 예정자와 '
           '들러리를 미리 정하고 투찰 가격을 서로 알려 주었다.')
FACTS_B = '피심인 가상설비는 같은 입찰에서 들러리로 참여하기로 하고 낙찰 예정자가 알려 준 가격으로 투찰하였다.'
FACTS_C = ('피심인 새벽건설은 달빛군 상수도관 부설공사 세 건의 입찰을 앞두고 경쟁사 영업 담당자와 여러 차례 '
           '전화로 연락하여 각 건의 낙찰 순번을 나누고 그 순번대로 투찰하였으며 탈락한 회사에 대가를 주기로 하였다.')
TEST_AMOUNT = 1_234_567_891
TEST_DATE = '2098-03-17'
RULES_NAME = '고시_판목록.json'


def _item(task, no, split, facts, answer, **meta):
    year, number = no[2:].split('-')
    inputs = {'decision_date': '2099-05-01', 'respondent': '가상회사'}
    if task.startswith('T5'):
        inputs.update(rules_version='제2099-1호', law_regime='new40', related_sales_krw=98_765_432_109)
    else:
        inputs['facts'] = facts
    return Item(f'{task}-{year}-{number}-r01', task, no, '2099-05-01', '가상회사', inputs, answer,
                {'split': split, **meta})


def _jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows), encoding='utf-8')


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8')


def _test_items():
    return [_item('T1', C, 'test', FACTS_C, {'articles': ['40-1-8']}),
            _item('T2', C, 'test', FACTS_C, {'start': TEST_DATE, 'start_basis': '합의일', 'end': '2098-09-28',
                                             'end_basis': '합의파기일'}),
            _item('T5orig', C, 'test', '', {'base': TEST_AMOUNT, 'after_adj1': TEST_AMOUNT,
                                           'after_adj2': 987_654_321, 'final': 900_000_000})]


def _row(item, variant='A', raw='{"articles": ["40-1-8"]}', **extra):
    return dict(item_id=item.item_id, decision_no=item.decision_no, task=item.task, split=item.meta['split'],
                variant=variant, mode='closed', model_id='model', served_model='model-1', raw=raw, parsed=None,
                error=None, stop_reason='end_turn', input_sha256='0' * 64, prompt_sha256='1' * 64,
                score={'correct': True}, grade_error=None, cost_usd=0.01, cost_basis='usage', usage={'input_tokens': 5},
                reasoning_tokens=None, latency_s=1.0, retries=0, billable_retries=0, **extra)


@pytest.fixture
def src(tmp_path):
    """A small source repository: one kept development decision, one removed, one test decision."""
    root = tmp_path / 'src'
    _write(root / 'kab' / '__init__.py', '')
    (root / 'kab' / '__pycache__').mkdir()
    (root / 'kab' / '__pycache__' / 'x.cpython-311.pyc').write_bytes(b'\0')
    _write(root / 'tests' / 'test_dummy.py', 'def test_dummy():\n    assert True\n')
    _write(root / 'pytest.ini', '[pytest]\npythonpath = . tests\n')
    _write(root / 'examples' / 'preds_example.jsonl', '{"item_id": "T1-2099-001-r01", "variant": "A", "raw": "{}"}\n')
    tool_folder = '.' + 'superpowers/'             # built here so this file does not hold the string itself
    _write(root / '.gitignore', f'# 만들어지는 자료\n__pycache__/\n{tool_folder}\ndata/work/\ndata/items/\ndata/runs/\n'
                                'data/release/\n')
    for name in release.DOCS:
        _write(root / 'docs' / name, f'# {name}\n')
    _write(root / 'docs' / 'plans' / 'internal.md', '# 내부 계획\n')
    for name in release.RUN_LISTS:
        _write(root / 'docs' / name, json.dumps([RUN]))
    _write(root / 'data' / 'splits' / 'v0.json', json.dumps({'split': {A: 'dev', B: 'dev', C: 'test'}}))

    a = _item('T1', A, 'dev', FACTS_A, {'articles': ['40-1-8']})
    b = _item('T1', B, 'dev', FACTS_B, {'articles': ['40-1-8']})
    t1, t2, t5 = _test_items()
    items = root / 'data' / 'items' / 'v0'
    _jsonl(items / 'T1.jsonl', [asdict(a), asdict(b), asdict(t1)])
    _jsonl(items / 'T2.jsonl', [asdict(t2)])
    _jsonl(items / 'T5orig.jsonl', [asdict(t5)])
    _write(items / 'manifest.json', json.dumps({'tasks': {}, 'masked_names': {C: 1}}))
    derived = root / 'data' / 'items' / 'v0_derived'
    for set_name in ('rerun', 'names'):
        rows = [dict(asdict(x), item_id=f'{x.item_id}~{set_name}', meta=dict(x.meta, base_item_id=x.item_id,
                                                                             item_set=set_name)) for x in (a, b)]
        _jsonl(derived / set_name / 'T1.jsonl', rows)
        _write(derived / set_name / 'manifest.json', json.dumps(
            {'created_at': '2099-01-01T00:00:00+00:00', 'base_items_manifest_sha256': 'f' * 64,
             'stats': {'made': {'T1': 2}}, 'items_by_task': {'T1': 2}}))

    rules = root / 'data' / 'rules'
    _write(rules / 'T4_복수정답.json', json.dumps({'설명': '지정', 'entries': [
        {'decision_no': A, 'respondents': ['가상회사'], 'step': 'adj2', 'codes': ['비주도', '부당이득미미']},
        {'decision_no': B, 'respondents': ['가상회사'], 'step': 'adj2', 'codes': ['비주도', '부당이득미미']}]},
        ensure_ascii=False, indent=1))
    _write(rules / unicodedata.normalize('NFD', RULES_NAME), json.dumps([{'id': '제2099-1호'}], ensure_ascii=False))
    _write(rules / 'T4_복수정답_시험.json', json.dumps({'entries': [{'decision_no': C}]}, ensure_ascii=False))
    _write(root / 'data' / 'codebook' / 'codebook_v1.json', json.dumps({'codes': ['비주도']}, ensure_ascii=False))
    _write(root / 'data' / 'release' / 'drop_decisions.json', json.dumps({'decisions': [B]}))
    for rel in release.RELEASE_FILES:
        _write(root / rel, f'# {Path(rel).name}\n')

    run = root / 'data' / 'runs' / RUN
    _write(run / 'manifest.json', json.dumps({
        'run_id': RUN, 'model_id': 'model', 'mode': 'closed', 'split': 'dev', 'tasks': ['T1'], 'variants': ['A'],
        'per_task': None, 'seed': 1, 'effort': None, 'max_tokens': 100, 'template_hash': '2' * 64,
        'git_commit': 'abc1234', 'date': '2099-01-01T00:00:00+00:00', 'actual_cost_usd': 0.03,
        'completed_calls': 4, 'exclude_long': True, 'budget_usd': 5.0, 'git_commits': [{'commit': 'abc1234'}],
        'item_set': 'v0'}))
    _jsonl(run / 'results.jsonl', [_row(b), _row(a, raw='{}', budget_cost_usd=0.01, http_status=500),
                                   _row(a, budget_cost_usd=0.01), _row(t1)])
    _jsonl(run / 'rescored.jsonl', [
        dict(item_id=a.item_id, variant='A', mode='closed', task='T1', source_row=3, score={'correct': False},
             grade_error=None),
        dict(item_id=b.item_id, variant='A', mode='closed', task='T1', source_row=1, score={'correct': False},
             grade_error=None)])
    (run / '.lock').write_text('')
    _git_tracked(root)
    return root


def _git_tracked(root):
    """Make `root` a git work tree that tracks its files (the .gitignore applies): export ships what git tracks."""
    import subprocess
    subprocess.run(['git', 'init', '-q'], cwd=root, check=True)
    subprocess.run(['git', 'add', '-A'], cwd=root, check=True)


TRACKED = ['data/codebook/codebook_v1.json', 'data/rules/T4_복수정답.json', f'data/rules/{RULES_NAME}']


@pytest.fixture
def tree(src, tmp_path):
    out = tmp_path / 'release'
    release.export(out, drop={B}, run_ids=[RUN], src=src, tracked=TRACKED)
    return out


def _lines(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def _check(tree, **kwargs):
    return release.check_tree(tree, _test_items(), **{'drop': {B}, 'secrets': {}, **kwargs})


def test_export_drops_named_and_test(tree):
    assert [row['item_id'] for row in _lines(tree / 'data' / 'items' / 'v0' / 'T1.jsonl')] == ['T1-2099-001-r01']
    assert not (tree / 'data' / 'items' / 'v0' / 'T2.jsonl').exists()
    assert not (tree / 'data' / 'items' / 'v0' / 'T5orig.jsonl').exists()
    manifest = json.loads((tree / 'data' / 'items' / 'v0' / 'manifest.json').read_text(encoding='utf-8'))
    assert manifest['tasks'] == {'T1': {'items': 1, 'decisions': 1}} and manifest['canary'] == release.CANARY
    assert C not in json.dumps(manifest, ensure_ascii=False)
    rerun = tree / 'data' / 'items' / 'v0_derived' / 'rerun'
    assert [row['item_id'] for row in _lines(rerun / 'T1.jsonl')] == ['T1-2099-001-r01~rerun']
    assert json.loads((rerun / 'manifest.json').read_text(encoding='utf-8'))['items_by_task'] == {'T1': 1}
    assert not (tree / 'data' / 'items' / 'v0_derived' / 'names').exists()
    rows = _lines(tree / 'data' / 'runs' / RUN / 'results.jsonl')
    assert {row['decision_no'] for row in rows} == {A}
    entries = json.loads((tree / 'data' / 'rules' / 'T4_복수정답.json').read_text(encoding='utf-8'))['entries']
    assert [entry['decision_no'] for entry in entries] == [A]
    assert not (tree / 'data' / 'rules' / 'T4_복수정답_시험.json').exists()
    assert not (tree / 'data' / 'release').exists() and not (tree / 'docs' / 'plans').exists()
    lock = json.loads((tree / 'data' / 'test' / 'lock.json').read_text(encoding='utf-8'))
    assert set(lock) == {'sha256', 'count', 'made_at'}
    assert lock['sha256'] == testlock.make_lock(_test_items())['sha256'] and lock['count'] == 3
    assert (tree / 'kab' / '__init__.py').is_file() and not (tree / 'kab' / '__pycache__').exists()
    assert (tree / 'tests' / 'test_dummy.py').is_file() and (tree / 'examples' / 'preds_example.jsonl').is_file()
    assert sorted(path.name for path in (tree / 'docs').iterdir()) == sorted([*release.DOCS, *release.RUN_LISTS,
                                                                             'data_card.md'])
    ignored = (tree / '.gitignore').read_text(encoding='utf-8').splitlines()
    assert 'data/work/' in ignored and 'data/items/' not in ignored and 'data/runs/' not in ignored
    assert 'Copyright (c) 2026 Hyeok Yun' in (tree / 'LICENSE').read_text(encoding='utf-8')
    assert 'creativecommons.org/licenses/by/4.0' in (tree / 'LICENSE-DATA').read_text(encoding='utf-8')


def test_export_whitelists_run_keys(tree):
    folder = tree / 'data' / 'runs' / RUN
    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    assert set(manifest) <= set(release.MANIFEST_KEYS)
    assert manifest['run_id'] == RUN and manifest['template_hash'] == '2' * 64 and manifest['item_set'] == 'v0'
    assert 'budget_usd' not in manifest and 'git_commits' not in manifest
    rows = _lines(folder / 'results.jsonl')
    assert all(set(row) <= set(release.RESULT_KEYS) for row in rows)
    assert all('raw' in row and 'budget_cost_usd' not in row and 'http_status' not in row for row in rows)
    assert all(set(row) <= set(release.RESCORED_KEYS) for row in _lines(folder / 'rescored.jsonl'))
    assert sorted(path.name for path in folder.iterdir()) == ['manifest.json', 'rescored.jsonl', 'results.jsonl']


def test_export_renumbers_rescored_rows(tree):
    folder = tree / 'data' / 'runs' / RUN
    assert [row['raw'] for row in _lines(folder / 'results.jsonl')] == ['{}', '{"articles": ["40-1-8"]}']
    assert [row['source_row'] for row in _lines(folder / 'rescored.jsonl')] == [2]
    # the saved rescore still lands on the latest attempt, as eval_run reads it
    latest = eval_run._with_rescores(folder, eval_run._read_latest(folder))
    assert [row['score'] for row in latest] == [{'correct': False}]


def test_export_names_are_nfc(src, tree):
    assert any(unicodedata.is_normalized('NFD', name) and not unicodedata.is_normalized('NFC', name)
               for name in os.listdir(src / 'data' / 'rules'))
    assert RULES_NAME in os.listdir(tree / 'data' / 'rules')
    for path in tree.rglob('*'):
        assert unicodedata.is_normalized('NFC', path.name), path


def test_export_refuses_a_folder_with_files(src, tree):
    with pytest.raises(ValueError):
        release.export(tree, drop={B}, run_ids=[RUN], src=src, tracked=TRACKED)
    with pytest.raises(ValueError):
        release.export(src / 'data' / 'out', drop={B}, run_ids=[RUN], src=src, tracked=TRACKED)


def test_canary_on_every_item(tree):
    item_files = sorted((tree / 'data' / 'items').rglob('*.jsonl'))
    assert item_files
    for path in item_files:
        assert all(row['meta']['canary'] == release.CANARY for row in _lines(path)), path
    assert _check(tree) == []
    path = tree / 'data' / 'items' / 'v0' / 'T1.jsonl'
    row = _lines(path)[0]
    del row['meta']['canary']
    _jsonl(path, [row])
    assert _check(tree) == ['data/items/v0/T1.jsonl:1 missing_canary']


def test_check_tree_flags_forbidden(tree):
    assert _check(tree) == []
    local_path = '/' + 'Volumes' + '/'            # built here so this file does not hold the string itself
    _write(tree / 'docs' / 'label_audit.md', f'# 감사\n원문은 {local_path}disk 에 있음\n')
    problems = _check(tree)
    assert len(problems) == 1 and problems[0].startswith('docs/label_audit.md:2 forbidden#')
    assert local_path not in problems[0]


def test_check_tree_flags_test_fragment(tree):
    assert _check(tree) == []
    _write(tree / 'tests' / 'fixtures' / 'leak.txt', f'머리말\n{FACTS_C}\n')
    assert _check(tree) == ['tests/fixtures/leak.txt:2 test_fragment:T1-2099-003-r01']
    _write(tree / 'tests' / 'fixtures' / 'leak.txt', f'금액 {TEST_AMOUNT:,}원, 시작 {TEST_DATE}\n')
    problems = _check(tree)
    assert problems == ['tests/fixtures/leak.txt:1 test_value:T5orig-2099-003-r01.base']
    assert not any(str(TEST_AMOUNT) in p or TEST_DATE in p for p in problems)


def test_check_tree_flags_a_test_period_not_a_lone_date(tree):
    """One date of a test period alone is no leak (any text has dates); the period, or a date with its decision's
    number on the same line, is."""
    year, month, day = TEST_DATE.split('-')
    _write(tree / 'tests' / 'fixtures' / 'leak.txt',
           f'시작 {TEST_DATE}\n기간 {year}. {int(month)}. {int(day)}. ~ 2098. 9. 28.\n{C} 시작 {TEST_DATE}\n'
           f'끝 2098-09-28\n')
    assert _check(tree) == ['tests/fixtures/leak.txt:2 test_date:T2-2099-003-r01.end',
                            'tests/fixtures/leak.txt:2 test_date:T2-2099-003-r01.start',
                            'tests/fixtures/leak.txt:3 test_date:T2-2099-003-r01.start',
                            'tests/fixtures/leak.txt:3 test_decision']


def test_check_tree_takes_rule_text_as_public(tree):
    """A test input that quotes the public notice text is not leaked by the notice: those windows are not used."""
    _write(tree / 'data' / 'rules' / '2099-01-01_과징금고시.txt', f'고시 본문\n{FACTS_C}\n')
    assert _check(tree) == []
    _write(tree / 'docs' / 'notes.md', f'{FACTS_C}\n')
    assert _check(tree) == []


def test_check_tree_flags_names_drop_and_secrets(tree):
    fake = '가나' + '다'
    person = '박' + '가상 부장'                    # a name-shaped string, kept out of this file's own text
    secret = 'k' * 24
    _write(tree / 'docs' / 'notes.md', f'{fake}\n{person}은\n{secret}\n')
    _write(tree / 'data' / 'rules' / 'note.txt', f'{B} 참고\n')
    problems = _check(tree, names=[fake], secrets={'X_API_KEY': secret})
    assert problems == ['data/rules/note.txt:1 dropped_decision', 'docs/notes.md:1 forbidden_name#0',
                        'docs/notes.md:2 person_name', 'docs/notes.md:3 secret:X_API_KEY']
    assert not any(fake in p or secret in p for p in problems)


def test_check_tree_flags_test_decision_number(tree):
    """A test decision's number is public only in the split file: not in rule notes, docs, tests, examples or code
    (next to a fact it can hint at the answer)."""
    number = C.removeprefix('의결')
    assert number in (tree / 'data' / 'splits' / 'v0.json').read_text(encoding='utf-8') and _check(tree) == []
    _write(tree / 'data' / 'rules' / 'note.json', json.dumps({'what': f'제2010-9호는 {C}에 적용됐음'}, ensure_ascii=False))
    _write(tree / 'docs' / 'notes.md', f'머리말\n공정거래위원회 의결 제{number}호 참고\n')
    _write(tree / 'kab' / 'note.py', f'# T1-{number}-r01\n')
    _write(tree / 'examples' / 'note.txt', f'{number}0과 1{number}는 다른 번호\n')
    _write(tree / 'tests' / 'note.py', f"NO = '{A}'\n")
    assert _check(tree) == ['data/rules/note.json:1 test_decision', 'docs/notes.md:2 test_decision',
                            'kab/note.py:1 test_decision']


def test_check_tree_flags_test_items_and_lock(tree, src):
    t1 = _test_items()[0]
    path = tree / 'data' / 'items' / 'v0' / 'T1.jsonl'
    _jsonl(path, [*_lines(path), dict(asdict(t1), meta=dict(t1.meta, canary=release.CANARY))])
    (tree / 'data' / 'test' / 'lock.json').write_text(json.dumps({'sha256': '0' * 64, 'count': 3, 'made_at': 'x'}))
    problems = _check(tree)
    assert 'data/items/v0/T1.jsonl:2 test_item:T1-2099-003-r01' in problems
    assert 'data/test/lock.json:1 lock_sha256' in problems


def test_experimental_tasks_are_left_out(src, tmp_path, monkeypatch):
    monkeypatch.setattr(release, 'RELEASE_EXPERIMENTAL', frozenset({'T1'}))
    out = tmp_path / 'release'
    release.export(out, drop={B}, run_ids=[RUN], src=src, tracked=TRACKED)
    assert not (out / 'data' / 'items' / 'v0' / 'T1.jsonl').exists()
    assert not (out / 'data' / 'items' / 'v0_derived' / 'rerun' / 'T1.jsonl').exists()
    assert _lines(out / 'data' / 'runs' / RUN / 'results.jsonl') == []


def test_drop_list_is_the_union_of_both_files(tmp_path):
    folder = tmp_path / 'release'
    _write(folder / 'drop_decisions.json', json.dumps({'decisions': [A, B]}))
    _write(folder / 'drop_manual.json', json.dumps({'decisions': [B, C]}))
    assert release.load_drop(folder) == {A, B, C}


def test_private_lists_fail_closed(tmp_path):
    # no silent empty list: a missing drop list or name list, or an empty name list, stops the export and the check
    with pytest.raises(ValueError, match='drop_decisions.json'):
        release.load_drop(tmp_path / 'none')
    folder = tmp_path / 'release'
    _write(folder / 'drop_decisions.json', json.dumps({'decisions': [B]}))
    with pytest.raises(ValueError, match='drop_manual.json'):
        release.load_drop(folder)
    with pytest.raises(ValueError, match='forbidden_names.txt'):
        release.load_names(folder)
    _write(folder / 'forbidden_names.txt', '\n')
    with pytest.raises(ValueError, match='비어'):
        release.load_names(folder)
    _write(folder / 'forbidden_names.txt', '박가온\n')
    assert release.load_names(folder) == ['박가온']


def _private_lists(folder, drop=(B,), names=('박가온',)):
    _write(folder / 'drop_decisions.json', json.dumps({'decisions': list(drop)}))
    _write(folder / 'drop_manual.json', json.dumps({'decisions': []}))
    _write(folder / 'forbidden_names.txt', '\n'.join(names) + '\n')
    return folder


def test_release_check_says_what_ran(tree, src, tmp_path):
    folder = _private_lists(tmp_path / 'lists')
    problems, ran = release.check_release(tree, folder=folder, secrets={}, test_items=_test_items(),
                                          items_dir=src / 'data' / 'items')
    assert {problem.split()[-1] for problem in problems} == {'missing_report'}      # the fixture has no reports
    text = '\n'.join(ran)
    assert f'시험 문항 {len(_test_items()):,}개' in text and '금지 이름 1개' in text and '뺀 의결서 1건' in text
    assert '목록의 개발 의결서 수(1건)와 대조' in text and '건너뜀' not in text


def test_release_check_in_a_public_clone_says_the_private_checks_were_skipped(tree, src, tmp_path):
    problems, ran = release.check_release(tree, folder=tmp_path / 'absent', secrets={}, test_items=[],
                                          items_dir=src / 'data' / 'items')
    assert {problem.split()[-1] for problem in problems} == {'missing_report'}      # the fixture has no reports
    text = '\n'.join(ran)
    assert '건너뜀' in text and '시험 문항 대조' in text and '금지 이름' in text and '뺀 의결서' in text
    # one list without the others is a broken setup, not a public clone
    _write(tmp_path / 'partial' / 'forbidden_names.txt', '박가온\n')
    with pytest.raises(ValueError):
        release.check_release(tree, folder=tmp_path / 'partial', secrets={}, test_items=[],
                              items_dir=src / 'data' / 'items')


def test_release_check_compares_removed_decisions_with_the_drop_list(tree, src, tmp_path):
    folder = _private_lists(tmp_path / 'lists', drop=(B, '의결2099-004'))
    split_path = tree / 'data' / 'splits' / 'v0.json'
    split = json.loads(split_path.read_text(encoding='utf-8'))
    split['split']['의결2099-004'] = 'dev'
    split_path.write_text(json.dumps(split, ensure_ascii=False), encoding='utf-8')
    problems, _ = release.check_release(tree, folder=folder, secrets={}, test_items=_test_items(),
                                        items_dir=src / 'data' / 'items')
    assert 'data/items/v0/manifest.json:0 removed_decisions_mismatch' in problems


def test_mem_items_that_quote_a_removed_decision_are_left_out(src, tmp_path):
    """M3 options and M2 controls carry other decisions' facts: none of a removed decision may stay."""
    def probe(task, no, inputs, answer, record):
        return dict(item_id=f'{task}-{no}~mem', task=task, decision_no=no, decision_date='2099-05-01',
                    respondent='가상회사', input=inputs, answer=answer,
                    meta={'split': 'dev', 'base_item_id': f'T1-{no[2:]}-r01', 'item_set': 'mem', 'perturb': record})
    mem = src / 'data' / 'items' / 'v0_derived' / 'mem'
    _jsonl(mem / 'M2.jsonl', [probe('M2', A, {'facts': '앞'}, {'continuation': '가 나 다'}, {'controls': ['라마바']}),
                              probe('M2', B, {'facts': '앞'}, {'continuation': '라 마 바'}, {'controls': ['가나다']})])
    options = {'A': '첫 글', 'B': '둘째 글', 'C': '셋째 글', 'D': '넷째 글'}
    _jsonl(mem / 'M3.jsonl', [probe('M3', A, {'decision_ref': '공정거래위원회 의결 제2099-001호', 'options': options},
                                    {'choice': 'A'}, {'option_sources': {'A': A, 'B': B, 'C': A, 'D': A}})])
    _write(mem / 'manifest.json', json.dumps({'created_at': '2099-01-01T00:00:00+00:00',
                                              'stats': {'made': {'M2': 2, 'M3': 1}, 'skipped': {'no_names': 1}}}))
    run = src / 'data' / 'runs' / 'model-closed-mem'
    _write(run / 'manifest.json', json.dumps({'run_id': 'model-closed-mem', 'model_id': 'model', 'mode': 'closed',
                                              'split': 'dev', 'item_set': 'mem', 'template_hash': '2' * 64}))
    m3 = Item(f'M3-{A}~mem', 'M3', A, '2099-05-01', '가상회사', {}, {}, {'split': 'dev'})
    m2 = Item(f'M2-{A}~mem', 'M2', A, '2099-05-01', '가상회사', {}, {}, {'split': 'dev'})
    _jsonl(run / 'results.jsonl', [_row(m3, raw='{"choice": "A"}'), _row(m2, raw='{"continuation": "가나다"}')])
    out = tmp_path / 'release'
    summary = release.export(out, drop={B}, run_ids=[RUN, 'model-closed-mem'], src=src, tracked=TRACKED)
    folder = out / 'data' / 'items' / 'v0_derived' / 'mem'
    kept = _lines(folder / 'M2.jsonl')
    assert [row['item_id'] for row in kept] == [f'M2-{A}~mem'] and kept[0]['meta']['perturb']['controls'] == []
    assert not (folder / 'M3.jsonl').exists() and summary['quoting_removed'] == [f'M3-{A}~mem']
    assert [row['item_id'] for row in _lines(out / 'data' / 'runs' / 'model-closed-mem' / 'results.jsonl')] \
        == [f'M2-{A}~mem']
    stats = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))['stats']
    assert stats['made'] == {'M2': 1} and stats['control_lcs']['max'] == 0 and 'skipped' not in stats
    assert _check(out) == []


def test_check_tree_scans_code_and_prompts(tree):
    """Test inputs and answer values are looked for in every text file: code, prompts and top-level files too."""
    _write(tree / 'kab' / 'prompts' / 'extract_v1.md', f'표 행 예: "가나 {TEST_AMOUNT:,} 5% 61,728,394"\n')
    _write(tree / 'kab' / 'note.py', f'# {FACTS_C}\n')
    _write(tree / 'NOTES.txt', f'{TEST_AMOUNT}\n')
    problems = _check(tree)
    assert problems == ['NOTES.txt:1 test_value:T5orig-2099-003-r01.base',
                        'kab/note.py:1 test_fragment:T1-2099-003-r01',
                        'kab/prompts/extract_v1.md:1 test_value:T5orig-2099-003-r01.base']


def test_export_rewrites_the_prompt_example(src, tmp_path):
    """The table-row example in the gold-extraction prompts held a test item's values: the public copy gets invented
    ones and a note; the source (whose hash keys the extraction caches) is left as it is."""
    row = '표에서 읽은 값은 그 표의 한 행을 인용한다(예: "다라 12,345,678 5% 617,283"). 값이'
    for name in release.PROMPT_EXAMPLE_FILES:
        _write(src / name, f'첫 줄\n{row}\n끝 줄\n')
    out = tmp_path / 'release'
    _git_tracked(src)
    release.export(out, drop={B}, run_ids=[RUN], src=src, tracked=TRACKED)
    for name in release.PROMPT_EXAMPLE_FILES:
        lines = (out / name).read_text(encoding='utf-8').splitlines()
        assert lines[1] == row.replace('"다라 12,345,678 5% 617,283"', release.PROMPT_EXAMPLE)
        assert lines[0] == '첫 줄' and lines[2] == release.PROMPT_EXAMPLE_NOTE and lines[3] == '끝 줄'
        assert (src / name).read_text(encoding='utf-8') == f'첫 줄\n{row}\n끝 줄\n'
    _write(src / release.PROMPT_EXAMPLE_FILES[0], '예가 없는 지시문\n')
    with pytest.raises(ValueError):
        release.export(tmp_path / 'again', drop={B}, run_ids=[RUN], src=src, tracked=TRACKED)


def test_check_tree_flags_dropped_number_and_text(tree):
    """A removed decision's number may stay only in the split file and in kab/items.py PINNED_DEV (the split is
    rebuilt from it); its text may stay nowhere."""
    number = B.removeprefix('의결')
    dropped = [_item('T1', B, 'dev', FACTS_B, {'articles': ['40-1-8']})]
    _write(tree / 'kab' / 'items.py', f"PINNED_DEV = {{\n    '{B}': 'kept for the split',\n}}\nOTHER = '{B}'\n")
    _write(tree / 'tests' / 'test_x.py', f'# {number}\n')
    _write(tree / 'docs' / 'notes.md', f'머리말\n{FACTS_B}\n')
    assert _check(tree, dropped_items=dropped) == ['docs/notes.md:2 dropped_text:T1-2099-002-r01',
                                                   'kab/items.py:4 dropped_decision',
                                                   'tests/test_x.py:1 dropped_decision']


def test_export_builds_reports(src, tmp_path):
    """The export runs the report commands of the tree's own code inside the tree: nothing leaves it, and the
    reports hold no removed or test decision."""
    shutil.copytree(Path(release.__file__).parent, src / 'kab', dirs_exist_ok=True, ignore=shutil.ignore_patterns('__pycache__'))
    manifest = src / 'data' / 'runs' / RUN / 'manifest.json'
    manifest.write_text(json.dumps(dict(json.loads(manifest.read_text(encoding='utf-8')), model_id='claude-haiku-5-5',
                                        template_hash=eval_prompts.template_hash())), encoding='utf-8')
    a = _item('T1', A, 'dev', FACTS_A, {'articles': ['40-1-8']})
    row = dict(_row(a), model_id='claude-haiku-5-5')
    row.update(eval_run._fingerprints(eval_run._sha256(a.input), eval_run.prompt_for_row(row, a)))
    _jsonl(src / 'data' / 'runs' / RUN / 'results.jsonl', [row])
    (src / 'data' / 'runs' / RUN / 'rescored.jsonl').unlink()
    out = tmp_path / 'with_reports'
    _git_tracked(src)                   # the copied kab/ ships only once git tracks it
    summary = release.export(out, drop={B}, run_ids=[RUN], src=src, tracked=TRACKED, reports=True)
    assert summary['reports'] == ['docs/평가_개발세트.md', 'docs/평가_오염.md', 'docs/평가_비용.md']
    for name in ('평가_개발세트.md', '평가_오염.md', '평가_비용.md'):
        text = (out / 'docs' / name).read_text(encoding='utf-8')
        assert text.strip() and str(out) not in text and str(src) not in text
        assert B not in text and C not in text and str(TEST_AMOUNT) not in text
    assert not list(out.rglob('__pycache__'))
    assert RUN in (out / 'docs' / '평가_개발세트.md').read_text(encoding='utf-8')


def test_export_report_failure_is_loud(src, tmp_path):
    shutil.copytree(Path(release.__file__).parent, src / 'kab', dirs_exist_ok=True, ignore=shutil.ignore_patterns('__pycache__'))
    # the fixture run's prompt version cannot be recovered, so the report fails and the export says so
    broken = tmp_path / 'broken'
    with pytest.raises(ValueError, match='eval-report가 실패'):
        release.export(broken, drop={B}, run_ids=[RUN], src=src, tracked=TRACKED, reports=True)
    assert (broken / release.INCOMPLETE).is_file()
    assert any('incomplete_export' in p for p in _check(broken, require_reports=True))


def test_check_requires_reports(tree):
    assert _check(tree) == []
    missing = _check(tree, require_reports=True)
    assert [p.split()[1] for p in missing] == ['missing_report'] * 3


def test_export_copies_release_files(src, tmp_path):
    """README.md, README.ko.md, CITATION.cff and docs/data_card.md come from release_files/ in the source; the export
    stops when one is missing."""
    _write(src / 'release_files' / 'README.md', '# 제목\n')
    out = tmp_path / 'with_docs'
    release.export(out, drop={B}, run_ids=[RUN], src=src, tracked=TRACKED)
    assert (out / 'README.md').read_text(encoding='utf-8') == '# 제목\n'
    assert (out / 'docs' / 'data_card.md').read_text(encoding='utf-8') == '# data_card.md\n'
    assert (out / 'CITATION.cff').is_file() and not (out / 'release_files').exists()
    assert [p for p in release.check_doc_numbers(out) if 'missing_doc' in p] == []
    (out / 'CITATION.cff').unlink()
    assert [p for p in release.check_doc_numbers(out) if 'missing_doc' in p] == ['CITATION.cff:0 missing_doc']
    (src / 'release_files' / 'README.ko.md').unlink()
    with pytest.raises(ValueError, match='README.ko.md'):
        release.export(tmp_path / 'without', drop={B}, run_ids=[RUN], src=src, tracked=TRACKED)


HASH = 'ab' * 32


def _doc_tree(tmp_path, readme, card='# 카드\n'):
    """A tree with the number sources check_doc_numbers reads and the three documents it checks."""
    root = tmp_path / 'doc_tree'
    _write(root / 'docs' / '평가_개발세트.md', '| 모델 | 77.5% | 6.1%p | [40 / 19] |\n긴 문항 32개를 뺐다.\n')
    _write(root / 'docs' / 'label_audit.md', '| 전체 | 190 | 161 | 0 | 0.0% | 0.0%~2.0% |\n')
    _write(root / 'data' / 'items' / 'v0' / 'manifest.json', json.dumps(
        {'tasks': {'T1': {'items': 398, 'decisions': 81}, 'T2': {'items': 53, 'decisions': 9}}, 'removed_decisions': 12}))
    _write(root / 'data' / 'test' / 'lock.json', json.dumps({'sha256': HASH, 'count': 6118, 'made_at': '2099-01-01'}))
    _write(root / 'data' / 'splits' / 'v0.json', json.dumps({'decisions': 475, 'split': {A: 'dev', B: 'dev', C: 'test'}}))
    _write(root / 'data' / 'runs' / RUN / 'manifest.json', json.dumps({'per_task': 45, 'max_tokens': 16000}))
    _write(root / 'README.md', readme)
    _write(root / 'README.ko.md', '# 한국어\n')
    _write(root / 'docs' / 'data_card.md', card)
    _write(root / 'CITATION.cff', 'cff-version: 1.2.0\nversion: "0.1.0"\ndate-released: "2026-12-21"\n'
                                  'abstract: "Version v0.1, data under CC BY 4.0."\n')
    return root


def test_doc_numbers_come_from_the_reports(tmp_path):
    readme = ('# Bench\n\n'
              'Claude Opus 5.5 and GPT-6.1 Sol scored 77.5% (SE 6.1 pp, 6.1%p) on 40 items from 19 decisions.\n'
              '1. A list marker is not a claim.\n'
              '451 items (derived), 2 development and 1 test decision, 6,118 test items, 475 decisions, '
              'samples of 45, 16,000 tokens, 12 removed, 32 long. Lock `' + HASH + '`.\n'
              '0 errors in 190 items (interval 0.0%–2.0%).\n'
              'Since 2016, from 2010 to 2026, 2016–2019, 2016년 이후, the 2026 notice and 2026-12-21, '
              'under 제7조 제1·2·3호, 법률 제21595호, [시행 2026. 10. 29.], 고시 제2026-3호, Article 7, '
              'subparagraphs 1 to 3, item 3 of Article 7 and items 4 and 5 of the article, CC BY 4.0, v0.1, '
              'version 0.1.0, Python 3.10, '
              'T3L1, M2, gpt-6.1-sol, `data/items/v0/T1.jsonl`, '
              '[licence](https://creativecommons.org/licenses/by/4.0/).\n'
              '```bash\npython -m kab eval --per-task 5 --budget-usd 3\n```\n')
    assert release.check_doc_numbers(_doc_tree(tmp_path, readme)) == []


def test_doc_numbers_flag_what_no_source_holds(tmp_path):
    readme = ('# Bench\n'
              'Scores 78% and 77.5 pp on 41 items; range 77.5%–85.0%; 95 of 380; lock ' + 'cd' * 32 + '.\n'
              'Then 1998 items and items 44.\n')
    card = 'Wilson 95% 0.0%~2.1%\n'
    assert release.check_doc_numbers(_doc_tree(tmp_path, readme, card)) == [
        'README.md:2 unsourced_number 78%', 'README.md:2 unsourced_number 77.5 pp',
        'README.md:2 unsourced_number 41', 'README.md:2 unsourced_number 85.0%',
        'README.md:2 unsourced_number 95', 'README.md:2 unsourced_number 380',
        f'README.md:2 unsourced_number {"cd" * 32}',
        'README.md:3 unsourced_number 1998', 'README.md:3 unsourced_number 44',
        'docs/data_card.md:1 unsourced_number 95%', 'docs/data_card.md:1 unsourced_number 2.1%']


def test_doc_numbers_count_the_development_decisions_left_after_the_removal(tmp_path):
    root = _doc_tree(tmp_path, '# Bench\n3 development decisions remain, not 4.\n')
    _write(root / 'data' / 'splits' / 'v0.json', json.dumps({'split': {
        **{f'의결2099-{n:03d}': 'dev' for n in range(10, 25)}, C: 'test'}}))
    assert release.check_doc_numbers(root) == ['README.md:2 unsourced_number 4']


def test_mem_manifest_stores_the_nearest_date_baseline_computed_with_test_dates(src, tmp_path):
    """The tree has no test dates, so the export stores the M1 nearest-date baseline computed with every date."""
    mem = src / 'data' / 'items' / 'v0_derived' / 'mem'
    probe = dict(item_id=f'M1-{A}~mem', task='M1', decision_no=A, decision_date='2099-05-01', respondent='가상회사',
                 input={'decision_ref': '공정거래위원회 의결 제2099-001호'}, answer={'respondents': ['가상회사']},
                 meta={'split': 'dev', 'base_item_id': 'T1-2099-001-r01', 'item_set': 'mem', 'perturb': {}})
    _jsonl(mem / 'M1.jsonl', [probe])
    _write(mem / 'manifest.json', json.dumps({'stats': {'made': {'M1': 1}}}))
    out = tmp_path / 'release'
    release.export(out, drop={B}, run_ids=[RUN], src=src, tracked=TRACKED)
    stats = json.loads((out / 'data' / 'items' / 'v0_derived' / 'mem' / 'manifest.json').read_text('utf-8'))['stats']
    # the nearest other 2099 number of 2099-001 is 2099-002 (a removed decision, dated 2099-05-01): right
    entry = stats['m1_month_nearest']
    assert {key: entry[key] for key in ('value', 'decisions', 'items')} == {'value': 1.0, 'decisions': 3, 'items': 1}


def test_doc_numbers_count_the_decisions_that_yield_published_items(tmp_path):
    root = _doc_tree(tmp_path, '# Bench\n451 items from 7 decisions, not 8.\n')
    items = root / 'data' / 'items' / 'v0'
    _jsonl(items / 'T1.jsonl', [dict(item_id=f'T1-{n}', decision_no=f'의결2099-{n % 6:03d}') for n in range(9)])
    _jsonl(items / 'T2.jsonl', [dict(item_id='T2-1', decision_no='의결2099-100'), dict(item_id='T2-2', decision_no=A)])
    assert release.check_doc_numbers(root) == ['README.md:2 unsourced_number 8']
    (items / 'T2.jsonl').unlink()
    assert release.check_doc_numbers(root) == ['README.md:2 unsourced_number 7', 'README.md:2 unsourced_number 8']


def test_mem_manifest_nearest_date_entry_says_how_it_was_computed(src, tmp_path):
    mem = src / 'data' / 'items' / 'v0_derived' / 'mem'
    probe = dict(item_id=f'M1-{A}~mem', task='M1', decision_no=A, decision_date='2099-05-01', respondent='가상회사',
                 input={'decision_ref': '공정거래위원회 의결 제2099-001호'}, answer={'respondents': ['가상회사']},
                 meta={'split': 'dev', 'base_item_id': 'T1-2099-001-r01', 'item_set': 'mem', 'perturb': {}})
    _jsonl(mem / 'M1.jsonl', [probe])
    _write(mem / 'manifest.json', json.dumps({'stats': {'made': {'M1': 1}}}))
    out = tmp_path / 'release'
    release.export(out, drop={B}, run_ids=[RUN], src=src, tracked=TRACKED)
    entry = json.loads((out / 'data' / 'items' / 'v0_derived' / 'mem' / 'manifest.json').read_text('utf-8'))[
        'stats']['m1_month_nearest']
    assert entry['removed_dev_decisions'] == 1
    assert '의결서 3건(공개판에서 뺀 개발 의결서 1건 포함)의 날짜' in entry['note'] and '다시 계산할 수 없' in entry['note']


def test_forbidden_table_holds_only_whole_string_hashes():
    for entry in release._FORBIDDEN:
        label, *digests = entry
        assert isinstance(label, str) and len(digests) == 2
        assert all(re.fullmatch(r'[0-9a-f]{64}', digest) for digest in digests)


@pytest.mark.parametrize('text', [
    '원문은 ' + '/' + 'Users' + '/' + 'someone/a.txt 에 있음',
    '도구 폴더 repo/' + '.' + 'super' + 'powers' + '/plan.md',
    '열쇠 ' + 'sk' + '-' + 'ant' + '-api03-abcdef',
    '메일 someone@' + 'g' + 'mail' + '.com',
    '메일 someone@' + 'G' + 'MAIL' + '.COM',
    '파일 00_' + '작업' + '기록' + '을 봄',
])
def test_forbidden_strings_are_found_by_hash(text):
    found = release._forbidden_spans(text)
    assert len(found) == 1
    offset, index = found[0]
    assert text[offset:].lower().startswith(('/', '.', 'sk', 'g', '작'))


# A natural person's respondent label: the input holds the masked copy, the label (the DB key) the name. Built from
# pieces so that this file holds no label-shaped string itself (the release check reads the tests too).
PERSON = '박' + '가온'
PERSON_LABEL = f'{PERSON}(가상약품 대표)'
MASKED_LABEL = '○○(가상약품 대표)'


def _person_row(item):
    row = asdict(item)
    row['respondent'] = PERSON_LABEL
    row['input'] = {**row['input'], 'respondent': MASKED_LABEL}
    return row


def test_export_masks_a_person_label_and_keeps_the_input(src, tmp_path):
    a = _item('T1', A, 'dev', FACTS_A, {'articles': ['40-1-8']})
    _jsonl(src / 'data' / 'items' / 'v0' / 'T1.jsonl', [_person_row(a)])
    out = tmp_path / 'masked'
    release.export(out, drop={B}, run_ids=[RUN], src=src, tracked=TRACKED)
    [row] = _lines(out / 'data' / 'items' / 'v0' / 'T1.jsonl')
    assert row['respondent'] == MASKED_LABEL
    assert row['input'] == _person_row(a)['input'] and row['item_id'] == a.item_id


def test_mask_label_leaves_company_labels_alone():
    a = asdict(_item('T1', A, 'dev', FACTS_A, {'articles': ['40-1-8']}))
    assert release._mask_label(a) is a
    named = {**a, 'respondent': f'{PERSON} 대표이사', 'input': {**a['input'], 'respondent': '가상회사'}}
    assert release._mask_label(named)['respondent'] == '○○ 대표이사'


def test_mask_label_follows_the_masked_input_for_any_label_form():
    for label, shown in [(f'{PERSON}(가상약품)', '○○(가상약품)'), (f'{PERSON} 외 1', '○○ 외 1')]:
        row = {'respondent': label, 'input': {'respondent': shown}}
        assert release._mask_label(row)['respondent'] == shown
        assert list(release._unmasked_labels(row))


def test_mask_label_keeps_the_label_number_and_a_label_the_decision_masks():
    row = {'respondent': f'{PERSON}(가상약품) #2', 'input': {'respondent': '○○(가상약품)'}}
    assert release._mask_label(row)['respondent'] == '○○(가상약품) #2'
    assert release._label_persons(row) == [PERSON]
    own = {'respondent': '○○약품 #2', 'input': {'respondent': '○○약품'}}
    assert release._mask_label(own) is own and not list(release._unmasked_labels(own))


def test_check_tree_finds_a_name_after_its_title(tree):
    _write(tree / 'docs' / 'note.md', f'가상상사 대표이사 {PERSON}은 회의에서\n대표이사 김○○은\n')
    assert _check(tree) == ['docs/note.md:1 person_name']
    (tree / 'docs' / 'note.md').unlink()


def test_invented_names_pass_only_under_tests(tree):
    name = '김' + '철수'
    assert name in release.INVENTED_NAMES
    _write(tree / 'tests' / 'test_names.py', f'# {name} 부장은\n')
    assert _check(tree) == []
    _write(tree / 'tests' / 'fixtures' / 'D2099-009.txt', f'{name} 부장은\n')   # decision texts get no pass
    assert _check(tree) == ['tests/fixtures/D2099-009.txt:1 person_name']
    (tree / 'tests' / 'fixtures' / 'D2099-009.txt').unlink()
    _write(tree / 'docs' / 'notes.md', f'{name} 부장은\n')
    assert _check(tree) == ['docs/notes.md:1 person_name']
    row = {'respondent': f'{name} 대표이사', 'input': {'respondent': '가상회사'}}
    assert release._label_persons(row) == [name]


def test_check_tree_flags_a_person_label_in_any_json(tree):
    assert _check(tree) == []
    a = _item('T1', A, 'dev', FACTS_A, {'articles': ['40-1-8']})
    row = {**_person_row(a), 'meta': {**a.meta, 'canary': release.CANARY}}
    _jsonl(tree / 'data' / 'items' / 'v0' / 'T1.jsonl', [row])
    assert _check(tree) == ['data/items/v0/T1.jsonl:1 person_label', 'data/items/v0/T1.jsonl:1 unmasked_respondent']
    assert _check(tree, label_names=[PERSON]) == [
        'data/items/v0/T1.jsonl:1 person_label', 'data/items/v0/T1.jsonl:1 respondent_name#0',
        'data/items/v0/T1.jsonl:1 unmasked_respondent']


def test_check_tree_reads_every_string_of_a_rules_file(tree):
    assert _check(tree) == []
    path = tree / 'data' / 'rules' / 'T4_복수정답.json'
    data = json.loads(path.read_text(encoding='utf-8'))
    data['entries'][0]['note'] = f'피심인 {PERSON}(가람상회 대표)의 경우'
    text = json.dumps(data, ensure_ascii=False, indent=1)
    _write(path, text)
    line = text[:text.index(PERSON)].count('\n') + 1
    assert _check(tree) == [f'data/rules/T4_복수정답.json:{line} person_label']


def test_load_label_names_reads_every_item_set(tmp_path):
    a = _item('T1', A, 'dev', FACTS_A, {'articles': ['40-1-8']})
    _jsonl(tmp_path / 'v0' / 'T1.jsonl', [asdict(a)])
    _jsonl(tmp_path / 'v0_derived' / 'rerun' / 'T1.jsonl', [_person_row(a)])
    assert release.load_label_names(tmp_path) == [PERSON]


def test_export_masks_the_signature_block_of_fixture_decisions(src, tmp_path):
    body = '1. 피심인은 위원 회의에 출석하였다.\n위 원 회 의\n'
    signed = '공정거래위원회 위와 같이 의결하였다.\n2099년 1월 8일\n의 장 주심위원 가 나 다\n위 원 라 마 바\n- 9 -\n'
    _write(src / 'tests' / 'fixtures' / 'D2099-001.txt', body + signed)
    out = tmp_path / 'signed'
    _git_tracked(src)
    release.export(out, drop={B}, run_ids=[RUN], src=src, tracked=TRACKED)
    text = (out / 'tests' / 'fixtures' / 'D2099-001.txt').read_text(encoding='utf-8')
    assert text.startswith(body)                       # before the last '의결하였다.' nothing changes
    assert text.endswith('의 장 주심위원 ○ ○ ○\n위 원 ○ ○ ○\n- 9 -\n')


def test_forbidden_strings_are_found_inside_longer_words():
    text = '경로 x' + '/' + 'Users' + '/a, 디스크 my' + 'KIO' + 'XIA' + 'disk, 오늘' + '작업' + '기록' + '을 봄'
    assert len(release._forbidden_spans(text)) == 3


def test_export_manifest_counts_the_inputs_that_cite_a_test_decision(src, tmp_path):
    a = _item('T1', A, 'dev', FACTS_A, {'articles': ['40-1-8']})
    cites = _item('T1', A, 'dev', f'{FACTS_A} 관련 사건(공정위 의결 제{C[2:]}호)', {'articles': ['40-1-8']})
    cites = Item(cites.item_id.replace('r01', 'r02'), *astuple(cites)[1:])
    _jsonl(src / 'data' / 'items' / 'v0' / 'T1.jsonl', [asdict(a), asdict(cites)])
    syn = [_item('T5syn', A, 'dev', '', {'final': 1}, synthetic_sales=True),
           _item('T5syn', A, 'dev', '', {'final': 1}, synthetic_base_fixed=True)]
    syn[1] = Item(syn[1].item_id.replace('r01', 'r02'), *astuple(syn[1])[1:])
    _jsonl(src / 'data' / 'items' / 'v0' / 'T5syn.jsonl', [asdict(x) for x in syn])
    t2 = _item('T2', A, 'dev', FACTS_A, {'start': '2099-01-02', 'start_basis': '합의일', 'end': '2099-03-04',
                                         'end_basis': '현장조사일'})
    _jsonl(src / 'data' / 'items' / 'v0' / 'T2.jsonl', [asdict(t2)])
    out = tmp_path / 'cited'
    release.export(out, drop={B}, run_ids=[RUN], src=src, tracked=TRACKED)
    manifest = json.loads((out / 'data' / 'items' / 'v0' / 'manifest.json').read_text(encoding='utf-8'))
    assert manifest['inputs_citing_test_decisions'] == {'items': 1, 'decisions': 1, 'test_decisions': 1}
    assert manifest['t5syn_invented'] == {'relevant_sales': 1, 'fixed_base': 1}
    assert manifest['t2_bases'] == {'start_basis': {'합의일': {'items': 1, 'decisions': 1}},
                                    'end_basis': {'현장조사일': {'items': 1, 'decisions': 1}}}
    assert C[2:] not in json.dumps(manifest)


LONG_TEST_FACTS = ' '.join(f'{i}번째 회합에서 새벽건설 영업 담당자는 달빛군 {"가나다라마바사아자차"[i % 10]}구역 공사의 '
                           f'투찰 순번과 들러리 대가를 다시 정하였다.' for i in range(12))


def test_every_40_letter_run_of_a_test_input_is_found_outside_the_items(tree):
    # not only the sampled fragments: any run of 40 letters (whitespace removed) of a test input, in a code, doc or
    # test file
    long_item = _item('T1', C, 'test', LONG_TEST_FACTS, {'articles': ['40-1-8']})
    squashed = ''.join(LONG_TEST_FACTS.split())
    sampled = release.input_fragments([long_item], set())
    middle = next(squashed[i:i + 41] for i in range(len(squashed) // 3, len(squashed))
                  if not any(squashed[i:i + 41].find(f) >= 0 or f.find(squashed[i:i + 41]) >= 0 for f in sampled)
                  and sum('가' <= ch <= '힣' for ch in squashed[i:i + 41]) >= 20)
    assert not any(f in middle for f in sampled)
    _write(tree / 'docs' / 'notes.md', f'인용\n{middle}\n')
    problems = release.check_tree(tree, [long_item], drop={B}, secrets={})
    assert 'docs/notes.md:2 test_fragment:T1-2099-003-r01' in problems
    (tree / 'docs' / 'notes.md').unlink()


def test_a_binary_file_is_a_problem(tree):
    (tree / 'docs' / 'figure.bin').write_bytes(b'\xff\xfe\x00\x01')
    assert _check(tree) == ['docs/figure.bin:0 not_text']
    (tree / 'docs' / 'figure.bin').unlink()


def test_export_needs_an_empty_folder(src, tmp_path):
    out = tmp_path / 'stale'
    _write(out / 'old.txt', '지난 공개판의 파일\n')
    with pytest.raises(ValueError, match='빈 폴더'):
        release.export(out, drop={B}, run_ids=[RUN], src=src, tracked=TRACKED)
    with pytest.raises(TypeError):
        release.export(out, drop={B}, run_ids=[RUN], src=src, tracked=TRACKED, overwrite=True)


def test_export_ships_only_files_git_tracks(src, tmp_path):
    _write(src / 'kab' / 'scratch_note.py', '# 추적하지 않는 파일\n')
    out = tmp_path / 'release'
    release.export(out, drop={B}, run_ids=[RUN], src=src, tracked=TRACKED)
    assert (out / 'kab' / '__init__.py').is_file() and not (out / 'kab' / 'scratch_note.py').exists()


def test_export_refuses_a_source_outside_git(src, tmp_path):
    import shutil
    shutil.rmtree(src / '.git')
    with pytest.raises(ValueError, match='git'):
        release.export(tmp_path / 'release', drop={B}, run_ids=[RUN], src=src, tracked=TRACKED)


# Written in pieces so that this file does not hold the provider details check_tree looks for.
BILLING = ('ProviderError · HTTP 400 {"type":"error","error":{"type":"invalid_request_error","message":"Your credit '
           'balance is too low to access the Anthropic API. Please go to Plans &' + ' Billing to upgrade or purchase '
           'credits."},"request' + '_id":"req_' + '0AbC' * 6 + '"}')


def test_export_keeps_only_the_class_of_a_provider_error(src, tmp_path):
    a = _item('T1', A, 'dev', FACTS_A, {'articles': ['40-1-8']})
    run = src / 'data' / 'runs' / RUN
    def failed(error):
        return dict(_row(a, raw=None), error=error)

    _jsonl(run / 'results.jsonl', [failed(BILLING), failed('ProviderError · API 연결에 실패했습니다.'),
                                   failed('ProviderError · HTTP 529 {"type":"overloaded"}'),
                                   failed('TimeoutError · 120초 안에 응답 없음'), _row(a)])
    (run / 'rescored.jsonl').write_text('', encoding='utf-8')
    out = tmp_path / 'release'
    release.export(out, drop={B}, run_ids=[RUN], src=src, tracked=TRACKED)
    errors = [row['error'] for row in _lines(out / 'data' / 'runs' / RUN / 'results.jsonl')]
    assert errors == ['ProviderError · billing', 'ProviderError · connection', 'ProviderError · HTTP 529',
                      'TimeoutError', None]


def test_check_tree_flags_provider_details(tree):
    for text in ('"request' + '_id": "x"', 'id req_' + '0AbC' * 6, 'Please go to Plans &' + ' Billing to upgrade'):
        _write(tree / 'docs' / 'log.md', f'머리말\n{text}\n')
        assert _check(tree) == ['docs/log.md:2 provider_detail'], text
    (tree / 'docs' / 'log.md').unlink()
    # the account-error marker the run code matches on may stand in code, not in published data
    _write(tree / 'kab' / 'markers.py', "MARKERS = ('credit balance is too low',)\n")
    assert _check(tree) == []
    _write(tree / 'data' / 'codebook' / 'note.txt', 'Your credit balance is too low\n')
    assert _check(tree) == ['data/codebook/note.txt:1 provider_detail']


def test_export_writes_an_answers_lock_next_to_the_input_lock(src, tmp_path):
    out = tmp_path / 'release'
    release.export(out, drop={B}, run_ids=[RUN], src=src, tracked=TRACKED)
    lock = json.loads((out / 'data' / 'test' / 'answers_lock.json').read_text(encoding='utf-8'))
    assert set(lock) == {'sha256', 'count', 'made_at'} and lock['count'] == len(_test_items())
    assert lock['sha256'] == release.testlock.answers_sha256(_test_items())
    text = (out / 'data' / 'test' / 'answers_lock.json').read_text(encoding='utf-8')
    assert str(TEST_AMOUNT) not in text and TEST_DATE not in text
    assert release.check_tree(out, _test_items(), drop={B}, secrets={}) == []
    changed = [replace(_test_items()[0], answer={'articles': ['40-1-1']}), *_test_items()[1:]]
    assert 'data/test/answers_lock.json:1 answers_lock_sha256' in release.check_tree(out, changed, drop={B}, secrets={})


def test_manifest_counts_test_decisions_whose_facts_a_development_input_shares(src, tmp_path):
    squashed = ''.join(FACTS_C.split())
    windows = [squashed[i:i + 40] for i in range(0, len(squashed) - 39, 40)]
    a = _item('T1', A, 'dev', FACTS_A + ' ' + windows[0], {'articles': ['40-1-8']})
    b = _item('T1', B, 'dev', FACTS_B, {'articles': ['40-1-8']})
    t1, t2, t5 = _test_items()
    _jsonl(src / 'data' / 'items' / 'v0' / 'T1.jsonl', [asdict(a), asdict(b), asdict(t1)])
    out = tmp_path / 'release'
    release.export(out, drop={B}, run_ids=[RUN], src=src, tracked=TRACKED)
    manifest = json.loads((out / 'data' / 'items' / 'v0' / 'manifest.json').read_text(encoding='utf-8'))
    share = 1 / len(windows)
    assert manifest['test_overlap'] == {'window': 40, 'test_decisions': 1, 'sharing_a_window': 1, 'sharing_at_least': {
        '10%': int(share >= .1), '30%': int(share >= .3), '50%': int(share >= .5)}}
    assert manifest['leak_flagged'] == {}


def test_manifest_counts_items_flagged_by_the_leak_check(src, tmp_path):
    a = _item('T1', A, 'dev', FACTS_A, {'articles': ['40-1-8']}, leak=['등급어: 중대한 사고'])
    b = _item('T1', B, 'dev', FACTS_B, {'articles': ['40-1-8']}, leak=['등급어: 중대한 사고'])
    t1, t2, t5 = _test_items()
    _jsonl(src / 'data' / 'items' / 'v0' / 'T1.jsonl', [asdict(a), asdict(b), asdict(t1)])
    out = tmp_path / 'release'
    release.export(out, drop={B}, run_ids=[RUN], src=src, tracked=TRACKED)
    manifest = json.loads((out / 'data' / 'items' / 'v0' / 'manifest.json').read_text(encoding='utf-8'))
    assert manifest['leak_flagged'] == {'T1': {'items': 1, 'decisions': 1}}


def test_check_tree_flags_removed_and_test_decision_numbers_in_file_names(tree):
    _write(tree / 'docs' / 'notes_2099-002.md', '# 메모\n')
    _write(tree / 'examples' / 'answers_2099-003.jsonl', '')
    assert _check(tree) == ['docs/notes_2099-002.md:0 dropped_decision', 'examples/answers_2099-003.jsonl:0 test_decision']
    (tree / 'docs' / 'notes_2099-002.md').unlink()
    (tree / 'examples' / 'answers_2099-003.jsonl').unlink()


def test_a_phrase_many_test_decisions_share_is_not_a_test_fragment(tree):
    # boilerplate (a standard legal sentence that three or more test decisions quote) does not point at a test item
    common = '공동행위의 합의는 명시적 합의뿐 아니라 묵시적인 합의까지도 포함하는 것이므로 사업자 사이의 의사 연결이 있으면 족하다'
    items = [_item('T1', f'의결2099-{n:03d}', 'test', f'{FACTS_C} {common} {n}번', {'articles': ['40-1-8']})
             for n in (3, 4, 5)]
    _write(tree / 'docs' / 'notes.md', f'인용\n{common}\n')

    def fragments(test_items):      # the locks hold the fixture's test items, not these
        return [p for p in release.check_tree(tree, test_items, drop={B}, secrets={}) if 'test_fragment' in p]

    assert fragments(items) == []
    assert fragments(items[:2]) == ['docs/notes.md:2 test_fragment:T1-2099-003-r01']
    (tree / 'docs' / 'notes.md').unlink()


def test_a_phrase_in_many_test_decision_texts_is_not_a_test_fragment(tree):
    # a test input can be the only input that quotes a standard legal sentence, which the full texts of many test
    # decisions hold (in their legal reasoning, not in an input): the full texts decide that it is boilerplate
    common = '공동행위의 합의는 명시적 합의뿐 아니라 묵시적인 합의까지도 포함하는 것이므로 사업자 사이의 의사 연결이 있으면 족하다'
    item = _item('T1', '의결2099-003', 'test', f'{FACTS_C} {common} 3번', {'articles': ['40-1-8']})
    _write(tree / 'docs' / 'notes.md', f'인용\n{common}\n')

    def fragments(texts):
        return [p for p in release.check_tree(tree, [item], drop={B}, secrets={}, test_texts=texts)
                if 'test_fragment' in p]

    flagged = ['docs/notes.md:2 test_fragment:T1-2099-003-r01']
    assert fragments({}) == flagged
    assert fragments({'의결2099-003': f'판단 {common}', '의결2099-004': f'법리 {common}'}) == flagged
    assert fragments({'의결2099-003': f'판단 {common}', '의결2099-004': f'법리 {common}',
                      '의결2099-005': f'이유 {common}'}) == []
    (tree / 'docs' / 'notes.md').unlink()


def test_boilerplate_needs_test_decisions_from_two_split_units(tree):
    # three related decisions of one split unit (one case decided in parts) sharing a passage is not boilerplate
    common = '공동행위의 합의는 명시적 합의뿐 아니라 묵시적인 합의까지도 포함하는 것이므로 사업자 사이의 의사 연결이 있으면 족하다'
    items = [_item('T1', f'의결2099-{n:03d}', 'test', f'{FACTS_C} {common} {n}번', {'articles': ['40-1-8']})
             for n in (3, 4, 5)]
    _write(tree / 'docs' / 'notes.md', f'인용\n{common}\n')
    split_path = tree / 'data' / 'splits' / 'v0.json'
    split = json.loads(split_path.read_text(encoding='utf-8'))

    def fragments(units, texts=None):
        split_path.write_text(json.dumps({**split, 'units': units}, ensure_ascii=False), encoding='utf-8')
        return [p for p in release.check_tree(tree, items if texts is None else items[:1], drop={B}, secrets={},
                                              test_texts=texts or {}) if 'test_fragment' in p]

    one_unit = [['의결2099-003', '의결2099-004', '의결2099-005']]
    two_units = [['의결2099-003', '의결2099-004'], ['의결2099-005']]
    assert fragments(one_unit) == ['docs/notes.md:2 test_fragment:T1-2099-003-r01']
    assert fragments(two_units) == []
    texts = {f'의결2099-{n:03d}': f'판단 {common}' for n in (3, 4, 5)}
    assert fragments(one_unit, texts) == ['docs/notes.md:2 test_fragment:T1-2099-003-r01']
    assert fragments(two_units, texts) == []
    split_path.write_text(json.dumps(split, ensure_ascii=False), encoding='utf-8')
    (tree / 'docs' / 'notes.md').unlink()


def test_release_check_reads_the_test_decision_texts_when_the_corpus_is_there(tmp_path):
    corpus = tmp_path / 'decisions.jsonl'
    corpus.write_text(json.dumps({'decision_no': '의결2099-003', 'text': '가 나\n다'}, ensure_ascii=False) + '\n'
                      + json.dumps({'decision_no': '의결2099-004', 'text': '라'}, ensure_ascii=False) + '\n', encoding='utf-8')
    assert release.load_test_texts({'의결2099-003'}, corpus) == {'의결2099-003': '가 나\n다'}
    assert release.load_test_texts({'의결2099-003'}, tmp_path / 'none.jsonl') == {}


def test_manifest_states_the_share_of_development_items_removed(src, tmp_path):
    out = tmp_path / 'release'
    release.export(out, drop={B}, run_ids=[RUN], src=src, tracked=TRACKED)
    manifest = json.loads((out / 'data' / 'items' / 'v0' / 'manifest.json').read_text(encoding='utf-8'))
    # the fixture's development T1 items: A (kept) and B (removed)
    assert manifest['removed_dev_items'] == {'items': 1, 'of': 2, 'share': '50.0%', 'stop_above': '15%'}


def _named_source(src):
    """Item A of the source names a person the public text left unmasked, once across a line break, and the run
    saved a response to it that quotes the name; the row's hashes are the as-run ones."""
    shutil.copytree(Path(release.__file__).parent, src / 'kab', dirs_exist_ok=True, ignore=shutil.ignore_patterns('__pycache__'))
    a = _item('T1', A, 'dev', FACTS_A + ' 가상전기 직원 김가상은 홍\n길동과 통화하였다.', {'articles': ['40-1-8']})
    b = _item('T1', B, 'dev', FACTS_B, {'articles': ['40-1-8']})
    _jsonl(src / 'data' / 'items' / 'v0' / 'T1.jsonl', [asdict(a), asdict(b)])
    _jsonl(src / 'data' / 'items' / 'v0_derived' / 'rerun' / 'T1.jsonl',
           [dict(asdict(a), item_id=f'{a.item_id}~rerun', meta=dict(a.meta, base_item_id=a.item_id, item_set='rerun'))])
    manifest = src / 'data' / 'runs' / RUN / 'manifest.json'
    manifest.write_text(json.dumps(dict(json.loads(manifest.read_text(encoding='utf-8')), model_id='claude-haiku-5-5',
                                        template_hash=eval_prompts.template_hash())), encoding='utf-8')
    row = dict(_row(a, raw='{"articles": ["40-1-8"]} 김가상'), model_id='claude-haiku-5-5', parsed={'note': '김가상'})
    row.update(eval_run._fingerprints(eval_run._sha256(a.input), eval_run.prompt_for_row(row, a)))
    _jsonl(src / 'data' / 'runs' / RUN / 'results.jsonl', [row])
    (src / 'data' / 'runs' / RUN / 'rescored.jsonl').unlink()
    _git_tracked(src)
    return a, row


def test_export_masks_names_the_source_left_unmasked_and_keeps_the_as_run_hashes(src, tmp_path):
    a, row = _named_source(src)
    out = tmp_path / 'masked_names'
    release.export(out, drop={B}, run_ids=[RUN], src=src, tracked=TRACKED, mask={A: ['김가상', '홍길동']})
    [item] = _lines(out / 'data' / 'items' / 'v0' / 'T1.jsonl')
    assert item['input']['facts'] == a.input['facts'].replace('김가상', '○○○').replace('홍\n길동', '○\n○○')
    assert item['meta']['masked_after_run'] is True
    assert item['meta']['input_sha256_as_run'] == row['input_sha256']
    assert item['meta']['prompt_sha256_as_run'] == [row['prompt_sha256']]
    [copy] = _lines(out / 'data' / 'items' / 'v0_derived' / 'rerun' / 'T1.jsonl')
    assert '김가상' not in copy['input']['facts'] and copy['meta']['masked_after_run'] is True
    [saved] = _lines(out / 'data' / 'runs' / RUN / 'results.jsonl')
    assert saved['raw'].endswith('○○○') and saved['parsed'] == {'note': '○○○'}
    assert (saved['input_sha256'], saved['prompt_sha256']) == (row['input_sha256'], row['prompt_sha256'])
    assert eval_run.current_prompt(saved, {item['item_id']: Item(**item)}) is not None
    manifest = json.loads((out / 'data' / 'items' / 'v0' / 'manifest.json').read_text(encoding='utf-8'))
    # the v0 row and its re-run copy are masked; the run saved one response, to the v0 row, and it quotes a name
    assert manifest['names_masked_at_export'] == {
        'decisions': 1, 'names': 2, 'item_rows': 2, 'v0_item_rows': 1, 'item_rows_by_set': {'v0': 1, 'rerun': 1},
        'item_rows_with_saved_responses': 1, 'saved_responses_to_masked_rows': 1, 'response_rows': 1}
    assert [rel for rel in release.files_with_names(out, ['김가상', '홍길동']) if rel.startswith('data/')] == []


def test_check_tree_finds_a_forbidden_name_across_a_line_break(tree):
    _write(tree / 'docs' / 'notes.md', '가상\n나라와 다\n라마\n')
    _write(tree / 'docs' / 'notes.jsonl', json.dumps({'text': '다\n라마는'}, ensure_ascii=False) + '\n')
    problems = _check(tree, names=['가상나라', '다라마'])
    assert {'docs/notes.md:1 forbidden_name#0', 'docs/notes.md:2 forbidden_name#1',
            'docs/notes.jsonl:1 forbidden_name#1'} <= set(problems)
    assert sorted(release.files_with_names(tree, ['다라마'])) == ['docs/notes.jsonl', 'docs/notes.md']


def test_a_two_letter_name_is_masked_and_found_only_as_a_word_of_its_own(tree):
    text = '상진 최○○ 홍길 김○○ 진술조서. 홍길은 왔다. 홍길동, 남궁홍길, 홍 길, 홍\n길은 다른 글이다.'
    assert release._mask_names(text, ['홍길']) == text.replace('홍길 김', '○○ 김').replace('홍길은 왔', '○○은 왔')
    _write(tree / 'docs' / 'word.md', '진술조서: 홍길동, 남궁홍길, 홍 길\n')
    _write(tree / 'docs' / 'name.md', '앞줄\n상진 최○○ 홍길 김○○ 진술조서\n')
    _write(tree / 'docs' / 'name.jsonl', json.dumps({'text': '진술\n홍길은'}, ensure_ascii=False) + '\n')
    problems = _check(tree, names=['홍길'])
    assert {'docs/name.md:2 forbidden_name#0', 'docs/name.jsonl:1 forbidden_name#0'} <= set(problems)
    assert not [problem for problem in problems if problem.startswith('docs/word.md')]
    assert sorted(release.files_with_names(tree, ['홍길'])) == ['docs/name.jsonl', 'docs/name.md']


def test_mask_list_fails_closed(tmp_path):
    with pytest.raises(ValueError):
        release.load_mask_names(tmp_path)
    _write(tmp_path / release.MASK_FILE, json.dumps({A: ['김가상']}, ensure_ascii=False))
    assert release.load_mask_names(tmp_path) == {A: ['김가상']}
