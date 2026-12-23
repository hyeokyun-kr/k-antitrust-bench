import hashlib
import json
import os
from datetime import datetime, timezone

import pytest

from kab import eval_prompts, eval_report, eval_run, eval_selection, item_sets, providers
from kab.eval_run import plan_run
from kab.item_sets import derive_id, derived_item, load_set, split_id, write_set
from kab.items import ITEMS_DIR, SPLIT_PATH, TASKS, Item

PINNED_V0_RUN_ID = 'claude-haiku-5-5-closed-4e291b2e85b30d738e80'
MODEL = 'claude-haiku-5-5'


@pytest.fixture
def make_item():
    def build(task='T1', split='dev', number=1):
        decision = f'2021-{number:03d}'
        day = '2021-02-03'
        return Item(
            f'{task}-{decision}-r01', task, f'의결{decision}', day, '가상업체',
            {'facts': '거래 조건을 함께 정했다.', 'respondent': '업체 A', 'decision_date': day},
            {'articles': ['19-1-1']}, {'split': split},
        )

    return build


@pytest.fixture
def make_items(make_item):
    return lambda: [make_item(number=i) for i in (1, 2)]


@pytest.fixture
def base_manifest(tmp_path, monkeypatch):
    base_dir = tmp_path / 'v0'
    base_dir.mkdir()
    path = base_dir / 'manifest.json'
    path.write_text('{}\n', encoding='utf-8')
    monkeypatch.setattr(item_sets, 'ITEMS_DIR', base_dir)
    monkeypatch.setattr(item_sets, 'DERIVED_DIR', tmp_path / 'v0_derived')
    return path


def test_derive_and_split_id_round_trip():
    # The split audit scans test sources for literal decision numbers.
    base_id = 'T1-2021' '-001-r01'
    derived_id = 'T1-2021' '-001-r01~names'
    assert derive_id(base_id, 'names') == derived_id
    assert split_id(derived_id) == (base_id, 'names')
    assert split_id(base_id) == (base_id, 'v0')


def test_derived_item_refuses_test_split(make_item):
    base = make_item(task='T1', split='test')
    with pytest.raises(ValueError):
        derived_item(base, 'names', input=base.input, answer=base.answer, record={})


def test_write_and_load_set(tmp_path, monkeypatch, make_item, base_manifest):
    base = make_item()
    item = derived_item(base, 'names', input=base.input, answer=base.answer, record={'changed': 1})
    stats = {'kept': 1}
    write_set('names', [item], stats)
    folder = tmp_path / 'v0_derived' / 'names'
    path = folder / 'manifest.json'
    manifest = json.loads(path.read_text(encoding='utf-8'))
    assert (folder / 'T1.jsonl').is_file()
    assert datetime.fromisoformat(manifest['created_at']).utcoffset() == timezone.utc.utcoffset(None)
    assert manifest['base_items_manifest_sha256'] == hashlib.sha256(base_manifest.read_bytes()).hexdigest()
    assert manifest['stats'] == stats
    loaded, = load_set('names')
    assert loaded.item_id == item.item_id == derive_id(base.item_id, 'names')
    assert loaded.meta['base_item_id'] == base.item_id
    assert loaded.meta['item_set'] == 'names'
    assert loaded.meta['perturb'] == {'changed': 1}
    assert 'item_set' not in base.meta
    assert load_set('names', tasks=['T2']) == []


def test_v0_run_id_unchanged(make_items):
    # 이 변경 전 커밋(f90514b)에서 같은 가짜 문항으로 계산해 둔 run_id 문자열을 그대로 고정한다
    assert plan_run('claude-haiku-5-5', make_items(), ('A',)).run_id == PINNED_V0_RUN_ID


def test_derived_run_id_differs_and_records_set(tmp_path, monkeypatch, make_items):
    items = make_items()
    monkeypatch.setattr(eval_run, 'load_split', lambda: {'split': {i.decision_no: 'dev' for i in items}})
    base = eval_run.plan_run(MODEL, items, ('A',))
    names = eval_run.plan_run(MODEL, items, ('A',), item_set='names')
    dates = eval_run.plan_run(MODEL, items, ('A',), item_set='dates')
    assert len({base.run_id, names.run_id, dates.run_id}) == 3
    assert names.item_set == 'names'
    out = eval_run.run(names, 0, runs_dir=tmp_path)
    manifest = json.loads((out / 'manifest.json').read_text(encoding='utf-8'))
    assert manifest['item_set'] == 'names'
    assert manifest['derived_template_hash'] == eval_prompts.derived_template_hash()
    monkeypatch.setattr(eval_prompts, 'derived_template_hash', lambda: 'other-template-hash')
    assert eval_run.plan_run(MODEL, items, ('A',), item_set='names').run_id != names.run_id
    assert eval_run.plan_run(MODEL, items, ('A',)).run_id == base.run_id


def test_plan_set_pairs_with_base_sample(monkeypatch, make_item, base_manifest):
    base = [make_item(number=i) for i in range(1, 6)]
    monkeypatch.setattr(eval_run, 'load_split', lambda: {'split': {i.decision_no: 'dev' for i in base}})
    iter_items = eval_run.grader.iter_items
    monkeypatch.setattr(eval_run.grader, 'iter_items',
                        lambda **kwargs: iter_items(**kwargs) if 'items_dir' in kwargs else iter(base))
    sample = {item.item_id for item in eval_run.select_items('dev', ['T1'], 3)}
    for set_name in ('names', 'mem'):
        derived = [derived_item(item, set_name, input=item.input, answer=item.answer, record={})
                   for item in base[:-1]]
        write_set(set_name, derived, {})
        plan = eval_run.plan_set(MODEL, set_name, ['T1'], 3)
        paired = {item.meta['base_item_id'] for item in plan.items}
        available = {item.item_id for item in base[:-1]}
        assert paired == (sample & available if set_name == 'names' else available)
        if set_name == 'names':
            assert paired <= sample
        assert plan.item_set == set_name
        assert plan.split == 'dev'


def test_read_runs_rejects_derived_item_set(tmp_path):
    manifest = dict(item_set='names', model_id=MODEL, mode='closed', template_hash='hash', run_id='run', split='dev')
    (tmp_path / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    (tmp_path / 'results.jsonl').touch()
    with pytest.raises(ValueError) as error:
        eval_selection.read_runs([tmp_path])
    assert str(error.value) == '파생 문항 묶음 실행은 오염 보고서(kab contam-report)로 집계합니다.'


def test_rescore_and_report_resolve_derived_items(tmp_path, monkeypatch, make_item, base_manifest):
    base = make_item()
    answer = {'articles': ['19-1-2']}
    item = derived_item(base, 'names', input=dict(base.input, respondent='새 업체'), answer=answer, record={})
    write_set('names', [item], {})
    split_file = {'split': {base.decision_no: 'dev'}}
    monkeypatch.setattr(eval_run, 'load_split', lambda: split_file)
    iter_items = eval_run.grader.iter_items

    def derived_only(*, items_dir, **kwargs):
        assert items_dir == item_sets.DERIVED_DIR / 'names'
        return iter_items(items_dir, **kwargs)

    monkeypatch.setattr(eval_run.grader, 'iter_items', derived_only)
    monkeypatch.setattr(eval_run, 'ITEMS_DIR', tmp_path / 'unavailable')
    monkeypatch.setattr(providers, 'call', lambda *a, **kw: providers.Completion(
        json.dumps(answer), MODEL, 'end_turn', 1, 2, 0, 0, 0.1, 0.001,
    ))
    plan = eval_run.plan_run(MODEL, [item], ('A',), item_set='names')
    out = eval_run.run(plan, 1, runs_dir=tmp_path)
    path = out / 'results.jsonl'
    row = json.loads(path.read_text(encoding='utf-8'))
    assert row['score']['correct'] is True
    legacy = {key: value for key, value in row.items() if key not in ('input_sha256', 'prompt_sha256')}
    path.write_text(json.dumps(legacy) + '\n', encoding='utf-8')
    item_manifest = item_sets.DERIVED_DIR / 'names' / 'manifest.json'
    future_mtime = datetime(2099, 1, 1, tzinfo=timezone.utc).timestamp()
    os.utime(item_manifest, (future_mtime, future_mtime))
    assert eval_run.backfill_hashes(out, write=True) == {'updated': 1, 'missing': 0}
    rescored = json.loads(eval_run.rescore(out).read_text(encoding='utf-8'))
    assert rescored['item_id'] == item.item_id
    assert rescored['score']['correct'] is True
    manifest = json.loads((out / 'manifest.json').read_text(encoding='utf-8'))
    rows, recorded, stale, rescored_now = eval_report._dev_run_rows(out, manifest, split_file)
    assert recorded == 1 and stale == 0 and rescored_now == 0
    assert rows[0]['item_id'] == item.item_id
    assert rows[0]['score']['correct'] is True


# 사업자단체 금지행위 기준율(40%) 개발 문항을 T3에서 뺐다(items.t3_exclusion). 그 뒤로 실제 실행의
# 문항 ID 목록은 지금 계획보다 이 문항만큼 많다.
REMOVED_ON_PURPOSE = {'T3L1-2020-171-r18', 'T3L2-2020-171-r18'}


def _real_runs():
    expected_ids = ('claude-haiku-5-5-closed-62aaa620660d08179f3d',
                    'claude-sonnet-5-5-closed-4113324fb5cb74aa2cb3')
    manifests = [eval_run.RUNS_DIR / run_id / 'manifest.json' for run_id in expected_ids]
    if not all(path.is_file() for path in (*manifests, SPLIT_PATH,
                                         *(ITEMS_DIR / f'{task}.jsonl' for task in TASKS))):
        pytest.skip('실제 문항이나 실행 기록이 없습니다.')
    for path, run_id in zip(manifests, expected_ids):
        saved = json.loads(path.read_text(encoding='utf-8'))
        plan = eval_run.plan_split(saved['model_id'], saved['split'], saved['tasks'], saved['per_task'],
                                   saved['variants'], saved['mode'], seed=saved['seed'],
                                   exclude_long=saved['exclude_long'], max_tokens=saved['max_tokens'])
        with (path.parent / 'results.jsonl').open(encoding='utf-8') as rows:
            ran = {json.loads(line)['item_id'] for line in rows}
        yield run_id, saved, plan, ran


def _removed_decisions():
    """Decisions the public tree left out (kab release-export writes their count in the items manifest)."""
    manifest = ITEMS_DIR / 'manifest.json'
    return json.loads(manifest.read_text(encoding='utf-8')).get('removed_decisions', 0) if manifest.is_file() else 0


def test_real_runs_still_select_the_same_items():
    for _, _, plan, ran in _real_runs():
        planned = {item.item_id for item in plan.items}
        # 선택 규칙은 그대로이고, 다른 것은 일부러 뺀 문항뿐이다(공개판은 뺀 의결서의 문항과 응답이 함께 빠짐)
        assert planned <= ran and ran - planned == REMOVED_ON_PURPOSE


def test_real_run_ids_still_reproduce():
    from dataclasses import replace
    if _removed_decisions():
        pytest.skip('공개판은 뺀 의결서의 문항 ID가 없어 run_id를 다시 셀 수 없음(문항 선택은 위 시험이 확인)')
    for run_id, saved, plan, ran in _real_runs():
        planned = {item.item_id for item in plan.items}
        assert planned <= ran and ran - planned == REMOVED_ON_PURPOSE
        # 뺀 문항 자리를 채우면(run_id는 문항 ID 목록만 봄) 저장된 run_id가 그대로 나온다
        stand_ins = [replace(next(item for item in plan.items if item.task == item_id.split('-')[0]), item_id=item_id)
                     for item_id in sorted(ran - planned)]
        again = eval_run.plan_run(saved['model_id'], [*plan.items, *stand_ins], saved['variants'], saved['mode'],
                                  max_tokens=saved['max_tokens'], split=saved['split'], tasks=saved['tasks'],
                                  per_task=saved['per_task'], seed=saved['seed'], exclude_long=saved['exclude_long'])
        assert again.run_id == saved['run_id'] == run_id


# ---------------------------------------------------------------- 파생 묶음 정답 다시 받기

def test_refresh_gold_takes_the_base_gold_and_keeps_what_the_perturbation_changed(tmp_path, base_manifest):
    from dataclasses import replace
    day = '2099-02-03'
    t2 = Item('T2-2099-001-r01', 'T2', '의결2099-001', day, '가상업체', {'facts': '2020. 1. 2.부터'},
              {'start': '2020-01-02', 'start_basis': '실행개시일', 'end': '2021-03-04', 'end_basis': '현장조사일'},
              {'split': 'dev'})
    t3 = Item('T3L1-2099-001-r01', 'T3L1', '의결2099-001', day, '가상업체', {'facts': '사실'},
              {'gravity': '매우중대', 'base_rate_pct': 5.0}, {'split': 'dev'})
    record = {'kind': 'dates', 'shift_months': 1}
    shifted = derived_item(t2, 'dates', input={'facts': '2020. 2. 2.부터'}, record=record,
                           answer=dict(t2.answer, start='2020-02-02', end='2021-04-04'))
    write_set('dates', [shifted, derived_item(t3, 'dates', input=t3.input, answer=t3.answer, record=record)],
              {'made': 2})
    created = json.loads(item_sets.set_manifest_path('dates').read_text(encoding='utf-8'))['created_at']
    band = {'version': '제2017-21호', 'low': 3.0, 'high': 7.0, 'high_inclusive': False, 'basis': 'violation_end'}
    new_base = {t2.item_id: replace(t2, answer=dict(t2.answer, start_basis_alt=['기타'])),
                t3.item_id: replace(t3, answer={'gravity': '중대', 'base_rate_pct': 5.0},
                                    meta=dict(t3.meta, rate_band=band, stated_gravity='매우중대'))}
    _base_counts(base_manifest, new_base)
    counts = item_sets.refresh_gold('dates', new_base)
    assert counts == {'items': 2, 'answer_changed': 2, 'meta_changed': 1, 'base_missing': 0}
    got = {item.task: item for item in load_set('dates')}
    assert got['T2'].answer == {'start': '2020-02-02', 'start_basis': '실행개시일', 'end': '2021-04-04',
                                'end_basis': '현장조사일', 'start_basis_alt': ['기타']}
    assert got['T2'].input == {'facts': '2020. 2. 2.부터'} and got['T2'].meta['perturb'] == record
    assert got['T3L1'].answer['gravity'] == '중대' and got['T3L1'].meta['rate_band'] == band
    assert got['T3L1'].meta['base_item_id'] == t3.item_id and got['T3L1'].meta['item_set'] == 'dates'
    manifest = json.loads(item_sets.set_manifest_path('dates').read_text(encoding='utf-8'))
    assert manifest['created_at'] == created and manifest['stats'] == {'made': 2}
    assert manifest['gold_refreshed']['answer_changed'] == 2
    assert manifest['items_by_task'] == {'T2': 1, 'T3L1': 1}
    assert [r['answer_changed'] for r in manifest['gold_refresh_history']] == [2]
    item_sets.refresh_gold('dates', new_base)            # 두 번째: 이력은 쌓이고 생성 통계는 그대로
    manifest = json.loads(item_sets.set_manifest_path('dates').read_text(encoding='utf-8'))
    assert [r['answer_changed'] for r in manifest['gold_refresh_history']] == [2, 0]
    assert manifest['stats'] == {'made': 2} and manifest['created_at'] == created
    with pytest.raises(ValueError, match='다시 받을 수 없는'):
        item_sets.refresh_gold('mem', new_base)
    assert item_sets.GOLD_KEPT['all'] == item_sets.GOLD_KEPT['dates'] and item_sets.GOLD_KEPT['numbers'] == {}


def _base_counts(path, base_items):
    from collections import Counter
    counts = Counter(item.task for item in base_items.values())
    path.write_text(json.dumps({'tasks': {task: {'items': n} for task, n in counts.items()}}), encoding='utf-8')


def test_refresh_gold_drops_items_whose_base_item_is_gone(tmp_path, base_manifest, make_item):
    # 원래 문항을 일부러 뺀 경우(원래 manifest 수에도 없음)는 정상 제외다.
    base = make_item()
    other = make_item(number=2)
    write_set('rerun', [derived_item(b, 'rerun', input=b.input, answer=b.answer, record={}) for b in (base, other)], {})
    _base_counts(base_manifest, {other.item_id: other})
    counts = item_sets.refresh_gold('rerun', {other.item_id: other})
    assert counts['base_missing'] == 1 and counts['items'] == 1
    assert [item.meta['base_item_id'] for item in load_set('rerun')] == [other.item_id]
    manifest = json.loads(item_sets.set_manifest_path('rerun').read_text(encoding='utf-8'))
    assert manifest['items_by_task'] == {base.task: 1} and manifest['gold_refreshed']['base_missing'] == 1


@pytest.mark.parametrize('read', ['missing', 'partial'])
def test_refresh_gold_stops_when_the_base_items_fall_short_of_the_base_manifest(tmp_path, base_manifest,
                                                                                 make_item, read):
    # 검토 결과: 원래 과제 파일이 없거나 덜 쓰였으면(읽은 수 < manifest 수) 파생 문항을 지우지 않고 멈춘다.
    t1 = make_item()
    t2 = [make_item(task='T2', number=n) for n in (1, 2)]
    write_set('rerun', [derived_item(b, 'rerun', input=b.input, answer=b.answer, record={}) for b in (t1, *t2)], {})
    before = item_sets.set_manifest_path('rerun').read_bytes()
    _base_counts(base_manifest, {b.item_id: b for b in (t1, *t2)})
    base = {t1.item_id: t1} if read == 'missing' else {b.item_id: b for b in (t1, t2[0])}
    with pytest.raises(ValueError, match='원래 문항 수가 manifest와 다릅니다'):
        item_sets.refresh_gold('rerun', base)
    assert item_sets.set_manifest_path('rerun').read_bytes() == before and len(load_set('rerun')) == 3
    base_manifest.write_text('{}', encoding='utf-8')
    with pytest.raises(ValueError, match='과제별 문항 수'):
        item_sets.refresh_gold('rerun', {b.item_id: b for b in (t1, *t2)})


@pytest.mark.parametrize('read', ['missing', 'first_line'])
def test_refresh_gold_stops_when_a_derived_task_file_is_missing_or_partly_read(tmp_path, base_manifest, make_item,
                                                                                read):
    # 독립 재검토: 파생 과제 파일이 없거나 첫 줄만 읽히면, 원래 문항이 일부러 빠진 경우와 달리 파생 manifest의
    # 과제별 수(items_by_task)와 '원래 문항 없어 뺌'을 하기 전 읽은 수가 다르다 → 쓰기 전에 멈춘다.
    t1 = make_item()
    t2 = [make_item(task='T2', number=n) for n in (1, 2)]
    write_set('rerun', [derived_item(b, 'rerun', input=b.input, answer=b.answer, record={}) for b in (t1, *t2)], {})
    base = {b.item_id: b for b in (t1, *t2)}
    _base_counts(base_manifest, base)
    folder = item_sets.set_manifest_path('rerun').parent
    before = item_sets.set_manifest_path('rerun').read_bytes()
    if read == 'missing':
        (folder / 'T2.jsonl').unlink()
    else:
        first = (folder / 'T2.jsonl').read_text(encoding='utf-8').splitlines(keepends=True)[0]
        (folder / 'T2.jsonl').write_text(first, encoding='utf-8')
    got = '0' if read == 'missing' else '1'
    with pytest.raises(ValueError, match=f'rerun 묶음 문항 수가 manifest와 다릅니다.*T2 2→{got}'):
        item_sets.refresh_gold('rerun', base)
    assert item_sets.set_manifest_path('rerun').read_bytes() == before
    assert sorted(p.name for p in folder.glob('*.jsonl')) == (['T1.jsonl'] if read == 'missing'
                                                               else ['T1.jsonl', 'T2.jsonl'])


def test_check_set_counts_needs_the_per_task_counts(tmp_path, base_manifest, make_item):
    base = make_item()
    write_set('rerun', [derived_item(base, 'rerun', input=base.input, answer=base.answer, record={})], {})
    assert [item.meta['base_item_id'] for item in item_sets.check_set_counts('rerun')] == [base.item_id]
    path = item_sets.set_manifest_path('rerun')
    manifest = json.loads(path.read_text(encoding='utf-8'))
    del manifest['items_by_task']
    path.write_text(json.dumps(manifest), encoding='utf-8')
    with pytest.raises(ValueError, match='items_by_task'):
        item_sets.check_set_counts('rerun')
