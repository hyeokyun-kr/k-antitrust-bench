"""Store development-only item sets alongside the original benchmark items."""

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from . import grader, paths
from .items import ITEMS_DIR, TASKS, Item

BASE = 'v0'
SET_NAMES = ('names', 'dates', 'numbers', 'all', 'rerun', 'rules_real', 'rules_fictional', 'mem')
DERIVED_DIR = paths.DATA / 'items' / 'v0_derived'
# Answer keys each set's change rewrites (refresh_gold keeps them); every other answer key is the base item's.
GOLD_KEPT = {'rerun': {}, 'names': {}, 'numbers': {}, 'dates': {'T2': ('start', 'end')},
             'all': {'T2': ('start', 'end')}}


def derive_id(base_id: str, set_name: str) -> str:
    return f'{base_id}~{set_name}'


def split_id(item_id: str) -> tuple[str, str]:
    base_id, sep, set_name = item_id.rpartition('~')
    return (base_id, set_name) if sep else (item_id, BASE)


def derived_item(base: Item, set_name: str, *, input: dict, answer: dict, record: dict) -> Item:
    if base.meta.get('split') != 'dev':
        raise ValueError('개발 세트 문항만 바꿀 수 있습니다.')
    meta = dict(base.meta, base_item_id=base.item_id, item_set=set_name, perturb=record)
    return replace(base, item_id=derive_id(base.item_id, set_name), input=input, answer=answer, meta=meta)


def _set_dir(set_name: str) -> Path:
    if set_name not in SET_NAMES:
        raise ValueError('알 수 없는 파생 문항 묶음입니다.')
    return DERIVED_DIR / set_name


def set_manifest_path(set_name: str) -> Path:
    return _set_dir(set_name) / 'manifest.json'


def write_set(set_name: str, items: list[Item], stats: dict, *, manifest_extra: dict | None = None) -> Path:
    folder = _set_dir(set_name)
    by_task = defaultdict(list)
    for item in items:
        if item.meta.get('split') != 'dev':
            raise ValueError('파생 문항 묶음에는 개발 세트 문항만 저장할 수 있습니다.')
        if not item.task.isalnum():
            raise ValueError('과제 이름을 문항 파일 이름으로 쓸 수 없습니다.')
        by_task[item.task].append(item)
    base_hash = hashlib.sha256((ITEMS_DIR / 'manifest.json').read_bytes()).hexdigest()

    # Serialize every file before replacing an existing set, then publish the manifest last.
    DERIVED_DIR.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=DERIVED_DIR) as temp:
        stage = Path(temp)
        for task, members in by_task.items():
            with (stage / f'{task}.jsonl').open('w', encoding='utf-8') as out:
                for item in members:
                    out.write(json.dumps(asdict(item), ensure_ascii=False) + '\n')
        manifest = dict(created_at=datetime.now(timezone.utc).isoformat(),
                        base_items_manifest_sha256=base_hash, stats=stats,
                        items_by_task={task: len(members) for task, members in sorted(by_task.items())})
        manifest.update(manifest_extra or {})
        (stage / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        folder.mkdir(exist_ok=True)
        for path in sorted(stage.glob('*.jsonl')):
            path.replace(folder / path.name)
        for path in folder.glob('*.jsonl'):
            if path.stem not in by_task:
                path.unlink()
        (stage / 'manifest.json').replace(folder / 'manifest.json')
    return folder


def check_base_counts(base_items: dict[str, Item]) -> None:
    """Stop unless the base items read match the base manifest's count of every task (independent review): a
    missing or partly written base task file would otherwise look like base items removed one by one, and
    refresh_gold would drop every derived item of that task. Items removed on purpose are not in the base
    manifest's counts either, so they pass."""
    tasks = json.loads((ITEMS_DIR / 'manifest.json').read_text(encoding='utf-8')).get('tasks')
    if not tasks:
        raise ValueError('원래 문항 manifest에 과제별 문항 수(tasks)가 없어 정답을 다시 받지 않습니다.')
    read = Counter(item.task for item in base_items.values())
    wrong = {task: (tasks.get(task, {}).get('items', 0), read.get(task, 0)) for task in {*tasks, *read}
             if tasks.get(task, {}).get('items', 0) != read.get(task, 0)}
    if wrong:
        shown = ', '.join(f'{task} {want:,}→{got:,}' for task, (want, got) in sorted(wrong.items()))
        raise ValueError(f'원래 문항 수가 manifest와 다릅니다(과제 manifest 수→읽은 수: {shown}). 원래 문항 파일이 '
                         '빠졌거나 덜 쓰였을 수 있어 정답을 다시 받지 않습니다. kab items를 다시 돌려 주세요.')


def check_set_counts(set_name: str) -> list[Item]:
    """The stored items of a set, after checking that the task files read give the count of every task the
    set's manifest recorded (items_by_task) - before any item whose base item is gone is dropped (independent review
    2). A missing or partly read derived task file would otherwise come out as a smaller set. Stops when the
    manifest has no per-task counts (a set written before per-task counts were kept: derive it again)."""
    manifest = json.loads(set_manifest_path(set_name).read_text(encoding='utf-8'))
    want = manifest.get('items_by_task')
    if not isinstance(want, dict):
        raise ValueError(f'{set_name} 묶음 manifest에 과제별 문항 수(items_by_task)가 없어 정답을 다시 받지 않습니다.')
    items = load_set(set_name)
    read = Counter(item.task for item in items)
    wrong = {task: (want.get(task, 0), read.get(task, 0)) for task in {*want, *read}
             if want.get(task, 0) != read.get(task, 0)}
    if wrong:
        shown = ', '.join(f'{task} {n:,}→{got:,}' for task, (n, got) in sorted(wrong.items()))
        raise ValueError(f'{set_name} 묶음 문항 수가 manifest와 다릅니다(과제 manifest 수→읽은 수: {shown}). 파생 문항 '
                         '파일이 빠졌거나 덜 읽혔을 수 있어 정답을 다시 받지 않습니다.')
    return items


def refresh_gold(set_name: str, base_items: dict[str, Item]) -> dict:
    """Take the gold of a stored set again from the current base items, keeping its items.

    For sets whose change never touches the gold (rerun, names, numbers) or touches only the T2 dates (dates,
    all = names and dates): the answer is the base item's with the keys in GOLD_KEPT kept, and the meta is the
    base item's plus the set's own keys, as derived_item builds them. The inputs, ids and dates of the items stay as they are, so the
    set needs no new derivation when only the gold changed (a new derivation can drop items when the
    derivation rules changed since). Items whose base item is gone are dropped, after check_base_counts
    showed the base items are all there and check_set_counts that the set's own files read whole. The
    manifest keeps the creation stats and adds the current count of each task (items_by_task) and every
    refresh (gold_refresh_history; gold_refreshed = the last)."""
    if set_name not in GOLD_KEPT:
        raise ValueError(f'정답을 다시 받을 수 없는 묶음입니다: {set_name} (가능: {", ".join(GOLD_KEPT)})')
    check_base_counts(base_items)
    stored = check_set_counts(set_name)
    manifest = json.loads(set_manifest_path(set_name).read_text(encoding='utf-8'))
    counts = Counter(items=0, answer_changed=0, meta_changed=0, base_missing=0)
    out = []
    for item in stored:
        base = base_items.get(item.meta.get('base_item_id'))
        if base is None:
            counts['base_missing'] += 1
            continue
        keep = GOLD_KEPT[set_name].get(item.task, ())
        answer = {**base.answer, **{key: item.answer[key] for key in keep if key in item.answer}}
        meta = dict(base.meta, base_item_id=base.item_id, item_set=set_name, perturb=item.meta.get('perturb'))
        counts['items'] += 1
        counts['answer_changed'] += answer != item.answer
        counts['meta_changed'] += meta != item.meta
        out.append(replace(item, answer=answer, meta=meta))
    refreshed = dict(counts, at=datetime.now(timezone.utc).isoformat())
    history = manifest.get('gold_refresh_history') or [r for r in (manifest.get('gold_refreshed'),) if r]
    write_set(set_name, out, manifest.get('stats', {}),
              manifest_extra={'created_at': manifest.get('created_at'), 'gold_refreshed': refreshed,
                              'gold_refresh_history': [*history, refreshed]})
    return dict(counts)


def load_set(set_name: str, *, tasks=None) -> list[Item]:
    folder = _set_dir(set_name)
    selected = None if tasks is None else set(tasks)
    available = sorted(path.stem for path in folder.glob('*.jsonl') if selected is None or path.stem in selected)
    return list(grader.iter_items(items_dir=folder, tasks=available, include_excluded=True))


def items_for_manifest(manifest: dict, *, tasks=None, include_excluded=False) -> dict[str, Item]:
    set_name = manifest.get('item_set', BASE)
    if set_name == BASE:
        items = grader.iter_items(items_dir=ITEMS_DIR, tasks=TASKS if tasks is None else tasks,
                                  include_excluded=include_excluded)
    else:
        items = load_set(set_name, tasks=tasks)
    return {item.item_id: item for item in items if include_excluded or not item.meta.get('excluded_by_review')}
