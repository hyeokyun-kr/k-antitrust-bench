"""Freeze the IDs and inputs of the test population."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from . import grader, paths
from .items import Item, load_split


LOCK_PATH = paths.DATA / 'splits' / 'v0_test_lock.json'


class TestLocked(Exception):
    """The test set has no lock."""


class TestChanged(Exception):
    """The test set or the planned inputs no longer match the lock."""


def _sha256(value) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()


def _item_hash(item: Item) -> str:
    return _sha256({'item_id': item.item_id, 'input': item.input})


def answers_sha256(items: list[Item]) -> str:
    """One SHA-256 over every test item's answer, keyed and sorted by item ID (the answers lock of the release;
    the input lock, make_lock, does not cover answers)."""
    return _sha256({item.item_id: item.answer for item in sorted(items, key=lambda item: item.item_id)})


def make_lock(items: list[Item]) -> dict:
    """Hash the full test population before applying task, length or sample filters."""
    hashes = {item.item_id: _item_hash(item) for item in sorted(items, key=lambda item: item.item_id)}
    if len(hashes) != len(items):
        raise TestChanged('시험 세트에 같은 문항 ID가 두 번 들어 있습니다.')
    return {'items': hashes, 'sha256': _sha256(hashes)}


def _read_lock(path: Path | None = None) -> dict:
    try:
        return json.loads((LOCK_PATH if path is None else path).read_text(encoding='utf-8'))
    except FileNotFoundError:
        raise TestLocked('시험 세트 잠금 없음') from None
    except (ValueError, RecursionError):
        raise TestChanged('시험 세트 잠금 파일을 읽을 수 없습니다.') from None


def _check(items: list[Item], lock: dict) -> None:
    if make_lock(items) != lock:
        raise TestChanged('잠금에 기록된 시험 세트 문항과 현재 문항이 다릅니다.')


def check(items: list[Item]) -> None:
    _check(items, _read_lock())


def _load_test_items(splits: dict[str, str] | None = None, *, data_dir: Path | None = None) -> list[Item]:
    if splits is None:
        splits = (load_split() if data_dir is None else load_split(data_dir / 'splits' / 'v0.json'))['split']
    items = grader.iter_items() if data_dir is None else grader.iter_items(data_dir / 'items' / 'v0')
    return [item for item in items
            if splits.get(item.decision_no) == 'test' and item.meta.get('split') == 'test']


def load_checked_items(splits: dict[str, str] | None = None, *, data_dir: Path | None = None) -> list[Item]:
    if data_dir is None:
        lock = _read_lock()
        items = _load_test_items(splits)
    else:
        lock = _read_lock(data_dir / 'splits' / LOCK_PATH.name)
        items = _load_test_items(splits, data_dir=data_dir)
    _check(items, lock)
    return items


def check_selection(items: list[Item], splits: dict[str, str]) -> None:
    """Validate the full population and then the inputs actually being used."""
    population = {item.item_id: item for item in load_checked_items(splits)}
    for item in items:
        current = population.get(item.item_id)
        if (current is None or item.task != current.task or item.decision_no != current.decision_no
                or item.meta.get('split') != 'test' or _item_hash(item) != _item_hash(current)):
            raise TestChanged('평가에 쓰려는 시험 세트 문항이 잠금과 다릅니다.')


def write_lock(force: bool = False) -> dict:
    exists_message = '시험 세트 잠금 파일이 이미 있습니다. 다시 잠그려면 --write --force를 사용하세요.'
    if not force and LOCK_PATH.exists():
        raise FileExistsError(exists_message)

    items = _load_test_items()
    if not items:
        raise ValueError('잠글 시험 세트 문항이 없습니다.')
    lock = make_lock(items)
    with TemporaryDirectory(dir=LOCK_PATH.parent) as directory:
        temporary = Path(directory) / LOCK_PATH.name
        temporary.write_text(json.dumps(lock, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        if force:
            temporary.replace(LOCK_PATH)
        else:
            # Install the complete file without overwriting a concurrent writer's lock.
            try:
                LOCK_PATH.hardlink_to(temporary)
            except FileExistsError:
                raise FileExistsError(exists_message) from None
    return lock
