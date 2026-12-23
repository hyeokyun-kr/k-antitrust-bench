import json
from dataclasses import replace

import pytest

from kab import cli, eval_run, testlock
from kab.eval_run import select_items
from kab.items import Item
from kab.testlock import check, make_lock


def fixture_test_items():
    return [
        Item(f"{task}-test", task, "가상 의결", "2026-01-08", "가상회사",
             {"facts": "가상 입찰", "respondent": "가상회사", "decision_date": "2026-01-08"},
             {"fixture": "가상 정답"}, {"split": "test", "long": task == "T2"})
        for task in ("T1", "T2")
    ]


def fixture_locked_population(tmp_path, monkeypatch):
    items = fixture_test_items()
    path = tmp_path / "lock.json"
    monkeypatch.setattr(testlock, "LOCK_PATH", path)
    path.write_text(json.dumps(make_lock(items)), encoding="utf-8")
    monkeypatch.setattr(eval_run, "load_split", lambda: {"split": {items[0].decision_no: "test"}})
    monkeypatch.setattr(eval_run.grader, "iter_items", lambda **kwargs: iter(items))
    return items


def test_eval_refuses_test_split_without_lock(tmp_path, monkeypatch):
    from kab.testlock import TestLocked

    monkeypatch.setattr(testlock, "LOCK_PATH", tmp_path / "lock.json")
    with pytest.raises(TestLocked):
        select_items("test", ["T1"], per_task=5)


def test_lock_detects_changed_items(tmp_path, monkeypatch):
    from kab.testlock import TestChanged

    items = fixture_test_items(); monkeypatch.setattr(testlock, "LOCK_PATH", tmp_path / "lock.json")
    (tmp_path / "lock.json").write_text(json.dumps(make_lock(items)), encoding="utf-8")
    items[0].input["facts"] += "!"
    with pytest.raises(TestChanged):
        check(items)


def test_lock_has_no_answers():
    lock = make_lock(fixture_test_items())
    assert "answer" not in json.dumps(lock, ensure_ascii=False)


def test_lock_is_stable_across_item_and_input_key_order():
    items = fixture_test_items()
    reordered = [replace(item, input=dict(reversed(list(item.input.items()))), answer={"different": True})
                 for item in reversed(items)]
    assert make_lock(items) == make_lock(reordered)


def test_selection_checks_unrequested_long_items_before_sampling(tmp_path, monkeypatch):
    items = fixture_locked_population(tmp_path, monkeypatch)
    assert select_items("test", ["T1"], per_task=1) == items[:1]
    items[1].input["facts"] += "!"
    with pytest.raises(testlock.TestChanged):
        select_items("test", ["T1"], per_task=1)


def test_run_rechecks_test_population_and_plan_input(tmp_path, monkeypatch):
    items = fixture_locked_population(tmp_path, monkeypatch)
    monkeypatch.setattr(eval_run, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(eval_run.providers, "call", lambda *args, **kwargs: pytest.fail("API 호출"))
    model = "claude-haiku-5-5"
    plan = eval_run.plan_run(model, [replace(items[0], input={**items[0].input})])
    assert eval_run.run(plan, 0, workers=1).is_dir()
    plan.items[0].input["facts"] += "!"
    with pytest.raises(testlock.TestChanged):
        eval_run.run(plan, 0, workers=1)
    plan.items[0].input["facts"] = items[0].input["facts"]
    items.pop()
    with pytest.raises(testlock.TestChanged):
        eval_run.run(plan, 0, workers=1)


def test_cli_check_reports_missing_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(testlock, "LOCK_PATH", tmp_path / "lock.json")
    with pytest.raises(SystemExit, match="잠금 없음") as error:
        cli.main(["test-lock", "--check"])
    assert error.value.code != 0


@pytest.fixture
def writable_test_items(tmp_path, monkeypatch):
    items = fixture_test_items()
    monkeypatch.setattr(testlock, "LOCK_PATH", tmp_path / "lock.json")
    monkeypatch.setattr(testlock, "_load_test_items", lambda: items)
    return items


def test_cli_write_refuses_to_replace_existing_lock(writable_test_items):
    assert cli.main(["test-lock", "--write"]) == 0
    original = testlock.LOCK_PATH.read_bytes()
    writable_test_items[0].input["facts"] += "!"

    with pytest.raises(SystemExit, match="잠금 파일이 이미 있습니다.*--force") as error:
        cli.main(["test-lock", "--write"])
    assert error.value.code != 0
    assert testlock.LOCK_PATH.read_bytes() == original
    with pytest.raises(testlock.TestChanged):
        check(writable_test_items)


def test_cli_write_force_replaces_existing_lock(writable_test_items):
    assert cli.main(["test-lock", "--write"]) == 0
    original = testlock.LOCK_PATH.read_bytes()
    writable_test_items[0].input["facts"] += "!"

    assert cli.main(["test-lock", "--write", "--force"]) == 0
    assert testlock.LOCK_PATH.read_bytes() != original
    check(writable_test_items)
