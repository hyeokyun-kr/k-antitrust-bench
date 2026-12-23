import hashlib
import subprocess
import sys
from pathlib import Path

import pytest

from kab import eval_prompts, paths

REPO = Path(__file__).resolve().parent.parent
NAMES = ('T1', 'T2', 'T3', 'T4', 'T5', 'common')


def test_help_runs():
    r = subprocess.run([sys.executable, '-m', 'kab', '--help'], cwd=REPO, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_source_root_requires_env(monkeypatch):
    monkeypatch.delenv('KAB_SOURCE_ROOT', raising=False)
    with pytest.raises(SystemExit) as e:
        paths.source_root()
    assert 'KAB_SOURCE_ROOT' in str(e.value)
    monkeypatch.setenv('KAB_SOURCE_ROOT', '/x/y')
    assert paths.source_root() == Path('/x/y')


def _fake_archive(tmp_path, monkeypatch):
    files = {n: f'## {n}\nbody {n}\n'.encode() for n in NAMES}
    digest = hashlib.sha256(b''.join(files[n] for n in NAMES)).hexdigest()
    folder = tmp_path / digest
    folder.mkdir()
    for n, b in files.items():
        (folder / f'{n}.md').write_bytes(b)
    monkeypatch.setattr(eval_prompts, '_ARCHIVE', tmp_path)
    eval_prompts._historical_templates.cache_clear()
    return digest, folder


def test_archived_templates_without_git(tmp_path, monkeypatch):
    digest, folder = _fake_archive(tmp_path, monkeypatch)
    got = eval_prompts.templates_for_run({'template_hash': digest, 'git_commit': '0000000'})
    assert set(got) == set(NAMES)
    (folder / 'T1.md').write_bytes(b'changed')
    eval_prompts._historical_templates.cache_clear()
    with pytest.raises(ValueError):
        eval_prompts.templates_for_run({'template_hash': digest, 'git_commit': '0000000'})


def test_shipped_archives_match_hash():
    for d in (REPO / 'kab' / 'prompts' / 'eval_archive').iterdir():
        digest = hashlib.sha256(b''.join((d / f'{n}.md').read_bytes() for n in NAMES)).hexdigest()
        assert digest == d.name


def test_working_file_commands_say_what_is_missing_in_a_fresh_clone(tmp_path):
    # a copy of the code without the working files (data/work/ is not in the public tree): one line, no traceback
    import shutil
    shutil.copytree(REPO / 'kab', tmp_path / 'kab', ignore=shutil.ignore_patterns('__pycache__'))
    env = {'PATH': '/usr/bin:/bin', 'PYTHONDONTWRITEBYTECODE': '1'}
    for command in ('build-copy', 'items', 'split'):
        r = subprocess.run([sys.executable, '-m', 'kab', command], cwd=tmp_path, env=env, capture_output=True, text=True)
        assert r.returncode != 0, command
        assert 'Traceback' not in r.stderr, command
        lines = r.stderr.strip().splitlines()
        assert len(lines) == 1 and '공개판에 없는 작업 파일' in lines[0] and 'data/work/' in lines[0], (command, lines)
        assert str(tmp_path) not in lines[0]            # the path is shown relative to the repository


def test_audit_and_framing_commands_say_what_is_missing_in_a_fresh_clone(tmp_path):
    # commands that catch their own file errors still end in the one-line message, with no local path
    import shutil
    shutil.copytree(REPO / 'kab', tmp_path / 'kab', ignore=shutil.ignore_patterns('__pycache__'))
    env = {'PATH': '/usr/bin:/bin', 'PYTHONDONTWRITEBYTECODE': '1'}
    for command in ('label-audit-pack', 'spot-pack', 'label-audit-report', 'framing-count'):
        r = subprocess.run([sys.executable, '-m', 'kab', command], cwd=tmp_path, env=env, capture_output=True, text=True)
        assert r.returncode != 0, command
        assert 'Traceback' not in r.stderr, command
        lines = r.stderr.strip().splitlines()
        assert len(lines) == 1 and '공개판에 없는 작업 파일' in lines[0], (command, lines)
        assert str(tmp_path) not in lines[0] and 'Errno' not in lines[0], (command, lines)
