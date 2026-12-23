"""The public tree of the v0.1 development-set release: ``kab release-export`` writes it, ``kab release-check``
lists what must not be in it.

The tree:
- ``kab/``, ``tests/``, ``examples/`` and ``pytest.ini`` as they are, without caches;
- ``data/items/v0/<task>.jsonl``: the development items minus the removed decisions (natural-person names in the
  facts: the union of data/release/drop_decisions.json and drop_manual.json), every line with ``meta.canary``, and
  a short manifest.json (counts, date, canary). Tasks in RELEASE_EXPERIMENTAL (data/release/experimental_tasks.json)
  are left out;
- ``data/items/v0_derived/{rerun,rules_real,rules_fictional,mem}``: the derived sets the contamination report reads,
  filtered the same way (the perturbation sets names, dates, numbers and all were never run and stay out);
- ``data/splits/v0.json`` as it is, ``data/test/lock.json``: the SHA-256 of the test population's IDs and inputs
  (``testlock.make_lock``), its size and date, and ``data/test/answers_lock.json``: one SHA-256 over the test answers
  (``testlock.answers_sha256``) - no per-item hashes, inputs or answers;
- ``data/rules/`` and ``data/codebook/``: only the files git tracks, NFC names, entries of removed decisions taken
  out of the JSON files;
- ``data/runs/<run_id>/`` for the runs of the two run lists: whitelisted manifest keys, the development rows of kept
  decisions with whitelisted keys, and rescored.jsonl with ``source_row`` renumbered to the kept rows;
- ``docs/``: DOCS and the two run lists (the evaluation reports are made again inside the tree);
- ``README.md``, ``README.ko.md``, ``CITATION.cff`` and ``docs/data_card.md`` from ``release_files/`` (RELEASE_FILES;
  the source repository's own README stays out);
- ``.gitignore`` without the lines of the published data, ``LICENSE`` (MIT) and ``LICENSE-DATA`` (CC BY 4.0).

``check_tree`` lists problems as ``<path>:<line> <kind>`` (line 0 = the path itself). It never prints the strings it
looks for: forbidden strings are kept below as hashes so this file, which ships in the tree, does not carry them;
names are reported by their index in data/release/forbidden_names.txt, secrets by the variable name, test inputs and
answers by the item id and field. ``check_doc_numbers`` lists the numbers of the two READMEs and the data card that
no report, manifest or lock of the tree holds.
"""
import bisect
import functools
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from . import grader, item_sets, leak, paths, privacy, probes, testlock
from .items import TASKS, Item

CANARY = 'KAB-CANARY 7f3c1e2a-kab-v0.1 do-not-train'
RELEASE_DATA = paths.DATA / 'release'                 # local, git-ignored: drop lists, exact names
DROP_FILES = ('drop_decisions.json', 'drop_manual.json')
NAMES_FILE = 'forbidden_names.txt'
MASK_FILE = 'mask_names.json'    # {decision_no: [names]} the public text left unmasked; the export writes them ○
EXPERIMENTAL_FILE = 'experimental_tasks.json'


def _experimental(folder: Path = RELEASE_DATA) -> frozenset[str]:
    path = folder / EXPERIMENTAL_FILE
    if not path.is_file():
        return frozenset()
    tasks = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(tasks, list) or not all(isinstance(task, str) for task in tasks):
        raise ValueError(f'{EXPERIMENTAL_FILE}에는 과제 이름의 JSON 목록이 필요합니다.')
    return frozenset(tasks)


RELEASE_EXPERIMENTAL: frozenset[str] = _experimental()   # tasks marked experimental by the label audit

DERIVED_SETS = ('rerun', 'rules_real', 'rules_fictional', 'mem')
DOCS = ('label_audit.md', 'results_notes.md', '코드북.md', '계산규칙.md', 'T3_기준표_점검.md')
RUN_LISTS = ('평가_실행목록.json', '평가_오염_실행목록.json')
CODE = ('kab', 'tests', 'examples')
ROOT_FILES = ('pytest.ini',)
# The public README, its Korean version, the citation file and the data card: kept under release_files/ in the source
# repository (tracked) and copied to these places in the tree.
RELEASE_FILES = {'release_files/README.md': 'README.md', 'release_files/README.ko.md': 'README.ko.md',
                 'release_files/CITATION.cff': 'CITATION.cff', 'release_files/docs/data_card.md': 'docs/data_card.md'}
TRACKED_DATA = ('data/rules', 'data/codebook')
MANIFEST_KEYS = ('run_id', 'model_id', 'mode', 'split', 'tasks', 'variants', 'per_task', 'seed', 'effort',
                 'max_tokens', 'template_hash', 'git_commit', 'date', 'actual_cost_usd', 'completed_calls',
                 'exclude_long',
                 # beyond the plan's list: a derived-set run is read as one only through these
                 'item_set', 'derived_template_hash')
RESULT_KEYS = ('item_id', 'decision_no', 'task', 'split', 'variant', 'mode', 'model_id', 'served_model', 'raw',
               'parsed', 'error', 'stop_reason', 'input_sha256', 'prompt_sha256', 'score', 'grade_error', 'cost_usd',
               'cost_basis', 'usage', 'reasoning_tokens', 'latency_s', 'retries', 'billable_retries')
RESCORED_KEYS = ('item_id', 'task', 'variant', 'mode', 'score', 'grade_error', 'source_row')
RUN_FILES = ('manifest.json', 'results.jsonl', 'rescored.jsonl')
LOCK_KEYS = ('sha256', 'count', 'made_at')
GITIGNORE_PUBLIC = {'data/items/', 'data/runs/'}       # published, so no longer ignored
# Files and folders that hold test-set answers or working data; none of them may be in the tree.
NOT_PUBLIC = ('data/rules/T2_복수정답.json', 'data/rules/고시_적용판_지정.json', 'data/rules/T4_복수정답_시험.json',
              'data/rules/재현사례.jsonl', 'data/rules/재현사례_원문확인.json', 'data/codebook/reason_freq.csv',
              'data/work', 'data/gold', 'data/review', 'data/verify', 'data/cache', 'data/db', 'data/release',
              'docs/plans', *(f'data/items/v0_derived/{name}' for name in item_sets.SET_NAMES
                              if name not in DERIVED_SETS))
_SKIP = {'__pycache__', '.pytest_cache', '.DS_Store', '.git'}

# (label, SHA-256 of the whole string, SHA-256 of its lower-case form) of the strings that must not be in the tree:
# a mail domain, a private account, local paths and disk names of the build machine,
# a tool folder, the working log and two API key prefixes. Only the hashes are kept, so the table tells nothing
# about the strings; _forbidden_spans hashes the word-like pieces of a text (_candidates) and compares.
_FORBIDDEN = (
    ('mail', '576ba7c2e4abb7184ca409154dbbbd5306c1a80747fbce4148ea6271fd21e776', '576ba7c2e4abb7184ca409154dbbbd5306c1a80747fbce4148ea6271fd21e776'),
    ('account', 'a05ce243a7cda9b533c869b6b4dda1aaa116eb590d5c8a6e676d675d13a12b05', 'a05ce243a7cda9b533c869b6b4dda1aaa116eb590d5c8a6e676d675d13a12b05'),
    ('local_path', '4491e4c3e7fe9be62a0a0ade49e3888d35625eae99b90f97c1af021fbca6ff01', '6592078a7321c458cd4586c3945ef79b7fd3b13947eba1faa78568364918178d'),
    ('home_path', '46dc943e3424a2254a109373bb5e9e7d016a71c4ad9f38d63991107e091bee56', '3e44fb009899c0f900c1e74cd803b171d70a5d799d2cc933898d78e8d5fc17ca'),
    ('disk', 'dab31f10bd43fe1ae823c44b317b6332a0b7316726fa37b85e366a764b0c5755', '48bcf26d261713ea5992f2b8da4ebff42a42ee5131a33d7faa1d2ae02a322f57'),
    ('disk', '6e7356086251309c7e755ea2e1deec260f1abf0b21c4a9b2a079d265c561805a', '1dfe7d4ff6d9a9609e87eaf2095216b68265737c45dd31dba0c5ad32613bf35f'),
    ('tool_folder', 'ac7148ee4d01e3aed55f1fe8177f2ac48494689fa83a15a74dfa03243799921c', 'ac7148ee4d01e3aed55f1fe8177f2ac48494689fa83a15a74dfa03243799921c'),
    ('work_log', 'e54dd220e50a01d5843d5b7249e39bcdf9f2c494617e19c7ae2690de396a8d50', 'e54dd220e50a01d5843d5b7249e39bcdf9f2c494617e19c7ae2690de396a8d50'),
    ('key_prefix', 'ea83182c4b01ad677d71cd6fc69e9d5969cc5df473b930530be28bd9d299dc68', 'ea83182c4b01ad677d71cd6fc69e9d5969cc5df473b930530be28bd9d299dc68'),
    ('key_prefix', 'd67d7ecb980ac79ffe950f5476a87dfd13911f4e97d7c74330bca4e886672998', 'd67d7ecb980ac79ffe950f5476a87dfd13911f4e97d7c74330bca4e886672998'),
)
# Invented names that the tests use to test the name finders (tests/test_privacy.py, test_leak.py, test_probes.py; no
# real person).
INVENTED_NAMES = frozenset({'홍길동', '김가상', '기업순', '김철수', '박가람', '홍길', '남궁길동', '이하은', '이상은', '이하이',
                            '이상도'})   # skipped under tests/ except tests/fixtures/
_HANGUL_WORD = re.compile(r'[가-힣]{2,}')
FRAGMENT = 40                         # characters of a test input fragment (whitespace removed)
FRAGMENTS_PER_ITEM = 3
_CANDIDATES = (3, 6, 9, 1, 4, 7, 10, 2, 5, 8, 11, 12)   # twelfths of the input, tried in this order
_MIN_HANGUL = 20
_SECRET_NAME = re.compile(r'KEY|TOKEN|SECRET|PASSWORD', re.I)
_MIN_SECRET = 16
_AMOUNT = re.compile(r'(?<![0-9A-Za-z,.])(?:\d{1,3}(?:,\d{3})+|\d{7,})(?![0-9A-Za-z])')
_DATE = re.compile(r'(?<!\d)((?:19|20)\d\d)\s*[-.년]\s*(\d{1,2})\s*[-.월]\s*(\d{1,2})(?!\d)')
_DECISION = re.compile(r'의결(\d{4}-\d{3})')
_NUMBER = re.compile(r'(?<!\d)\d{4}-\d{3}(?!\d)')       # a decision number without its prefix ('2099-001')
# Where a test decision's number must not appear (the split file data/splits/v0.json is the one public list):
# next to a rule note, a document, a test or code line it could hint at that decision's answers.
NO_TEST_NUMBERS = ('data/rules/', 'data/codebook/', 'docs/', 'tests/', 'examples/', 'kab/', *RELEASE_FILES.values())
# Where a removed decision's number may stay: the split file, and the PINNED_DEV table the split is rebuilt from
# (None: the whole file). Its text may stay nowhere.
DROPPED_NUMBER_PLACES = {'data/splits/v0.json': None, 'kab/items.py': 'PINNED_DEV'}

# The gold-extraction prompts show a table row as an example of a quote; its name and amounts were a test item's
# (related sales, base and first adjusted amounts). The prompt files stay as they are in the repository (their hash
# keys the extraction caches); the public copy gets an invented row and a note line after it.
PROMPT_EXAMPLE_FILES = ('kab/prompts/extract_v1.md', 'kab/prompts/verify_v1.md')
_PROMPT_ROW = re.compile(r'"[가-힣A-Za-z]{1,10} \d{1,3}(?:,\d{3})+ \d{1,2}(?:\.\d)?% \d{1,3}(?:,\d{3})+"')
PROMPT_EXAMPLE = '"가나 23,450,000 6.3% 1,477,350"'   # invented: 23,450,000 × 6.3% = 1,477,350; no item's value
PROMPT_EXAMPLE_NOTE = '<!-- 공개판: 위 표 행 예의 이름과 숫자는 시험 문항의 값과 같아서 지어낸 값으로 바꿨다. -->'


# ---------------------------------------------------------------- local inputs (source repository only)

def load_drop(folder: Path = RELEASE_DATA) -> set[str]:
    """Decisions left out of the tree: the union of the privacy scan's list and the hand-made list. Fails closed: a
    missing list is an error, never an empty set."""
    drop = set()
    for name in DROP_FILES:
        path = folder / name
        if not path.is_file():
            raise ValueError(f'뺄 의결서 목록 {name}이 없습니다({folder.name}/). 이 목록 없이는 공개판을 만들거나 검사하지 '
                             '않습니다.')
        drop |= set(json.loads(path.read_text(encoding='utf-8'))['decisions'])
    return drop


def load_names(folder: Path = RELEASE_DATA) -> list[str]:
    """The exact names that must not be in the tree (NAMES_FILE). Fails closed: a missing or empty list is an error."""
    path = folder / NAMES_FILE
    if not path.is_file():
        raise ValueError(f'금지 이름 목록 {NAMES_FILE}이 없습니다({folder.name}/). 이 목록 없이는 공개판을 만들거나 검사하지 '
                         '않습니다.')
    names = [unicodedata.normalize('NFC', line.strip())
             for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    if not names:
        raise ValueError(f'금지 이름 목록 {NAMES_FILE}이 비어 있습니다.')
    return names


PRIVATE_LISTS = (*DROP_FILES, NAMES_FILE)


def load_mask_names(folder: Path = RELEASE_DATA) -> dict[str, list[str]]:
    """{decision_no: [names]}: natural persons the public text names in full while masking the others; the export
    writes each of their letters as ○ (_mask_names). Fails closed: a missing list is an error."""
    path = Path(folder) / MASK_FILE
    if not path.is_file():
        raise ValueError(f'가릴 이름 목록 {MASK_FILE}이 없습니다({Path(folder).name}/). 이 목록 없이는 공개판을 만들지 '
                         '않습니다.')
    return {no: [unicodedata.normalize('NFC', name) for name in names]
            for no, names in json.loads(path.read_text(encoding='utf-8')).items()}


# A name is looked for with any whitespace between its letters (a line break can split a surname from the given name),
# and in a file's raw text also with the JSON escape of a line break or tab. A name of two letters is looked for only
# as a word of its own, with no gap, alone or with a particle ('<이름> 김○○', '<이름>은'): with a gap, or inside a
# longer word, its two letters are ordinary text ('결정 삼', '정삼각형' for a name of the same letters).
_NAME_GAP, _RAW_NAME_GAP = r'\s*', r'(?:\s|\\[nrt])*'
_LETTER = re.compile(r'[가-힣]')


@functools.lru_cache(maxsize=None)
def _name_pattern(name: str, gap: str = _NAME_GAP) -> re.Pattern:
    if len(name) <= 2:
        return re.compile(rf'(?<![가-힣]){re.escape(name)}(?=(?:{privacy._PARTICLE})?(?![가-힣]))')
    return re.compile(gap.join(map(re.escape, name)))


def _mask_names(value, names):
    """`value` with every occurrence of `names` (any whitespace between the letters) written ○ letter for letter;
    the whitespace and everything around stay as they were."""
    if isinstance(value, str):
        for name in names:
            value = _name_pattern(name).sub(lambda m: _LETTER.sub('○', m.group(0)), value)
        return value
    if isinstance(value, dict):
        return {key: _mask_names(item, names) for key, item in value.items()}
    if isinstance(value, list):
        return [_mask_names(item, names) for item in value]
    return value


_KEEP_UNMASKED = ('item_id', 'decision_no', 'task', 'input_sha256', 'prompt_sha256')


def _mask_row(row: dict, names) -> dict:
    return {key: value if key in _KEEP_UNMASKED else _mask_names(value, names) for key, value in row.items()}


def has_private_lists(folder: Path = RELEASE_DATA) -> bool:
    """True in the source repository (all private lists present), False in a public clone (none present); a partial
    set is an error."""
    present = [name for name in PRIVATE_LISTS if (folder / name).is_file()]
    if present and len(present) < len(PRIVATE_LISTS):
        missing = ', '.join(name for name in PRIVATE_LISTS if name not in present)
        raise ValueError(f'비공개 목록 가운데 {missing}이 없습니다({folder.name}/): 모두 있거나(원본 저장소) 모두 없어야(공개 '
                         '저장소) 합니다.')
    return bool(present)


def checkout_drop(folder: Path | None = None) -> set[str]:
    """The decisions left out of the public tree, for commands that run in both places: the private drop list in the
    source repository, nothing in a public clone (which has no private list and no item of those decisions). A
    partial set of private lists is an error. `folder`: RELEASE_DATA when not given (read at call time)."""
    folder = RELEASE_DATA if folder is None else folder
    return load_drop(folder) if has_private_lists(folder) else set()


def load_run_ids(docs: Path = paths.REPO / 'docs') -> list[str]:
    ids = []
    for name in RUN_LISTS:
        ids += json.loads((docs / name).read_text(encoding='utf-8'))
    return list(dict.fromkeys(ids))


def load_dropped_items(drop, items_dir: Path = paths.DATA / 'items' / 'v0') -> list[Item]:
    """The items of the removed decisions (their inputs must not reach the public tree)."""
    drop, found = set(drop), []
    for path in sorted(items_dir.glob('*.jsonl')):
        with path.open(encoding='utf-8') as lines:
            found += [Item(**row) for row in map(json.loads, filter(str.strip, lines)) if row['decision_no'] in drop]
    return found


def load_secrets(env_file: Path | None = None) -> dict[str, str]:
    """{variable name: value} of the API keys to look for: the environment's *KEY*/*TOKEN*/*SECRET* variables and,
    when given, the NAME=VALUE lines of an env file. The values are only compared, never shown."""
    found = {name: value for name, value in os.environ.items() if _SECRET_NAME.search(name)}
    if env_file is not None:
        for line in Path(env_file).read_text(encoding='utf-8').splitlines():
            line = line.strip()
            if not line or line.startswith('#') or '=' not in line:
                continue
            name, value = line.removeprefix('export ').split('=', 1)
            found[name.strip()] = value.strip().strip('"\'')
    return {name: value for name, value in found.items() if len(value) >= _MIN_SECRET}


# ---------------------------------------------------------------- export

def _nfc(rel: str) -> str:
    return unicodedata.normalize('NFC', rel)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8')


# The signature block of a decision text in tests/fixtures: after the last '…의결하였다.' line, lines '의 장 주심위원 홍 길 동',
# '위 원 홍 길 동'. The names (commissioners) are written as ○ in the public copy; the tests do not read them.
_SIGNED = re.compile(r'의\s*결\s*하\s*였\s*다\s*\.')
_SIGNATURE = re.compile(r'^((?:의\s*장|위\s*원)(?:\s*주\s*심)?(?:\s*위\s*원)?\s+)([가-힣](?:\s?[가-힣]){1,3})([ \t]*)$', re.M)


def _public_fixture(text: str) -> str:
    """A fixture decision text with the commissioners' names of its signature block masked (○ per syllable)."""
    last = None
    for last in _SIGNED.finditer(text):
        pass
    if last is None:
        return text
    tail = _SIGNATURE.sub(lambda m: m[1] + ' '.join('○' * len(m[2].replace(' ', ''))) + m[3], text[last.end():])
    return text[:last.end()] + tail


def _is_fixture_text(rel: str) -> bool:
    return rel.startswith('tests/fixtures/') and rel.endswith('.txt')


def _copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


def _git_files(src: Path, *args: str) -> list[str] | None:
    try:
        out = subprocess.run(['git', '-C', str(src), 'ls-files', '-z', *args], capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    return [name for name in out.decode('utf-8').split('\0') if name]


def _walk(src: Path, folder: str) -> list[str]:
    files = []
    for path in sorted((src / folder).rglob('*')):
        rel = path.relative_to(src)
        if path.is_file() and not _SKIP & set(rel.parts) and path.suffix != '.pyc':
            files.append(rel.as_posix())
    return files


def _source(src: Path, rel: str) -> Path:
    """The file of a listed name, also when the name on disk has the other normalization form."""
    for form in (rel, unicodedata.normalize('NFD', rel), _nfc(rel)):
        if (src / form).is_file():
            return src / form
    raise FileNotFoundError(f'원본 파일이 없습니다: {rel}')


def _code_files(src: Path) -> list[str]:
    """kab/, tests/, examples/: the files git tracks, nothing else (an untracked scratch file cannot ship). Outside a
    git work tree the export refuses."""
    if not (src / '.git').exists():
        raise ValueError('공개판의 코드는 git이 추적하는 파일만 씁니다: 원본 폴더가 git 작업 폴더가 아닙니다.')
    listed = _git_files(src, '--cached', '--', *CODE)
    if listed is None:
        raise ValueError('git ls-files를 실행하지 못했습니다: 공개할 코드 파일을 정할 수 없습니다.')
    return sorted(rel for rel in set(listed) if (src / rel).is_file() and not _SKIP & set(Path(rel).parts)
                  and not rel.endswith('.pyc'))


def _group_by(rows, key: str) -> dict[str, list[dict]]:
    """{answer[key]: rows}."""
    out = {}
    for row in rows:
        out.setdefault(row['answer'][key], []).append(row)
    return out


def _dump(row: dict) -> str:
    return json.dumps(row, ensure_ascii=False) + '\n'


_LABEL_NUMBER = re.compile(r'\s*#\d+$')      # the ' #k' that tells apart respondents of one name in a decision


def _published_label(row: dict) -> str | None:
    """The label to publish for a row whose input respondent is masked (holds ○) and differs from the outer label
    without its ' #k': the input respondent with the label's ' #k' ('<이름>(가나상사) #2' -> '○○(가나상사) #2'), for
    any label form. None otherwise (also when the decision itself masks the name and the two agree)."""
    label, shown = row.get('respondent'), (row.get('input') or {}).get('respondent')
    if not (isinstance(label, str) and isinstance(shown, str)) or '○' not in shown:
        return None
    number = _LABEL_NUMBER.search(label)
    suffix = number.group() if number else ''
    return None if label[:len(label) - len(suffix)] == shown else shown + suffix


def _label_persons(row: dict) -> list[str]:
    """Natural-person names in an item's outer respondent label (the DB key, '<이름>(가나상사 대표)'; the input holds a
    masked copy): for a label whose input respondent is masked (_published_label), the label's Hangul words of two or
    more letters that the input lacks, and any name the privacy finder flags ('<이름> 대표이사', the name part
    only). No name is skipped: the invented names of the tests (INVENTED_NAMES) pass only under tests/ except
    tests/fixtures/."""
    label = row.get('respondent')
    if not isinstance(label, str):
        return []
    names = set(privacy.person_names(label))
    if _published_label(row) is not None:
        shown = set(_HANGUL_WORD.findall(row['input']['respondent']))
        names.update(word for word in _HANGUL_WORD.findall(_LABEL_NUMBER.sub('', label)) if word not in shown)
        names.update(leak.natural_person_names([label], ''))
    return sorted(names)


def _mask_label(row: dict) -> dict:
    """The row with the person names of its outer respondent label masked as in the input: a masked input gives the
    label (_published_label), other names are written ○○. The input, the item id and so the input hashes and saved
    responses stay as they are."""
    published = _published_label(row)
    if published is not None:
        return {**row, 'respondent': published}
    names = _label_persons(row)
    return {**row, 'respondent': leak.mask_names(row['respondent'], names)} if names else row


def load_label_names(items_dir: Path = paths.DATA / 'items') -> list[str]:
    """The person names that the item labels of every item set hold (dev and test; see _label_persons): no file of the
    tree may hold them. Used by release-check only, never written."""
    found = set()
    for path in sorted(items_dir.rglob('*.jsonl')):
        with path.open(encoding='utf-8') as lines:
            for line in lines:
                if line.strip():
                    found.update(_label_persons(json.loads(line)))
    return sorted(found)


def _keep_item(row: dict, kept) -> bool:
    return (row.get('meta', {}).get('split') == 'dev' and kept(row.get('decision_no'))
            and row.get('task') not in RELEASE_EXPERIMENTAL)


def _export_items(source: Path, target: Path, kept, tasks, names=(), as_run=None
                  ) -> tuple[dict[str, list[dict]], set[str]]:
    """Kept items of each <task>.jsonl in `source`, written with the canary (a task file with none is not written);
    ({task: rows written}, ids left out because they quote a decision that is not kept). A derived item that quotes
    other decisions' facts (the M3 options) is kept only when those decisions are kept too, and an M2 item keeps the
    controls that are continuations of the M2 items written (the others are removed decisions' text). `names`: names
    to write ○ (_mask_names); a row they change records the input and prompt hashes it was run with (meta
    masked_after_run, input_sha256_as_run, and prompt_sha256_as_run from `as_run`, which takes the unmasked row)."""
    from .eval_run import _sha256
    written, blocked = {}, set()
    for task in tasks:
        path = source / f'{task}.jsonl'
        if not path.is_file() or task in RELEASE_EXPERIMENTAL:
            continue
        rows = []
        with path.open(encoding='utf-8') as lines:
            for line in lines:
                if line.strip():
                    row = json.loads(line)
                    if not _keep_item(row, kept):
                        continue
                    if not all(kept(no) for no in probes.option_sources(row['meta'])):
                        blocked.add(row['item_id'])
                        continue
                    row = _mask_label(row)
                    masked = _mask_row(row, names) if names else row
                    if masked != row:
                        if masked['answer'] != row['answer']:
                            raise ValueError(f'가릴 이름이 문항 {row["item_id"]}의 정답에 있습니다: 점수가 달라질 수 '
                                             '있어 공개판을 만들지 않습니다.')
                        masked['meta'] = {**masked['meta'], 'masked_after_run': True,
                                          'input_sha256_as_run': _sha256(row['input']),
                                          'prompt_sha256_as_run': as_run(row) if as_run else []}
                        row = masked
                    row['meta'] = {**row['meta'], 'canary': CANARY}
                    rows.append(row)
        if rows:
            written[task] = rows
    if 'M2' in written:
        continuations = {_squash(row['answer']['continuation']) for row in written['M2']}
        for row in written['M2']:
            record = row['meta'].get('perturb') or {}
            if 'controls' in record:
                record = {**record, 'controls': [text for text in record['controls'] if text in continuations]}
                row['meta'] = {**row['meta'], 'perturb': record}
    for task, rows in written.items():
        target.mkdir(parents=True, exist_ok=True)
        with (target / f'{task}.jsonl').open('w', encoding='utf-8') as out:
            out.writelines(_dump(row) for row in rows)
    return written, blocked


def _set_stats(name: str, written: dict[str, list[dict]], dates: dict[str, str] | None = None,
               removed_dev: int = 0) -> dict:
    """The stats of a derived set's manifest, counted again on the exported items (the source counts include the
    removed decisions). For mem: the baselines the contamination report reads (probes.build_probes), and the M1
    nearest-date baseline over `dates` (every dated decision of the source, test included: the tree has no test
    dates, so the report reads this stored value; `removed_dev` of those decisions are development decisions left
    out of the release)."""
    stats = {'made': {task: len(rows) for task, rows in sorted(written.items())}}
    if name == 'mem':
        items = [Item(**row) for rows in written.values() for row in rows]
        stats.update(
            diff_solver_accuracy=probes.diff_solver_accuracy(items),
            control_lcs=probes.control_stats([probes._control_lcs(_squash(item.answer['continuation']),
                                                                  item.meta['perturb'].get('controls', ()))
                                              for item in items if item.task == 'M2']),
            m1_guess_baseline=probes._m1_guess_baseline(items))
        m1 = [item for item in items if item.task == 'M1']
        if m1 and dates:
            stats['m1_month_nearest'] = {
                'value': probes.m1_month_number_baseline(m1, dates), 'decisions': len(dates), 'items': len(m1),
                'removed_dev_decisions': removed_dev,
                'note': ('M1 이웃 날짜 기준: 번호가 가장 가까운 다른 의결서의 의결 연월이 맞는 M1 문항의 비율. '
                         f'공개판을 만들 때 원본 저장소의 개발·시험 의결서 {len(dates):,}건'
                         + (f'(공개판에서 뺀 개발 의결서 {removed_dev:,}건 포함)' if removed_dev else '')
                         + '의 날짜로 계산했다. 시험 의결서의 날짜는 공개하지 않으므로 공개판에서는 다시 계산할 수 없다.')}
    return stats


_PROVIDER_ERROR_KINDS = (('credit balance', 'billing'), ('insufficient_quota', 'billing'),
                         ('연결에 실패', 'connection'), ('Connection', 'connection'))
_HTTP_STATUS = re.compile(r'HTTP (\d{3})')


def public_error(error):
    """A saved row's error reduced to its class: the exception name, and for a provider error its kind ('billing',
    'connection') or HTTP status. The provider's message and request id are not published."""
    if not isinstance(error, str) or not error:
        return error
    name, _, detail = error.partition(' · ')
    for marker, kind in _PROVIDER_ERROR_KINDS:
        if marker in detail:
            return f'{name} · {kind}'
    status = _HTTP_STATUS.search(detail)
    return f'{name} · HTTP {status[1]}' if status else name


def _export_runs(src_runs: Path, out_runs: Path, run_ids, kept, blocked=frozenset(), names=()) -> dict:
    """The kept rows of each run with the published keys; `names` are written ○ in every saved value
    (_mask_row), and the rows they change are counted (masked)."""
    from .eval_run import _result_rows
    summary = {}
    for run_id in dict.fromkeys(run_ids):
        folder, target = src_runs / run_id, out_runs / run_id
        manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
        target.mkdir(parents=True, exist_ok=True)
        _write_text(target / 'manifest.json', json.dumps(
            {key: manifest[key] for key in MANIFEST_KEYS if key in manifest}, ensure_ascii=False, indent=2) + '\n')
        with (folder / 'results.jsonl').open('rb') as stream:
            rows = list(_result_rows(stream))
        renumber, masked = {}, 0
        with (target / 'results.jsonl').open('w', encoding='utf-8') as out:
            for number, row in enumerate(rows, 1):      # numbered as eval_run numbers rows (source_row)
                if row.get('split') == 'dev' and kept(row.get('decision_no')) \
                        and row.get('task') not in RELEASE_EXPERIMENTAL and row.get('item_id') not in blocked:
                    renumber[number] = len(renumber) + 1
                    public = {key: value for key, value in row.items() if key in RESULT_KEYS}
                    if 'error' in public:
                        public['error'] = public_error(public['error'])
                    if names and (hidden := _mask_row(public, names)) != public:
                        public, masked = hidden, masked + 1
                    out.write(_dump(public))
        rescored = 0
        if (folder / 'rescored.jsonl').is_file():
            with (folder / 'rescored.jsonl').open('rb') as stream:
                again = list(_result_rows(stream))
            with (target / 'rescored.jsonl').open('w', encoding='utf-8') as out:
                for row in again:
                    if row.get('source_row') in renumber:
                        row = {key: value for key, value in row.items() if key in RESCORED_KEYS}
                        out.write(_dump(dict(row, source_row=renumber[row['source_row']])))
                        rescored += 1
        summary[run_id] = dict(rows=len(renumber), of=len(rows), rescored=rescored, masked=masked)
    return summary


OVERLAP_WINDOW = 40
REMOVAL_STOP_ABOVE = '15%'          # the design's stop condition for the removal, stated in the manifest


def _removed_dev_items(source: Path, split: dict, drop: set[str]) -> int:
    """Development items (exported tasks) of the removed decisions."""
    count = 0
    for path in sorted(source.glob('*.jsonl')):
        if path.stem in RELEASE_EXPERIMENTAL:
            continue
        with path.open(encoding='utf-8') as lines:
            for line in lines:
                if line.strip():
                    row = json.loads(line)
                    count += (row.get('meta', {}).get('split') == 'dev' and split.get(row.get('decision_no')) == 'dev'
                              and row.get('decision_no') in drop)
    return count


def _test_overlap(test_items, written) -> dict:
    """How many test decisions' T1 facts share a passage with a published development input: the facts (whitespace
    removed) cut into OVERLAP_WINDOW-letter pieces end to end, a piece shared when it stands anywhere in a development
    input, and the decisions with at least one shared piece and with at least 10%, 30% and 50% of their pieces
    shared."""
    pieces = defaultdict(set)
    for item in test_items:
        facts = item.input.get('facts') if item.task == 'T1' else None
        if isinstance(facts, str):
            text = _squash(facts)
            pieces[item.decision_no] |= {text[i:i + OVERLAP_WINDOW]
                                         for i in range(0, len(text) - OVERLAP_WINDOW + 1, OVERLAP_WINDOW)}
    wanted = set().union(*pieces.values()) if pieces else set()
    dev_texts = {_squash(value) for rows in written.values() for row in rows for value in _leaves(row['input'])
                 if isinstance(value, str)}
    shared = {text[i:i + OVERLAP_WINDOW] for text in dev_texts for i in range(len(text) - OVERLAP_WINDOW + 1)
              if text[i:i + OVERLAP_WINDOW] in wanted}
    shares = [len(ws & shared) / len(ws) for ws in pieces.values() if ws]
    return {'window': OVERLAP_WINDOW, 'test_decisions': len(shares), 'sharing_a_window': sum(x > 0 for x in shares),
            'sharing_at_least': {f'{pct}%': sum(x >= pct / 100 for x in shares) for pct in (10, 30, 50)}}


def _without(value, drop: set[str]):
    """`value` with every list element that is an object of a removed decision taken out."""
    if isinstance(value, list):
        return [_without(x, drop) for x in value if not (isinstance(x, dict) and x.get('decision_no') in drop)]
    if isinstance(value, dict):
        return {key: _without(x, drop) for key, x in value.items()}
    return value


def _export_tracked(src: Path, out: Path, drop: set[str], tracked) -> dict:
    if tracked is None:
        tracked = _git_files(src, '--', *TRACKED_DATA)
        if tracked is None:
            raise ValueError('git이 추적하는 data/rules·data/codebook 파일 목록을 읽을 수 없습니다.')
    removed = {}
    for rel in sorted(tracked):
        source, target = _source(src, rel), out / _nfc(rel)
        if source.suffix == '.json':
            data = json.loads(source.read_text(encoding='utf-8'))
            kept = _without(data, drop)
            if kept != data:
                removed[_nfc(rel)] = len(json.dumps(data, ensure_ascii=False)) - len(json.dumps(kept, ensure_ascii=False))
                _write_text(target, json.dumps(kept, ensure_ascii=False, indent=1) + '\n')
                continue
        _copy(source, target)
    return dict(files=len(tracked), filtered=sorted(removed))


def _gitignore(text: str) -> str:
    lines = [line for line in text.splitlines()
             if line.strip() and not line.lstrip().startswith('#') and line.strip() not in GITIGNORE_PUBLIC
             and not _forbidden_spans(line)]
    return '\n'.join(lines) + '\n'


MIT = """MIT License

Copyright (c) 2026 Hyeok Yun

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

CC_BY = """Data license: Creative Commons Attribution 4.0 International (CC BY 4.0)

Copyright (c) 2026 Hyeok Yun

The data in data/ (benchmark items and answers, the development/test split, the
test-set hash, and the saved model responses and scores) is licensed under CC BY 4.0.
The code is licensed under the MIT License (see LICENSE).

Summary: https://creativecommons.org/licenses/by/4.0/
Legal code: https://creativecommons.org/licenses/by/4.0/legalcode

In short: you may share and adapt the data for any purpose, including commercially,
if you give appropriate credit, link to the license and indicate if changes were
made. You may not add terms or technical measures that restrict others from doing
what the license permits. The data is provided as is, without warranties.

The item inputs quote decisions of the Korea Fair Trade Commission, and data/rules/
holds the texts of the Commission's fining guidelines and of the statutes. These
source texts are works not protected under Article 7 of the Copyright Act of the
Republic of Korea; the license covers what was made for this benchmark.

tests/fixtures/ also holds two full KFTC decision texts used by the tests, with the
commissioners' names written as ○. Like the quoted decision text they are source
texts under Article 7, and neither license applies to them. Material that a decision
quotes from others (company documents, statements, press reports) keeps any rights
it has; neither license covers it.
"""


def _public_prompt(text: str, rel: str) -> str:
    """`text` with its one table-row example replaced and PROMPT_EXAMPLE_NOTE on the next line."""
    lines = text.split('\n')
    rows = [(number, line) for number, line in enumerate(lines) if _PROMPT_ROW.search(line)]
    if len(rows) != 1 or len(_PROMPT_ROW.findall(rows[0][1])) != 1:
        raise ValueError(f'{rel}: 바꿀 표 행 예가 하나가 아닙니다({len(rows)}줄). release.PROMPT_EXAMPLE_FILES를 확인하세요.')
    number, line = rows[0]
    lines[number:number + 1] = [_PROMPT_ROW.sub(PROMPT_EXAMPLE, line), PROMPT_EXAMPLE_NOTE]
    return '\n'.join(lines)


def _as_run_prompts(src_runs: Path, run_ids):
    """A function of an unmasked source item row: the prompt hashes of the saved rows of `run_ids` that match it
    (eval_run.current_prompt under each run's templates), i.e. the prompts it was run with."""
    from . import eval_prompts, eval_run
    from .eval_run import _result_rows
    rows, templates = defaultdict(list), {}
    for run_id in dict.fromkeys(run_ids):
        with (src_runs / run_id / 'results.jsonl').open('rb') as stream:
            for row in _result_rows(stream):
                rows[row.get('item_id')].append((run_id, row))

    def run_templates(run_id):
        if run_id not in templates:
            manifest = json.loads((src_runs / run_id / 'manifest.json').read_text(encoding='utf-8'))
            templates[run_id] = eval_prompts.templates_for_run(manifest)
        return templates[run_id]

    def prompts(source_row: dict) -> list[str]:
        item = Item(**source_row)
        return sorted({row['prompt_sha256'] for run_id, row in rows.get(item.item_id, ())
                       if row.get('prompt_sha256')
                       and eval_run.current_prompt(row, {item.item_id: item}, run_templates(run_id)) is not None})
    return prompts


def export(out: Path, *, drop: set[str], run_ids: list[str], src: Path = paths.REPO, tracked: list[str] | None = None,
           reports: bool = False, mask: dict[str, list[str]] | None = None) -> dict:
    """Write the public tree into `out`, which must be absent or empty (so no file of an earlier export can stay).
    `tracked`: the data/rules and data/codebook files to publish (default: what git tracks in `src`). `reports`:
    afterwards build the evaluation reports inside `out` (see `build_reports`). `mask`: {decision_no: [names]} the
    public text left unmasked (load_mask_names), written ○ in every published item and saved response; the counts
    go to the manifest (names_masked_at_export)."""
    out, src = Path(out).resolve(), Path(src).resolve()
    if out == src or src in out.parents or out in src.parents:
        raise ValueError('공개 나무는 원본 저장소 밖의 다른 폴더여야 합니다.')
    if out.exists() and any(out.iterdir()):
        raise ValueError(f'{out.name}에 이미 파일이 있습니다. 없거나 빈 폴더를 주세요(지난 공개판의 파일이 남지 않게).')
    drop = set(drop)
    names = sorted({name for listed in (mask or {}).values() for name in listed}, key=lambda name: (-len(name), name))
    as_run = _as_run_prompts(src / 'data' / 'runs', run_ids) if names else None
    split_path = src / 'data' / 'splits' / 'v0.json'
    split = json.loads(split_path.read_text(encoding='utf-8'))['split']

    def kept(decision_no) -> bool:
        return split.get(decision_no) == 'dev' and decision_no not in drop

    code = _code_files(src)
    for rel in [*code, *ROOT_FILES]:
        if rel in PROMPT_EXAMPLE_FILES:
            _write_text(out / rel, _public_prompt(_source(src, rel).read_text(encoding='utf-8'), rel))
        elif _is_fixture_text(rel):
            _write_text(out / _nfc(rel), _public_fixture(_source(src, rel).read_text(encoding='utf-8')))
        else:
            _copy(_source(src, rel), out / _nfc(rel))
    for name in (*DOCS, *RUN_LISTS):
        _copy(src / 'docs' / name, out / 'docs' / name)
    for rel, target in RELEASE_FILES.items():
        if not (src / rel).is_file():
            raise ValueError(f'공개판 문서 {rel}이 원본 저장소에 없습니다.')
        _copy(src / rel, out / target)

    items_dir = out / 'data' / 'items' / 'v0'
    written, _ = _export_items(src / 'data' / 'items' / 'v0', items_dir, kept, TASKS, names, as_run)
    counts = {task: {'items': len(rows), 'decisions': len({row['decision_no'] for row in rows})}
              for task, rows in written.items()}
    syn = written.get('T5syn', ())
    test_numbers = {no.replace('의결', '') for no, part in split.items() if part == 'test'}
    citing = [(row, cited) for rows in written.values() for row in rows
              if (cited := test_numbers & set(_NUMBER.findall(json.dumps(row['input'], ensure_ascii=False))))]
    test_items = testlock._load_test_items(data_dir=src / 'data')
    flagged = {task: [row for row in rows if row['meta'].get('leak')] for task, rows in written.items()}
    published = sum(len(rows) for rows in written.values())
    removed_items = _removed_dev_items(src / 'data' / 'items' / 'v0', split, drop)
    flagged = {task: rows for task, rows in flagged.items() if rows}
    _write_text(items_dir / 'manifest.json', json.dumps(dict(
        version='v0', made_at=datetime.now(timezone.utc).isoformat(timespec='seconds'), canary=CANARY,
        split_file={'path': 'data/splits/v0.json', 'sha256': hashlib.sha256(split_path.read_bytes()).hexdigest()},
        tasks=counts, removed_decisions=sum(split.get(no) == 'dev' for no in drop),
        # Development items of the removed decisions, against all development items before the removal; the design
        # said to stop above REMOVAL_STOP_ABOVE (the removal went ahead by the author's decision: see the data card).
        removed_dev_items={'items': removed_items, 'of': published + removed_items,
                           'share': f'{removed_items / max(published + removed_items, 1) * 100:.1f}%',
                           'stop_above': REMOVAL_STOP_ABOVE},
        # Published inputs whose text cites a test decision by number (counts only; the numbers are in the split).
        inputs_citing_test_decisions={'items': len(citing), 'decisions': len({row['decision_no'] for row, _ in citing}),
                                      'test_decisions': len(set().union(*(cited for _, cited in citing)))},
        # T2 items and decisions by the gold start and end basis (what each decision states as the date's reason).
        t2_bases={key: {basis: {'items': len(rows), 'decisions': len({row['decision_no'] for row in rows})}
                        for basis, rows in sorted(_group_by(written.get('T2', ()), key).items())}
                  for key in ('start_basis', 'end_basis')},
        # T5syn items by the invented amount: relevant sales, or a fixed base amount (meta.synthetic_*).
        t5syn_invented={'relevant_sales': sum(bool(row['meta'].get('synthetic_sales')) for row in syn),
                        'fixed_base': sum(bool(row['meta'].get('synthetic_base_fixed')) for row in syn)},
        # Items whose input an automatic check flagged as possibly showing the answer (meta.leak; kept and scored).
        leak_flagged={task: {'items': len(rows), 'decisions': len({row['decision_no'] for row in rows})}
                      for task, rows in sorted(flagged.items())},
        # Test decisions whose T1 facts share a passage with a published development input (counts only).
        test_overlap=_test_overlap(test_items, written),
        experimental_tasks=sorted(RELEASE_EXPERIMENTAL)), ensure_ascii=False, indent=1) + '\n')

    derived, blocked, masked_derived = {}, set(), {}
    masked_ids = {row['item_id'] for rows in written.values() for row in rows
                  if row['meta'].get('masked_after_run') is True}
    dates = {item.decision_no: item.decision_date for item in grader.iter_items(src / 'data' / 'items' / 'v0')}
    removed_dev = sum(1 for no in drop if no in dates and split.get(no) == 'dev')
    for name in DERIVED_SETS:
        source = src / 'data' / 'items' / 'v0_derived' / name
        if not source.is_dir():
            continue
        target = out / 'data' / 'items' / 'v0_derived' / name
        rows, left_out = _export_items(source, target, kept, sorted(path.stem for path in source.glob('*.jsonl')),
                                       names, as_run)
        hidden = {row['item_id'] for members in rows.values() for row in members
                  if row['meta'].get('masked_after_run') is True}
        masked_derived[name], masked_ids = len(hidden), masked_ids | hidden
        blocked |= left_out
        manifest = json.loads((source / 'manifest.json').read_text(encoding='utf-8'))
        derived[name] = {task: len(members) for task, members in sorted(rows.items())}
        _write_text(target / 'manifest.json', json.dumps(
            {**({'created_at': manifest['created_at']} if 'created_at' in manifest else {}),
             'stats': _set_stats(name, rows, dates, removed_dev), 'items_by_task': derived[name], 'canary': CANARY},
            ensure_ascii=False, indent=2) + '\n')

    _copy(split_path, out / 'data' / 'splits' / 'v0.json')
    lock = dict(sha256=testlock.make_lock(test_items)['sha256'], count=len(test_items),
                made_at=datetime.now(timezone.utc).isoformat(timespec='seconds'))
    _write_text(out / 'data' / 'test' / 'lock.json', json.dumps(lock, indent=1) + '\n')
    answers_lock = dict(sha256=testlock.answers_sha256(test_items), count=len(test_items), made_at=lock['made_at'])
    _write_text(out / 'data' / 'test' / 'answers_lock.json', json.dumps(answers_lock, indent=1) + '\n')

    rules = _export_tracked(src, out, drop, tracked)
    runs = _export_runs(src / 'data' / 'runs', out / 'data' / 'runs', run_ids, kept, blocked, names)
    masked_counts = None
    if names:
        masked_v0 = sum(row['meta'].get('masked_after_run') is True for rows in written.values() for row in rows)
        answered = Counter()
        for run_id in dict.fromkeys(run_ids):
            with (out / 'data' / 'runs' / run_id / 'results.jsonl').open(encoding='utf-8') as stream:
                answered.update(item_id for line in stream if (item_id := json.loads(line).get('item_id')) in masked_ids)
        manifest_path = items_dir / 'manifest.json'
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        # Names the public text left unmasked while masking the others, written ○ at export (counts only): published
        # item rows (v0 and the derived sets, and by set), the masked rows that have saved responses and those
        # responses (all made on the unmasked text), and the saved responses the masking changed.
        manifest['names_masked_at_export'] = dict(
            decisions=len(mask), names=len(names), item_rows=masked_v0 + sum(masked_derived.values()),
            v0_item_rows=masked_v0, item_rows_by_set=dict(v0=masked_v0, **{
                name: count for name, count in sorted(masked_derived.items()) if count}),
            item_rows_with_saved_responses=len(answered), saved_responses_to_masked_rows=sum(answered.values()),
            response_rows=sum(run['masked'] for run in runs.values()))
        masked_counts = manifest['names_masked_at_export']
        _write_text(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=1) + '\n')
    _write_text(out / '.gitignore', _gitignore((src / '.gitignore').read_text(encoding='utf-8')))
    _write_text(out / 'LICENSE', MIT)
    _write_text(out / 'LICENSE-DATA', CC_BY)
    made = build_reports(out) if reports else []
    return dict(code_files=len(code), items=counts, derived=derived, quoting_removed=sorted(blocked),
                test_lock=lock, rules=rules, runs=runs, reports=made, masked=masked_counts)


INCOMPLETE = 'INCOMPLETE'      # top-level marker while the reports are being built; left in place when that fails
REPORT_COMMANDS = (('eval-report', '평가_개발세트.md'), ('contam-report', '평가_오염.md'), ('eval-cost', '평가_비용.md'))


def build_reports(out: Path) -> list[str]:
    """Run the three report commands of the tree's own code inside `out` (a child process whose working folder and
    import path are the tree, so every path the reports read or print is the tree's), and return the files written.
    No bytecode caches are left behind; a failed command raises ValueError with its last lines."""
    out = Path(out).resolve()
    env = {**os.environ, 'PYTHONPATH': str(out), 'PYTHONDONTWRITEBYTECODE': '1'}
    written = []
    marker = out / INCOMPLETE
    marker.write_text('공개 나무의 평가 보고서를 아직 다 만들지 못했습니다. release-export를 다시 실행하세요.\n', encoding='utf-8')
    for command, name in REPORT_COMMANDS:
        done = subprocess.run([sys.executable, '-m', 'kab', command], cwd=out, env=env, capture_output=True, text=True)
        if done.returncode or not (out / 'docs' / name).is_file():
            tail = '\n'.join((done.stderr or done.stdout).strip().splitlines()[-5:])
            raise ValueError(f'공개 나무 안에서 {command}가 실패했습니다: {tail}')
        written.append(f'docs/{name}')
    marker.unlink()
    return written


# ---------------------------------------------------------------- check

# A forbidden string is looked for as any piece (2 to PIECE_MAX characters) of a run of path-like ASCII characters or of
# Hangul syllables, so it is found inside longer words too. PIECE_MAX only bounds the work; every forbidden string is
# shorter.
_RUN = re.compile(r'[0-9A-Za-z_./\-@]+|[가-힣]+')
PIECE_MAX = 32
_DIGESTS = {digest: index for index, (_, *digests) in enumerate(_FORBIDDEN) for digest in digests}


@functools.lru_cache(maxsize=1 << 20)
def _run_hits(run: str) -> tuple[tuple[int, int], ...]:
    """(offset in `run`, index in _FORBIDDEN) of every piece of `run` whose SHA-256, or that of its lower-case form,
    is in _FORBIDDEN."""
    hits = []
    for start in range(len(run)):
        for end in range(start + 2, min(len(run), start + PIECE_MAX) + 1):
            piece = run[start:end]
            index = _DIGESTS.get(hashlib.sha256(piece.encode('utf-8')).hexdigest())
            if index is None and (lower := piece.lower()) != piece:
                index = _DIGESTS.get(hashlib.sha256(lower.encode('utf-8')).hexdigest())
            if index is not None:
                hits.append((start, index))
    return tuple(hits)


def _forbidden_spans(text: str) -> list[tuple[int, int]]:
    """(offset, index in _FORBIDDEN) of every forbidden string in `text`."""
    return sorted((m.start() + offset, index) for m in _RUN.finditer(text) for offset, index in _run_hits(m.group()))


def _forbidden_kind(index: int) -> str:
    return f'forbidden#{index}:{_FORBIDDEN[index][0]}'


class _LineOf:
    """Line number (from 1) of an offset in a text."""

    def __init__(self, text: str):
        self.text, self.ends = text, None

    def __call__(self, offset: int) -> int:
        if self.ends is None:
            ends, k = [], self.text.find('\n')
            while k != -1:
                ends.append(k)
                k = self.text.find('\n', k + 1)
            self.ends = ends
        return bisect.bisect_left(self.ends, offset) + 1


def _find_all(text: str, needle: str):
    start = text.find(needle)
    while start != -1:
        yield start
        start = text.find(needle, start + 1)


def _unmasked_labels(value, skip=frozenset()):
    """The JSON objects in `value` whose respondent label (next to an input) is not what the release publishes: the
    input respondent is masked and the label without its ' #k' differs from it (_published_label), or the label holds
    a name the privacy finder flags that is not in `skip`."""
    if isinstance(value, dict):
        label = value.get('respondent')
        if isinstance(label, str) and isinstance(value.get('input'), dict) and (
                _published_label(value) is not None
                or any(name not in skip for name in privacy.person_names(label))):
            yield value
        for x in value.values():
            yield from _unmasked_labels(x, skip)
    elif isinstance(value, list):
        for x in value:
            yield from _unmasked_labels(x, skip)


def _leaves(value):
    """String and integer leaves of a JSON value."""
    if isinstance(value, str) or (isinstance(value, int) and not isinstance(value, bool)):
        yield value
    elif isinstance(value, dict):
        for x in value.values():
            yield from _leaves(x)
    elif isinstance(value, list):
        for x in value:
            yield from _leaves(x)


def _squash(text: str) -> str:
    return ''.join(text.split())


def _hangul(text: str) -> int:
    return sum('가' <= ch <= '힣' for ch in text)


def _input_texts(item: Item, cache: dict | None = None) -> list[str]:
    cache = {} if cache is None else cache
    texts = []
    for value in _leaves(item.input):
        if isinstance(value, str):
            if value not in cache:
                cache[value] = _squash(value)
            if len(cache[value]) >= FRAGMENT:
                texts.append(cache[value])
    return texts


def _windows(text: str, wanted: dict | set):
    """(offset, window) of every FRAGMENT-long window of `text` in `wanted`."""
    for start in range(len(text) - FRAGMENT + 1):
        window = text[start:start + FRAGMENT]
        if window in wanted:
            yield start, window


def input_fragments(test_items: list[Item], dev_texts) -> dict[str, str]:
    """{fragment: item id}: FRAGMENTS_PER_ITEM windows of FRAGMENT characters (whitespace removed) of each test
    item's input text, spread over it, each with at least _MIN_HANGUL Hangul syllables and not in `dev_texts`
    (squashed development inputs and notice/statute texts): text a test decision shares with them is public."""
    candidates, cache = {}, {}
    for item in test_items:
        text = '\0'.join(_input_texts(item, cache))
        if len(text) < FRAGMENT:
            continue
        span = len(text) - FRAGMENT
        starts = [span * k // (len(_CANDIDATES) + 1) for k in _CANDIDATES]
        windows = [text[start:start + FRAGMENT] for start in starts]
        candidates[item.item_id] = [w for w in windows if '\0' not in w and _hangul(w) >= _MIN_HANGUL]
    wanted = {w for windows in candidates.values() for w in windows}
    shared = {w for text in dev_texts for _, w in _windows(text, wanted)}
    fragments = {}
    for item_id, windows in candidates.items():
        for window in [w for w in dict.fromkeys(windows) if w not in shared][:FRAGMENTS_PER_ITEM]:
            fragments.setdefault(window, item_id)
    return fragments


def _amount_ok(value: int) -> bool:
    return value >= 10 ** 6 and len(str(value).rstrip('0')) >= 6


def answer_values(test_items: list[Item], dev_amounts=(), dev_dates=()) -> tuple[dict[int, str], dict[str, list]]:
    """({amount: 'item_id.field'}, {ISO date: [(item id, field, other date, decision number)]}) of the test answers
    and inputs that would identify them: T5 amounts with six or more significant digits (answer steps, related
    sales, fixed base) and the T2 periods. Values the development items also hold are left out (the same number in a
    development item is no leak). A date is a leak only with its period's other end or its decision's number on the
    same line (_Scan.content): one date alone is in any text by chance."""
    amounts, dates = {}, {}
    for item in test_items:
        if item.task.startswith('T5'):
            fields = [(key, item.answer.get(key)) for key in ('base', 'after_adj1', 'after_adj2', 'final')]
            fields += [(key, item.input.get(key)) for key in ('related_sales_krw', 'base_fixed_krw')]
            for key, value in fields:
                if isinstance(value, int) and _amount_ok(value) and value not in dev_amounts:
                    amounts.setdefault(value, f'{item.item_id}.{key}')
        elif item.task == 'T2':
            period = {key: item.answer.get(key) for key in ('start', 'end')}
            number = _DECISION.sub(r'\1', item.decision_no)
            for key, other in (('start', 'end'), ('end', 'start')):
                value = period[key]
                if isinstance(value, str) and value not in dev_dates:
                    dates.setdefault(value, []).append((item.item_id, key, period[other], number))
    return amounts, dates


def _text_dates(text: str):
    for m in _DATE.finditer(text):
        month, day = int(m.group(2)), int(m.group(3))
        if 1 <= month <= 12 and 1 <= day <= 31:
            yield m.start(), f'{m.group(1)}-{month:02d}-{day:02d}'


def _text_amounts(text: str):
    for m in _AMOUNT.finditer(text):
        yield m.start(), int(m.group(0).replace(',', ''))


class _Scan:
    """What one text unit (a file, or a JSON leaf) holds: [(offset, kind)]; cached per JSON leaf."""

    def __init__(self, fragments, amounts, dates, names, secrets, label_names=()):
        self.fragments, self.amounts, self.dates = fragments, amounts, dates
        self.names, self.secrets, self.label_names = list(names), dict(secrets), list(label_names)
        self.cache = {}

    def raw(self, text: str) -> list[tuple[int, str]]:
        found = [(offset, _forbidden_kind(index)) for offset, index in _forbidden_spans(text)]
        for index, name in enumerate(self.names):      # across whitespace or a JSON line-break escape too
            found += [(m.start(), f'forbidden_name#{index}') for m in _name_pattern(name, _RAW_NAME_GAP).finditer(text)]
        for index, name in enumerate(self.label_names):
            found += [(offset, f'respondent_name#{index}') for offset in _find_all(text, name)]
        for name, value in self.secrets.items():
            found += [(offset, f'secret:{name}') for offset in _find_all(text, value)]
        return found

    def content(self, text: str, *, dates: bool, persons: bool, skip=frozenset()) -> list[tuple[int, str]]:
        """Test fragments, amounts and (when asked) dates and name-shaped strings other than the names in `skip`,
        with offsets in `text`."""
        found = [(offset, f'test_value:{self.amounts[value]}') for offset, value in _text_amounts(text)
                 if value in self.amounts]
        if dates:
            found += self._period_dates(text)
        if persons:
            found += [(offset, 'person_name') for offset, name, _ in privacy.name_spans(text) if name not in skip]
            found += [(offset, 'person_label') for offset, name in privacy.person_label_spans(text)
                      if name not in skip]
        squashed, starts, origins = _squash_map(text)
        for start, window in _windows(squashed, self.fragments):
            j = bisect.bisect_right(starts, start) - 1
            found.append((origins[j] + start - starts[j], self.fragments[window]))
        return found

    def _period_dates(self, text: str) -> list[tuple[int, str]]:
        """Test T2 dates that share a line with the other end of their period or with their decision's number."""
        found, start = [], 0
        for line in text.split('\n'):
            on_line = list(_text_dates(line))
            values = {value for _, value in on_line}
            for offset, value in on_line:
                for item_id, key, other, number in self.dates.get(value, ()):
                    if other in values or _has_number(line, number):
                        found.append((start + offset, f'test_date:{item_id}.{key}'))
            start += len(line) + 1
        return found

    def leaf(self, value, *, dates: bool, persons: bool, skip=frozenset()) -> list[str]:
        key = (value, dates, persons, skip)
        if key not in self.cache:
            if isinstance(value, int):
                kinds = [f'test_value:{self.amounts[value]}'] if value in self.amounts else []
            else:
                kinds = [kind for _, kind in [*self.raw(value),
                                              *self.content(value, dates=dates, persons=persons, skip=skip)]]
            self.cache[key] = kinds
        return self.cache[key]


def _has_number(text: str, number: str) -> bool:
    """`number` ('2099-001') in `text` not as part of a longer number."""
    return any(not text[offset - 1:offset].isdigit() and not text[offset + len(number):offset + len(number) + 1].isdigit()
               for offset in _find_all(text, number))


def _squash_map(text: str) -> tuple[str, list[int], list[int]]:
    """The text without whitespace, and for each run of non-space characters its start there and in `text`."""
    parts, starts, origins, n = [], [], [], 0
    for m in re.finditer(r'\S+', text):
        parts.append(m.group(0))
        starts.append(n)
        origins.append(m.start())
        n += len(m.group(0))
    return ''.join(parts), starts, origins


def _files(out: Path) -> list[Path]:
    return sorted(path for path in out.rglob('*') if not _SKIP & set(path.relative_to(out).parts))


def _read(path: Path) -> str | None:
    try:
        return path.read_text(encoding='utf-8')
    except (UnicodeDecodeError, OSError):
        return None


def _items_check(out: Path, split: dict, test_ids: set[str], drop: set[str], problems: list):
    """Canary, split and test/removed decisions of every item line; returns the development input texts (squashed),
    amounts and dates the content checks leave out."""
    dev_texts, amounts, dates = set(), set(), set()
    for path in sorted((out / 'data' / 'items').rglob('*.jsonl')):
        rel = path.relative_to(out).as_posix()
        with path.open(encoding='utf-8') as lines:
            for number, line in enumerate(lines, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    meta = row['meta']
                except (ValueError, KeyError, TypeError):
                    problems.append((rel, number, 'bad_item_line'))
                    continue
                if meta.get('canary') != CANARY:
                    problems.append((rel, number, 'missing_canary'))
                no = row.get('decision_no')
                if meta.get('split') != 'dev' or split.get(no) != 'dev':
                    problems.append((rel, number, 'not_dev'))
                if no in drop:
                    problems.append((rel, number, 'dropped_decision'))
                for item_id in {row.get('item_id'), meta.get('base_item_id')} & test_ids:
                    problems.append((rel, number, f'test_item:{item_id}'))
                dev_texts.update(s for s in (_squash(x) for x in _leaves(row.get('input')) if isinstance(x, str))
                                 if len(s) >= FRAGMENT)
                for value in _leaves([row.get('input'), row.get('answer')]):
                    if isinstance(value, int):
                        amounts.add(value)
                    else:
                        dates.update(date for _, date in _text_dates(value))
                if isinstance(row.get('decision_date'), str):
                    dates.add(row['decision_date'])
    return dev_texts, amounts, dates


def _runs_check(out: Path, split: dict, test_ids: set[str], drop: set[str], problems: list) -> None:
    runs = out / 'data' / 'runs'
    if not runs.is_dir():
        return
    for folder in sorted(path for path in runs.iterdir() if path.is_dir()):
        rel = folder.relative_to(out).as_posix()
        for path in sorted(folder.iterdir()):
            if path.name not in RUN_FILES:
                problems.append((f'{rel}/{path.name}', 0, 'unexpected_file'))
        try:
            manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
        except (OSError, ValueError):
            problems.append((f'{rel}/manifest.json', 0, 'bad_manifest'))
            continue
        for key in sorted(set(manifest) - set(MANIFEST_KEYS)):
            problems.append((f'{rel}/manifest.json', 1, f'manifest_key:{key}'))
        if manifest.get('split') != 'dev':
            problems.append((f'{rel}/manifest.json', 1, 'not_dev'))
        keys = []
        for name, allowed in (('results.jsonl', RESULT_KEYS), ('rescored.jsonl', RESCORED_KEYS)):
            path = folder / name
            if not path.is_file():
                continue
            for number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                for key in sorted(set(row) - set(allowed)):
                    problems.append((f'{rel}/{name}', number, f'row_key:{key}'))
                if name == 'results.jsonl':
                    keys.append((row.get('item_id'), row.get('variant'), row.get('mode')))
                    no = row.get('decision_no')
                    if row.get('split') != 'dev' or split.get(no) != 'dev':
                        problems.append((f'{rel}/{name}', number, 'not_dev'))
                    if no in drop:
                        problems.append((f'{rel}/{name}', number, 'dropped_decision'))
                    if row.get('item_id') in test_ids:
                        problems.append((f'{rel}/{name}', number, f'test_item:{row["item_id"]}'))
                else:
                    source = row.get('source_row')
                    if not (isinstance(source, int) and 1 <= source <= len(keys)
                            and keys[source - 1] == (row.get('item_id'), row.get('variant'), row.get('mode'))):
                        problems.append((f'{rel}/{name}', number, 'rescored_row'))
        if not (folder / 'results.jsonl').is_file():
            problems.append((f'{rel}/results.jsonl', 0, 'missing'))


def _lock_check(out: Path, test_items: list[Item], problems: list) -> None:
    rel = 'data/test/lock.json'
    try:
        lock = json.loads((out / rel).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        problems.append((rel, 0, 'missing_lock'))
        return
    if not isinstance(lock, dict) or set(lock) != set(LOCK_KEYS):
        problems.append((rel, 1, 'lock_keys'))
        return
    if test_items:
        if lock['sha256'] != testlock.make_lock(test_items)['sha256']:
            problems.append((rel, 1, 'lock_sha256'))
        if lock['count'] != len(test_items):
            problems.append((rel, 1, 'lock_count'))
    rel = 'data/test/answers_lock.json'
    try:
        answers = json.loads((out / rel).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        problems.append((rel, 0, 'missing_answers_lock'))
        return
    if not isinstance(answers, dict) or set(answers) != set(LOCK_KEYS):
        problems.append((rel, 1, 'answers_lock_keys'))
    elif test_items:
        if answers['sha256'] != testlock.answers_sha256(test_items):
            problems.append((rel, 1, 'answers_lock_sha256'))
        if answers['count'] != len(test_items):
            problems.append((rel, 1, 'answers_lock_count'))


def _allowed_spans(rel: str, text: str) -> list[tuple[int, int]]:
    """Where in `text` (the file `rel`) a removed decision's number may stand (DROPPED_NUMBER_PLACES)."""
    if rel not in DROPPED_NUMBER_PLACES:
        return []
    name = DROPPED_NUMBER_PLACES[rel]
    if name is None:
        return [(0, len(text))]
    table = re.search(rf'^{name} = \{{.*?^\}}', text, re.M | re.S)
    return [table.span()] if table else []


# A provider's request id or account message (saved rows keep only the error class: public_error). The account-error
# marker that the run code matches on may stand in code, so the message itself is looked for in data/ only.
_PROVIDER_DETAIL = re.compile(r'"request_id"\s*:\s*"|\breq_[A-Za-z0-9]{16,}|Plans\s*&\s*Billing')
_BILLING_TEXT = 'credit balance is too low'
# Files that are not UTF-8 text and may be published anyway (none: every published file must be readable text).
BINARY_ALLOWED = frozenset()
# The item and run files get the per-leaf checks; the other files (code, tests, docs, root files, codebook) are small
# and get every window of every test input looked up. data/rules (public notice and statute texts), the split file
# and the lock are left out: test inputs quote the statutes, and the split holds the test decisions' numbers.
_NOT_FULL_WINDOW = ('data/items/', 'data/runs/', 'data/rules/', 'data/splits/', 'data/test/')


# A run of letters that the inputs of this many test decisions or more share is a standard legal sentence (the
# commission's usual wording of a rule, a quoted judgment), not text that points at one test item.
BOILERPLATE_DECISIONS = 3


def load_test_texts(decisions: set[str], corpus: Path = paths.DATA / 'work' / 'decisions.jsonl') -> dict[str, str]:
    """{decision_no: full text} of `decisions` in the working corpus, for telling boilerplate from a test input in
    _full_window_check; {} when the corpus is not there (the check then counts the test inputs only, which flags
    more, not less)."""
    if not Path(corpus).is_file():
        return {}
    texts = {}
    with open(corpus, encoding='utf-8') as f:
        for line in f:
            if line.strip() and (row := json.loads(line))['decision_no'] in decisions:
                texts[row['decision_no']] = row['text']
    return texts


def _split_units(out: Path) -> dict[str, int]:
    """decision_no -> index of its unit in the tree's split file (a decision in no unit is a unit of its own)."""
    try:
        units = json.loads((out / 'data' / 'splits' / 'v0.json').read_text(encoding='utf-8')).get('units') or []
    except (OSError, ValueError):
        return {}
    return {no: index for index, unit in enumerate(units) for no in unit}


def _shared_widely(decisions: set[str], unit_of: dict[str, int]) -> bool:
    """BOILERPLATE_DECISIONS test decisions or more, from two split units or more (one case decided in parts, in one
    unit, can repeat its own facts)."""
    return len(decisions) >= BOILERPLATE_DECISIONS and len({unit_of.get(no, no) for no in decisions}) >= 2


def _full_window_check(out: Path, test_items: list[Item], public_texts, test_texts=None) -> list[tuple[str, int, str]]:
    """(path, line, 'test_fragment:<item id>') for every FRAGMENT-letter run (whitespace removed, at least _MIN_HANGUL
    Hangul syllables) of a test item's input found in a file outside _NOT_FULL_WINDOW, unless the run is in
    `public_texts` (squashed development inputs and notice/statute texts) or is boilerplate: in the inputs of
    BOILERPLATE_DECISIONS test decisions or more from two split units or more, or in that many of `test_texts`
    ({decision_no: full text} of the test decisions: a standard legal sentence that only one test input quotes is
    still in the reasoning of many decisions), likewise from two units.
    Every window of those files is indexed by hash and every window of every test input is looked up, so no run is
    missed between sampled fragments."""
    if not test_items:
        return []
    test_texts = {no: _squash(text) for no, text in (test_texts or {}).items()}
    unit_of = _split_units(out)
    files = {}
    for path in _files(out):
        rel = path.relative_to(out).as_posix()
        if path.is_file() and not rel.startswith(_NOT_FULL_WINDOW) and (text := _read(path)) is not None:
            files[rel] = (text, *_squash_map(text))
    index = {hash(squashed[i:i + FRAGMENT]) for _, squashed, _, _ in files.values()
             for i in range(len(squashed) - FRAGMENT + 1)}
    owners, decisions, cache = {}, defaultdict(set), {}
    for item in test_items:
        for text in _input_texts(item, cache):
            for i in range(len(text) - FRAGMENT + 1):
                window = text[i:i + FRAGMENT]
                if hash(window) in index:
                    owners.setdefault(window, item.item_id)
                    decisions[window].add(item.decision_no)
    owners = {window: item_id for window, item_id in owners.items()
              if _hangul(window) >= _MIN_HANGUL and not _shared_widely(decisions[window], unit_of)
              and not any(window in public for public in public_texts)
              and not _shared_widely({no for no, text in test_texts.items() if window in text}, unit_of)}
    found = []
    for rel, (text, squashed, starts, origins) in files.items():
        line_of = _LineOf(text)
        for start, window in _windows(squashed, owners):
            j = bisect.bisect_right(starts, start) - 1
            found.append((rel, line_of(origins[j] + start - starts[j]), f'test_fragment:{owners[window]}'))
    return found


def _bounded(text: str, number: str) -> bool:
    """`number` stands in `text` with no digit right before or after it."""
    return any(not text[offset - 1:offset].isdigit() and not text[offset + len(number):offset + len(number) + 1].isdigit()
               for offset in _find_all(text, number))


def check_tree(out: Path, test_items: list[Item], *, names=(), drop=(), secrets=None,
               dropped_items=(), require_reports: bool = False, label_names=(), test_texts=None) -> list[str]:
    """Problems of the public tree `out`, as '<path>:<line> <kind>' sorted by path and line (empty = passes).
    `test_items`: the test population (their fragments, answer values and ids must not be in the tree, nor a test
    decision's number under NO_TEST_NUMBERS: the split file is the only place for those); `names`:
    exact names that must not appear anywhere; `drop`: removed decisions (their numbers only in
    DROPPED_NUMBER_PLACES); `dropped_items`: the removed decisions' items (no window of their inputs anywhere);
    `secrets`: {name: value} of API keys (default: load_secrets()); `label_names`: the person names of the item labels
    (load_label_names(), reported by index); `test_texts`: the test decisions' full texts (load_test_texts), which
    tell boilerplate from a test input. Every text file gets every content check, and every JSON object of a
    .json or .jsonl file that has a respondent label next to an input must hold no person name there."""
    out = Path(out)
    drop = set(drop)
    secrets = load_secrets() if secrets is None else secrets
    problems = []
    if (out / INCOMPLETE).exists():
        problems.append((INCOMPLETE, 0, 'incomplete_export'))
    if require_reports:
        problems += [(f'docs/{name}', 0, 'missing_report') for _, name in REPORT_COMMANDS
                     if not (out / 'docs' / name).is_file()]
    for rel in NOT_PUBLIC:
        if (out / rel).exists():
            problems.append((rel, 0, 'not_public'))
    try:
        split = json.loads((out / 'data' / 'splits' / 'v0.json').read_text(encoding='utf-8'))['split']
    except (OSError, ValueError, KeyError):
        problems.append(('data/splits/v0.json', 0, 'missing_split'))
        split = {}
    test_ids = {item.item_id for item in test_items}
    dev_texts, dev_amounts, dev_dates = _items_check(out, split, test_ids, drop, problems)
    # The notice and statute texts (data/rules/**/*.txt) are public: a test input that quotes them shares windows with
    # them, and those windows are not used as test fragments.
    dev_texts |= {_squash(text) for path in sorted((out / 'data' / 'rules').rglob('*.txt'))
                  if (text := _read(path)) and not _SKIP & set(path.relative_to(out).parts)}
    _runs_check(out, split, test_ids, drop, problems)
    _lock_check(out, test_items, problems)
    amounts, dates = answer_values(test_items, dev_amounts, dev_dates)
    fragments = {window: f'test_fragment:{item_id}' for window, item_id in input_fragments(test_items, dev_texts).items()}
    for window, item_id in input_fragments(list(dropped_items), dev_texts).items():
        fragments.setdefault(window, f'dropped_text:{item_id}')
    scan = _Scan(fragments, amounts, dates, names, secrets, label_names)
    dropped = sorted(_DECISION.sub(r'\1', no) for no in drop)
    test_numbers = {_DECISION.sub(r'\1', no) for no, side in split.items() if side == 'test'}
    test_numbers |= {_DECISION.sub(r'\1', item.decision_no) for item in test_items}

    problems += _full_window_check(out, test_items, dev_texts, test_texts)
    for path in _files(out):
        rel = path.relative_to(out).as_posix()
        if not unicodedata.is_normalized('NFC', rel):
            problems.append((rel, 0, 'name_not_nfc'))
        problems += [(rel, 0, kind) for _, kind in scan.raw(rel)]
        problems += [(rel, 0, kind) for kind, numbers in (('dropped_decision', dropped), ('test_decision', test_numbers))
                     if any(_bounded(rel, number) for number in numbers)]
        if not path.is_file():
            continue
        text = _read(path)
        if text is None:
            if rel not in BINARY_ALLOWED:
                problems.append((rel, 0, 'not_text'))       # cannot be read, so cannot be checked
            continue
        line_of = _LineOf(text)
        problems += [(rel, line_of(offset), kind) for offset, kind in scan.raw(text)]
        problems += [(rel, line_of(m.start()), 'provider_detail') for m in _PROVIDER_DETAIL.finditer(text)]
        if rel.startswith('data/'):
            problems += [(rel, line_of(offset), 'provider_detail') for offset in _find_all(text, _BILLING_TEXT)]
        if rel.startswith(NO_TEST_NUMBERS):
            problems += [(rel, line_of(m.start()), 'test_decision') for m in _NUMBER.finditer(text)
                         if m.group(0) in test_numbers]
        allowed = _allowed_spans(rel, text)
        for number in dropped:
            for offset in _find_all(text, number):
                before, after = text[offset - 1:offset], text[offset + len(number):offset + len(number) + 1]
                if (not before.isdigit() and not after.isdigit()
                        and not any(start <= offset < end for start, end in allowed)):
                    problems.append((rel, line_of(offset), 'dropped_decision'))
        own_data = rel.startswith(('data/items/', 'data/runs/'))   # dates there are the development items' own
        # The tests' invented names pass in the test code only, not in the decision texts of tests/fixtures/.
        skip = INVENTED_NAMES if rel.startswith('tests/') and not rel.startswith('tests/fixtures/') else frozenset()
        if path.suffix == '.jsonl':
            for number, line in enumerate(text.splitlines(), 1):
                try:
                    row = json.loads(line) if line.strip() else None
                except ValueError:
                    problems.append((rel, number, 'bad_json'))
                    continue
                for value in _leaves(row):
                    problems += [(rel, number, kind)
                                 for kind in scan.leaf(value, dates=not own_data, persons=True, skip=skip)]
                problems += [(rel, number, 'unmasked_respondent') for _ in _unmasked_labels(row, skip)]
        else:
            problems += [(rel, line_of(offset), kind)
                         for offset, kind in scan.content(text, dates=not own_data, persons=True, skip=skip)]
            if path.suffix == '.json':
                try:
                    problems += [(rel, 0, 'unmasked_respondent') for _ in _unmasked_labels(json.loads(text), skip)]
                except ValueError:
                    problems.append((rel, 0, 'bad_json'))
    seen = sorted(set(problems), key=lambda p: (p[0], p[1], p[2]))
    return [f'{rel}:{line} {kind}' for rel, line, kind in seen]


def _removed_check(tree: Path, drop: set[str]) -> tuple[list[str], int | None]:
    """(problems, expected count): the manifest's removed_decisions against the development decisions of the drop list."""
    try:
        manifest = json.loads((tree / 'data' / 'items' / 'v0' / 'manifest.json').read_text(encoding='utf-8'))
        split = json.loads((tree / 'data' / 'splits' / 'v0.json').read_text(encoding='utf-8'))['split']
    except (OSError, ValueError, KeyError):
        return ['data/items/v0/manifest.json:0 missing_manifest'], None
    expected = sum(split.get(no) == 'dev' for no in drop)
    if manifest.get('removed_decisions') != expected:
        return ['data/items/v0/manifest.json:0 removed_decisions_mismatch'], expected
    return [], expected


def files_with_names(tree: Path, names) -> list[str]:
    """The files of `tree` (relative paths) that hold one of the exact `names` (any whitespace, or a JSON line-break
    escape, between the letters); the names are not returned."""
    patterns = [_name_pattern(unicodedata.normalize('NFC', name), _RAW_NAME_GAP) for name in names if name]
    found = []
    for path in _files(Path(tree)):
        if path.is_file() and (text := _read(path)) is not None and any(rx.search(text) for rx in patterns):
            found.append(path.relative_to(tree).as_posix())
    return found


def check_release(tree: Path, *, folder: Path = RELEASE_DATA, secrets: dict | None = None, test_items=None,
                  items_dir: Path = paths.DATA / 'items',
                  corpus: Path = paths.DATA / 'work' / 'decisions.jsonl') -> tuple[list[str], list[str]]:
    """(problems, what ran) of release-check on `tree`: check_tree, the README and data-card numbers, and in the
    source repository (has_private_lists) the private-list checks with the manifest's removed_decisions against the
    drop list. In a public clone the private-list checks cannot run, and the lines say they were skipped."""
    tree = Path(tree)
    secrets = load_secrets() if secrets is None else secrets
    private = has_private_lists(folder)
    if private:
        drop, names = load_drop(folder), load_names(folder)
        test_items = testlock._load_test_items() if test_items is None else test_items
        if not test_items:
            raise ValueError('원본 저장소인데 시험 문항이 없습니다: 시험 문항 대조 없이 검사하지 않습니다.')
        dropped = load_dropped_items(drop, items_dir / 'v0')
        test_texts = load_test_texts({item.decision_no for item in test_items}, corpus)
    else:
        drop, names, test_items, dropped, test_texts = set(), [], [], [], {}
    label_names = load_label_names(items_dir)
    problems = check_tree(tree, test_items, names=names, drop=drop, secrets=secrets, dropped_items=dropped,
                          require_reports=True, label_names=label_names, test_texts=test_texts)
    problems += check_doc_numbers(tree)
    files = sum(path.is_file() for path in _files(tree))
    ran = [f'공개 나무 파일 {files:,}개를 모두 검사함: 형식, 사람 이름 찾기, 시험 의결번호, 비밀 값 {len(secrets):,}개, '
           f'문항 라벨의 사람 이름 {len(label_names):,}개, README·자료 카드의 숫자']
    if private:
        found, expected = _removed_check(tree, drop)
        problems += found
        ran += [f'시험 문항 {len(test_items):,}개와 대조함: 입력 조각(시험 의결서 원문 {len(test_texts):,}건 가운데 '
                f'{BOILERPLATE_DECISIONS}건 이상, 분할 묶음 2개 이상에 있는 문구는 상투 문구로 봄), 정답 값, 잠금 해시',
                f'금지 이름 {len(names):,}개를 찾아봄',
                f'뺀 의결서 {len(drop):,}건(문항 {len(dropped):,}개)의 번호와 입력 조각을 찾아봄, '
                f'manifest의 removed_decisions를 목록의 개발 의결서 수({expected if expected is not None else "?"}건)와 대조함']
    else:
        ran.append('비공개 목록(뺀 의결서, 금지 이름)과 시험 문항이 없어 건너뜀: 시험 문항 대조, 금지 이름, 뺀 의결서. '
                   '아래 문제 수에는 이 검사들이 들어 있지 않음')
    return sorted(set(problems)), ran


# ---------------------------------------------------------------- numbers of the README and the data card

DOC_FILES = tuple(RELEASE_FILES.values())
# Where every number of DOC_FILES must come from (paths in the tree), plus the run manifests.
NUMBER_SOURCES = ('docs/평가_개발세트.md', 'docs/평가_오염.md', 'docs/평가_비용.md', 'docs/results_notes.md',
                  'docs/label_audit.md', 'data/items/v0/manifest.json', 'data/test/lock.json', 'data/splits/v0.json')
RUN_MANIFESTS = 'data/runs/*/manifest.json'
# A number: digits with thousands commas and a decimal part, then a unit (%, or a percentage-point unit). A number
# joined to a letter, a digit or '_' directly or through '.', ',' or '-' is part of a name, path, version or code
# (T3L1, v0.1, gpt-6.1, 19-1-8, SHA-256): ranges are written with '–' or '~'.
_DOC_NUMBER = re.compile(r'(?<![0-9A-Za-z_])(?<![0-9A-Za-z][.,\-])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(?![0-9A-Za-z_]|[.,]\d)'
                         r'(\s?(?:%p|pp(?![A-Za-z])|%|percentage points?))?')
_HEX64 = re.compile(r'(?<![0-9A-Za-z])[0-9a-f]{64}(?![0-9A-Za-z])')
_MONTHS = 'January|February|March|April|May|June|July|August|September|October|November|December'
# Literals that are not measured values, blanked before the numbers are read: fenced code (commands, answer formats),
# link targets, dates, years where the words around make them years (2016년, from 2016, 2010 to 2026, 2016–2019, the
# 2026 notice), statute and notice numbers (items only as 'item N of Article …'), licence and version strings, model
# names, list markers. Any other number, a four-digit one too, must come from a source.
_DOC_LITERALS = re.compile('|'.join((
    r'```.*?```',
    r'https?://[^\s)>\]]+', r'\]\([^)\s]*\)',
    r'(?<!\d)(?:19|20)\d\d-\d\d-\d\d(?:T[0-9:+]+)?', r'(?<!\d)(?:19|20)\d\d\.\s?\d{1,2}\.\s?\d{1,2}\.?',
    rf'(?<!\d)\d{{1,2}} (?:{_MONTHS})', r'(?<!\d)\d{1,2}월(?:\s?\d{1,2}일)?',
    r'(?<![\d,.])(?:19|20)\d\d(?=년)',
    r'\b(?:[Ff]rom|[Ss]ince|[Uu]ntil|[Bb]efore|[Aa]fter|[Ii]n|to) (?:19|20)\d\d(?![\d%]|[.,]\d|\s?(?:items?|decisions?)\b)',
    r'(?<![\d,.])(?:19|20)\d\d\s?[–~]\s?(?:19|20)\d\d(?![\d%]|[.,]\d)',
    r'(?<![\d,.])(?:19|20)\d\d(?= (?:notice|version)\b)',
    r'제\s?\d+(?:-\d+)?(?:\s?[·ㆍ,]\s?\d+)*\s?(?:조|항|호)(?:의\s?\d+)?',
    r'Articles? \d+(?:\(\d+\))*(?:(?:, | and | to |–)\d+(?:\(\d+\))*)*',
    r'(?:[Ss]ubparagraphs?|[Pp]aragraphs?) \d+(?:(?:, | and | to |–)\d+)*', r'No\. (?:19|20)\d\d-\d+',
    r'[Ii]tems? \d+(?:(?:, | and )\d+)*(?= of (?:Article|the article)\b)',
    r'CC BY \d\.\d', r'(?<![\w.])v?\d+\.\d+\.\d+(?![\w.])', r'Python \d+(?:\.\d+)*',
    r'(?:Haiku|Sonnet|Opus|Fable) \d\.\d(?![\d%])(?!\s?(?:%|pp))',
    r'^[ \t>]*\d+\.[ \t]',
)), re.S | re.M)


def _number_kind(unit: str | None) -> str:
    unit = (unit or '').strip()
    return 'plain' if not unit else 'pct' if unit == '%' else 'pp'


def _doc_numbers(text: str):
    """(offset, (kind, value), as written) of every number in `text`; value without thousands commas."""
    for m in _DOC_NUMBER.finditer(text):
        value = m.group(1).replace(',', '') + (m.group(2) or '')
        yield m.start(), (_number_kind(m.group(3)), value), m.group(0).strip()


def _blank(text: str, pattern) -> str:
    """`text` with every match of `pattern` replaced by spaces (newlines kept, so offsets and lines stay)."""
    return pattern.sub(lambda m: re.sub(r'[^\n]', ' ', m.group(0)), text)


def _derived_numbers(out: Path) -> set[tuple[str, str]]:
    """Counts the documents may state that no source writes out: the published items of all tasks, the
    decisions those items come from, the development and test decisions of the split, the development decisions
    left after the removal, and the saved runs."""
    found = {str(len(list(out.glob(RUN_MANIFESTS))))}
    decisions = set()
    for path in sorted((out / 'data' / 'items' / 'v0').glob('*.jsonl')):
        for line in (_read(path) or '').splitlines():
            try:
                decisions.add(json.loads(line)['decision_no'])
            except (ValueError, KeyError, TypeError):
                pass
    if decisions:
        found.add(str(len(decisions)))
    removed = None
    try:
        manifest = json.loads((out / 'data' / 'items' / 'v0' / 'manifest.json').read_text(encoding='utf-8'))
        found.add(str(sum(row['items'] for row in manifest['tasks'].values())))
        removed = manifest.get('removed_decisions')
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    try:
        split = Counter(json.loads((out / 'data' / 'splits' / 'v0.json').read_text(encoding='utf-8'))['split'].values())
        found.update(str(count) for count in split.values())
        if isinstance(removed, int) and 0 <= removed <= split['dev']:
            found.add(str(split['dev'] - removed))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    return {('plain', value) for value in found}


def check_doc_numbers(out: Path) -> list[str]:
    """Numbers of the README, the Korean README, the citation file and the data card that no source holds, as
    '<path>:<line> unsourced_number <number as written>' (a missing document: '<path>:0 missing_doc').

    Sources: NUMBER_SOURCES and the run manifests of the tree, read as text; a number matches one of the same kind
    (percent, percentage points, other) and the same digits, so 78% does not match 77.5% nor 77.5 points 77.5%.
    A 64-digit hex string must be in a source as it is (the test lock). Literals that are not measurements
    (_DOC_LITERALS) are skipped; the counts of _derived_numbers count as sourced."""
    out = Path(out)
    sources, hashes = _derived_numbers(out), set()
    for path in [*(out / rel for rel in NUMBER_SOURCES), *sorted(out.glob(RUN_MANIFESTS))]:
        text = _read(path) if path.is_file() else None
        if text is None:
            continue
        hashes.update(_HEX64.findall(text))
        sources.update(key for _, key, _ in _doc_numbers(text))
    problems = []
    for rel in DOC_FILES:
        text = _read(out / rel) if (out / rel).is_file() else None
        if text is None:
            problems.append(f'{rel}:0 missing_doc')
            continue
        line_of = _LineOf(text)
        found = [(m.start(), m.group(0)) for m in _HEX64.finditer(text) if m.group(0) not in hashes]
        plain = _blank(_blank(text, _HEX64), _DOC_LITERALS)
        found += [(offset, written) for offset, key, written in _doc_numbers(plain) if key not in sources]
        problems += [f'{rel}:{line_of(offset)} unsourced_number {written}' for offset, written in sorted(found)]
    return problems
