"""Select evaluation items and run resumable, budgeted evaluations."""

import fcntl
import hashlib
import json
import math
import os
import random
import re
import subprocess
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from threading import Condition
from tempfile import NamedTemporaryFile

from . import eval_prompts, eval_tasks, grader, item_sets, models, paths, providers, refs, testlock
from .items import ITEMS_DIR, TASKS, Item, load_split


RUNS_DIR = paths.DATA / 'runs'
MAX_TOKENS = providers.MAX_TOKENS
DEFAULT_OUTPUT_TOKENS = 1500
DEFAULT_SEED = 20261125


def _sample(by_decision: dict[str, list[Item]], limit: int, rng: random.Random) -> list[Item]:
    decisions = sorted(by_decision)
    rng.shuffle(decisions)
    strata = deque()
    for decision in decisions:
        members = sorted(by_decision[decision], key=lambda item: item.item_id)
        rng.shuffle(members)
        strata.append(members)

    selected = []
    while strata and len(selected) < limit:
        members = strata.popleft()
        selected.append(members.pop())
        if members:
            strata.append(members)
    return selected


def select_items(split: str, tasks: list[str], per_task: int | None, seed: int = DEFAULT_SEED,
                 exclude_long: bool = True) -> list[Item]:
    selected, _ = _select_items(split, tasks, per_task, seed, exclude_long)
    return selected


def _select_items(split, tasks, per_task, seed, exclude_long):
    if split not in ('dev', 'test'):
        raise ValueError('분할은 dev, test 중 하나여야 합니다.')
    if any(task not in TASKS for task in tasks):
        raise ValueError('알 수 없는 평가 과제입니다.')
    if per_task is not None and per_task < 0:
        raise ValueError('과제별 문항 수는 0 이상이어야 합니다.')

    splits = load_split()['split']
    strata = {task: defaultdict(list) for task in tasks}
    items = testlock.load_checked_items(splits) if split == 'test' else grader.iter_items(tasks=strata)
    excluded_long_count = 0
    for item in items:
        if item.task not in strata or splits.get(item.decision_no) != split or item.meta.get('split') != split:
            continue
        if exclude_long and item.meta.get('long'):
            excluded_long_count += 1
            continue
        strata[item.task][item.decision_no].append(item)
    selected = []
    for task, by_decision in strata.items():
        if per_task is None:
            selected.extend(item for members in by_decision.values() for item in members)
        else:
            selected.extend(_sample(by_decision, per_task, random.Random(f'{seed}|{task}')))
    return selected, excluded_long_count


def pilot_sample(n: int = 100, seed: int = DEFAULT_SEED) -> list[Item]:
    """Draw complete non-long development clusters from decision-year strata."""
    selected, _ = _pilot_selection(n, seed)
    return selected


def _pilot_selection(n, seed):
    if n < 1:
        raise ValueError('비용 시험 표본 수는 1 이상이어야 합니다.')
    items, excluded = _select_items('dev', TASKS, None, seed, True)
    population = Counter(item.task for item in items)
    if any(population[task] < 5 for task in TASKS):
        raise ValueError('비용 시험에 쓸 개발 문항이 과제마다 5개 이상 있어야 합니다.')

    clusters = defaultdict(list)
    for item in sorted(items, key=lambda item: item.item_id):
        clusters[item.decision_no].append(item)
    remaining = sorted((members[0].decision_date[:4], decision) for decision, members in clusters.items())
    year_sizes = Counter(year for year, _ in remaining)
    random.Random(seed).shuffle(remaining)  # Stable random order for ties within and across years.
    cluster_counts = {decision: Counter(item.task for item in members) for decision, members in clusters.items()}

    selected = []
    sampled_years = Counter()
    sampled_tasks = Counter()

    def year_share(entry):
        year, _ = entry
        return sampled_years[year] / year_sizes[year]

    while remaining:
        missing = [task for task in TASKS if sampled_tasks[task] < 5]
        if missing:
            # Reserve room for stratified draws by filling rare-task quotas with fewer items.
            task = min(missing, key=population.__getitem__)
            shortage = 5 - sampled_tasks[task]
            candidates = [entry for entry in remaining if cluster_counts[entry[1]][task]]
            year, decision = min(candidates, key=lambda entry: (
                len(clusters[entry[1]]) / min(shortage, cluster_counts[entry[1]][task]), year_share(entry)))
        else:
            room = n - len(selected)
            fitting = [entry for entry in remaining if len(clusters[entry[1]]) <= room]
            if not fitting:
                smallest = min(len(clusters[decision]) for _, decision in remaining)
                if smallest >= 2 * room:
                    break  # Stopping here is at least as close to the target as adding another cluster.
                fitting = [entry for entry in remaining if len(clusters[entry[1]]) == smallest]
            year, decision = min(fitting, key=year_share)

        remaining.remove((year, decision))
        selected.extend(clusters[decision])
        sampled_years[year] += 1
        sampled_tasks.update(cluster_counts[decision])
    return selected, excluded


@dataclass
class RunPlan:
    run_id: str
    model_id: str
    variants: tuple
    mode: str
    items: list[Item]
    est_input_tokens: int
    est_cached_tokens: int
    est_cost_usd: float
    effort: str | None
    template_hash: str
    max_tokens: int
    output_token_estimates: dict[str, dict]
    split: str | None
    tasks: tuple[str, ...]
    per_task: int | None
    seed: int
    exclude_long: bool
    excluded_long_count: int
    pilot_n: int | None = None
    smoke: bool = False
    item_set: str = 'v0'
    derived_template_hash: str | None = None


@dataclass(frozen=True)
class _Request:
    item: Item
    variant: str
    mode: str
    prompt: providers.Prompt
    input_tokens: int
    cached_tokens: int
    estimated_cost: float
    reservation: float
    fingerprints: dict[str, str]

    @property
    def key(self) -> tuple:
        return self.item.item_id, self.variant, self.mode


def _requests(spec, items, variants, mode, completed=None, *, max_tokens=MAX_TOKENS,
              output_token_estimates=None) -> list[list[_Request]]:
    decisions = defaultdict(list)
    for item in sorted(items, key=lambda item: (item.decision_no, item.item_id)):
        decisions[item.decision_no].append(item)

    groups = []
    explicit_chat_cache = providers.uses_explicit_chat_cache(spec)
    for members in decisions.values():
        requests = []
        prefixes = {}
        for item in members:
            output = (output_token_estimates[item.task]['tokens'] if output_token_estimates is not None
                      else min(DEFAULT_OUTPUT_TOKENS, max_tokens))
            reference = refs.refs_for(item) if mode == 'open' else None
            input_hash = _sha256(item.input)
            for variant in variants:
                prompt = eval_tasks.prompt(item, variant, mode, reference)
                fingerprints = _fingerprints(input_hash, prompt)
                key = item.item_id, variant, mode
                if completed is not None:
                    previous = completed.get(key)
                    if previous and _matches(previous, fingerprints):
                        continue
                    completed.pop(key, None)
                prefix = prompt.cached_prefix
                prefix_key = (prompt.system, prefix)
                seen = prefix_key in prefixes
                prefix = prefixes.setdefault(prefix_key, prefix)
                prompt = providers.Prompt(prompt.system, prefix, prompt.question)
                size = len(prompt.system) + len(prefix) + len(prompt.question)
                cacheable = len(prefix) + (len(prompt.system) if explicit_chat_cache and prefix else 0)
                cached = cacheable if seen and spec.price_cache_read > 0 else 0
                write = cacheable if not cached and spec.price_cache_write > 0 else 0
                estimate = providers.cost_usd(spec, size - cached - write, output, cached, write)
                # Cache reads can miss on any attempt, including retries and resumed work.
                reserve_write = cacheable if spec.price_cache_write > 0 else 0
                reservation = providers.cost_usd(spec, (size - reserve_write) * 1.1, max_tokens,
                                                 cache_write_tokens=reserve_write * 1.1)
                reservation = max(reservation, providers.cost_usd(spec, size * 1.1, max_tokens))
                requests.append(_Request(item, variant, mode, prompt, size, cached, estimate, reservation, fingerprints))
        if requests:
            groups.append(requests)
    return groups


def _git_version() -> dict:
    version = dict(commit=None, dirty=None)
    options = dict(cwd=paths.REPO, text=True, stderr=subprocess.DEVNULL,
                   env={**os.environ, 'GIT_OPTIONAL_LOCKS': '0'})
    try:
        version['commit'] = subprocess.check_output(['git', 'rev-parse', 'HEAD'], **options).strip()
        version['dirty'] = bool(subprocess.check_output(
            ['git', 'status', '--porcelain', '--untracked-files=normal', '--', 'kab/'], **options))
    except (OSError, subprocess.CalledProcessError):
        pass
    return version


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _sha256(value) -> str:
    return hashlib.sha256(_json(value).encode('utf-8')).hexdigest()


def _fingerprints(input_hash, prompt):
    return dict(input_sha256=input_hash, prompt_sha256=_sha256(
        (prompt.system, prompt.cached_prefix, prompt.question)))


def _matches(row, fingerprints):
    return all(row.get(field) == digest for field, digest in fingerprints.items())


def prompt_for_row(row, item, templates=None):
    mode = row['mode']
    reference = refs.refs_for(item) if mode == 'open' else None
    return eval_tasks.prompt(item, row['variant'], mode, reference, templates=templates)


def _row_fingerprints(row, item, templates=None):
    return _fingerprints(_sha256(item.input), prompt_for_row(row, item, templates))


def _as_run(row, item) -> bool:
    """The row was saved before the release masked names in the item's input (meta.masked_after_run): it matches the
    input and prompt hashes recorded for the input as it was run, not the masked input."""
    return (bool(item.meta.get('masked_after_run')) and row.get('input_sha256') == item.meta.get('input_sha256_as_run')
            and row.get('prompt_sha256') in item.meta.get('prompt_sha256_as_run', ()))


def current_prompt(row, items, templates=None):
    """The prompt of the current item for a saved row, or None when the row is stale (another item, input or prompt).
    For an item masked after the runs, the as-run hashes decide (_as_run) and the prompt is the masked one."""
    item = items.get(row['item_id'])
    if (item is None or item.meta.get('excluded_by_review') or item.task != row['task']
            or item.decision_no != row['decision_no']):
        return None
    if _as_run(row, item):
        return prompt_for_row(row, item, templates)
    if row.get('input_sha256') != _sha256(item.input):
        return None
    prompt = prompt_for_row(row, item, templates)
    return prompt if _matches(row, _fingerprints(row['input_sha256'], prompt)) else None


def plan_split(model_id, split, tasks, per_task, variants=('A', 'B', 'C'), mode='closed', *,
               seed=DEFAULT_SEED, exclude_long=True, max_tokens=MAX_TOKENS, smoke=False) -> RunPlan:
    items, excluded = _select_items(split, tasks, per_task, seed, exclude_long)
    return plan_run(model_id, items, variants, mode, max_tokens=max_tokens, split=split, tasks=tasks,
                    per_task=per_task, seed=seed, exclude_long=exclude_long, excluded_long_count=excluded, smoke=smoke)


def plan_pilot(model_id, n=100, variants=('A',), mode='closed', *, seed=DEFAULT_SEED) -> RunPlan:
    items, excluded = _pilot_selection(n, seed)
    return plan_run(model_id, items, variants, mode, split='dev', tasks=TASKS, seed=seed,
                    excluded_long_count=excluded, pilot_n=n)


def plan_set(model_id: str, set_name: str, tasks: list[str], per_task: int | None,
             variants=('A',), mode='closed', *, seed=DEFAULT_SEED) -> RunPlan:
    if per_task is not None and per_task < 0:
        raise ValueError('과제별 문항 수는 0 이상이어야 합니다.')
    items = [item for item in item_sets.load_set(set_name, tasks=tasks) if not item.meta.get('excluded_by_review')]
    if set_name != 'mem':
        base_ids = {item.item_id for item in select_items('dev', tasks, per_task, seed)}
        items = [item for item in items if item.meta.get('base_item_id') in base_ids]
    eligible = [item for item in items if not item.meta.get('long')]
    return plan_run(model_id, eligible, variants, mode, split='dev', tasks=tasks, seed=seed, item_set=set_name,
                    per_task=None if set_name == 'mem' else per_task, excluded_long_count=len(items) - len(eligible))


def plan_run(model_id: str, items: list[Item], variants=('A', 'B', 'C'), mode='closed', *,
             max_tokens=MAX_TOKENS, split=None, tasks=None, per_task=None, seed=DEFAULT_SEED,
             exclude_long=True, excluded_long_count=0, pilot_n=None, smoke=False, item_set=item_sets.BASE) -> RunPlan:
    spec = models.REGISTRY[model_id]
    variants = tuple(variants)
    if not variants or len(set(variants)) != len(variants) or any(v not in eval_prompts.VARIANTS for v in variants):
        raise ValueError('평가 판은 A, B, C에서 중복 없이 골라야 합니다.')
    if mode not in ('closed', 'open'):
        raise ValueError('평가 방식은 closed, open 중 하나여야 합니다.')
    item_ids = sorted(item.item_id for item in items)
    if len(set(item_ids)) != len(items):
        raise ValueError('평가 계획에 같은 문항 ID가 두 번 들어 있습니다.')
    if type(max_tokens) is not int or max_tokens < 1:
        raise ValueError('최대 출력 토큰 수는 1 이상의 정수여야 합니다.')
    if item_set != item_sets.BASE:
        if item_set not in item_sets.SET_NAMES:
            raise ValueError('알 수 없는 파생 문항 묶음입니다.')
        if split not in (None, 'dev') or any(item.meta.get('split') != 'dev' for item in items):
            raise ValueError('파생 문항 묶음은 개발 세트에서만 평가할 수 있습니다.')

    item_tasks = tuple(sorted({item.task for item in items}))
    estimates = _output_token_estimates(model_id, item_tasks, max_tokens)
    groups = _requests(spec, items, variants, mode, max_tokens=max_tokens, output_token_estimates=estimates)
    requests = [request for group in groups for request in group]
    template_hash = eval_prompts.template_hash()
    identity = (model_id, spec.effort, variants, mode, item_ids, template_hash, max_tokens)
    framing_texts = sorted((item.item_id, item.input['framing_text']) for item in items
                           if item.task == 'T3L1' and item.input.get('framing_text'))
    if framing_texts:
        identity += (framing_texts,)
    derived_hash = eval_prompts.derived_template_hash()
    if item_set != item_sets.BASE:
        identity += ('item_set', item_set, derived_hash)
    digest = hashlib.sha256(_json(identity).encode('utf-8'))
    run_id = f'{model_id}-{mode}-{digest.hexdigest()[:20]}'
    splits = {item.meta.get('split') for item in items}
    return RunPlan(
        run_id=run_id, model_id=model_id, variants=variants, mode=mode, items=list(items),
        est_input_tokens=sum(r.input_tokens for r in requests), est_cached_tokens=sum(r.cached_tokens for r in requests),
        est_cost_usd=math.fsum(r.estimated_cost for r in requests), effort=spec.effort, template_hash=template_hash,
        max_tokens=max_tokens, output_token_estimates=estimates, split=split or (splits.pop() if len(splits) == 1 else None),
        tasks=item_tasks if tasks is None else tuple(tasks), per_task=per_task, seed=seed, exclude_long=exclude_long,
        excluded_long_count=excluded_long_count, pilot_n=pilot_n, smoke=smoke,
        item_set=item_set, derived_template_hash=derived_hash,
    )


def _result_rows(file, *, repair: bool = False):
    offset = 0
    for line in file:
        if not line.endswith(b'\n'):
            if repair:
                file.truncate(offset)
            break
        if line.strip():
            yield json.loads(line)
        offset += len(line)


def _row_key(row) -> tuple:
    return row['item_id'], row['variant'], row['mode']


def _latest_rows(rows) -> dict:
    return {_row_key(row): (number, row) for number, row in enumerate(rows, 1)}


def _read_latest(run_dir: Path, filename='results.jsonl') -> dict:
    try:
        with (run_dir / filename).open('rb') as results:
            return _latest_rows(_result_rows(results))
    except FileNotFoundError:
        return {}


def _http_status(message):
    match = re.match(r'^(?:ProviderError · )?HTTP (\d{3})\b', message)
    return int(match[1]) if match else None


# Credit/quota exhaustion says nothing about the item: a later run after the refill must re-call it.
_ACCOUNT_ERROR_MARKERS = ('credit balance is too low', 'insufficient_quota')


def _is_done(row) -> bool:
    error = row.get('error')
    if error is None or error.split(' · ', 1)[0] == 'ModelMismatch':
        return True
    status = row.get('http_status') or _http_status(error)
    if any(marker in error for marker in _ACCOUNT_ERROR_MARKERS):
        return False
    return (status is not None and 400 <= status < 500 and status != 429
            and row.get('cost_basis') == 'unbilled' and not row.get('may_be_billed'))


def done_keys(run_dir: Path) -> set[tuple]:
    return {key for key, (_, row) in _read_latest(run_dir).items() if _is_done(row)}


def latest_results(run_dir: Path) -> list[dict]:
    """Return one row per call key, using a rescore only for its original response."""
    return _with_rescores(run_dir, _read_latest(run_dir))


def _with_rescores(run_dir, original):
    rescored = _read_latest(run_dir, 'rescored.jsonl')
    latest = []
    for key, (number, row) in original.items():
        _, updated = rescored.get(key, (None, {}))
        if updated.get('source_row') == number:
            row = {**row, 'score': updated['score'], 'grade_error': updated['grade_error']}
        latest.append(row)
    return latest


def _regradable(row) -> bool:
    """A saved response the grader can score again (the rows eval-rescore rewrites)."""
    return row.get('error') is None and isinstance(row.get('raw'), str) and row.get('stop_reason') != 'refusal'


_NO_SECRETS = re.compile(r'(?!)')


def admissible(row, items, templates, manifest) -> bool:
    """A saved row the reports may count and score again (independent review): its variant and task are ones the
    run's manifest planned, its split is the item's (and the run's), and its item and prompt fingerprints
    match the current item under the run's template (current_prompt). A manifest without variants or
    tasks does not limit them."""
    item = items.get(row['item_id'])
    if item is None:
        return False
    split = item.meta.get('split')
    return (row.get('variant') in manifest.get('variants', (row.get('variant'),))
            and row.get('task') in manifest.get('tasks', (row.get('task'),))
            and row.get('split', split) == split and manifest.get('split') in (None, split)
            and current_prompt(row, items, templates) is not None)


_RUN_TEMPLATES = object()


def current_scores(run_dir, original, items, manifest, templates=_RUN_TEMPLATES) -> tuple[list[dict], set[tuple]]:
    """One row per call key, every admissible saved response scored again against the current
    items (independent review), and the keys whose score on file (results.jsonl or rescored.jsonl) differs from the
    current one (eval-rescore stores it). A report then never shows a score made against an older gold next
    to new ones, whether or not eval-rescore ran after the items changed. A row without a response keeps its
    row; a response that is not admissible (no current item, another prompt fingerprint, split or variant)
    keeps its saved score and is not counted as changed (the reports drop it as stale). `templates`: the
    run's (eval_prompts.templates_for_run(manifest) when not given; None = this checkout's)."""
    if templates is _RUN_TEMPLATES:
        templates = eval_prompts.templates_for_run(manifest)
    latest, changed = [], set()
    for row in _with_rescores(run_dir, original):
        item = items.get(row['item_id'])
        if _regradable(row) and admissible(row, items, templates, manifest):
            grade = _grade(item, row['raw'], _NO_SECRETS)
            score = json.loads(json.dumps(grade['score'], ensure_ascii=False))     # as stored
            if (score, grade['grade_error']) != (row.get('score'), row.get('grade_error')):
                changed.add(_row_key(row))
                row = {**row, 'score': score, 'grade_error': grade['grade_error']}
        latest.append(row)
    return latest, changed


def _output_token_estimates(model_id, tasks, max_tokens):
    observed = {task: [] for task in tasks}
    for path in RUNS_DIR.glob('*/manifest.json'):
        try:
            manifest = json.loads(path.read_text(encoding='utf-8'))
            if (manifest.get('model_id') != model_id or manifest.get('stopped') is not None
                    or manifest.get('completed_calls') != manifest['planned_calls']):
                continue
            latest = _read_latest(path.parent)
        except (OSError, ValueError, KeyError):
            continue
        for _, row in latest.values():
            task = row.get('task')
            tokens = (row.get('usage') or {}).get('output_tokens')
            if task in observed and row.get('error') is None and type(tokens) is int and tokens >= 0:
                observed[task].append(tokens)
    return {task: dict(tokens=min(median(values) if values else DEFAULT_OUTPUT_TOKENS, max_tokens),
                       source='median' if values else 'default')
            for task, values in observed.items()}


def _redactions() -> re.Pattern:
    names = {spec.key_env for spec in models.REGISTRY.values() if spec.key_env}
    values = {os.environ.get(name) for name in names} - {None, ''}
    return re.compile('|'.join(re.escape(secret) for secret in sorted(names | values, key=len, reverse=True)) or r'(?!)')


def _redact(value, secrets):
    if isinstance(value, str):
        return secrets.sub('[가림]', value)
    if isinstance(value, dict):
        return {_redact(k, secrets): _redact(v, secrets) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact(v, secrets) for v in value]
    return value


def _may_be_billed(error, status):
    if error.may_be_billed is not None:
        return error.may_be_billed
    return not (status is not None and 400 <= status < 500)


def _error_cost(spec, request, error, billable, max_tokens) -> tuple[float, str]:
    if error.cost_usd is not None:
        return error.cost_usd, 'reported'
    if not billable:
        return 0.0, 'unbilled'
    if error.usage is None:
        return request.reservation, 'worst_case'
    usage = error.usage
    reported_input = usage.total_input_tokens or sum(n or 0 for n in (
        usage.input_tokens, usage.cache_read_tokens, usage.cache_write_tokens,
    ))
    return max(request.reservation, providers.cost_usd(spec, reported_input, max_tokens)), 'worst_case'


def _grade(item, raw, secrets) -> dict:
    try:
        parsed = _redact(grader.parse_answer(raw, item.task), secrets)
        score = asdict(eval_tasks.score(item, raw))
        return dict(parsed=parsed, score=score, grade_error=None)
    except Exception as error:
        return dict(parsed=None, score=None, grade_error=_redact(f'{type(error).__name__} · {error}', secrets))


def _result(spec, request, secrets, max_tokens, retries, billable_retries) -> tuple[dict, bool]:
    item = request.item
    row = dict(item_id=item.item_id, task=item.task, decision_no=item.decision_no, split=item.meta.get('split'),
               model_id=spec.model_id, variant=request.variant, mode=request.mode,
               raw=None, parsed=None, score=None, grade_error=None, served_model=None, stop_reason=None,
               error=None, retries=retries, billable_retries=billable_retries, reasoning_tokens=None,
               **request.fingerprints)
    retryable = False
    try:
        result = providers.call(spec, request.prompt, max_tokens=max_tokens, retry=False)
    except (providers.ModelMismatch, providers.ProviderError) as error:
        status = error.http_status or _http_status(str(error))
        billable = _may_be_billed(error, status)
        charge, basis = _error_cost(spec, request, error, billable, max_tokens)
        retryable = isinstance(error, providers.ProviderError) and (
            error.connection_error or status == 429 or (status is not None and 500 <= status < 600)
        )
        row.update(error=_redact(f'{type(error).__name__} · {error}', secrets),
                   served_model=_redact(error.served_model, secrets),
                   usage=asdict(error.usage) if error.usage is not None else None,
                   cost_usd=error.cost_usd, latency_s=error.latency_s, http_status=status, may_be_billed=billable,
                   reasoning_tokens=error.usage.reasoning_tokens if error.usage else None)
    else:
        charge, basis = result.cost_usd, 'reported'
        usage = providers.Usage(result.input_tokens, result.output_tokens, result.cache_read_tokens,
                                result.cache_write_tokens,
                                result.input_tokens + result.cache_read_tokens + result.cache_write_tokens,
                                result.reasoning_tokens)
        row.update(raw=_redact(result.text, secrets), served_model=_redact(result.served_model, secrets),
                   stop_reason=_redact(result.stop_reason, secrets), usage=asdict(usage),
                   cost_usd=result.cost_usd, latency_s=result.latency_s, reasoning_tokens=result.reasoning_tokens)
        if result.stop_reason != 'refusal':
            row.update(_grade(item, result.text, secrets))
    row['cost_basis'] = basis
    row['budget_cost_usd'] = charge
    return row, retryable


class _RunState:
    """Share budget reservations, the result stream and the error streak across decisions."""

    def __init__(self, results, history, budget):
        self.results = results
        self.done = set()
        self.result_rows = len(history)
        self.reported_cost = math.fsum(row['cost_usd'] for row in history if row['cost_usd'] is not None)
        self.spent = math.fsum(row['budget_cost_usd'] for row in history)
        self.budget = budget
        self.stopped = None
        self.errors = 0
        self.reserved = {}
        self.changed = Condition()

    def stop(self, reason):
        with self.changed:
            if self.stopped is None:
                self.stopped = reason
            self.changed.notify_all()

    def reserve(self, request):
        required = request.reservation
        with self.changed:
            while self.stopped is None:
                if self.spent + required > self.budget:
                    self.stop('budget')
                elif math.fsum((self.spent, required, *self.reserved.values())) <= self.budget:
                    self.reserved[request.key] = required
                    return True
                else:
                    self.changed.wait()
            return False

    def record(self, request, row, *, final_attempt):
        with self.changed:
            self.results.write(_json_line(row))
            self.results.flush()
            self.result_rows += 1
            if _is_done(row):
                self.done.add(request.key)
            else:
                self.done.discard(request.key)
            self.reported_cost += row['cost_usd'] or 0.0
            self.spent += row['budget_cost_usd']
            del self.reserved[request.key]
            if final_attempt:
                self.errors = self.errors + 1 if row['error'] is not None else 0
            # The budget is checked on the cost estimated from the token counts and the price table (kab/models.py),
            # reserved before each request and settled after it. It stops the run; it is not a cap on what the
            # provider bills.
            if self.spent > self.budget:
                self.stop('budget')
            if self.errors >= 5:
                self.stop('errors')
            self.changed.notify_all()


def _write_manifest(path, manifest, state):
    manifest.update(actual_cost_usd=state.reported_cost, budget_cost_usd=state.spent,
                    completed_calls=len(state.done), result_rows=state.result_rows, stopped=state.stopped)
    temporary = path.with_suffix('.tmp')
    temporary.write_bytes(_json_line(manifest))
    temporary.replace(path)


def _json_line(row) -> bytes:
    return (_json(row) + '\n').encode('utf-8', errors='backslashreplace')


@contextmanager
def _run_lock(run_dir):
    with (run_dir / '.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError('이 평가 폴더에서 이미 작업 중입니다.') from None
        yield


def run(plan: RunPlan, budget_usd: float, workers: int = 4, *, on_preflight=None,
        runs_dir: Path | None = None) -> Path:
    splits = load_split()['split']
    if plan.item_set != item_sets.BASE and (plan.split != 'dev' or any(
            item.meta.get('split') != 'dev' or splits.get(item.decision_no) != 'dev' for item in plan.items)):
        raise ValueError('파생 문항 묶음은 개발 세트에서만 평가할 수 있습니다.')
    test_items = [item for item in plan.items if plan.split == 'test' or item.meta.get('split') == 'test'
                  or splits.get(item.decision_no) == 'test']
    if plan.split == 'test' or test_items:
        testlock.check_selection(test_items, splits)
    if not math.isfinite(budget_usd) or budget_usd < 0 or workers < 1:
        raise ValueError('예산은 0 이상인 유한한 수, 작업자 수는 1 이상이어야 합니다.')
    if Path(plan.run_id).name != plan.run_id or plan.run_id in ('', '..'):
        raise ValueError('평가 실행 ID를 폴더 이름으로 쓸 수 없습니다.')
    spec = models.REGISTRY[plan.model_id]
    run_dir = (RUNS_DIR if runs_dir is None else runs_dir) / plan.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = run_dir / 'manifest.json'
    with _run_lock(run_dir), (run_dir / 'results.jsonl').open('a+b') as results:
        results.seek(0)
        history = list(_result_rows(results, repair=True))
        state = _RunState(results, history, budget_usd)
        completed = {key: row for key, (_, row) in _latest_rows(history).items() if _is_done(row)}
        planned_keys = {(item.item_id, variant, plan.mode) for item in plan.items for variant in plan.variants}
        completed = {key: row for key, row in completed.items() if key in planned_keys}
        groups = _requests(spec, plan.items, plan.variants, plan.mode, completed, max_tokens=plan.max_tokens,
                           output_token_estimates=plan.output_token_estimates)
        state.done = set(completed)
        remaining = math.fsum(r.estimated_cost for group in groups for r in group)
        if on_preflight is not None:
            on_preflight(len(state.done), sum(map(len, groups)), remaining)

        version = _git_version()
        manifest = json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.exists() else dict(
            run_id=plan.run_id, model_id=plan.model_id, effort=plan.effort, variants=plan.variants, mode=plan.mode,
            git_commit=version['commit'], template_hash=plan.template_hash, date=datetime.now(timezone.utc).isoformat(),
            split=plan.split, tasks=plan.tasks, per_task=plan.per_task, seed=plan.seed, exclude_long=plan.exclude_long,
            excluded_long_count=plan.excluded_long_count, max_tokens=plan.max_tokens,
            planned_calls=len(plan.items) * len(plan.variants), smoke=plan.smoke,
        )
        if plan.smoke and not manifest.get('smoke'):
            raise ValueError('기존 평가 실행을 smoke로 바꿀 수 없습니다.')
        if manifest.setdefault('item_set', plan.item_set) != plan.item_set:
            raise ValueError('기존 평가 실행의 문항 묶음이 평가 계획과 다릅니다.')
        manifest.setdefault('derived_template_hash', plan.derived_template_hash)
        commits = manifest.setdefault('git_commits', [])
        if not commits or commits[-1] != version:
            commits.append(version)
        manifest.update(budget_usd=budget_usd, est_cost_usd=plan.est_cost_usd,
                        est_input_tokens=plan.est_input_tokens, est_cached_tokens=plan.est_cached_tokens,
                        output_token_estimates=plan.output_token_estimates, remaining_est_cost_usd=remaining)
        if plan.pilot_n is not None:
            manifest['pilot_n'] = plan.pilot_n
        framing_ids = {item.item_id.rpartition('-F')[0] for item in plan.items
                       if item.task == 'T3L1' and item.meta.get('framing')}
        if framing_ids:
            manifest['framing_sample_ids'] = sorted(framing_ids)
        _write_manifest(manifest_path, manifest, state)
        try:
            if groups and state.spent + remaining > budget_usd:
                state.stop('budget_preflight')
            elif groups:
                _execute(groups, spec, state, workers, plan.max_tokens)
        finally:
            _write_manifest(manifest_path, manifest, state)
    return run_dir


def _manifest_time(value, path: Path) -> datetime:
    try:
        stamp = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        raise ValueError(f'매니페스트 시각을 읽을 수 없습니다. {path}') from None
    return stamp.replace(tzinfo=timezone.utc) if stamp.tzinfo is None else stamp


def _item_manifest_time(path: Path, *, require_created_at=False) -> datetime:
    with path.open(encoding='utf-8') as source:
        manifest = json.load(source)
        if not isinstance(manifest, dict):
            raise ValueError(f'문항 매니페스트 형식이 올바르지 않습니다. {path}')
        if require_created_at or 'created_at' in manifest:
            return _manifest_time(manifest.get('created_at'), path)
        for key in ('created', 'generated_at', 'date'):
            if key in manifest:
                return _manifest_time(manifest[key], path)
        return datetime.fromtimestamp(os.fstat(source.fileno()).st_mtime, timezone.utc)


def backfill_hashes(run_dir: Path, *, write: bool = False) -> dict:
    """Fill legacy result fingerprints in place, retaining row order and existing digests."""
    path = run_dir / 'results.jsonl'
    lock = _run_lock(run_dir) if write else nullcontext()
    with lock, path.open('rb') as source:
        if source.seek(0, os.SEEK_END):
            source.seek(-1, os.SEEK_END)
            if source.read(1) != b'\n':
                raise ValueError('평가 결과 마지막 줄이 완성되지 않았습니다. 실행이 끝났는지 확인해 주세요.')
        source.seek(0)
        rows = list(_result_rows(source))
        legacy = [row for row in rows if not (row.get('input_sha256') and row.get('prompt_sha256'))]
        if not legacy:
            return dict(updated=0, missing=0)
        manifest_path = run_dir / 'manifest.json'
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        run_time = _manifest_time(manifest.get('date'), manifest_path)
        set_name = manifest.get('item_set', item_sets.BASE)
        derived = set_name != item_sets.BASE
        item_manifest = item_sets.set_manifest_path(set_name) if derived else ITEMS_DIR / 'manifest.json'
        if _item_manifest_time(item_manifest, require_created_at=derived) > run_time:
            raise ValueError(f'문항 매니페스트가 평가 실행보다 나중에 만들어져 해시를 채울 수 없습니다. {run_dir}')
        tasks = sorted({row['task'] for row in legacy})
        items = item_sets.items_for_manifest(manifest, tasks=tasks, include_excluded=True)
        templates = eval_prompts.templates_for_run(manifest)
        changes = {}
        missing = 0
        for row in legacy:
            item = items.get(row['item_id'])
            if item is None or item.task != row['task'] or item.decision_no != row['decision_no']:
                missing += 1
                continue
            values = _row_fingerprints(row, item, templates)
            existing = {key: row[key] for key in values if row.get(key)}
            if not _matches(values, existing):
                missing += 1
                continue
            changes[id(row)] = dict(row, **values)
            changes[id(row)].setdefault('reasoning_tokens', None)
        if changes and write:
            temporary = NamedTemporaryFile(dir=run_dir, delete=False)
            temp_path = Path(temporary.name)
            try:
                with temporary:
                    source.seek(0)
                    records = iter(rows)
                    for line in source:
                        if line.strip():
                            update = changes.get(id(next(records)))
                            if update is not None:
                                line = _json_line(update)
                        temporary.write(line)
                temp_path.replace(path)
            finally:
                temp_path.unlink(missing_ok=True)
        return dict(updated=len(changes), missing=missing)


def rescore(run_dir: Path) -> Path:
    run_dir = Path(run_dir)
    if not (run_dir / 'results.jsonl').is_file():
        raise ValueError('평가 결과 파일(results.jsonl)이 없습니다.')
    with _run_lock(run_dir):
        latest = _read_latest(run_dir)
        candidates = [(number, row) for number, row in latest.values() if _regradable(row)]
        needed = {row['item_id'] for _, row in candidates}
        tasks = sorted({row['task'] for _, row in candidates})
        manifest = json.loads((run_dir / 'manifest.json').read_text(encoding='utf-8'))
        items = {item_id: item for item_id, item in item_sets.items_for_manifest(manifest, tasks=tasks).items()
                 if item_id in needed}
        splits = load_split()['split']
        test_ids = {row['item_id'] for _, row in candidates
                    if row.get('split') == 'test' or splits.get(row.get('decision_no')) == 'test'}
        test_items = [item for item in items.values() if item.item_id in test_ids or item.meta.get('split') == 'test'
                      or splits.get(item.decision_no) == 'test']
        if test_ids or test_items:
            testlock.check_selection(test_items, splits)

        templates = eval_prompts.templates_for_run(manifest) if candidates else None
        out = run_dir / 'rescored.jsonl'
        temporary = out.with_suffix('.tmp')
        secrets = _redactions()
        with temporary.open('wb') as results:
            for number, row in candidates:
                item_id, variant, mode = _row_key(row)
                if current_prompt(row, items, templates) is None:
                    continue
                grade = _grade(items[item_id], row['raw'], secrets)
                results.write(_json_line(dict(item_id=item_id, variant=variant, mode=mode,
                                              task=row['task'], source_row=number, score=grade['score'],
                                              grade_error=grade['grade_error'])))
        temporary.replace(out)
    return out


def _execute(groups, spec, state, workers, max_tokens):
    secrets = _redactions()
    schedule = (*providers.RETRY_DELAYS_S, None)

    def decision(requests):
        try:
            for request in requests:
                billable_retries = 0
                for retries, delay in enumerate(schedule):
                    if not state.reserve(request):
                        return
                    row, retryable = _result(spec, request, secrets, max_tokens, retries, billable_retries)
                    final_attempt = not retryable or delay is None
                    state.record(request, row, final_attempt=final_attempt)
                    if final_attempt or state.stopped is not None:
                        break
                    billable_retries += row['cost_basis'] == 'worst_case'
                    time.sleep(delay)
        except BaseException:
            state.stop('interrupted')
            raise

    if workers == 1 or len(groups) == 1:
        for group in groups:
            decision(group)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            try:
                for _ in pool.map(decision, groups):
                    pass
            except BaseException:
                state.stop('interrupted')
                raise
