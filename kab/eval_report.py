"""Aggregate saved development evaluations without sending model requests."""

import json
from collections import Counter, defaultdict
from dataclasses import asdict
from itertools import combinations
from math import fsum, sqrt
from pathlib import Path
from statistics import mean, median

from . import items as items_mod
from . import eval_prompts, eval_run, eval_selection, grader, item_sets, models, paths
from .grader import T5_STEPS
from .sections import squash
from .items import load_split
from .report import wilson

REPORT_PATH = paths.REPO / 'docs' / '평가_개발세트.md'
SMALL_SAMPLE = 30
T1_PARTS = ('mapped', 'exact')
T3_TASKS = ('T3L1', 'T3L2')
T3_PARTS = ('gravity', 'base_rate_in_band', 'exact')
T5_PARTS = (*T5_STEPS, 'final')
PART_LABELS = dict(mapped='조문 번호를 맞춰 비교 (mapped)', exact='조문 번호 그대로 비교 (exact)',
                   base='기본액', after_adj1='1차 조정 뒤', after_adj2='2차 조정 뒤', final='최종액')
T3_PART_LABELS = dict(gravity='등급', base_rate_in_band='기준율이 정답 등급 구간 안',
                      exact='참고: 등급과 기준율까지 정확히')
T3_EXACT_LABEL = '참고: 율까지 정확히'
T3_GRADES = ('매우중대', '중대', '중대성약함')
MODE_LABELS = {'closed': '닫힌책', 'open': '열린책'}
CLUSTER_SE_LABEL = '의결서 묶음 단위 군집 표준오차(문항 가중)'


def cluster_se(values: list[float], clusters: list[str]) -> float | None:
    """Return the cluster-robust standard error of the item mean."""
    members = defaultdict(list)
    for value, cluster in zip(values, clusters, strict=True):
        members[cluster].append(value)
    n_clusters = len(members)
    if n_clusters < 2:
        return None
    center = mean(values)
    squared_residuals = fsum(fsum(value - center for value in group)**2 for group in members.values())
    return sqrt(n_clusters / (n_clusters - 1) * squared_residuals) / len(values)


def unit_of(decision_no: str, split_file: dict) -> str:
    """Use the first sorted decision number as the unit's identifier."""
    for unit in split_file.get('units', ()):
        if decision_no in unit:
            return min(unit)
    return decision_no


def _is_dev(row, split_file):
    return (row.get('split', 'dev') == 'dev'
            and ('split' not in split_file or split_file['split'].get(row['decision_no']) == 'dev'))


def _outcome(row):
    if row.get('error') is not None or row.get('grade_error') is not None:
        return 'error'
    if row.get('stop_reason') == 'refusal':
        return 'refusal'
    if row.get('score') is None:
        return 'error'
    if row['score'].get('parse_fail'):
        return 'parse_fail'
    return 'format_error' if row['score'].get('format_error') else 'answered'


def _is_correct(row, part=None):
    if _outcome(row) != 'answered':
        return False
    if part is None and row['task'] == 'T1':
        part = 'mapped'
    score = row['score']
    if part == 'exact' and row['task'] in T3_TASKS:
        return t3_exact(score['parts'])
    return bool(score['correct'] if part is None else score['parts'].get(part))


def t3_exact(parts) -> bool:
    """The T3 reference score: grade and the exact gold rate. Rows graded before the in-band
    score name the rate part base_rate_pct."""
    return bool(parts.get('gravity') and parts.get('base_rate_exact', parts.get('base_rate_pct')))


def is_t3_exact(row) -> bool:
    return _is_correct(row, 'exact')


def _sample_size(rows, clusters):
    return dict(n=len(rows), n_items=len(clusters),
                n_decisions=len({row['decision_no'] for row in rows}), n_clusters=len(set(clusters)))


def _item_values(rows, scores, split_file):
    by_item = defaultdict(list)
    decisions = {}
    for row, score in zip(rows, scores, strict=True):
        item_id = row['item_id']
        by_item[item_id].append(score)
        decisions[item_id] = row['decision_no']
    values = [mean(item_scores) for item_scores in by_item.values()]
    clusters = [unit_of(decisions[item_id], split_file) for item_id in by_item]
    return values, clusters


def _accuracy(rows, split_file, part=None):
    scores = [_is_correct(row, part) for row in rows]
    values, clusters = _item_values(rows, scores, split_file)
    n_items = len(values)
    item_correct = fsum(values)
    has_interval = n_items and (n_items < SMALL_SAMPLE or item_correct in (0, n_items))
    return dict(**_sample_size(rows, clusters), n_correct=sum(scores),
                acc=item_correct / n_items if n_items else None, se=cluster_se(values, clusters),
                wilson95=wilson(item_correct, n_items) if has_interval else None)


def summarize(rows: list[dict], *, split_file: dict | None = None, planned_variants=None) -> list[dict]:
    """Collect scores and coverage for each model, task and mode."""
    split_file = load_split() if split_file is None else split_file
    planned_variants = {} if planned_variants is None else planned_variants
    groups = defaultdict(list)
    for row in rows:
        if _is_dev(row, split_file):
            groups[row['model_id'], row['task'], row['mode']].append(row)

    summary = []
    for key, group in sorted(groups.items()):
        model_id, task, mode = key
        outcomes = Counter(_outcome(row) for row in group)
        answered = [row for row in group if _outcome(row) == 'answered']
        by_variant = defaultdict(list, {variant: [] for variant in planned_variants.get(key, ())})
        for row in group:
            by_variant[row['variant']].append(row)
        variants = {variant: _accuracy(calls, split_file) for variant, calls in sorted(by_variant.items())}
        variant_items = [{row['item_id'] for row in calls} for calls in by_variant.values()]
        common_items = set.intersection(*variant_items)
        rates = [mean(_is_correct(row) for row in calls if row['item_id'] in common_items)
                 for calls in by_variant.values()] if common_items else []
        common_rows = [row for row in group if row['item_id'] in common_items]
        variant_mean = _accuracy(common_rows, split_file)
        result = dict(model_id=model_id, task=task, mode=mode, **_accuracy(group, split_file),
                      variants=variants, variants_incomplete=any(items != common_items for items in variant_items),
                      variant_mean=variant_mean, acc_mean=variant_mean['acc'],
                      acc_min=min(rates, default=None),
                      acc_max=max(rates, default=None),
                      parse_fail=outcomes['parse_fail'], refusal=outcomes['refusal'], error=outcomes['error'],
                      format_error=outcomes['format_error'], answered=_accuracy(answered, split_file),
                      off_table=len({row['item_id'] for row in group if row.get('off_table')}),
                      cost_usd=fsum(row.get('attempt_cost_usd', row.get('cost_usd')) or 0 for row in group))
        if task == 'T1':
            result['parts'] = {part: _accuracy(group, split_file, part) for part in T1_PARTS}
        elif task in T3_TASKS:
            result['parts'] = {part: _accuracy(group, split_file, part) for part in T3_PARTS}
        elif task in ('T5syn', 'T5orig'):
            result['parts'] = {part: _accuracy(group, split_file, part) for part in T5_PARTS}
            distances = [row['score']['log_dist'] for row in answered if row['score'].get('log_dist') is not None]
            result['log_dist_median'] = median(distances) if distances else None
            result['log_dist_n'] = len(distances)
        summary.append(result)
    return summary


FAILURE_KINDS = ('correct', 'wrong', 'missing', 'format_error', 'parse_fail', 'refusal', 'error')


def _failure_kind(row) -> str:
    """One kind per response: the _outcome classes, with an answered response split into correct (the main
    score), missing (a required answer key absent: the grader's parts['missing:<key>']) and wrong."""
    outcome = _outcome(row)
    if outcome != 'answered':
        return outcome
    if _is_correct(row):
        return 'correct'
    parts = row['score'].get('parts') or {}
    return 'missing' if any(key.startswith('missing:') and hit for key, hit in parts.items()) else 'wrong'


def failure_breakdown(rows, *, split_file: dict | None = None) -> list[dict]:
    """Responses per model, task and mode by why they were scored as they were. Keys: model_id, task, mode,
    n (responses) and a count for each of FAILURE_KINDS; refusal and error are kept so that the kinds add up to
    n. The '틀린 까닭' table of write_markdown prints every kind, refusal and error included."""
    split_file = load_split() if split_file is None else split_file
    groups = defaultdict(Counter)
    for row in rows:
        if _is_dev(row, split_file):
            groups[row['model_id'], row['task'], row['mode']][_failure_kind(row)] += 1
    return [dict(model_id=model_id, task=task, mode=mode, n=sum(counts.values()),
                 **{kind: counts[kind] for kind in FAILURE_KINDS})
            for (model_id, task, mode), counts in sorted(groups.items())]


def paired_diff(rows, model_a, model_b, task, *, split_file=None) -> dict:
    """Average the A minus B differences per item after matching variant and mode."""
    split_file = load_split() if split_file is None else split_file
    matched = {model_a: {}, model_b: {}}
    for row in rows:
        model = row['model_id']
        if model in matched and row['task'] == task and _is_dev(row, split_file):
            matched[model][row['item_id'], row['variant'], row['mode']] = row
    pairs = sorted(matched[model_a].keys() & matched[model_b].keys())
    left = [matched[model_a][key] for key in pairs]
    differences = [_is_correct(a) - _is_correct(matched[model_b][key]) for key, a in zip(pairs, left)]
    values, clusters = _item_values(left, differences, split_file)
    return dict(**_sample_size(left, clusters), mean=mean(values) if values else None,
                se=cluster_se(values, clusters))


def _dev_run_rows(run_dir, manifest, split_file, items=None, absent=None):
    """`absent` (a Counter, filled in): per item id, the saved development responses (one per variant) whose item
    is not in `items` any more."""
    if items is None:
        items = item_sets.items_for_manifest(manifest)
    templates = eval_prompts.templates_for_run(manifest)
    result_path = run_dir / 'results.jsonl'
    before = result_path.stat()
    with result_path.open('rb') as results:
        attempts = list(eval_run._result_rows(results))
    latest, rescored_now = eval_run.current_scores(run_dir, eval_run._latest_rows(attempts), items, manifest,
                                                   templates)
    after = result_path.stat()
    if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
        raise ValueError('집계 중 평가 결과가 바뀌었습니다. 저장이 끝난 뒤 다시 실행해 주세요.')
    candidates = [row for row in latest if _is_dev(row, split_file)]
    usable = {}
    if absent is not None:
        absent.update(row['item_id'] for row in candidates if row['item_id'] not in items)
    for row in candidates:
        if row['model_id'] != manifest['model_id'] or row['mode'] != manifest['mode']:
            raise ValueError(f'평가 결과의 모델 또는 방식이 실행 기록과 다릅니다. {run_dir}')
        item = items.get(row['item_id'])
        if (item is not None and item.meta.get('split') == 'dev'
                and eval_run.admissible(row, items, templates, manifest)):
            usable[eval_run._row_key(row)] = row
    costs = defaultdict(list)
    for row in attempts:
        key = eval_run._row_key(row)
        latest_row = usable.get(key)
        if (latest_row is not None and row.get('cost_usd') is not None and _is_dev(row, split_file)
                and row['model_id'] == manifest['model_id']
                and all(row.get(field) == latest_row[field] for field in ('input_sha256', 'prompt_sha256'))):
            costs[key].append(row['cost_usd'])
    return ([dict(row, attempt_cost_usd=fsum(costs[key]), run_id=manifest['run_id'])
             for key, row in usable.items()], len(latest), len(candidates) - len(usable),
            len(rescored_now & usable.keys()))


def t3_baseline(items, task) -> tuple[str, float] | None:
    """(grade, rate) of the T3 baseline: the most frequent gold grade of the given (dev) items and the most
    frequent gold rate of that grade (ties: the smaller rate)."""
    golds = [item.answer for item in items if item.task == task]
    if not golds:
        return None
    grades = Counter(gold['gravity'] for gold in golds)
    grade = min(grades, key=lambda g: (-grades[g], T3_GRADES.index(g) if g in T3_GRADES else len(T3_GRADES)))
    rates = Counter(float(gold['base_rate_pct']) for gold in golds if gold['gravity'] == grade)
    return grade, min(rates, key=lambda r: (-rates[r], r))


def _baseline_cell(task, keys, items, split_file):
    guess = t3_baseline(items.values(), task)
    if guess is None or not keys:
        return None
    raw = json.dumps({'gravity': guess[0], 'base_rate_pct': guess[1]}, ensure_ascii=False)
    rows = []
    for item_id, variant in sorted(keys):
        item = items.get(item_id)
        if item is None:
            return None
        score = asdict(grader.score(item, raw))
        rows.append(dict(item_id=item_id, variant=variant, task=task, decision_no=item.decision_no, score=score))
    return (f'기준선: 늘 {guess[0]} + {guess[1]:g}%', '개발 세트 최빈 등급과 그 등급의 최빈 율',
            _accuracy(rows, split_file), _accuracy(rows, split_file, 'exact'))


def _predicted_grade(row):
    parsed = row.get('parsed') if _outcome(row) == 'answered' else None
    grade = parsed.get('gravity') if isinstance(parsed, dict) else None
    grade = squash(grade) if isinstance(grade, str) else None
    return grade if grade in T3_GRADES else None


def _t3_groups(rows) -> dict:
    """{(task, mode): {model: {(item_id, variant): row}}} of the T3 rows."""
    groups = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        if row['task'] in T3_TASKS:
            groups[row['task'], row['mode']][row['model_id']][row['item_id'], row['variant']] = row
    return groups


def grade_bias(rows, items) -> dict:
    """{(task, mode): {model: Counter((gold grade, predicted grade or None))}} over the items every model
    of that task and mode has (the common items of the score table)."""
    out = {}
    for key, model_rows in sorted(_t3_groups(rows).items()):
        comparable = set.intersection(*(set(group) for group in model_rows.values()))
        out[key] = {model: Counter((items[item_id].answer['gravity'], _predicted_grade(group[item_id, variant]))
                                   for item_id, variant in sorted(comparable) if item_id in items)
                    for model, group in sorted(model_rows.items())}
    return out


T3_BAND_BASES = ('listed', 'violation_end', 'decision_date', 'none')


def t3_samples(rows, items) -> dict:
    """What the common T3 items of grade_bias are: {'grades': {(task, mode): {'n', 'stated': Counter, 'relabelled'}},
    'overlap': {mode: {'decisions', 'pairs'}}}. The gold grade is the grade of the applied rate; 'stated' counts the
    grade the decision's sentence states (meta.stated_gravity where the rate's grade differs, else the gold grade) and
    'relabelled' the items where the two differ. 'overlap' counts the decisions and the (decision, respondent) pairs
    that the T3L1 and T3L2 common items share. 'bands' counts, over every development item of each T3 task, how the 고시
    version of the gold band was found (meta.rate_band.basis, audit_t3.applied_versions; 'none' without a band), the
    items with several versions ('several': the overlap of their bands) and those whose bands differ ('ambiguous'),
    both {basis: items}."""
    bands = {}
    for task in T3_TASKS:
        task_items = [item for item in items.values() if item.task == task]
        if task_items:
            found = Counter((item.meta.get('rate_band') or {}).get('basis', 'none') for item in task_items)
            several = Counter(item.meta['rate_band']['basis'] for item in task_items
                              if ',' in (item.meta.get('rate_band') or {}).get('version', ''))
            ambiguous = Counter((item.meta.get('rate_band') or {}).get('basis', 'none') for item in task_items
                                if item.meta.get('band_ambiguous'))
            bands[task] = {'n': len(task_items), **{basis: found.get(basis, 0) for basis in T3_BAND_BASES},
                           'several': dict(several), 'ambiguous': dict(ambiguous)}
    grades, ids = {}, {}
    for (task, mode), model_rows in sorted(_t3_groups(rows).items()):
        common = sorted({item_id for item_id, _ in set.intersection(*(set(group) for group in model_rows.values()))
                         if item_id in items})
        ids[task, mode] = common
        grades[task, mode] = {
            'n': len(common),
            'stated': Counter(items[i].meta.get('stated_gravity') or items[i].answer['gravity'] for i in common),
            'relabelled': sum(1 for i in common if items[i].meta.get('gravity_from_rate'))}
    overlap = {}
    for mode in sorted({mode for _, mode in ids}):
        first, second = ids.get(('T3L1', mode)), ids.get(('T3L2', mode))
        if first and second:
            pairs = [{(items[i].decision_no, items[i].respondent) for i in group} for group in (first, second)]
            overlap[mode] = {'decisions': len({no for no, _ in pairs[0]} & {no for no, _ in pairs[1]}),
                             'pairs': len(pairs[0] & pairs[1])}
    return {'grades': grades, 'overlap': overlap, 'bands': bands}


def _model_rows(rows, runs):
    """{(task, mode): {model: {(item_id, variant): row}}}; every model with a run in the mode is present, with no
    rows when it has none of the task."""
    groups = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        groups[row['task'], row['mode']][row['model_id']][row['item_id'], row['variant']] = row
    for (task, mode), model_rows in groups.items():
        for run in runs:
            if run['mode'] == mode:
                model_rows.setdefault(run['model_id'], {})
    return groups


def _comparable(model_rows) -> set:
    """The (item_id, variant) pairs every model has: the items of the common tables."""
    return set.intersection(*(set(group) for group in model_rows.values()))


def common_items(run_dirs, mode: str, variant: str = 'A') -> dict[str, set[str]]:
    """Per task, the ids of the development items that every model of the selected runs (none given:
    docs/평가_실행목록.json) has in `mode` and `variant`, as in the report's common tables."""
    rows, runs, *_ = _read_selected(run_dirs)
    return {task: ids for (task, row_mode), model_rows in sorted(_model_rows(rows, runs).items())
            if row_mode == mode and (ids := {item_id for item_id, v in _comparable(model_rows) if v == variant})}


def _common_comparisons(rows, split_file, runs, items=None):
    run_by_id = {run['run_id']: run for run in runs}
    for (task, mode), model_rows in sorted(_model_rows(rows, runs).items()):
        mode_runs = [run for run in runs if run['mode'] == mode]
        comparable = _comparable(model_rows)
        item_sets = [{key[0] for key in group} for group in model_rows.values()]
        warning = any(ids != item_sets[0] for ids in item_sets[1:])
        variants = sorted({key[1] for key in comparable})
        different_templates = len({run['template_hash'] for run in mode_runs}) > 1
        off_table_count = len({item_id for group in model_rows.values() for (item_id, variant), row in group.items()
                               if (item_id, variant) in comparable and row.get('off_table')})
        cells = []
        for model, group in sorted(model_rows.items()):
            subset = [group[key] for key in sorted(comparable)]
            sources = {row['run_id'] for row in group.values()}
            if not sources:
                sources = {run['run_id'] for run in runs if run['model_id'] == model and run['mode'] == mode}
            designs = sorted({eval_selection.design_label(run_by_id[run_id]) for run_id in sources})
            exact = _accuracy(subset, split_file, 'exact') if task in T3_TASKS else None
            cells.append((model, ' / '.join(designs), _accuracy(subset, split_file), exact))
        if task in T3_TASKS and items is not None and (baseline := _baseline_cell(task, comparable, items, split_file)):
            cells.append(baseline)
        yield task, mode, warning, different_templates, variants, off_table_count, cells


def _read_selected(run_dirs):
    """(latest rows, runs, development items, split file, planned variants) of the selected runs."""
    selected = eval_selection.read_runs(run_dirs)
    split_file = load_split()
    items = {item_id: item for item_id, item in item_sets.items_for_manifest({}).items()
             if item.meta.get('split') == 'dev'}
    flagged_ids = {item.item_id for item in items.values()
                   if item.task in T3_TASKS and not item.meta.get('rate_band')}
    latest = {}
    runs = []
    planned_variants = defaultdict(set)
    for folder, manifest in selected:
        absent = Counter()
        rows, recorded, stale, rescored_now = _dev_run_rows(folder, manifest, split_file, items, absent)
        for task in manifest.get('tasks', ()):
            planned_variants[manifest['model_id'], task, manifest['mode']].update(manifest.get('variants', ()))
        for row in rows:
            key = row['model_id'], row['item_id'], row['variant'], row['mode']
            latest[key] = dict(row, off_table=row['item_id'] in flagged_ids)
            planned_variants[row['model_id'], row['task'], row['mode']].update(manifest.get('variants', ()))
        reasoning = [row['reasoning_tokens'] for row in rows if row.get('reasoning_tokens') is not None]
        runs.append(dict(manifest, recorded_calls=recorded, stale_calls=stale, rescored_now=rescored_now, absent_items=sorted(absent),
                         absent_calls=sum(absent.values()),
                         median_reasoning=median(reasoning) if reasoning else None, reasoning_count=len(reasoning)))
    return list(latest.values()), runs, items, split_file, planned_variants


def report_runs(run_dirs, out: Path) -> Path:
    """Report the current development items from an explicit set of runs."""
    rows, runs, items, split_file, planned_variants = _read_selected(run_dirs)
    if not rows:
        raise ValueError('현재 문항 및 지시문과 일치하는 개발 세트 결과가 없습니다. 이전 실행은 해시를 먼저 채워 주세요.')
    summary = summarize(rows, split_file=split_file, planned_variants=planned_variants)
    models_by_task = defaultdict(list)
    for row in summary:
        models_by_task[row['task'], row['mode']].append(row['model_id'])
    by_mode = defaultdict(list)
    for row in rows:
        by_mode[row['mode']].append(row)
    pairs = []
    for (task, mode), model_ids in sorted(models_by_task.items()):
        for a, b in combinations(model_ids, 2):
            diff = paired_diff(by_mode[mode], a, b, task, split_file=split_file)
            if diff['n']:
                pairs.append(dict(diff, task=task, mode=mode, model_a=a, model_b=b))
    common = list(_common_comparisons(rows, split_file, runs, items))
    long_count = eval_run._select_items('dev', items_mod.TASKS, None, eval_run.DEFAULT_SEED, True)[1]
    write_markdown(summary, out, runs=runs, pairs=pairs, common=common, bias=grade_bias(rows, items),
                   failures=failure_breakdown(rows, split_file=split_file), long_count=long_count,
                   removed=_removed_decisions(), samples=t3_samples(rows, items))
    return out


def _coverage(metric):
    return f'[{metric["n_items"]:,} / {metric["n_decisions"]:,}]'


def _se(metric):
    return f'{metric["se"] * 100:.1f}%p' if metric['se'] is not None else '—'


def _interval(metric):
    bounds = metric['wilson95']
    return f' (Wilson 95% {bounds[0]:.1%}~{bounds[1]:.1%})' if bounds else ''


def _rate(metric):
    if metric['acc'] is None:
        return '—'
    return f'{metric["acc"]:.1%}{_interval(metric)}'


def _long_note(runs, long_count=None):
    """The long-item rule, in the words of the cost report (same count: the current development items the runs'
    selection drops). Nothing when no run used the rule or the count is not known."""
    if not any(run.get('exclude_long') for run in runs):
        return None
    if long_count is None:
        counts = {run.get('excluded_long_count') for run in runs if run.get('exclude_long')}
        if len(counts) != 1 or None in counts:
            return None
        long_count = counts.pop()
    return f'기준선 실행은 입력이 긴 문항 {long_count:,}개를 뺐다(평가 비용 보고서와 같은 기준).'


def _removed_decisions() -> int:
    try:
        manifest = json.loads((paths.DATA / 'items' / 'v0' / 'manifest.json').read_text(encoding='utf-8'))
        return int(manifest.get('removed_decisions') or 0)
    except (OSError, ValueError):
        return 0


def _sample_note(runs, removed):
    if not removed or not any(run.get('per_task') for run in runs):
        return None
    return (f'"과제별 N문항 표본"은 공개판에서 의결서 {removed:,}건을 빼기 전에 뽑은 표본이다. 뺀 뒤에는 과제마다 '
            '표본보다 적은 문항이 남으며, 실제 문항 수는 각 표의 대괄호에 적었다.')


_STALE_REASON = '지금 문항·지시문과 입력·지시문 해시가 달라 채점하지 않았다.'


def _absent_where(gone) -> str:
    """'3개 실행에서 2문항씩: <ids>' for the runs whose saved answers belong to items no longer in the item set."""
    ids = ', '.join(sorted({item for run in gone for item in run['absent_items']}))
    sizes = sorted({len(run['absent_items']) for run in gone})
    if len(gone) == 1:
        return f'1개 실행의 {sizes[0]}문항: {ids}'
    span = f'{sizes[0]}' if len(sizes) == 1 else f'{sizes[0]}~{sizes[-1]}'
    return f'{len(gone)}개 실행에서 {span}문항씩: {ids}'


def _unscored_note(runs):
    """Why responses are left out of the scores: the saved answers of items that are not in the item set any more,
    and answers whose input or prompt hash differs from the current item. One reason is named once."""
    left_out = [run for run in runs if run['stale_calls']]
    if not left_out:
        return []
    total = sum(run['stale_calls'] for run in left_out)
    gone = [run for run in left_out if run.get('absent_items')]
    counted = sum(run.get('absent_calls', len(run['absent_items'])) for run in gone)   # responses, not items
    other = total - counted
    head = f'집계에서 빠진 응답은 모두 {total:,}개'
    if not gone:
        return ['', f'{head}다. {_STALE_REASON}']
    if not other:
        return ['', f'{head}다({_absent_where(gone)}). 그 문항이 검토 뒤 문항 세트에서 빠져 지금 문항이 없으므로 '
                    '저장된 응답을 채점하지 않았다.']
    return ['', f'{head}다. 그중 {counted:,}개({_absent_where(gone)})는 저장된 응답이 있지만 그 문항이 검토 뒤 문항 세트에서 '
                f'빠져 지금 문항이 없으므로 채점하지 않았다. 나머지 {other:,}개는 {_STALE_REASON}']


T3_RULE = ('T3 정답 = 등급이 맞고 기준율이 정답 등급의 고시 구간 안(적용 고시 판 기준, 상한은 고시의 미만·이하 그대로). '
           f'"{T3_EXACT_LABEL}"는 등급과 기준율이 정답과 같은 비율로, 정답률에는 넣지 않는다. '
           '기준선 행은 개발 세트 T3 정답에서 가장 흔한 등급과 그 등급의 가장 흔한 율을 모든 문항에 답한 점수다.')
T3_RULE_NO_BAND = '정답 등급의 구간이 없으면 율까지 정확히 맞아야 정답이다(†).'
T3_NO_BAND_NOTE = ('† 정답 등급의 구간이 없어 등급과 율이 정확히 맞아야 정답으로 친 T3 문항 수다. 정답 율이 적용 고시의 '
                   '어느 등급 구간에도 없거나, 원문으로 하나로 정해지지 않은 여러 판에서 그 율이 한 등급 구간에 함께 들지 '
                   '않거나, 적용할 고시 판이 없는 경우다.')


def _t3_rule(flagged: bool) -> str:
    """The T3 scoring rule; the exact-match fallback sentence (†) only when some item of the table uses it."""
    if not flagged:
        return T3_RULE
    head, rest = T3_RULE.split('). ', 1)
    return f'{head}). {T3_RULE_NO_BAND} {rest}'


def _write_common(lines, common):
    if not common:
        return
    lines.extend(['## 모든 모델 공통 문항', '',
                  '방식별로 모든 모델에 기록된 같은 문항과 같은 판을 비교한다. 각 문항의 판 평균을 한 번 센다.', ''])
    for task, mode, warning, different_templates, variants, off_table_count, cells in common:
        lines.extend([f'### {task} · {MODE_LABELS[mode]}', ''])
        if warning:
            lines.extend(['**경고** 모델별 문항 집합이 다르므로 아래 공통 문항 점수로 비교한다.', ''])
        if different_templates:
            lines.extend(['**경고** 모델 사이에 지시문 해시가 다르다. 실행 목록에 각 해시를 적었다.', ''])
        if variants:
            lines.extend([f'공통 판 {", ".join(variants)}', ''])
        elif len(cells) > 1:
            lines.extend(['모든 모델에 공통인 문항·판이 없다.', ''])
        if off_table_count:
            lines.extend([f'공통 문항 중 구간 없이 정확 일치로 채점 † {off_table_count:,}문항', ''])
        t3 = task in T3_TASKS
        if t3:
            lines.extend([_t3_rule(bool(off_table_count)), ''])
        lines.extend(['| 모델 | 표집 설계 | 정답률 | 표준오차 | 문항·의결서 |' + (f' {T3_EXACT_LABEL} |' if t3 else ''),
                      '| --- | --- | --- | --- | --- |' + (' --- |' if t3 else '')])
        for model, design, metric, exact in cells:
            lines.append(f'| {model} | {design} | {_rate(metric)} | {_se(metric)} | {_coverage(metric)} |'
                         + (f' {_rate(exact)} |' if t3 else ''))
        lines.append('')


def _write_runs(lines, runs):
    if not runs:
        return
    lines.extend(['', '## 실행 목록', '',
                  'effort는 요청에 보낸 값이다. Claude는 output_config.effort를 사용하며 thinking 필드를 생략했다. '
                  'GPT는 reasoning_effort가 비어 있으면 제공자 기본 설정을 사용했다.', '',
                  '| 모델 | run_id | template_hash | 커밋 | 시작일 (UTC) | effort | max_tokens | 표집 설계 | 과제 | 판 | '
                  '기록/계획 | 제외된 결과 | reasoning_tokens 중앙값 (응답 수) |',
                  '| --- | --- | --- | --- | --- | --- | ---: | --- | --- | --- | ---: | ---: | --- |'])
    for run in runs:
        commits = ', '.join((version.get('commit') or '—') + (' (dirty)' if version.get('dirty') else '')
                            for version in run.get('git_commits', [])) or run.get('git_commit') or '—'
        planned = run.get('planned_calls')
        planned = f'{planned:,}' if planned is not None else '—'
        reason = run['median_reasoning']
        reason_display = f'{reason:,} ({run["reasoning_count"]:,})' if reason is not None else '—'
        spec = models.REGISTRY.get(run['model_id'])
        effort = run.get('effort') or '—'
        if spec and spec.provider == 'openai' and run.get('effort') is None:
            effort = '제공자 기본값 (미지정)'
        lines.append(f'| {run["model_id"]} | {run["run_id"]} | {run["template_hash"]} | {commits} | '
                     f'{run.get("date", "—")} | {effort} | {run.get("max_tokens", "—")} | '
                     f'{eval_selection.design_label(run)} · {MODE_LABELS[run["mode"]]} | '
                     f'{", ".join(run.get("tasks", ())) or "—"} | {", ".join(run.get("variants", ())) or "—"} | '
                     f'{run["recorded_calls"]:,}/{planned} | '
                     f'{run["stale_calls"]:,} | {reason_display} |')
    lines.extend(_unscored_note(runs))
    changed = sum(run.get('rescored_now') or 0 for run in runs)
    lines.extend(['', '점수는 저장된 응답을 지금 문항(정답·구간)으로 다시 채점한 값이다. 저장된 점수(results.jsonl, '
                  f'rescored.jsonl)와 달라 이 보고서에서 다시 매긴 응답은 {changed:,}개다'
                  + ('(eval-rescore로 저장할 수 있음).' if changed else '.')])


T3_BAND_BASIS_LABELS = {'listed': '판 지정 목록의 판', 'violation_end': '위반 종료일로 정한 판',
                        'decision_date': '의결일만으로 정한 판', 'none': '구간 없음'}


def _by_basis(counts: dict) -> str:
    """'36개(판 지정 목록의 판 9개, 의결일만으로 정한 판 27개)'; '0개' when empty."""
    total = sum(counts.values())
    if not total:
        return '0개'
    return f'{total}개(' + ', '.join(f'{T3_BAND_BASIS_LABELS[basis]} {counts[basis]}개'
                                     for basis in T3_BAND_BASES if counts.get(basis)) + ')'


def _write_bias(lines, bias, samples=None):
    if not bias:
        return
    grades = (samples or {}).get('grades', {})
    short = {'매우중대': '매', '중대': '중', '중대성약함': '약', None: '없'}
    preds = (*T3_GRADES, None)
    pred_head = '/'.join(short[g] for g in preds)
    lines.extend(['## T3 등급 쏠림', '',
                  '모든 모델 공통 문항(위 표와 같은 문항·판)에서 정답 등급별로 모델이 고른 등급의 응답 수다. '
                  '칸은 예측 매우중대 / 중대 / 중대성약함 / 없음(오류·거부·파싱 실패·코드북 밖 등급) 순이다.', ''])
    for (task, mode), by_model in bias.items():
        lines.extend([f'### {task} · {MODE_LABELS[mode]}', '',
                      '| 모델 | ' + ' | '.join(f'정답 {g} → 예측 {pred_head}' for g in T3_GRADES)
                      + f' | 예측 합계 {pred_head} | 정답 합계 매/중/약 |',
                      '| --- |' + ' --- |' * (len(T3_GRADES) + 2)])
        for model, counts in by_model.items():
            cells = [' / '.join(str(counts.get((gold, pred), 0)) for pred in preds) for gold in T3_GRADES]
            total_pred = ' / '.join(str(sum(n for (_, p), n in counts.items() if p == pred)) for pred in preds)
            total_gold = ' / '.join(str(sum(n for (g, _), n in counts.items() if g == gold)) for gold in T3_GRADES)
            lines.append(f'| {model} | ' + ' | '.join(cells) + f' | {total_pred} | {total_gold} |')
        lines.append('')
        if (task, mode) in grades:
            g = grades[task, mode]
            stated = ' / '.join(str(g['stated'].get(gold, 0)) for gold in T3_GRADES)
            lines.extend([f'정답 등급은 의결서가 적용한 부과기준율이 드는 등급이다. 의결서 문장에 적힌 등급으로 세면 이 '
                          f'{g["n"]}문항은 매/중/약 {stated}이고, 적힌 등급과 정답 등급이 다른 문항은 {g["relabelled"]}개다.',
                          ''])
    for mode, o in (samples or {}).get('overlap', {}).items():
        lines.extend([f'{MODE_LABELS[mode]}에서 T3L1과 T3L2의 공통 문항은 따로 뽑은 표본이라, 같은 의결은 {o["decisions"]}건, '
                      f'같은 의결·피심인은 {o["pairs"]}쌍만 겹친다. 두 과제의 점수 차이에는 문항의 차이가 함께 들어 있다.',
                      ''])
    for task, b in (samples or {}).get('bands', {}).items():
        lines.extend([f'{task} 개발 문항 {b["n"]}개의 정답 구간을 정한 고시 판은 의결서에서 읽어 판 지정 목록에 적은 판이 '
                      f'{b["listed"]}개, 확정된 위반 종료일과 의결일로 부칙이 고른 한 판이 {b["violation_end"]}개, 의결일만으로 '
                      f'부칙이 고를 수 있는 판 모두가 {b["decision_date"]}개다'
                      + (f'(구간 없음 {b["none"]}개)' if b['none'] else '') +
                      f'. 판이 둘 이상인 {_by_basis(b["several"])}는 그 판들의 등급 구간이 겹치는 부분을 쓰며, 판마다 구간이 '
                      f'다른 것은 {_by_basis(b["ambiguous"])}다.', ''])


def _write_failures(lines, failures):
    if not failures:
        return
    lines.extend(['', '## 틀린 까닭', '',
                  '응답 수를 주 점수(T1 mapped, T3 등급과 구간, T5 최종액)가 정해진 까닭별로 나눈다. 한 응답은 한 칸에만 든다. '
                  '키 빠짐은 JSON은 읽혔으나 필요한 답 키가 없어 틀린 응답, 틀림은 키가 다 있으나 값이 틀린 응답이다. '
                  '형식 오류는 T1 조문 값을 조문 번호로 읽을 수 없는 응답, 파싱 실패는 JSON 객체가 없는 응답이다.', '',
                  '| 모델 | 과제 | 방식 | 응답 | 맞음 | 틀림 | 키 빠짐 | 형식 오류 | 파싱 실패 | 거부 | 오류 |',
                  '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |'])
    for row in failures:
        lines.append(f'| {row["model_id"]} | {row["task"]} | {MODE_LABELS[row["mode"]]} | {row["n"]:,} | '
                     + ' | '.join(f'{row[kind]:,}' for kind in FAILURE_KINDS) + ' |')


def write_markdown(summary, out: Path, *, runs=(), pairs=(), common=(), bias=None, failures=(), long_count=None,
                   removed=0, samples=None):
    """Write aggregate development scores without exporting item-level data."""
    flagged_any = any(row['off_table'] for row in summary)       # T3 items scored by the exact rate (†)
    lines = ['# 개발 세트 평가', '', '현재 유효한 개발 세트 문항을 집계한다. 저장된 응답은 모두 지금 문항(정답·구간)으로 다시 채점한다.',
             *(note for note in (_long_note(runs, long_count), _sample_note(runs, removed)) if note),
             '오류·거부·파싱 실패·형식 오류는 오답으로 센다.', '']
    _write_common(lines, common)
    _write_bias(lines, bias, samples)
    lines.extend(['## 실행별 점수', '',
        'T1의 주 점수는 조문 번호를 맞춰 비교한 결과(mapped)이고, T5의 주 점수는 최종액이 정확히 맞은 비율이다.',
        '판별 정답률은 각 판에 기록된 문항으로 계산한다. 판 평균과 최저~최고는 모든 판에 공통으로 기록된 문항으로 '
        '계산한다. 판별 문항이 다르면 불완전으로 표시한다. 대괄호는 [문항 수 / 의결서 수]다.',
        '군집이 하나면 표준오차는 —로 표시한다. 문항이 30개 미만이거나 정답률이 0% 또는 100%이면 Wilson 95% 구간을 덧붙인다.',
        '판 평균 구간의 표본 수는 문항 수다. 비용은 해당 점수를 낸 실행에서 같은 입력과 지시문으로 기록된 재시도까지 합산한다.',
        '모델별 지시문 해시는 실행 목록에 적었다.',
        '같은 모델·문항·판·방식의 유효한 결과가 여러 실행에 있으면 나중에 시작한 실행을 쓴다.',
        '',
        f'| 모델 | 과제 | 방식 | 판별 정답률 | 판 평균 (최저~최고) | {CLUSTER_SE_LABEL} | 문항·의결서 | '
        '기록된 호출 수 | 오류 | 거부 | 파싱 실패 | 형식 오류 | 답을 낸 문항만 | 확인된 비용 |'
        + (' T3 구간 없음 |' if flagged_any else ''),
        '| --- | --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |'
        + (' ---: |' if flagged_any else ''),
    ])
    for row in summary:
        model, task, mode = row['model_id'], row['task'], MODE_LABELS[row['mode']]
        rates = '<br>'.join(f'{variant} {_rate(metric)} · {_se(metric)} · {_coverage(metric)}'
                            for variant, metric in row['variants'].items())
        average = row['variant_mean']
        span = _rate(average)
        if average['acc'] is not None and len(row['variants']) > 1:
            span += f' ({row["acc_min"]:.1%}~{row["acc_max"]:.1%})'
        if row['variants_incomplete']:
            span += ' · 불완전'
        answered = row['answered']
        answer_rate = f'{_rate(answered)} · {_se(answered)} · {_coverage(answered)}'
        flagged = (f' {row["off_table"]:,}문항 † |' if row['off_table'] else ' — |') if flagged_any else ''
        lines.append(f'| {model} | {task} | {mode} | {rates} | {span} | {_se(average)} | {_coverage(average)} | '
                     f'{row["n"]:,} | {row["error"]:,} | {row["refusal"]:,} | {row["parse_fail"]:,} | '
                     f'{row["format_error"]:,} | {answer_rate} | ${row["cost_usd"]:.4f} |{flagged}')
    if flagged_any:
        lines.extend(['', T3_NO_BAND_NOTE])

    if any('parts' in row for row in summary):
        lines.extend(['', '## 조문·등급·과징금 단계별 점수', '',
                      '로그 거리는 최종액의 상용로그 차이의 절댓값이다. 두 금액이 양수인 응답에서 계산한다. '
                      'T3의 등급과 구간 항목은 각각만 본 비율이다.', '',
                      f'| 모델 | 과제 | 방식 | 채점 항목 | 정답률 | {CLUSTER_SE_LABEL} | 문항·의결서 | 로그 거리 중앙값 |',
                      '| --- | --- | --- | --- | --- | --- | --- | --- |'])
        for row in summary:
            for part, metric in row.get('parts', {}).items():
                log = '—'
                if part == 'final' and row['log_dist_median'] is not None:
                    log = f'{row["log_dist_median"]:.4g} ({row["log_dist_n"]:,}회)'
                label = (T3_PART_LABELS if row['task'] in T3_TASKS else PART_LABELS)[part]
                lines.append(f'| {row["model_id"]} | {row["task"]} | {MODE_LABELS[row["mode"]]} | '
                             f'{label} | {_rate(metric)} | {_se(metric)} | {_coverage(metric)} | {log} |')

    _write_failures(lines, failures)

    if pairs:
        lines.extend(['', '## 모델 간 짝 비교', '',
                      '같은 문항·지시문 판·방식에서 앞 모델의 점수에서 뒤 모델의 점수를 뺐다. '
                      '여러 판에서 짝이 맞은 문항은 판별 차이를 평균 냈다.', '',
                      f'| 앞 모델 | 뒤 모델 | 과제 | 방식 | 평균 차이 | {CLUSTER_SE_LABEL} | 문항·의결서 | 짝 수 |',
                      '| --- | --- | --- | --- | --- | --- | --- | ---: |'])
        for pair in pairs:
            lines.append(f'| {pair["model_a"]} | {pair["model_b"]} | {pair["task"]} | {MODE_LABELS[pair["mode"]]} | '
                         f'{pair["mean"] * 100:+.1f}%p | {_se(pair)} | {_coverage(pair)} | {pair["n"]:,} |')

    _write_runs(lines, runs)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text('\n'.join(lines) + '\n', encoding='utf-8')
