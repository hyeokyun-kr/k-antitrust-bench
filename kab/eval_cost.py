"""Write a development cost report from explicitly selected evaluation attempts."""

from collections import Counter, defaultdict
from math import fsum
from pathlib import Path
from statistics import mean, median

from . import eval_prompts, eval_run, eval_selection, eval_tasks, item_sets, models, paths, providers, refs
from .eval_report import MODE_LABELS, _is_dev, _outcome
from .items import TASKS

REPORT_PATH = paths.REPO / 'docs' / '평가_비용.md'
INPUT_FIELDS = ('input_tokens', 'cache_read_tokens', 'cache_write_tokens')
TOKEN_FIELDS = (*INPUT_FIELDS, 'output_tokens')


def _measure(run_dir, attempts, items, manifest, split_file):
    latest = eval_run._with_rescores(run_dir, eval_run._latest_rows(attempts))
    templates = eval_prompts.templates_for_run(manifest)
    valid = [(row, prompt) for row in latest
             if _is_dev(row, split_file) and (prompt := eval_run.current_prompt(row, items, templates)) is not None]
    responses = [(row, prompt) for row, prompt in valid if row.get('error') is None]
    input_totals = [0] * len(INPUT_FIELDS)
    chars = 0
    outputs = []
    latencies = []
    for row, prompt in responses:
        tokens = row.get('usage') or {}
        if all(tokens.get(field) is not None for field in INPUT_FIELDS):
            chars += _prompt_size(prompt)
            for index, field in enumerate(INPUT_FIELDS):
                input_totals[index] += tokens[field]
        if tokens.get('output_tokens') is not None:
            outputs.append(tokens['output_tokens'])
        if row.get('latency_s') is not None:
            latencies.append(row['latency_s'])
    total_input = sum(input_totals)
    fractions = [count / total_input for count in input_totals] if total_input else None
    attempts = [row for row in attempts if _is_dev(row, split_file)]
    token_counts = [sum((row.get('usage') or {}).get(field) or 0 for row in attempts) for field in TOKEN_FIELDS]
    costs = [row['cost_usd'] for row in attempts if row.get('cost_usd') is not None]
    return dict(recorded=len(latest), cost=fsum(costs), token_counts=token_counts, fractions=fractions,
                total_input=total_input, chars=chars, graded=len(valid),
                median_out=median(outputs) if outputs else None, latency=mean(latencies) if latencies else None,
                outcomes=Counter(_outcome(row) for row, _ in valid),
                unknown=sum(row.get('cost_basis') == 'worst_case' for row in attempts))


def _prompt_size(prompt):
    return sum(map(len, (prompt.system, prompt.cached_prefix, prompt.question)))


def _prompt_sizes(items, mode):
    sizes = []
    for item in items:
        reference = refs.refs_for(item) if mode == 'open' else None
        for variant in eval_prompts.VARIANTS:
            sizes.append(_prompt_size(eval_tasks.prompt(item, variant, mode, reference)))
    return sizes


def _project(spec, sizes, output, ordinary, read, write):
    return fsum(providers.cost_usd(spec, size * ordinary, output, size * read, size * write)
                for size in sizes)


def _is_sample(manifest):
    return eval_selection.run_kind(manifest) == 'pilot' or manifest.get('per_task') is not None


def report_runs(run_dirs, out: Path) -> Path:
    """Report each selected development run separately, including partial runs."""
    selected = eval_selection.read_runs(run_dirs)
    split_file = eval_run.load_split()
    items, excluded = eval_run._select_items('dev', TASKS, None, eval_run.DEFAULT_SEED, True)
    lines = [
        '# 평가 비용',
        '',
        '선택한 개발 세트 실행을 한 줄씩 집계했다. 실행 폴더나 docs/평가_실행목록.json을 지정해 다시 만들 수 있다.',
        '',
        '실제 비용과 토큰은 재시도를 포함해 확인된 기록을 더한다. 캐시 적중률과 평균 지연은 현재 문항·지시문에 맞는 '
        '마지막 응답으로 계산한다. 파싱 실패·형식 오류는 해당 응답의 재채점이 있으면 그 결과를 쓴다.',
        '',
        f'전체 개발 세트 예상 비용은 {len(items):,}문항 × 3판 기준이다. 긴 문항 {excluded:,}개를 뺐다. '
        '선택한 실행에서 제공자별로 실측한 입력 토큰/글자 비율과 실행별 캐시 비율·출력 토큰 중앙값을 적용했다. '
        '적중 0%에서는 캐시 읽기분에 캐시 쓰기 요금(쓰기 요금이 없으면 일반 입력 요금)을 적용했다. '
        '필요한 실측값이 없으면 —로 표시한다.',
        '',
    ]
    if any(_is_sample(manifest) for _, manifest in selected):
        lines.extend(['† 표본 실행의 캐시 적중률은 표본의 의결서 구성과 군집 크기에 따라 치우칠 수 있다.', ''])
    measurements = []
    provider_totals = defaultdict(Counter)
    current = {}
    for folder, manifest in selected:
        spec = models.REGISTRY.get(manifest['model_id'])
        if spec is None:
            raise ValueError(f'등록되지 않은 평가 모델입니다. {manifest["model_id"]}')
        with (folder / 'results.jsonl').open('rb') as stream:
            attempts = list(eval_run._result_rows(stream))
        if any(row['model_id'] != spec.model_id or row['mode'] != manifest['mode'] for row in attempts):
            raise ValueError(f'평가 결과의 모델 또는 방식이 실행 기록과 다릅니다. {folder}')
        set_name = manifest.get('item_set', item_sets.BASE)
        if set_name not in current:
            current[set_name] = {item_id: item for item_id, item in item_sets.items_for_manifest(manifest).items()
                                 if item.meta.get('split') == 'dev'}
        summary = _measure(folder, attempts, current[set_name], manifest, split_file)
        provider_totals[spec.provider].update(tokens=summary['total_input'], chars=summary['chars'])
        measurements.append((spec, manifest, summary))

    table = []
    sizes = {}
    for spec, manifest, summary in sorted(measurements, key=lambda entry: entry[0].model_id):
        mode = manifest['mode']
        fractions, latency = summary['fractions'], summary['latency']
        hit_rate = f'{fractions[1]:.1%}' if fractions is not None else '—'
        delay = f'{latency:.3f}초' if latency is not None else '—'
        projected = '—'
        totals = provider_totals[spec.provider]
        ratio = totals['tokens'] / totals['chars'] if totals['chars'] else None
        if items and ratio and fractions is not None and summary['median_out'] is not None:
            if mode not in sizes:
                sizes[mode] = _prompt_sizes(items, mode)
            ordinary, read, write = [fraction * ratio for fraction in fractions]
            output = summary['median_out']
            measured = _project(spec, sizes[mode], output, ordinary, read, write)
            missed = (ordinary, 0, write + read) if spec.price_cache_write else (ordinary + read, 0, write)
            no_hits = _project(spec, sizes[mode], output, *missed)
            projected = f'${measured:.4f}~${no_hits:.4f}'
        outcomes = summary['outcomes']
        parse_fail = f'{outcomes["parse_fail"]:,}' if summary['graded'] else '—'
        format_error = f'{outcomes["format_error"]:,}' if summary['graded'] else '—'
        refusal = f'{outcomes["refusal"]:,}' if summary['graded'] else '—'
        tokens = ' | '.join(f'{count:,}' for count in summary['token_counts'])
        planned = manifest.get('planned_calls')
        plan_count = f'{planned:,}' if type(planned) is int else '—'
        design = eval_selection.design_label(manifest) + (' †' if _is_sample(manifest) else '')
        variants = ','.join(manifest.get('variants', ()))
        ratio_label = f'{ratio:.3f}' if ratio is not None else '—'
        table.append(f'| {spec.model_id} | {manifest["run_id"]} | {design} · {MODE_LABELS[mode]} {variants} | '
                     f'{summary["recorded"]:,}/{plan_count} | {summary["unknown"]:,} | ${summary["cost"]:.4f} | '
                     f'{tokens} | {hit_rate} | {delay} | {parse_fail} | {format_error} | {refusal} | '
                     f'{ratio_label} | {projected} |')

    lines.extend([
        '| 모델 | run_id | 실행 | 기록/계획 호출 | 비용 미확인 시도 | 실제 비용 | 일반 입력 | 캐시 읽기 | 캐시 쓰기 | '
        '출력 | 캐시 적중률 | 문항당 평균 지연 | 파싱 실패 | 형식 오류 | 거부 | 입력 토큰/글자 | 전체 예상 비용 (실측~적중 0%) |',
        '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        *table,
    ])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return out
