"""Grade any model's answer file on the development set (`kab score`).

One line of the answer file is ``{"item_id", "variant", "raw"}`` (the model's raw text) or
``{"item_id", "variant", "answer": {...}}`` (the answer dict; it is dumped to JSON and graded as raw text).
``variant`` is one of the prompt wordings (eval_prompts.VARIANTS); a line with another variant, a raw that is not
text or an answer given as text is not graded and is counted in the result (invalid_variants, malformed).
The scoring is the one of the evaluation pipeline: ``grader.score`` for every call, ``eval_report`` for what
counts as correct (T1 = article numbers mapped across the old/new law, parse and format errors are wrong),
the average over the variants of an item, then over the items, and the cluster standard error.
Differences from the report: the denominator is every development item of the task, so an item the
file does not answer counts as wrong; test-split ids are never graded (their answers are not public).
With ``common`` ({task: item ids}, from ``eval_report.common_items``) the denominator is those items and only
wording A answers count, which is the basis of the report's common tables and the README's results.
"""
import json
from collections import defaultdict
from dataclasses import asdict
from math import fsum
from pathlib import Path
from statistics import mean

from . import eval_report, grader
from .eval_prompts import VARIANTS

T3_TASKS = eval_report.T3_TASKS


def _dev_items(items, split_file) -> dict:
    """Items of the development split (an item with no split marker counts as development)."""
    by_decision = split_file.get('split')
    return {item_id: item for item_id, item in items.items()
            if item.meta.get('split', 'dev') == 'dev'
            and (by_decision is None or by_decision.get(item.decision_no) == 'dev')}


def _decision_of_id(item_id: str) -> str | None:
    parts = item_id.split('-')
    return f'의결{parts[1]}-{parts[2]}' if len(parts) >= 4 else None


def _is_test_id(item_id, items, split_file) -> bool:
    item = items.get(item_id)
    if item is not None:
        return item.meta.get('split') == 'test' or split_file.get('split', {}).get(item.decision_no) == 'test'
    return split_file.get('split', {}).get(_decision_of_id(item_id)) == 'test'


def read_preds(preds: Path) -> list[tuple[str, str, str | None]]:
    """(item_id, variant, raw) of every non-empty line; ValueError names the line of a line that is not JSON or has no
    item_id, variant, raw or answer. raw is None for a malformed answer: a raw that is not a string, or an answer that is
    a string (an answer is the answer object itself)."""
    rows = []
    with open(preds, encoding='utf-8-sig') as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f'{number}번째 줄이 JSON이 아님: {error}') from None
            if not isinstance(row, dict) or not isinstance(row.get('item_id'), str) or 'variant' not in row:
                raise ValueError(f'{number}번째 줄에 item_id 또는 variant가 없음')
            if 'raw' in row:
                raw = row['raw'] if isinstance(row['raw'], str) else None
            elif 'answer' in row:
                raw = None if isinstance(row['answer'], str) else json.dumps(row['answer'], ensure_ascii=False)
            else:
                raise ValueError(f'{number}번째 줄에 raw 또는 answer가 없음')
            rows.append((row['item_id'], str(row['variant']), raw))
    return rows


def score_file(preds: Path, items: dict, split_file: dict, common: dict[str, set[str]] | None = None) -> dict:
    """Grade an answer file against the development items; see the module docstring."""
    dev = _dev_items(items, split_file)
    counted = dev if common is None else {item_id: item for item_id, item in dev.items()
                                          if item_id in common.get(item.task, ())}
    seen, duplicates, unknown, test_ids, other_variants, outside_common = set(), [], [], [], 0, 0
    invalid_variants = malformed = 0
    graded = defaultdict(dict)                      # item_id -> {variant: row}
    for item_id, variant, raw in read_preds(preds):
        if variant not in VARIANTS:                 # not one of the prompt wordings: not graded, reported
            invalid_variants += 1
            continue
        if raw is None:                             # a raw that is not text, or an answer given as text
            malformed += 1
            continue
        if (item_id, variant) in seen:
            duplicates.append(f'{item_id}/{variant}')
            continue
        seen.add((item_id, variant))
        if item_id not in dev:
            if _is_test_id(item_id, items, split_file):
                if item_id not in test_ids:
                    test_ids.append(item_id)
            elif item_id not in unknown:
                unknown.append(item_id)
            continue
        if common is not None and variant != 'A':
            other_variants += 1
            continue
        if item_id not in counted:
            outside_common += 1
            continue
        item = dev[item_id]
        graded[item_id][variant] = dict(item_id=item_id, task=item.task, decision_no=item.decision_no,
                                        score=asdict(grader.score(item, raw)))
    tasks = {}
    for task in grader.TASKS:
        task_items = [item for item in counted.values() if item.task == task]
        if not task_items:
            continue
        values, clusters, outcomes, answered = [], [], {'parse_fail': 0, 'format_error': 0}, 0
        for item in task_items:
            rows = list(graded.get(item.item_id, {}).values())
            if rows:
                answered += 1
                for row in rows:
                    kind = eval_report._outcome(row)
                    if kind in outcomes:
                        outcomes[kind] += 1
            values.append(mean(eval_report._is_correct(row) for row in rows) if rows else 0.0)
            clusters.append(eval_report.unit_of(item.decision_no, split_file))
        tasks[task] = dict(answered=answered, items=len(task_items), correct=fsum(values),
                           accuracy=fsum(values) / len(values), cluster_se=eval_report.cluster_se(values, clusters),
                           **outcomes)
    baselines = {}
    for task in T3_TASKS:
        guess = eval_report.t3_baseline(dev.values(), task)
        if guess is not None:
            raw = json.dumps({'gravity': guess[0], 'base_rate_pct': guess[1]}, ensure_ascii=False)
            scored = [eval_report._is_correct(dict(task=task, score=asdict(grader.score(item, raw))))
                      for item in counted.values() if item.task == task]
            if scored:
                baselines[task] = dict(grade=guess[0], rate=guess[1], accuracy=mean(scored))
    return dict(tasks=tasks, unknown_ids=unknown, duplicates=duplicates, test_ids=test_ids, baselines=baselines,
                denominator='all' if common is None else 'common', other_variants=other_variants,
                outside_common=outside_common, invalid_variants=invalid_variants, malformed=malformed)


def format_table(result: dict, mode: str | None = None) -> str:
    """The result as a text table, one row per task (`mode`: the mode of the common items, if any)."""
    lines = [f'{"과제":<7}{"답함/문항":>12}{"정답률":>9}{"±1.96·SE":>11}{"parse_fail":>12}{"format_error":>14}']
    for task, row in result['tasks'].items():
        se = '-' if row['cluster_se'] is None else f'{1.96 * row["cluster_se"] * 100:.1f}%p'
        lines.append(f'{task:<7}{row["answered"]:>5}/{row["items"]:<6}{row["accuracy"] * 100:>8.1f}%{se:>11}'
                     f'{row["parse_fail"]:>12}{row["format_error"]:>14}')
    if result.get('denominator') == 'common':
        label = {'closed': '닫힌책', 'open': '열린책'}.get(mode, mode)
        lines.append(f'정답률: 모든 기준 모델이 답한 공통 문항({label}, A판)이 분모(답하지 않은 문항은 틀림, '
                     'README 결과 표와 같은 문항). ±1.96·SE: 의결서 묶음 단위 군집 표준오차.')
        if result.get('other_variants'):
            lines.append(f'A판이 아닌 답 {result["other_variants"]:,}줄은 채점하지 않음.')
        if result.get('outside_common'):
            lines.append(f'공통 문항 밖 줄 {result["outside_common"]:,}개는 채점하지 않음.')
    else:
        lines.append('정답률: 그 과제의 개발 세트 문항 전체가 분모(답하지 않은 문항은 틀림). '
                     '±1.96·SE: 의결서 묶음 단위 군집 표준오차.')
    for task, base in result['baselines'].items():
        lines.append(f'{task} 기준선(늘 가장 흔한 등급): {base["grade"]} {base["rate"]:g}% → '
                     f'정답률 {base["accuracy"] * 100:.1f}%')
    if result['unknown_ids']:
        lines.append(f'문항 목록에 없는 id {len(result["unknown_ids"])}개(채점 안 함, 공개판에서 뺀 의결서의 문항일 수 있음): '
                     + ', '.join(result['unknown_ids'][:3]) + (' …' if len(result['unknown_ids']) > 3 else ''))
    if result['duplicates']:
        lines.append(f'같은 (item_id, variant) 중복 {len(result["duplicates"])}줄(첫 줄만 채점): '
                     + ', '.join(result['duplicates'][:3]) + (' …' if len(result['duplicates']) > 3 else ''))
    if result['test_ids']:
        lines.append(f'시험 세트 id {len(result["test_ids"])}개는 채점하지 않음(시험 세트 정답은 공개하지 않음).')
    if result.get('invalid_variants'):
        lines.append(f'알 수 없는 variant {result["invalid_variants"]:,}줄은 채점하지 않음(' + ', '.join(VARIANTS) +
                     ' 가운데 하나여야 함).')
    if result.get('malformed'):
        lines.append(f'형식이 틀린 줄 {result["malformed"]:,}개는 채점하지 않음(raw는 글자열, answer는 답 객체여야 함).')
    return '\n'.join(lines)
