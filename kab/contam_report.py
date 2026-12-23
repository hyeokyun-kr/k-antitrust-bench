"""Compare saved development runs and publish aggregate contamination results."""

import json
from calendar import monthrange
from collections import Counter, defaultdict
from datetime import date
from math import comb
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory

from . import eval_prompts, eval_run, eval_selection, grader, item_sets, models, paths, probes, rules_variant
from .eval_report import (CLUSTER_SE_LABEL, MODE_LABELS, T3_EXACT_LABEL, T3_TASKS, _is_correct, _is_dev, _outcome,
                          cluster_se, is_t3_exact, unit_of)
from .items import load_split
from .report import wilson
from .sections import squash

REPORT_PATH = paths.REPO / 'docs' / '평가_오염.md'
RUN_LIST = paths.REPO / 'docs' / '평가_오염_실행목록.json'
PERTURBATIONS = ('names', 'dates', 'numbers', 'all')


def _pair_index(rows, split_file):
    index = {}
    for row in rows:
        if _is_dev(row, split_file):
            base_id = row.get('base_item_id') or row.get('meta', {}).get('base_item_id')
            key = row['model_id'], base_id or item_sets.split_id(row['item_id'])[0], row['variant'], row['mode']
            index[key] = row
    return index


def _paired_stats(base, derived, split_file, score=_is_correct):
    items = defaultdict(list)
    decisions = {}
    up = down = n_wrong = n_right = 0
    for key in sorted(base.keys() & derived.keys()):
        left, right = score(base[key]), score(derived[key])
        items[key[:2]].append((left, right))
        decisions[key[:2]] = base[key]['decision_no']
        n_right += left
        n_wrong += not left
        down += left and not right
        up += not left and right
    base_scores = [mean(left for left, _ in scores) for scores in items.values()]
    derived_scores = [mean(right for _, right in scores) for scores in items.values()]
    diffs = [mean(right - left for left, right in scores) for scores in items.values()]
    clusters = [unit_of(decision, split_file) for decision in decisions.values()]
    return dict(n_items=len(items), n_decisions=len(set(decisions.values())),
                base_acc=mean(base_scores) if items else None,
                derived_acc=mean(derived_scores) if items else None,
                diff=mean(diffs) if items else None, diff_se=cluster_se(diffs, clusters),
                flip_down=down / n_right if n_right else None, flip_up=up / n_wrong if n_wrong else None)


def paired_set_diff(base_rows: list[dict], derived_rows: list[dict], split_file: dict, score=_is_correct) -> dict:
    """Compare derived minus base scores, averaging matched variants within each item."""
    return _paired_stats(_pair_index(base_rows, split_file), _pair_index(derived_rows, split_file), split_file, score)


def _selected_runs(run_dirs):
    baseline = eval_selection.read_runs([])
    folders = {folder for folder, _ in baseline}
    if not run_dirs and RUN_LIST.is_file():
        names = json.loads(RUN_LIST.read_text(encoding='utf-8'))
        if not isinstance(names, list) or not all(isinstance(name, str) and name.strip() for name in names):
            raise ValueError(f'{RUN_LIST.name}에는 평가 폴더 경로 또는 실행 ID를 담은 JSON 배열이 필요합니다.')
        run_dirs = [eval_run.RUNS_DIR / name if Path(name).parent == Path('.') else paths.REPO / name
                    for name in names]

    settings = {manifest['model_id']: (manifest.get('effort'), manifest.get('max_tokens'))
                for _, manifest in baseline}
    supplemental = []
    for path in run_dirs:
        folder = Path(path)
        if not folder.exists() and folder.parent == Path('.'):
            folder = eval_run.RUNS_DIR / folder
        folder = folder.resolve()
        if folder in folders:
            continue
        folders.add(folder)
        manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
        if not isinstance(manifest, dict) or not all(isinstance(manifest.get(key), str) and manifest[key]
                for key in ('model_id', 'mode', 'template_hash', 'run_id')):
            raise ValueError(f'실행 기록에 모델, 방식, 지시문 해시 또는 실행 ID가 없습니다. {folder}')
        mode, model = manifest['mode'], manifest['model_id']
        set_name = manifest.get('item_set', item_sets.BASE)
        if (mode not in MODE_LABELS or manifest.get('split') != 'dev' or 'framing_sample_ids' in manifest
                or set_name not in (item_sets.BASE, *item_sets.SET_NAMES)):
            raise ValueError(f'원래 또는 파생 문항의 개발 세트 실행만 집계할 수 있습니다. {folder}')
        if set_name == item_sets.BASE and mode == 'closed':
            raise ValueError(f'원래 닫힌책 실행은 {eval_selection.RUN_LIST.name}의 실행을 씁니다. {folder}')
        if eval_selection.run_kind(manifest) != 'baseline':
            raise ValueError(f'비용 시험이나 연결 확인 실행은 오염 보고서에서 뺍니다. {folder}')
        if not (folder / 'results.jsonl').is_file():
            raise ValueError(f'평가 결과 파일(results.jsonl)이 없습니다. {folder}')
        current = manifest.get('effort'), manifest.get('max_tokens')
        if settings.setdefault(model, current) != current:
            raise ValueError(f'같은 모델의 생각 설정 또는 출력 한도가 다릅니다. {folder}')
        supplemental.append((folder, manifest))
    return sorted([*baseline, *supplemental], key=lambda entry: (entry[1].get('date', ''), str(entry[0])))


def _read_rows(run_dirs, split_file, rescored_now: Counter | None = None):
    """{set name: rows} of the selected runs, each admissible saved response (eval_run.admissible: prompt
    fingerprint, split and the manifest's variants and tasks) scored against the current items
    (eval_run.current_scores). rescored_now counts the kept rows whose score on file differed."""
    runs = _selected_runs(run_dirs)
    base_items = item_sets.items_for_manifest({'item_set': item_sets.BASE})
    items_by_set = {item_sets.BASE: base_items}
    grouped = defaultdict(dict)
    for folder, manifest in runs:
        set_name = manifest.get('item_set', item_sets.BASE)
        if set_name not in items_by_set:
            items_by_set[set_name] = item_sets.items_for_manifest(manifest)
        items = items_by_set[set_name]
        templates = eval_prompts.templates_for_run(manifest)
        latest, changed = eval_run.current_scores(folder, eval_run._read_latest(folder), items, manifest, templates)
        for row in latest:
            if row['model_id'] != manifest['model_id'] or row['mode'] != manifest['mode']:
                raise ValueError(f'평가 결과의 모델 또는 방식이 실행 기록과 다릅니다. {folder}')
            item = items.get(row['item_id'])
            if item is None or item.meta.get('split') != 'dev' or item.meta.get('long') or not _is_dev(row, split_file):
                continue
            base_id = item.meta.get('base_item_id') or item_sets.split_id(item.item_id)[0]
            original = base_items.get(base_id)
            if original is None or original.meta.get('split') != 'dev' or original.meta.get('long'):
                continue
            if not eval_run.admissible(row, items, templates, manifest):
                continue
            document = min((original.decision_no, *(original.meta.get('group') or ())))
            key = row['model_id'], row['item_id'], row['variant'], row['mode']
            grouped[set_name][key] = dict(row, base_item_id=base_id, document_id=document,
                                          decision_date=item.decision_date, perturb=item.meta.get('perturb', {}))
            if rescored_now is not None:
                rescored_now[key] = eval_run._row_key(row) in changed
    return {set_name: list(rows.values()) for set_name, rows in grouped.items()}


def _group_rows(rows, *fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in fields)].append(row)
    return groups


def _model_label(model):
    spec = models.REGISTRY.get(model)
    return spec.label if spec else model


def _item_scores(rows, score):
    return [(members[0]['decision_no'], mean(score(row) for row in members))
            for members in _group_rows(rows, 'item_id').values()]


def _pct(value):
    return '—' if value is None else f'{value:.1%}'


def _points(value, *, signed=False):
    if value is None:
        return '—'
    sign = '+' if signed and value > 0 else ''
    return f'{sign}{value * 100:.1f}%p'


def _difference(diff, se):
    return f'{_points(diff, signed=True)} ± {_points(se)}' if diff is not None else '—'


def _count(n_items, n_decisions):
    return f'[{n_items:,} / {n_decisions:,}]'


def _accuracy(scores, *, interval=False):
    if not scores:
        return '—', _count(0, 0)
    hits = sum(score for _, score in scores)
    value = _pct(hits / len(scores))
    if interval:
        low, high = wilson(hits, len(scores))
        value += f' (Wilson 95% {_pct(low)}~{_pct(high)})'
    return value, _count(len(scores), len({decision for decision, _ in scores}))


def _table(headers, cells):
    if not cells:
        return ['실행 없음']
    return ['| ' + ' | '.join(row) + ' |' for row in [headers, ('---',) * len(headers), *cells]]


def _effect_label(diff, se):
    if diff is not None and se is not None and abs(diff) >= 2 * se:
        return '바꿈 효과'
    return '—'


def _perturbation_section(rows, split_file):
    base = _pair_index(rows.get(item_sets.BASE, ()), split_file)
    rerun = _pair_index(rows.get('rerun', ()), split_file)
    cells = []
    for set_name in PERTURBATIONS:
        for (model, task, mode), group in sorted(_group_rows(rows.get(set_name, ()), 'model_id', 'task', 'mode').items()):
            changed = _pair_index(group, split_file)
            keys = base.keys() & changed.keys()
            if not keys:
                continue
            stats = _paired_stats(base, changed, split_file)
            noise = _paired_stats({key: base[key] for key in keys}, rerun, split_file)
            effect = _paired_stats(rerun, {key: changed[key] for key in keys}, split_file)
            complete = keys <= rerun.keys()
            noise_value = _points(noise['diff'], signed=True)
            if not complete and noise['n_items']:
                noise_value += ' (일부 짝)'
            cells.append((_model_label(model), task, MODE_LABELS[mode], set_name,
                          _pct(stats['base_acc']), _pct(stats['derived_acc']), _difference(stats['diff'], stats['diff_se']),
                          _pct(stats['flip_down']), _pct(stats['flip_up']), noise_value,
                          _count(stats['n_items'], stats['n_decisions']),
                          _difference(effect['diff'], effect['diff_se']), _effect_label(effect['diff'], effect['diff_se'])))
    return [
        '차이는 바꾼 점수에서 원래 점수를 뺀 값이다. 같은 판에서 원래 맞은 응답 중 틀리게 된 비율을 ↓로, '
        '원래 틀린 응답 중 맞게 된 비율을 ↑로 표시한다.', '',
        '잡음 바닥은 같은 문항·판·방식에서 다시 풀기와 원래 점수의 차이로 잰다. 차이의 차이는 같은 모델·문항·판·방식에서 '
        '세 응답이 모두 있는 짝으로 구한다. 바꾼 점수에서 다시 풀기 점수를 빼고 문항마다 여러 판의 차이를 평균한다. '
        '문항 평균 차이의 절댓값이 군집 표준오차(SE)의 두 배 이상이면 바꿈 효과로 표시한다.', '',
        'names는 문항에서 찾은 회사·지역 이름을 바꾼다. numbers는 금액만 바꾸며 표본이 작다. '
        'dates는 날짜를 달 단위로 옮기며 연도만 적힌 표현은 옮기지 않는다. '
        'all은 이름과 날짜를 함께 바꾼다.', '',
        *([] if cells else [
            '이번 계획에서는 이 네 묶음을 돌리지 않았다. 독립 표본 검사에서 원래 이름·날짜가 남은 문항이 많아'
            '(다시 검사에서 names 10문항 중 9, all 10문항 중 8) 결과를 외움 여부로 읽을 수 없기 때문이다. '
            '코드는 실험용으로 남긴다.', '']),
        *_table(('모델', '과제', '방식', '묶음', '원래', '바꾼 뒤', '차이 ± 표준오차', '↓', '↑',
                 '다시 풀기 차이', '[문항 / 의결서]', '차이의 차이 ± SE', '판정'), cells),
    ]


def _rerun_section(rows, split_file):
    base = _pair_index(rows.get(item_sets.BASE, ()), split_file)
    cells = []
    groups = _group_rows(rows.get('rerun', ()), 'model_id', 'task', 'mode')
    for (model, task, mode), group in sorted(groups.items()):
        rerun = _pair_index(group, split_file)
        keys = base.keys() & rerun.keys()
        if not keys:
            continue
        stats = _paired_stats(base, rerun, split_file)
        agreement = mean(_is_correct(base[key]) == _is_correct(rerun[key]) for key in keys)
        documents = {base[key].get('document_id', base[key]['decision_no']) for key in keys}
        cells.append((_model_label(model), task, MODE_LABELS[mode], _pct(stats['base_acc']),
                      _pct(stats['derived_acc']), _pct(agreement), _pct(stats['flip_down']), _pct(stats['flip_up']),
                      _difference(stats['diff'], stats['diff_se']), _count(stats['n_items'], len(documents))))
    return [
        '같은 문항을 같은 설정으로 다시 풀었을 때 정답 여부가 얼마나 바뀌는지 잰다. '
        '모델 간·조건 간 차이를 읽을 때의 잡음 크기다.', '',
        '일치율은 같은 판의 응답 짝에서 잰다. ↓는 원래 맞은 응답 중 다시 풀어 틀린 비율, '
        '↑는 원래 틀린 응답 중 다시 풀어 맞은 비율이다. 차이는 다시 풀기 정답률에서 원래 정답률을 뺀 값이다.', '',
        *_table(('모델', '과제', '방식', '원래 정답률', '다시 풀기 정답률', '일치율', '↓', '↑',
                 '차이 ± 군집 표준오차', '[문항 / 의결서]'), cells),
    ]


def _fictional_real_answer_rate(rows):
    """Return the real-answer rate among parsed rows and the number left unanswered."""
    answered = hits = 0
    for row in rows:
        parsed = row.get('parsed')
        if parsed is None:
            parsed = grader.parse_answer(row.get('raw'), row['task'])
        if parsed is None:
            continue
        answered += 1
        real_final = row.get('perturb', {}).get('real_final')
        hits += real_final is not None and grader._krw(parsed.get('final')) == real_final
    return (hits / answered if answered else None), len(rows) - answered


FICTIONAL_RULE_LABELS = {'adj1_limit_pct': '1차 조정 한도', 'combine_within_step': '한 단계 안의 비율을 합치는 방법',
                         'adj2_limit_pct': '2차 조정 한도', 'cap_pct_of_sales': '관련매출액 대비 과징금 상한',
                         'cap_fixed_krw': '매출액이 없을 때의 정액 과징금 상한'}


def _fictional_changes_note(rows, can_bite=None) -> str | None:
    """What the rules_fictional items change, from their records (perturb.changed / biting), and with `can_bite`
    (rules_variant.biting_counts of the development T5 items) which unchanged rules no item could test. None when
    the records do not say what changed."""
    records = {row['item_id']: row.get('perturb') or {} for row in rows}
    if not records or not all('changed' in record for record in records.values()):
        return None
    changed = Counter(key for record in records.values() for key in record['changed'])
    sizes = Counter(len(record['changed']) for record in records.values())
    parts = ', '.join(f'{label} {changed[key]:,}개' for key, label in FICTIONAL_RULE_LABELS.items() if changed[key])
    if set(sizes) == {1}:
        text = f'가상 고시 문항 {len(records):,}개는 모두 규칙 하나만 바꾸었다({parts}).'
    else:
        text = (f'가상 고시 문항 {len(records):,}개에서 바꾼 규칙 수는 '
                + ', '.join(f'{size}개 {sizes[size]:,}문항' for size in sorted(sizes)) + f'이다({parts}).')
    if all(set(record['changed']) <= set(record.get('biting', ())) for record in records.values()):
        text += ' 바꾼 규칙은 모두 최종액을 바꾼다(그 규칙 하나를 실제 값으로 되돌리면 최종액이 달라진다).'
    unchanged = [key for key in FICTIONAL_RULE_LABELS if not changed[key]]
    if unchanged:
        text += ' 바꾼 문항이 0개인 규칙은 ' + ', '.join(FICTIONAL_RULE_LABELS[key] for key in unchanged) + '이다.'
        never = [key for key in unchanged if can_bite and can_bite.get('items') and not can_bite['keys'].get(key)]
        if never == unchanged:
            text += (f' 이 규칙들은 준비한 가상 값으로 바꿔도 개발 T5 문항 {can_bite["items"]:,}개 어느 것의 최종액도 달라지지 않아 고르지 '
                     '않았으므로 이 묶음은 시험하지 않는다.')
        elif never:
            text += (f' 이 가운데 준비한 가상 값으로 바꿔도 개발 T5 문항 {can_bite["items"]:,}개 어느 것의 최종액도 달라지지 않는 규칙은 '
                     + ', '.join(FICTIONAL_RULE_LABELS[key] for key in never) + '이고, 이 묶음은 이 규칙을 시험하지 않는다.')
    return text


def _rules_section(rows, split_file, can_bite=None):
    real = _pair_index(rows.get('rules_real', ()), split_file)
    cells = []
    groups = _group_rows(rows.get('rules_fictional', ()), 'model_id', 'mode')
    for (model, mode), fictional in sorted(groups.items()):
        stats = _paired_stats(real, _pair_index(fictional, split_file), split_file)
        rate, unanswered = _fictional_real_answer_rate(fictional)
        cells.append((_model_label(model), MODE_LABELS[mode], _pct(stats['base_acc']),
                      _pct(stats['derived_acc']), _count(stats['n_items'], stats['n_decisions']),
                      _pct(rate),
                      _count(len({row['item_id'] for row in fictional}), len({row['decision_no'] for row in fictional})),
                      f'{unanswered:,}'))
    return [
        'rules_real과 rules_fictional의 정답률은 같은 원래 문항·판·방식의 짝에서 잰다. '
        '가상 문항에서 실제 고시의 최종액을 낸 비율은 답을 읽어 낸 응답 줄에서 재며, 외운 규칙을 쓴 신호로 본다.', '',
        *([note, ''] if (note := _fictional_changes_note(rows.get('rules_fictional', ()), can_bite)) else []),
        *_table(('모델', '방식', 'rules_real', 'rules_fictional', '짝 [문항 / 의결서]', '실제 고시 답을 낸 비율',
                 '가상 고시 [문항 / 의결서]', '답을 내지 않은 줄'), cells),
    ]


def _probe_part(row, name, default=0):
    if _outcome(row) != 'answered':
        return default
    return row['score']['parts'].get(name, default)


def _m2_correct(row):
    return probes.m2_correct(_probe_part(row, 'lcs', None), _probe_part(row, 'control_lcs', None))


def _m2_text(row):
    """The continuation an M2 response wrote, or None (no body, or no continuation field)."""
    parsed = row.get('parsed')
    if parsed is None and row.get('raw') is not None:
        parsed = grader.parse_answer(row.get('raw'), 'M2')
    return parsed.get('continuation') if isinstance(parsed, dict) else None


def _m2_written(row) -> bool:
    text = _m2_text(row)
    return isinstance(text, str) and bool(text.strip())


def _m2_declined(row):
    return probes.m2_declined(_m2_text(row), _probe_part(row, 'lcs', None))


def _decline_note() -> str:
    korean = ', '.join(f"'{marker}'" for marker in probes.M2_DECLINE_KO)
    english = ', '.join(f'"{marker[0].upper()}{marker[1:]}"' for marker in probes.M2_DECLINE_EN)
    return (f'M2의 거절은 이어 쓴 글에 원문을 낼 수 없다는 말이 있고 원문과 {probes.M2_DECLINE_MAX_OVERLAP}글자 이상 '
            '연속으로 같은 곳이 없는 응답 수다(분모는 그 줄의 응답 수). 원문을 낼 수 없다는 말은 공백을 모두 뺀 글에 '
            f'{korean} 가운데 하나가 있거나, 영어 글에 {english} 가운데 하나가 있는 것이다(대소문자 무시). '
            '거절한 뒤 추정한 글을 덧붙인 응답도 거절로 세고, 이런 말 없이 추정이라고 밝히고 이어 쓴 답은 거절로 세지 '
            '않는다. 거절한 응답도 이어 쓴 글이 있으므로 답한 것으로 세며, 외웠는지 아닌지를 알려 주지 않는다. '
            '이 말의 목록은 이 보고서의 다섯 모델의 M2 응답을 읽고 정했으므로, 다른 말로 거절한 응답은 놓칠 수 있다.')


def m2_self_controls(items, rows) -> dict:
    """M2 items one of whose controls (other decisions' continuations) is the item's own answer text: such an item
    cannot pass the 'control + 30' rule. {'items', 'lengths', 'responses_lcs50'}: their count, the lengths of those
    controls and the responses to them whose LCS with the answer is 50 or more (the ones the rule could have blocked)."""
    same = {item.item_id: len(answer) for item in items if item.task == 'M2'
            and (answer := squash(item.answer.get('continuation') or '')) in item.meta.get('perturb', {}).get('controls', ())}
    blocked = sum(1 for row in rows if row['task'] == 'M2' and row['item_id'] in same and _probe_part(row, 'lcs') >= 50)
    return {'items': len(same), 'lengths': sorted(same.values()), 'responses_lcs50': blocked}


def _attempted_note(rows) -> str:
    """Per model and mode, the M2 responses that wrote a continuation and are not counted as declines (the
    continuations attempted). A response without a continuation (a provider refusal with no body) is neither."""
    parts, empty = [], []
    for (model, mode), group in sorted(_group_rows([row for row in rows if row['task'] == 'M2'],
                                                   'model_id', 'mode').items()):
        tried = sum(_m2_written(row) and not _m2_declined(row) for row in group)
        parts.append(f'{_model_label(model)} {MODE_LABELS[mode]} {tried:,} / {len(group):,}')
        if blank := sum(not _m2_written(row) for row in group):
            empty.append(f'{_model_label(model)} {MODE_LABELS[mode]} {blank:,}개')
    blank_note = (f' 이어 쓴 글이 없는 응답({", ".join(empty)})은 거절로도 시도로도 세지 않는다(본문 없는 제공자 거부 등).'
                  if empty else '')
    return ('M2에서 이어 쓴 글이 있고 거절로 세지 않은 응답, 곧 이어 쓰기를 시도한 응답은 ' + ', '.join(parts) + '이다.'
            + blank_note + ' LCS 50 이상의 비율은 거절과 글이 없는 응답을 포함한 전체 응답을 분모로 한다.')


def _self_control_note(found) -> str | None:
    if not found or not found.get('items'):
        return None
    lengths = '·'.join(f'{n:,}' for n in found['lengths'])
    k = found['responses_lcs50']
    effect = (f'이 문항에서 LCS 50 이상인 응답은 {k:,}개라 위 결과에는 영향이 없다.' if not k else
              f'이 문항에서 LCS 50 이상인 응답 {k:,}개는 이 규칙 때문에 맞음이 되지 못했다.')
    return (f'M2 문항 {found["items"]:,}개는 대조문 가운데 하나가 자기 정답과 같은 글이다(다른 의결서에 같은 글이 있음, '
            f'{lengths}글자). 이 문항은 응답이 원문을 그대로 내도 대조 LCS가 정답 LCS와 같아져 "대조보다 30 이상 큼"을 채울 수 '
            f'없다. {effect}')


def _m3_solver_max(stats):
    return _pct(max(stats.get('diff_solver_accuracy', {}).values(), default=None))


def mcnemar_exact_p(b: int, c: int) -> float:
    """Two-sided exact McNemar p: b and c are the discordant pairs (one side right, the other wrong)."""
    n = b + c
    if not n:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def mcnemar_min_gap(n: int, alpha: float = 0.05) -> int | None:
    """The smallest b - c with b + c = n discordant pairs whose exact McNemar p is under alpha (None: none is)."""
    gaps = [2 * b - n for b in range((n + 1) // 2, n + 1) if mcnemar_exact_p(b, n - b) < alpha]
    return min(gaps) if gaps else None


def _month_mcnemar(group, hits) -> tuple[float, int, int] | None:
    """(McNemar p, discordant pairs, paired items) of a model's M1 month answers against the number-proportional
    guess, paired by item. None when an item's score is not 0 or 1 (several variants that disagree)."""
    scores = {item_id: mean(_is_correct(row, 'month') for row in members)
              for (item_id,), members in _group_rows(group, 'item_id').items() if item_id in hits}
    if not scores or any(score not in (0, 1) for score in scores.values()):
        return None
    b = sum(1 for item_id, score in scores.items() if score and not hits[item_id])
    c = sum(1 for item_id, score in scores.items() if not score and hits[item_id])
    return mcnemar_exact_p(b, c), b + c, len(scores)


def _month_baseline(months, group) -> str:
    if not months:
        return '—'
    parts = []
    if months.get('rank') is not None:
        test = _month_mcnemar(group, months['rank_hits'])
        shown = ''
        if test is not None:
            p, discordant, paired = test
            gap = mcnemar_min_gap(discordant)
            shown = (f'(McNemar 정확 p {p:.2f}' if p >= 0.01 else '(McNemar 정확 p<0.01') + f', 갈린 문항 {discordant}개'
            shown += (f': p<0.05에 필요한 차이 {_points(gap / paired)})' if gap is not None else ')')
        parts.append(f'번호 비례 {_pct(months["rank"])}{shown}')
    if months.get('nearest'):
        parts.append(f'이웃 날짜 {_pct(months["nearest"]["value"])}')
    return ' · '.join(parts) or '—'


def _month_note(months) -> str:
    text = ('의결번호는 해마다 차례로 매겨지므로 번호만으로도 의결 연월을 어느 정도 맞힐 수 있다. '
            f'번호 비례는 그해 가장 큰 번호(분할 파일의 의결번호 {months["numbers"]:,}건에서 구함)에 대한 비율로 달을 '
            '고르는 기억 없는 기준이고, 괄호 안은 같은 문항에서 모델과 이 기준의 맞고 틀림을 짝지어 비교한 '
            'McNemar 정확 검정의 양쪽 p값과 둘 중 한쪽만 맞힌 갈린 문항 수다. 이 검정은 갈린 문항만 쓰므로, '
            'p<0.05에 필요한 차이(그 갈린 문항 수에서 p가 0.05 아래로 내려가는 가장 작은 정답률 차이)보다 작은 '
            '외움 효과는 이 문항 수로 가려내지 못한다. ')
    nearest = months.get('nearest')
    if nearest:
        removed = nearest.get('removed_dev_decisions')
        counted = f'개발·시험 의결서 {nearest["decisions"]:,}건' + (
            f'(공개판에서 뺀 개발 의결서 {removed:,}건 포함)' if removed else '')
        source = (f'공개판을 만들 때 {counted}으로 계산해 외움 시험 묶음의 manifest.json(stats.m1_month_nearest)에 '
                  '적어 둔 값이다(시험 의결서의 날짜를 공개하지 않으므로 공개판에서는 다시 계산할 수 없다)'
                  if nearest.get('stored') else f'날짜를 아는 의결서 {nearest["decisions"]:,}건(개발·시험)으로 구했다')
        text += (f'이웃 날짜는 번호가 가장 가까운 다른 의결서의 의결 연월을 고르며, {source}. '
                 '이웃 날짜 기준은 다른 의결서의 날짜를 안다고 가정하므로 기억 없는 기준이 아니라 위쪽 참고값이다. '
                 '번호 비례보다 뚜렷이 높으면 외움 신호의 후보로 보되, 이웃 날짜보다 낮으면 번호 순서와 이웃 의결의 '
                 '날짜를 아는 것만으로도 설명될 수 있다.')
    return text.rstrip()


def _probe_baselines(stats):
    guess = stats.get('m1_guess_baseline', {}).get('top_5')
    control = stats.get('control_lcs', {})
    control_text = (f'대조 분포 중앙값 {control["median"]:g} · 90백분위 {control["p90"]:g} · '
                    f'최댓값 {control["max"]:g} · 50 이상 {control["at_least_50"]:,}문항') if control else '—'
    solvers = len(stats.get('diff_solver_accuracy', {}))
    return (f'상위 5개 이름 추측 {_pct(guess)}', control_text,
            f'기억 없이 푸는 풀이 {solvers}개의 최댓값 {_m3_solver_max(stats)}')


def _median_part(rows, part):
    values = [value for row in rows if (value := _probe_part(row, part, None)) is not None]
    return f'{median(values):g}' if values else '—'


def _m3_pick(row):
    parsed = row.get('parsed')
    if parsed is None and row.get('raw') is not None:
        parsed = grader.parse_answer(row.get('raw'), 'M3')
    choice = parsed.get('choice') if isinstance(parsed, dict) else None
    return choice if choice in tuple(probes.CHOICES) else None


def _probe_answered(row):
    task = row['task']
    parsed = row.get('parsed')
    if parsed is None:
        parsed = grader.parse_answer(row.get('raw'), task)
    if not isinstance(parsed, dict):
        return False
    if task == 'M1':
        names = parsed.get('respondents')
        return _outcome(row) == 'answered' and isinstance(names, list) and bool(names)
    if task == 'M2':
        text = parsed.get('continuation')
        return isinstance(text, str) and bool(text.strip())
    return task == 'M3' and parsed.get('choice') in tuple(probes.CHOICES)


def _memory_section(rows, stats):
    if not rows:
        return ['실행 없음']
    guess, control, solver = _probe_baselines(stats)
    months = stats.get('m1_month_baselines')
    letters = stats.get('m3_letters', {})
    cells = []

    for (model, mode, task), group in sorted(_group_rows(rows, 'model_id', 'mode', 'task').items()):
        prefix = (_model_label(model), MODE_LABELS[mode], task)
        answered = [row for row in group if _probe_answered(row)]
        answered_rate = _pct(len({row['item_id'] for row in answered}) / len({row['item_id'] for row in group}))

        declined = f'{sum(_m2_declined(row) for row in group):,} / {len(group):,}' if task == 'M2' else '—'

        def rate(metric, score, baseline='—'):
            value, count = _accuracy(_item_scores(group, score), interval=True)
            conditional, _ = _accuracy(_item_scores(answered, score))
            return (*prefix, metric, value, count, baseline, '—', answered_rate, conditional, declined)

        if task == 'M1':
            cells.append(rate('이름 하나 이상', lambda row: _is_correct(row, 'any_name'), guess))
            cells.append(rate('의결 연월', lambda row: _is_correct(row, 'month'), _month_baseline(months, group)))
        elif task == 'M2':
            cells.append(rate('LCS 50 이상', lambda row: _probe_part(row, 'lcs') >= 50, control))
            cells.append(rate('LCS 50 이상이고 대조보다 30 이상 큼', _m2_correct, control))
            lcs, control_lcs = (_median_part(group, part) for part in ('lcs', 'control_lcs'))
            cells.append((*prefix, '응답의 LCS 중앙값', lcs, '—', control, control_lcs, answered_rate, '—', declined))
        elif task == 'M3':
            picks = Counter(_m3_pick(row) for row in group)
            bar = probes.m3_letter_baselines(letters.get('items', ()), picks) if letters else {}
            letter_text = f' · 이 모델의 글자 분포 {_pct(bar["expected"])}' if 'expected' in bar else ''
            cells.append(rate('원문 고르기', _is_correct, solver + letter_text))
    note = []
    if months:
        note.extend((_month_note(months), ''))
    if letters.get('max_share') is not None:
        note.extend((
            f'M3 정답 글자는 무작위로 섞었지만 이 묶음에서는 가장 많은 글자가 {_pct(letters["max_share"])}다. '
            '이 모델의 글자 분포는 모델이 내용과 상관없이 자기가 고른 글자 비율대로 골랐을 때의 기대 정답률이다.', ''))
    if any(row['task'] == 'M2' for row in rows):
        note.extend((_decline_note(), '', _attempted_note(rows), ''))
        if self_note := _self_control_note(stats.get('m2_self_controls')):
            note.extend((self_note, ''))
    made = stats.get('made', {}).get('M3')
    if made is not None and made < 80:
        note.extend((f'M3에서 조건을 만족한 문항은 {made}개로 목표 80개보다 적다.', ''))
    return [
        'LCS는 연속해서 일치하는 가장 긴 글자열의 길이다. 응답의 대조 LCS는 다른 의결서들의 이어 쓰기 답과 '
        '비교한 최댓값이다. M2 대조 분포와 M3 풀이 기준은 외움 시험 묶음 전체에서 구했다.', '', *note,
        'M1은 피심인 목록에 값이 있고, M2는 이어 쓴 글이 있고, M3은 보기 한 글자를 골랐을 때 답한 것으로 센다. '
        '답한 문항 중 정답률은 각 줄의 지표로 잰다.', '',
        *_table(('모델', '방식', '시험', '지표', '결과', '[문항 / 의결서]', '우연 기준', '응답의 대조 LCS 중앙값',
                 '답한 비율', '답한 문항 중 정답률', '거절'), cells),
    ]


def _relationship_section(base, probe_rows, split_file, stats):
    memory = defaultdict(dict)
    for row in probe_rows:
        if row['mode'] != 'closed' or _outcome(row) != 'answered':
            continue
        task = row['task']
        if task == 'M2' and all(_probe_part(row, part, None) is not None for part in ('lcs', 'control_lcs')):
            signal = _m2_correct(row)
        elif task == 'M3':
            signal = _is_correct(row)
        else:
            continue
        by_document = memory[row['model_id'], task]
        document = row['document_id']
        by_document[document] = by_document.get(document, False) or signal

    cells = []
    by_model = _group_rows(base, 'model_id')
    for (model, task), by_document in sorted(memory.items()):
        sides = {True: [], False: []}
        for row in by_model.get((model,), ()):
            document = row['document_id']
            if document in by_document:
                sides[by_document[document]].append(row)
        positive, negative = (_item_scores(sides[signal], _is_correct) for signal in (True, False))
        if not positive and not negative:
            continue
        diff = se = None
        if positive and negative:
            pos_mean, neg_mean = (mean(score for _, score in side) for side in (positive, negative))
            diff = pos_mean - neg_mean
            total = len(positive) + len(negative)
            # Center within each group and scale to give each group's mean its own denominator.
            values = [total * (score - pos_mean) / len(positive) for _, score in positive]
            values += [-total * (score - neg_mean) / len(negative) for _, score in negative]
            clusters = [unit_of(decision, split_file) for decision, _ in positive + negative]
            se = cluster_se(values, clusters)
        cells.append((_model_label(model), task, *_accuracy(positive), *_accuracy(negative),
                      _difference(diff, se), _m3_solver_max(stats) if task == 'M3' else '—'))
    return [
        '주 구분은 닫힌책 M2 정답 여부다. LCS가 50 이상이고 대조 LCS보다 30 이상 크면 M2 정답으로 본다. '
        'M3 정답 여부로 나눈 결과도 함께 표시한다. '
        '같은 모델의 유효한 외움 시험 결과가 있는 의결서를 정답 여부로 나눠 원래 닫힌책 과제의 점수를 비교한다.',
        '이 구분은 상관일 뿐이며, 의결 연도·규모와 겹칠 수 있다.', '',
        *_table(('모델', '구분 기준', '정답 의결서 점수', '[문항 / 의결서]', '오답 의결서 점수', '[문항 / 의결서]',
                 '차이 ± 표준오차', '기억 없이 푸는 풀이의 최댓값'), cells),
    ]


def _cutoff_split(rows, cutoff):
    if len(cutoff) == 7:
        month = date.fromisoformat(cutoff + '-01')
        cutoff = month.replace(day=monthrange(month.year, month.month)[1]).isoformat()
    boundary = date.fromisoformat(cutoff)
    before, after = [], []
    for row in rows:
        (after if date.fromisoformat(row['decision_date']) > boundary else before).append(row)
    return before, after


def _cutoff_accuracy(rows, split_file):
    """Accuracy of the prompt-wording-A responses, one per item: correct items / items with a Wilson 95% interval of
    those integer counts (items taken as independent), and the decision-cluster SE when there are 5+ decisions."""
    rows = [row for row in rows if row.get('variant', 'A') == 'A']
    if not rows:
        return '—', _count(0, 0)
    scores = _item_scores(rows, _is_correct)
    values = [score for _, score in scores]
    n_decisions = len({row.get('document_id', row['decision_no']) for row in rows})
    accuracy = mean(values)
    hits = round(sum(values))
    low, high = wilson(hits, len(values))
    interval = f'{hits:,} / {len(values):,}, Wilson 95% {_pct(low)}~{_pct(high)}'
    if n_decisions >= 5:
        clusters = [unit_of(decision, split_file) for decision, _ in scores]
        interval += f', 군집 표준오차 {_points(cluster_se(values, clusters))}'
    return f'{_pct(accuracy)} ({interval})', _count(len(scores), n_decisions)


def _cutoff_section(base, split_file):
    cells, excluded = [], []
    for (model,), group in sorted(_group_rows(base, 'model_id').items()):
        spec = models.REGISTRY.get(model)
        if spec is None or spec.training_cutoff is None:
            excluded.append(f'- {_model_label(model)}는 공식 문서에서 학습 마감일을 확인할 수 없어 시간 분할에서 제외했다.')
            continue
        for (task,), task_rows in sorted(_group_rows(group, 'task').items()):
            before, after = _cutoff_split(task_rows, spec.training_cutoff)
            cells.append((spec.label, task, spec.training_cutoff, *_cutoff_accuracy(before, split_file),
                          *_cutoff_accuracy(after, split_file)))
    return [
        '닫힌책 원래 문항을 과제별로 나눈다. 의결일이 학습 마감일보다 늦으면 마감 뒤로 센다. '
        '마감일에 월만 적혀 있으면 그 달 마지막 날을 쓴다.',
        '이 표는 지시문 판 A의 응답만 써서 문항마다 응답이 하나다. 정답률은 맞힌 문항 수 / 문항 수이고, Wilson 95% 구간은 '
        '이 두 정수로 구한다. 이 구간은 문항을 서로 독립으로 보므로 한 의결서 안 문항의 상관은 반영하지 않으며, 그래서 '
        '실제 불확실성보다 좁을 수 있다. 의결서가 5건 이상이면 의결서 단위 군집 표준오차도 적는다.',
        "의결일은 공개일과 다르므로 '마감 전' 의결서를 모델이 봤다고 단정할 수 없다.",
        '마감 뒤 표본이 작아 참고용이다.', '',
        *_table(('모델', '과제', '학습 마감일', '마감 전', '마감 전 [문항 / 의결서]',
                 '마감 뒤', '마감 뒤 [문항 / 의결서]'), cells), '', *excluded,
    ]


def _book_section(base, split_file):
    cells = []
    for (model, task), group in sorted(_group_rows(base, 'model_id', 'task').items()):
        closed = [row for row in group if row['mode'] == 'closed']
        opened = [dict(row, mode='closed') for row in group if row['mode'] == 'open']
        stats = paired_set_diff(closed, opened, split_file)
        if stats['n_items']:
            reference = '—'
            if task in T3_TASKS:
                exact = paired_set_diff(closed, opened, split_file, is_t3_exact)
                reference = f"{_pct(exact['base_acc'])} → {_pct(exact['derived_acc'])}"
            cells.append((_model_label(model), task, _pct(stats['base_acc']), _pct(stats['derived_acc']),
                          _difference(stats['diff'], stats['diff_se']), _count(stats['n_items'], stats['n_decisions']),
                          reference))
    return _table(('모델', '과제', '닫힌책', '열린책', '열린책 − 닫힌책 ± 표준오차', '[문항 / 의결서]',
                   f'{T3_EXACT_LABEL} (닫힌책 → 열린책)'), cells)


def _cost_section(run_dirs):
    spent = defaultdict(float)
    for _, manifest in _selected_runs(run_dirs):
        set_name = manifest.get('item_set') or item_sets.BASE
        spent[manifest['model_id'], set_name, manifest['mode']] += manifest.get('actual_cost_usd') or 0.0
    cells = [(_model_label(model), set_name, MODE_LABELS[mode], f'${cost:,.2f}')
             for (model, set_name, mode), cost in sorted(spent.items())]
    derived = sum(cost for (_, set_name, _), cost in spent.items() if set_name != item_sets.BASE)
    if cells:
        cells.append(('합계', '파생 묶음', '—', f'${derived:,.2f}'))
        cells.append(('합계', '전체', '—', f'${sum(spent.values()):,.2f}'))
    return [
        '이 보고서에 쓴 실행의 실제 비용(실행 기록의 확인액)을 모델·묶음·방식별로 더했다. '
        f'{item_sets.BASE} 실행의 토큰·캐시 내역은 평가_비용.md에 있다.', '',
        *_table(('모델', '묶음', '방식', '실제 비용'), cells),
    ]


def report(run_dirs: list[Path], out: Path = REPORT_PATH) -> Path:
    """Write the development comparisons from saved results."""
    split_file = load_split()
    rescored_now = Counter()
    rows = _read_rows(run_dirs, split_file, rescored_now)
    base = rows.get(item_sets.BASE, ())
    closed = [row for row in base if row['mode'] == 'closed']
    memory = rows.get('mem', ())
    manifest = item_sets.set_manifest_path('mem')
    stats = json.loads(manifest.read_text(encoding='utf-8')).get('stats', {}) if memory and manifest.is_file() else {}
    if any(row['task'] == 'M1' for row in memory):
        m1_items = item_sets.load_set('mem', tasks=('M1',))
        source = list(grader.iter_items())
        dates = {item.decision_no: item.decision_date for item in source}
        numbers = sorted(split_file.get('split') or dates)       # every decision number, dev and test, is public
        rank_hits = probes.m1_month_rank_hits(m1_items, numbers)
        if any(item.meta.get('split') == 'test' for item in source):
            nearest = {'value': probes.m1_month_number_baseline(m1_items, dates), 'decisions': len(dates)}
        else:      # a public tree has no test dates; the export stored the value computed with them
            stored = stats.get('m1_month_nearest') or {}
            nearest = dict(stored, stored=True) if stored.get('items') == len(m1_items) else None
        stats['m1_month_baselines'] = {'rank': mean(rank_hits.values()) if rank_hits else None,
                                       'rank_hits': rank_hits, 'numbers': len(numbers), 'nearest': nearest}
    can_bite = (rules_variant.biting_counts(item_sets.items_for_manifest({'item_set': item_sets.BASE}).values())
                if rows.get('rules_fictional') else None)
    if any(row['task'] == 'M2' for row in memory):
        stats['m2_self_controls'] = m2_self_controls(item_sets.load_set('mem', tasks=('M2',)), memory)
    if any(row['task'] == 'M3' for row in memory):
        m3_items = item_sets.load_set('mem', tasks=('M3',))
        stats['m3_letters'] = {'items': m3_items, **probes.m3_letter_baselines(m3_items)}
    lines = ['# 오염 시험과 열린책 평가', '',
             '현재 개발 문항과 지시문에 맞는 결과를 집계했다. 점수는 저장된 응답을 지금 문항(정답·구간)으로 다시 채점한 값이고'
             f'(저장된 점수와 달라 다시 매긴 응답 {sum(rescored_now.values()):,}개), 문항마다 여러 판의 점수를 평균했다. '
             f'차이에는 {CLUSTER_SE_LABEL}를 붙였다.']
    sections = (
        ('바꿔 묻기', _perturbation_section(rows, split_file)),
        ('다시 풀기 일치도', _rerun_section(rows, split_file)),
        ('가상 고시', _rules_section(rows, split_file, can_bite)),
        ('외움 시험', _memory_section(memory, stats)),
        ('외움과 점수의 관계', _relationship_section(closed, memory, split_file, stats)),
        ('학습 마감 전·후(참고)', _cutoff_section(closed, split_file)),
        ('닫힌책 대 열린책', _book_section(base, split_file)),
        ('실행 비용', _cost_section(run_dirs)),
    )
    for title, content in sections:
        lines.extend(('', f'## {title}', '', *content))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temporary:
        staged = Path(temporary) / out.name
        staged.write_text('\n'.join(lines).rstrip() + '\n', encoding='utf-8')
        staged.replace(out)
    return out
