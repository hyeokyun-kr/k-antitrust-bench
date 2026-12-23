"""Read and validate the runs selected for publication."""

import json
from collections import defaultdict
from pathlib import Path

from . import eval_run, item_sets, paths

RUN_LIST = paths.REPO / 'docs' / '평가_실행목록.json'
_LEGACY_SMOKE = 'claude-haiku-5-5-closed-4dccdbf9d11231c0a247'


def run_kind(manifest):
    if manifest.get('smoke') or manifest['run_id'] == _LEGACY_SMOKE:
        return 'smoke'
    if manifest.get('pilot_n') is not None:
        return 'pilot'
    return 'baseline'


def design_label(manifest):
    kind = run_kind(manifest)
    if kind == 'pilot':
        design = f'비용 시험 · 의결서 표본 (목표 {manifest["pilot_n"]:,}문항)'
    elif manifest.get('per_task') is not None:
        design = f'과제별 {manifest["per_task"]:,}문항 표본'
    else:
        design = '전체'
    if kind == 'smoke':
        design = f'smoke · {design}'
    return f'{design} · 시드 {manifest.get("seed", "—")}'


def read_runs(run_dirs):
    """Read positional paths or a JSON array of repository-relative paths or run IDs."""
    if not run_dirs:
        if not RUN_LIST.is_file():
            raise ValueError(f'평가 폴더를 지정하거나 {RUN_LIST.name}에 실행 목록을 적어 주세요.')
        run_dirs = json.loads(RUN_LIST.read_text(encoding='utf-8'))
        if not isinstance(run_dirs, list) or not run_dirs or not all(
                isinstance(path, str) and path.strip() for path in run_dirs):
            raise ValueError(f'{RUN_LIST.name}에는 평가 폴더 경로 또는 실행 ID를 담은 JSON 배열이 필요합니다.')
        run_dirs = [paths.REPO / path if Path(path).parent != Path('.') else eval_run.RUNS_DIR / path
                    for path in run_dirs]
    manifests = []
    hashes = defaultdict(set)
    model_settings = {}
    kinds = set()
    folders = set()
    for path in run_dirs:
        folder = Path(path)
        if not folder.exists() and folder.parent == Path('.'):
            folder = eval_run.RUNS_DIR / folder
        folder = folder.resolve()
        if folder in folders:
            continue
        folders.add(folder)
        manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
        if isinstance(manifest, dict) and manifest.get('item_set', item_sets.BASE) != item_sets.BASE:
            raise ValueError('파생 문항 묶음 실행은 오염 보고서(kab contam-report)로 집계합니다.')
        required = ('model_id', 'mode', 'template_hash', 'run_id')
        if not isinstance(manifest, dict) or not all(
                isinstance(manifest.get(key), str) and manifest[key] for key in required):
            raise ValueError(f'실행 기록에 모델, 방식, 지시문 해시 또는 실행 ID가 없습니다. {folder}')
        if manifest['mode'] not in ('closed', 'open'):
            raise ValueError(f'평가 방식은 closed 또는 open이어야 합니다. {folder}')
        if manifest.get('split') != 'dev' or 'framing_sample_ids' in manifest:
            raise ValueError(f'일반 개발 세트 평가 실행만 집계할 수 있습니다. {folder}')
        if not (folder / 'results.jsonl').is_file():
            raise ValueError(f'평가 결과 파일(results.jsonl)이 없습니다. {folder}')
        model_id = manifest['model_id']
        first = model_settings.setdefault(model_id, manifest)
        for field in ('effort', 'max_tokens'):
            if manifest.get(field) != first.get(field):
                raise ValueError(f'{model_id} 실행에 서로 다른 {field} 값이 있습니다. '
                                 f'{first["run_id"]}, {manifest["run_id"]}')
        pair = model_id, manifest['mode']
        hashes[pair].add(manifest['template_hash'])
        if len(hashes[pair]) > 1:
            raise ValueError(f'{pair[0]} ({pair[1]}) 실행에 서로 다른 template_hash가 있습니다.')
        kinds.add(run_kind(manifest))
        manifests.append((folder, manifest))
    if 'baseline' in kinds and kinds & {'pilot', 'smoke'}:
        raise ValueError('비용 시험 또는 smoke를 개발 세트 전체·과제별 표본 실행과 섞을 수 없습니다.')
    return sorted(manifests, key=lambda entry: (entry[1].get('date', ''), str(entry[0])))
