"""Build the three evaluation prompts from the model-facing item inputs."""
import hashlib
import re
import subprocess
from functools import cache
from pathlib import Path

from .codebook import CODES, END_BASIS, START_BASIS
from .gold_llm import GRAVITIES
from .items import ADJ, TASKS, Item
from .providers import Prompt
from .sections import PAGE_RE

VARIANTS = ('A', 'B', 'C')
_TEMPLATES = Path(__file__).parent / 'prompts' / 'eval'
_ARCHIVE = Path(__file__).parent / 'prompts' / 'eval_archive'
_NAMES = ('T1', 'T2', 'T3', 'T4', 'T5', 'common')
_REASON_CODES = tuple(code for code in CODES if code not in ('사유문구없음', 'UNCLASSIFIED'))
_PAGE_LINE = re.compile(rf'^[ \t]*(?:{PAGE_RE.pattern}|-[ \t]*\d+[ \t]*-)[ \t]*(?:\n|$)', re.MULTILINE)


def _sections(name: str, templates=None, *, derived: bool = False) -> dict[str, str]:
    folder = _TEMPLATES.with_name('derived') if derived else _TEMPLATES
    text = (templates[name].decode('utf-8') if templates is not None
            else (folder / f'{name}.md').read_text(encoding='utf-8'))
    sections = {}
    for block in re.split(r'^## ', text, flags=re.MULTILINE)[1:]:
        title, body = block.split('\n', 1)
        sections[title] = body.strip()
    return sections


def template_hash() -> str:
    """SHA-256 of the template contents in filename order."""
    digest = hashlib.sha256()
    for path in sorted(_TEMPLATES.glob('*.md')):
        digest.update(path.read_bytes())
    return digest.hexdigest()


def derived_template_hash() -> str:
    """SHA-256 of the derived template contents in filename order."""
    digest = hashlib.sha256()
    for path in sorted(_TEMPLATES.with_name('derived').glob('*.md')):
        digest.update(path.read_bytes())
    return digest.hexdigest()


@cache
def _historical_templates(commit: str, expected_hash: str) -> dict[str, bytes]:
    folder = _ARCHIVE / str(expected_hash)
    if folder.is_dir():
        try:
            templates = {name: (folder / f'{name}.md').read_bytes() for name in _NAMES}
        except OSError:
            raise ValueError(f'보관된 지시문 {expected_hash}를 읽을 수 없습니다.') from None
        if hashlib.sha256(b''.join(templates.values())).hexdigest() != expected_hash:
            raise ValueError(f'보관된 지시문 {expected_hash}의 해시가 맞지 않습니다.')
        return templates
    if not isinstance(commit, str) or not re.fullmatch(r'[0-9a-f]{7,64}', commit):
        raise ValueError('이전 지시문을 확인할 수 있는 실행 커밋이 없습니다.')
    names = ('T1', 'T2', 'T3', 'T4', 'T5', 'common')
    try:
        templates = {name: subprocess.check_output(
            ['git', 'show', f'{commit}:kab/prompts/eval/{name}.md'], cwd=_TEMPLATES,
            stderr=subprocess.DEVNULL) for name in names}
    except (OSError, subprocess.CalledProcessError):
        raise ValueError(f'실행 커밋 {commit}에서 이전 지시문을 읽을 수 없습니다.') from None
    digest = hashlib.sha256(b''.join(templates.values())).hexdigest()
    if digest != expected_hash:
        raise ValueError(f'실행 커밋 {commit}의 지시문 해시가 실행 기록과 다릅니다.')
    return templates


def templates_for_run(manifest: dict):
    """Recover the template version named by the manifest when it predates this checkout."""
    expected_hash = manifest['template_hash']
    if expected_hash == template_hash():
        return None
    return _historical_templates(manifest.get('git_commit'), expected_hash)


def _passage(text: str) -> str:
    return _PAGE_LINE.sub('', text).strip()


def _basis_choices(labels: tuple[str, ...], template: dict[str, str]) -> str:
    return '\n'.join(f'  - `{label}` — {template[label]}' for label in labels)


def _numbers_table(inputs: dict, template: dict[str, str]) -> str:
    fields = ('rounding_unit_krw', 'related_sales_krw', 'base_rate_pct', 'base_fixed_krw')
    rules = inputs.get('rules')
    values = {}
    for field in fields:
        value = rules[field] if rules and field == 'rounding_unit_krw' else inputs[field]
        values[field] = format(value, ',') if value is not None else template['missing']
    for step in ADJ:
        values[step] = ', '.join(f"{adj['direction']}{adj['pct']}%" for adj in inputs[step]) or template['empty']
    if rules:
        adj1_limit = rules['adj1_limit_pct']
        values.update(
            combine_within_step=template[rules['combine_within_step']],
            adj1_limit_pct=template['no_limit'] if adj1_limit is None else f'+{adj1_limit:g}%',
            adj2_limit_pct=f'±{rules["adj2_limit_pct"]:g}%',
            cap_pct_of_sales=f'{rules["cap_pct_of_sales"]:g}%',
            cap_fixed_krw=f'{rules["cap_fixed_krw"]:,}',
        )
    return template['prefix'].format(
        rules_version=inputs['rules_version'], law=template[inputs['law_regime']], **values,
    )


def build_prompt(item: Item, variant: str, mode: str = 'closed', refs: str | None = None,
                 *, templates=None) -> Prompt:
    """Keep the shared evidence ahead of the respondent and variant wording."""
    if variant not in VARIANTS:
        raise ValueError('지시문 판은 A, B, C 중 하나여야 합니다.')
    if mode not in ('closed', 'open'):
        raise ValueError('평가 방식은 closed, open 중 하나여야 합니다.')
    if item.task not in TASKS:
        raise ValueError('알 수 없는 평가 과제입니다.')

    inputs = item.input
    task = item.task[:2]
    common = _sections('common', templates)
    template = (_sections('T5F', derived=True) if task == 'T5' and inputs.get('rules')
                else _sections(task, templates))
    if task == 'T4':
        prefix = template['prefix'].format(**{step: _passage(inputs[f'{step}_passage']) for step in ADJ})
    elif task == 'T5':
        prefix = _numbers_table(inputs, template)
    else:
        prefix = common['facts'].format(facts=_passage(inputs['facts']))
    if mode == 'open' and refs:
        prefix += '\n\n' + common['references'].format(refs=refs)

    question = []
    if item.task == 'T3L1' and inputs.get('framing_text'):
        question.append('추가로 읽을 문단입니다.\n\n' + _passage(inputs['framing_text']))
    if item.task == 'T3L2':
        question.append(template['reasoning'].format(reasoning=_passage(inputs['reasoning'])))
    if task != 'T5':
        question.append(common['respondent'].format(respondent=inputs['respondent']))
    if task == 'T4' and inputs.get('rules_version'):
        question.append(template['rules'].format(rules_version=inputs['rules_version']))

    if variant == 'B':
        question.append(common['role'])
    elif variant == 'C':
        question.append(common['order'].format(order=template['order']))

    fields = {'gravities': ', '.join(GRAVITIES), 'reason_codes': ', '.join(_REASON_CODES)}
    if task == 'T1':
        fields['decision_date'] = inputs['decision_date']
    elif task == 'T2':
        fields['start_basis'] = _basis_choices(START_BASIS, template)
        fields['end_basis'] = _basis_choices(END_BASIS, template)
    question.append(template['question'].format(**fields))
    question.append(common['output'])
    return Prompt(system=common['system'], cached_prefix=prefix, question='\n\n'.join(question))
