"""Dispatch evaluation prompts and scoring by task."""

from . import eval_prompts, grader, probes
from .items import TASKS, Item
from .probes import PROBE_TASKS
from .providers import Prompt


def prompt(item: Item, variant: str, mode: str, refs: str | None = None, *, templates=None) -> Prompt:
    if item.task in TASKS:
        return eval_prompts.build_prompt(item, variant, mode, refs, templates=templates)
    if item.task in PROBE_TASKS:
        return probes.build_prompt(item, variant)
    raise ValueError('알 수 없는 평가 과제입니다.')


def score(item: Item, raw: str) -> grader.Score:
    if item.task in TASKS:
        return grader.score(item, raw)
    if item.task in PROBE_TASKS:
        return probes.score(item, raw)
    raise ValueError('알 수 없는 평가 과제입니다.')
