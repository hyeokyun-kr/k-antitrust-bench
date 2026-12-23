"""Local statutes and penalty criteria for open-book evaluation."""
import json
import re
from datetime import date
from functools import cache

from . import calculator, paths
from .items import Item

_RULES_DIR = paths.DATA / 'rules'
_MAX_CHARS = 40_000
_NOTICE_SECTIONS = re.compile(r'^(?:III|Ⅲ)\..*?^(?:IV|Ⅳ)\..*?(?=^(?:V|Ⅴ)\.)', re.M | re.S)


@cache
def _read_text(filename: str) -> str:
    return (_RULES_DIR / filename).read_text(encoding='utf-8').strip()


@cache
def _index() -> dict:
    return json.loads(_read_text('법조문_판목록.json'))


def _validate_date(day: str) -> None:
    if not isinstance(day, str) or date.fromisoformat(day).isoformat() != day:
        raise ValueError(f'date must be YYYY-MM-DD: {day!r}')


def _version_on(kind: str, day: str) -> dict:
    index = _index()
    if not index['covered_from'] <= day <= index['covered_through']:
        raise ValueError(f'법조문을 모은 기간을 벗어납니다: {day}')
    # Newest first. The first entry on the same day is the center's consolidated view.
    return next(row for row in index[kind] if row['effective_from'] <= day)


def law_version_for(decision_date: str) -> str:
    """Return the law number in force on the supplied date, e.g. '제17799호'."""
    _validate_date(decision_date)
    return _version_on('law', decision_date)['version']


def _articles(title: str, version: dict) -> str:
    heading = f"{title} {version['version']} (시행 {version['effective_from']})"
    return '\n\n'.join([heading, *(_read_text(article['file']) for article in version['articles'])])


@cache
def _notice(effective_from: str) -> str:
    source = _read_text(f'{effective_from}_과징금고시.txt')
    sections = _NOTICE_SECTIONS.search(source)
    if sections is None:
        raise ValueError(f'과징금 고시의 Ⅲ, Ⅳ를 찾을 수 없습니다: {effective_from}')
    heading = '\n'.join(source.splitlines()[:2])
    tables = _read_text(_index()['notice_tables'][effective_from]['file'])
    return '\n\n'.join((heading, sections.group().strip(), tables))


def refs_for(item: Item) -> str:
    """Supply law, decree and notice excerpts using only the item's public date."""
    day = item.input['decision_date']
    _validate_date(day)
    first_notice = calculator.VERSIONS[0].effective_from
    if day < first_notice:
        raise ValueError(f'열린책 참고 자료는 의결일이 {first_notice} 이후인 경우에 제공됩니다: {day}')
    law = _version_on('law', day)
    decree = _version_on('decree', day)
    # The input has no violation end date for choosing a notice under its transition clauses.
    rules = calculator.ruleset_for(day)
    parts = (
        _articles('독점규제 및 공정거래에 관한 법률', law),
        _articles('독점규제 및 공정거래에 관한 법률 시행령', decree),
        _notice(rules.effective_from),
    )
    reference = '\n\n'.join(parts)
    if len(reference) > _MAX_CHARS:
        raise ValueError(f'열린책 참고 자료가 {_MAX_CHARS:,}자 한도를 넘습니다: {day} ({len(reference):,}자)')
    return reference
