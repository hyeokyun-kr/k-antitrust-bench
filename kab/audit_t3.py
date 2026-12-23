"""T3 gold against the joint-conduct percentage tables of the 고시 (부당한 공동행위 부과기준율).

- ``off_table``: items whose gold rate is outside the gold grade's rows in the table in force on the
  decision date (the old check, kept for the reports' † mark).
- ``applied_versions`` and ``band_for``: the 고시 version(s) a decision applied to a
  respondent and the rate band of the gold grade in them, for the T3 in-band score. The versions come
  from the evidence only, never from the gold grade: a decision whose version was read from its text is
  listed in data/rules/고시_적용판_지정.json (respondent row, else decision row), which wins; else a
  confirmed violation end follows the 부칙 like T5 (items._rules, ruleset_for with violation_end); else
  every candidate version (candidate_rulesets). Versions the evidence leaves open are all kept: the band
  is the overlap of their bands, and an empty overlap (or one without the gold rate) means no band
  (the grader then needs the exact rate).
"""

import json
import re
from dataclasses import dataclass
from decimal import Decimal
from functools import cache

from . import calculator, paths, refs

TASKS = ('T3L1', 'T3L2')
GRADES = ('매우중대', '중대', '중대성약함')
LISTED_PATH = paths.DATA / 'rules' / '고시_적용판_지정.json'
_LABELS = {
    '매우 중대한 위반행위': '매우중대',
    '중대한 위반행위': '중대',
    '중대성이 약한 위반행위': '중대성약함',
}
_RANGE = re.compile(r'([0-9.]+)% 이상 ([0-9.]+)% (이하|미만)')


def parse_table(text):
    bands = {}
    for line in text.splitlines():
        cells = [cell.strip() for cell in line.split('|')]
        if len(cells) == 3 and cells[0] in _LABELS and (match := _RANGE.fullmatch(cells[2])):
            low, high, endpoint = match.groups()
            bands.setdefault(_LABELS[cells[0]], []).append((Decimal(low), Decimal(high), endpoint == '이하'))
    if bands.keys() != set(_LABELS.values()):
        raise ValueError('고시의 부당한 공동행위 부과기준율표를 읽을 수 없습니다.')
    return bands


@cache
def _table(effective_from):
    filename = refs._index()['notice_tables'][effective_from]['file']
    return parse_table(refs._read_text(filename))


def off_table(items):
    """Yield each out-of-range T3 item with the effective date of its comparison table."""
    for item in items:
        if item.task not in TASKS or item.meta.get('split') not in ('dev', 'test'):
            continue
        day = item.decision_date
        effective = calculator.ruleset_for(day).effective_from
        gravity = item.answer['gravity']
        rate = Decimal(str(item.answer['base_rate_pct']))
        bands = _table(effective).get(gravity, ())
        if not any(low <= rate and (rate < high or closed and rate == high) for low, high, closed in bands):
            yield item, effective


# ---------------------------------------------------------------- applied version and gold band

@dataclass(frozen=True)
class Band:
    """A grade's rate range: low inclusive ('이상'), high inclusive only for the top row ('이하')."""
    low: Decimal
    high: Decimal
    high_inclusive: bool

    def contains(self, rate) -> bool:
        if rate is None or isinstance(rate, bool):
            return False
        r = Decimal(str(rate))
        return self.low <= r and (r < self.high or (self.high_inclusive and r == self.high))


_EFFECTIVE = {v.version: v.effective_from for v in calculator.VERSIONS}


def _ordered(versions) -> tuple[str, ...]:
    return tuple(sorted(set(versions), key=lambda v: _EFFECTIVE[v]))


@cache
def grade_bands(version: str) -> dict[str, Band]:
    """{grade: Band} of a 고시 version: the score rows of one grade joined (they must touch)."""
    out = {}
    for grade, rows in _table(_EFFECTIVE[version]).items():
        rows = sorted(rows)
        if any(a[1] != b[0] for a, b in zip(rows, rows[1:])):
            raise ValueError(f'{version} {grade} 구간이 이어지지 않습니다: {rows}')
        out[grade] = Band(rows[0][0], rows[-1][1], rows[-1][2])
    return out


@cache
def load_listed(path=None) -> dict[tuple[str, str], tuple[str, ...]]:
    """{(decision_no, respondent or ''): versions} from the list of versions read in the decisions."""
    path = LISTED_PATH if path is None else path
    if not path.is_file():
        return {}
    out = {}
    for row in json.loads(path.read_text(encoding='utf-8'))['entries']:
        versions = tuple(row['versions'])
        if not versions or any(v not in _EFFECTIVE for v in versions):
            raise ValueError(f"판 지정 목록의 고시 번호를 알 수 없습니다: {row['decision_no']} {versions}")
        key = (row['decision_no'], row.get('respondent') or '')
        if key in out:
            raise ValueError(f'판 지정 목록에 같은 항목이 두 번 있습니다: {key}')
        out[key] = _ordered(versions)
    return out


def applied_versions(decision_no: str, respondent: str, decision_date: str, violation_end: str | None = None,
                     *, listed=None) -> tuple[tuple[str, ...], str]:
    """(versions oldest first, basis). basis: 'listed' (data/rules/고시_적용판_지정.json, respondent row
    before the decision row), 'violation_end' (the 부칙 with the confirmed end, one version),
    'decision_date' (every version the 부칙 could pick for some end), 'no_rules' (before the first one)."""
    listed = load_listed() if listed is None else listed
    for key in ((decision_no, respondent), (decision_no, '')):
        if key in listed:
            return _ordered(listed[key]), 'listed'
    try:
        if violation_end:
            return (calculator.ruleset_for(decision_date, violation_end=violation_end).version,), 'violation_end'
        return _ordered(r.version for r in calculator.candidate_rulesets(decision_date)), 'decision_date'
    except ValueError:
        return (), 'no_rules'


def band_for(gravity: str, rate, versions) -> tuple[Band, tuple[str, ...], bool] | None:
    """(band, versions, ambiguous) of a grade: the overlap of that grade's bands in every given version
    (ambiguous when the bands differ). None when there is no version, or the overlap is empty or does not
    hold the rate. No version is dropped for disagreeing with the gold grade: the versions are what the
    evidence gives (applied_versions), and a grade must hold the rate under all of them."""
    versions = _ordered(versions)
    if not versions:
        return None
    bands = [grade_bands(v)[gravity] for v in versions]
    low = max(b.low for b in bands)
    high, inclusive = min((b.high, b.high_inclusive) for b in bands)
    band = Band(low, high, inclusive)
    if not band.contains(rate):
        return None
    return band, versions, len(set(bands)) > 1


def grade_of_rate(rate, versions) -> dict[str, str | None]:
    """{version: the grade whose band holds the rate in that version, or None}."""
    return {v: next((g for g, band in grade_bands(v).items() if band.contains(rate)), None)
            for v in _ordered(versions)}


def in_any_band(rate) -> bool:
    """True when some grade band of some 고시 version holds the rate (any version, not only the applied ones)."""
    return any(band.contains(rate) for version in _EFFECTIVE for band in grade_bands(version).values())
