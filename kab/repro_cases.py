"""Reproduction cases for the penalty calculator (rulings R5, R23).

A candidate is a respondent whose related sales, base rate and final amount the rule and LLM gold
records agree on, both sides quoting the sales and the final amount in the decision text. Its
adjustment lists come from the records when they agree for the calculation (same multiset of
(direction, pct)); any other list must have been read from the source and written to the manual file
(MANUAL_PATH), else the candidate stays out ('not read'). The manual file also holds the exclusions:
a case whose mismatch the decision explains (reason in docs/계산규칙.md) keeps its row with
``excluded`` set, so the rate before exclusions can still be counted.

Both files hold real final amounts (likely test answers) and are git-ignored (R23).
"""
import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Iterable, Mapping

from . import paths
from .evidence import quote_in_squashed
from .reconcile import compare
from .schema import Adj, GoldRecord
from .sections import squash

CASES_PATH = paths.DATA / 'rules' / '재현사례.jsonl'
MANUAL_PATH = paths.DATA / 'rules' / '재현사례_원문확인.json'
ADJ = ('adj1', 'adj2', 'final_adj')
NEEDED = ('related_sales_krw', 'base_rate_pct', 'final_amount_krw')
QUOTED = ('related_sales_krw', 'final_amount_krw')


@dataclass
class DisclosedCase:
    key: str                        # '<decision_no>|<respondent>'
    decision_no: str
    respondent: str
    date: str                       # decision date 'YYYY-MM-DD'
    inputs: dict                    # compute_penalty keyword arguments (adjustments as Adj)
    final_amount_krw: int
    rounding_unit_krw: int | None   # unit the decision states (both records agree), None if unknown
    law_regime: str | None
    source: dict                    # field -> 'agree' (records agree) | 'read' (read from the decision)
    quotes: dict = field(default_factory=dict)
    excluded: str = ''              # reason the case is left out of the reproduction test
    violation_end: str | None = None  # 위반행위 종료일 (LLM record, ISO date); picks the 고시 version by 부칙


def _iso(day) -> str | None:
    """`day` if it is a full ISO date, else None (partial dates cannot pick a version)."""
    try:
        return day if isinstance(day, str) and date.fromisoformat(day).isoformat() == day else None
    except ValueError:
        return None


def _adjs(raw) -> list[Adj]:
    return [a if isinstance(a, Adj) else Adj(a.get('reason_text', ''), a.get('reason_code', ''),
                                             a['direction'], float(a['pct'])) for a in raw]


def _calc_key(v) -> tuple | None:
    """Adjustment list as the calculator sees it: a multiset of (direction, pct)."""
    if v is None:
        return None
    return tuple(sorted((a['direction'], round(float(a['pct']), 6)) for a in v))


def _row(c: DisclosedCase) -> dict:
    d = asdict(c)
    d['inputs'] = {k: ([asdict(a) for a in v] if k in ADJ else v) for k, v in c.inputs.items()}
    return d


def load_disclosed_cases(path: Path = CASES_PATH, include_excluded: bool = False) -> list[DisclosedCase]:
    out = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            d['inputs'] = {k: (_adjs(v) if k in ADJ else v) for k, v in d['inputs'].items()}
            c = DisclosedCase(**d)
            if include_excluded or not c.excluded:
                out.append(c)
    return out


def write_cases(cases: Iterable[DisclosedCase], path: Path = CASES_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        for c in cases:
            f.write(json.dumps(_row(c), ensure_ascii=False) + '\n')


def load_manual(path: Path = MANUAL_PATH) -> dict:
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}


def build_disclosed_cases(pairs: Iterable[tuple[GoldRecord, GoldRecord]], texts: Mapping[str, str],
                          dates: Mapping[str, str], manual: Mapping[str, dict]) -> tuple[list[DisclosedCase], Counter]:
    """Cases from (rule, llm) record pairs; `texts` decision_no -> full text, `dates` -> decision date,
    `manual` key -> {adj field: list read from the source, 'excluded': reason}. Returns the cases and
    counts of candidates left out before the case file ('quote_not_in_source', 'not_read')."""
    cases, left = [], Counter()
    for rule, llm in pairs:
        no = rule.decision_no
        sq = squash(texts[no])
        statuses = compare(rule, llm)
        by: dict[str, dict] = {}
        for s in statuses:
            if s.respondent:
                by.setdefault(s.respondent, {})[s.field] = s
        u = next(s for s in statuses if not s.respondent and s.field == 'rounding_unit_krw')
        unit = u.rule_value if u.status == 'agree' else None
        llm_end = {r.name: r.end for r in llm.respondents}
        for who, fs in by.items():
            if not all(fs[k].status == 'agree' for k in NEEDED):
                continue
            if not all(quote_in_squashed(fs[k].rule_quote, sq) and quote_in_squashed(fs[k].llm_quote, sq)
                       for k in QUOTED):
                left['quote_not_in_source'] += 1
                continue
            key = f'{no}|{who}'
            m = manual.get(key, {})
            inputs = {'related_sales_krw': fs['related_sales_krw'].rule_value,
                      'base_rate_pct': fs['base_rate_pct'].rule_value, 'base_fixed_krw': None}
            source = {}
            for k in ADJ:
                s = fs[k]
                if k in m:
                    inputs[k], source[k] = _adjs(m[k]), 'read'
                elif s.rule_value is not None and _calc_key(s.rule_value) == _calc_key(s.llm_value):
                    inputs[k], source[k] = _adjs(s.llm_value), 'agree'
            if len(source) < len(ADJ):
                left['not_read'] += 1
                continue
            cases.append(DisclosedCase(
                key, no, who, dates[no], inputs, fs['final_amount_krw'].rule_value, unit,
                llm.law_regime or rule.law_regime, source,
                {k: [fs[k].rule_quote, fs[k].llm_quote] for k in QUOTED}, m.get('excluded', ''),
                _iso(llm_end.get(who))))
    return cases, left
