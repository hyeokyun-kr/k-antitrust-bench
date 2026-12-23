"""Penalty (과징금) calculator for cartel cases, following the 「과징금부과 세부기준 등에 관한 고시」.

Steps (고시 IV.): 산정기준 (base) -> 1차 조정 -> 2차 조정 -> 부과과징금 결정 -> statutory cap and the
cut below the rounding unit. The rules, with clause quotes per version, are in docs/계산규칙.md.

- Within a step the percentages are summed (signed: '+' adds, '-' subtracts) and the sum is applied
  once to that step's starting amount: the 산정기준 for 1차, the 1차 result for 2차, the 2차 result
  for 부과과징금 (고시 IV.2. / IV.3.가. / IV.4.가.). A fictional RuleSet may multiply the signed
  factors in each step and apply the step limit to their net change.
- Limits: 1차 increase at most 100% of the 산정기준 (from 제2017-21호); 2차 change at most ±50% of the
  1차 result (all versions); a step result never goes below 0.
- Amounts are exact: percentages are read as decimals (Fraction(str(pct))) and the chain of steps
  carries exact values, because the 고시 sets no rounding before IV.4.바. The statutory cap is applied
  to the 부과과징금 and only then is the amount cut below ``rounding_unit_krw`` (IV.4.마. then 바.).
  The step values in PenaltySteps are those exact values cut to whole won (원 미만 버림), as the
  decisions' tables show them.

Pure and deterministic: no I/O.

Hard limit (R28, kept for v0): the calculator takes one base (related sales x base rate, or a fixed
amount) and cannot represent the base cut of 입찰담합 respondents that were 들러리, 탈락자 or
공동수급체 members (고시 Ⅳ.1.다.(1)(마) 2); 2021년 고시 Ⅳ.1.라.1)다)). There the decision cuts the
산정기준 (e.g. by half) and the gold related sales is the full contract amount, so (sales, rate) alone
does not give the decision's base. Also not modelled: amounts summed over several bids or cartels
(each with its own 감경 and rounding), the 사업자단체 cap (5억 / 10억), and leniency (고시 Ⅳ.5.).
86 of the 266 reproduction candidates were left out for this reason, 80 of them bid-rigging cuts.
`bid_cut_cues` finds passages that mention such a cut so that callers (the item builder) can skip those
respondents instead of scoring them against this calculator. Details: docs/계산규칙.md, section 6.
"""
import math
import re
from dataclasses import dataclass
from datetime import date, timedelta
from fractions import Fraction

from .schema import Adj
from .sections import squash

NEW_LAW_FROM = '2021-12-30'          # 법률 제17799호 (전부개정) 시행일: 제22조 -> 제43조


@dataclass(frozen=True)
class RuleSet:
    version: str                     # 고시 번호, e.g. '제2017-21호'
    effective_from: str              # 시행일 'YYYY-MM-DD'
    combine_within_step: str         # 'sum': add signed percentages; 'product': multiply adjustment factors
    rounding_unit_krw: int           # 부과과징금: cut below this unit (고시 IV.4.바.)
    cap_pct_of_sales: float          # statutory cap, percent of related sales (old 제22조 10 / 제43조 20)
    cap_fixed_krw: int = 2_000_000_000          # cap when there are no sales (20억 / 40억)
    law_regime: str = 'old19'                   # 'old19' (옛 법 제19조·제22조) | 'new40' (제40조·제43조)
    adj1_limit_pct: float | None = None         # 1차 조정 total increase limit (None = no stated limit)
    adj2_limit_pct: float = 50.0                # 2차 조정 net change limit (± this many percent)


@dataclass(frozen=True)
class _Version:
    version: str
    effective_from: str
    ended_before_uses_previous: bool   # 부칙: a violation ended before this version -> earlier version
    adj1_limit_pct: float | None


# 고시 versions 2015-2026 (law.go.kr 행정규칙 연혁; texts and sha256 in data/rules/고시_판목록.json).
VERSIONS: tuple[_Version, ...] = (
    _Version('제2015-14호', '2015-10-07', False, None),    # 부칙 ②: 소급 적용(불리하면 예외)
    _Version('제2016-22호', '2016-12-30', False, None),    # 부칙 ③: 시행 후 심의되는 모든 사건
    _Version('제2017-21호', '2017-11-30', False, 100.0),   # 부칙 ③: 시행 후 심의되는 모든 사건
    _Version('제2021-50호', '2021-12-30', True, 100.0),    # 부칙 제2조: 시행 전 종료 -> 종전 규정
    _Version('제2024-21호', '2024-08-28', True, 100.0),    # 경과 규정 없음 -> 행정기본법 제14조③ 행위시
    _Version('제2026-3호', '2026-04-30', True, 100.0),     # 부칙 제2조: 시행 전 종료 -> 종전 규정
)
ROUNDING_UNIT_KRW = 1_000_000        # 고시 IV.4.바. "1백만원 단위 미만의 금액은 버리는 것을 원칙으로"


def _law(day: str) -> tuple[str, float, int]:
    """(regime, cap % of related sales, cap without sales) of the law that governs a violation ended
    on `day` (법률 제17799호 부칙 제10조: earlier acts keep the old 제22조)."""
    return ('new40', 20.0, 4_000_000_000) if day >= NEW_LAW_FROM else ('old19', 10.0, 2_000_000_000)


def ruleset_for(decision_date: str, violation_end: str | None = None) -> RuleSet:
    """Rules of the 고시 in force on `decision_date` ('YYYY-MM-DD').

    With `violation_end` the transition clauses (부칙) are followed as the decisions do: 제2021-50호,
    제2024-21호 and 제2026-3호 hand a violation that ended before them to the previous version, and the
    statutory cap is the one of the law in force when the violation ended. Without it, the version
    and the law in force on the decision date are used."""
    for d in (decision_date, violation_end):
        if d is not None and (not isinstance(d, str) or date.fromisoformat(d).isoformat() != d):
            raise ValueError(f'date must be YYYY-MM-DD: {d!r}')
    i = max((k for k, v in enumerate(VERSIONS) if v.effective_from <= decision_date), default=None)
    if i is None:
        raise ValueError(f'no 고시 version before {VERSIONS[0].effective_from}: {decision_date}')
    if violation_end is not None:
        while i > 0 and VERSIONS[i].ended_before_uses_previous and violation_end < VERSIONS[i].effective_from:
            i -= 1
    v = VERSIONS[i]
    regime, cap_pct, cap_fixed = _law(violation_end or decision_date)
    return RuleSet(v.version, v.effective_from, 'sum', ROUNDING_UNIT_KRW, cap_pct, cap_fixed, regime,
                   v.adj1_limit_pct, 50.0)


def candidate_rulesets(decision_date: str) -> list[RuleSet]:
    """Every RuleSet that ``ruleset_for(decision_date, violation_end=e)`` gives for some end date
    e <= decision_date: the decision-date one first (== ruleset_for(decision_date)), then the older
    versions the 부칙 hand a violation back to, each with the law (cap) of the end dates that pick it.
    For an unknown end date: a result that is the same under all of them does not depend on the end.
    ruleset_for only changes at the versions' effective dates and at NEW_LAW_FROM, so those days and
    the days before them cover every case."""
    first = ruleset_for(decision_date)
    ends = {decision_date, '1900-01-01'}
    for day in [v.effective_from for v in VERSIONS] + [NEW_LAW_FROM]:
        if day <= decision_date:
            ends |= {day, (date.fromisoformat(day) - timedelta(days=1)).isoformat()}
    out = [first]
    for e in sorted(ends, reverse=True):
        r = ruleset_for(decision_date, violation_end=e)
        if r not in out:
            out.append(r)
    return out


@dataclass(frozen=True)
class PenaltySteps:
    base: int                # 산정기준
    after_adj1: int          # 1차 조정된 산정기준
    after_adj2: int          # 2차 조정된 산정기준
    after_final_adj: int     # 부과과징금 단계 조정 뒤 (cap and rounding not yet applied)
    final: int               # 부과과징금: min(after_final_adj, statutory cap), cut below the rounding unit


def _pct(x) -> Fraction:
    """A percentage as an exact fraction (4.35 -> 87/20, not the float 4.3499999...)."""
    if x is None or isinstance(x, bool):
        raise ValueError(f'percentage missing: {x!r}')
    return Fraction(str(x))


def _net(adjs: list[Adj], step: str, combine: str) -> Fraction:
    """The signed net percentage before the step limit."""
    total = Fraction(0)
    factor = Fraction(1)
    for a in adjs or []:
        if a.direction not in ('+', '-'):
            raise ValueError(f'{step}: direction must be "+" or "-", got {a.direction!r} ({a.reason_text!r})')
        p = _pct(a.pct)
        if p < 0:
            raise ValueError(f'{step}: negative percentage {a.pct!r}; give the sign in direction')
        signed = p if a.direction == '+' else -p
        if combine == 'product':
            factor *= (100 + signed) / 100
        else:
            total += signed
    return (factor - 1) * 100 if combine == 'product' else total


def _apply(amount: Fraction, pct: Fraction) -> Fraction:
    """amount × (100 + pct)/100, exact, never below 0."""
    return max(Fraction(0), amount * (100 + pct) / 100)


def compute_penalty(related_sales_krw: int | None, base_rate_pct: float | None, base_fixed_krw: int | None,
                    adj1: list[Adj], adj2: list[Adj], final_adj: list[Adj], rules: RuleSet) -> PenaltySteps:
    """The penalty step by step. Give either a fixed base amount (정액: `base_fixed_krw`, no sales) or
    related sales with a base rate (정률: `related_sales_krw` × `base_rate_pct` %), never both."""
    steps, _ = compute_penalty_with_pre_cap(related_sales_krw, base_rate_pct, base_fixed_krw,
                                           adj1, adj2, final_adj, rules)
    return steps


def compute_penalty_with_pre_cap(
    related_sales_krw: int | None, base_rate_pct: float | None, base_fixed_krw: int | None,
    adj1: list[Adj], adj2: list[Adj], final_adj: list[Adj], rules: RuleSet,
) -> tuple[PenaltySteps, Fraction]:
    """Also return the exact amount before the cap, before flooring to whole won."""
    combine = rules.combine_within_step
    if combine not in ('sum', 'product'):
        raise ValueError(f'unsupported combine_within_step {combine!r}')
    unit = int(rules.rounding_unit_krw)
    if unit <= 0:
        raise ValueError(f'rounding_unit_krw must be positive: {rules.rounding_unit_krw!r}')
    if base_fixed_krw is not None:
        if related_sales_krw is not None or base_rate_pct is not None:
            raise ValueError('give either base_fixed_krw or related_sales_krw with base_rate_pct, not both')
        base, cap = Fraction(int(base_fixed_krw)), Fraction(rules.cap_fixed_krw)
    elif related_sales_krw is not None and base_rate_pct is not None:
        sales = int(related_sales_krw)
        base = sales * _pct(base_rate_pct) / 100
        cap = sales * _pct(rules.cap_pct_of_sales) / 100
    else:
        raise ValueError('no base: need base_fixed_krw, or related_sales_krw and base_rate_pct')
    if base < 0:
        raise ValueError(f'negative base {base}')

    net1 = _net(adj1, '1차 조정', combine)
    if rules.adj1_limit_pct is not None:
        net1 = min(net1, _pct(rules.adj1_limit_pct))
    after1 = _apply(base, net1)

    lim2 = _pct(rules.adj2_limit_pct)
    after2 = _apply(after1, max(-lim2, min(lim2, _net(adj2, '2차 조정', combine))))

    after3 = _apply(after2, _net(final_adj, '부과과징금 조정', combine))
    final = math.floor(min(after3, cap)) // unit * unit
    return PenaltySteps(*(math.floor(x) for x in (base, after1, after2, after3)), final), after3


# Cue phrases of a bid-rigging base cut. They are searched in the whitespace-squashed text, so the
# patterns hold no spaces. 고시 clause Ⅳ.1.다.(1)(마) is written as 'Ⅳ.1.다.(1)(마)', 'Ⅳ.1.다.(1).(마).2).',
# 'IV.1.다.(1)(마)1)' ... (roman numeral Ⅳ or letters IV; dots optional); the 2021년 고시 numbers it Ⅳ.1.라.1)다).
_CLAUSE_MA = r'[ⅣIV]\.?1\.?다\.?\(1\)\.?\(마\)'
_CLAUSE_RA = r'[ⅣIV]\.?1\.?라\.?1\)\.?다\)'
_BID_CUT_CUES = (
    ('들러리', r'들러리'),
    ('탈락자', r'탈락자'),
    ('탈락 사업자', r'탈락사업자'),
    ('공동수급', r'공동수급'),
    ('감액 적용', r'감액적용'),
    ('Ⅳ.1.다.(1)(마)', _CLAUSE_MA),
    ('Ⅳ.1.라.1)다)', _CLAUSE_RA),
)


def bid_cut_cues(text: str) -> list[str]:
    """Cue phrases in `text` that point to a bid-rigging base cut (들러리, 탈락자, 공동수급체, 고시
    Ⅳ.1.다.(1)(마) ...), in a fixed order and without repeats. Whitespace is squashed first. Empty list
    when none is found. The cues are broad on purpose: a hit means 'this respondent may carry a cut base,
    do not score it against compute_penalty', not 'the base was cut'.

    Scope: raw substring matching. Apply it only to the respondent's own penalty passage (the table row
    or the 산정 paragraph that names that respondent), never to the whole decision: on whole texts it
    flags 405 of 475 decisions, because 들러리 and the clause number also occur in narrative and in
    other respondents' paragraphs."""
    sq = squash(text or '')
    return [name for name, pat in _BID_CUT_CUES if re.search(pat, sq)]
