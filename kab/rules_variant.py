"""Build paired T5 questions with the real and fictional rule tables."""

import random
from collections import Counter
from dataclasses import replace
from itertools import combinations, product

from .calculator import (
    PenaltySteps, RuleSet, _net, candidate_rulesets, compute_penalty, compute_penalty_with_pre_cap, ruleset_for,
)
from .item_sets import derived_item
from .items import ADJ, SEED, Item
from .schema import Adj

TASKS = ('T5orig', 'T5syn')
_SET_NAMES = ('rules_real', 'rules_fictional')
_FICTIONAL_VALUES = {
    'combine_within_step': ('product',),
    'adj1_limit_pct': (10, 20, 30, 50, 70),
    'adj2_limit_pct': (5, 10, 15, 20, 30, 40),
    'cap_pct_of_sales': (1, 2, 3, 4, 6, 8),
    'cap_fixed_krw': (100_000_000, 300_000_000, 500_000_000, 1_000_000_000, 3_000_000_000),
}
_TABLE_KEYS = (*_FICTIONAL_VALUES, 'rounding_unit_krw')


def rules_table(rs: RuleSet) -> dict:
    return {key: getattr(rs, key) for key in _TABLE_KEYS}


def _biting_values(real: RuleSet, calc: dict, real_final: int) -> dict[str, dict[int | str, int]]:
    _, pre_cap = compute_penalty_with_pre_cap(**calc, rules=real)
    thresholds = {
        'adj1_limit_pct': _net(calc['adj1'], '1차 조정', real.combine_within_step),
        'adj2_limit_pct': abs(_net(calc['adj2'], '2차 조정', real.combine_within_step)),
    }
    sales = calc['related_sales_krw']
    if sales is None:
        thresholds['cap_fixed_krw'] = pre_cap
    elif sales > 0:
        thresholds['cap_pct_of_sales'] = pre_cap * 100 / sales
    eligible = {key: [value for value in _FICTIONAL_VALUES[key] if value < threshold]
                for key, threshold in thresholds.items()}
    if any(len(calc[step]) >= 2 for step in ADJ):
        eligible['combine_within_step'] = _FICTIONAL_VALUES['combine_within_step']

    biting = {}
    for key, values in eligible.items():
        finals = {}
        for value in values:
            final = compute_penalty(**calc, rules=replace(real, **{key: value})).final
            if final != real_final:
                finals[value] = final
        if finals:
            biting[key] = finals
    return biting


def fictional_ruleset(real: RuleSet, rng: random.Random, *, calc: dict, real_final: int) -> RuleSet | str:
    """Choose one or two effective changes, or return the reason to skip the item."""
    candidates = _biting_values(real, calc, real_final)
    if not candidates:
        return 'no_bite'
    fictional = replace(real, version='가상 고시')
    singles = {key: [value for value, final in finals.items() if final > 0]
               for key, finals in candidates.items() if any(final > 0 for final in finals.values())}
    if len(candidates) >= 2 and (not singles or rng.choice((1, 2)) == 2):
        pairs = list(combinations(candidates, 2))
        rng.shuffle(pairs)
        for first, second in pairs:
            values = list(product(candidates[first], candidates[second]))
            rng.shuffle(values)
            for a, b in values:
                rules = replace(fictional, **{first: a, second: b})
                final = compute_penalty(**calc, rules=rules).final
                # Reverting either key leaves the other key's precomputed final.
                if final > 0 and final not in (real_final, candidates[first][a], candidates[second][b]):
                    return rules
    if singles:
        key = rng.choice(list(singles))
        return replace(fictional, **{key: rng.choice(singles[key])})
    return 'zero'


def _answer(steps: PenaltySteps) -> dict:
    return dict(base=steps.base, after_adj1=steps.after_adj1, after_adj2=steps.after_adj2, final=steps.final)


def _real_rules(item: Item, calc: dict) -> RuleSet | None:
    inputs = item.input
    day, end = inputs['decision_date'], item.meta.get('violation_end')
    version, law = inputs['rules_version'], inputs['law_regime']
    unit = inputs['rounding_unit_krw']
    dated = replace(ruleset_for(day, end), rounding_unit_krw=unit)
    if _answer(compute_penalty(**calc, rules=dated)) != item.answer:
        return None
    if (dated.version, dated.law_regime) == (version, law):
        return dated
    if end is None:
        # T5 can name an earlier possible notice and law when the end date is unknown.
        for candidate in candidate_rulesets(day):
            if (candidate.version, candidate.law_regime) == (version, law):
                original = replace(candidate, rounding_unit_krw=unit)
                if _answer(compute_penalty(**calc, rules=original)) == item.answer:
                    return original
    return None


def _fictional_item(item: Item, real: RuleSet, calc: dict, rng: random.Random) -> Item | str:
    real_final = item.answer['final']
    fictional = fictional_ruleset(real, rng, calc=calc, real_final=real_final)
    if isinstance(fictional, str):
        return fictional
    steps = compute_penalty(**calc, rules=fictional)
    table = rules_table(fictional)
    real_table = rules_table(real)
    changed = [key for key in table if table[key] != real_table[key]]
    biting = [key for key in changed
              if compute_penalty(**calc, rules=replace(fictional, **{key: real_table[key]})).final != steps.final]
    inputs = dict(item.input, rules=table, rules_version=fictional.version)
    return derived_item(item, 'rules_fictional', input=inputs, answer=_answer(steps),
                        record={'kind': 'rules_fictional', 'real_final': real_final,
                                'changed': changed, 'biting': biting})


def _calc_and_rules(item: Item) -> tuple[dict | None, RuleSet | None]:
    """(calculator inputs, real rules) of a T5 item; real is None when the item's inputs do not reproduce its answer."""
    inputs = item.input
    try:
        calc = {key: inputs[key] for key in ('related_sales_krw', 'base_rate_pct', 'base_fixed_krw')}
        calc.update({step: [Adj(row.get('text', ''), row.get('code', ''), row['direction'], row['pct'])
                            for row in inputs[step]] for step in ADJ})
        return calc, _real_rules(item, calc)
    except (KeyError, TypeError, ValueError):
        return None, None


def biting_counts(items) -> dict:
    """{'items': the non-long development T5 items whose real rules reproduce their answer, 'keys': {rule key: how
    many of them have a fictional value of that key that changes the final amount}}: the candidates that
    fictional_ruleset chooses from. A key with 0 items is never changed, so rules_fictional does not test it."""
    keys, n = Counter(), 0
    for item in items:
        if item.meta.get('split') != 'dev' or item.task not in TASKS or item.meta.get('long'):
            continue
        calc, real = _calc_and_rules(item)
        if real is None:
            continue
        n += 1
        keys.update(list(_biting_values(real, calc, item.answer['final'])))
    return {'items': n, 'keys': {key: keys[key] for key in _FICTIONAL_VALUES}}


def build_rules_sets(items: list[Item], seed: int = SEED) -> dict[str, tuple[list[Item], dict]]:
    """Build both tables from non-long development T5 items and count skips per set."""
    built = {name: [] for name in _SET_NAMES}
    skipped = {name: Counter() for name in _SET_NAMES}
    original = dict.fromkeys(TASKS, 0)
    for item in items:
        if item.meta.get('split') != 'dev':
            raise ValueError('개발 세트 문항만 바꿀 수 있습니다.')
        if item.task not in TASKS or item.meta.get('long'):
            continue
        original[item.task] += 1
        inputs = item.input
        calc, real = _calc_and_rules(item)
        if real is None:
            for reasons in skipped.values():
                reasons['rules_mismatch'] += 1
            continue
        built['rules_real'].append(derived_item(item, 'rules_real',
                                               input=dict(inputs, rules=rules_table(real)),
                                               answer=dict(item.answer), record={'kind': 'rules_real'}))
        variant = _fictional_item(item, real, calc, random.Random(f'{seed}|rules_fictional|{item.item_id}'))
        if isinstance(variant, str):
            skipped['rules_fictional'][variant] += 1
        else:
            built['rules_fictional'].append(variant)

    out = {}
    for name, members in built.items():
        made = Counter(item.task for item in members)
        stats = dict(original=original.copy(), made={task: made[task] for task in TASKS}, skipped=dict(skipped[name]))
        if name == 'rules_fictional':
            biting = Counter(key for item in members for key in item.meta['perturb']['biting'])
            stats['biting'] = {key: biting[key] for key in _FICTIONAL_VALUES}
        out[name] = members, stats
    return out
