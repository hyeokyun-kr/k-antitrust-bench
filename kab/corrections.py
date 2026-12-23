"""Corrections layer over the confirmed DB.

``final_auto.jsonl`` stays the pre-correction record. Fixes found later (R43: articles that mix the old
and the current Act) live as rows in ``<folder of final_auto.jsonl>/corrections/*.jsonl`` and are applied
whenever the confirmed DB is loaded (``load_final``), so items, review screens, the report and the DB
CSV all see the same corrected values.

A correction row: ``key``, ``field``, ``action`` ('replace' | 'keep' | 'unknown'), ``old_value``,
``new_value`` (None for 'unknown') and ``quote`` (the quote that settles the new value), plus whatever
the fix records about how it was decided. 'replace' and 'keep' set the value and quote of the field;
'unknown' removes the field. A correction never adds a field that is not in ``final_auto.jsonl``.
"""
import json
import warnings
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Mapping

from .corpus import load_working_copy
from .evidence import quote_in_squashed
from .sections import squash

from .reconcile import (ADJ_FIELDS, FinalField, QueueItem, _Sources, adjustment_quote_status, canonical,
                        normalize_period_basis, parse_value, same_value)

FOLDER = 'corrections'
RESOLVED_FILE = 'overflow_resolved_v1.jsonl'
ACTIONS = ('replace', 'keep', 'unknown')


def corrections_dir(final_path: Path) -> Path:
    return Path(final_path).parent / FOLDER


def load_corrections(folder: Path) -> list[dict]:
    """All correction rows of the *.jsonl files in `folder`, file by file in name order."""
    folder = Path(folder)
    rows = []
    for fp in sorted(folder.glob('*.jsonl')):
        if fp.name == RESOLVED_FILE:
            continue
        rows += [json.loads(l) for l in fp.read_text(encoding='utf-8').splitlines() if l.strip()]
    return rows


def _effective(rows: list[dict]) -> dict[str, dict]:
    out = {}
    for row in rows:
        if row.get('action') not in ACTIONS:
            raise ValueError(f"correction {row.get('key')!r}: unknown action {row.get('action')!r}")
        out[row['key']] = row
    return out


def apply_corrections(final: list[FinalField], rows: list[dict]) -> tuple[list[FinalField], dict]:
    """Compare each effective correction to the original auto value, before applying any layer."""
    act = _effective(rows)
    st = Counter()
    out, unknown = [], set()
    for f in final:
        r = act.pop(f.key, None)
        if r is None:
            out.append(f)
        elif not same_value(f.field, f.value, r.get('old_value'), respondent=f.respondent):
            st['corrections_stale'] += 1
            unknown.add(f.key)
        elif r['action'] == 'unknown':
            st['corrected_removed'] += 1
            unknown.add(f.key)
        else:
            value = parse_value(f.field, r['new_value'], respondent=f.respondent)
            if value is None:
                raise ValueError(f"correction {f.key!r}: unreadable new_value {r['new_value']!r}")
            out.append(replace(f, value=value, quote=r.get('quote') or f.quote))
            st['corrected_replaced' if r['action'] == 'replace' else 'corrected_kept'] += 1
    if st['corrections_stale']:
        warnings.warn(f"{st['corrections_stale']} correction(s) have an old_value mismatch; marked unknown",
                      RuntimeWarning, stacklevel=2)
    keys = ('corrected_replaced', 'corrected_kept', 'corrected_removed', 'corrections_stale')
    return out, {'corrections': len(rows), 'corrections_unmatched': len(act), **{k: st[k] for k in keys},
                 'correction_unknown_keys': sorted(unknown)}


def correction_overflow(final: list[FinalField], rows: list[dict], review_keys: set[str], sources: Mapping[str, str]) -> list[QueueItem]:
    """Rebuild the unresolved correction rows against the current pre-correction DB."""
    auto = {f.key: f for f in final}
    out, squashed = [], {}
    for key, row in _effective(rows).items():
        if key in review_keys:
            continue
        f = auto.get(key)
        no, who, field = key.split('|', 2)
        stale = f is not None and not same_value(field, f.value, row.get('old_value'), respondent=who)
        if not stale and row['action'] != 'unknown':
            continue
        values = [f.value] if stale else [row.get('llm_value'), row.get('verifier_value')]
        if stale:
            quotes = [f.quote]
        elif 'overflow_quotes' in row:
            quotes = row['overflow_quotes']
        else:
            # v1 stored the readers' raw quotes; only restore excerpts present in the source.
            if no not in squashed:
                squashed[no] = squash(sources.get(no, ''))
            quotes = [q for q in row.get('llm_quotes', []) + row.get('verifier_quotes', [])
                      if quote_in_squashed(q, squashed[no])]
        candidates = {}
        for value in values:
            if (signature := canonical(field, value, respondent=who)) is not None:
                candidates.setdefault(signature, parse_value(field, value, respondent=who))
        out.append(QueueItem(no, who, field, list(candidates.values()), list(dict.fromkeys(quotes))))
    return out


def documents_for(final_path: Path) -> list:
    split = Path(final_path).parent.parent / 'splits' / 'v0.json'
    return json.loads(split.read_text(encoding='utf-8')).get('documents', []) if split.is_file() else []


def load_human(final_path: Path) -> list[dict]:
    path = Path(final_path).with_name('human.jsonl')
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()
            if line.strip()] if path.is_file() else []


def _resolved_rows(final_path: Path) -> list[dict]:
    path = corrections_dir(final_path) / RESOLVED_FILE
    if not path.is_file():
        return []
    out = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        out[row['key']] = row
    return list(out.values())


def load_final(final_path: Path, *, documents=None, human_rows=()) -> tuple[list[FinalField], dict]:
    """Merge the four layers, recoding saved automatic adjustments before checking their quotes."""
    from .review import ITEM_ERRORS, latest_reviews, load_rows, representative_key, representatives
    final = load_rows(Path(final_path), FinalField)
    corrected, stats = apply_corrections(final, load_corrections(corrections_dir(final_path)))
    resolved = _resolved_rows(final_path)
    work = Path(final_path).parent.parent / 'work' / 'decisions.jsonl'
    adjustment_decisions = {f.decision_no for f in corrected if f.field in ADJ_FIELDS and f.value}
    adjustment_decisions.update(no for row in resolved if row['value']
                                for no, _, field in [row['key'].split('|', 2)] if field in ADJ_FIELDS)
    sources = _Sources({d.decision_no: d.text for d in load_working_copy(work, only=adjustment_decisions)}
                       if adjustment_decisions and work.is_file() else {})
    for f in corrected:
        sources.add_names(f.decision_no, f.respondent)
    for row in resolved:
        no, who, _ = row['key'].split('|', 2)
        sources.add_names(no, who)
    reps = representatives(documents_for(final_path) if documents is None else documents)
    correction_unknown = {representative_key(key, reps) for key in stats['correction_unknown_keys']}
    merged = []
    stats.update(resolved_correction_unknown=0, resolved_stale=0,
                 adjustment_unknown_auto=[], adjustment_unknown_resolved=[],
                 basis_fallback_auto=0, basis_fallback_resolved=0)
    for f in corrected:
        if f.field in ADJ_FIELDS:
            value = parse_value(f.field, f.value, respondent=f.respondent)
            if adjustment_quote_status(value, f.quote, respondent=f.respondent,
                                       aliases=sources.adjustment_aliases(f.decision_no, f.respondent),
                                       decision_names=sources.names.get(f.decision_no, ())) != 'match':
                stats['adjustment_unknown_auto'].append(f.key)
                continue
            f = replace(f, value=value)
        value = normalize_period_basis(f.field, f.value, f.quote)
        if value != f.value:
            stats['basis_fallback_auto'] += 1
            f = replace(f, value=value)
        merged.append(f)
    stats['auto'] = len(merged)
    confirmed = {representative_key(f.key, reps) for f in merged}
    for row in resolved:
        key = representative_key(row['key'], reps)
        if key in correction_unknown:
            stats['resolved_correction_unknown'] += 1
        elif key in confirmed:
            stats['resolved_stale'] += 1
        else:
            no, who, field = row['key'].split('|', 2)
            value, quote = row['value'], row['codex_quote']
            if field in ADJ_FIELDS:
                value = parse_value(field, value, respondent=who)
                if adjustment_quote_status(value, row.get('llm_quote'), quote, respondent=who,
                                           aliases=sources.adjustment_aliases(no, who),
                                           decision_names=sources.names.get(no, ())) != 'match':
                    stats['adjustment_unknown_resolved'].append(row['key'])
                    continue
            normalized = normalize_period_basis(field, value, row.get('llm_quote'), quote)
            stats['basis_fallback_resolved'] += normalized != value
            merged.append(FinalField(no, who, field, normalized, 'resolved', quote))
    if stats['resolved_stale']:
        warnings.warn(f"{stats['resolved_stale']} overflow resolution(s) overlap an auto-confirmed field; ignored",
                      RuntimeWarning, stacklevel=2)
    reviews = [dict(row, key=representative_key(row['key'], reps))
               for row in [*load_human(final_path), *human_rows]]
    latest = latest_reviews(reviews)
    human, unknown = {}, set()
    stats.update(human_added=0, undetermined=0, audit_removed=0, item_reviews=[])
    for row in latest:
        key, code = row['key'], row['error_code']
        if row['kind'] == 'adjudicate':
            if code == 'underdetermined':
                unknown.add(key)
                stats['undetermined'] += 1
            else:
                no, who, field = key.split('|', 2)
                human[key] = FinalField(no, who, field, row['chosen_value'], 'human', row['quote'])
                stats['human_added'] += 1
        elif code in ITEM_ERRORS:
            stats['item_reviews'].append({'key': key, 'item_id': row.get('item_id') or '', 'code': code})
        elif code == 'extract_error':
            unknown.add(key)
            stats['audit_removed'] += 1
    merged = [f for f in merged if (key := representative_key(f.key, reps)) not in unknown and key not in human]
    stats['resolved'] = sum(f.source == 'resolved' for f in merged)
    return [*merged, *human.values()], stats
