"""Pick target cartel decisions from the KFTC listing."""
import json
from pathlib import Path

EXCLUDED_TITLE_WORDS = ('납부기한', '재산정', '이의신청', '분할납부', '직권취소')
TARGET_ACTIONS = {'과징금', '고발'}


def load_listing(path: Path) -> list[dict]:
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def is_target(row: dict) -> bool:
    return (
        row.get('대표위반유형') == '부당한 공동행위'
        and row.get('의결일', '') >= '2016-01-01'
        and row.get('의결번호', '').startswith('의결')
        and row.get('대표조치유형') in TARGET_ACTIONS
        and not any(w in row.get('사건명', '') for w in EXCLUDED_TITLE_WORDS)
    )


def select_targets(rows: list[dict]) -> list[dict]:
    """Target rows, one per 의결번호; 사건번호 of all rows merged into '사건번호들'."""
    by_no: dict[str, dict] = {}
    for r in rows:
        if not is_target(r):
            continue
        cur = by_no.get(r['의결번호'])
        if cur is None:
            cur = by_no[r['의결번호']] = {**r, '사건번호들': []}
        c = r.get('사건번호')
        if c and c not in cur['사건번호들']:
            cur['사건번호들'].append(c)
    return list(by_no.values())
