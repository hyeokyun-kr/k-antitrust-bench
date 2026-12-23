"""Working copy of the target decisions (avoids reading the slow USB source repeatedly)."""
import json
import re
import unicodedata
from dataclasses import dataclass, asdict
from pathlib import Path

ORDER_RE = re.compile(r'과징금을(국고에)?납부')  # matched on whitespace-stripped text (words break across lines)


@dataclass
class Decision:
    decision_no: str
    date: str
    title: str
    case_nos: list[str]
    text: str


def has_fine_order(text: str) -> bool:
    return bool(ORDER_RE.search(''.join(text.split())))


def find_text_path(decision_no: str, year: str, root: Path) -> Path | None:
    folder = Path(root) / year
    if not folder.is_dir():
        return None
    key = f'{decision_no}_'
    for p in sorted(folder.iterdir()):
        if key in unicodedata.normalize('NFC', p.name):
            return p
    return None


def build_working_copy(rows: list[dict], out: Path, root: Path | None = None) -> int:
    from . import paths
    root = root or paths.source_root() / '05_의결서텍스트'
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    skipped = []
    with open(out, 'w', encoding='utf-8') as fo:
        for r in rows:
            no, date = r['의결번호'], r['의결일']
            p = find_text_path(no, date[:4], root)
            if p is None:
                skipped.append({'decision_no': no, 'reason': 'no_text'})
                continue
            text = unicodedata.normalize('NFC', p.read_text(encoding='utf-8'))
            if not has_fine_order(text):
                skipped.append({'decision_no': no, 'reason': 'no_fine_order'})
                continue
            d = Decision(no, date, r['사건명'], r.get('사건번호들') or [r['사건번호']], text)
            fo.write(json.dumps(asdict(d), ensure_ascii=False) + '\n')
            n += 1
    with open(out.parent / 'skipped.jsonl', 'w', encoding='utf-8') as fs:
        for s in skipped:
            fs.write(json.dumps(s, ensure_ascii=False) + '\n')
    return n


_DECISION_NO_FIRST = re.compile(r'^\s*\{\s*"decision_no"\s*:\s*("[^"\\]*(?:\\.[^"\\]*)*")')


def load_working_copy(path: Path, only: set[str] | None = None) -> list[Decision]:
    with open(path, encoding='utf-8') as f:
        out = []
        for line in f:
            if not line.strip():
                continue
            if only is not None and (m := _DECISION_NO_FIRST.match(line)) and json.loads(m[1]) not in only:
                continue
            row = json.loads(line)
            if only is None or row['decision_no'] in only:
                out.append(Decision(**row))
        return out
