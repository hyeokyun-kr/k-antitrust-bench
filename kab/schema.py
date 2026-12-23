"""Shape of a gold record (the answer fields of one decision). Every extraction step uses this.

Evidence keys name the field they support, e.g. ``"respondents[0].base_rate_pct"``; the value is a
verbatim quote from the decision text (compare after removing all whitespace). A field counts as
filled only when its evidence key is present -- this matters for list fields, where ``[]`` means
"no adjustment" only if ``respondents[i].adj1`` (etc.) is in ``evidence``; otherwise it means unknown.
``final_amount_krw`` comes from the 주문 (the binding order). When a final-fine table row reads
differently, its quote is kept under ``respondents[i].final_amount_krw@table`` as a flag for review.
A list field may also be ``None`` (the LLM step's "unknown", after an unquoted list was dropped).
"""
from dataclasses import asdict, dataclass, field


@dataclass
class Adj:
    reason_text: str            # quote of the sentence giving the reason and the percentage
    reason_code: str = ''       # filled from the codebook; rules leave it ''
    direction: str = ''         # '+' increase (가중·가산) / '-' decrease (감경·감액)
    pct: float = 0.0


@dataclass
class RespondentGold:
    name: str
    articles: list[str] | None = field(default_factory=list)   # normal form '40-1-1'
    start: str | None = None                            # ISO date
    start_basis: str | None = None
    end: str | None = None
    end_basis: str | None = None
    gravity: str | None = None                          # '매우중대' | '중대' | '중대성약함'
    base_rate_pct: float | None = None
    base_fixed_krw: int | None = None                   # fixed base amount (no related sales)
    adj1: list[Adj] | None = field(default_factory=list)
    adj2: list[Adj] | None = field(default_factory=list)
    final_adj: list[Adj] | None = field(default_factory=list)
    final_amount_krw: int | None = None
    related_sales_krw: int | None = None


@dataclass
class GoldRecord:
    decision_no: str
    law_regime: str                                     # 'old19' | 'new40'
    rounding_unit_krw: int | None
    respondents: list[RespondentGold]
    evidence: dict[str, str] = field(default_factory=dict)
    extractor: str = 'rules'                            # 'rules' | 'llm'


def to_json(rec: GoldRecord) -> dict:
    return asdict(rec)


def from_json(d: dict) -> GoldRecord:
    resps = []
    for r in d.get('respondents', []):
        r = dict(r)
        for k in ('adj1', 'adj2', 'final_adj'):
            v = r.get(k, [])
            r[k] = None if v is None else [Adj(**a) for a in v]
        resps.append(RespondentGold(**r))
    return GoldRecord(
        decision_no=d['decision_no'],
        law_regime=d['law_regime'],
        rounding_unit_krw=d.get('rounding_unit_krw'),
        respondents=resps,
        evidence=dict(d.get('evidence', {})),
        extractor=d.get('extractor', 'rules'),
    )
