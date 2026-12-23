"""Read whole Korean currency tokens without losing their units or decimal precision."""
import re
from decimal import Decimal

INTEGER = r'(?:\d{1,3}(?:,[ \t\n]*\d{3})+|\d+)'
NUMBER = rf'{INTEGER}(?:\.\d+)?'
PERCENTAGE = re.compile(
    rf'(?:(?<!\d)(?:100|백)\s*분\s*의\s*({NUMBER})|'
    rf'(?<![\d.])(?<!\d,)({NUMBER})\s*(?:[%％]|퍼센트))(?![\d.]\d|\d|,\d)'
)


def percentage_value(match: re.Match) -> Decimal:
    return Decimal(re.sub(r'\s+|,', '', match[1] or match[2]))


_MULTIPLIERS = {'천조': 10**15, '백조': 10**14, '십조': 10**13, '조': 10**12,
                '천억': 10**11, '백억': 10**10, '십억': 10**9, '억': 10**8, '천만': 10**7, '백만': 10**6,
                '십만': 10**5, '만': 10**4, '천': 1000, '백': 100, '십': 10}
_UNIT = '|'.join(r'\s*'.join(unit) for unit in _MULTIPLIERS)
_COMPACT_UNIT = '|'.join(_MULTIPLIERS)
_COMPONENT = re.compile(rf'(?P<number>{NUMBER})?\s*(?P<unit>{_COMPACT_UNIT})')
_SCALED = rf'{NUMBER}\s*(?:{_UNIT})(?:(?:\s*{NUMBER}\s*(?:{_UNIT})))*(?:\s*{NUMBER}(?=\s*원))?'
_MONEY = re.compile(rf'(?<![\d.+-])(?<!\d,)(?:{_SCALED}\s*원?|(?:{_UNIT})\s*원|{NUMBER}(?:\s*원)?)'
                    rf'(?!\d|[.,]\d|\s*(?:{_UNIT})\s*원|\s*원)')


def currency_tokens(text: str):
    """Yield (span, amount in won, explicit unit), preserving the original offsets."""
    for match in _MONEY.finditer(text):
        token = re.sub(r'\s+|,', '', match[0])
        won = token.endswith('원')
        token = token.removesuffix('원')
        total, tail = Decimal(0), 0
        for part in _COMPONENT.finditer(token):
            total += Decimal(part['number'] or '1') * _MULTIPLIERS[part['unit']]
            tail = part.end()
        if token[tail:]:
            total += Decimal(token[tail:])
        yield match.span(), total, won or bool(tail)


def parse_currency(text: str) -> int | None:
    """Parse a complete, non-negative amount in won, with or without a final 원."""
    text = text.strip()
    for (start, end), amount, _ in currency_tokens(text):
        if start == 0 and end == len(text) and amount == amount.to_integral_value():
            return int(amount)
    return None
