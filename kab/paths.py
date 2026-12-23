import os
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / 'data'


def source_root() -> Path:
    """Folder of the public decision collector (kftc-decision-search) data."""
    value = os.environ.get('KAB_SOURCE_ROOT')
    if not value:
        raise SystemExit('KAB_SOURCE_ROOT를 공개 의결서 수집기(kftc-decision-search) 자료 폴더로 지정하세요.')
    return Path(value)
