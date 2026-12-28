"""Lazy-loaded compact RU/EN lemma Zipf frequency table (0 runtime dependencies).

Loads `src/ai_memory/nlp/data/ru_en_zipf.zlib` (CC BY-SA 4.0, derived from
HermitDave/FrequencyWords 2018 OpenSubtitles `ru_50k.txt` and `en_50k.txt`;
see `THIRD_PARTY_NOTICES.md` and `scripts/build_ru_en_zipf.py`).
"""

from __future__ import annotations

import threading
import zlib
from collections.abc import Mapping
from importlib import resources

_ZIPF_LOCK = threading.Lock()
_ZIPF_TABLE: dict[str, float] | None = None

DEFAULT_ZIPF_LOW = 4.0
DEFAULT_ZIPF_HIGH = 6.8
DEFAULT_IC_FLOOR = 0.10


def _load_zipf_table() -> dict[str, float]:
    raw_bytes = (
        resources.files("ai_memory.nlp.data")
        .joinpath("ru_en_zipf.zlib")
        .read_bytes()
    )
    text = zlib.decompress(raw_bytes).decode("utf-8")
    table: dict[str, float] = {}
    for line in text.splitlines():
        if not line:
            continue
        sep = line.find("\t")
        if sep <= 0:
            continue
        lemma = line[:sep]
        centizipf = int(line[sep + 1 :])
        table[lemma] = centizipf / 100.0
    return table


def get_zipf_table() -> Mapping[str, float]:
    """Return process-wide lazy-loaded lemma -> Zipf frequency mapping."""
    global _ZIPF_TABLE
    if _ZIPF_TABLE is None:
        with _ZIPF_LOCK:
            if _ZIPF_TABLE is None:
                _ZIPF_TABLE = _load_zipf_table()
    return _ZIPF_TABLE


def lookup_zipf(lemma: str) -> float:
    """Return Zipf frequency for a normalized lemma (`0.0` if out-of-vocabulary)."""
    if not lemma:
        return 0.0
    return get_zipf_table().get(lemma, 0.0)


def zipf_to_ic(
    zipf: float,
    *,
    z_low: float = DEFAULT_ZIPF_LOW,
    z_high: float = DEFAULT_ZIPF_HIGH,
    floor: float = DEFAULT_IC_FLOOR,
) -> float:
    """Map lemma Zipf frequency to normalized continuous Information Content in [floor, 1.0].

    Rare / domain / OOV terms (`zipf <= z_low`) get `1.0`.
    Ultra-high-frequency general words (`zipf >= z_high`) decay smoothly to `floor`.
    """
    if zipf <= z_low:
        return 1.0
    if zipf >= z_high:
        return floor
    span = max(1e-6, z_high - z_low)
    ratio = (zipf - z_low) / span
    return max(floor, min(1.0, 1.0 - (1.0 - floor) * ratio))
