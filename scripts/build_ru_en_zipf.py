#!/usr/bin/env python3
"""Reproducible generator for `src/ai_memory/nlp/data/ru_en_zipf.zlib`.

Downloads HermitDave/FrequencyWords 2018 OpenSubtitles word frequency lists
(`ru_50k.txt`, `en_50k.txt`, licensed under CC BY-SA 4.0) into a temporary
directory, aggregates surface-form probabilities per canonical lemma BEFORE
converting to the Zipf scale (`log10(sum_p * 1e9)`):

- Russian (`ru_50k.txt`): uses `pymorphy3` parses weighted by `parse.score`
  (normalized to sum to 1.0 per surface word) with `ё -> е` applied AFTER
  lemmatization, matching `RuEnTextAnalyzer`.
- English (`en_50k.txt`): uses `simplemma.lemmatize(..., lang="en")` matching
  `RuEnTextAnalyzer`.

Output format: zlib-compressed (level 9) UTF-8 TSV lines `lemma\\tcentizipf`
(where `centizipf = round(zipf * 100)`), sorted by lemma, containing the top
lemmas above the configured minimum Zipf threshold (target ~80-120 KB).

Usage:
    python scripts/build_ru_en_zipf.py
    python scripts/build_ru_en_zipf.py --output src/ai_memory/nlp/data/ru_en_zipf.zlib
"""

from __future__ import annotations

import argparse
import math
import re
import tempfile
import urllib.request
import zlib
from collections import defaultdict
from pathlib import Path

import pymorphy3
import simplemma

RU_50K_URL = (
    "https://raw.githubusercontent.com/hermitdave/FrequencyWords/master/"
    "content/2018/ru/ru_50k.txt"
)
EN_50K_URL = (
    "https://raw.githubusercontent.com/hermitdave/FrequencyWords/master/"
    "content/2018/en/en_50k.txt"
)

_CYRILLIC_RE = re.compile(r"^[а-яе]+(?:-[а-яе]+)*$")
_LATIN_RE = re.compile(r"^[a-z]+$")


def _normalize_yo(text: str) -> str:
    return text.lower().replace("ё", "е")


def _download_file(url: str, dest: Path) -> None:
    req = urllib.request.Request(
        url, headers={"User-Agent": "ai-memory-zipf-builder/0.1"}
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        dest.write_bytes(resp.read())


def _parse_freq_list(path: Path) -> list[tuple[str, int]]:
    rows: list[tuple[str, int]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.strip().split()
        if len(parts) < 2:
            continue
        word = parts[0]
        try:
            count = int(parts[1])
        except ValueError:
            continue
        if count > 0:
            rows.append((word, count))
    return rows


def _aggregate_ru_lemmas(rows: list[tuple[str, int]]) -> dict[str, float]:
    total = sum(cnt for _, cnt in rows)
    if total <= 0:
        return {}
    morph = pymorphy3.MorphAnalyzer()
    prob_by_lemma: dict[str, float] = defaultdict(float)

    for word, cnt in rows:
        raw_norm = _normalize_yo(word)
        if len(raw_norm) < 2 or not _CYRILLIC_RE.match(raw_norm):
            continue
        p_surf = cnt / total
        parses = morph.parse(raw_norm)
        if not parses:
            prob_by_lemma[raw_norm] += p_surf
            continue
        score_by_lem: dict[str, float] = {}
        total_score = 0.0
        for p in parses:
            lem = _normalize_yo(p.normal_form)
            sc = float(p.score)
            score_by_lem[lem] = score_by_lem.get(lem, 0.0) + sc
            total_score += sc
        if total_score <= 0.0:
            prob_by_lemma[raw_norm] += p_surf
            continue
        for lem, sc in score_by_lem.items():
            if len(lem) >= 2 and _CYRILLIC_RE.match(lem):
                prob_by_lemma[lem] += p_surf * (sc / total_score)

    return dict(prob_by_lemma)


def _aggregate_en_lemmas(rows: list[tuple[str, int]]) -> dict[str, float]:
    total = sum(cnt for _, cnt in rows)
    if total <= 0:
        return {}
    prob_by_lemma: dict[str, float] = defaultdict(float)

    for word, cnt in rows:
        raw_norm = word.lower()
        if len(raw_norm) < 2 or not _LATIN_RE.match(raw_norm):
            continue
        p_surf = cnt / total
        lemma = simplemma.lemmatize(raw_norm, lang="en").lower()
        target = lemma if (lemma and len(lemma) >= 2 and _LATIN_RE.match(lemma)) else raw_norm
        prob_by_lemma[target] += p_surf

    return dict(prob_by_lemma)


def _prob_to_zipf(prob: float) -> float:
    if prob <= 0.0:
        return 0.0
    return math.log10(prob * 1e9)


def build_zipf_table(
    *,
    ru_path: Path,
    en_path: Path,
    top_ru: int = 12000,
    top_en: int = 10000,
    min_zipf: float = 2.50,
) -> dict[str, int]:
    ru_probs = _aggregate_ru_lemmas(_parse_freq_list(ru_path))
    en_probs = _aggregate_en_lemmas(_parse_freq_list(en_path))

    ru_ranked = sorted(ru_probs.items(), key=lambda kv: (-kv[1], kv[0]))[:top_ru]
    en_ranked = sorted(en_probs.items(), key=lambda kv: (-kv[1], kv[0]))[:top_en]

    merged: dict[str, int] = {}
    for lem, prob in (*ru_ranked, *en_ranked):
        z = _prob_to_zipf(prob)
        if z >= min_zipf:
            merged[lem] = int(round(z * 100))
    return merged


def write_zlib_table(table: dict[str, int], output_path: Path) -> int:
    lines = [f"{lem}\t{cz}" for lem, cz in sorted(table.items())]
    payload = ("\n".join(lines) + "\n").encode("utf-8")
    compressed = zlib.compress(payload, level=9)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(compressed)
    return len(compressed)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build ru_en_zipf.zlib from FrequencyWords")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent.parent
        / "src"
        / "ai_memory"
        / "nlp"
        / "data"
        / "ru_en_zipf.zlib",
        help="Destination path for compressed Zipf table",
    )
    parser.add_argument("--top-ru", type=int, default=12000)
    parser.add_argument("--top-en", type=int, default=10000)
    parser.add_argument("--min-zipf", type=float, default=2.50)
    parser.add_argument("--ru-file", type=Path, default=None, help="Optional local ru_50k.txt")
    parser.add_argument("--en-file", type=Path, default=None, help="Optional local en_50k.txt")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="ai_memory_zipf_") as tmp:
        tmp_dir = Path(tmp)
        ru_file = args.ru_file
        en_file = args.en_file
        if ru_file is None:
            ru_file = tmp_dir / "ru_50k.txt"
            print(f"Downloading {RU_50K_URL} ...")
            _download_file(RU_50K_URL, ru_file)
        if en_file is None:
            en_file = tmp_dir / "en_50k.txt"
            print(f"Downloading {EN_50K_URL} ...")
            _download_file(EN_50K_URL, en_file)

        table = build_zipf_table(
            ru_path=ru_file,
            en_path=en_file,
            top_ru=args.top_ru,
            top_en=args.top_en,
            min_zipf=args.min_zipf,
        )
        size_bytes = write_zlib_table(table, args.output)
        ru_count = sum(1 for k in table if _CYRILLIC_RE.match(k))
        en_count = sum(1 for k in table if _LATIN_RE.match(k))
        print(
            f"Wrote {args.output} ({size_bytes / 1024:.1f} KB, "
            f"{len(table)} lemmas: {ru_count} RU + {en_count} EN)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
