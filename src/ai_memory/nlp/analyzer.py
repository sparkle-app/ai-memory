"""Russian/English morphological analyzer and FTS5 normalizer/sanitizer.

Implements docs/ARCHITECTURE.md §1.3 and §4.2:
- Lazy thread-safe singleton for pymorphy3.MorphAnalyzer (initialized on first Cyrillic token).
- Homonym aggregation: sums p.score by unique normal_form (with ё -> е applied AFTER
  lemmatization) and includes the 2nd unique lemma when its summed score >= 0.25.
- English lemmatization via simplemma.
- Preserves normalized surface tokens alongside lemmas so abbreviations/slang
  (БД, WAL, MCP, докр) are never lost in FTS5.
- Strips all FTS5 metacharacters and wraps every term in double quotes with OR-grouping.
"""

from __future__ import annotations

from functools import lru_cache
import re
import threading
from typing import TYPE_CHECKING

import simplemma

from ai_memory.core.models import AnalyzedText, TokenForms
from ai_memory.nlp.zipf import lookup_zipf

if TYPE_CHECKING:
    import pymorphy3

_MORPH_LOCK = threading.Lock()
_MORPH_ANALYZER: pymorphy3.MorphAnalyzer | None = None

_TOKEN_RE = re.compile(r"[0-9A-Za-zА-Яа-яЁё]+(?:[-_][0-9A-Za-zА-Яа-яЁё]+)*")
_CYRILLIC_RE = re.compile(r"^[а-яе]+(?:-[а-яе]+)*$")
_LATIN_RE = re.compile(r"^[a-z]+$")
_HOMONYM_MIN_SCORE = 0.25

# OpenCorpora functional POS tags whose dominance indicates low factual salience.
FUNCTIONAL_POS: frozenset[str] = frozenset(
    {"PRCL", "CONJ", "PREP", "INTJ", "NPRO", "PRED"}
)
_FUNCTIONAL_POS_MIN_RATIO = 0.60
_FUNCTIONAL_POS_MIN_WEIGHT = 0.15

# Compact functional RU/EN stopwords (prepositions, conjunctions, pronouns, particles).
# Never contains domain abbreviations (бд, wal, mcp, sql, l0, l1, l2, n1, n2).
STOPWORDS: frozenset[str] = frozenset(
    {
        # Russian functional words (all normalized ё -> е)
        "а",
        "без",
        "бы",
        "был",
        "была",
        "были",
        "было",
        "быть",
        "в",
        "вам",
        "вас",
        "ведь",
        "во",
        "вот",
        "все",
        "всего",
        "всех",
        "вы",
        "где",
        "да",
        "даже",
        "для",
        "до",
        "его",
        "ее",
        "ей",
        "ему",
        "если",
        "есть",
        "еще",
        "ж",
        "же",
        "за",
        "здесь",
        "и",
        "из",
        "или",
        "им",
        "их",
        "к",
        "как",
        "какая",
        "какой",
        "когда",
        "ко",
        "кто",
        "ли",
        "меня",
        "мне",
        "мы",
        "на",
        "над",
        "нас",
        "не",
        "него",
        "нее",
        "ней",
        "нет",
        "ни",
        "ним",
        "них",
        "но",
        "ну",
        "о",
        "об",
        "он",
        "она",
        "они",
        "оно",
        "от",
        "по",
        "под",
        "после",
        "при",
        "про",
        "с",
        "со",
        "так",
        "там",
        "тебя",
        "тем",
        "то",
        "тогда",
        "того",
        "тоже",
        "только",
        "том",
        "тот",
        "тут",
        "ты",
        "у",
        "уж",
        "уже",
        "хоть",
        "чем",
        "через",
        "что",
        "чтоб",
        "чтобы",
        "эта",
        "эти",
        "это",
        "этого",
        "этой",
        "этом",
        "этот",
        "эту",
        "я",
        # English functional words (note: FTS5 operators and/or/not are also stopwords)
        "a",
        "about",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "but",
        "by",
        "can",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "he",
        "her",
        "here",
        "him",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "me",
        "my",
        "no",
        "not",
        "of",
        "on",
        "or",
        "our",
        "she",
        "so",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "to",
        "us",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "you",
        "your",
    }
)


def _normalize_yo(text: str) -> str:
    return text.lower().replace("ё", "е")


def is_morph_initialized() -> bool:
    """Introspection helper (used by tests) to verify lazy pymorphy3 initialization."""
    return _MORPH_ANALYZER is not None


def get_morph_analyzer() -> pymorphy3.MorphAnalyzer:
    """Return process-wide lazy singleton pymorphy3.MorphAnalyzer."""
    global _MORPH_ANALYZER
    if _MORPH_ANALYZER is None:
        with _MORPH_LOCK:
            if _MORPH_ANALYZER is None:
                import pymorphy3 as _pymorphy3

                _MORPH_ANALYZER = _pymorphy3.MorphAnalyzer()
    return _MORPH_ANALYZER


def _expand_raw_tokens(text: str) -> list[str]:
    """Extract clean alphanumeric/compound tokens, emitting both compound and subparts."""
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(text):
        tok = match.group(0)
        tokens.append(tok)
        if "-" in tok or "_" in tok:
            for part in re.split(r"[-_]+", tok):
                if part:
                    tokens.append(part)
    return tokens


def _dedup_preserve(items: list[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return tuple(out)


def _quote_fts_term(term: str) -> str:
    clean = term.replace('"', "").strip()
    return f'"{clean}"'


@lru_cache(maxsize=32768)
def _lemmatize_token_cached(raw_norm: str) -> TokenForms:
    """Cached token lemmatization with POS salience and Zipf frequency metadata."""
    if _CYRILLIC_RE.match(raw_norm) and len(raw_norm) >= 2:
        morph = get_morph_analyzer()
        parses = morph.parse(raw_norm)
        score_by_lemma: dict[str, float] = {}
        total_score = 0.0
        func_score = 0.0
        for parse in parses:
            sc = float(parse.score)
            total_score += sc
            if parse.tag.POS in FUNCTIONAL_POS:
                func_score += sc
            lemma = _normalize_yo(parse.normal_form)
            score_by_lemma[lemma] = score_by_lemma.get(lemma, 0.0) + sc
        ranked = sorted(
            score_by_lemma.items(), key=lambda kv: (-kv[1], kv[0])
        )
        chosen: list[str] = []
        if ranked:
            chosen.append(ranked[0][0])
            if len(ranked) >= 2 and ranked[1][1] >= _HOMONYM_MIN_SCORE:
                chosen.append(ranked[1][0])
        lemmas = _dedup_preserve(chosen)
        forms = _dedup_preserve([raw_norm, *lemmas])
        func_ratio = (func_score / total_score) if total_score > 0.0 else 0.0
        is_func = func_ratio >= _FUNCTIONAL_POS_MIN_RATIO
        pos_weight = (
            max(_FUNCTIONAL_POS_MIN_WEIGHT, round(1.0 - 0.85 * func_ratio, 4))
            if is_func
            else 1.0
        )
        primary_lem = lemmas[0] if lemmas else raw_norm
        zipf_val = lookup_zipf(primary_lem) or lookup_zipf(raw_norm)
        return TokenForms(
            raw_norm=raw_norm,
            lemmas=lemmas,
            forms=forms,
            pos_weight=pos_weight,
            zipf=zipf_val,
            is_functional_pos=is_func,
        )

    if _LATIN_RE.match(raw_norm) and len(raw_norm) >= 2:
        lemma = simplemma.lemmatize(raw_norm, lang="en").lower()
        lemmas = (lemma,) if lemma else (raw_norm,)
        forms = _dedup_preserve([raw_norm, *lemmas])
        primary_lem = lemmas[0] if lemmas else raw_norm
        zipf_val = lookup_zipf(primary_lem) or lookup_zipf(raw_norm)
        return TokenForms(
            raw_norm=raw_norm,
            lemmas=lemmas,
            forms=forms,
            pos_weight=1.0,
            zipf=zipf_val,
            is_functional_pos=False,
        )

    # Digits, abbreviations with digits (l0, fts5, v1), single chars, or whole compounds
    return TokenForms(
        raw_norm=raw_norm,
        lemmas=(raw_norm,),
        forms=(raw_norm,),
        pos_weight=1.0,
        zipf=0.0,
        is_functional_pos=False,
    )


def _is_stopword_token(tf: TokenForms) -> bool:
    return tf.raw_norm in STOPWORDS or (
        bool(tf.lemmas) and all(lem in STOPWORDS for lem in tf.lemmas)
    )


@lru_cache(maxsize=16384)
def _phrase_token_groups_cached(raw: str, max_terms: int) -> tuple[TokenForms, ...]:
    """Extract phrase token groups for trigger/title matching without compound double-gating.

    For hyphen/underscore compounds (e.g. `query-planner`), emits the meaningful
    atomic subparts (`query`, `planner`) rather than requiring the literal hyphenated
    surface token alongside its subparts — so both `query-planner` and `query planner`
    match cleanly.
    """
    groups: list[TokenForms] = []
    seen_group_keys: set[tuple[str, ...]] = set()

    for match in _TOKEN_RE.finditer(raw):
        tok = match.group(0)
        if "-" in tok or "_" in tok:
            subparts = [p for p in re.split(r"[-_]+", tok) if p]
            sub_tfs: list[TokenForms] = []
            for part in subparts:
                part_norm = _normalize_yo(part)
                if not part_norm or part_norm in STOPWORDS:
                    continue
                tf = _lemmatize_token_cached(part_norm)
                if not tf.forms or _is_stopword_token(tf):
                    continue
                sub_tfs.append(tf)
            if sub_tfs:
                candidates = sub_tfs
            else:
                whole_norm = _normalize_yo(tok)
                if not whole_norm or whole_norm in STOPWORDS:
                    continue
                tf = _lemmatize_token_cached(whole_norm)
                candidates = [tf] if (tf.forms and not _is_stopword_token(tf)) else []
        else:
            raw_norm = _normalize_yo(tok)
            if not raw_norm or raw_norm in STOPWORDS:
                continue
            tf = _lemmatize_token_cached(raw_norm)
            candidates = [tf] if (tf.forms and not _is_stopword_token(tf)) else []

        for tf in candidates:
            if tf.forms in seen_group_keys:
                continue
            seen_group_keys.add(tf.forms)
            groups.append(tf)
            if len(groups) >= max_terms:
                return tuple(groups)

    return tuple(groups)


def _build_fts_document_impl(text: str) -> str:
    if not text:
        return ""
    doc_terms: list[str] = []
    for raw_tok in _expand_raw_tokens(text):
        raw_norm = _normalize_yo(raw_tok.strip())
        if not raw_norm:
            continue
        tf = _lemmatize_token_cached(raw_norm)
        for form in tf.forms:
            if form:
                doc_terms.append(form)
    return " ".join(doc_terms)


@lru_cache(maxsize=16384)
def _analyze_cached(raw: str, max_terms: int) -> AnalyzedText:
    fts_document = _build_fts_document_impl(raw)
    groups: list[TokenForms] = []
    seen_group_keys: set[tuple[str, ...]] = set()

    for raw_tok in _expand_raw_tokens(raw):
        raw_norm = _normalize_yo(raw_tok)
        if not raw_norm or raw_norm in STOPWORDS:
            continue
        tf = _lemmatize_token_cached(raw_norm)
        if not tf.forms:
            continue
        # Also skip inflected stopword forms (e.g., "этим" -> "этот")
        if tf.raw_norm in STOPWORDS or (
            tf.lemmas and all(lem in STOPWORDS for lem in tf.lemmas)
        ):
            continue
        if tf.forms in seen_group_keys:
            continue
        seen_group_keys.add(tf.forms)
        groups.append(tf)
        if len(groups) >= max_terms:
            break

    fts_query = RuEnTextAnalyzer._format_fts_query(groups)
    return AnalyzedText(
        raw=raw,
        groups=tuple(groups),
        fts_document=fts_document,
        fts_query=fts_query,
    )


class RuEnTextAnalyzer:
    """RU/EN morphological analyzer implementing core.ports.TextAnalyzer."""

    def lemmatize_token(self, token: str) -> TokenForms:
        raw_norm = _normalize_yo(token.strip())
        if not raw_norm:
            return TokenForms(raw_norm="", lemmas=(), forms=())
        return _lemmatize_token_cached(raw_norm)

    def build_fts_document(self, text: str) -> str:
        """Build space-separated FTS5 document preserving normalized raw tokens + lemmas."""
        return _build_fts_document_impl(text)

    def analyze(self, text: str, *, max_terms: int = 24) -> AnalyzedText:
        """Analyze query text into stopword-filtered token groups and safe FTS5 MATCH."""
        if max_terms < 1:
            raise ValueError("max_terms must be >= 1")
        return _analyze_cached(text or "", max_terms)

    def phrase_token_groups(
        self, text: str, *, max_terms: int = 24
    ) -> tuple[TokenForms, ...]:
        """Extract cached token groups for trigger/title matching (handles hyphenated compounds)."""
        if max_terms < 1:
            raise ValueError("max_terms must be >= 1")
        return _phrase_token_groups_cached(text or "", max_terms)

    def build_fts_query(self, raw: str, *, max_terms: int = 24) -> str:
        """Build safe FTS5 MATCH string (empty string if 0 meaningful tokens)."""
        return self.analyze(raw, max_terms=max_terms).fts_query

    @staticmethod
    def _format_fts_query(groups: list[TokenForms]) -> str:
        if not groups:
            return ""
        parts: list[str] = []
        for grp in groups:
            quoted = [_quote_fts_term(f) for f in grp.forms if f.replace('"', "").strip()]
            if not quoted:
                continue
            if len(quoted) == 1:
                parts.append(quoted[0])
            else:
                parts.append("(" + " OR ".join(quoted) + ")")
        return " OR ".join(parts)

    def normalize_phrase(self, text: str) -> str:
        """Normalize a trigger phrase: lowercase, ё -> е, collapsed whitespace."""
        return " ".join(_normalize_yo(text).split())

    def lemmatize_phrase(self, text: str) -> str:
        """Build canonical primary-lemma phrase for triggers.lemmatized_phrase."""
        lemmas: list[str] = []
        for match in _TOKEN_RE.finditer(text):
            tok = match.group(0)
            parts = re.split(r"[-_]+", tok) if ("-" in tok or "_" in tok) else [tok]
            for part in parts:
                if not part:
                    continue
                tf = self.lemmatize_token(part)
                primary = tf.lemmas[0] if tf.lemmas else tf.raw_norm
                if primary:
                    lemmas.append(primary)
        if lemmas:
            return " ".join(lemmas)
        return self.normalize_phrase(text)
