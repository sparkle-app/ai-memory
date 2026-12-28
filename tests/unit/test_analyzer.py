"""Stage 1 gate tests: RuEnTextAnalyzer (morphology, yo->e, homonyms, FTS5 sanitizer, S03)."""

from __future__ import annotations

import sqlite3
import subprocess
import sys

from ai_memory.nlp.analyzer import RuEnTextAnalyzer, is_morph_initialized
from ai_memory.nlp.zipf import get_zipf_table, lookup_zipf, zipf_to_ic


def test_lazy_pymorphy3_singleton_not_loaded_on_import() -> None:
    script = """
from ai_memory.nlp.analyzer import RuEnTextAnalyzer, is_morph_initialized
from ai_memory.nlp.zipf import get_zipf_table, lookup_zipf, zipf_to_ic
assert is_morph_initialized() is False
a = RuEnTextAnalyzer()
# English-only token must not initialize pymorphy3
assert a.lemmatize_token("went").lemmas == ("go",)
assert is_morph_initialized() is False
# First Cyrillic token initializes lazy singleton
assert "идти" in a.lemmatize_token("шёл").lemmas
assert is_morph_initialized() is True
print("LAZY_OK")
"""
    res = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert "LAZY_OK" in res.stdout


def test_russian_and_english_lemmatization_and_abbreviations() -> None:
    analyzer = RuEnTextAnalyzer()

    # S01 core morphology: шёл/шел -> идти, людьми -> человек
    tf_yo = analyzer.lemmatize_token("шёл")
    tf_ye = analyzer.lemmatize_token("шел")
    assert tf_yo == tf_ye
    assert "идти" in tf_yo.lemmas
    assert "шел" in tf_yo.forms and "идти" in tf_yo.forms

    tf_people = analyzer.lemmatize_token("людьми")
    assert "человек" in tf_people.lemmas

    # ё -> е applied AFTER pymorphy3 lemmatization ("ежика" -> "ёжик" -> "ежик")
    tf_hedgehog = analyzer.lemmatize_token("ежика")
    assert "ежик" in tf_hedgehog.lemmas
    assert all("ё" not in form for form in tf_hedgehog.forms)

    # Homonym aggregation by unique normal_form with 0.25 threshold:
    # "докр" sums to ('докр': 0.625, 'докра': 0.3125) -> both >= 0.25, raw preserved.
    tf_dokr = analyzer.lemmatize_token("докр")
    assert "докр" in tf_dokr.forms
    assert len(tf_dokr.lemmas) <= 2

    # English lemmatization via simplemma
    tf_went = analyzer.lemmatize_token("went")
    assert "go" in tf_went.lemmas
    assert "went" in tf_went.forms

    tf_children = analyzer.lemmatize_token("children")
    assert "child" in tf_children.lemmas

    # Technical abbreviations preserved untouched alongside lowercase form
    for abbr in ("БД", "WAL", "MCP", "FTS5", "L0"):
        tf = analyzer.lemmatize_token(abbr)
        assert abbr.lower() in tf.forms


def test_fts_query_grouping_and_max_terms_limit() -> None:
    analyzer = RuEnTextAnalyzer()
    analyzed = analyzer.analyze("Он шёл по делам с БД и WAL в проекте ai-memory")

    assert analyzed.fts_query
    # Forms of a single token are grouped with OR inside parentheses
    assert '("шел" OR "идти")' in analyzed.fts_query
    assert '"бд"' in analyzed.fts_query
    assert '"wal"' in analyzed.fts_query
    # Compound token emits both whole token and subparts
    assert '"ai-memory"' in analyzed.fts_query
    assert '"memory"' in analyzed.fts_query
    # Stopwords stripped from query groups
    group_raws = {g.raw_norm for g in analyzed.groups}
    assert "он" not in group_raws
    assert "по" not in group_raws
    assert "в" not in group_raws

    # max_query_terms cap (24 default)
    many_words = " ".join(f"term{i}" for i in range(40))
    capped = analyzer.analyze(many_words, max_terms=24)
    assert len(capped.groups) == 24


def test_s03_adversarial_fts5_input_and_stopwords_only() -> None:
    analyzer = RuEnTextAnalyzer()

    # Adversarial FTS5 metacharacters & operators
    adversarial = 'AND OR NOT NEAR "кавычки" (скобки): * ^ + - / \\ [brackets]'
    analyzed = analyzer.analyze(adversarial)
    assert analyzed.fts_query
    assert '"near"' in analyzed.fts_query
    assert "кавычка" in analyzed.fts_query
    assert "скобка" in analyzed.fts_query

    # Execute generated query directly against live SQLite FTS5
    conn = sqlite3.connect(":memory:")
    conn.execute(
        "CREATE VIRTUAL TABLE docs USING fts5(body, tokenize='unicode61 remove_diacritics 2')"
    )
    conn.execute(
        "INSERT INTO docs(rowid, body) VALUES (1, ?)",
        (analyzer.build_fts_document("Тройные кавычки и круглые скобки в FTS5"),),
    )
    rows = conn.execute(
        "SELECT rowid FROM docs WHERE docs MATCH ?", (analyzed.fts_query,)
    ).fetchall()
    conn.close()
    assert rows == [(1,)]

    # Stopwords-only or punctuation-only query produces empty fts_query -> ZERO_INJECT
    empty_sw = analyzer.analyze("и в на для the and of to or not")
    assert empty_sw.groups == ()
    assert empty_sw.fts_query == ""

    empty_punct = analyzer.analyze('*** """ ((())) ::: ^^^')
    assert empty_punct.groups == ()
    assert empty_punct.fts_query == ""


def test_phrase_normalization_and_lemmatization() -> None:
    analyzer = RuEnTextAnalyzer()
    assert analyzer.normalize_phrase("  Базы   Данных с Ёлкой ") == "базы данных с елкой"
    lem = analyzer.lemmatize_phrase("Базы Данных с Ёлкой")
    assert "база" in lem
    assert "данные" in lem
    assert "елка" in lem
    assert "ё" not in lem
    assert is_morph_initialized() is True


def test_zipf_table_pos_salience_and_hyphenated_phrases() -> None:
    table = get_zipf_table()
    assert len(table) >= 20000
    assert lookup_zipf("мочь") >= 6.0
    assert lookup_zipf("do") >= 6.0
    assert lookup_zipf("nonexistent_domain_xyz123") == 0.0
    assert zipf_to_ic(0.0) == 1.0
    assert zipf_to_ic(6.8) <= 0.11
    assert zipf_to_ic(4.8) > zipf_to_ic(6.2)

    analyzer = RuEnTextAnalyzer()

    # Functional Russian POS (including hyphenated particles/pronouns) are softly penalized
    for func_word in ("разве", "хотя", "надо", "все-таки", "что-то"):
        tf = analyzer.lemmatize_token(func_word)
        assert tf.is_functional_pos is True
        assert 0.15 <= tf.pos_weight < 0.60

    # Domain nouns and homonyms keep full POS weight
    for noun_word in ("база", "данные", "печь", "стекло"):
        tf = analyzer.lemmatize_token(noun_word)
        assert tf.is_functional_pos is False
        assert tf.pos_weight == 1.0

    # Hyphenated Russian nouns lemmatize properly via pymorphy3
    tf_plan = analyzer.lemmatize_token("бизнес-плана")
    assert "бизнес-план" in tf_plan.lemmas
    assert tf_plan.pos_weight == 1.0

    # Phrase token groups split hyphenated compounds cleanly for trigger matching
    pg = analyzer.phrase_token_groups("query-planner")
    assert [g.raw_norm for g in pg] == ["query", "planner"]
    pg_ru = analyzer.phrase_token_groups("база данных")
    assert len(pg_ru) == 2
