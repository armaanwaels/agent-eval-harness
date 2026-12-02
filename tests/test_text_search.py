"""Slice 6: the plain keyword index behind the offline search tools."""

import pytest

from agent_eval_harness.text_search import BM25Index, tokenize


def test_tokenize_lowercases_splits_and_drops_stop_words():
    assert tokenize("What is the U.S. Capacity-Factor of NUCLEAR in 2025?") == [
        "u",
        "s",
        "capacity",
        "factor",
        "nuclear",
        "2025",
    ]


def test_tokenize_of_only_stop_words_is_empty():
    assert tokenize("what is the and of") == []
    assert tokenize("  ...  ") == []


def test_search_returns_only_matching_documents_best_first():
    index = BM25Index(["wind wind wind turbine", "solar panel", "wind farm"])
    hits = index.search("wind", k=10)
    assert [i for i, _ in hits] == [0, 2]
    assert hits[0][1] > hits[1][1] > 0


def test_rare_term_outranks_common_term():
    docs = ["coal coal", "coal plant", "coal mine", "geothermal plant"]
    index = BM25Index(docs)
    hits = index.search("coal geothermal", k=10)
    assert hits[0][0] == 3


def test_ties_are_broken_by_document_order():
    index = BM25Index(["hydro dam", "other text", "hydro dam", "hydro dam"])
    assert [i for i, _ in index.search("hydro", k=10)] == [0, 2, 3]


def test_k_limits_the_number_of_hits():
    index = BM25Index([f"nuclear plant {i}" for i in range(8)])
    assert len(index.search("nuclear", k=3)) == 3
    assert [i for i, _ in index.search("nuclear", k=3)] == [0, 1, 2]


def test_query_without_searchable_words_finds_nothing():
    index = BM25Index(["the wind", "of the sun"])
    assert index.search("the of and", k=5) == []
    assert index.search("unknownword", k=5) == []


def test_same_query_gives_identical_results_every_time():
    docs = [f"battery storage grid {i} " * (i + 1) for i in range(20)]
    first = BM25Index(docs).search("battery grid", k=10)
    second = BM25Index(docs).search("battery grid", k=10)
    assert first == second


@pytest.mark.parametrize("k", [0, -1])
def test_k_must_be_positive(k):
    with pytest.raises(ValueError):
        BM25Index(["a b"]).search("b", k=k)


def test_empty_index_finds_nothing():
    assert BM25Index([]).search("wind", k=5) == []
