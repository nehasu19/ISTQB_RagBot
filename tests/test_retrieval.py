"""Retrieval tests: no API key needed, run in CI on every change."""
import pytest

from rag import MIN_SCORE, chunk

K = 5
RECALL_TARGET = 0.85


def pages(hits):
    return {c["page"] for _, c in hits}


# --- Golden set: recall@k and MRR ---------------------------------------------

def test_recall_at_k(index, golden):
    misses = [q for q, exp in golden if not pages(index.search(q, K)) & exp]
    recall = 1 - len(misses) / len(golden)
    assert recall >= RECALL_TARGET, f"recall@{K}={recall:.2f}, missed: {misses}"


def test_mrr(index, golden):
    rr = []
    for q, exp in golden:
        ranks = [i for i, (_, c) in enumerate(index.search(q, 10), 1) if c["page"] in exp]
        rr.append(1 / ranks[0] if ranks else 0)
    assert sum(rr) / len(rr) >= 0.6


# --- Equivalence partitioning: out-of-scope questions retrieve nothing relevant ----

@pytest.mark.parametrize("q", [
    "What is the capital of France?",
    "How do I bake sourdough bread?",
    pytest.param("Who won the football world cup in 2022?", marks=pytest.mark.xfail(
        strict=True, reason="known defect: 'football' matches a page-74 example; Claude must refuse instead")),
    pytest.param("Explain blockchain mining", marks=pytest.mark.xfail(
        strict=True, reason="known defect: 'mining' matches data-mining text; Claude must refuse instead")),
])
def test_off_topic_below_threshold(index, q):
    assert index.search(q, 1)[0][0] < MIN_SCORE


def test_threshold_keeps_weakest_real_question(index, golden):
    weakest = min(index.search(q, 1)[0][0] for q, _ in golden)
    assert weakest >= MIN_SCORE, "threshold would reject a real syllabus question"


# --- Metamorphic: a paraphrase should retrieve the same pages ---------------------

@pytest.mark.parametrize("a,b", [
    ("What is metamorphic testing?", "Explain metamorphic testing"),
    ("What is sample bias?", "Define sample bias in training data"),
    ("How is the F1-score calculated?", "F1-score formula"),
    ("What causes overfitting?", "Why does a model overfit?"),
])
def test_paraphrase_same_top_pages(index, a, b):
    assert pages(index.search(a, 3)) & pages(index.search(b, 3))


def test_case_and_whitespace_invariant(index):
    q = "What is automation bias?"
    assert pages(index.search(q, K)) == pages(index.search("  WHAT IS AUTOMATION BIAS?  ", K))


# --- Boundary values for the chunker ----------------------------------------------

def words(n):
    return " ".join(f"w{i}" for i in range(n))


@pytest.mark.parametrize("n,expected", [(0, 0), (1, 1), (200, 1), (201, 2), (350, 2), (351, 3)])
def test_chunk_count_at_boundaries(n, expected):
    assert len(chunk([words(n)], size=200, overlap=50)) == expected


def test_chunks_cover_every_word_and_overlap():
    cs = chunk([words(500)], size=200, overlap=50)
    covered = set(" ".join(c["text"] for c in cs).split())
    assert covered == set(words(500).split())
    assert cs[0]["text"].split()[-50:] == cs[1]["text"].split()[:50]


def test_fact_split_across_chunks_still_found():
    # The key phrase straddles the first chunk boundary (words 199-201); overlap must keep it whole.
    text = words(198) + " zebra quokka axolotl " + words(300)
    cs = chunk([text], size=200, overlap=50)
    assert any("zebra quokka axolotl" in c["text"] for c in cs)


@pytest.mark.parametrize("size,overlap", [(200, 200), (200, 250)])
def test_invalid_overlap_rejected(size, overlap):
    with pytest.raises(AssertionError):
        chunk(["a b c"], size=size, overlap=overlap)


def test_pages_are_tagged():
    cs = chunk(["one", "", "three"])
    assert [c["page"] for c in cs] == [1, 3]
