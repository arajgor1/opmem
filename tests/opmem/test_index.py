import numpy as np
import pytest

from opmem.embed import HashEmbedder
from opmem.index import ItemIndex


class FixedEmbedder:
    """Query vector fixed; documents given as precomputed embeddings in the tests."""
    def __init__(self, q):
        self.q = np.asarray(q, np.float32)

    def embed_docs(self, texts):
        raise AssertionError("doc embeddings are precomputed")

    def embed_query(self, text):
        return self.q


def test_hybrid_hand_computed():
    texts = ["apple banana", "zebra crossing", "apple apple pie"]
    # query "zebra": BM25 is nonzero for text 1 only -> min-max [0, 1, 0].
    # cosines with q=[1,0]: t0=1, t1=0.6, t2=0 -> min-max [1, 0.6, 0]. Sums [1, 1.6, 0] -> order [1, 0, 2].
    emb = np.array([[1, 0], [0.6, 0.8], [0, 1]], np.float32)
    ix = ItemIndex(texts, FixedEmbedder([1, 0]), emb)
    assert ix.hybrid("zebra") == [1, 0, 2]


def test_hybrid_stable_ties():
    ix = ItemIndex(["aa", "bb", "cc"], FixedEmbedder([1, 0]), np.ones((3, 2), np.float32))
    assert ix.hybrid("zzz") == [0, 1, 2]


def test_doc_emb_shape_checked_and_computed_when_absent():
    with pytest.raises(ValueError):
        ItemIndex(["a", "b"], HashEmbedder(), np.ones((3, 384), np.float32))
    ix = ItemIndex(["red apple", "blue sky"], HashEmbedder())
    assert ix.emb.shape == (2, 384)
    assert ix.hybrid("apple")[0] == 0


def test_from_item():
    item = {"origins": [{"text": "red apple"}, {"text": "blue sky"}]}
    assert ItemIndex.from_item(item, HashEmbedder()).texts == ["red apple", "blue sky"]


def mk(texts):
    return ItemIndex(texts, HashEmbedder())


def test_lookup_whole_word_plural_exclude_and_ranking():
    ix = mk(["I met Orin Vale today", "Orin Valentine is different", "orin vale again; Orin Vales too",
             "nothing here"])
    assert ix.lookup("Orin Vale", "who is Orin", top=5) == [2, 0]        # whole words only; ties -> BM25 then recent
    assert ix.lookup("orin vale", "q", exclude={2}, top=5) == [0]
    assert ix.lookup("orin vale", "q", top=1) == [2]
    assert ix.lookup("!!!", "q") == []


def test_lookup_content_word_fallback():
    ix = mk(["We bought a red bicycle yesterday", "The bicycle is old", "red paint"])
    # "bicycle red" never appears as a phrase; content words (len > 3) 'bicycle' and 'red'->only 'bicycle' counts, so
    # a one-content-word phrase gets no fallback
    assert ix.lookup("bicycle red", "q") == []
    assert ix.lookup("yesterday bicycle", "q") == [0]                     # both content words, any order
    assert ix.lookup("bicycle", "q", top=5) == [1, 0]                      # shorter text scores higher in BM25
