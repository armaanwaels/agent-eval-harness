"""Plain keyword search (BM25) for the offline search tools.

The tokenizer, the stop words and the BM25 parameters (k1 1.5, b 0.75) are
the ones in `sources/text_search.py` of armaanwaels/multi-agent-research-orchestrator
at commit fdb7aeb, so the docs and web searches rank the same way here.

There is no randomness and no model: the same documents and the same query
always give the same hits in the same order. Equal scores keep document
order. Documents with a score of zero are not returned.
"""

import math
import re
from collections import Counter

_TOKEN = re.compile(r"[a-z0-9]+")
STOP_WORDS = frozenset(
    "a an and are as at be by for from has have how in is it its of on or that the this to was "
    "were what when where which who why will with does did do".split()
)


def tokenize(text):
    """Lower case words and numbers, without stop words."""
    return [token for token in _TOKEN.findall(text.lower()) if token not in STOP_WORDS]


class BM25Index:
    """A BM25 index over a fixed list of texts."""

    def __init__(self, texts, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self._tfs = [Counter(tokenize(text)) for text in texts]
        self._lengths = [sum(tf.values()) for tf in self._tfs]
        self._avg_length = sum(self._lengths) / max(len(self._lengths), 1)
        df = Counter()
        for tf in self._tfs:
            df.update(tf.keys())
        n = len(self._tfs)
        self._idf = {term: math.log(1 + (n - d + 0.5) / (d + 0.5)) for term, d in df.items()}

    def search(self, query, k):
        """Up to k (index, score) pairs, best first. Equal scores keep document order."""
        if k < 1:
            raise ValueError("k must be at least 1")
        terms = tokenize(query)
        scored = []
        for i, tf in enumerate(self._tfs):
            score = 0.0
            for term in terms:
                f = tf.get(term)
                if not f:
                    continue
                norm = 1 - self.b + self.b * self._lengths[i] / self._avg_length
                score += self._idf[term] * f * (self.k1 + 1) / (f + self.k1 * norm)
            if score > 0:
                scored.append((i, score))
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:k]
