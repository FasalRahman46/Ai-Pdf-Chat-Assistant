"""In-memory cosine retrieval. No executable or persisted index files."""
from __future__ import annotations
from collections import Counter
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from .pdf_loader import Chunk

STOP = set('a an the and or is are was were be been being to from of in on for by with as at it this that these those i you we they he she me my your our their what which who when where why how do does did can could would should may might must please tell find about have has had get much many any'.split())


def tokens(text):
    return [t for t in re.findall(r'[a-z0-9]+', text.lower()) if t not in STOP and (len(t)>1 or t.isdigit())]


class VectorStore:
    def __init__(self, mode='offline'):
        self.mode = mode
        self.chunks: list[Chunk] = []
        self.vectors = None
        self.vectorizer = None

    def __len__(self):
        return len(self.chunks)

    @staticmethod
    def normalise(values):
        m = np.asarray(values, dtype=np.float64)
        if m.ndim != 2 or not m.shape[1] or m.shape[1] > 4096 or not np.isfinite(m).all():
            raise ValueError('Invalid embedding matrix.')
        norms = np.linalg.norm(m, axis=1, keepdims=True)
        if not np.isfinite(norms).all() or (norms == 0).any():
            raise ValueError('Invalid embedding norm.')
        return m / norms

    def add(self, chunks, embed_fn=None):
        if not chunks:
            return
        combined = self.chunks + list(chunks)
        if len(combined)>800:
            raise ValueError('Maximum 800 chunks per session.')
        if self.mode == 'offline':
            vectorizer = TfidfVectorizer(tokenizer=tokens, token_pattern=None, lowercase=False, max_features=20000, ngram_range=(1,2))
            try:
                vectors = vectorizer.fit_transform([c.text for c in combined])
            except ValueError:
                raise ValueError('No searchable English terms found.') from None
            self.vectorizer, self.vectors = vectorizer, vectors
        else:
            if embed_fn is None:
                raise ValueError('Embedding service required.')
            new = self.normalise(embed_fn([c.text for c in chunks]))
            if len(new) != len(chunks):
                raise ValueError('Embedding count mismatch.')
            self.vectors = new if self.vectors is None else np.vstack([self.vectors,new])
        self.chunks = combined

    def search(self, query, top_k=4):
        if not 1 <= top_k <= 8:
            raise ValueError('top_k must be 1–8.')
        if not self.chunks:
            return []
        if self.mode=='offline':
            q = self.vectorizer.transform([query])
            scores = (self.vectors @ q.T).toarray().ravel()
        else:
            q = self.normalise([query])[0]
            if q.shape[0] != self.vectors.shape[1]:
                raise ValueError('Query embedding dimension mismatch.')
            scores = self.vectors @ q
        # Stable ordering and positive lexical similarity. Semantic threshold is heuristic.
        floor = .08 if self.mode=='offline' else .45
        best = np.argsort(-scores, kind='stable')[:top_k]
        return [(self.chunks[i],float(scores[i])) for i in best if scores[i]>=floor]

    def sources(self):
        return sorted({c.source for c in self.chunks})
