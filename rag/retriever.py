"""
BM25-based retriever over ArXiv paper abstracts.
No vector embeddings — pure keyword-based sparse retrieval.
"""

import json
import os
import re
from rank_bm25 import BM25Okapi

PAPERS_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'papers.json')


def tokenize(text: str) -> list[str]:
    """Lowercase and split on non-alphanumeric characters."""
    return re.findall(r'\w+', text.lower())


class Retriever:
    def __init__(self):
        with open(PAPERS_PATH, encoding='utf-8') as f:
            self.papers = json.load(f)

        corpus = [tokenize(p['title'] + ' ' + p['abstract']) for p in self.papers]
        self.bm25 = BM25Okapi(corpus)
        print(f"BM25 index built over {len(self.papers)} papers.")

    def retrieve(self, query: str, top_k: int = 5) -> list[dict]:
        tokens = tokenize(query)
        scores = [float(s) for s in self.bm25.get_scores(tokens)]

        ranked = sorted(
            enumerate(scores),
            key=lambda x: x[1],
            reverse=True
        )[:top_k]

        results = []
        for idx, score in ranked:
            if score > 0:
                p = self.papers[idx]
                results.append({
                    'title':    p['title'],
                    'authors':  p['authors'],
                    'abstract': p['abstract'],
                    'url':      p['url'],
                    'score':    round(score, 3),
                })
        return results
