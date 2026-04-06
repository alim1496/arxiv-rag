"""
Fetches ArXiv abstracts on ML/AI topics using the ArXiv API
and saves them to data/papers.json
"""

import requests
import json
import os
import xml.etree.ElementTree as ET
import time

OUTPUT = os.path.join(os.path.dirname(__file__), 'papers.json')

QUERIES = [
    'machine learning',
    'deep learning',
    'natural language processing',
    'reinforcement learning',
    'computer vision',
    'large language models',
    'graph neural networks',
    'transformer architecture',
]

NS = '{http://www.w3.org/2005/Atom}'


def _elem_text(elem: ET.Element | None, *, collapse_ws: bool = True) -> str:
    if elem is None or elem.text is None:
        return ''
    s = elem.text.strip()
    return s.replace('\n', ' ') if collapse_ws else s


def fetch(query: str, max_results: int = 60) -> list:
    url = (
        f"http://export.arxiv.org/api/query"
        f"?search_query=cat:cs.LG+AND+all:{query.replace(' ', '+')}"
        f"&start=0&max_results={max_results}&sortBy=submittedDate&sortOrder=descending"
    )
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()

    root = ET.fromstring(resp.text)
    papers = []
    for entry in root.findall(f'{NS}entry'):
        title = _elem_text(entry.find(f'{NS}title'))
        summary = _elem_text(entry.find(f'{NS}summary'))
        link = _elem_text(entry.find(f'{NS}id'), collapse_ws=False)
        authors = [
            _elem_text(a.find(f'{NS}name'), collapse_ws=False)
            for a in entry.findall(f'{NS}author')
        ]
        papers.append({
            'title':   title,
            'authors': authors[:3],
            'abstract': summary,
            'url':     link,
        })
    return papers


def main():
    all_papers = {}
    for q in QUERIES:
        print(f"Fetching: {q}...")
        papers = fetch(q, max_results=60)
        for p in papers:
            all_papers[p['url']] = p  # deduplicate by URL
        time.sleep(3)  # respect ArXiv rate limit

    papers_list = list(all_papers.values())
    with open(OUTPUT, 'w', encoding='utf-8') as f:
        json.dump(papers_list, f, indent=2, ensure_ascii=False)

    print(f"\nSaved {len(papers_list)} unique papers to {OUTPUT}")


if __name__ == '__main__':
    main()
