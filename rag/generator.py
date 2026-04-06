"""
LLM answer synthesis using Ollama.
Takes retrieved paper abstracts as context and generates a grounded answer.
"""

import ollama

MODEL = "qwen2.5"


def build_context(papers: list[dict]) -> str:
    parts = []
    for i, p in enumerate(papers, 1):
        authors = ', '.join(p['authors']) if p['authors'] else 'Unknown'
        parts.append(
            f"[{i}] {p['title']}\n"
            f"Authors: {authors}\n"
            f"Abstract: {p['abstract']}"
        )
    return "\n\n".join(parts)


def generate(question: str, papers: list[dict]) -> str:
    if not papers:
        return "No relevant papers found for your question. Try rephrasing or using different keywords."

    context = build_context(papers)

    prompt = f"""You are a research assistant. Answer the question below using ONLY the provided paper abstracts as your source.

Guidelines:
- Base your answer strictly on the provided abstracts.
- Cite papers by their number in brackets, e.g. [1], [2].
- If the abstracts do not contain enough information, say so clearly.
- Be concise and informative.

--- CONTEXT ---
{context}

--- QUESTION ---
{question}

--- ANSWER ---"""

    response = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    text = response.message.content or ""
    return text.strip()
