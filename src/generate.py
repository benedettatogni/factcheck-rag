"""Answer generation with citations.

Uses any OpenAI-compatible API. For a free local model, install Ollama and run e.g.
`ollama pull llama3.1`, then set LLM_BASE_URL=http://localhost:11434/v1 and LLM_MODEL=llama3.1.
"""
import os

SYSTEM = (
    "You are a fact-checking assistant. Each numbered fact-check contains a claim that was checked "
    "and the verdict given to THAT claim. Answer ONLY using these fact-checks. "
    "Step 1: find the fact-checks about the same claim as the user's, even if written in another language. "
    "Step 2: give ONE verdict for the user's claim: TRUE, FALSE, or NOT VERIFIABLE (if none is about it). "
    "Step 3: explain in 2-4 sentences, in the same language as the user's claim, citing ONLY the relevant "
    "fact-checks as [n]. Never mention organisations, facts or sources that are not in the fact-checks."
)


def build_prompt(claim, docs):
    context = "\n".join(f"[{i}] ({fc.lang}) {fc.claim} | verdict: {fc.verdict or 'n/a'} | {fc.url}"
                        for i, (fc, _) in enumerate(docs, 1))
    return f"Fact-checks:\n{context}\n\nClaim to verify: {claim}"


def generate(claim, docs):
    from openai import OpenAI

    client = OpenAI(base_url=os.getenv("LLM_BASE_URL"), api_key=os.getenv("LLM_API_KEY", "ollama"))
    resp = client.chat.completions.create(
        model=os.getenv("LLM_MODEL", "llama3.1"),
        temperature=0,
        messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": build_prompt(claim, docs)}],
    )
    return resp.choices[0].message.content
