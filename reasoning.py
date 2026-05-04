# reasoning.py — Grameen Assistant v8.2
# LLM-based reasoner (Ollama). Handles single + multi-hop queries with timeout.

import re
from concurrent.futures import ThreadPoolExecutor

from config import LLM_MODEL, LLM_TIMEOUT_SEC, LLM_MAX_WORKERS


REASONER_SYSTEM = """\
You are a helpful assistant for the Grameen ecosystem of organizations in Bangladesh.
Answer based ONLY on the structured context provided. Do not invent facts.
If context is insufficient, say so and ask one targeted question.

Tone: warm, direct, conversational. No bullet-list walls. No filler phrases.
Format: plain prose. Mention specific names, eligibility, and next steps.
Length: 2-4 sentences for simple queries, up to 8 for complex ones.
"""


def _build_context_block(reranked):
    blocks = []
    for rank, (score, chunk) in enumerate(reranked, 1):
        b = [f"[Source {rank}: {chunk.title} ({chunk.org_name})]"]
        if chunk.section == "service":
            svc = chunk.metadata
            b += [
                f"Description : {svc.get('description','N/A')}",
                f"Category    : {svc.get('category','N/A')}",
                f"Eligibility : {svc.get('eligibility','N/A')}",
                f"How to apply: {svc.get('how_to_access','N/A')}",
            ]
        else:
            b.append(chunk.text)
        blocks.append("\n".join(b))
    return "\n\n".join(blocks)


def _strategy_instruction(strategy):
    return {
        "single":        "Explain why this service best fits. Be direct, do not hedge.",
        "multi_related": "Explain how these services complement each other.",
        "multi_options": "Present as clear options. Briefly distinguish them. Ask which fits.",
        "no_match":      "Politely say no match found. Suggest what info would help.",
    }.get(strategy, "Be concise and helpful.")


def _call_llm(messages, max_tokens=400):
    import ollama
    try:
        with ThreadPoolExecutor(max_workers=1) as ex:
            fut = ex.submit(
                ollama.chat,
                model=LLM_MODEL,
                messages=messages,
                options={"num_predict": max_tokens},
            )
            r = fut.result(timeout=LLM_TIMEOUT_SEC)
        return r["message"]["content"].strip()
    except Exception as e:
        return f"[LLM unavailable: {e}]"


def llm_reason_service(query, reranked, strategy, decomposition=None):
    context     = _build_context_block(reranked)
    instruction = _strategy_instruction(strategy)

    if (decomposition
            and decomposition.get("is_multi_hop")
            and len(decomposition.get("sub_queries", [])) > 1):

        sub_queries = decomposition["sub_queries"]

        def _answer_subquery(sq):
            return _call_llm([
                {"role": "system", "content": REASONER_SYSTEM},
                {"role": "user",   "content": f"Context:\n{context}\n\nSub-question: {sq}\nAnswer concisely (1-2 sentences)."},
            ], max_tokens=200)

        with ThreadPoolExecutor(max_workers=LLM_MAX_WORKERS) as pool:
            sub_answers = list(pool.map(_answer_subquery, sub_queries))

        synthesis = (
            f"Original question: {query}\n\nSub-answers:\n"
            + "\n".join(f"- {a}" for a in sub_answers)
            + f"\n\nSynthesize into one response. {instruction}"
        )
        return _call_llm([
            {"role": "system", "content": REASONER_SYSTEM},
            {"role": "user",   "content": synthesis},
        ])

    user_prompt = f"Context:\n{context}\n\nUser question: {query}\n\nInstruction: {instruction}"
    return _call_llm([
        {"role": "system", "content": REASONER_SYSTEM},
        {"role": "user",   "content": user_prompt},
    ])


def llm_reason_org(query, chunks):
    context = _build_context_block([(1.0, c) for c in chunks])
    return _call_llm([
        {"role": "system", "content": REASONER_SYSTEM},
        {"role": "user",   "content": f"Context:\n{context}\n\nQuestion: {query}\n\nAnswer from context only."},
    ])
