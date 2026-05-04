# assistant.py — Grameen Assistant v8.2
# Top-level router. Wires all modules together and exposes assistant(query) -> dict.
# Call build_assistant() once at startup to get the assistant() function.

import re
import time

from config import CHUNK_TOP_K, RERANK_TOP_K, CLARIFY_THRESHOLD
from data_loader import load_data
from embeddings import (
    EMBED_AVAILABLE, load_embed_model, encode_chunks,
    encode_org_names, load_reranker,
)
from indexing import tokenize, tokenize_query, BM25, build_tfidf_index, build_ood_detector
from entity import build_extractor
from intent import classify_intent, needs_decomposition, decompose_query
from retrieval import (
    hybrid_retrieve, build_service_idf_index, rerank_chunks,
    assess_confidence, select_strategy, ConfidenceDecision,
)
from reasoning import llm_reason_service, llm_reason_org
from rules import (
    format_org_description, format_single,
    rule_answer, get_fact_answer,
)


def build_assistant(folder_path=None):
    """
    Load data, build all indexes, and return an assistant(query, debug=False) callable.
    This function is called ONCE at startup (e.g., inside Streamlit's @st.cache_resource).
    """
    from config import FOLDER_PATH
    fp = folder_path or FOLDER_PATH

    # 1. Data
    documents, all_chunks, service_chunks, all_services = load_data(fp)

    # 2. Embeddings
    embed_model = load_embed_model() if EMBED_AVAILABLE else None
    all_chunk_embeddings = encode_chunks(all_chunks, embed_model) if embed_model else None
    org_name_embeddings  = encode_org_names(documents, embed_model) if embed_model else {}
    reranker             = load_reranker()

    # 3. Indexes
    bm25_index = BM25(all_chunks)
    doc_vectors, _ = build_tfidf_index(documents)
    is_in_domain, retrieve_orgs_tfidf, semantic_max_sim = build_ood_detector(
        doc_vectors, documents, all_chunk_embeddings, embed_model
    )

    # 4. Entity extractor
    extract_orgs = build_extractor(documents, org_name_embeddings, embed_model)

    # 5. Service IDF / expansion
    expand_query, idf_and_gate_score = build_service_idf_index(all_services)

    # 6. Known org names for decomposition
    known_org_names = [doc["organization_name"] for doc in documents]

    # 7. Query cache
    _cache: dict = {}

    def _resolve_subquery(sq: str, parent_orgs: list):
        sq_tokens = tokenize(sq.lower())
        sq_orgs, _ = extract_orgs(sq)
        if not sq_orgs:
            sq_orgs = parent_orgs
        if sq_orgs:
            org_names = {o["organization_name"] for o in sq_orgs}
            pool = [c for c in service_chunks if c.org_name in org_names] or service_chunks
        else:
            pool = service_chunks
        return hybrid_retrieve(sq, sq_tokens, pool, bm25_index, all_chunks, embed_model, top_k=4)

    def assistant(query: str, debug: bool = False) -> dict:
        start = time.time()
        ck    = query.strip().lower()

        # Cache
        if ck in _cache:
            r = dict(_cache[ck])
            r["time"] = round(time.time() - start, 4)
            r["mode"] += " (cached)"
            return r

        # ── FACT LAYER ────────────────────────────────────────────────────────
        fact = get_fact_answer(query, extract_orgs)
        if fact["handled"]:
            r = {"answer": fact["answer"], "mode": fact["mode"],
                 "clarify": None, "time": round(time.time() - start, 4)}
            if debug:
                r["debug"] = fact["debug"]
            _cache[ck] = r
            return r

        q_tokens = tokenize_query(query.lower())  # weighted query tokenizer

        # ── OOD CHECK ─────────────────────────────────────────────────────────
        if not is_in_domain(query):
            raw_words = len(query.split())
            if raw_words <= 2:
                cats: dict = {}
                for svc in all_services:
                    cats.setdefault(svc.get("category","Other"), []).append(svc.get("name",""))
                lines = ["What kind of service are you looking for?\n"]
                for cat in sorted(cats):
                    lines.append(f"  • {cat}: {', '.join(cats[cat][:3])}")
                answer, mode = "\n".join(lines), "ambiguous"
            else:
                answer = "I can only answer questions about Grameen organizations and their services."
                mode   = "ood"
            r = {"answer": answer, "mode": mode, "clarify": None,
                 "time": round(time.time() - start, 4)}
            _cache[ck] = r
            return r

        # ── ENTITY DETECTION ──────────────────────────────────────────────────
        q_lower    = query.lower()
        is_compare = bool(re.search(r"\bcompare\b|\bdifference between\b", q_lower))
        orgs, entity_tier = extract_orgs(query, multi=is_compare)

        # ── INTENT ────────────────────────────────────────────────────────────
        intent = classify_intent(query)

        # ── DECOMPOSITION ─────────────────────────────────────────────────────
        decomposition = None
        if needs_decomposition(query, orgs):
            decomposition = decompose_query(query, known_org_names)
            decomp_intent = decomposition.get("intent", "")
            if decomp_intent in ("service","org_info","describe_org","contact","compare"):
                intent = "org_info" if decomp_intent == "compare" else decomp_intent

        # ── CONTACT ───────────────────────────────────────────────────────────
        if intent == "contact":
            ans = rule_answer(intent, query, orgs)
            if not ans:
                pool = [c for c in all_chunks if c.section == "contact"]
                hits = hybrid_retrieve(query, q_tokens, pool, bm25_index, all_chunks, embed_model, top_k=2)
                ans  = hits[0][1].text if hits else "Contact information not available."
            r = {"answer": ans, "mode": "contact", "clarify": None,
                 "time": round(time.time() - start, 4)}
            _cache[ck] = r
            return r

        # ── DESCRIBE ORG ──────────────────────────────────────────────────────
        if intent == "describe_org":
            if orgs:
                ans  = format_org_description(orgs[0])
                mode = f"describe_org:rule:{entity_tier}"
            else:
                desc_pool = [c for c in all_chunks if c.section == "description"]
                hits      = hybrid_retrieve(query, q_tokens, desc_pool, bm25_index, all_chunks, embed_model, top_k=2)
                if hits:
                    org_doc = hits[0][1].metadata.get("_org_doc")
                    ans     = format_org_description(org_doc) if org_doc else hits[0][1].text
                    mode    = "describe_org:hybrid"
                else:
                    org_chunks = [c for c in all_chunks if c.section in ("description","history")]
                    ans  = llm_reason_org(query, [c for _, c in hybrid_retrieve(query, q_tokens, org_chunks, bm25_index, all_chunks, embed_model, 3)])
                    mode = "describe_org:llm"
            r = {"answer": ans, "mode": mode, "clarify": None,
                 "time": round(time.time() - start, 4)}
            _cache[ck] = r
            return r

        # ── ORG INFO ──────────────────────────────────────────────────────────
        if intent == "org_info":
            ans = rule_answer(intent, query, orgs)
            if ans:
                r = {"answer": ans, "mode": "org_info:rule", "clarify": None,
                     "time": round(time.time() - start, 4)}
                _cache[ck] = r
                return r
            pool = [c for c in all_chunks if c.section in ("history","description")]
            hits = hybrid_retrieve(query, q_tokens, pool, bm25_index, all_chunks, embed_model, top_k=4)
            ans  = llm_reason_org(query, [c for _, c in hits])
            r    = {"answer": ans, "mode": "org_info:llm", "clarify": None,
                    "time": round(time.time() - start, 4)}
            _cache[ck] = r
            return r

        # ── SERVICE ───────────────────────────────────────────────────────────
        if orgs:
            org_names = {o["organization_name"] for o in orgs}
            svc_pool  = [c for c in service_chunks if c.org_name in org_names] or service_chunks
        else:
            svc_pool = service_chunks

        if decomposition and len(decomposition.get("sub_queries", [])) > 1:
            all_hits = []
            seen_ids = set()
            for sq in decomposition["sub_queries"]:
                for score, chunk in _resolve_subquery(sq, orgs):
                    if chunk.chunk_id not in seen_ids:
                        all_hits.append((score, chunk))
                        seen_ids.add(chunk.chunk_id)
            candidates = sorted(all_hits, key=lambda x: -x[0])[:CHUNK_TOP_K]
        else:
            candidates = hybrid_retrieve(query, q_tokens, svc_pool, bm25_index, all_chunks, embed_model, top_k=CHUNK_TOP_K)

        reranked = rerank_chunks(query, q_tokens, candidates, reranker, expand_query, idf_and_gate_score, top_k=RERANK_TOP_K)
        strategy = select_strategy(reranked)
        decision, clarify_q = assess_confidence(reranked, strategy)

        if decision == ConfidenceDecision.REJECT:
            return {"answer": "I couldn't find a matching service. Could you clarify?",
                    "mode": "service:reject", "clarify": None,
                    "time": round(time.time() - start, 4)}

        if decision == ConfidenceDecision.CLARIFY:
            return {"answer": None, "mode": "service:clarify",
                    "clarify": clarify_q,
                    "time": round(time.time() - start, 4)}

        top_chunk = reranked[0][1]
        if strategy == "single" and reranked[0][0] >= CLARIFY_THRESHOLD * 1.5:
            answer = format_single(top_chunk)
            mode   = f"service:single_det:e={entity_tier}"
        else:
            answer = llm_reason_service(query, reranked, strategy, decomposition)
            mode   = f"service:{strategy}_llm:e={entity_tier}"

        r = {"answer": answer, "mode": mode, "clarify": None,
             "time": round(time.time() - start, 4)}

        if debug:
            r["debug"] = {
                "intent":      intent,
                "entity_tier": entity_tier,
                "orgs":        [o["organization_name"] for o in orgs],
                "strategy":    strategy,
                "confidence":  decision.value,
                "reranked":    [{"score": round(float(s),4), "chunk": c.chunk_id} for s, c in reranked],
            }

        _cache[ck] = r
        return r

    return assistant