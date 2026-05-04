# retrieval.py — Grameen Assistant v8.2
# Hybrid BM25 + embedding retrieval, reranking, and confidence gating.

import math
from collections import Counter, defaultdict
from enum import Enum

from config import (
    HYBRID_BM25_WEIGHT, HYBRID_EMBED_WEIGHT, CHUNK_TOP_K, RERANK_TOP_K,
    CE_ABSOLUTE_FLOOR, IDF_ABSOLUTE_FLOOR,
    HARD_REJECT_THRESHOLD, CLARIFY_THRESHOLD, HIGH_CONF_GAP_RATIO,
)
from indexing import tokenize


# ── Hybrid retrieval ──────────────────────────────────────────────────────────

def _embed_scores(query, chunk_pool, embed_model):
    if embed_model is None:
        return {}
    import numpy as np
    q_emb = embed_model.encode([query], normalize_embeddings=True)[0]
    return {c.chunk_id: float(np.dot(q_emb, c.embedding))
            for c in chunk_pool if c.embedding is not None}


def _bm25_scores(query_tokens, chunk_pool, bm25_index, all_chunks):
    chunk_id_to_idx = {c.chunk_id: i for i, c in enumerate(all_chunks)}
    return {c.chunk_id: bm25_index.score(query_tokens, chunk_id_to_idx[c.chunk_id])
            for c in chunk_pool if c.chunk_id in chunk_id_to_idx}


def _rrf_fusion(bm25_sc, embed_sc, chunks_by_id, k=60):
    all_ids     = set(bm25_sc) | set(embed_sc)
    bm25_ranked = {cid: i+1 for i, (cid,_) in enumerate(sorted(bm25_sc.items(), key=lambda x:-x[1]))}
    emb_ranked  = {cid: i+1 for i, (cid,_) in enumerate(sorted(embed_sc.items(), key=lambda x:-x[1]))}
    rrf = {}
    for cid in all_ids:
        r_b = bm25_ranked.get(cid, len(bm25_ranked)+1)
        r_e = emb_ranked.get(cid, len(emb_ranked)+1)
        rrf[cid] = (HYBRID_BM25_WEIGHT*(1/(k+r_b)) + HYBRID_EMBED_WEIGHT*(1/(k+r_e)))
    return [(s, chunks_by_id[cid])
            for cid, s in sorted(rrf.items(), key=lambda x:-x[1])
            if cid in chunks_by_id]


def hybrid_retrieve(query, query_tokens, chunk_pool, bm25_index, all_chunks, embed_model, top_k=CHUNK_TOP_K):
    chunks_by_id = {c.chunk_id: c for c in chunk_pool}
    bm25_sc  = _bm25_scores(query_tokens, chunk_pool, bm25_index, all_chunks)
    embed_sc = _embed_scores(query, chunk_pool, embed_model)
    if not embed_sc:
        ranked = sorted(bm25_sc.items(), key=lambda x:-x[1])
        return [(s, chunks_by_id[cid]) for cid, s in ranked[:top_k] if cid in chunks_by_id]
    return _rrf_fusion(bm25_sc, embed_sc, chunks_by_id)[:top_k]


# ── IDF scoring helpers ────────────────────────────────────────────────────────

def build_service_idf_index(all_services):
    from config import QUERY_SYNONYMS

    # Pre-build reverse map: canonical → all query words that map to it
    # e.g. {"loan": ["credit","borrow","fund",...]}
    CANONICAL_TO_VARIANTS: dict = {}
    for variant, canonical in QUERY_SYNONYMS.items():
        CANONICAL_TO_VARIANTS.setdefault(canonical, set()).add(variant)

    intent_token_freq: Counter = Counter()
    for svc in all_services:
        for tok in set(svc.get("intent_tokens", [])):
            intent_token_freq[tok] += 1
    N_SERVICES = len(all_services)

    TOKEN_TO_CLUSTER: dict = {}
    CLUSTER_TOKENS:   dict = defaultdict(set)
    token_to_tags:    dict = defaultdict(set)
    tag_index:        dict = defaultdict(set)

    for idx, svc in enumerate(all_services):
        tags = set(svc.get("problem_tags", []))
        for tag in tags:
            tag_index[tag].add(idx)
        for tok in svc.get("intent_tokens", []):
            token_to_tags[tok].update(tags)
        for canonical, variants in svc.get("synonyms", {}).items():
            cid       = canonical.lower().strip()
            all_forms = {cid} | {v.strip().lower() for v in variants}
            CLUSTER_TOKENS[cid].update(all_forms)
            for form in all_forms:
                TOKEN_TO_CLUSTER[form] = cid
                token_to_tags[form].update(tags)

    def intent_idf(token):
        freq = intent_token_freq.get(token, 1)
        return math.log((N_SERVICES+1)/(freq+1)) + 1

    def expand_query(tokens: list) -> list:
        expanded = set(tokens)

        # Tier 1: expand via JSON synonym clusters (service-level synonyms)
        for tok in tokens:
            cid = TOKEN_TO_CLUSTER.get(tok)
            if cid:
                synonyms = CLUSTER_TOKENS.get(cid, set()) - expanded
                for syn in synonyms:
                    if intent_idf(syn) >= math.log((N_SERVICES+1)/2 + 1):
                        expanded.add(syn)

        # Tier 2: expand via config.py QUERY_SYNONYMS
        # This bridges user vocabulary ("loan","borrow") to JSON intent_tokens
        for tok in list(expanded):
            # forward: user typed variant -> canonical in intent_tokens
            from config import QUERY_SYNONYMS
            canonical = QUERY_SYNONYMS.get(tok)
            if canonical:
                expanded.add(canonical)
            # reverse: tok IS a canonical -> add all user variants so BM25 also picks them up
            variants = CANONICAL_TO_VARIANTS.get(tok, set())
            expanded.update(variants)

        return list(expanded)

    def _query_clusters(tokens):
        return {TOKEN_TO_CLUSTER[t] for t in tokens if t in TOKEN_TO_CLUSTER}

    def idf_and_gate_score(chunk, tokens, expanded):
        svc = chunk.metadata
        if not svc:
            return 0.0
        intent_set = set(svc.get("intent_tokens", []))
        tag_set    = set(svc.get("problem_tags",  []))
        priority   = float(svc.get("priority_weight", 1.0))
        q_set, exp_set = set(tokens), set(expanded)
        extra = exp_set - q_set

        # Also expand intent_set via config QUERY_SYNONYMS (reverse direction)
        # So if intent_tokens has "loan" and user typed "borrow", we still match
        from config import QUERY_SYNONYMS
        expanded_intent = set(intent_set)
        for tok in intent_set:
            # Add all user variants that map TO this intent token
            variants = CANONICAL_TO_VARIANTS.get(tok, set())
            expanded_intent.update(variants)
            # Also if this token maps to something, add that canonical too
            canonical = QUERY_SYNONYMS.get(tok)
            if canonical:
                expanded_intent.add(canonical)

        intent_score  = sum(intent_idf(t) for t in (q_set  & expanded_intent))
        synonym_score = sum(intent_idf(t) for t in (extra  & expanded_intent))
        query_tags: set = set()
        for tok in exp_set:
            query_tags.update(token_to_tags.get(tok, set()))
        tag_hits = len(query_tags & tag_set)
        base     = intent_score*3 + synonym_score*2 + tag_hits*2 + priority
        q_cl     = _query_clusters(expanded)
        svc_cl   = {TOKEN_TO_CLUSTER.get(t) for t in intent_set if t in TOKEN_TO_CLUSTER}
        svc_cl.discard(None)
        coverage = len(q_cl & svc_cl)/len(q_cl) if q_cl else 1.0
        return base * coverage

    return expand_query, idf_and_gate_score


# ── Normalisation ─────────────────────────────────────────────────────────────

def _normalise_scores(raw_scores: list) -> list:
    if not raw_scores:
        return []
    lo, hi = min(raw_scores), max(raw_scores)
    span   = hi - lo
    if span < 1e-9:
        return [0.5] * len(raw_scores)
    return [0.05 + 0.95 * (s - lo) / span for s in raw_scores]


# ── Reranker ──────────────────────────────────────────────────────────────────

def rerank_chunks(query, query_tokens, candidates, reranker, expand_query, idf_and_gate_score, top_k=RERANK_TOP_K):
    if not candidates:
        return []
    chunks = [c for _, c in candidates]

    if reranker is not None:
        pairs  = [(query, c.text) for c in chunks]
        raw_ce = list(reranker.predict(pairs))

        if max(raw_ce) < CE_ABSOLUTE_FLOOR:
            return []

        expanded = expand_query(query_tokens)
        raw_idf  = [idf_and_gate_score(c, query_tokens, expanded) for c in chunks]
        norm_ce  = _normalise_scores(raw_ce)
        norm_idf = _normalise_scores(raw_idf)
        blended  = [0.70*ce + 0.30*idf for ce, idf in zip(norm_ce, norm_idf)]
        reranked = sorted(zip(blended, chunks), key=lambda x: -x[0])
        return [(float(s), c) for s, c in reranked[:top_k]]

    expanded = expand_query(query_tokens)
    raw_idf  = [idf_and_gate_score(c, query_tokens, expanded) for c in chunks]

    if max(raw_idf, default=0.0) < IDF_ABSOLUTE_FLOOR:
        return []

    norm_idf = _normalise_scores(raw_idf)
    reranked = sorted(zip(norm_idf, chunks), key=lambda x: -x[0])
    return [(float(s), c) for s, c in reranked[:top_k]]


# ── Confidence gating ─────────────────────────────────────────────────────────

class ConfidenceDecision(Enum):
    ANSWER  = "answer"
    CLARIFY = "clarify"
    REJECT  = "reject"


def _is_coherent_cluster(reranked) -> bool:
    if len(reranked) < 2:
        return False
    orgs   = [c.org_name for _, c in reranked[:3]]
    scores = [s for s, _ in reranked[:3]]
    return (len(set(orgs)) == 1
            and (scores[0] - scores[-1]) < 0.20
            and scores[0] >= CLARIFY_THRESHOLD)


def _generate_clarifying_question(top_chunk):
    if top_chunk.section == "service":
        svc = top_chunk.metadata
        org = svc.get("_org", "our organizations")
        cat = svc.get("category", "service")
        return (f"I found a {cat.lower()} option from {org} that might help. "
                f"To point you to the best match — are you looking for financing, "
                f"physical goods, a business partnership, or something else?")
    if top_chunk.section == "description":
        return (f"Are you looking for general information about {top_chunk.org_name}, "
                f"or a specific product or service they offer?")
    return ("Could you describe your situation a bit more — "
            "are you a borrower, entrepreneur, or buyer?")


def assess_confidence(reranked, strategy):
    if not reranked:
        return ConfidenceDecision.REJECT, None

    top_score = reranked[0][0]

    if top_score < HARD_REJECT_THRESHOLD:
        return ConfidenceDecision.REJECT, None

    if _is_coherent_cluster(reranked):
        return ConfidenceDecision.ANSWER, None

    if top_score < CLARIFY_THRESHOLD and strategy != "single":
        top_chunk = reranked[0][1]
        clarify_q = _generate_clarifying_question(top_chunk)
        return ConfidenceDecision.CLARIFY, clarify_q

    return ConfidenceDecision.ANSWER, None


def select_strategy(reranked) -> str:
    if not reranked:
        return "no_match"
    if len(reranked) == 1:
        return "single"
    gap_ratio = (reranked[0][0] - reranked[1][0]) / (reranked[0][0] + 1e-9)
    if gap_ratio >= HIGH_CONF_GAP_RATIO:
        return "single"
    orgs = [c.org_name for _, c in reranked[:3]]
    return "multi_related" if len(set(orgs)) == 1 else "multi_options"