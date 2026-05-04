# entity.py — Grameen Assistant v8.2
# Three-tier entity detection: exact → fuzzy → embedding, with disambiguation.

import difflib
from typing import Optional

from config import ENTITY_FUZZY_CUTOFF, ENTITY_EMBED_CUTOFF, ENTITY_CONTEXT_BOOST
from indexing import tokenize


def build_entity_index(documents):
    ENTITY_INDEX: dict = {}
    ALIAS_INDEX:  dict = {}
    for doc in documents:
        ENTITY_INDEX[doc["organization_name"].lower()] = doc
        for alias in doc.get("aliases", []):
            ALIAS_INDEX[alias.lower()] = doc

    SORTED_ENTITIES = sorted(ENTITY_INDEX.items(), key=lambda x: -len(x[0]))
    SORTED_ALIASES  = sorted(ALIAS_INDEX.items(),  key=lambda x: -len(x[0]))
    ALL_KNOWN_NAMES = list(ENTITY_INDEX.keys()) + list(ALIAS_INDEX.keys())

    return ENTITY_INDEX, ALIAS_INDEX, SORTED_ENTITIES, SORTED_ALIASES, ALL_KNOWN_NAMES


def _exact_entity_match(q, SORTED_ENTITIES, SORTED_ALIASES, ENTITY_INDEX):
    found, spans = {}, []

    def _overlaps(s, e):
        return any(a < e and s < b for a, b in spans)

    for name, doc in SORTED_ENTITIES:
        idx = q.find(name)
        if idx != -1 and not _overlaps(idx, idx+len(name)):
            found[doc["organization_name"]] = doc
            spans.append((idx, idx+len(name)))

    for alias, doc in SORTED_ALIASES:
        idx = q.find(alias)
        if idx != -1 and doc["organization_name"] not in found and not _overlaps(idx, idx+len(alias)):
            found[doc["organization_name"]] = doc
            spans.append((idx, idx+len(alias)))

    return list(found.values())


def _fuzzy_entity_match(q, ALL_KNOWN_NAMES, ENTITY_INDEX, ALIAS_INDEX):
    words  = q.split()
    ngrams = set()
    for n in range(2, min(5, len(words)+1)):
        for i in range(len(words)-n+1):
            ngrams.add(" ".join(words[i:i+n]))
    for w in words:
        ngrams.add(w)

    best_score: dict = {}
    for gram in ngrams:
        for name in ALL_KNOWN_NAMES:
            score = difflib.SequenceMatcher(None, gram, name).ratio()
            doc   = ENTITY_INDEX.get(name) or ALIAS_INDEX.get(name)
            if doc is None:
                continue
            oname = doc["organization_name"]
            if score > best_score.get(oname, 0):
                best_score[oname] = score

    return [
        (s, ENTITY_INDEX[n.lower()])
        for n, s in sorted(best_score.items(), key=lambda x: -x[1])
        if s >= ENTITY_FUZZY_CUTOFF
    ]


def _embed_entity_match(q, org_name_embeddings, embed_model):
    if embed_model is None:
        return []
    import numpy as np
    q_emb  = embed_model.encode([q], normalize_embeddings=True)[0]
    scored = []
    for org_name, org_emb in org_name_embeddings.items():
        sim = float(np.dot(q_emb, org_emb))
        if sim >= ENTITY_EMBED_CUTOFF:
            scored.append((sim, org_emb))  # placeholder; replaced below
    # rebuild with actual docs
    from embeddings import EMBED_AVAILABLE
    scored = []
    for org_name, org_emb in org_name_embeddings.items():
        sim = float(np.dot(q_emb, org_emb))
        if sim >= ENTITY_EMBED_CUTOFF:
            scored.append((sim, org_name))
    scored.sort(reverse=True, key=lambda x: x[0])
    return scored


def _context_overlap(query_tokens, doc):
    org_tokens: set = set()
    for svc in doc.get("services", []):
        org_tokens.update(svc.get("intent_tokens", []))
        org_tokens.update(svc.get("problem_tags",  []))
    org_tokens.update(tokenize(doc.get("description", "")))
    org_tokens.update(tokenize(doc.get("organization_name", "")))
    if not org_tokens:
        return 0.0
    hits = sum(1 for t in query_tokens if t in org_tokens)
    return hits / len(query_tokens) if query_tokens else 0.0


def _disambiguate(candidates, query, query_tokens):
    if len(candidates) <= 1:
        return [doc for _, doc in candidates]

    scored = []
    for match_score, doc in candidates:
        ctx      = _context_overlap(query_tokens, doc)
        combined = match_score + ENTITY_CONTEXT_BOOST * ctx
        scored.append((combined, doc))
    scored.sort(key=lambda x: -x[0])

    top_score    = scored[0][0]
    second_score = scored[1][0] if len(scored) > 1 else 0.0
    gap          = top_score - second_score

    if gap >= 0.15:
        return [scored[0][1]]
    return [doc for _, doc in scored if scored[0][0] - _ < 0.15]


def build_extractor(documents, org_name_embeddings, embed_model):
    ENTITY_INDEX, ALIAS_INDEX, SORTED_ENTITIES, SORTED_ALIASES, ALL_KNOWN_NAMES = build_entity_index(documents)

    def extract_orgs(query: str, debug: bool = False, multi: bool = False):
        q        = query.strip().lower()
        q_tokens = tokenize(q)

        # Tier 1: exact
        orgs = _exact_entity_match(q, SORTED_ENTITIES, SORTED_ALIASES, ENTITY_INDEX)
        if orgs:
            if multi and len(orgs) < 2:
                fuzzy_candidates = _fuzzy_entity_match(q, ALL_KNOWN_NAMES, ENTITY_INDEX, ALIAS_INDEX)
                extra = [doc for _, doc in fuzzy_candidates
                         if doc["organization_name"] not in {o["organization_name"] for o in orgs}]
                orgs = orgs + extra[:2]
            return orgs, "exact"

        # Tier 2: fuzzy
        fuzzy_candidates = _fuzzy_entity_match(q, ALL_KNOWN_NAMES, ENTITY_INDEX, ALIAS_INDEX)
        if fuzzy_candidates:
            if multi:
                selected = [doc for _, doc in fuzzy_candidates]
            else:
                selected = _disambiguate(fuzzy_candidates, q, q_tokens)
            return selected, "fuzzy"

        # Tier 3: embedding
        if embed_model is not None:
            import numpy as np
            q_emb  = embed_model.encode([q], normalize_embeddings=True)[0]
            scored = []
            for org_name, org_emb in org_name_embeddings.items():
                sim = float(np.dot(q_emb, org_emb))
                if sim >= ENTITY_EMBED_CUTOFF:
                    scored.append((sim, ENTITY_INDEX.get(org_name.lower())))
            scored = [(s, d) for s, d in scored if d is not None]
            scored.sort(reverse=True, key=lambda x: x[0])
            if scored:
                if multi:
                    selected = [doc for _, doc in scored]
                else:
                    selected = _disambiguate(scored, q, q_tokens)
                return selected, "embedding"

        return [], "none"

    return extract_orgs
