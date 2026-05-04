# indexing.py — Grameen Assistant v8.2
# BM25 index and TF-IDF / OOD detection utilities.

import math
import re
from collections import defaultdict, Counter

from config import STOPWORDS, OOD_TFIDF_THRESHOLD, SEMANTIC_OOD_THRESHOLD, OOD_HARD_SEM_THRESHOLD


# ── Tokenizer ──────────────────────────────────────────────────────────────────

# Intent-bearing verbs that signal what the user wants to DO
_INTENT_VERBS = {
    "build", "create", "develop", "make", "start", "open",
    "buy", "purchase", "sell", "repair", "fix", "grow",
    "apply", "get", "need", "want", "find", "contact",
}

def tokenize(text: str) -> list:
    """
    Returns a flat list of tokens WITH repetition used as weighting.
    Nouns/key terms appear 3x, intent verbs 2x, regular tokens 1x.
    Synonym expansions are added at noun weight.
    This means BM25 naturally scores noun-rich matches higher.
    """
    from config import QUERY_SYNONYMS
    raw_tokens = re.findall(r"[a-z0-9]+", text.lower())

    # Detect noun-like tokens: not stopwords, not short, not pure verbs
    weighted = []
    for t in raw_tokens:
        if t in STOPWORDS or len(t) <= 1:
            continue

        # Synonym expansion — add canonical form
        canonical = QUERY_SYNONYMS.get(t)

        if t in _INTENT_VERBS:
            # Intent verbs: moderate weight (2x)
            weighted.extend([t, t])
            if canonical:
                weighted.extend([canonical, canonical])
        else:
            # Content nouns: high weight (3x)
            weighted.extend([t, t, t])
            if canonical:
                weighted.extend([canonical, canonical, canonical])

    return weighted


def tokenize_query(text: str) -> list:
    """
    Smarter query tokenizer: uses noun-phrase detection to weight
    the most important terms highest.
    Splits multi-word input into bigrams + unigrams and weights
    the longest meaningful spans most.
    """
    from config import QUERY_SYNONYMS

    words = re.findall(r"[a-z0-9]+", text.lower())
    content_words = [w for w in words if w not in STOPWORDS and len(w) > 1]

    weighted = []

    # Bigrams (adjacent content word pairs) — often capture intent better
    for i in range(len(content_words) - 1):
        bigram = content_words[i] + " " + content_words[i+1]
        canonical = QUERY_SYNONYMS.get(bigram)
        if canonical:
            weighted.extend([canonical] * 4)

    # Unigrams with weights
    for t in content_words:
        canonical = QUERY_SYNONYMS.get(t)
        if t in _INTENT_VERBS:
            weighted.extend([t, t])
            if canonical:
                weighted.extend([canonical, canonical])
        else:
            weighted.extend([t, t, t])
            if canonical:
                weighted.extend([canonical, canonical, canonical])

    return weighted


# ── BM25 ──────────────────────────────────────────────────────────────────────

class BM25:
    def __init__(self, chunks, k1=1.5, b=0.75):
        self.chunks = chunks
        self.k1 = k1
        self.b  = b
        tokenized  = [tokenize(c.text) for c in chunks]
        self.N     = len(chunks)
        self.avgdl = sum(len(t) for t in tokenized) / max(self.N, 1)
        self.tf    = [Counter(toks) for toks in tokenized]
        self.df    = defaultdict(int)
        for toks in tokenized:
            for t in set(toks):
                self.df[t] += 1

    def idf(self, term):
        df = self.df.get(term, 0)
        return math.log((self.N - df + 0.5) / (df + 0.5) + 1)

    def score(self, query_tokens, doc_idx):
        tf_doc = self.tf[doc_idx]
        dl     = sum(tf_doc.values())
        norm   = self.k1 * (1 - self.b + self.b * dl / max(self.avgdl, 1))
        s = 0.0
        for t in query_tokens:
            f = tf_doc.get(t, 0)
            if f:
                s += self.idf(t) * (f * (self.k1 + 1)) / (f + norm)
        return s

    def get_scores(self, query_tokens):
        return [self.score(query_tokens, i) for i in range(self.N)]


# ── TF-IDF document index ─────────────────────────────────────────────────────

def _doc_to_text(d):
    parts = [
        d.get("organization_name",""), d.get("description",""),
        " ".join(s.get("name","")+" "+s.get("description","") for s in d.get("services",[])),
        " ".join(p.get("name","")+" "+p.get("description","") for p in d.get("programs",[])),
        " ".join(d.get("keywords",[])),
        " ".join(t for s in d.get("services",[]) for t in s.get("intent_tokens",[])),
    ]
    return " ".join(p for p in parts if p)


def build_tfidf_index(documents):
    corpus_tokens = [tokenize(_doc_to_text(d)) for d in documents]
    N_docs  = len(documents)
    doc_df  = defaultdict(int)
    for toks in corpus_tokens:
        for t in set(toks):
            doc_df[t] += 1
    doc_idf = {t: math.log((N_docs+1)/(v+1))+1 for t, v in doc_df.items()}

    def tfidf_vec(tokens):
        tf = Counter(tokens)
        n  = len(tokens) or 1
        return {t: (c/n)*doc_idf.get(t,1.0) for t, c in tf.items()}

    doc_vectors = [tfidf_vec(t) for t in corpus_tokens]
    return doc_vectors, doc_idf


def cosine(a, b):
    keys = set(a) & set(b)
    if not keys:
        return 0.0
    dot  = sum(a[k]*b[k] for k in keys)
    return dot / (
        math.sqrt(sum(v*v for v in a.values()))
        * math.sqrt(sum(v*v for v in b.values())) + 1e-9
    )


# ── OOD detection ─────────────────────────────────────────────────────────────

def build_ood_detector(doc_vectors, documents, all_chunk_embeddings, embed_model):
    """Returns is_in_domain(query: str) -> bool closure."""

    def _semantic_max_sim(query: str) -> float:
        if embed_model is None or all_chunk_embeddings is None:
            return 1.0
        import numpy as np
        q_emb = embed_model.encode([query], normalize_embeddings=True)[0]
        sims  = all_chunk_embeddings @ q_emb
        return float(sims.max())

    def _tfidf_max_sim(query: str) -> float:
        from indexing import tokenize, cosine
        q_vec = _tfidf_vec_local(query)
        return max((cosine(q_vec, dv) for dv in doc_vectors), default=0.0)

    def _tfidf_vec_local(query: str):
        from collections import Counter
        # tokenize_query uses weighted noun-priority tokenization
        tokens = tokenize_query(query.lower())
        tf = Counter(tokens)
        n  = len(tokens) or 1
        return {t: c/n for t, c in tf.items()}

    def is_in_domain(query: str) -> bool:
        q_vec     = _tfidf_vec_local(query)
        tfidf_sim = max((cosine(q_vec, dv) for dv in doc_vectors), default=0.0)

        # Always run semantic check — it is the more reliable gate
        sem_sim = _semantic_max_sim(query)

        # Pass if EITHER gate is confident enough
        if tfidf_sim >= OOD_TFIDF_THRESHOLD:
            return sem_sim >= SEMANTIC_OOD_THRESHOLD

        # TF-IDF failed but semantic is strong enough -> still in domain
        if sem_sim >= OOD_HARD_SEM_THRESHOLD:
            return True

        return False

    def retrieve_orgs_tfidf(query, top_k=3):
        q_vec  = _tfidf_vec_local(query)
        scored = [(cosine(q_vec, dv), doc) for dv, doc in zip(doc_vectors, documents)]
        scored.sort(reverse=True, key=lambda x: x[0])
        return scored[:top_k]

    return is_in_domain, retrieve_orgs_tfidf, _semantic_max_sim