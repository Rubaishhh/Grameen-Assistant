# embeddings.py — Grameen Assistant v8.2
# Loads the sentence-transformer model and encodes all chunks + org names.

import numpy as np

from config import EMBED_MODEL

EMBED_AVAILABLE = False
embed_model = None

try:
    from sentence_transformers import SentenceTransformer, CrossEncoder
    EMBED_AVAILABLE = True
except ImportError:
    pass


def load_embed_model():
    global embed_model, EMBED_AVAILABLE
    if not EMBED_AVAILABLE:
        return None
    embed_model = SentenceTransformer(EMBED_MODEL)
    return embed_model


def encode_chunks(chunks, model):
    """Encode all chunks and store embeddings in-place. Returns ndarray (N, dim)."""
    if model is None:
        return None
    texts = [c.text for c in chunks]
    embs  = model.encode(texts, batch_size=32, show_progress_bar=True, normalize_embeddings=True)
    for chunk, emb in zip(chunks, embs):
        chunk.embedding = emb
    return embs


def encode_org_names(documents, model):
    """Return {org_name: embedding} for all org names and aliases."""
    if model is None:
        return {}
    texts, keys = [], []
    for doc in documents:
        names = [doc["organization_name"]] + doc.get("aliases", [])
        for name in names:
            texts.append(name)
            keys.append(doc["organization_name"])

    embs = model.encode(texts, normalize_embeddings=True)
    result = {}
    for key, emb in zip(keys, embs):
        if key not in result:
            result[key] = emb
    return result


def load_reranker():
    """Load cross-encoder reranker. Returns None if unavailable."""
    if not EMBED_AVAILABLE:
        return None
    try:
        return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    except Exception as e:
        print(f"Cross-encoder unavailable ({e}). IDF scoring used as fallback.")
        return None
