# intent.py — Grameen Assistant v8.2
# Intent classification and optional query decomposition via LLM.

import re
import json

from config import CONTACT_BUNDLE_PHRASES, DECOMPOSE_MIN_WORDS, LLM_MODEL


INTENT_PATTERNS = [
    ("contact", [
        r"\b(phone|telephone|call|email|e-mail|address|office|location|hq|reach|contact)\b",
        r"\bhow (do|can) (i|we) (reach|contact|find|visit)\b",
    ]),
    ("describe_org", [
        r"\b(what is|what are|tell me about|describe|overview|about)\b",
        r"\b(info|information|detail|details)\b",   # F1 fix
        r"\bwho (is|are)\b(?!.*\b(founded|started|created)\b)",
        r"\b(explain|summarize|summarise|overview of)\b",
        r"\bwhat (does|do).{0,30}\b(do|does|offer|provide)\b",
    ]),
    ("org_info", [
        r"\b(who founded|founder|who started|who created|who established)\b",
        r"\b(when was|year).*(founded|established|started)\b",
        r"\bcompare\b", r"\bdifference between\b",
        r"\b(history|evolution|background|origin)\b",
    ]),
    ("service", []),  # catch-all
]

DECOMPOSE_TRIGGERS = [
    r"\bcompare\b", r"\bboth\b", r"\band also\b",
    r"\bwhat.*(telecom|wing|division|unit|branch)\b",
    r"\bwhich (of|one)",
]


def classify_intent(query: str) -> str:
    q = query.lower()
    if any(phrase in q for phrase in CONTACT_BUNDLE_PHRASES):
        return "contact"
    for intent, patterns in INTENT_PATTERNS:
        if not patterns:
            return intent
        if any(re.search(p, q) for p in patterns):
            return intent
    return "service"


def needs_decomposition(query: str, orgs: list) -> bool:
    if len(query.split()) < DECOMPOSE_MIN_WORDS:
        return False
    q = query.lower()
    if len(orgs) >= 2:
        return True
    if any(re.search(p, q) for p in DECOMPOSE_TRIGGERS):
        return True
    if len(query.split()) > 20:
        return True
    return False


DECOMPOSE_SYSTEM = """\
You are a query analyzer for the Grameen ecosystem assistant.
Given a user query, extract a structured analysis as JSON.
Known organizations: {orgs}.

Return ONLY valid JSON (no extra text, no markdown fences):
{{
  "intent": "service|org_info|describe_org|contact|compare",
  "sub_queries": ["..."],
  "orgs_mentioned": ["..."],
  "constraints": {{"time": null, "scope": null, "specificity": "high|medium|low"}},
  "is_multi_hop": true
}}

intent rules:
- "describe_org"  if user wants general info/overview/details about an org
- "service"       if user wants a specific product, loan, or program
- "org_info"      if user asks about founding, history, comparison
- "contact"       if user wants phone, email, address
sub_queries: decompose into independent answerable sub-questions.
"""

_decompose_cache: dict = {}


def decompose_query(query: str, known_org_names: list) -> dict:
    ck = query.strip().lower()
    if ck in _decompose_cache:
        return _decompose_cache[ck]
    result = _decompose_query_uncached(query, known_org_names)
    _decompose_cache[ck] = result
    return result


def _decompose_query_uncached(query: str, known_org_names: list) -> dict:
    import ollama
    prompt = DECOMPOSE_SYSTEM.format(orgs=", ".join(known_org_names))
    try:
        response = ollama.chat(model=LLM_MODEL, messages=[
            {"role": "system", "content": prompt},
            {"role": "user",   "content": f'User query: "{query}"'},
        ], options={"num_predict": 300})
        text = response["message"]["content"].strip()
        text = re.sub(r"^```(json)?\s*", "", text, flags=re.M)
        text = re.sub(r"\s*```$",         "", text, flags=re.M)
        return json.loads(text)
    except Exception as e:
        return {
            "intent": classify_intent(query),
            "sub_queries": [query],
            "orgs_mentioned": [],
            "is_multi_hop": False,
            "constraints": {"time": None, "scope": None, "specificity": "medium"},
            "_decompose_error": str(e),
        }
