# rules.py — Grameen Assistant v8.2
# Rule-based answers (contact, org descriptions, comparisons) and the Fact Layer.
# These are deterministic — no LLM involved.

import re


# ── Org description formatter ─────────────────────────────────────────────────

def format_org_description(org):
    hist, services, programs = org.get("history",{}), org.get("services",[]), org.get("programs",[])
    lines = [f"{org['organization_name']}", f"{org.get('description','')}", ""]
    year   = hist.get("established_year", hist.get("founding_year"))
    founder = hist.get("founder")
    if year or founder:
        detail = []
        if founder: detail.append(f"Founded by {founder}")
        if year:    detail.append(f"established in {year}")
        lines.append(", ".join(detail) + ".")
    if services:
        cats = sorted({s.get("category","Other") for s in services})
        lines.append(f"Services span: {', '.join(cats)}.")
    if programs:
        lines.append(f"Active programs: {', '.join(p['name'] for p in programs[:3])}.")
    website = org.get("website")
    if website:
        lines.append(f"Website: {website}")
    return "\n".join(lines)


def format_single(chunk):
    svc = chunk.metadata
    if not svc:
        return chunk.text
    return (
        f"{svc.get('name','Service')} — {chunk.org_name}\n"
        f"   {svc.get('description','')}\n"
        f"   Eligibility : {svc.get('eligibility','N/A')}\n"
        f"   How to apply: {svc.get('how_to_access','N/A')}"
    )


# ── Rule-based answer layer ───────────────────────────────────────────────────

def rule_answer(intent, query, orgs):
    q = query.lower()

    if intent == "contact":
        target = orgs if orgs else []
        lines  = []
        for org in target[:2]:
            c = org.get("contact", {})
            lines.append(f"{org['organization_name']}")
            if c.get("phone"):   lines.append(f"  Phone   : {c['phone']}")
            if c.get("email"):   lines.append(f"  Email   : {c['email']}")
            if c.get("address"): lines.append(f"  Address : {c['address']}")
            lines.append("")
        return "\n".join(lines) if lines else None

    if intent == "org_info" and orgs:
        org  = orgs[0]
        hist = org.get("history", {})
        if re.search(r"\b(who founded|founder|who started|who created|who established)\b", q):
            return f"{org['organization_name']} was founded by {hist.get('founder','N/A')}."
        if re.search(r"\b(when|year).*(founded|established|started)\b", q):
            year = hist.get("established_year", hist.get("founding_year","Unknown"))
            return f"{org['organization_name']} was established in {year}."
        if re.search(r"\bcompare\b|\bdifference between\b", q):
            targets = orgs[:2] if len(orgs) >= 2 else orgs[:1]
            if not targets:
                return None
            lines = ["Comparison:\n"]
            for o in targets:
                h    = o.get("history", {})
                svcs = o.get("services", [])
                cats = sorted({s.get("category","Other") for s in svcs})
                lines += [
                    f"• {o['organization_name']}",
                    f"  Founded  : {h.get('established_year', h.get('founding_year','N/A'))}",
                    f"  Focus    : {o.get('description','')[:140]}",
                    f"  Services : {', '.join(cats) if cats else 'N/A'}",
                    f"  Website  : {o.get('website','N/A')}",
                    "",
                ]
            if len(targets) == 1:
                lines.append("(Only one organization matched — try naming both explicitly.)")
            return "\n".join(lines)

    return None


# ── Fact layer ────────────────────────────────────────────────────────────────

def detect_fact_intent(query: str) -> bool:
    q = query.lower()
    fact_patterns = [
        r"\b(contact details|contact info|contact information|contact number|contact address)\b",
        r"\bphone\b", r"\btelephone\b", r"\bcall\b",
        r"\bemail\b", r"\be-mail\b",
        r"\bwebsite\b",
        r"\baddress\b",
        r"\bfounder\b", r"\bfounded\b", r"\bwho (started|created|established)\b",
        r"\bceo\b", r"\bmd\b", r"\bmanaging director\b",
    ]
    return any(re.search(p, q) for p in fact_patterns)


def extract_fact_fields(query: str) -> list:
    q = query.lower()
    if re.search(r"\bcontact(s)?\b", q):
        return ["phone", "email", "address"]
    field_map = {
        "phone":   [r"\bphone\b", r"\btelephone\b", r"\bcall\b"],
        "email":   [r"\bemail\b", r"\be-mail\b"],
        "website": [r"\bwebsite\b"],
        "address": [r"\baddress\b"],
        "founder": [r"\bfounder\b", r"\bfounded\b", r"\bwho (started|created|established)\b"],
        "md":      [r"\bmd\b", r"\bceo\b", r"\bmanaging director\b"],
    }
    fields = []
    for field, patterns in field_map.items():
        if any(re.search(p, q) for p in patterns):
            fields.append(field)
    return list(set(fields))


def format_fact_output(org: dict, fields: list) -> str:
    name    = org.get("organization_name", "Unknown Organization")
    contact = org.get("contact", {})
    history = org.get("history", {})
    labels  = {"phone":"Phone","email":"Email","address":"Address",
                "website":"Website","founder":"Founder","md":"MD/CEO"}
    lines   = [name]
    for f in fields:
        label = labels.get(f, f.upper())
        if f in ("phone", "email", "address"):
            value = contact.get(f)
        elif f == "founder":
            value = history.get("founder")
        elif f == "md":
            value = org.get("md") or org.get("managing_director")
        else:
            value = org.get(f)
        lines.append(f"{label:10}: {value if value else 'Not available'}")
    return "\n".join(lines)


def get_fact_answer(query: str, extract_orgs) -> dict:
    if not detect_fact_intent(query):
        return {"handled": False}
    orgs, entity_tier = extract_orgs(query)
    if not orgs:
        return {"handled": True, "answer": "Which organization are you referring to?",
                "mode": "fact:clarify", "debug": {"reason": "no_entity"}}
    if len(orgs) > 1:
        names = [o["organization_name"] for o in orgs[:3]]
        return {"handled": True, "answer": f"Did you mean: {', '.join(names)}?",
                "mode": "fact:clarify", "debug": {"reason": "multiple_entities"}}
    org    = orgs[0]
    fields = extract_fact_fields(query)
    if not fields:
        return {"handled": False}
    return {
        "handled": True,
        "answer": format_fact_output(org, fields),
        "mode":   f"fact:{entity_tier}",
        "debug":  {"entity": org["organization_name"], "fields": fields},
    }