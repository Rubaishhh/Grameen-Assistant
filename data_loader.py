# data_loader.py — Grameen Assistant v8.2
# Loads JSON organisation files and converts them into Chunk objects.

import os
import json
from dataclasses import dataclass, field
from typing import Optional

from config import FOLDER_PATH


@dataclass
class Chunk:
    chunk_id  : str
    org_name  : str
    section   : str
    title     : str
    text      : str
    metadata  : dict = field(default_factory=dict)
    embedding : Optional[object] = field(default=None, repr=False)


def _chunks_from_doc(doc: dict) -> list:
    chunks = []
    org    = doc["organization_name"]

    desc = doc.get("description", "")
    if desc:
        chunks.append(Chunk(
            f"{org}::description", org, "description",
            f"{org} — overview", f"{org}. {desc}", {"_org_doc": doc}
        ))

    hist = doc.get("history", {})
    hist_parts = []
    if hist.get("established_year"):  hist_parts.append(f"Founded in {hist['established_year']}")
    if hist.get("founder"):           hist_parts.append(f"by {hist['founder']}")
    if hist.get("founding_context"):  hist_parts.append(hist["founding_context"])
    if hist.get("evolution"):         hist_parts.append(hist["evolution"])
    if hist_parts:
        chunks.append(Chunk(
            f"{org}::history", org, "history",
            f"{org} — history",
            f"{org} history. " + ". ".join(hist_parts),
            {"history": hist, "_org_doc": doc}
        ))

    for svc in doc.get("services", []):
        parts = [
            f"{svc.get('name','')} from {org}.",
            svc.get("description", ""),
            f"Eligibility: {svc.get('eligibility','N/A')}",
            f"How to apply: {svc.get('how_to_access','N/A')}",
            " ".join(svc.get("intent_tokens", [])),
            " ".join(svc.get("problem_tags",  [])),
        ]
        svc_copy = dict(svc)
        svc_copy["_org"] = org
        svc_copy["_org_doc"] = doc
        chunks.append(Chunk(
            f"{org}::svc::{svc.get('name','')}",
            org, "service", svc.get("name",""),
            " ".join(p for p in parts if p.strip()), svc_copy
        ))

    for prog in doc.get("programs", []):
        chunks.append(Chunk(
            f"{org}::prog::{prog.get('name','')}",
            org, "program", prog.get("name",""),
            f"{prog.get('name','')} ({org}). {prog.get('description','')}",
            {"program": prog, "_org_doc": doc}
        ))

    contact = doc.get("contact", {})
    if any(contact.values()):
        parts = [f"{org} contact information."]
        if contact.get("phone"):   parts.append(f"Phone: {contact['phone']}")
        if contact.get("email"):   parts.append(f"Email: {contact['email']}")
        if contact.get("address"): parts.append(f"Address: {contact['address']}")
        chunks.append(Chunk(
            f"{org}::contact", org, "contact",
            f"{org} — contact", " ".join(parts),
            {"contact": contact, "_org_doc": doc}
        ))

    return chunks


def load_data(folder_path: str = FOLDER_PATH):
    """Load all JSON files from folder_path and return (documents, all_chunks, service_chunks, all_services)."""
    documents: list[dict] = []
    for fname in sorted(os.listdir(folder_path)):
        if fname.endswith(".json"):
            with open(os.path.join(folder_path, fname), encoding="utf-8") as f:
                documents.append(json.load(f))

    all_chunks: list[Chunk] = []
    for doc in documents:
        all_chunks.extend(_chunks_from_doc(doc))

    service_chunks = [c for c in all_chunks if c.section == "service"]
    all_services   = [c.metadata for c in service_chunks]

    return documents, all_chunks, service_chunks, all_services
