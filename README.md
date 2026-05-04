# 🌾 Grameen Assistant v8.2

A local AI assistant for answering questions about **Grameen ecosystem organizations** in Bangladesh — their services, contacts, history, and comparisons. Built on top of [Ollama](https://ollama.com) (local LLM) with hybrid BM25 + semantic search and a multi-layer decision architecture.

---

## ✨ Features

| Feature | Description |
|---|---|
| **OOD Detection** | Rejects out-of-domain queries (e.g. "best smartphone") instead of hallucinating |
| **Hybrid Retrieval** | Combines BM25 and embedding similarity via RRF fusion |
| **Fact Layer** | Deterministic answers for contacts, founder, website — no LLM cost |
| **Entity Disambiguation** | Three-tier cascade: exact → fuzzy → embedding |
| **Confidence Gating** | Hard reject / clarify / answer zones — never silently answers with low confidence |
| **Multi-hop Decomposition** | Decomposes complex queries, runs parallel LLM sub-queries (F6 latency fix) |
| **Streamlit UI** | Clean chat interface for demos and supervisor reviews |

---

## 🗂 Project Structure

```
grameen_assistant/
│
├── app.py             # Streamlit chat UI — run this to demo
├── assistant.py       # Main router — wires all modules together
│
├── config.py          # All tunable constants (thresholds, model names, paths)
├── data_loader.py     # Loads JSON org files → Chunk objects
├── embeddings.py      # Sentence-transformer + cross-encoder loader
├── indexing.py        # BM25, TF-IDF, OOD detection
├── entity.py          # Three-tier entity detection & disambiguation
├── intent.py          # Intent classification + LLM query decomposition
├── retrieval.py       # Hybrid retrieval, reranking, confidence gating
├── reasoning.py       # LLM-based answer generation (Ollama)
├── rules.py           # Deterministic rule-based answers + Fact Layer
│
├── tests.py           # Full test suite (16 cases, v7 baselines + v8 fixes)
├── requirements.txt   # Python dependencies
│
└── jsons/             # ← YOUR DATA: one JSON file per organization
    ├── grameen_bank.json
    └── ...
```

### What each file does

| File | Responsibility |
|---|---|
| `config.py` | Single source of truth for every threshold, model name, and constant. **Start here when tuning.** |
| `data_loader.py` | Reads org JSON files and converts them into `Chunk` objects (description, history, service, program, contact). |
| `embeddings.py` | Loads `SentenceTransformer` for semantic search and `CrossEncoder` for reranking. Gracefully degrades if not installed. |
| `indexing.py` | Builds the BM25 index, TF-IDF document vectors, and the two-gate OOD detector. |
| `entity.py` | Detects which organization(s) the user is asking about via exact string match, fuzzy (difflib), or embedding similarity. Disambiguates when multiple candidates score similarly. |
| `intent.py` | Classifies query intent into `contact / describe_org / org_info / service` using regex patterns and contact-bundle phrases. Also decomposes complex multi-hop queries via LLM (cached). |
| `retrieval.py` | Hybrid BM25 + embedding retrieval with RRF fusion, cross-encoder reranking, and confidence assessment (reject / clarify / answer). |
| `reasoning.py` | Calls Ollama with a structured context block and a strategy instruction. Parallelises sub-query calls for multi-hop queries. |
| `rules.py` | Deterministic answers for contacts, org descriptions, comparisons, and factual lookups (phone, email, founder, etc.). No LLM involved. |
| `assistant.py` | The main router. Calls all other modules in the right order and returns a `dict` with `answer`, `mode`, `clarify`, `time`, and optional `debug`. |
| `app.py` | Streamlit frontend. Displays chat history, sidebar examples, debug toggle, and mode/time badges. |
| `tests.py` | 16-case test suite covering all v7 baselines and v8 bug fixes. Run with `python tests.py`. |

---
## 🏗️ How it is built — layer by layer

```
┌─────────────────────────────────────────────────────┐
│                     app.py                          │
│             Streamlit chat interface                │
│         (this is what the user sees)                │
└───────────────────┬─────────────────────────────────┘
                    │ every query
                    ▼
┌─────────────────────────────────────────────────────┐
│                  assistant.py                       │
│         Main router — decides what to do            │
│   calls every module below in the right order       │
└──┬──────────────┬──────────────┬────────────────────┘
   │              │              │
   ▼              ▼              ▼
GATE 1         GATE 2         GATE 3
rules.py      indexing.py    retrieval.py
Fact layer    OOD check      Confidence gate
──────────    ──────────     ───────────────
Is this a     Is the query   Is the match
phone/email/  about Grameen  strong enough
founder ask?  at all?        to answer?
Answer now.   If no→reject.  If not→clarify.
   │
   ▼  (passed all 3 gates)
┌──────────────────┐   ┌──────────────────┐
│    entity.py     │   │    intent.py     │
│  WHO is being    │   │  WHAT do they    │
│  asked about?    │   │  want to do?     │
└────────┬─────────┘   └────────┬─────────┘
         └──────────┬───────────┘
                    ▼
┌─────────────────────────────────────────────────────┐
│                  retrieval.py                       │
│     BM25 keyword search  +  embedding similarity    │
│     merged with RRF fusion  →  reranked by CE       │
└───────────────────┬─────────────────────────────────┘
                    │
          ┌─────────┴──────────┐
          ▼                    ▼
      rules.py            reasoning.py
   Simple / clear        Complex / nuanced
   Format directly       Call Llama 3.2
   from JSON data        via Ollama
          └─────────┬──────────┘
                    ▼
            Answer to user

```
## 🚀 Setup from Scratch

### 1. Install Ollama

Ollama runs the LLM locally on your machine.

- **macOS / Linux**: `curl -fsSL https://ollama.com/install.sh | sh`
- **Windows**: Download from [https://ollama.com/download](https://ollama.com/download)

After installing, pull the model:

```bash
ollama pull llama3.2
```

Verify it works:

```bash
ollama run llama3.2 "Say hello"
```

### 2. Clone the repo

```bash
git clone https://github.com/YOUR_USERNAME/grameen-assistant.git
cd grameen-assistant
```

### 3. Create a virtual environment (recommended)

```bash
python -m venv venv

# macOS / Linux
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### 4. Install Python dependencies

```bash
pip install -r requirements.txt
```

> First run will download the `all-MiniLM-L6-v2` (~90 MB) and `ms-marco-MiniLM-L-6-v2` (~80 MB) models automatically.

### 5. Add your JSON data

Place your organisation JSON files in the `jsons/` folder:

```
jsons/
├── grameen_bank.json
├── grameen_telecom.json
└── ...
```

Each file should follow the structure:

```json
{
  "organization_name": "Grameen Bank",
  "aliases": ["GB"],
  "description": "...",
  "history": {
    "established_year": 1983,
    "founder": "Muhammad Yunus",
    "founding_context": "...",
    "evolution": "..."
  },
  "services": [
    {
      "name": "Basic Loan",
      "description": "...",
      "eligibility": "...",
      "how_to_access": "...",
      "category": "Microfinance",
      "intent_tokens": ["loan", "credit"],
      "problem_tags": ["poverty", "income"],
      "priority_weight": 1.0
    }
  ],
  "contact": {
    "phone": "+880-2-...",
    "email": "...",
    "address": "..."
  },
  "website": "https://grameen.com",
  "keywords": ["microfinance", "rural", "bangladesh"]
}
```

### 6. Run the Streamlit app

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

### 7. Run the test suite (optional)

```bash
python tests.py
```

---

## ⚙️ Configuration

All tuneable constants are in `config.py`. Key settings:

| Constant | Default | Effect |
|---|---|---|
| `LLM_MODEL` | `"llama3.2"` | Which Ollama model to use |
| `SEMANTIC_OOD_THRESHOLD` | `0.35` | Higher = stricter OOD rejection |
| `CLARIFY_THRESHOLD` | `0.28` | Below this score → ask clarifying question |
| `HARD_REJECT_THRESHOLD` | `0.12` | Below this → flat rejection |
| `LLM_TIMEOUT_SEC` | `30` | Seconds before LLM call times out |
| `FOLDER_PATH` | `"jsons"` | Path to your organisation JSON files |

---

## 🐛 v8.2 Fixes (vs v7)

| ID | Issue | Fix |
|---|---|---|
| F1 | `"info"` at end of query → routed to service | Simplified regex — no trailing word required |
| F2 | Compare returns only one org | Force fuzzy+embed cascade for compare queries |
| F3 | `"what is AI"` → ambiguous instead of OOD | Switch to raw word count (not stopword-filtered) |
| F4 | `"best smartphone"` → Grameen Distribution | Raised `SEMANTIC_OOD_THRESHOLD` to 0.35 |
| F5 | Vague queries still answered | Added absolute-score pre-gate before normalisation |
| F6 | Latency 13–38s | Parallelised LLM sub-queries; 30s timeout; decompose cache |

---

## 📋 Requirements

- Python 3.10+
- Ollama (local LLM server)
- ~500 MB disk space for models
- 4 GB+ RAM recommended (8 GB for larger LLMs)

---

## 📄 License

MIT — feel free to use and adapt.
