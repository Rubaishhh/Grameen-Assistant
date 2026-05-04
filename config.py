# config.py — Grameen Assistant v8.2
# All tunable constants live here. Edit this file to adjust behaviour.

# ── Model identifiers ─────────────────────────────────────────────────────────
LLM_MODEL   = "llama3.2"
EMBED_MODEL = "all-MiniLM-L6-v2"

# ── Data path ─────────────────────────────────────────────────────────────────
FOLDER_PATH = "jsons"

# ── Entity detection ──────────────────────────────────────────────────────────
ENTITY_FUZZY_CUTOFF  = 0.72
ENTITY_EMBED_CUTOFF  = 0.55
ENTITY_CONTEXT_BOOST = 0.15

# ── Retrieval ─────────────────────────────────────────────────────────────────
HYBRID_BM25_WEIGHT  = 0.45
HYBRID_EMBED_WEIGHT = 0.55
CHUNK_TOP_K         = 8
RERANK_TOP_K        = 3

# ── F5: Absolute-score pre-gate (before min-max normalisation) ────────────────
CE_ABSOLUTE_FLOOR  = -2.0   # raw cross-encoder score; below → reject
IDF_ABSOLUTE_FLOOR =  0.1   # raw IDF-AND score;        below → reject

# ── Confidence thresholds (applied to NORMALISED scores) ─────────────────────
HARD_REJECT_THRESHOLD = 0.12
CLARIFY_THRESHOLD     = 0.28
HIGH_CONF_GAP_RATIO   = 0.30

# ── OOD thresholds ────────────────────────────────────────────────────────────
OOD_TFIDF_THRESHOLD    = 0.07
SEMANTIC_OOD_THRESHOLD = 0.28   # lowered to allow tech/IT queries through
OOD_HARD_SEM_THRESHOLD = 0.28

# ── Latency config (F6) ───────────────────────────────────────────────────────
LLM_TIMEOUT_SEC     = 30
DECOMPOSE_MIN_WORDS = 8
LLM_MAX_WORKERS     = 4

# ── Stopwords ─────────────────────────────────────────────────────────────────
STOPWORDS = {
    "the","a","an","is","in","of","and","or","to","for","was","are","it",
    "on","at","by","with","its","that","this","be","as","from","has","have",
    "had","but","not","they","we","i","my","me","do","can",
    "would","could","please","help","get","some","also","just","how","what",
    "who","when","where","which","why","so","if","then"
}

# ── Contact bundle phrases ────────────────────────────────────────────────────
CONTACT_BUNDLE_PHRASES = [
    "contact details", "contact info", "contact information",
    "how can i contact", "how do i contact", "how to contact",
    "how to reach", "how can i reach", "reach out",
    "get in touch", "get in contact",
    "contact them", "contact you", "all contacts",
    "contacts of", "contact of",
    "give me contacts", "give me the contacts",
    "get contacts", "get the contacts",
    "show contacts", "show me contacts", "show the contacts",
    "contacts for", "contact for",
    "their contacts", "its contacts",
    "find contacts", "i need contacts", "i want contacts",
    "phone and email", "email and phone", "phone email address",
]

# ── Query-level typo corrections and synonyms ─────────────────────────────────
# Keys = what users type.  Values = canonical token added alongside the original.
# Both the original AND canonical token are kept so BM25/IDF can match either.
# Add new entries here whenever a query pattern fails — no code changes needed.
QUERY_SYNONYMS = {

    # ── Education ─────────────────────────────────────────────────────────────
    "tution":           "education",   # very common BD typo for tuition
    "tuition":          "education",
    "schooling":        "education",
    "study":            "education",
    "studies":          "education",
    "studying":         "education",
    "tertiary":         "education",
    "university":       "education",
    "college":          "education",
    "hsc":              "education",
    "ssc":              "education",
    "honours":          "education",
    "masters":          "education",
    "degree":           "education",
    "admission":        "education",
    "scholarship":      "education",
    "academic":         "education",
    "semester":         "education",
    "varsity":          "education",
    "phd":              "education",
    "vocational":       "education",
    "training":         "education",
    "course":           "education",

    # ── Loan / Credit / Finance ───────────────────────────────────────────────
    "credit":           "loan",
    "borrow":           "loan",
    "borrowing":        "loan",
    "borrowed":         "loan",
    "finance":          "loan",
    "financing":        "loan",
    "fund":             "loan",
    "funding":          "loan",
    "advance":          "loan",
    "installment":      "loan",
    "emi":              "loan",
    "repay":            "loan",
    "repayment":        "loan",
    "debt":             "loan",
    "microcredit":      "loan",
    "microfinance":     "loan",
    "mortgage":         "loan",
    "subsidized":       "loan",
    "subsidy":          "loan",
    "interest":         "loan",
    "money":            "loan",
    "cash":             "loan",
    "capital":          "loan",
    "taka":             "loan",
    "takas":            "loan",
    "grant":            "loan",

    # ── Agriculture / Farming ─────────────────────────────────────────────────
    "farming":          "agriculture",
    "farmer":           "agriculture",
    "farm":             "agriculture",
    "crop":             "agriculture",
    "crops":            "agriculture",
    "paddy":            "agriculture",
    "rice":             "agriculture",
    "wheat":            "agriculture",
    "vegetable":        "agriculture",
    "vegetables":       "agriculture",
    "seeds":            "agriculture",
    "seed":             "agriculture",
    "fertilizer":       "agriculture",
    "pesticide":        "agriculture",
    "irrigation":       "agriculture",
    "harvest":          "agriculture",
    "cultivation":      "agriculture",
    "cultivate":        "agriculture",
    "field":            "agriculture",
    "land":             "agriculture",
    "khet":             "agriculture",   # Bengali: farmland
    "chash":            "agriculture",   # Bengali: cultivation
    "krishi":           "agriculture",   # Bengali: agriculture

    # ── Livestock / Animals ───────────────────────────────────────────────────
    "cattle":           "livestock",
    "cow":              "livestock",
    "cows":             "livestock",
    "bull":             "livestock",
    "goat":             "livestock",
    "goats":            "livestock",
    "sheep":            "livestock",
    "poultry":          "livestock",
    "chicken":          "livestock",
    "hen":              "livestock",
    "duck":             "livestock",
    "fish":             "livestock",
    "fishery":          "livestock",
    "fishing":          "livestock",
    "aquaculture":      "livestock",
    "shrimp":           "livestock",
    "animal":           "livestock",
    "animals":          "livestock",
    "dairy":            "livestock",
    "goru":             "livestock",     # Bengali: cow
    "murgi":            "livestock",     # Bengali: chicken

    # ── Housing / Shelter / Sanitation ────────────────────────────────────────
    "house":            "housing",
    "home":             "housing",
    "homes":            "housing",
    "flat":             "housing",
    "apartment":        "housing",
    "bari":             "housing",       # Bengali: house
    "tin":              "housing",       # tin-roof housing common in rural BD
    "roof":             "housing",
    "repair":           "housing",
    "renovation":       "housing",
    "construction":     "housing",
    "rebuild":          "housing",
    "sanitation":       "housing",
    "latrine":          "housing",
    "toilet":           "housing",
    "bathroom":         "housing",
    "tubewell":         "housing",

    # ── Business / Entrepreneurship / Self-employment ─────────────────────────
    "shop":             "business",
    "shops":            "business",
    "store":            "business",
    "startup":          "business",
    "enterprise":       "business",
    "trade":            "business",
    "trading":          "business",
    "merchant":         "business",
    "vendor":           "business",
    "selling":          "business",
    "sell":             "business",
    "resell":           "business",
    "wholesale":        "business",
    "retail":           "business",
    "market":           "business",
    "income":           "business",
    "earning":          "business",
    "earn":             "business",
    "livelihood":       "business",
    "selfemployed":     "business",
    "cottage":          "business",
    "handicraft":       "business",
    "weaving":          "business",
    "tailoring":        "business",
    "sewing":           "business",
    "stitching":        "business",
    "rickshaw":         "business",
    "transport":        "business",
    "restaurant":       "business",
    "catering":         "business",
    "bakery":           "business",
    "garments":         "business",
    "garment":          "business",
    "textile":          "business",
    "beauty":           "business",
    "salon":            "business",
    "parlour":          "business",

    # ── Technology / IT / Software / Web ──────────────────────────────────────
    "web":              "software",
    "website":          "software",
    "app":              "software",
    "application":      "software",
    "it":               "technology",
    "ict":              "technology",
    "digital":          "technology",
    "develop":          "software",
    "developer":        "software",
    "development":      "software",
    "programming":      "software",
    "coding":           "software",
    "system":           "software",
    "database":         "software",
    "ecommerce":        "technology",
    "platform":         "software",
    "tech":             "technology",
    "technological":    "technology",
    "automation":       "technology",
    "erp":              "software",
    "crm":              "software",

    # ── Telecom / Connectivity / Mobile ───────────────────────────────────────
    "sim":              "telecom",
    "network":          "telecom",
    "recharge":         "telecom",
    "broadband":        "telecom",
    "connection":       "telecom",
    "wifi":             "telecom",
    "telecommunication":"telecom",
    "cellular":         "telecom",
    "signal":           "telecom",
    "operator":         "telecom",
    "grameenphone":     "telecom",

    # ── Health / Medical ──────────────────────────────────────────────────────
    "hospital":         "health",
    "doctor":           "health",
    "clinic":           "health",
    "medicine":         "health",
    "medical":          "health",
    "treatment":        "health",
    "surgery":          "health",
    "disease":          "health",
    "sick":             "health",
    "illness":          "health",
    "patient":          "health",
    "nursing":          "health",
    "nurse":            "health",
    "healthcare":       "health",
    "checkup":          "health",
    "maternal":         "health",
    "pregnancy":        "health",
    "pregnant":         "health",
    "childbirth":       "health",
    "baby":             "health",
    "nutrition":        "health",
    "eye":              "health",
    "dental":           "health",
    "disability":       "health",
    "disabled":         "health",
    "ambulance":        "health",
    "emergency":        "health",

    # ── Energy / Solar / Utilities ────────────────────────────────────────────
    "solar":            "energy",
    "electricity":      "energy",
    "power":            "energy",
    "biogas":           "energy",
    "renewable":        "energy",
    "panel":            "energy",
    "battery":          "energy",
    "light":            "energy",
    "generator":        "energy",

    # ── Savings / Insurance / Investment ──────────────────────────────────────
    "save":             "savings",
    "saving":           "savings",
    "deposit":          "savings",
    "account":          "savings",
    "insurance":        "savings",
    "pension":          "savings",
    "retirement":       "savings",
    "invest":           "savings",
    "investment":       "savings",
    "dps":              "savings",   # Deposit Pension Scheme (common in BD)
    "fdr":              "savings",   # Fixed Deposit Receipt

    # ── Women / Empowerment / Social ──────────────────────────────────────────
    "women":            "empowerment",
    "woman":            "empowerment",
    "female":           "empowerment",
    "widow":            "empowerment",
    "poor":             "empowerment",
    "poverty":          "empowerment",
    "rural":            "empowerment",
    "village":          "empowerment",
    "community":        "empowerment",
    "underprivileged":  "empowerment",
    "marginal":         "empowerment",
    "grassroots":       "empowerment",

    # ── Common query-phrasing words → intent signals ──────────────────────────
    # Helps short or vague queries still find the right service pool
    "looking":          "need",
    "searching":        "need",
    "seeking":          "need",
    "require":          "need",
    "required":         "need",
    "assist":           "help",
    "assistance":       "help",
    "support":          "help",
    "guidance":         "help",
    "suggest":          "help",
    "recommend":        "help",
    "recommendation":   "help",
    "whom":             "who",
    "approach":         "who",     # "whom should I approach"
    "apply":            "service",
    "applying":         "service",
    "eligible":         "service",
    "eligibility":      "service",
    "qualify":          "service",
    "qualifying":       "service",
    "requirement":      "service",
    "process":          "service",
    "procedure":        "service",
    "steps":            "service",
}