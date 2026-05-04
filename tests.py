# tests.py — Grameen Assistant v8.2 — Full test suite
# Run: python tests.py

from assistant import build_assistant

TEST_CASES = [
    # ── v7 baselines ──────────────────────────────────────────────────────────
    {"query": "grameen comms details pls",
     "expected_mode_prefix": "describe_org",
     "note": "v7-F1+2: fuzzy entity + 'details' → describe_org"},
    {"query": "microfinance NGO in bangladesh",
     "expected_mode_prefix": "describe_org",
     "note": "v7-F1: embedding entity match"},
    {"query": "telecom wing of grameen",
     "expected_mode_prefix": "describe_org",
     "note": "v7-F1: disambiguate telecom wing"},
    {"query": "grameen bank info please",
     "expected_mode_prefix": "describe_org",
     "note": "v7-F2: 'info' → describe_org"},
    {"query": "I need financial assistance for my son's tertiary studies",
     "expected_mode_prefix": "service",
     "note": "v7-F3+4: valid semantic match not rejected"},
    {"query": "what does the telecom wing of grameen do and can I get a loan there",
     "expected_mode_prefix": "service",
     "note": "v7-F5: decompose + merge"},
    {"query": "I want something good",
     "expected_mode_prefix": "service:reject",
     "note": "v7-F7: vague → reject"},
    {"query": "what is the phone number of grameen bank",
     "expected_mode_prefix": "fact",
     "note": "Baseline: contact/fact"},
    {"query": "who founded grameen bank",
     "expected_mode_prefix": "fact",
     "note": "Baseline: fact layer"},
    {"query": "I want to buy cattle and need a loan",
     "expected_mode_prefix": "service",
     "note": "Baseline: livestock loan"},
    {"query": "compare grameen bank and grameen shamogree",
     "expected_mode_prefix": "org_info",
     "note": "Baseline: compare → org_info"},
    # ── v8 fixes ──────────────────────────────────────────────────────────────
    {"query": "grameen bank info",
     "expected_mode_prefix": "describe_org",
     "note": "F1: 'info' at end of query → describe_org"},
    {"query": "g telecom info",
     "expected_mode_prefix": "describe_org",
     "note": "F1: short 'info' query → describe_org"},
    {"query": "what is artificial intelligence",
     "expected_mode_prefix": "ood",
     "note": "F3: 4 raw words → ood not ambiguous"},
    {"query": "best smartphone in 2025",
     "expected_mode_prefix": "ood",
     "note": "F4: product-adjacent → OOD"},
    {"query": "hi",
     "expected_mode_prefix": "ambiguous",
     "note": "F3: 1 raw word → ambiguous"},
]


def run_tests():
    print("Building assistant…")
    ask = build_assistant()

    print("=" * 80)
    print("GRAMEEN ASSISTANT v8.2 — TEST SUITE")
    print("=" * 80)

    passes = 0
    for i, tc in enumerate(TEST_CASES, 1):
        q, expected, note = tc["query"], tc["expected_mode_prefix"], tc["note"]
        result = ask(q, debug=True)
        mode   = result["mode"].replace(" (cached)", "")
        ok     = mode.startswith(expected)
        status = "PASS" if ok else "FAIL"
        if ok:
            passes += 1

        print(f"\n[{i:02d}] [{status}] {q}")
        print(f"  Note     : {note}")
        print(f"  Expected : {expected}  →  Got: {mode}")
        if result.get("clarify"):
            print(f"  Clarify  : {result['clarify']}")
        dbg = result.get("debug", {})
        if dbg:
            print(f"  intent={dbg.get('intent')}  entity={dbg.get('entity_tier')}  "
                  f"strategy={dbg.get('strategy')}  conf={dbg.get('confidence')}")
        if result.get("answer"):
            ans = result["answer"]
            print(f"  Answer   : {ans[:200]}{'...' if len(ans)>200 else ''}")
        print(f"  Time     : {result['time']}s")
        print("-" * 80)

    print(f"\nResults: {passes}/{len(TEST_CASES)} passed")
    print("=" * 80)


if __name__ == "__main__":
    run_tests()
