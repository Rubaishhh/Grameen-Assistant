# app.py — Grameen Assistant v8.2 — Streamlit UI
# Run: streamlit run app.py

import streamlit as st

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="",
    page_icon="",
    layout="centered",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .stChatMessage { border-radius: 12px; margin-bottom: 8px; }
    .meta-badge {
        font-size: 0.72rem;
        color: #888;
        margin-top: 4px;
        font-family: monospace;
    }
    .clarify-box {
        background: #fff8e1;
        border-left: 4px solid #f9a825;
        padding: 10px 14px;
        border-radius: 6px;
        margin-top: 6px;
    }
</style>
""", unsafe_allow_html=True)


# ── Load assistant (cached — runs only once per session) ─────────────────────
@st.cache_resource(show_spinner="Loading Grameen Assistant… this may take a minute on first run.")
def load_assistant():
    from assistant import build_assistant
    return build_assistant()


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("E:\Grameen Assistant 2\gA_logo.png", 
             width=300)

    # st.title("Grameen Assistant")
    # st.caption("v8.2 — Decision Layer + OOD + Confidence")

    st.divider()
    show_debug = st.toggle("🔍 Show debug info", value=False)
    show_meta  = st.toggle("⏱ Show mode & time", value=True)

    st.divider()
    st.markdown("**Example queries**")
    example_queries = [
        "What does Grameen Bank do?",
        "I need a loan to buy cattle",
        "Contact details for Grameen Telecom",
        "Who founded Grameen Bank?",
        "Compare Grameen Bank and Grameen Shamogree",
        "What is artificial intelligence?",
    ]
    for eq in example_queries:
        if st.button(eq, use_container_width=True, key=f"ex_{eq}"):
            st.session_state["pending_query"] = eq

    st.divider()
    if st.button("🗑 Clear chat", use_container_width=True):
        st.session_state["messages"] = []
        st.rerun()


# ── Session state ─────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state["messages"] = []
if "pending_query" not in st.session_state:
    st.session_state["pending_query"] = None

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("## Grameen Assistant")
st.caption("Ask about Grameen organizations, services, contacts, or history.")

# ── Display chat history ──────────────────────────────────────────────────────
for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if show_meta and msg.get("meta"):
            st.markdown(f'<div class="meta-badge">{msg["meta"]}</div>', unsafe_allow_html=True)
        if show_debug and msg.get("debug"):
            with st.expander("Debug info"):
                st.json(msg["debug"])

# ── Handle input ──────────────────────────────────────────────────────────────
# Accept either typed input or sidebar button click
user_input = st.chat_input("Type your question…")

# If a sidebar example button was clicked, use it as input
if st.session_state["pending_query"] and not user_input:
    user_input = st.session_state["pending_query"]
    st.session_state["pending_query"] = None

if user_input:
    # Show user message
    st.session_state["messages"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.write(user_input)

    # Run assistant
    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            try:
                ask = load_assistant()
                result = ask(user_input, debug=show_debug)
            except Exception as e:
                result = {"answer": f"⚠️ Error: {e}", "mode": "error", "clarify": None, "time": 0}

        # Clarify flow
        if result.get("clarify"):
            text = result["clarify"]
            st.markdown(f'<div class="clarify-box">💬 {text}</div>', unsafe_allow_html=True)
        elif result.get("answer"):
            text = result["answer"]
            st.write(text)
        else:
            text = "_(no response)_"
            st.write(text)

        meta = f"mode: {result.get('mode','')}  |  {result.get('time',0):.2f}s"
        if show_meta:
            st.markdown(f'<div class="meta-badge">{meta}</div>', unsafe_allow_html=True)

        if show_debug and result.get("debug"):
            with st.expander("Debug info"):
                st.json(result["debug"])

    # Store in history
    display_text = result.get("clarify") or result.get("answer") or "_(no response)_"
    st.session_state["messages"].append({
        "role":    "assistant",
        "content": display_text,
        "meta":    meta,
        "debug":   result.get("debug"),
    })
