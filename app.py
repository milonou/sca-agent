"""
SCA Agent — Streamlit web interface.

Run locally:  streamlit run app.py
Run via Docker: docker run -it --env-file .env -p 8501:8501 sca-agent
"""
import tempfile
from pathlib import Path

import streamlit as st

from config.settings import DATASETS

# ── Page config ───────────────────────────────────────────────────
st.set_page_config(
    page_title="SCA Agent",
    page_icon="🔐",
    layout="wide",
)

# ── Agent (cached so it is built once per session) ─────────────────
@st.cache_resource(show_spinner="Loading SCA Agent...")
def get_agent():
    from dotenv import load_dotenv
    load_dotenv()
    from agent.agent import build_agent
    return build_agent()


def invoke_agent(agent, user_input: str) -> str:
    result = agent.invoke({"messages": [{"role": "user", "content": user_input}]})
    return result["messages"][-1].content


# ── Session state ─────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []


# ── Layout ────────────────────────────────────────────────────────
st.title("🔐 SCA Agent")
st.caption("LLM-powered side-channel analysis — ask questions or run attacks.")

left, right = st.columns([1, 2])

# ════════════════════════════════════════════════
# LEFT COLUMN — Dataset Management
# ════════════════════════════════════════════════
with left:
    st.subheader("📂 Datasets")

    # File uploader
    uploaded = st.file_uploader(
        "Upload a trace file",
        type=["h5", "hdf5", "csv", "mat", "log", "txt"],
        help="Supported: .h5, .hdf5 (ready), .csv (ready), .mat and .log/.txt (auto-converted to .h5)",
    )

    if uploaded is not None:
        suffix = Path(uploaded.name).suffix.lower()
        dest_name = Path(uploaded.name).stem

        # Save uploaded file to a temp location then register via the tool
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded.read())
            tmp_path = tmp.name

        import json
        from tools.dataset_tools import register_dataset

        request = json.dumps({"source_path": tmp_path, "name": dest_name})
        with st.spinner(f"Registering {uploaded.name}..."):
            result = json.loads(register_dataset.invoke(request))

        Path(tmp_path).unlink(missing_ok=True)

        if result.get("status") in ("registered", "registered_and_converted"):
            st.success(f"✅ {result.get('action', 'Registered')}: **{Path(result['registered_as']).name}**")
        elif result.get("status") == "already_exists":
            st.info(f"ℹ️ Already registered: **{Path(result['path']).name}**")
        else:
            st.error(f"❌ {result.get('error', 'Unknown error')}")

    st.divider()

    # Available datasets
    st.markdown("**Available datasets**")
    DATASETS.mkdir(parents=True, exist_ok=True)

    READY_EXTS   = {".h5", ".hdf5", ".csv"}
    CONVERT_EXTS = {".mat", ".log", ".txt"}

    all_files = sorted([
        f for f in DATASETS.iterdir()
        if f.is_file() and f.suffix.lower() in READY_EXTS | CONVERT_EXTS
    ])

    if all_files:
        for f in all_files:
            size_mb = round(f.stat().st_size / 1e6, 2)
            if f.suffix.lower() in READY_EXTS:
                st.markdown(f"- `{f.name}` ({size_mb} MB)")
            else:
                st.markdown(
                    f"- `{f.name}` ({size_mb} MB) "
                    f"<span style='color:orange;font-size:0.8em'>⚠ will be auto-converted by agent</span>",
                    unsafe_allow_html=True,
                )
    else:
        st.markdown("_No datasets yet. Upload a file above._")

    if st.button("🔄 Refresh list"):
        st.rerun()


# ════════════════════════════════════════════════
# RIGHT COLUMN — Chat
# ════════════════════════════════════════════════
with right:
    st.subheader("💬 Chat")

    # Display conversation history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Chat input
    user_input = st.chat_input("Ask the agent or request an attack...")

    if user_input:
        # Show user message
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        # Get agent response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    agent = get_agent()
                    reply = invoke_agent(agent, user_input)
                except Exception as e:
                    reply = f"❌ Error: {e}"
            st.markdown(reply)

        st.session_state.messages.append({"role": "assistant", "content": reply})

    # Clear chat button
    if st.session_state.messages:
        if st.button("🗑️ Clear chat"):
            st.session_state.messages = []
            st.rerun()
