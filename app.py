"""
SCA Agent — Streamlit web interface.

Run locally:  streamlit run app.py
Run via Docker: docker run -it --env-file .env -p 8501:8501 sca-agent
"""
import json
import tempfile
from datetime import datetime
from pathlib import Path

import streamlit as st

from config.settings import DATASETS, FEATURES, MODELS, REPORTS, LLM_MODEL, LLM_BASE_URL

# ── Page config ───────────────────────────────────────────────────
st.set_page_config(
    page_title="SCA Agent",
    page_icon="🔐",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Global ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* ── Main background ── */
.stApp {
    background: #0d1117;
    color: #e6edf3;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: #161b22;
    border-right: 1px solid #30363d;
}
[data-testid="stSidebar"] .stMarkdown h1,
[data-testid="stSidebar"] .stMarkdown h2,
[data-testid="stSidebar"] .stMarkdown h3 {
    color: #58a6ff;
}

/* ── Header banner ── */
.sca-header {
    background: linear-gradient(135deg, #0d1117 0%, #161b22 50%, #0d1117 100%);
    border: 1px solid #30363d;
    border-radius: 12px;
    padding: 20px 28px;
    margin-bottom: 20px;
    display: flex;
    align-items: center;
    gap: 16px;
}
.sca-header-icon { font-size: 2.5rem; }
.sca-header-title { font-size: 1.8rem; font-weight: 700; color: #58a6ff; margin: 0; }
.sca-header-sub   { font-size: 0.9rem; color: #8b949e; margin: 0; }
.sca-badge {
    background: #1f6feb22;
    border: 1px solid #1f6feb;
    color: #58a6ff;
    border-radius: 20px;
    padding: 3px 12px;
    font-size: 0.75rem;
    font-weight: 500;
    margin-left: auto;
}

/* ── Chat messages ── */
.chat-wrapper { display: flex; flex-direction: column; gap: 14px; padding: 8px 0; }

.chat-bubble {
    max-width: 88%;
    padding: 14px 18px;
    border-radius: 12px;
    line-height: 1.6;
    font-size: 0.93rem;
    position: relative;
}
.chat-bubble.user {
    background: #1f3a5f;
    border: 1px solid #1f6feb;
    margin-left: auto;
    border-bottom-right-radius: 4px;
    color: #e6edf3;
}
.chat-bubble.assistant {
    background: #161b22;
    border: 1px solid #30363d;
    margin-right: auto;
    border-bottom-left-radius: 4px;
    color: #e6edf3;
}
.chat-meta {
    font-size: 0.72rem;
    color: #6e7681;
    margin-top: 6px;
    text-align: right;
}
.chat-role-label {
    font-size: 0.75rem;
    font-weight: 600;
    color: #58a6ff;
    margin-bottom: 5px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}
.chat-role-label.user-label { color: #79c0ff; text-align: right; }

/* ── Quick attack buttons ── */
.attack-grid { display: flex; flex-wrap: wrap; gap: 8px; margin: 12px 0; }

/* ── Info cards ── */
.info-card {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 8px;
    padding: 14px 16px;
    margin-bottom: 10px;
}
.info-card .label { font-size: 0.75rem; color: #8b949e; text-transform: uppercase; letter-spacing: 0.06em; }
.info-card .value { font-size: 0.95rem; color: #e6edf3; font-weight: 500; margin-top: 2px; font-family: 'JetBrains Mono', monospace; }

/* ── Dataset list ── */
.dataset-item {
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: #0d1117;
    border: 1px solid #21262d;
    border-radius: 6px;
    padding: 8px 12px;
    margin-bottom: 6px;
    font-size: 0.85rem;
}
.dataset-name { font-family: 'JetBrains Mono', monospace; color: #79c0ff; }
.dataset-size { color: #6e7681; font-size: 0.8rem; }
.dataset-badge-ready { color: #3fb950; font-size: 0.75rem; }
.dataset-badge-convert { color: #d29922; font-size: 0.75rem; }

/* ── Report list (Chrome downloads style) ── */
.download-row {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 8px 4px;
    border-bottom: 1px solid #21262d;
}
.download-row .file-icon {
    font-size: 1.3rem;
    width: 34px; height: 34px;
    flex-shrink: 0;
    display: flex; align-items: center; justify-content: center;
    background: #161b22;
    border-radius: 50%;
}
.download-row .file-info { flex: 1; min-width: 0; }
.download-row .file-name {
    font-size: 0.88rem;
    color: #e6edf3;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.download-row .file-meta { font-size: 0.75rem; color: #6e7681; }

div[data-testid="stDownloadButton"] button {
    border-radius: 50% !important;
    width: 34px !important;
    height: 34px !important;
    padding: 0 !important;
    background: transparent !important;
    border: none !important;
    color: #8b949e !important;
}
div[data-testid="stDownloadButton"] button:hover {
    background: #21262d !important;
    color: #58a6ff !important;
}

/* ── Status indicators ── */
.status-dot {
    width: 8px; height: 8px;
    border-radius: 50%;
    display: inline-block;
    margin-right: 6px;
}
.status-dot.green  { background: #3fb950; box-shadow: 0 0 6px #3fb950; }
.status-dot.yellow { background: #d29922; box-shadow: 0 0 6px #d29922; }
.status-dot.red    { background: #f85149; box-shadow: 0 0 6px #f85149; }

/* ── Divider ── */
hr { border-color: #21262d !important; }

/* ── Streamlit overrides ── */
.stTextInput input, .stSelectbox select, .stTextArea textarea {
    background: #0d1117 !important;
    border: 1px solid #30363d !important;
    color: #e6edf3 !important;
    border-radius: 6px !important;
}
.stButton > button {
    background: #21262d;
    border: 1px solid #30363d;
    color: #e6edf3;
    border-radius: 6px;
    font-size: 0.85rem;
    transition: all 0.15s ease;
}
.stButton > button:hover {
    background: #30363d;
    border-color: #58a6ff;
    color: #58a6ff;
}
.stButton > button[kind="primary"] {
    background: #1f6feb;
    border-color: #1f6feb;
    color: white;
}
.stButton > button[kind="primary"]:hover {
    background: #388bfd;
    border-color: #388bfd;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background: #161b22;
    border: 1px dashed #30363d;
    border-radius: 8px;
    padding: 8px;
}

/* Expander */
.streamlit-expanderHeader {
    background: #161b22 !important;
    border: 1px solid #30363d !important;
    border-radius: 6px !important;
    color: #e6edf3 !important;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] { background: transparent; gap: 4px; }
.stTabs [data-baseweb="tab"] {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 6px 6px 0 0;
    color: #8b949e;
    padding: 8px 20px;
}
.stTabs [aria-selected="true"] {
    background: #1f6feb22 !important;
    border-color: #1f6feb !important;
    color: #58a6ff !important;
}

/* Spinner */
.stSpinner > div { border-top-color: #58a6ff !important; }

/* Scrollbar */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: #0d1117; }
::-webkit-scrollbar-thumb { background: #30363d; border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: #58a6ff; }
</style>
""", unsafe_allow_html=True)


# ── Agent (cached so it is built once per session) ─────────────────
@st.cache_resource(show_spinner="⚙️ Initialising SCA Agent...")
def get_agent():
    from dotenv import load_dotenv
    load_dotenv()
    from agent.agent import build_agent
    return build_agent()


def invoke_agent(agent, user_input: str) -> tuple[str, dict]:
    """Invoke the agent and return (reply_text, self_check dict)."""
    from agent.grounding import build_self_check

    result = agent.invoke({"messages": [{"role": "user", "content": user_input}]})
    messages = result.get("messages") or []
    final = messages[-1].content if messages else ""
    reply = final if isinstance(final, str) else str(final)
    return reply, build_self_check(reply, messages)


def render_self_check(check: dict | None) -> None:
    """Render the grounding self-check expander under an assistant reply."""
    if not check:
        return
    from agent.grounding import UNKNOWN

    with st.expander("Self-check / grounding", expanded=bool(check.get("has_tool_result"))):
        if not check.get("has_tool_result"):
            st.caption(check.get("note") or "No attack tool result to verify")
            return

        agent_v = check.get("agent_verdict", UNKNOWN)
        tool_v = check.get("tool_verdict", UNKNOWN)
        cons = check.get("consistent")
        if cons is True:
            cons_label = "YES"
            cons_color = "#3fb950"
        elif cons is False:
            cons_label = "NO — possible hallucination"
            cons_color = "#f85149"
        else:
            cons_label = "unknown"
            cons_color = "#8b949e"

        st.markdown(
            f"""
<div class="info-card">
  <div class="label">Agent said</div>
  <div class="value">{agent_v}</div>
</div>
<div class="info-card">
  <div class="label">Tool verdict</div>
  <div class="value">{tool_v}</div>
</div>
<div class="info-card">
  <div class="label">Consistent</div>
  <div class="value" style="color:{cons_color}">{cons_label}</div>
</div>
""",
            unsafe_allow_html=True,
        )

        gt = check.get("ground_truth_verdict")
        if gt is not None:
            gt_match = (
                "match" if agent_v == gt else ("mismatch" if agent_v != UNKNOWN else "n/a")
            )
            st.markdown(
                f"""
<div class="info-card">
  <div class="label">Ground truth</div>
  <div class="value">{gt} <span style="color:#8b949e;font-size:0.85rem">({gt_match})</span></div>
</div>
""",
                unsafe_allow_html=True,
            )
        else:
            st.caption("No ground truth for this dataset (not in benchmark manifest).")

        metrics = check.get("metrics") or {}
        if metrics:
            bits = " · ".join(f"**{k}**: `{v}`" for k, v in list(metrics.items())[:6])
            st.markdown(bits)

        if check.get("trace_file"):
            st.caption(f"Trace: `{check['trace_file']}`")


def fmt_size(path: Path) -> str:
    s = path.stat().st_size
    if s < 1024:        return f"{s} B"
    if s < 1024**2:     return f"{s/1024:.1f} KB"
    return f"{s/1024**2:.2f} MB"


def load_reports():
    REPORTS.mkdir(parents=True, exist_ok=True)
    return sorted(REPORTS.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)


# ── Session state ─────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []


# ══════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════
with st.sidebar:
    # ── Logo / title ──
    st.markdown("""
    <div style="text-align:center; padding: 16px 0 10px 0;">
      <div style="font-size:2.2rem;">🔐</div>
      <div style="font-size:1.1rem; font-weight:700; color:#58a6ff; letter-spacing:0.05em;">SCA AGENT</div>
      <div style="font-size:0.75rem; color:#6e7681;">Side-Channel Analysis</div>
    </div>
    """, unsafe_allow_html=True)
    st.divider()

    # ── Agent status ──
    provider = LLM_BASE_URL.replace("https://", "").split("/")[0]
    st.markdown(f"""
    <div class="info-card">
      <div class="label">Model</div>
      <div class="value">{LLM_MODEL}</div>
    </div>
    <div class="info-card">
      <div class="label">Provider</div>
      <div class="value">{provider}</div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # ── Single uploader, routed by extension ──
    # .h5 -> trace dataset (TVLA/power attacks), .csv -> ML features, .pkl -> pre-trained model
    st.markdown("**📂 Upload**")
    if "uploader_key" not in st.session_state:
        st.session_state.uploader_key = 0
    if "upload_msg" not in st.session_state:
        st.session_state.upload_msg = None

    uploaded = st.file_uploader(
        "Upload a file",
        type=["h5", "csv", "pkl"],
        help=".h5 → trace dataset (TVLA/power attacks) · .csv → ML features (RF/SVM/CNN/MLP) · .pkl → pre-trained model",
        label_visibility="collapsed",
        key=f"uploader_{st.session_state.uploader_key}",
    )

    if st.session_state.upload_msg is not None:
        kind, text = st.session_state.upload_msg
        getattr(st, kind)(text)
        st.session_state.upload_msg = None

    if uploaded is not None:
        suffix = Path(uploaded.name).suffix.lower()
        dest_name = Path(uploaded.name).stem
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded.read())
            tmp_path = tmp.name

        if suffix == ".h5":
            from tools.dataset_tools import register_dataset
            tool = register_dataset
        elif suffix == ".csv":
            from tools.feature_tool import register_features
            tool = register_features
        else:
            from tools.model_tool import register_model
            tool = register_model

        with st.spinner(f"Registering {uploaded.name}…"):
            result = json.loads(tool.invoke({"source_path": tmp_path, "name": dest_name}))
        Path(tmp_path).unlink(missing_ok=True)

        if result.get("status") in ("registered", "registered_and_converted"):
            st.session_state.upload_msg = ("success", f"✅ {Path(result['registered_as']).name}")
        elif result.get("status") == "already_exists":
            st.session_state.upload_msg = ("info", f"ℹ️ Already exists: {Path(result['path']).name}")
        else:
            st.session_state.upload_msg = ("error", f"❌ {result.get('error', 'Unknown error')}")

        st.session_state.uploader_key += 1
        st.rerun()

    # Registered files list (datasets, features, models)
    DATASETS.mkdir(parents=True, exist_ok=True)
    FEATURES.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    READY_EXTS   = {".h5", ".hdf5", ".csv"}
    CONVERT_EXTS = {".mat", ".log", ".txt"}
    MODEL_EXTS   = {".pkl", ".h5", ".pth"}

    dataset_files = sorted(f for f in DATASETS.iterdir() if f.is_file() and f.suffix.lower() in READY_EXTS | CONVERT_EXTS)
    feature_files = sorted(f for f in FEATURES.iterdir() if f.is_file() and f.suffix.lower() == ".csv")
    model_files   = sorted(f for f in MODELS.iterdir() if f.is_file() and f.suffix.lower() in MODEL_EXTS)

    def _file_row(f: Path, label: str, ready: bool = True):
        badge = f'<span class="dataset-badge-ready">● {label}</span>' if ready else '<span class="dataset-badge-convert">⚠ convert</span>'
        st.markdown(f"""
        <div class="dataset-item">
          <span class="dataset-name">{f.name}</span>
          <span>{badge} <span class="dataset-size">{fmt_size(f)}</span></span>
        </div>""", unsafe_allow_html=True)

    if dataset_files or feature_files or model_files:
        for f in dataset_files:
            _file_row(f, "dataset", ready=f.suffix.lower() in READY_EXTS)
        for f in feature_files:
            _file_row(f, "features")
        for f in model_files:
            _file_row(f, "model")
    else:
        st.markdown('<p style="color:#6e7681;font-size:0.85rem;">No files yet. Upload above.</p>', unsafe_allow_html=True)

    if st.button("🔄 Refresh", use_container_width=True):
        st.rerun()

    st.divider()

    # ── Clear chat ──
    if st.session_state.messages:
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()


# ══════════════════════════════════════════════════════════════════
# MAIN AREA
# ══════════════════════════════════════════════════════════════════

# ── Header ──
st.markdown("""
<div class="sca-header">
  <div class="sca-header-icon">🔐</div>
  <div>
    <div class="sca-header-title">SCA Agent</div>
    <div class="sca-header-sub">LLM-powered side-channel analysis — ask questions or run attacks</div>
  </div>
  <div class="sca-badge">🟢 Online</div>
</div>
""", unsafe_allow_html=True)

# ── Tabs ──
tab_chat, tab_reports = st.tabs(["💬  Chat", "📊  Reports"])

# ══════════════════════════════════════════════════════════════════
# TAB 1 — CHAT
# ══════════════════════════════════════════════════════════════════
with tab_chat:


    # ── Chat history ──
    chat_container = st.container()
    with chat_container:
        if not st.session_state.messages:
            st.markdown("""
            <div style="text-align:center; padding: 60px 20px; color:#6e7681;">
              <div style="font-size:2.5rem; margin-bottom:12px;">🛡️</div>
              <div style="font-size:1rem; font-weight:500; color:#8b949e;">Ready to analyse</div>
              <div style="font-size:0.85rem; margin-top:6px;">
                Upload a trace file in the sidebar, then ask me to run an attack.<br>
              </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            for msg in st.session_state.messages:
                role = msg["role"]
                content = msg["content"]
                ts = msg.get("ts", "")
                if role == "user":
                    with st.chat_message("user", avatar="👤"):
                        st.markdown(content)
                        if ts:
                            st.caption(ts)
                else:
                    with st.chat_message("assistant", avatar="🔐"):
                        st.markdown(content)
                        render_self_check(msg.get("self_check"))
                        if ts:
                            st.caption(ts)

    # ── Chat input ──
    user_input = st.chat_input("Ask the agent or describe an attack…")


    if user_input:
        ts = datetime.now().strftime("%H:%M")
        st.session_state.messages.append({"role": "user", "content": user_input, "ts": ts})

        with st.chat_message("user", avatar="👤"):
            st.markdown(user_input)
            st.caption(ts)

        with st.chat_message("assistant", avatar="🔐"):
            status_box = st.status("🧠 Agent is thinking…", expanded=True)
            self_check = None
            with status_box:
                st.write("📡 Connecting to LLM…")
                try:
                    agent = get_agent()
                    st.write("🔍 Processing request…")
                    reply, self_check = invoke_agent(agent, user_input)
                    status_box.update(label="✅ Done", state="complete", expanded=False)
                except Exception as e:
                    reply = f"❌ **Error:** {e}"
                    self_check = {
                        "has_tool_result": False,
                        "note": "No attack tool result to verify",
                        "agent_verdict": "unknown",
                        "tool_verdict": "unknown",
                        "consistent": None,
                        "ground_truth": None,
                        "ground_truth_verdict": None,
                        "metrics": {},
                        "trace_file": None,
                    }
                    status_box.update(label="❌ Error", state="error", expanded=False)

            st.markdown(reply)
            render_self_check(self_check)
            reply_ts = datetime.now().strftime("%H:%M")
            st.caption(reply_ts)

        st.session_state.messages.append({
            "role": "assistant",
            "content": reply,
            "ts": reply_ts,
            "self_check": self_check,
        })
        st.rerun()


# ══════════════════════════════════════════════════════════════════
# TAB 2 — REPORTS
# ══════════════════════════════════════════════════════════════════
with tab_reports:
    st.markdown("### 📊 Attack Reports")

    reports = load_reports()

    if not reports:
        st.markdown("""
        <div style="text-align:center; padding: 60px 20px; color:#6e7681;">
          <div style="font-size:2rem; margin-bottom:10px;">📭</div>
          <div style="font-size:0.95rem; color:#8b949e;">No reports yet.</div>
          <div style="font-size:0.85rem; margin-top:4px;">Run an attack from the Chat tab to generate a report.</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        for rp in reports:
            col_row, col_dl = st.columns([6, 1])
            with col_row:
                st.markdown(f"""
                <div class="download-row">
                  <div class="file-icon">📄</div>
                  <div class="file-info">
                    <div class="file-name">{rp.stem}</div>
                  </div>
                </div>
                """, unsafe_allow_html=True)
            with col_dl:
                st.download_button("⬇", data=rp.read_bytes(), file_name=rp.name, mime="application/json", key=str(rp))
