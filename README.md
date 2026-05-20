# SCA Agent

An LLM-powered side-channel analysis agent that combines:
- **SCA-GPT**'s RAG knowledge base (Qdrant + expert procedures)
- **SCA-Toolbox**'s attack engine (TVLA, CPA, DPA, SPA, ML attacks)
- A **LangChain ReAct** agent loop (think → act → observe)

---

## Project Structure

```
sca-agent/
├── main.py                  # CLI entry point — interactive chat or single-shot
├── app.py                   # Streamlit web UI
├── Dockerfile               # Container image definition
├── requirements.txt
├── .env.example             # Copy to .env and fill in your values
├── agent/
│   ├── agent.py             # LangChain ReAct agent setup
│   └── prompts.py           # System prompt
├── tools/
│   ├── rag_tool.py          # Tool: search the SCA knowledge base
│   ├── dataset_tools.py     # Tool: list and register trace datasets
│   ├── toolbox_tool.py      # Tool: run any SCA-Toolbox attack on .h5 traces
│   └── tvla_tool.py         # Standalone TVLA on .npy files (legacy, not wired to agent)
├── rag/
│   ├── client.py            # Qdrant client + HuggingFace embeddings (cached)
│   └── search.py            # Vector search with LTM priority boosting
├── rag_data/                # Source knowledge JSON files
├── qdrant_data/             # Pre-built local Qdrant vector store (bundled)
├── trace_analyzer/          # Bundled SCA-Toolbox attack engine
├── config/
│   └── settings.py          # All config loaded from .env
└── io/
    ├── inputs/
    │   ├── attacks/         # Generated attack config JSONs
    │   ├── datasets/        # Place your trace files here (.h5, .csv, .mat)
    │   ├── features/        # Pre-extracted features
    │   └── models/          # Pre-trained ML models
    └── outputs/
        └── reports/         # Attack result reports (JSON)
```

---

## Quick Start

### 1. Configure your environment

```bash
cp .env.example .env
```

Edit `.env` and paste your API key. The default is configured for **Groq** (free tier):

```env
LLM_API_KEY=your-groq-api-key-here
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_MODEL=llama-3.3-70b-versatile
```

Get a free Groq API key at [console.groq.com](https://console.groq.com).

To switch to OpenAI or DeepSeek, just change `LLM_BASE_URL` and `LLM_MODEL` — no other code changes needed.

---

## Running with Docker (Recommended)

> **Prerequisites:** [Docker Desktop](https://www.docker.com/products/docker-desktop/) installed and running, and a `.env` file created from `.env.example` with your API key filled in.

### 1. Build the image

```bash
docker build -t sca-agent .
```

This installs all Python dependencies inside the image. Only needs to be done once (or after changing `requirements.txt`).

### 2. Run the web UI

```bash
docker run -it --env-file .env -p 8501:8501 sca-agent
```

Then open **[http://localhost:8501](http://localhost:8501)** in your browser.

### 3. Persist reports between runs (recommended)

By default, attack reports written inside the container are lost when the container stops. Mount the output folder to keep them:

```bash
# Linux / macOS
docker run -it --env-file .env -p 8501:8501 \
  -v "$(pwd)/io/outputs/reports":/app/io/outputs/reports \
  sca-agent
```

```powershell
# Windows (PowerShell)
docker run -it --env-file .env -p 8501:8501 `
  -v "${PWD}\io\outputs\reports:/app/io/outputs/reports" `
  sca-agent
```

### 4. Mount your trace data (optional)

If you have trace files on your machine, mount them so the container can read them directly instead of uploading through the UI:

```bash
# Linux / macOS
docker run -it --env-file .env -p 8501:8501 \
  -v /path/to/your/traces:/app/io/inputs/datasets \
  -v "$(pwd)/io/outputs/reports":/app/io/outputs/reports \
  sca-agent
```

```powershell
# Windows (PowerShell)
docker run -it --env-file .env -p 8501:8501 `
  -v "C:\your\traces:/app/io/inputs/datasets" `
  -v "${PWD}\io\outputs\reports:/app/io/outputs/reports" `
  sca-agent
```

You can also upload files directly through the web UI without mounting.

### 5. Run CLI only (no UI)

```bash
docker run -it --env-file .env --entrypoint python sca-agent main.py
```

---

## Running Locally (without Docker)

```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Linux / macOS
pip install -r requirements.txt
python -m streamlit run app.py   # web UI  →  http://localhost:8501
# or
python main.py               # terminal chat
```

---

## Example Interactions

```
You: Run TVLA on my AES traces at io/inputs/datasets/aes_tvla.npy

Agent: [Searches RAG for TVLA procedure...]
       [Runs TVLA analysis...]
       TVLA result: max |t| = 12.3 (threshold: 4.5) → VULNERABLE
       Leakage detected at 847 sample points.
       Recommendation: Proceed with CPA to attempt key recovery.
```

```
You: Perform a CPA attack on my STM32 AES dataset

Agent: [Searches RAG for CPA workflow...]
       I need the trace file path to proceed. Please provide the path to
       your HDF5 trace file (e.g. io/inputs/datasets/aes_stm32.h5).
```

---

## Supported Attacks

| Code | Type | Description |
|---|---|---|
| `SCA-STAT-TVLA` | Statistical | Test Vector Leakage Assessment |
| `SCA-POWER-CPA` | Power | Correlation Power Analysis |
| `SCA-POWER-SPA` | Power | Simple Power Analysis |
| `SCA-POWER-DPA` | Power | Differential Power Analysis |
| `SCA-ML-RF` | ML | Random Forest |
| `SCA-ML-SVM` | ML | Support Vector Machine |
| `SCA-ML-CNN` | ML | Convolutional Neural Network |
| `SCA-ML-MLP` | ML | Multi-Layer Perceptron |
| `SCA-ML-*-AUTO` | ML (Auto) | Auto-optimised variants of all ML attacks |

---

## LLM Provider Options

| Provider | Base URL | Free? |
|---|---|---|
| **Groq** | `https://api.groq.com/openai/v1` | Yes (free tier) |
| **DeepSeek** | `https://api.deepseek.com/v1` | Paid (~$0.27/1M tokens) |
| **OpenAI** | `https://api.openai.com/v1` | Paid |
| **Ollama (local)** | `http://localhost:11434/v1` | Free (needs GPU) |

All providers use the same OpenAI-compatible interface — change `.env` only.

---

## RAG Knowledge Base

The Qdrant vector store is bundled inside this repo at `qdrant_data/`.
The raw knowledge JSON files are at `rag_data/`.

The knowledge base contains expert SCA procedures for:
- AES, DES, SM3, SM4 leakage analysis
- CPA full workflow (filtering → alignment → leakage localisation → attack)
- TVLA procedures and ISO/IEC 17825 compliance
- Timing analysis strategies

No external SCA-GPT folder is needed.

## SCA-Toolbox (Attack Engine)

The `trace_analyzer` package is bundled inside this repo at `trace_analyzer/`.
No external SCA-Toolbox folder or `pip install -e` needed.
