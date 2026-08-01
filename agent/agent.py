"""
Builds and returns the LangChain agent wired to all SCA tools.
Uses the LangChain 1.x create_agent API (LangGraph-based).
Compatible with Groq, DeepSeek, OpenAI and any OpenAI-compatible provider.
"""
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI

from config.settings import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL
from agent.prompts import SYSTEM_PROMPT
from tools.rag_tool import rag_search
from tools.toolbox_tool import run_toolbox_attack
from tools.dataset_tools import list_datasets, register_dataset
from tools.feature_tool import extract_features, register_features
from tools.model_tool import register_model
from tools.iso17825_tool import run_iso17825_flow

# Domain "action" tools (dataset handling + attack execution). Excluded in the
# benchmark's "Base"/"KB" ablation configs where only reasoning (and optionally
# RAG) is available.
ACTION_TOOLS = [
    list_datasets, register_dataset, extract_features, register_features,
    register_model, run_toolbox_attack, run_iso17825_flow,
]

TOOLS = [rag_search, *ACTION_TOOLS]


def build_agent(use_rag: bool = True, use_tools: bool = True, temperature: float = 0.0):
    """Construct and return the SCA agent.

    Args:
      use_rag: expose the rag_search knowledge-base tool.
      use_tools: expose the domain action tools (dataset + attack execution).
      temperature: LLM sampling temperature (benchmark uses > 0 for run variance).

    Defaults reproduce the original full-capability agent (all tools, temperature 0).
    """
    llm = ChatOpenAI(
        model=LLM_MODEL,
        api_key=LLM_API_KEY,
        base_url=LLM_BASE_URL,
        temperature=temperature,
    )

    tools = []
    if use_rag:
        tools.append(rag_search)
    if use_tools:
        tools.extend(ACTION_TOOLS)

    return create_agent(
        model=llm,
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
    )
