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

TOOLS = [rag_search, list_datasets, register_dataset, extract_features, register_features, register_model, run_toolbox_attack, run_iso17825_flow]


def build_agent():
    """Construct and return the SCA agent."""
    llm = ChatOpenAI(
        model=LLM_MODEL,
        api_key=LLM_API_KEY,
        base_url=LLM_BASE_URL,
        temperature=0,
    )

    return create_agent(
        model=llm,
        tools=TOOLS,
        system_prompt=SYSTEM_PROMPT,
    )
