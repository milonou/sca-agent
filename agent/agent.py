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

TOOLS = [rag_search, list_datasets, register_dataset, run_toolbox_attack]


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
