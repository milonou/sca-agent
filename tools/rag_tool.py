"""
LangChain tool: search the SCA expert knowledge base via Qdrant RAG.
"""
from langchain.tools import tool

from rag.search import search, format_results


@tool
def rag_search(query: str) -> str:
    """
    Search the SCA expert knowledge base for relevant procedures, guidelines,
    and expert knowledge. Use this tool when you need to understand:
    - How to perform a specific attack type (CPA, TVLA, DPA, SPA, ML attacks)
    - Best practices for trace preprocessing and alignment
    - ISO/IEC 17825 compliance procedures
    - Leakage detection strategies for specific algorithms (AES, DES, SM4, etc.)

    Input: a natural language query describing what you need to know.
    Output: the top relevant knowledge entries from the knowledge base.
    """
    results = search(query)
    return format_results(results)
