from typing import List, Dict, Any
from typing import Iterable, Mapping
from langchain.tools import tool
from langchain_community.tools import DuckDuckGoSearchResults

@tool
def search_web(query: str) -> List[Dict[str, Any]]:
    """
    Search the web for the given query and return a small list of
    short, news-style snippets (titles and brief descriptions) that
    the assistant can use to answer the question.
    """
    print(f"Invoking web search for query: {query}")
    ddg_search = DuckDuckGoSearchResults(
        source="news",  # can be "news", "text" etc.
        max_results=5,
    )
    results = ddg_search.invoke(query)
    return results

if __name__ == "__main__":
    query = "Will it rain tomorrow in New York City?"
    results = search_web.invoke(query)  # tool returns a list-like structure
    print(results)

