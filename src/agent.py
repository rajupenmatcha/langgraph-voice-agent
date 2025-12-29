from typing import Optional

import os
from dotenv import load_dotenv

from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage

from tools import search_web
from openai import OpenAI

load_dotenv()

# ---- State definition ----
class State(MessagesState):
    # Extra field for where the TTS node stores the output file path
    audio_file: Optional[str]


# ---- OpenAI client (for TTS) ----
openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


# ---- Tools and model ----
tools = [search_web]
tool_node = ToolNode(tools)

model = ChatOpenAI(model="gpt-4o-mini").bind_tools(tools)

# ---- Agent node ----
def call_model(state: State):
    sys_msg = SystemMessage(
        content=(
            "You are a concise assistant.\n"
            "You must provide your final answer very concisely and in exactly one short sentence.\n"
            "When you call the `search_web` tool, you MUST read the returned results "
            "(titles and snippets) and then answer the user's question yourself.\n"
            "Do NOT just list websites or tell the user where to look; synthesize a direct answer "
            "from the snippets. If the results do not contain enough information, say that clearly.\n"
            "When preparing queries for the web search tool:\n"
            "- NEVER convert relative time expressions (today, tomorrow, yesterday, tonight, next week, "
            "this weekend, etc.) into explicit calendar dates.\n"
            "- Pass these words through exactly as the user wrote them.\n"
            "- Only include a specific calendar date in the query if the USER explicitly provided that "
            "exact date (e.g., 'October 24, 2023').\n"
            "- If the user did not give a specific date, keep the query generic like "
            "'Princeton NJ weather tomorrow' and let the web search handle the date."
        )
    )
    
    response = model.invoke([sys_msg] + state["messages"])
    print("Agent response:", response)
    # We append the new assistant message to the running list
    return {"messages": [response]}

# ---- Text-to-speech helper ----
def text_to_speech(text: str, voice: str = "alloy", output_file: str = "output.wav") -> str:
    """
    Convert text to speech using OpenAI's streaming TTS API and save to a file.

    Returns:
        Path to the generated audio file.
    """
    print(f"Converting text to speech: '{text}'...")
    try:
        with openai_client.audio.speech.with_streaming_response.create(
            model="tts-1",      # or "tts-1-hd" / "gpt-4o-mini-tts" depending on preference
            voice=voice,
            input=text,
            response_format="wav",
        ) as response:
            response.stream_to_file(output_file)

        print(f"Audio saved to {output_file}")
        return output_file
    except Exception as e:
        raise RuntimeError(f"Error converting text to speech: {str(e)}")


# ---- Text to Speech (TTS) graph node ----
def tts_node(state: State):
    """Take the final agent message and convert it to speech."""
    final_message = state["messages"][-1].content
    audio_file = text_to_speech(final_message)
    # We only update audio_file; messages are already in state
    return {"audio_file": audio_file}

# ---- Build graph ----
workflow = StateGraph(State)

# Nodes
workflow.add_node("agent", call_model)
workflow.add_node("tools", tool_node)
workflow.add_node("tts", tts_node)

# Edges
workflow.add_edge(START, "agent")

# Route: agent -> tools (if tool call) or agent -> tts (if done)
workflow.add_conditional_edges(
    "agent",
    tools_condition,
    {
        "tools": "tools",
        "__end__": "tts",
    },
)

# After tools, go back to agent
workflow.add_edge("tools", "agent")

# After TTS, end the graph
workflow.add_edge("tts", END)

# Compile
app = workflow.compile()

if __name__ == "__main__":
    response = app.invoke(
        {"messages": [("user", "How many people climbed Mount Everest?")]}
    )
    print("response =", response)
    print(response["messages"][-1].content)
    print(f"Audio file location: {response.get('audio_file', 'No audio generated')}")