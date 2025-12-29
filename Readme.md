# LangGraph Voice Agent (Part 1)
Tiny voice assistant built with LangGraph, LangChain, and OpenAI.  
You speak a question, it searches the web and answers back in voice.

## Prerequisites
- Python 3.10+
- Microphone and speakers
- An OpenAI API key

## Setup
1. Clone this repo:
git clone https://github.com/rajupenmatcha/langgraph-voice-agent.git
cd langgraph-voice-agent

2. Create and activate a virtual environment:
python -m venv .venv
source .venv/bin/activate # macOS/Linux

or on Windows:
.venv\Scripts\activate

3. Install dependencies:
pip install -r requirements.txt

4. Create `.env` from the example and add your OpenAI key:
cp .env.example .env

OPENAI_API_KEY=sk-...

## Run
From the project root:
python src/main.py

Then:
1. Press ENTER when prompted.  
2. Ask your question out loud.  
3. Wait a few seconds for the spoken answer.