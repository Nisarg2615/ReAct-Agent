"""
ReAct Agent — LangChain + Wikipedia
Technique: ReAct Framework (Reasoning + Acting)
Level: Advanced
Backend: Groq Free API (https://console.groq.com)
"""

import re
import os
import json
import urllib.request
import urllib.parse
from typing import Optional


# ─── ReAct System Prompt ────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a ReAct (Reasoning + Acting) agent. You answer questions by \
interleaving Thought, Action, and Observation steps — reasoning step-by-step before acting.

## Available tools

wikipedia_search(query)
  Searches Wikipedia and returns the title and a paragraph summary.
  Use when you need factual information, dates, definitions, or background knowledge.

finish(answer)
  Returns your final answer. Call only when you have enough information.

## Response format

You MUST respond in this EXACT format every single turn:

Thought: <your reasoning about what you know, what you need, and why>
Action: <either "wikipedia_search" or "finish">
Action Input: <the exact string to pass to the tool>

## Rules
1. Always begin with "Thought:" — never skip it.
2. Use wikipedia_search multiple times if needed.
3. Refine your query if results are irrelevant.
4. Only call finish when confident.
5. Do NOT fabricate facts.

## Format reminder
Every response: Thought / Action / Action Input — no other text."""


# ─── Wikipedia Tool ──────────────────────────────────────────────────────────

def search_wikipedia(query: str) -> str:
    """Call Wikipedia's free public API — no key required."""
    try:
        search_url = (
            "https://en.wikipedia.org/w/api.php"
            "?action=query&list=search"
            f"&srsearch={urllib.parse.quote(query)}"
            "&format=json&srlimit=1"
        )
        with urllib.request.urlopen(search_url, timeout=10) as r:
            data = json.loads(r.read())

        results = data.get("query", {}).get("search", [])
        if not results:
            return f"No Wikipedia results for: {query}"

        title = results[0]["title"]
        summary_url = (
            "https://en.wikipedia.org/api/rest_v1/page/summary/"
            + urllib.parse.quote(title)
        )
        with urllib.request.urlopen(summary_url, timeout=10) as r:
            s = json.loads(r.read())

        extract = s.get("extract", s.get("description", "No summary."))[:1500]
        return f"Title: {s['title']}\nSummary: {extract}"

    except Exception as e:
        return f"Wikipedia error: {e}"


# ─── Groq API Call ───────────────────────────────────────────────────────────

GROQ_MODELS = [
    "llama-3.3-70b-versatile",   # best quality, free
    "llama-3.1-8b-instant",      # fastest, free
    "gemma2-9b-it",              # Google Gemma, free
    "mixtral-8x7b-32768",        # Mistral MoE, free
]

def call_groq(messages: list[dict], api_key: str, model: str = "llama-3.3-70b-versatile") -> str:
    """
    Call Groq's OpenAI-compatible chat completions endpoint.
    Free tier — no credit card required.
    Get your key at: https://console.groq.com/keys
    """
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}] + messages,
        "max_tokens": 1000,
        "temperature": 0,
    }).encode()

    req = urllib.request.Request(
        "https://api.groq.com/openai/v1/chat/completions",
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.loads(r.read())

    if "error" in data:
        raise RuntimeError(data["error"]["message"])

    return data["choices"][0]["message"]["content"]


# ─── ReAct Parser ────────────────────────────────────────────────────────────

def parse_react_step(text: str) -> dict:
    thought_m = re.search(r"Thought:\s*([\s\S]+?)(?=\nAction:)", text)
    action_m  = re.search(r"Action:\s*([^\n]+)", text)
    input_m   = re.search(r"Action Input:\s*([\s\S]+?)$", text)
    return {
        "thought":      (thought_m.group(1).strip() if thought_m else ""),
        "action":       (action_m.group(1).strip().lower() if action_m else ""),
        "action_input": (input_m.group(1).strip() if input_m else ""),
    }


# ─── ReAct Agent ─────────────────────────────────────────────────────────────

class ReActAgent:
    """
    Minimal ReAct agent using Groq's free API.
    No framework dependencies — pure Python stdlib + groq API.
    """

    def __init__(
        self,
        api_key: str,
        model: str = "llama-3.3-70b-versatile",
        max_steps: int = 8,
        verbose: bool = True,
    ):
        self.api_key   = api_key
        self.model     = model
        self.max_steps = max_steps
        self.verbose   = verbose

    def run(self, query: str) -> Optional[str]:
        messages = [{"role": "user", "content": query}]
        self._log(f"\n{'='*60}\nQuery: {query}\nModel: {self.model}\n{'='*60}")

        for step in range(self.max_steps):
            self._log(f"\n── Step {step + 1} ──")

            raw = call_groq(messages, self.api_key, self.model)
            messages.append({"role": "assistant", "content": raw})

            parsed = parse_react_step(raw)
            self._log(f"Thought: {parsed['thought']}")
            self._log(f"Action:  {parsed['action']}")
            self._log(f"Input:   {parsed['action_input']}")

            if "finish" in parsed["action"]:
                self._log(f"\n✓ Final Answer:\n{parsed['action_input']}\n")
                return parsed["action_input"]

            if "wikipedia" in parsed["action"]:
                obs = search_wikipedia(parsed["action_input"])
                self._log(f"Observation:\n{obs[:400]}{'...' if len(obs)>400 else ''}")
            else:
                obs = f"Unknown action '{parsed['action']}'. Use wikipedia_search or finish."

            messages.append({"role": "user", "content": f"Observation: {obs}"})

        self._log("Max steps reached.")
        return None

    def _log(self, msg: str):
        if self.verbose:
            print(msg)


# ─── LangChain version ───────────────────────────────────────────────────────

def build_langchain_agent(groq_api_key: str, model: str = "llama-3.3-70b-versatile"):
    """
    LangChain ReAct agent using Groq as the LLM backend.
    Install: pip install langchain langchain-groq langchain-community wikipedia
    """
    from langchain_groq import ChatGroq
    from langchain_community.tools import WikipediaQueryRun
    from langchain_community.utilities import WikipediaAPIWrapper
    from langchain.agents import AgentExecutor, create_react_agent
    from langchain import hub

    llm = ChatGroq(
        model=model,
        groq_api_key=groq_api_key,
        temperature=0,
    )

    wiki_tool = WikipediaQueryRun(
        api_wrapper=WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=1200)
    )

    # Standard ReAct prompt — same Thought/Action/Action Input format
    prompt = hub.pull("hwchase17/react")

    agent = create_react_agent(llm, [wiki_tool], prompt)
    return AgentExecutor(agent=agent, tools=[wiki_tool], verbose=True, max_iterations=8)


# ─── Entry point ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    API_KEY = os.getenv("GROQ_API_KEY", "YOUR_GROQ_API_KEY_HERE")
    # Get your free key at https://console.groq.com/keys

    agent = ReActAgent(
        api_key=API_KEY,
        model="llama-3.3-70b-versatile",   # change to llama-3.1-8b-instant for speed
        max_steps=8,
        verbose=True,
    )

    queries = [
        "Who invented the World Wide Web and when?",
        "What is the Turing Award?",
        "Explain the history of the Python programming language.",
    ]

    result = agent.run(queries[0])
    print(f"\n{'='*60}\nFINAL: {result}")
