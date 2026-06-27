# ⚡ ReAct Agent — Wikipedia Search Engine

I built this project to demonstrate the power of the **ReAct (Reasoning + Acting) Framework** using the ultra-fast, free-tier **Groq API**. It allows an AI agent to answer factual questions by dynamically searching Wikipedia, analyzing observations, and reasoning step-by-step to arrive at a verified conclusion.

Rather than relying on heavy framework dependencies, I designed a **zero-dependency pure Python implementation** alongside an **interactive web-based playground** and a **LangChain-integrated script**.

---

## 🚀 Key Features

*   **Dual Implementations:**
    *   **Vanilla Python (Core):** Built using only Python's standard library (`urllib`, `re`, `json`) — no installation required!
    *   **LangChain Version:** An alternative runtime utilizing standard LangChain packages and community search tools.
*   **Dynamic Interactive UI:** A zero-setup browser-based application (`src/index.html`) featuring an interactive thought trace panel, live Wikipedia fetch indicators, and a visual prompt design explorer.
*   **Forced Grounding:** Eliminates hallucinations by forcing the LLM to write down its reasoning, select a search query, parse the Wikipedia result, and loop until it gathers sufficient facts.
*   **Groq API Integration:** Fully compatible with Groq's high-speed free endpoint, supporting state-of-the-art models like Llama 3.3, Llama 3.1, Gemma 2, and Mixtral.

---

## 📐 System Architecture & Flow

The agent runs in a structured loop. The model alternates between **Reasoning** (generating `Thought`) and **Acting** (generating `Action` and `Action Input`). Here is how the information flows:

```mermaid
graph TD
    User([User Question]) --> InitAgent[Initialize Chat History]
    InitAgent --> CallGroq[Call Groq LLM API]
    CallGroq --> ParseResponse{Parse Response}
    
    ParseResponse -->|Action: wikipedia_search| WikiTool[Call Wikipedia API]
    ParseResponse -->|Action: finish| OutputAnswer[Return Final Answer]
    
    WikiTool --> Obs[Observation: Page content & Summary]
    Obs --> AppendHistory[Append Observation to Chat History]
    AppendHistory --> CallGroq
```

### 🧠 The ReAct Loop (Step-by-Step)
For every turn, the agent outputs a structured block:
1.  **Thought:** The agent explains why it needs to search or why it has enough info to finish.
2.  **Action:** The tool to invoke (`wikipedia_search` or `finish`).
3.  **Action Input:** The parameter or final answer text.

Whenever a tool action is run, the result is appended back to the model's message history as an `Observation: <text>`, prompting the next loop iteration.

---

## 📂 Project Structure

```
react_agent/
├── src/
│   └── index.html          # Browser Playground - open directly, zero configuration
├── langchain_impl/
│   ├── agent.py            # Python Agent (contains both Stdlib and LangChain versions)
│   └── requirements.txt    # Python packages for LangChain variant
├── prompts/
│   └── system_prompt.txt   # Engineered system instructions forcing the ReAct cycle
└── README.md               # Documentation
```

---

## ⚡ Quick Start

### 🔑 Step 1: Get Your Free Groq API Key
1. Visit the [Groq Console](https://console.groq.com/keys).
2. Sign up/log in (completely free, no payment method required).
3. Create and copy your API key (starts with `gsk_`).

---

### 🌐 Method A: Interactive Web UI (Zero Setup)

I built an interactive web interface so you can visualize the reasoning chain in real-time.

1. Open [index.html](file:///d:/WNS/ReAct%20Agent/react_agent/src/index.html) in any web browser.
2. Paste your Groq API key in the password box at the top.
3. Choose your preferred model (e.g., `llama-3.3-70b-versatile`).
4. Type your query or choose an example chip and click **Run**.
5. Switch to the **Prompt Design** tab to inspect how the ReAct prompting is constructed block-by-block.

---

### 🐍 Method B: Zero-Dependency Python Agent

To run the lightweight, core Python agent using only Python's standard libraries:

```bash
# Set your Groq API key in your environment
$env:GROQ_API_KEY="gsk_..."  # Windows PowerShell
# OR
export GROQ_API_KEY="gsk_..." # Linux/macOS

# Run the script
python langchain_impl/agent.py
```

---

### 🦜 Method C: LangChain Python Agent

If you prefer using the LangChain runtime wrapper:

```bash
# 1. Install dependencies
pip install -r langchain_impl/requirements.txt

# 2. Configure environment
$env:GROQ_API_KEY="gsk_..."

# 3. Modify agent.py to run build_langchain_agent() or import and run it
python
```
```python
from langchain_impl.agent import build_langchain_agent
import os

agent_executor = build_langchain_agent(os.environ["GROQ_API_KEY"])
agent_executor.invoke({"input": "What is the Turing Award?"})
```

---

## 📊 Supported Groq Models

The agent performs best when using models optimized for complex instruction-following and reasoning.

| Model Name | Speed | Strengths / Best For | Context Window | Cost |
| :--- | :--- | :--- | :--- | :--- |
| **`llama-3.3-70b-versatile`** | Medium | Complex reasoning, strict format compliance | 128k tokens | **Free** |
| **`llama-3.1-8b-instant`** | Ultra-Fast | Quick queries, testing, low latency | 128k tokens | **Free** |
| **`gemma2-9b-it`** | Fast | High quality outputs, Google architecture | 8k tokens | **Free** |
| **`mixtral-8x7b-32768`** | Medium | Handling longer inputs and complex templates | 32k tokens | **Free** |

---

## 🛠️ Prompt Design & Engineering

The core logic of the ReAct agent is guided by the system prompt stored in [system_prompt.txt](file:///d:/WNS/ReAct%20Agent/react_agent/prompts/system_prompt.txt). I structured it into 5 distinct parts:

1.  **Role Definition:** Identifies the agent's persona and mandates step-by-step reasoning.
2.  **Tool Registry:** Registers `wikipedia_search(query)` and `finish(answer)` with strict usage descriptions.
3.  **Strict Output Format:** Declares the precise three-line format containing `Thought:`, `Action:`, and `Action Input:`.
4.  **Behavioral Rules:** Prevents typical LLM failure modes (e.g. hallucinating, omitting reasoning steps, giving up early).
5.  **Recency Anchor:** Restates formatting rules at the end of the prompt to exploit LLM recency bias for high parsing reliability.

---

## 📖 References

*   **Paper:** [Yao et al., "ReAct: Synergizing Reasoning and Acting in Language Models" (ICLR 2023)](https://arxiv.org/abs/2210.03629)
*   **Frameworks:** [LangChain Documentation](https://python.langchain.com/)
*   **Infrastructure:** [Groq Cloud Platform](https://console.groq.com/)
