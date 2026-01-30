# Agentic Discovery Engine 🚀

An autonomous multi-agent pipeline built with **LangGraph** and **Claude 4.5 Sonnet**. It transforms high-level product ideas into fully audited technical specifications.

## 🌟 Highlights
* **Multi-Agent Orchestration:** Uses a Directed Acyclic Graph (DAG) to coordinate specialized agents.
* **Cost-Optimized:** Integrated SQLite caching layer to reduce API spend by up to 90%.
* **Automated Documentation:** Generates professional reports featuring architecture and security audits.

## 🏗️ Architecture
The system utilizes a state-driven workflow where each node specializes in a specific engineering domain:

1. **Analyst:** Requirements engineering and entity extraction.
2. **Architect:** Cloud-native system design (AWS focus).
3. **Reviewer:** Adversarial security and scalability audit.

## 🚀 Getting Started

### 1. Prerequisites
* **Python 3.12+**
* **Anthropic API Key**

### 2. Installation
Run these commands in your terminal:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .\.venv\Scripts\activate
pip install langchain langchain-community langchain-anthropic langgraph python-dotenv
```

### 3. Configuration
Create a file named `.env` and add:

```text
ANTHROPIC_API_KEY=your_api_key_here
```

### 4. Usage
Run the engine:

```bash
python discovery_engine.py
```

## 📊 Performance & Cost Optimization

| Feature | Method | Benefit |
| :--- | :--- | :--- |
| **Caching** | SQLite persistence | 90% cost reduction during development |
| **Latency** | Local .db lookup | Near-instant reruns for cached prompts |
| **Stability** | UTF-8 Enforcement | Prevents 'charmap' crashes on Windows |