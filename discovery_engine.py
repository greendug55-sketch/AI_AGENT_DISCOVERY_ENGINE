import os
from typing import TypedDict, List
from dotenv import load_dotenv
from langgraph.graph import StateGraph, END
from langchain_anthropic import ChatAnthropic

#enable caching of claude responses
from langchain_core.globals import set_llm_cache
from langchain_community.cache import SQLiteCache

set_llm_cache(SQLiteCache(database_path=".langchain.db"))

# 1. Load your API key from the .env file
load_dotenv()

# 2. Define our Shared Memory (The State)
class AgentState(TypedDict):
    idea: str
    requirements: List[str]
    architecture_plan: str
    risks: List[str]
    current_agent: str
    revision_count: int
    total_input_tokens: int
    total_output_tokens: int
    total_cost: float = 0.0


# 3. Initialize the "Brain" (Claude 3.5 Sonnet is the gold standard for this)
#llm = ChatAnthropic(model="claude-3-5-sonnet-20241022", temperature=0)
#llm = ChatAnthropic(model="claude-3-7-sonnet-20250219", temperature=0)
llm = ChatAnthropic(model="claude-sonnet-4-5-20250929", temperature=0)

# --- AGENT FUNCTIONS (The Nodes) ---
def analyst_agent(state: AgentState):
    print("--- ANALYST: Identifying requirements ---")
    prompt = f"Extract 5 core technical requirements for this idea: {state['idea']}. Return a simple bulleted list."
    response = llm.invoke(prompt)
    
    # We return an update to the State
    return {
        "requirements": [response.content],
        "current_agent": "Analyst"
    }

def architect_agent(state: AgentState):
    print("--- ARCHITECT: Designing AWS Stack ---")
    prompt = f"Based on these requirements: {state['requirements']}, suggest a modern AWS-native architecture. Focus on scalability and Tech-for-Good cost efficiency."
    response = llm.invoke(prompt)
    
    return {
        "architecture_plan": response.content,
        "current_agent": "Architect"
    }

def reviewer_agent(state: AgentState):
    print("--- REVIEWER: Identifying Risks ---")
    prompt = (f"Review the following architecture plan: {state['architecture_plan']}."
        "Identify 3 critical risks. Format each risk as follows:\n"
        "### [Risk Name]\n"
        "**Category:** [Security/Scalability/Cost]\n"
        "**Impact:** [Description of the impact]\n"
        "**Mitigation:** [One sentence on how to fix it]\n")
    response = llm.invoke(prompt)
    
    return {
        "risks": [response.content],
        "current_agent": "Reviewer"
    }

# --- THE GRAPH CONSTRUCTION ---
# Define the flow
workflow = StateGraph(AgentState)

# Add our nodes
workflow.add_node("analyst", analyst_agent)
workflow.add_node("architect", architect_agent)
workflow.add_node("reviewer", reviewer_agent)

# Set the entry point and the edges (The Flow)
workflow.set_entry_point("analyst")
workflow.add_edge("analyst", "architect")
workflow.add_edge("architect", "reviewer")
workflow.add_edge("reviewer", END)

# Compile the graph
app = workflow.compile()

# --- EXECUTION ---

if __name__ == "__main__":
    print("Starting the Discovery Engine...")
    initial_input = {
        "idea": "An app that matches surplus food from supermarkets to local shelters using real-time logistics."
    }
    
    try:
        final_state = app.invoke(initial_input)
        
        print("\n" + "="*50)
        print("FINAL ARCHITECTURE PLAN:")
        print(final_state["architecture_plan"])
        
        print("\n" + "="*50)
        print("FINAL RISKS:")
        clean_risks = "".join(final_state["risks"])
        print(clean_risks)

        print("\n" + "="*50)
        print("COST & USAGE TRACKING:")
        # Note: This works if you use the .invoke() return metadata
        # Claude 4.5 is roughly $3 per million input tokens / $15 per million output
        print(f"Final Agent State reached by: {final_state.get('current_agent')}")
        print(f"Total Input Tokens: {final_state.get('total_input_tokens', 0)}")
        print(f"Total Output Tokens: {final_state.get('total_output_tokens', 0)}")
        print(f"Total Cost: ${final_state.get('total_cost', 0):.2f}")
        print("="*50)

        # --- STEP 1: CLEAN THE DATA ---
        # Since 'requirements' and 'risks' might be lists, we join them into single strings
        requirements_text = "\n".join(final_state.get('requirements', []))
        risks_text = "".join(final_state.get('risks', [])) # Reviewer output usually already has formatting

        # --- STEP 2: DEFINE THE TEMPLATE ---
        report_template = f"""# Technical Discovery: {initial_input['idea']}

        ## 1. Project Overview
        This document outlines the technical requirements and architectural design for the project, 
        audited by an automated multi-agent discovery pipeline.

        ## 2. Core Requirements
        {requirements_text}

        ## 3. Proposed AWS Architecture
        {final_state.get('architecture_plan', 'No plan generated.')}

        ## 4. Security & Scalability Audit
        > **Warning:** These risks were identified by the Reviewer Agent and require mitigation.
        {risks_text}

        ---
        *Report generated on: 2026-01-30*
        *Engine: Claude 4.5 Sonnet*
        *Architect: DG*
        """
        # --- STEP 3: WRITE TO FILE ---
        with open("discovery_report.md", "w", encoding="utf-8") as f:
            f.write(report_template)

        print("🚀 Report successfully exported to discovery_report.md")
        print("\n" + "="*50)
        print("✅ DISCOVERY COMPLETE")
        print("📄 Report saved to: technical_discovery_report.md")
        print("\n" + "="*50)
        
    except Exception as e:
        print(f"An error occurred: {e}")
        print("\n" + "="*50)
        print("❌ DISCOVERY FAILED")
        print("="*50)
        print("Please check the error message above.")
        print("="*50)
        print("You can try running the script again.")
        print("="*50)
        print("If the problem persists, please contact support.")
        print("="*50)
        print("Thank you for using the Discovery Engine.")
        print("="*50)