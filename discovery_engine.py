import os
import textwrap
from typing import TypedDict, List
from dotenv import load_dotenv
from langgraph.graph import StateGraph, END
from langchain_anthropic import ChatAnthropic

#enable caching of claude responses
from langchain_core.globals import set_llm_cache
from langchain_community.cache import SQLiteCache

set_llm_cache(SQLiteCache(database_path=".langchain.db"))

# Load your API key from the .env file
load_dotenv()


# Define our Shared Memory (The State)
class AgentState(TypedDict):
    idea: str
    requirements: List[str]
    architecture_plan: str
    risks: List[str]
    summary: str 
    critique: str
    current_agent: str
    revision_count: int


# Initialize the "Brain" (Claude 3.5 Sonnet is the gold standard for this)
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
    prompt = (f"Based on these requirements: {state['requirements']}, suggest a modern AWS-native architecture. " 
        "Focus on scalability and Tech-for-Good cost efficiency." "Return a detailed architecture plan with the following sections: "
        "- Overview "
        "- Core Components "
        "- Data Flow "
        "- Security & Compliance "
        "- Cost Optimization "
        "- Future Scalability "
        "- Implementation Steps ")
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

def manager_node(state: AgentState):
    print("--- MANAGER: Auditing and Summarizing the project ---")
    current_count = state.get("revision_count", 0)

    prompt = f"""
        You are the Project Manager. Review this discovery for the idea: {state['idea']}.
        Review this draft: {state['architecture_plan']}
        Against these risks: {state['risks']}

        CRITICAL REQUIREMENTS:
        1. Does the architecture specify EXACT AWS services (e.g., 'DynamoDB' instead of just 'a database')?
        2. Does it mention encryption at rest and in transit?
        3. Is there a clear cost-saving measure mentioned?

        STRICT INSTRUCTIONS:
        - If the plan is missing any of the 3 requirements above, you MUST respond with 'REJECTED' 
        and give specific instructions to the Architect.
        - If it is perfect, respond with 'APPROVED' and provide a 2-sentence Executive Summary.
        
        (Attempt limit check: If this is attempt #3, you must APPROVE regardless.)
        """

    response = llm.invoke(prompt)
    return {
        "summary": response.content,
        "critique": response.content, # We store the full response to check for 'APPROVED'
        "revision_count": current_count + 1,
        "current_agent": "Manager"
    }

# manager logic depending on the critique
def route_decision(state: AgentState):
   # If Manager approves OR we've run out of attempts
    if "APPROVED" in state["critique"].upper() or state.get("revision_count", 0) >= 3:
        print("MANAGER ACCEPTED: Final architecture plan is ready to be implemented!")
        return END
    else:
        print("MANAGER REJECTED: Sending back to Architect for revisions!")
        return "architect"

# --- THE GRAPH CONSTRUCTION ---
# Define the flow
workflow = StateGraph(AgentState)

# Add our nodes
workflow.add_node("analyst", analyst_agent)
workflow.add_node("architect", architect_agent)
workflow.add_node("reviewer", reviewer_agent)
workflow.add_node("manager", manager_node)
# Set the entry point and the edges (The Flow)
workflow.set_entry_point("analyst")
workflow.add_edge("analyst", "architect")
workflow.add_edge("architect", "reviewer")
workflow.add_edge("reviewer", "manager")
# The Conditional Edge (The Logic Gate)
workflow.add_conditional_edges(
    "manager",
    route_decision,
    {
        END: END,
        "architect": "architect" # Send back for rework
    }
)

# Compile the graph
app = workflow.compile()

# --- EXECUTION ---

if __name__ == "__main__":
    print("Starting the Discovery Engine...")
    initial_input = {
        "idea": "An app that matches surplus food from supermarkets to local shelters using real-time logistics.",
        "revision_count": 0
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

        # --- STEP 1: CLEAN THE DATA ---
        # Since 'requirements' and 'risks' might be lists, we join them into single strings
        requirements_text = "\n".join(final_state.get('requirements', []))
        risks_text = "".join(final_state.get('risks', [])) # Reviewer output usually already has formatting
        audit_text = "✅ Approved" if "APPROVED" in final_state.get('critique', '').upper() else "⚠️ Final Iteration reached"
        revisions_text = final_state.get('revision_count', 0)

        # --- STEP 2: DEFINE THE TEMPLATE ---
        report_template = f"""# Technical Discovery: {initial_input['idea']}

# 1. Executive Summary (Manager's Audit)
{final_state.get('summary', 'No summary generated.')}

**Audit Status:** {audit_text}
**Total Revisions:** {revisions_text}

# 2. Core Requirements
{requirements_text}

# 3. Proposed AWS Architecture
{final_state.get('architecture_plan', 'No plan generated.')}

# 4. Security & Scalability Audit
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