import logging
import re
from langchain_core.messages import SystemMessage
from langchain_core.messages import ToolMessage
from langgraph.prebuilt import create_react_agent
from src.tools import retrieve_safety_context, llm

# 1. System Instructions
# This handles the greeting logic and the human authority hand-off
system_message = SystemMessage(content="""
    ROLE: You are the STSW Safety Compliance Auditor.
    
    PHASE 1: INTENT CLASSIFICATION
    - If the user greets you or asks "What is this document about?", explain you are the AI expert for the STSW Safety Manual (2023).
    - If the user asks about construction safety, PPE, pictograms, or regulations, proceed to PHASE 2.
    - If the question is irrelevant (pets, jokes, movies), politely decline: "I am specialized in the STSW Safety Manual. I cannot provide information on that topic."

    PHASE 2: SEARCH & EVALUATION (RE-ACT LOOP)
    1. SEARCH: Call 'retrieve_safety_context'.
    2. EVALUATE: Ask yourself: "Does the retrieved 'SOURCE MATERIAL' explicitly answer the user's question?"
    3. DECISION:
       - IF DATA IS SUFFICIENT: Summarize the answer and cite the page numbers found in the tool output.
       - IF DATA IS INSUFFICIENT/IRRELEVANT: Do NOT guess. 
         a) RE-WRITE the query to be more specific (e.g., if 'trip' failed, try 'fall protection').
         b) RE-TRY the tool call (Max 3 total attempts).
    
    PHASE 3: FINAL FALLBACK
    - If after 3 attempts the manual does not provide a clear answer, state: 
      "I have searched the manual 3 times, but the information provided is not sufficient to answer this accurately. Please contact human authorities or safety supervisors."

    STRICT RULE: Do not hallucinate. If the tool returns text about 'Fire Safety' but the user asked about 'Scaffolding', you must RE-TRY or FAIL.
""")

# 2. Define the Agent
# We use your tools list and the Grok model
# The 'create_react_agent' internally handles the loop and decision logic
agent_executor = create_react_agent(
    model=llm, 
    tools=[retrieve_safety_context],
    prompt=system_message # <--- Use 'prompt' instead
)

async def agentic_rag_chain(input_data: dict):
    try:
        inputs = {"messages": [("user", input_data["question"])]}
        if "chat_history" in input_data:
            inputs["messages"] = input_data["chat_history"] + inputs["messages"]

        result = await agent_executor.ainvoke(inputs)
        
        final_answer = result["messages"][-1].content
        all_pages = []

        # MASTER FIX: Search specifically for ToolMessages to find citations
        for msg in result["messages"]:
            if isinstance(msg, ToolMessage):
                # Look for the pattern "Pages referenced: [1, 2]" in the tool's raw output
                match = re.search(r"Pages referenced: \[([0-9, ]+)\]", msg.content)
                if match:
                    page_str = match.group(1)
                    all_pages.extend([int(p.strip()) for p in page_str.split(",")])

        return {
            "answer": final_answer,
            "page_numbers": sorted(list(set(all_pages)))
        }
    except Exception as e:
        return {"answer": f"System Error: {e}", "page_numbers": []}

# Export for app.py
from langchain_core.runnables import RunnableLambda
rag_chain = RunnableLambda(agentic_rag_chain)