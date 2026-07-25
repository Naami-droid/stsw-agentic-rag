import os
import json
import logging
from typing import List, Dict
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from langchain_core.messages import HumanMessage, AIMessage

# Import your pre-configured chain from engine.py
from src.engine import rag_chain 

app = FastAPI(title="STSW Safety API")
HISTORY_FILE = "chat_history.json"

class ChatRequest(BaseModel):
    question: str
    history: List[Dict[str, str]] = [] # Frontend passes current session history

def load_local_history():
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r") as f:
                return json.load(f) # Remove the [-5:] limit here
        except Exception:
            return []
    return []

def save_to_local_history(question: str, answer: str):
    history = load_local_history()
    history.append({"question": question, "answer": answer})
    # Increase or remove the limit to keep the full history
    with open(HISTORY_FILE, "w") as f:
        json.dump(history, f, indent=2)

@app.post("/chat")
async def chat_endpoint(request: ChatRequest):
    try:
        formatted_history = []
        for msg in request.history:
            if msg["role"] == "user":
                formatted_history.append(HumanMessage(content=msg["content"]))
            elif msg["role"] == "assistant":
                formatted_history.append(AIMessage(content=msg["content"]))

        # INVOKE THE AGENT
        result = await rag_chain.ainvoke({
            "question": request.question,
            "chat_history": formatted_history
        })

        # result is already {"answer": "...", "page_numbers": [...]} 
        # from our previous engine.py update
        save_to_local_history(request.question, result["answer"])
        return result

    except Exception as e:
        logging.error(f"Chain error: {str(e)}")
        raise HTTPException(status_code=500, detail="The Safety Brain encountered an error.")

@app.get("/history/load")
async def get_startup_history():
    """Initial extraction of last 5 messages for Streamlit load."""
    return load_local_history()

@app.delete("/history/clear")
async def clear_history():
    """Wipes the local JSON history file."""
    try:
        if os.path.exists(HISTORY_FILE):
            os.remove(HISTORY_FILE)
        return {"status": "success", "message": "Chat history cleared."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))