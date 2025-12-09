# src/server.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from orchestrator import Orchestrator

app = FastAPI(title="MentalHealth RAG Chatbot")
orch = Orchestrator()

class ChatRequest(BaseModel):
    message: str

@app.post("/chat")
def chat(req: ChatRequest):
    try:
        return orch.handle(req.message)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
def health():
    return {"status":"ok"}
