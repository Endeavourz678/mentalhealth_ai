import re, json
from classifier import *
from retriever import Retriever
import joblib
import openai
import os
from dotenv import load_dotenv
BASE = os.path.dirname(os.path.dirname(__file__))
os.environ["TOKENIZERS_PARALLELISM"] = "false"

openai.api_key = open(os.path.join(BASE, ".env")).read().split("=")[1].strip()

clf = joblib.load(os.path.join(BASE, "models", "clf.joblib"))
retriever = Retriever()

SYSTEM_PROMPT = """
You are a mental health support assistant (non-therapist). Return JSON only.
Schema:
{
 "label": "...",
 "confidence": 0.0-1.0,
 "evidence": ["..."],
 "reply": "1-3 empathic sentences",
 "recommendation": "next step",
 "escalate": false
}
"""

def detect_risk(t):
    return any(k in t.lower() for k in [
        "kill myself", "end my life", "suicide", "want to die"
    ])

def ask_llm(context, message):
    resp = openai.ChatCompletion.create(
        model="gpt-4o-mini",
        messages=[
            {"role":"system","content":SYSTEM_PROMPT},
            {"role":"user","content":f"CONTEXT:\n{context}\n\nUSER:\n{message}"}
        ]
    )
    return json.loads(resp["choices"][0]["message"]["content"])

def handle_message(text):
    if detect_risk(text):
        return {
            "label":"RISK_SUICIDE",
            "reply":"If you are in immediate danger, please contact emergency services now.",
            "escalate":True
        }

    pred = clf.predict([text])[0]
    conf = max(clf.predict_proba([text])[0])

    if conf >= 0.85:
        sn = retriever.get(text)
        return {
            "label": pred,
            "confidence":conf,
            "reply": sn[0],
            "evidence": sn
        }

    sn = retriever.get(text)
    return ask_llm("\n".join(sn), text)
