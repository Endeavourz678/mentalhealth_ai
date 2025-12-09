# src/api_client.py
import os
from pathlib import Path
from dotenv import load_dotenv
import openai

BASE = Path(__file__).resolve().parents[1]
load_dotenv(BASE / ".env")   # load .env once, safely

def _get_env(name):
    v = os.getenv(name)
    if v is None:
        return None
    # defensive cleanup
    v = v.strip()
    # if multiple lines somehow, take first line
    v = v.splitlines()[0].strip()
    return v

OPENAI_API_KEY = _get_env("OPENAI_API_KEY")
OPENAI_MODEL = _get_env("OPENAI_MODEL") or "gpt-4o-mini"
EMB_MODEL = _get_env("EMB_MODEL") or "all-MiniLM-L6-v2"

def _mask(k):
    if not k: return None
    return k[:6] + "..." + k[-6:]

if not OPENAI_API_KEY:
    # raise to fail-fast during startup if desired; otherwise print warning
    print("[api_client] WARNING: OPENAI_API_KEY not set or empty.")
else:
    # extra sanity check: ensure env value does not accidentally contain other var names
    if "OPENAI_MODEL" in OPENAI_API_KEY or "\\n" in OPENAI_API_KEY or "=" in OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY appears to contain invalid content. Please fix .env")
    openai.api_key = OPENAI_API_KEY
    print(f"[api_client] OPENAI_API_KEY loaded (masked): {_mask(OPENAI_API_KEY)}")
    print(f"[api_client] OPENAI_MODEL = {OPENAI_MODEL}, EMB_MODEL = {EMB_MODEL}")

def call_chat_completion(system_prompt: str, user_prompt: str, model: str = None, temperature: float = 0.2, max_tokens: int = 512):
    mdl = model or OPENAI_MODEL
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY missing; cannot call OpenAI.")
    try:
        resp = openai.ChatCompletion.create(
            model=mdl,
            messages=[
                {"role":"system","content": system_prompt},
                {"role":"user","content": user_prompt}
            ],
            temperature=temperature,
            max_tokens=max_tokens
        )
        return resp
    except Exception as e:
        # bubble up with clear message
        raise RuntimeError(f"OpenAI call failed: {e}")
