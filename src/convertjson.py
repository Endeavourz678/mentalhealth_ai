# src/make_qa_only.py
import json, csv, re, os
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
IN_JSON = BASE / "data" / "response.json"   # pastikan file intents ada di sini
OUT_QA  = BASE / "data" / "dataset_qa.csv" # only this will be written

def clean(s):
    if s is None: return ""
    return re.sub(r"\s+", " ", str(s)).strip()

if not IN_JSON.exists():
    print("ERROR: cannot find", IN_JSON)
    raise SystemExit(1)

with open(IN_JSON, "r", encoding="utf-8") as f:
    data = json.load(f)

intents = data.get("intents", []) if isinstance(data, dict) else data

qa_rows = []
qid = 1
for intent in intents:
    tag = (intent.get("tag") or f"T{qid}").upper()
    patterns = intent.get("patterns", []) or []
    responses = intent.get("responses", []) or []

    # choose shortest response for concise KB answer
    ans = clean(sorted([clean(r) for r in responses], key=len)[0]) if responses else ""

    # produce QA per pattern
    for p in patterns:
        pclean = clean(p)
        if not pclean: continue
        qa_rows.append([qid, pclean, ans, tag])
        qid += 1

    # optional aggregate doc per intent
    if patterns:
        ag = " | ".join(clean(p) for p in patterns[:6])
        agg_q = f"Intent {tag}: {ag}"
        qa_rows.append([qid, agg_q, ans, tag])
        qid += 1

# write only dataset_qa.csv (no header)
os.makedirs(BASE / "data", exist_ok=True)
with open(OUT_QA, "w", encoding="utf-8", newline='') as f:
    w = csv.writer(f)
    for r in qa_rows:
        w.writerow(r)

print(f"WROTE {len(qa_rows)} rows to {OUT_QA}")
