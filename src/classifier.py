# src/classifier.py
import os
from pathlib import Path
import pandas as pd
import joblib
import sys
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

BASE = Path(__file__).resolve().parents[1]
DATA_PATH = BASE / "data" / "dataset_user.csv"
MODEL_OUT = BASE / "models" / "clf.joblib"

def try_load_csv(path: Path):
    # Try with header first
    try:
        df = pd.read_csv(path, engine="python", on_bad_lines="skip", encoding="utf-8")
    except Exception as e1:
        print("[WARN] failed to read with default args:", e1)
        try:
            df = pd.read_csv(path, header=None, engine="python", on_bad_lines="skip", encoding="utf-8")
        except Exception as e2:
            print("[ERROR] cannot read CSV:", e2)
            raise

    # If we don't have named columns, try to detect common layouts
    cols = [str(c).lower() for c in df.columns]
    print("[INFO] initial columns detected:", df.columns.tolist())

    # If 'text' in columns, use it. If not, try common alternatives
    if "text" in cols:
        # keep as-is
        df = df.rename(columns={df.columns[cols.index("text")]: "text"})
        # attempt label column
        if "label" in cols:
            df = df.rename(columns={df.columns[cols.index("label")]: "label"})
    else:
        # if headerless, common layout: id, text, label  -> headerless -> columns [0,1,2]
        # if df has exactly 3 columns, assume (id, text, label)
        if df.shape[1] == 3:
            print("[INFO] assuming columns = id, text, label (no header). Renaming...")
            df.columns = ["id", "text", "label"]
        # if 2 columns, assume (text,label)
        elif df.shape[1] == 2:
            print("[INFO] assuming columns = text, label (no header). Renaming...")
            df.columns = ["text", "label"]
        else:
            # try to find likely text column by name patterns
            text_candidates = [c for c in df.columns if any(k in str(c).lower() for k in ["text","message","utterance","query","input"])]
            label_candidates = [c for c in df.columns if any(k in str(c).lower() for k in ["label","tag","intent","class"])]
            if text_candidates:
                df = df.rename(columns={text_candidates[0]: "text"})
                if label_candidates:
                    df = df.rename(columns={label_candidates[0]: "label"})
            else:
                # give up with helpful message
                raise RuntimeError(f"Could not detect 'text' column. Found columns: {df.columns.tolist()}. Please ensure dataset_user.csv has columns 'text' and 'label', or is in format (id,text,label) or (text,label).")

    # final normalization
    df["text"] = df["text"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.strip().str.upper()
    # drop empty rows
    before = len(df)
    df = df.dropna(subset=["text", "label"])
    after = len(df)
    print(f"[INFO] loaded {after} usable rows (dropped {before-after} rows missing text/label)")
    return df

def train_and_save():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")
    df = try_load_csv(DATA_PATH)

    if df.empty:
        raise RuntimeError("No usable rows in dataset after cleaning.")

    X = df["text"].tolist()
    y = df["label"].tolist()

    # simple stratify handling
    from collections import Counter
    vc = Counter(y)
    strat = y if min(vc.values()) >= 2 and len(df) >= 5 else None

    test_size = 0.2 if len(df) >= 10 else 0.3
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, stratify=strat, random_state=42)

    print(f"[TRAIN] Train size: {len(Xtr)} | Val size: {len(Xte)} | Classes: {sorted(list(set(y)))}")

    pipe = make_pipeline(
        TfidfVectorizer(ngram_range=(1,2), max_features=20000),
        LogisticRegression(max_iter=2000)
    )
    pipe.fit(Xtr, ytr)

    os.makedirs(MODEL_OUT.parent, exist_ok=True)
    joblib.dump(pipe, MODEL_OUT)
    print("[TRAIN] Saved classifier to:", MODEL_OUT)

    if len(Xte) > 0:
        ypred = pipe.predict(Xte)
        print("\n[VAL] Classification report:\n")
        print(classification_report(yte, ypred, zero_division=0))

if __name__ == "__main__":
    train_and_save()
