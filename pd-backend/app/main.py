"""NeuroScreen API. Run: uvicorn app.main:app --reload"""
import io, os, sqlite3, json, time
from functools import lru_cache
import numpy as np, pandas as pd, joblib
from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from PIL import Image
from . import features as F

BASE = os.path.dirname(os.path.dirname(__file__))
MODELS = os.path.join(BASE, "models")
DISCLAIMER = "AI-assisted screening estimate only. Not a medical diagnosis. Please consult a neurologist."
app = FastAPI(title="NeuroScreen API", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

@lru_cache(None)
def bundle(name):
    p = os.path.join(MODELS, f"{name}.joblib")
    if not os.path.exists(p):
        raise HTTPException(503, f"Model '{name}' not trained yet. Run training/train.py.")
    return joblib.load(p)

def reply(module, prob, b, x=None, extra=None):
    out = {"module": module, "probability": round(float(prob), 4), "risk_score": round(float(prob) * 100),
           "model_cv": b["metrics"], "disclaimer": DISCLAIMER}
    if x is not None and "mu0" in b:
        out["drivers"] = F.drivers(b, np.asarray(x, float))
    return {**out, **(extra or {})}

def predict(b, x):
    x = np.asarray(x, float).reshape(1, -1)
    return b["model"].predict_proba(x)[0, 1]

async def read(file: UploadFile, limit=30_000_000):
    data = await file.read()
    if not data or len(data) > limit:
        raise HTTPException(400, "Empty or too large file.")
    return data

@app.get("/api/health")
def health():
    return {"ok": True, "models": sorted(f[:-7] for f in os.listdir(MODELS) if f.endswith(".joblib"))}

@app.get("/api/models")
def models():
    return {m: bundle(m)["metrics"] for m in ("voice", "hand_spiral", "gait", "tremor", "face_emotion")} | {"ensemble_weights": weights()}

@app.post("/api/predict/voice")
async def p_voice(file: UploadFile = File(...)):
    try:
        feats = F.voice_features(F.load_audio(await read(file)))
    except ValueError as e:
        raise HTTPException(422, str(e))
    except Exception:
        raise HTTPException(415, "Could not read audio. Send a WAV file.")
    b = bundle("voice"); x = [feats.get(k, np.nan) for k in b["features"]]
    return reply("voice", predict(b, x), b, x, {"measured": {k: round(float(feats[k]), 4) for k in ("f0_mean", "jitter", "shimmer", "hnr_mean")}})

@app.post("/api/predict/handwriting")
async def p_hand(file: UploadFile = File(...), kind: str = Form("spiral")):
    if kind not in ("spiral", "wave"): raise HTTPException(422, "kind must be spiral or wave")
    try:
        x = F.handwriting_features(Image.open(io.BytesIO(await read(file))))
    except ValueError as e:
        raise HTTPException(422, str(e))
    except Exception:
        raise HTTPException(415, "Could not read image. Send PNG or JPG.")
    b = bundle(f"hand_{kind}")
    return reply("handwriting", predict(b, x), b, None, {"kind": kind})

class HandFeatures(BaseModel):
    kind: str = "spiral"
    values: dict

@app.post("/api/predict/handwriting-features")
def p_handpd(r: HandFeatures):
    """HandPD-style numeric features (RMS, MAX_HT, ...), e.g. from a digitising pen."""
    b = bundle(f"handpd_{r.kind}")
    x = [r.values.get(k, np.nan) for k in b["features"]]
    return reply("handwriting", predict(b, x), b, x)

@app.post("/api/predict/gait")
async def p_gait(file: UploadFile = File(...)):
    try:
        feats = F.gait_features(F.read_gait_bytes(await read(file, 80_000_000)))
    except ValueError as e:
        raise HTTPException(422, str(e))
    except Exception:
        raise HTTPException(415, "Could not read gait file (19 columns, tab or comma separated).")
    b = bundle("gait"); x = [feats.get(k, np.nan) for k in b["features"]]
    return reply("gait", predict(b, np.nan_to_num(x, nan=0.0) if np.isnan(x).all() else x), b, x)

@app.post("/api/predict/tremor")
async def p_tremor(file: UploadFile = File(...)):
    """Accepts a CSV with ALAMEDA-style window features (one row per 20 s window)."""
    b = bundle("tremor")
    try:
        df = pd.read_csv(io.BytesIO(await read(file)))
    except Exception:
        raise HTTPException(415, "Could not read CSV.")
    miss = [c for c in b["features"] if c not in df.columns]
    if len(miss) > 10: raise HTTPException(422, f"Missing {len(miss)} ALAMEDA feature columns, e.g. {miss[:3]}")
    X = df.reindex(columns=b["features"]).replace([np.inf, -np.inf], np.nan).values
    p = b["model"].predict_proba(X)[:, 1]
    return reply("tremor", p.mean(), b, None, {"windows": len(p), "experimental": True,
        "warning": "Tremor model did not generalise to unseen subjects (AUC ~0.5). Shown for information; excluded from the combined score."})

@app.post("/api/predict/face")
async def p_face(file: UploadFile = File(...), expected: str = Form("happy")):
    """Expressivity proxy: asks for a posed expression and scores how weakly it is shown."""
    if expected not in F.EMOTIONS: raise HTTPException(422, f"expected must be one of {F.EMOTIONS}")
    try:
        x = F.face_features(Image.open(io.BytesIO(await read(file))).convert("RGB"))
    except Exception:
        raise HTTPException(415, "Could not read image.")
    b = bundle("face_emotion"); pr = b["model"].predict_proba([x])[0]
    sc = 1 - pr[F.EMOTIONS.index(expected)]
    return {"module": "face", "probability": round(float(sc), 4), "risk_score": round(float(sc) * 100),
            "emotion_probs": {e: round(float(v), 3) for e, v in zip(F.EMOTIONS, pr)}, "experimental": True,
            "warning": "No Parkinson's-labelled face data was available. This is an unvalidated expressivity proxy, excluded from the combined score.",
            "model_cv": b["metrics"], "disclaimer": DISCLAIMER}

# ---------------- ensemble ----------------
def weights():
    """Weight = how far each module's grouped-CV AUC is above 0.6. Modules at or below that get 0."""
    w = {}
    for key, name in (("voice", "voice"), ("handwriting", "hand_spiral"), ("gait", "gait"), ("tremor", "tremor")):
        w[key] = max(bundle(name)["metrics"]["auc"] - 0.6, 0.0)
    w["face"] = 0.0
    return {k: round(v, 3) for k, v in w.items()}

class EnsembleIn(BaseModel):
    probabilities: dict[str, float]

@app.post("/api/ensemble")
def ensemble(r: EnsembleIn):
    w = weights(); used = {k: v for k, v in r.probabilities.items() if w.get(k, 0) > 0}
    if not used:
        raise HTTPException(422, "No usable module scores. Send at least one of: " + ", ".join(k for k, v in w.items() if v > 0))
    tw = sum(w[k] for k in used)
    logit = lambda p: np.log(np.clip(p, .02, .98) / (1 - np.clip(p, .02, .98)))
    z = sum(w[k] * logit(p) for k, p in used.items()) / tw
    p = float(1 / (1 + np.exp(-z)))
    band = "low" if p < .35 else "moderate" if p < .65 else "elevated"
    contrib = {k: round(w[k] / tw * 100) for k in used}
    return {"probability": round(p, 4), "risk_score": round(p * 100), "band": band, "weights_used_pct": contrib,
            "ignored": [k for k in r.probabilities if k not in used],
            "method": "Weighted late fusion in logit space. A trained stacking model needs data from the same people across modalities, which these datasets do not provide.",
            "recommendations": recs(band), "disclaimer": DISCLAIMER}

def recs(band):
    r = ["Stay physically active: walking, balance and stretching exercises.", "Keep a regular sleep routine.", "Repeat the screening every few months."]
    if band != "low": r.insert(0, "Book a visit with a neurologist and bring these results.")
    return r

# ---------------- history (SQLite) ----------------
DB = os.path.join(BASE, "history.db")
def db():
    c = sqlite3.connect(DB); c.execute("create table if not exists h(id integer primary key, ts real, payload text)"); return c

@app.post("/api/history")
def add_hist(payload: dict):
    with db() as c: c.execute("insert into h(ts,payload) values(?,?)", (time.time(), json.dumps(payload)))
    return {"saved": True}

@app.get("/api/history")
def get_hist():
    with db() as c:
        return [{"id": i, "ts": t, **json.loads(p)} for i, t, p in c.execute("select * from h order by id desc limit 50")]

if os.path.isdir(os.path.join(BASE, "static")):
    app.mount("/", StaticFiles(directory=os.path.join(BASE, "static"), html=True), name="static")
