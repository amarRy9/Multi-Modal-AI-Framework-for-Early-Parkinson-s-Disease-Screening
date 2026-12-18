"""Smoke test with real files. Run: python tests_smoke.py DATA_DIR"""
import sys, glob, io
from fastapi.testclient import TestClient
from app.main import app
d = sys.argv[1]; c = TestClient(app); out = {}
def post(url, path, **kw):
    r = c.post(url, files={"file": (path.split("/")[-1], open(path, "rb"))}, data=kw); return r.status_code, r.json()
print(c.get("/api/health").json())
for lab, pat in (("healthy", "Voice_Dataset/Healthy/healthy_100.wav"), ("pd", "Voice_Dataset/Parkinsons/*_100.wav")):
    f = glob.glob(f"{d}/{pat}")[0]; s, j = post("/api/predict/voice", f); print("voice", lab, s, j.get("risk_score"), j.get("drivers", [])[:2]); out["voice"] = j["probability"]
for cls in ("healthy", "parkinson"):
    f = sorted(glob.glob(f"{d}/spiral/testing/{cls}/*.png"))[0]; s, j = post("/api/predict/handwriting", f, kind="spiral"); print("spiral", cls, s, j.get("risk_score"))
    out["handwriting"] = j["probability"]
for g in ("GaCo08_01", "GaPt15_10"):
    s, j = post("/api/predict/gait", f"{d}/gait-in-parkinsons-disease-1.0.0/{g}.txt"); print("gait", g, s, j.get("risk_score"), j.get("drivers", [])[:2])
    out["gait"] = j["probability"]
s, j = post("/api/predict/tremor", f"{d}/ALAMEDA_PD_tremor_dataset.csv"); print("tremor", s, j.get("risk_score"), j.get("windows"))
print("bad voice:", c.post("/api/predict/voice", files={"file": ("x.wav", b"junk")}).status_code)
r = c.post("/api/ensemble", json={"probabilities": {**out, "tremor": .9}}); print("ensemble", r.status_code, r.json())
print(c.get("/api/models").status_code)
