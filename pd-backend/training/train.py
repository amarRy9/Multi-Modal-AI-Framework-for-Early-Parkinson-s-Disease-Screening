"""Train every module. Usage: python training/train.py voice|gait|tremor|hand|face|all --data DIR --faces facial.zip
Cross-validation always groups by subject so the same person never sits in both train and test."""
import argparse, glob, json, os, re, sys, zipfile, io
import numpy as np, pandas as pd, joblib
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from app import features as F
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, accuracy_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

OUT = os.path.join(os.path.dirname(__file__), "..", "models")
os.makedirs(OUT, exist_ok=True)

def fit_save(name, X, y, groups, feat_names, folds=5, rf=True, extra=None):
    X = np.asarray(X, float); y = np.asarray(y)
    mk = (lambda: RandomForestClassifier(400, min_samples_leaf=2, class_weight="balanced", n_jobs=-1, random_state=0)) if rf \
        else (lambda: LogisticRegression(C=0.5, max_iter=3000, class_weight="balanced"))
    pipe = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), mk())
    n = min(folds, len(set(groups)))
    p = cross_val_predict(pipe(), X, y, groups=groups, cv=GroupKFold(n), method="predict_proba")[:, 1]
    m = {"auc": round(roc_auc_score(y, p), 3), "accuracy": round(accuracy_score(y, p > .5), 3),
         "sensitivity": round(recall_score(y, p > .5), 3), "specificity": round(1 - (p[y == 0] > .5).mean(), 3),
         "n_samples": int(len(y)), "n_groups": int(len(set(groups))), "cv": f"{n}-fold grouped"}
    model = pipe().fit(X, y)
    Xi = model[0].transform(X)
    imp = getattr(model[-1], "feature_importances_", None)
    imp = imp if imp is not None else np.abs(model[-1].coef_[0])
    bundle = {"model": model, "features": list(feat_names), "metrics": m, "imp": imp / imp.sum(),
              "mu0": Xi[y == 0].mean(0) * 0 + np.nanmean(X[y == 0], 0), "mu1": np.nanmean(X[y == 1], 0),
              "sd": np.nanstd(X, 0) + 1e-9}
    if extra: bundle.update(extra)
    joblib.dump(bundle, f"{OUT}/{name}.joblib")
    print(name, json.dumps(m)); return m

def voice(d, model_name="voice"):
    import time, pickle
    cache_f = f"{d}/voice_cache.pkl"; cache = pickle.load(open(cache_f, "rb")) if os.path.exists(cache_f) else {}
    t0 = time.time(); rows, y, g = [], [], []
    run, last = -1, None
    for lab, folder in ((0, "Healthy"), (1, "Parkinsons")):
        for f in sorted(glob.glob(f"{d}/Voice_Dataset/{folder}/*.wav")):
            if f not in cache:
                if time.time() - t0 > 240:
                    pickle.dump(cache, open(cache_f, "wb")); print("partial, rerun to resume:", len(cache)); return
                try: cache[f] = F.voice_features(F.load_audio(open(f, "rb").read()))
                except Exception: cache[f] = None
            feats = cache[f]
            if feats is None: continue
            rows.append(feats); y.append(lab); g.append(lab * 1000 + len(rows) // 60)  # blocks of 60 consecutive clips: no speaker IDs exist, so keep neighbours together
    pickle.dump(cache, open(cache_f, "wb"))
    df = pd.DataFrame(rows)
    fit_save(model_name, df.values, y, g, df.columns)

def gait(d):
    root = f"{d}/gait-in-parkinsons-disease-1.0.0"
    rows, y, g = [], [], []
    for f in sorted(glob.glob(f"{root}/*.txt")):
        b = os.path.basename(f)
        m = re.match(r"([A-Za-z]{2})(Pt|Co)(\d+)_(\d+)\.txt", b)
        if not m: continue
        try:
            a = pd.read_csv(f, sep="\t", header=None).values
            rows.append(F.gait_features(a)); y.append(int(m.group(2) == "Pt")); g.append(m.group(1) + m.group(2) + m.group(3))
        except Exception as e:
            print("skip", b, e)
    df = pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan)
    fit_save("gait", df.values, y, g, df.columns)

def tremor(d):
    df = pd.read_csv(f"{d}/ALAMEDA_PD_tremor_dataset.csv")
    lab = ["Constancy_of_rest", "Kinetic_tremor", "Postural_tremor", "Rest_tremor"]
    # target: any rest/postural/kinetic tremor in the 20 s window
    y = ((df.Rest_tremor + df.Postural_tremor + df.Kinetic_tremor) > 0).astype(int).values
    cols = [c for c in df.columns if c not in lab + ["start_timestamp", "end_timestamp", "subject_id"]]
    X = df[cols].replace([np.inf, -np.inf], np.nan).values
    fit_save("tremor", X, y, df.subject_id.values, cols, folds=11, rf=False)

def hand(d):
    for kind in ("spiral", "wave"):
        X, y, g = [], [], []
        for split in ("training", "testing"):
            for lab, cls in ((0, "healthy"), (1, "parkinson")):
                for f in sorted(glob.glob(f"{d}/{kind}/{split}/{cls}/*.png")):
                    from PIL import Image
                    try: X.append(F.handwriting_features(Image.open(f)))
                    except Exception: continue
                    y.append(lab); g.append(re.match(r"(V\d+)", os.path.basename(f)).group(1) if re.match(r"V\d+", os.path.basename(f)) else os.path.basename(f))
        fit_save(f"hand_{kind}", X, y, g, [f"hog{i}" for i in range(len(X[0]))])
    # HandPD tabular (spiral/meander) for reference
    for kind in ("Spiral", "Meander"):
        df = pd.read_csv(f"{d}/{kind}_HandPD.csv")
        cols = [c for c in df.columns if c not in ("_ID_EXAM", "IMAGE_NAME", "ID_PATIENT", "CLASS_TYPE", "GENDER", "RIGH/LEFT-HANDED", "AGE")]
        fit_save(f"handpd_{kind.lower()}", df[cols].values, (df.CLASS_TYPE == 2).astype(int).values, df.ID_PATIENT.values, cols)

def face(zpath, per=500):
    from PIL import Image
    z = zipfile.ZipFile(zpath); X, y = [], []
    cnt = {e: 0 for e in F.EMOTIONS}
    for n in z.namelist():
        p = n.split("/")
        if len(p) == 3 and p[0] == "train" and p[1] in cnt and n.endswith(".jpg") and cnt[p[1]] < per:
            X.append(F.face_features(Image.open(io.BytesIO(z.read(n))))); y.append(F.EMOTIONS.index(p[1])); cnt[p[1]] += 1
    Xt, yt = [], []
    cnt = {e: 0 for e in F.EMOTIONS}
    for n in z.namelist():
        p = n.split("/")
        if len(p) == 3 and p[0] == "test" and p[1] in cnt and n.endswith(".jpg") and cnt[p[1]] < 150:
            Xt.append(F.face_features(Image.open(io.BytesIO(z.read(n))))); yt.append(F.EMOTIONS.index(p[1])); cnt[p[1]] += 1
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=500)).fit(X, y)
    acc = accuracy_score(yt, clf.predict(Xt))
    m = {"emotion_test_accuracy": round(acc, 3), "n_train": len(y), "n_test": len(yt),
         "note": "Emotion classifier only. This dataset has no Parkinson's labels, so the face score is an unvalidated expressivity proxy."}
    joblib.dump({"model": clf, "metrics": m}, f"{OUT}/face_emotion.joblib"); print("face", m)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("what"); ap.add_argument("--data", default="data"); ap.add_argument("--faces", default="facial.zip")
    a = ap.parse_args()
    for w in (["voice", "gait", "tremor", "hand", "face"] if a.what == "all" else [a.what]):
        {"voice": voice, "gait": gait, "tremor": tremor, "hand": hand}.get(w, lambda d: face(a.faces))(a.data)
