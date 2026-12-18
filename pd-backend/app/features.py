"""Feature extraction shared by training scripts and the API."""
import io
import numpy as np
from scipy.signal import find_peaks, savgol_filter

# ---------------- voice ----------------
def voice_features(y, sr=16000):
    import librosa
    y, _ = librosa.effects.trim(y, top_db=30)
    if len(y) < sr // 2:
        raise ValueError("Recording too short (need at least 0.5 s of voice).")
    mf = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    f0 = librosa.yin(y, fmin=70, fmax=400, sr=sr, frame_length=1024)
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=256)[0][: len(f0)]
    f0 = f0[: len(rms)]
    ok = rms > 0.1 * rms.max()
    f0v, rv = f0[ok], rms[ok]
    per = 1.0 / f0v
    jitter = np.mean(np.abs(np.diff(per))) / np.mean(per)
    shimmer = np.mean(np.abs(np.diff(rv))) / np.mean(rv)
    hnr = []
    for i in range(0, len(y) - 1024, 512):
        fr = y[i:i + 1024] - y[i:i + 1024].mean()
        ac = np.correlate(fr, fr, "full")[1023:]
        if ac[0] <= 1e-9:
            continue
        lo, hi = sr // 400, sr // 70
        r = np.clip(ac[lo:hi].max() / ac[0], 1e-3, 0.999)
        hnr.append(10 * np.log10(r / (1 - r)))
    feats = {"f0_mean": f0v.mean(), "f0_std": f0v.std(), "jitter": jitter, "shimmer": shimmer,
             "hnr_mean": float(np.mean(hnr)) if hnr else 0.0, "hnr_std": float(np.std(hnr)) if hnr else 0.0,
             "rms_mean": rv.mean(), "zcr": librosa.feature.zero_crossing_rate(y).mean(),
             "centroid": librosa.feature.spectral_centroid(y=y, sr=sr).mean()}
    for i in range(13):
        feats[f"mfcc{i}_mean"] = mf[i].mean()
        feats[f"mfcc{i}_std"] = mf[i].std()
    return feats

def load_audio(data: bytes, sr=16000):
    import librosa, soundfile as sf
    y, s = sf.read(io.BytesIO(data), always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    y = y.astype("float32")
    return librosa.resample(y, orig_sr=s, target_sr=sr) if s != sr else y

# ---------------- gait (PhysioNet gaitpdb, 19 columns @100 Hz) ----------------
def gait_features(a, fs=100.0):
    a = np.asarray(a, dtype=float)
    if a.ndim != 2 or a.shape[1] < 19:
        raise ValueError("Gait file needs 19 columns: time, 8 left sensors, 8 right sensors, total left, total right.")
    out = {}
    stride = {}
    for side, col in (("L", 17), ("R", 18)):
        f = savgol_filter(a[:, col], 11, 2)
        thr = 0.5 * np.percentile(f, 95)
        pk, _ = find_peaks(f, height=thr, distance=int(0.4 * fs))
        st = np.diff(pk) / fs
        st = st[(st > 0.4) & (st < 2.5)]
        stride[side] = st
        out[f"stride_mean_{side}"] = st.mean() if len(st) > 2 else np.nan
        out[f"stride_cv_{side}"] = st.std() / st.mean() if len(st) > 2 else np.nan
        out[f"force_mean_{side}"] = f.mean()
        out[f"force_peak_cv_{side}"] = f[pk].std() / f[pk].mean() if len(pk) > 2 else np.nan
        out[f"stance_frac_{side}"] = (f > 20).mean()
    out["stride_asym"] = abs(out["stride_mean_L"] - out["stride_mean_R"]) / np.nanmean([out["stride_mean_L"], out["stride_mean_R"]])
    out["force_asym"] = abs(out["force_mean_L"] - out["force_mean_R"]) / (out["force_mean_L"] + out["force_mean_R"] + 1e-9)
    out["double_support"] = ((a[:, 17] > 20) & (a[:, 18] > 20)).mean()
    out["steps_per_s"] = (len(stride["L"]) + len(stride["R"])) / max(1, len(a) / fs)
    return out

def read_gait_bytes(data: bytes):
    import pandas as pd
    txt = data.decode("utf-8", "ignore")
    sep = "\t" if "\t" in txt[:2000] else ","
    return pd.read_csv(io.StringIO(txt), sep=sep, header=None).apply(pd.to_numeric, errors="coerce").dropna().values

# ---------------- handwriting image ----------------
def handwriting_features(img, size=96):
    from PIL import Image
    from skimage.feature import hog
    from skimage.filters import threshold_otsu
    if img.mode in ("RGBA", "LA"):
        bg = Image.new("RGB", img.size, "white"); bg.paste(img, mask=img.split()[-1]); img = bg
    g = np.asarray(img.convert("L"), dtype=float)
    ink = g < threshold_otsu(g) if g.std() > 1 else np.zeros_like(g, bool)
    ys, xs = np.where(ink)
    if len(ys) < 50:
        raise ValueError("No drawing found in the image.")
    ink = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    s = max(ink.shape); pad = np.zeros((s, s), bool)
    pad[(s - ink.shape[0]) // 2:(s - ink.shape[0]) // 2 + ink.shape[0], (s - ink.shape[1]) // 2:(s - ink.shape[1]) // 2 + ink.shape[1]] = ink
    m = np.asarray(Image.fromarray((pad * 255).astype("uint8")).resize((size, size), Image.BILINEAR), dtype=float) / 255
    h = hog(m, orientations=9, pixels_per_cell=(12, 12), cells_per_block=(2, 2))
    return np.concatenate([h, [m.mean(), (np.abs(np.diff(m, axis=0)).mean() + np.abs(np.diff(m, axis=1)).mean())]])

# ---------------- face ----------------
EMOTIONS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]

def face_features(img, size=48):
    import cv2
    from skimage.feature import hog
    g = np.asarray(img.convert("L"))
    try:
        det = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        faces = det.detectMultiScale(g, 1.1, 5, minSize=(40, 40))
        if len(faces):
            x, y, w, h = max(faces, key=lambda f: f[2] * f[3]); g = g[y:y + h, x:x + w]
    except Exception:
        pass
    g = cv2.resize(g, (size, size)).astype(float) / 255
    return hog(g, orientations=9, pixels_per_cell=(6, 6), cells_per_block=(2, 2))

# ---------------- simple explanation ----------------
def drivers(bundle, x, k=4):
    """Rank features by how much they push this sample toward the PD-like class mean."""
    z0 = np.abs(x - bundle["mu0"]) / bundle["sd"]
    z1 = np.abs(x - bundle["mu1"]) / bundle["sd"]
    c = bundle["imp"] * (z0 - z1)
    idx = np.argsort(-np.abs(c))[:k]
    return [{"feature": bundle["features"][i], "value": round(float(x[i]), 4),
             "pushes": "toward PD-like" if c[i] > 0 else "toward healthy-like"} for i in idx]
