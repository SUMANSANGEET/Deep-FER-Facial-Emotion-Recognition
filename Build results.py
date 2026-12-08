"""
Extract the evaluation numbers the Streamlit app needs from the executed notebook -> deepfer_results.json
Usage:  python build_results.py "DeepFER___Facial_Emotion_Recognition_with_Deep_Learning.ipynb"
"""
import base64, json, re, sys
import numpy as np

NB = sys.argv[1] if len(sys.argv) > 1 else "DeepFER___Facial_Emotion_Recognition_with_Deep_Learning.ipynb"
nb = json.load(open(NB, encoding="utf-8"))
EMOS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]


def dec(v):
    """Decode plotly arrays (plain list or {dtype, bdata, shape})."""
    if isinstance(v, dict) and "bdata" in v:
        a = np.frombuffer(base64.b64decode(v["bdata"]), dtype=np.dtype(v["dtype"]))
        if "shape" in v:
            sh = v["shape"]
            sh = [int(x) for x in sh.split(",")] if isinstance(sh, str) else sh
            a = a.reshape(sh)
        return a
    return np.asarray(v)


def figs():
    for ci, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        for o in c.get("outputs", []):
            d = o.get("data", {})
            if "application/vnd.plotly.v1+json" in d:
                f = d["application/vnd.plotly.v1+json"]
                t = f["layout"].get("title", {})
                yield ci, (t.get("text") if isinstance(t, dict) else t) or "", f


def find(substr, cell=None):
    for ci, t, f in figs():
        if substr.lower() in t.lower() and (cell is None or ci == cell):
            return f
    raise KeyError(substr)


def html_text(ci):
    out = []
    for o in nb["cells"][ci].get("outputs", []):
        if "data" in o and "text/html" in o["data"]:
            out.append(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", "".join(o["data"]["text/html"]))))
    return " ".join(out)


num = lambda s: int(s.replace(",", ""))
R = {"emotions": EMOS}

# ---------- audit numbers (KPI cards in the notebook) ----------
k1 = html_text(14)
g = lambda pat, txt: re.search(pat, txt).groups()
imgs = num(g(r"Images\s+([\d,]+)", k1)[0])
tr, te = (num(x) for x in g(r"Train / Test\s+([\d,]+) / ([\d,]+)", k1))
dup = num(g(r"Exact duplicates\s+([\d,]+)", k1)[0])
leak = num(g(r"leakage\s+([\d,]+)", k1)[0])
imb = float(g(r"Imbalance \(max/min\)\s+([\d.]+)", k1)[0])
k2 = html_text(26)
removed = num(g(r"Removed \(dup/leak\)\s+([\d,]+)", k2)[0])
ctr, cva, cte = (num(g(rf"{n}[^\d]*([\d,]+)", k2)[0]) for n in ("Train", "Validation", "Test"))
# fix: "Train" regex could catch the first number only; they are in a fixed order
kb = html_text(48)
keras_mb = float(g(r"Keras size\s+([\d.]+) MB", kb)[0])
tfl_mb = float(g(r"TFLite size\s+([\d.]+) MB", kb)[0])
tfl_ms = float(g(r"TFLite latency\s+([\d.]+) ms", kb)[0])
R["audit"] = dict(images=imgs, train=tr, test=te, duplicates=dup, leakage=leak, imbalance=imb, removed=removed,
                  clean_train=ctr, clean_val=cva, clean_test=cte, keras_mb=keras_mb, tflite_mb=tfl_mb, tflite_ms=tfl_ms)

# ---------- model comparison table ----------
html = "".join("".join(o["data"]["text/html"]) for o in nb["cells"][36]["outputs"] if "data" in o and "text/html" in o["data"] and "Macro-F1" in "".join(o["data"]["text/html"]) and "Accuracy %" in "".join(o["data"]["text/html"]))
rows = re.findall(r"<tr>(.*?)</tr>", html, re.S)
models = {}
for r in rows:
    cells = [re.sub(r"<[^>]+>", "", c).strip() for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", r, re.S)]
    if cells and cells[0] in ("Custom CNN", "MobileNetV2"):
        a, m, w, p, l = (float(x) for x in cells[1:6])
        models[cells[0]] = dict(accuracy=a, macro_f1=m, weighted_f1=w, params_m=p, latency_ms=l)
R["models"] = models

# ---------- class balance ----------
f = find("Class distribution — train vs test")
R["train_counts"], R["test_counts"] = ({EMOS[i]: int(v) for i, v in enumerate(dec(t["y"]))} for t in sorted(f["data"], key=lambda t: t["name"] != "train"))
f = find("Class weights")
R["class_weights"] = {t["name"]: float(dec(t["y"])[0]) for t in f["data"]}

# ---------- mean faces (stored un-flipped; app flips for display) ----------
f = find("Mean face per emotion")
R["mean_face"] = {e: np.round(dec(t["z"])[::-1], 2).tolist() for e, t in zip(EMOS, f["data"])}

# ---------- pixel statistics (5-number summary from the box traces) ----------
f = find("Pixel-level statistics")
metrics = ["brightness", "contrast", "sharpness"]
R["pixel_stats"] = {m: {} for m in metrics}
for t in f["data"]:
    m = metrics[int(t["xaxis"].replace("x", "") or 1) - 1]
    y = dec(t["y"]).astype(float)
    q1, md, q3 = np.percentile(y, [25, 50, 75])
    R["pixel_stats"][m][t["name"]] = [round(float(y.min()), 2), round(float(q1), 2), round(float(md), 2), round(float(q3), 2), round(float(y.max()), 2)]
R["corr"] = np.round(dec(find("Correlation of image statistics")["data"][0]["z"]), 2).tolist()

# ---------- PCA ----------
f = find("PCA of raw pixels")
R["pca_title"] = re.sub(r"^PCA of raw pixels — ", "PCA of raw pixels · ", f["layout"]["title"]["text"])
R["pca"] = {t["name"]: dict(x=np.round(dec(t["x"])[:300], 3).tolist(), y=np.round(dec(t["y"])[:300], 3).tolist()) for t in f["data"]}

# ---------- training history ----------
f = find("Training vs validation")
hist = {}
for t in f["data"]:
    kind = "loss" if t["xaxis"] == "x" else "accuracy"
    hist[f"{t['name']}|{kind}"] = np.round(dec(t["y"]), 4).tolist()
R["history"] = hist

# ---------- confusion matrices (rows = actual) ----------
f = find("Normalised confusion matrix")
R["confusion"] = {n: np.round(dec(t["z"]), 4).tolist() for n, t in zip(["Custom CNN", "MobileNetV2"], f["data"])}

# ---------- per-class P/R/F1 ----------
f = find("per-class precision")
R["per_class"] = {t["name"]: np.round(dec(t["y"]), 4).tolist() for t in f["data"]}

# ---------- ROC ----------
f = find("one-vs-rest ROC")
R["roc"] = {}
for t in f["data"]:
    m = re.match(r"(\w+) \(AUC ([\d.]+)\)", t.get("name") or "")
    if m:
        x, y = dec(t["x"]), dec(t["y"])
        keep = np.unique(np.linspace(0, len(x) - 1, min(len(x), 120)).astype(int))
        R["roc"][m.group(1)] = dict(fpr=np.round(x[keep], 4).tolist(), tpr=np.round(y[keep], 4).tolist(), auc=float(m.group(2)))

# ---------- confidence ----------
f = find("Prediction confidence")
R["confidence"] = {t["name"]: np.round(dec(t["x"]), 4).tolist() for t in f["data"]}

# ---------- t-SNE ----------
f = find("t-SNE of MobileNetV2")
R["tsne"] = {t["name"]: dict(x=np.round(dec(t["x"]), 2).tolist(), y=np.round(dec(t["y"]), 2).tolist(),
                              pred=[c[0] for c in t.get("customdata", [])]) for t in f["data"]}

json.dump(R, open("deepfer_results.json", "w"), separators=(",", ":"))
print("deepfer_results.json written")
print(json.dumps({k: R[k] for k in ("audit", "models", "class_weights", "train_counts", "test_counts")}, indent=1))