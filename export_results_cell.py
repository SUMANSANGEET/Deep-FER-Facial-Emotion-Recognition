# ==================================================  EXPORT RESULTS → deepfer_results.json  ==================================================
# Paste as ONE new cell right AFTER step 8 (model export) and run it once. It reads the notebook's live variables and writes the file
# that powers the Overview / Data Explorer / Model Performance pages of the Streamlit app. No numbers are typed by hand.
import json, os, time
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_curve, auc

EM, M = list(le.classes_), "MobileNetV2"                    # the app serves MobileNetV2, so per-class / ROC / confidence use it
r4 = lambda a, n=4: np.round(np.asarray(a, dtype="float64"), n).tolist()

# --- model comparison + curves ---
models_out = {row["Model"]: dict(accuracy=float(row["Accuracy %"]), macro_f1=float(row["Macro-F1"]), weighted_f1=float(row["Weighted-F1"]),
                                 params_m=float(row["Params (M)"]), latency_ms=float(row["Latency (ms/img)"])) for _, row in comp.iterrows()}
conf_out = {k: r4(confusion_matrix(y_test, pred[k], normalize="true")) for k in pred}
history = {f"{m} · {sp}|{met}": r4(H[H.model == m][("val_" if sp == "val" else "") + met].values, 5)
           for m in H.model.unique() for sp in ("train", "val") for met in ("loss", "accuracy")}
p_, r_, f_, _ = precision_recall_fscore_support(y_test, pred[M], labels=range(len(EM)), zero_division=0)
roc_out = {}
for i, e in enumerate(EM):
    fpr, tpr, _ = roc_curve(y_test == i, prob[M][:, i]); keep = np.unique(np.linspace(0, len(fpr) - 1, 120).astype(int))   # thin the curve
    roc_out[e] = dict(fpr=r4(fpr[keep]), tpr=r4(tpr[keep]), auc=float(auc(fpr, tpr)))
conf = prob[M].max(1); ok = pred[M] == y_test

# --- data audit + EDA ---
pca = PCA(n_components=2, random_state=SEED); sel_p = np.random.default_rng(SEED).choice(len(df), min(4000, len(df)), replace=False)
Zp = pca.fit_transform(X[sel_p].reshape(len(sel_p), -1) / 255.0); emo_p = df.emotion.values[sel_p]
if "te" not in globals():                                   # t-SNE table from step 6; rebuild only if that cell was skipped
    from sklearn.manifold import TSNE
    sel = np.random.default_rng(SEED).choice(len(X_test), min(2000, len(X_test)), replace=False)
    gap = layers.GlobalAveragePooling2D()
    feats = np.vstack([gap(backbone(pre(X_test[sel[i:i + 64]].astype("float32")), training=False)).numpy() for i in range(0, len(sel), 64)])
    emb = TSNE(n_components=2, perplexity=30, random_state=SEED, init="pca").fit_transform(feats)
    te = pd.DataFrame(dict(x=emb[:, 0], y=emb[:, 1], actual=le.classes_[y_test[sel]], predicted=le.classes_[pred[M][sel]]))

def stats5(d):
    d = d.clip(upper=d.quantile(0.99)); return [float(v) for v in (d.min(), d.quantile(.25), d.median(), d.quantile(.75), d.max())]

audit = dict(images=int(len(df)), removed=int(drop_train.sum() + drop_test.sum()), duplicates=int(dup_total), leakage=int(leak_test), imbalance=round(float(imb_ratio), 1),
             train=int((df.split == "train").sum()), test=int((df.split == "test").sum()), clean_train=int(len(X_train)), clean_val=int(len(X_val)), clean_test=int(len(X_test)))
tfl = "models/deepfer.tflite"
if os.path.exists(tfl):                                     # measured TFLite speed/size (cell 48 only printed them)
    it = tf.lite.Interpreter(model_path=tfl); it.allocate_tensors(); i_d, o_d = it.get_input_details()[0], it.get_output_details()[0]
    x1 = X_test[:1].astype("float32"); t0 = time.perf_counter()
    for _ in range(50): it.set_tensor(i_d["index"], x1); it.invoke(); it.get_tensor(o_d["index"])
    audit.update(tflite_ms=round((time.perf_counter() - t0) / 50 * 1000, 1), tflite_mb=round(os.path.getsize(tfl) / 1e6, 1))
if os.path.exists("models/deepfer_mobilenetv2.keras"): audit["keras_mb"] = round(os.path.getsize("models/deepfer_mobilenetv2.keras") / 1e6, 1)

RESULTS = dict(
    emotions=EM, audit=audit, models=models_out, confusion=conf_out, history=history,
    train_counts={e: int(((df.split == "train") & (df.emotion == e)).sum()) for e in EM},
    test_counts={e: int(((df.split == "test") & (df.emotion == e)).sum()) for e in EM},
    class_weights={e: float(CLASS_WEIGHT[i]) for i, e in enumerate(EM)},
    mean_face={e: np.round(X[df.emotion.values == e].mean(0), 1).tolist() for e in EM},
    pixel_stats={c: {e: stats5(df[df.emotion == e][c]) for e in EM} for c in ("brightness", "contrast", "sharpness")},
    corr=r4(df[["brightness", "contrast", "sharpness"]].corr().values, 3),
    pca={e: dict(x=r4(Zp[emo_p == e, 0], 3), y=r4(Zp[emo_p == e, 1], 3)) for e in EM},
    pca_title=f"PCA of raw pixels — {pca.explained_variance_ratio_.sum() * 100:.0f}% variance in 2 components",
    per_class=dict(precision=r4(p_), recall=r4(r_), f1=r4(f_)), roc=roc_out,
    confidence=dict(correct=r4(conf[ok], 3), wrong=r4(conf[~ok], 3)),
    tsne={e: dict(x=r4(te[te.actual == e].x, 2), y=r4(te[te.actual == e].y, 2), pred=te[te.actual == e].predicted.tolist()) for e in EM})

json.dump(RESULTS, open("deepfer_results.json", "w"), separators=(",", ":"))
print(f"✅ deepfer_results.json written ({os.path.getsize('deepfer_results.json') / 1e6:.2f} MB) — copy it next to app.py")
print("   Next: make sure models/deepfer_mobilenetv2.keras + models/emotion_labels.json sit next to app.py, then `streamlit run app.py`")
print("   ⚠️ Do NOT run the notebook's step-8 '%%writefile app.py' cell afterwards — it would overwrite the upgraded app.py.")
