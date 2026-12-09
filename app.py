"""
DeepFER — Facial Emotion Recognition · Streamlit app
INNOVEXIS · Data Science & Gen AI Internship · Project 5
Author: P Suman Sangeet

Run:   streamlit run app.py
Needs: models/deepfer_mobilenetv2.keras and models/emotion_labels.json (written by the notebook, step 8),
       deepfer_results.json (written by the notebook's 'EXPORT RESULTS' cell, ships next to this file).

Pages
  1 Overview           headline KPIs, pipeline, key findings
  2 Data Explorer      audit funnel, class balance, mean faces, pixel stats, PCA
  3 Model Performance  model comparison, curves, confusion matrix, ROC, confidence/selective prediction, t-SNE
  4 Live Prediction    upload / camera snapshot -> face detection -> emotions -> Grad-CAM explanation
  5 Live Webcam        REAL-TIME video (streamlit-webrtc): face boxes, smoothed emotions, live charts, session summary
  6 Real-World Testing scenario test-bench, batch evaluation, feedback capture + feedback analytics + improvement backlog
  7 Deployment Guide   step-by-step: local, Streamlit Community Cloud, Docker, monitoring loop
"""
import base64, collections, csv, hashlib, io, json, os, re, threading, time, uuid, zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageDraw, ImageFont, ImageOps
from plotly.subplots import make_subplots

from huggingface_hub import hf_hub_download

# ==========================================
# HUGGING FACE MODEL CONFIGURATION
# ==========================================

MODEL_REPO = "sumansangeet789/deepfer-facial-emotion-model"
from pathlib import path
MODEL_PATH = Path(hf_hub_download(
    repo_id=MODEL_REPO,
    filename="deepfer_mobilenetv2.keras",
    local_dir=str(MODEL_DIR)
))

LABELS_PATH = Path(hf_hub_download(
    repo_id=MODEL_REPO,
    filename="emotion_labels.json",
    local_dir=str(MODEL_DIR)
))

# streamlit-webrtc MUST be imported before TensorFlow is loaded (aiortc and TF native libraries crash when loaded in the other order).
try:
    from streamlit_webrtc import WebRtcMode, webrtc_streamer
    WEBRTC_OK = True
except Exception:                                           # noqa: BLE001  (app still works without real-time video)
    WEBRTC_OK = False

# ───────────────────────────── CONFIG ─────────────────────────────
APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "models" / "deepfer_mobilenetv2.keras"
LABELS_PATH = APP_DIR / "models" / "emotion_labels.json"
RESULTS_PATH = APP_DIR / "deepfer_results.json"
FEEDBACK_DIR = APP_DIR / "feedback"
FEEDBACK_CSV = FEEDBACK_DIR / "feedback_log.csv"
IMG_SIZE = 48
COMPANY = "INNOVEXIS"
AUTHOR = "P Suman Sangeet"
GITHUB_URL = ""                       # <- paste your repository link, e.g. https://github.com/<user>/DeepFER
DEFAULT_LABELS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]

# Same palette as the notebook (plotly "Safe"), so charts match across notebook and app
EMO_COLORS = dict(zip(DEFAULT_LABELS, ["#88CCEE", "#CC6677", "#DDCC77", "#117733", "#332288", "#AA4499", "#44AA99"]))
EMO_ICON = {"angry": "😠", "disgust": "🤢", "fear": "😨", "happy": "😄", "neutral": "😐", "sad": "😢", "surprise": "😲"}
NAVY, TEAL, AMBER, RED = "#0B2545", "#13A89E", "#F6A02D", "#D1495B"

SCENARIOS = ["Customer-service QA", "E-learning engagement", "Driver monitoring", "Telehealth check-in",
             "Retail kiosk feedback", "Other"]
LIGHTING = ["Good", "Dim", "Harsh / backlit"]
POSE = ["Frontal", "Slight angle", "Profile / tilted"]
OCCLUSION = ["None", "Glasses", "Face mask", "Hand / hair"]
FB_COLUMNS = ["timestamp", "session_id", "scenario", "lighting", "pose", "occlusion", "input_source", "predicted",
              "confidence", "runner_up", "correct", "true_label", "latency_ms", "face_detected", "tta", "comment",
              "image_file"]

st.set_page_config(page_title="DeepFER · Facial Emotion Recognition", page_icon="🙂", layout="wide",
                   initial_sidebar_state="expanded")


# ───────────────────────────── LOGO (inside app.py) ─────────────────────────────
def logo_svg(on_dark: bool = False, height: int = 46) -> str:
    """INNOVEXIS wordmark drawn as inline SVG. Drop a real logo.png / logo.jpg / logo.svg next to app.py to override."""
    text = "#FFFFFF" if on_dark else NAVY
    sub = "#BFE9E5" if on_dark else "#5B6B7F"
    return f"""
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 286 64" height="{height}" role="img" aria-label="{COMPANY} logo">
  <defs>
    <linearGradient id="lg{int(on_dark)}" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="{TEAL}"/><stop offset="1" stop-color="#2E86AB"/>
    </linearGradient>
  </defs>
  <polygon points="32,3 57,17.5 57,46.5 32,61 7,46.5 7,17.5" fill="url(#lg{int(on_dark)})"/>
  <path d="M20 44 L32 14 L44 44 M24.5 35 H39.5" fill="none" stroke="#fff" stroke-width="4.2" stroke-linecap="round" stroke-linejoin="round"/>
  <circle cx="32" cy="14" r="3.2" fill="{AMBER}"/>
  <text x="68" y="35" font-family="Inter, 'Segoe UI', Arial, sans-serif" font-size="27" font-weight="800" letter-spacing="2.2" fill="{text}">{COMPANY}</text>
  <text x="69" y="53" font-family="Inter, 'Segoe UI', Arial, sans-serif" font-size="10.5" font-weight="600" letter-spacing="1.6" fill="{sub}">DATA SCIENCE &amp; GEN AI</text>
</svg>"""


def logo_html(on_dark: bool = False, height: int = 46) -> str:
    for ext, mime in (("png", "image/png"), ("jpg", "image/jpeg"), ("jpeg", "image/jpeg"), ("svg", "image/svg+xml"),
                      ("webp", "image/webp")):
        p = APP_DIR / f"logo.{ext}"
        if p.exists():
            b64 = base64.b64encode(p.read_bytes()).decode()
            return f'<img src="data:{mime};base64,{b64}" height="{height}" alt="{COMPANY} logo" style="display:block">'
    return logo_svg(on_dark, height)


# ───────────────────────────── STYLE ─────────────────────────────
st.markdown(f"""
<style>
  .block-container {{ padding-top: 3.6rem; max-width: 1280px; }}
  .hero {{ background: linear-gradient(120deg, {NAVY} 0%, #12486B 55%, {TEAL} 130%); border-radius: 16px; padding: 22px 28px;
           color: #fff; margin-bottom: 18px; }}
  .hero h1 {{ color:#fff; font-size: 2.0rem; margin: 10px 0 4px 0; padding:0; }}
  .hero p  {{ color:#D7EEF0; margin:0; font-size: 1.02rem; }}
  .chips span {{ display:inline-block; background: rgba(255,255,255,.14); border:1px solid rgba(255,255,255,.25);
                 color:#fff; padding:3px 11px; border-radius:99px; font-size:.78rem; margin:10px 6px 0 0; }}
  .kpis {{ display:flex; gap:12px; flex-wrap:wrap; margin: 6px 0 14px 0; }}
  .kpi  {{ flex:1; min-width:150px; background:#F4F8FB; border-left:5px solid {TEAL}; border-radius:10px; padding:12px 16px; }}
  .kpi .k {{ font-size:.72rem; color:#5B6B7F; text-transform:uppercase; letter-spacing:.6px; }}
  .kpi .v {{ font-size:1.65rem; font-weight:750; color:{NAVY}; line-height:1.25; }}
  .kpi .s {{ font-size:.78rem; color:#5B6B7F; }}
  .insight {{ background:#EEF8F7; border-left:4px solid {TEAL}; padding:10px 14px; border-radius:8px; margin:8px 0 14px 0; color:#16324F; }}
  .warn {{ background:#FFF6E5; border-left:4px solid {AMBER}; padding:10px 14px; border-radius:8px; margin:8px 0 14px 0; color:#5A3E00; }}
  .step {{ background:#F4F8FB; border-radius:12px; padding:14px 16px; height:100%; }}
  .step b {{ color:{NAVY}; }}
  .foot {{ text-align:center; color:#7A8794; font-size:.82rem; margin-top:34px; padding-top:12px; border-top:1px solid #E3E9EF; }}
  div[data-testid="stSidebar"] .stRadio label {{ font-size: .98rem; }}
</style>
""", unsafe_allow_html=True)


# ───────────────────────────── SMALL HELPERS ─────────────────────────────
def kpi_html(items, color=TEAL):
    return "<div class='kpis'>" + "".join(f"<div class='kpi' style='border-left-color:{color}'><div class='k'>{k}</div><div class='v'>{v}</div>"
                    + (f"<div class='s'>{s}</div>" if s else "") + "</div>" for k, v, s in
                    [(i + ("",))[:3] if len(i) == 2 else i for i in items]) + "</div>"


def kpi(items, color=TEAL):
    st.markdown(kpi_html(items, color), unsafe_allow_html=True)


def md2html(t: str) -> str:
    """Markdown bold/code inside our HTML boxes (Streamlit does not parse markdown inside raw HTML)."""
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"\*(.+?)\*", r"<i>\1</i>", t)
    return re.sub(r"`(.+?)`", r"<code>\1</code>", t)


def insight(text, warn=False):
    st.markdown(f"<div class='{'warn' if warn else 'insight'}'>{'⚠️' if warn else '💡'} {md2html(text)}</div>", unsafe_allow_html=True)


def plot(fig, height=None, key=None):
    fig.update_layout(font=dict(family="Inter, Segoe UI, Arial, sans-serif", size=13), template="plotly_white",
                      margin=dict(l=40, r=20, t=60, b=40), title=dict(x=0.01, font=dict(size=17)))
    if height:
        fig.update_layout(height=height)
    try:
        st.plotly_chart(fig, width="stretch", key=key)
    except Exception:                       # older Streamlit
        st.plotly_chart(fig, use_container_width=True, key=key)


def show_df(df, **kw):
    try:
        st.dataframe(df, width="stretch", hide_index=True, **kw)
    except Exception:
        st.dataframe(df, use_container_width=True, hide_index=True, **kw)


def show_img(img, **kw):
    try:
        st.image(img, width="stretch", **kw)
    except Exception:
        st.image(img, use_container_width=True, **kw)


def page_header(title, sub):
    st.markdown(f"## {title}")
    st.caption(sub)


@st.cache_data(show_spinner=False)
def load_results():
    if not RESULTS_PATH.exists():
        return None
    text = RESULTS_PATH.read_text(encoding="utf-8-sig").strip()
    # The export may hold several JSON values back to back (export cell run twice, a stray print, a double-encoded string...).
    # Decode them all, unwrap double-encoded strings, and keep the newest dict that looks like the results export.
    dec, pos, found = json.JSONDecoder(), 0, []
    while pos < len(text):
        try:
            obj, pos = dec.raw_decode(text, pos)
        except json.JSONDecodeError:
            break
        for _ in range(3):                                  # unwrap "{\"a\": 1}" style double encoding
            if isinstance(obj, str):
                try:
                    obj = json.loads(obj)
                except json.JSONDecodeError:
                    break
        if isinstance(obj, dict):
            found.append(obj)
        while pos < len(text) and text[pos].isspace():
            pos += 1
    good = [o for o in found if "models" in o and "confusion" in o]
    if good:
        return good[-1]
    if found:
        return found[-1]
    raise ValueError("deepfer_results.json does not contain a JSON object - re-run the notebook's EXPORT RESULTS cell.")


R = load_results()
EMOTIONS = (R or {}).get("emotions", DEFAULT_LABELS)

from pathlib import Path
from huggingface_hub import hf_hub_download

# Hugging Face model repository
MODEL_REPO = "sumansangeet789/deepfer-facial-emotion-model"

# Create models directory beside app.py
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Download model and labels from Hugging Face
MODEL_PATH = hf_hub_download(
    repo_id=MODEL_REPO,
    filename="deepfer_mobilenetv2.keras",
    local_dir=str(MODEL_DIR)
)

LABELS_PATH = hf_hub_download(
    repo_id=MODEL_REPO,
    filename="emotion_labels.json",
    local_dir=str(MODEL_DIR)
)


# ───────────────────────────── MODEL + FACE DETECTION ─────────────────────────────
@st.cache_resource(show_spinner="Loading DeepFER model…")
def load_model_bundle():
    """Returns (model, labels, gradcam_parts, error). Never raises: the rest of the app works without the model."""

    try:
        from tensorflow import keras

        if not MODEL_PATH.exists():
            return (
                None,
                {i: e for i, e in enumerate(DEFAULT_LABELS)},
                None,
                f"Model file not found: {MODEL_PATH}"
            )

        model = keras.models.load_model(str(MODEL_PATH), compile=False)

        labels = {i: e for i, e in enumerate(DEFAULT_LABELS)}

        if LABELS_PATH.exists():
            labels = {
                int(k): v
                for k, v in json.loads(LABELS_PATH.read_text()).items()
            }

        pre = head = backbone = None

        # Nested sub-models required for Grad-CAM
        for layer in model.layers:
            if layer.name == "pre":
                pre = layer
            elif layer.name == "head":
                head = layer
            elif isinstance(layer, keras.Model) and layer.name.startswith("mobilenet"):
                backbone = layer

        parts = (pre, backbone, head) if all((pre, backbone, head)) else None

        # Model warm-up
        model(
            np.zeros((1, IMG_SIZE, IMG_SIZE, 1), "float32"),
            training=False
        )

        return model, labels, parts, None

    except Exception as e:
        return (
            None,
            {i: e for i, e in enumerate(DEFAULT_LABELS)},
            None,
            f"Could not load model: {e}"
        )


@st.cache_resource(show_spinner=False)
def load_face_detector():
    """OpenCV Haar cascade if cv2 is healthy; otherwise None (app falls back to a centre crop, never crashes)."""
    try:
        import cv2
        det = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        return None if det.empty() else det
    except Exception:                                       # noqa: BLE001
        return None


MODEL, LABELS, GRADCAM_PARTS, MODEL_ERR = load_model_bundle()
DETECTOR = load_face_detector()


def to_pil(file_or_bytes) -> Image.Image:
    data = file_or_bytes.getvalue() if hasattr(file_or_bytes, "getvalue") else file_or_bytes
    return ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")


def detect_faces(gray: np.ndarray):
    if DETECTOR is None:
        return []
    faces = DETECTOR.detectMultiScale(gray, 1.2, 5, minSize=(48, 48))
    return sorted([tuple(int(v) for v in f) for f in faces], key=lambda f: -f[2] * f[3])[:6]


def face_to_input(gray_crop: np.ndarray) -> np.ndarray:
    return np.asarray(Image.fromarray(gray_crop).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR), dtype="float32")[..., None]


def predict_batch(x: np.ndarray, tta: bool = False) -> np.ndarray:
    p = MODEL(x, training=False).numpy()
    if tta:                                                 # test-time augmentation: average with the mirrored face
        p = (p + MODEL(x[:, :, ::-1, :], training=False).numpy()) / 2
    return p


def analyze(img: Image.Image, detect: bool = True, tta: bool = False, threshold: float = 0.40):
    """Detect faces (or centre-crop) and classify each. Returns dict with per-face results + timing."""
    gray = np.asarray(img.convert("L"))
    H, W = gray.shape
    faces = detect_faces(gray) if detect else []
    detected = bool(faces)
    if not faces:
        s = min(H, W)
        faces = [((W - s) // 2, (H - s) // 2, s, s)]        # centre square (whole image when already square)
    crops = [gray[y:y + h, x:x + w] for (x, y, w, h) in faces]
    x = np.stack([face_to_input(c) for c in crops])
    t0 = time.perf_counter()
    probs = predict_batch(x, tta)
    ms = (time.perf_counter() - t0) * 1000 / len(crops)
    res = []
    for box, c48, p in zip(faces, x, probs):
        order = np.argsort(-p)
        res.append(dict(box=box, face=c48[..., 0], probs=p, label=LABELS[int(order[0])], conf=float(p[order[0]]),
                        runner=LABELS[int(order[1])], runner_conf=float(p[order[1]]), uncertain=float(p[order[0]]) < threshold))
    return dict(faces=res, detected=detected, latency_ms=ms, size=(W, H))


def annotate(img: Image.Image, result) -> Image.Image:
    out = img.copy()
    d = ImageDraw.Draw(out)
    try:
        font = ImageFont.load_default(size=max(14, out.width // 28))
    except TypeError:
        font = ImageFont.load_default()
    for i, f in enumerate(result["faces"]):
        x, y, w, h = f["box"]
        col = EMO_COLORS.get(f["label"], "#00A000")
        if f["uncertain"]:
            col = "#9AA5B1"
        d.rectangle([x, y, x + w, y + h], outline=col, width=max(3, out.width // 200))
        tag = f"{i + 1}. {f['label']} {f['conf']:.0%}" + ("?" if f["uncertain"] else "")
        tw = d.textlength(tag, font=font)
        d.rectangle([x, max(0, y - font.size - 8), x + tw + 10, max(0, y - font.size - 8) + font.size + 8], fill=col)
        d.text((x + 5, max(0, y - font.size - 8) + 2), tag, fill="#FFFFFF" if f["label"] not in ("fear", "angry") else "#000000", font=font)
    return out


def gradcam(face48: np.ndarray):
    """Grad-CAM on the MobileNetV2 backbone. Returns (cam 48x48 in [0,1], class idx, prob)."""
    import tensorflow as tf
    pre, backbone, head = GRADCAM_PARTS
    x = tf.convert_to_tensor(face48[None, ..., None].astype("float32"))
    with tf.GradientTape() as tape:
        fmap = backbone(pre(x), training=False)
        tape.watch(fmap)
        preds = head(fmap, training=False)
        cls = int(tf.argmax(preds[0]))
        score = preds[0, cls]
    g = tape.gradient(score, fmap)
    w = tf.reduce_mean(g, axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(w * fmap, -1))[0].numpy()
    cam = cam / (cam.max() + 1e-8)
    cam = np.asarray(Image.fromarray((cam * 255).astype("uint8")).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR), dtype="float32") / 255
    return cam, cls, float(preds[0, cls])


def region_share(cam: np.ndarray):
    s, t = cam.sum() + 1e-8, IMG_SIZE // 3
    return {"eyes / brows": cam[:t].sum() / s, "nose / cheeks": cam[t:2 * t].sum() / s, "mouth / chin": cam[2 * t:].sum() / s}


def probs_chart(probs, title="Emotion probabilities"):
    order = np.argsort(probs)
    names = [LABELS[i] for i in order]
    fig = go.Figure(go.Bar(x=[probs[i] for i in order], y=[f"{EMO_ICON.get(n, '')} {n}" for n, i in zip(names, order)],
                           orientation="h", marker_color=[EMO_COLORS.get(n, "#888") for n in names],
                           text=[f"{probs[i]:.0%}" for i in order], textposition="outside",
                           hovertemplate="%{y}: %{x:.1%}<extra></extra>"))
    fig.update_xaxes(range=[0, 1.12], tickformat=".0%")
    fig.update_layout(title=title, showlegend=False)
    return fig


def gradcam_figure(face48, cam, label, conf):
    fig = make_subplots(rows=1, cols=2, subplot_titles=["Detected face (48×48)", f"Grad-CAM → {label}"])
    fig.add_trace(go.Heatmap(z=face48[::-1], colorscale="gray", showscale=False, hoverinfo="skip"), row=1, col=1)
    fig.add_trace(go.Heatmap(z=face48[::-1], colorscale="gray", showscale=False, hoverinfo="skip"), row=1, col=2)
    fig.add_trace(go.Heatmap(z=cam[::-1], colorscale="Jet", opacity=0.45, showscale=False,
                             hovertemplate="attention %{z:.2f}<extra></extra>"), row=1, col=2)
    for c in (1, 2):
        fig.update_xaxes(visible=False, row=1, col=c)
        fig.update_yaxes(visible=False, row=1, col=c)
    fig.update_layout(height=340)
    return fig


def need_model() -> bool:
    if MODEL is None:
        st.error(f"The prediction model is not available. {MODEL_ERR or ''}")
        st.markdown("Run the notebook's **step 8** (export), or copy `deepfer_mobilenetv2.keras` and `emotion_labels.json` into a `models/` folder next to `app.py`.")
        return False
    return True


def detection_note():
    if DETECTOR is None:
        insight("Face detection is **off** (OpenCV's cascade detector is unavailable in this Python environment), so the app classifies "
                "the **centre square** of the image. Fix: `pip uninstall -y opencv-python opencv-contrib-python` then "
                "`pip install opencv-python-headless==4.10.0.84`, and restart Streamlit. Cropped face images work fine as they are.", warn=True)


# ───────────────────────────── SIDEBAR ─────────────────────────────
PAGES = ["🏠 Overview", "📊 Data Explorer", "🧠 Model Performance", "🎯 Live Prediction", "📹 Live Webcam", "🧪 Real-World Testing", "🚀 Deployment Guide"]
with st.sidebar:
    st.markdown(logo_html(False, 46), unsafe_allow_html=True)
    st.markdown("**DeepFER** · Facial Emotion Recognition")
    page = st.radio("Navigate", PAGES, label_visibility="collapsed")
    st.divider()
    with st.expander("⚙️ Inference settings", expanded=False):
        use_tta = st.toggle("Test-time augmentation (mirror average)", value=False,
                            help="Averages the prediction of the face and its mirror image. Slightly slower, often a little more stable.")
        conf_thr = st.slider("Low-confidence threshold", 0.20, 0.80, 0.40, 0.05,
                             help="Predictions below this confidence are flagged for human review instead of being trusted.")
        use_detect = st.toggle("Detect faces first", value=True, help="Turn off for images that are already tight face crops.")
    st.caption(f"Model: {'✅ loaded' if MODEL is not None else '❌ not found'} · Face detector: {'✅ OpenCV Haar' if DETECTOR is not None else '⚠️ off'}")
    st.caption(f"Built by **{AUTHOR}**")
    if GITHUB_URL:
        st.link_button("GitHub repository", GITHUB_URL)

if R is None and page in PAGES[:3]:
    st.error("`deepfer_results.json` was not found next to app.py — the dashboard pages need it.")
    st.markdown("Run the notebook's **EXPORT RESULTS** cell (right after step 8) once; it writes `deepfer_results.json` from the trained models. "
                "Live Prediction, Live Webcam and Real-World Testing work without it.")
    st.stop()


# ───────────────────────────── PAGE 1 · OVERVIEW ─────────────────────────────
def page_overview():
    a, m = R["audit"], R["models"]["MobileNetV2"]
    tc, cwts = R["train_counts"], R["class_weights"]
    rare, common = min(tc, key=tc.get), max(tc, key=tc.get)
    conf_ok, conf_bad = np.mean(R["confidence"]["correct"]), np.mean(R["confidence"]["wrong"])
    tfl = f"{a['tflite_ms']:.0f} ms" if a.get("tflite_ms") else "n/a"
    st.markdown(f"""
<div class="hero">
  {logo_html(True, 44)}
  <h1>DeepFER — Facial Emotion Recognition</h1>
  <p>Seven-emotion classifier built with a custom CNN and two-phase MobileNetV2 transfer learning — audited data, honest metrics, explainable predictions, deployed with a real-world feedback loop.</p>
  <div class="chips"><span>Computer Vision</span><span>CNN</span><span>Transfer Learning</span><span>Grad-CAM (XAI)</span><span>Class imbalance</span><span>Streamlit</span><span>Gen AI report</span></div>
</div>""", unsafe_allow_html=True)

    kpi([("Test accuracy", f"{m['accuracy']:.1f}%", f"{a['clean_test']:,} leak-free test images"), ("Macro-F1", f"{m['macro_f1']:.3f}", "headline metric (rare classes count)"),
         ("Images audited", f"{a['images']:,}", f"{a['removed']:,} duplicates / leaks removed"),
         ("Class imbalance", f"{a['imbalance']}×", f"{common} vs {rare} → class weights"),
         ("Edge-ready latency", tfl, f"TFLite {a.get('tflite_mb', 'n/a')} MB vs Keras {a.get('keras_mb', 'n/a')} MB")])

    st.markdown("#### How the system works")
    c = st.columns(5)
    steps = [("1 · Audit", f"Pixel-hash scan found **{a['duplicates']:,} duplicates** and **{a['leakage']:,} train↔test leaks**; removed before modelling so the score is honest."),
             ("2 · Balance", f"{rare.title()} is {tc[rare] / sum(tc.values()):.1%} of the data. **Class weights** ({cwts[rare]:.1f}× for {rare}) + macro-F1 keep rare emotions in play."),
             ("3 · Model", "Custom CNN baseline vs **MobileNetV2** (ImageNet weights, 2-phase fine-tuning, upsampled 48→96 px)."),
             ("4 · Explain", "**Grad-CAM** shows whether the model looks at eyes, brows and mouth rather than background shortcuts."),
             ("5 · Deploy & learn", "Streamlit app + **feedback loop**: users confirm or correct predictions, which becomes the retraining backlog.")]
    for col, (t, d) in zip(c, steps):
        col.markdown(f"<div class='step'><b>{t}</b><br><span style='font-size:.9rem'>{md2html(d)}</span></div>", unsafe_allow_html=True)

    st.markdown("#### What the numbers say")
    cm = np.array(R["confusion"]["MobileNetV2"])
    rec = dict(zip(EMOTIONS, np.diag(cm)))
    off = cm.copy()
    np.fill_diagonal(off, 0)
    i, j = np.unravel_index(off.argmax(), off.shape)
    best, worst = max(rec, key=rec.get), min(rec, key=rec.get)
    l, r = st.columns([1.1, 1])
    with l:
        fig = go.Figure(go.Bar(x=list(rec), y=list(rec.values()), marker_color=[EMO_COLORS[e] for e in rec],
                               text=[f"{v:.0%}" for v in rec.values()], textposition="outside"))
        fig.update_yaxes(range=[0, 1], tickformat=".0%", title="Recall (share of each emotion found)")
        fig.update_layout(title="MobileNetV2 — recall per emotion (unseen test set)")
        plot(fig, 380)
    with r:
        insight(f"**{best}** is easiest (recall {rec[best]:.0%}); **{worst}** is hardest ({rec[worst]:.0%}). "
                f"Most common mistake: **{EMOTIONS[i]} → {EMOTIONS[j]}** ({off[i, j]:.0%} of {EMOTIONS[i]} faces).")
        insight(f"FER2013-style labels are noisy — humans agree with the dataset labels only ≈ 65–70% of the time — so **{m['accuracy']:.0f}% on a de-duplicated, leak-free test set** "
                "is a realistic baseline, not a ceiling. Removing the 568 leaked images lowers the score on purpose: it measures generalisation, not memorisation.")
        insight(f"Mean confidence is **{conf_ok:.0%} when right vs {conf_bad:.0%} when wrong**, so a confidence threshold can route doubtful predictions to a human. "
                "See *Model Performance → Selective prediction* for the accuracy/coverage trade-off.")
    st.markdown("**Explore:** use the sidebar to open the interactive EDA, model diagnostics, live prediction and the real-world testing bench.")


# ───────────────────────────── PAGE 2 · DATA EXPLORER ─────────────────────────────
def page_data():
    page_header("📊 Data Explorer", "FER2013-style dataset · 48×48 grayscale · 7 emotions. Hover, zoom and click legends — every chart is interactive.")
    a = R["audit"]
    kpi([("Images", f"{a['images']:,}", "48×48 grayscale"), ("Train / Test", f"{a['train']:,} / {a['test']:,}", "official split"),
         ("Exact duplicates", f"{a['duplicates']:,}", "pixel-hash match"), ("Train↔Test leakage", f"{a['leakage']:,}", "would inflate accuracy"),
         ("Imbalance", f"{a['imbalance']}×", "happy ÷ disgust")], "#2E86AB")
    t1, t2, t3, t4, t5 = st.tabs(["Audit & balance", "Faces", "Pixel statistics", "Feature space (PCA)", "Class weights"])

    with t1:
        c1, c2 = st.columns(2)
        with c1:
            fig = go.Figure(go.Funnel(y=["Raw images", "After removing duplicates & leaks", "Train", "Validation", "Test (unseen)"],
                                      x=[a["images"], a["images"] - a["removed"], a["clean_train"], a["clean_val"], a["clean_test"]],
                                      textinfo="value+percent initial", marker=dict(color=[NAVY, "#12486B", TEAL, AMBER, "#2E86AB"])))
            fig.update_layout(title="Data audit funnel → leak-free splits")
            plot(fig, 420)
        with c2:
            rows = [dict(split=s, emotion=e, count=R[f"{s}_counts"][e]) for s in ("train", "test") for e in EMOTIONS]
            fig = px.sunburst(pd.DataFrame(rows), path=["split", "emotion"], values="count", color="emotion", color_discrete_map=EMO_COLORS,
                              title="Dataset composition (click a segment to drill down)")
            plot(fig, 420)
        cnt = pd.DataFrame([dict(split=s, emotion=e, count=R[f"{s}_counts"][e]) for s in ("train", "test") for e in EMOTIONS])
        fig = px.bar(cnt, x="emotion", y="count", color="split", barmode="group", text_auto=True,
                     color_discrete_sequence=["#F6A02D", "#2E86AB"], title="Class distribution — train vs test (before cleaning)")
        plot(fig, 400)
        share = R["train_counts"]["disgust"] / sum(R["train_counts"].values()) * 100
        insight(f"**disgust** is only **{share:.1f}%** of training data. A model could ignore it and lose almost no accuracy — which is why the project optimises **macro-F1**.")

    with t2:
        fig = make_subplots(rows=1, cols=7, subplot_titles=[f"{EMO_ICON[e]} {e}" for e in EMOTIONS], horizontal_spacing=0.01)
        for i, e in enumerate(EMOTIONS, 1):
            fig.add_trace(go.Heatmap(z=R["mean_face"][e][::-1], colorscale="gray", showscale=False, hoverinfo="skip"), row=1, col=i)
            fig.update_xaxes(visible=False, row=1, col=i)
            fig.update_yaxes(visible=False, row=1, col=i)
        fig.update_layout(title="Average face per emotion — where the signal lives")
        plot(fig, 300)
        insight("In the averaged faces, **happy** shows a wide bright mouth, **surprise** an open mouth and raised brows, while **angry / sad / fear** blur into each other — "
                "a visual explanation for the confusions seen later in the confusion matrix.")

    with t3:
        metric = st.radio("Statistic", ["brightness", "contrast", "sharpness"], horizontal=True)
        fig = go.Figure()
        for e in EMOTIONS:
            mn, q1, md, q3, mx = R["pixel_stats"][metric][e]
            fig.add_trace(go.Box(name=e, q1=[q1], median=[md], q3=[q3], lowerfence=[mn], upperfence=[mx], marker_color=EMO_COLORS[e], x=[e]))
        fig.update_layout(title=f"{metric.title()} by emotion (min · Q1 · median · Q3 · max)", showlegend=False)
        plot(fig, 420)
        corr = pd.DataFrame(R["corr"], index=["brightness", "contrast", "sharpness"], columns=["brightness", "contrast", "sharpness"])
        fig = px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title="Correlation of image-quality statistics")
        plot(fig, 360)
        insight("Brightness and contrast vary widely, so brightness/contrast augmentation is justified; the three statistics are only weakly correlated — each adds independent quality information.")

    with t4:
        rows = [dict(PC1=x, PC2=y, emotion=e) for e, d in R["pca"].items() for x, y in zip(d["x"], d["y"])]
        fig = px.scatter(pd.DataFrame(rows), x="PC1", y="PC2", color="emotion", color_discrete_map=EMO_COLORS, opacity=0.7,
                         title=f"{R['pca_title']} (sample of {len(rows)} faces)")
        plot(fig, 520)
        insight("On raw pixels the emotions overlap heavily — hand-crafted pixel features are not enough, which motivates deep feature learning (compare with the t-SNE of learned features on the Model Performance page).")

    with t5:
        cw = R["class_weights"]
        fig = go.Figure(go.Bar(x=list(cw), y=list(cw.values()), marker_color=[EMO_COLORS[e] for e in cw],
                               text=[f"{v:.2f}" for v in cw.values()], textposition="outside"))
        fig.update_layout(title="Class weights used in the loss — rare classes cost more", yaxis_title="weight", showlegend=False)
        plot(fig, 400)
        insight(f"**disgust** is weighted **{cw['disgust']:.1f}×** vs **{cw['happy']:.2f}×** for happy, so the network is penalised far more for missing a rare class.")


# ───────────────────────────── PAGE 3 · MODEL PERFORMANCE ─────────────────────────────
def page_model():
    page_header("🧠 Model Performance", "Evaluation beyond accuracy: macro-F1, per-class behaviour, confidence and learned features.")
    models = R["models"]
    comp = pd.DataFrame(models).T.reset_index().rename(columns={"index": "Model", "accuracy": "Accuracy %", "macro_f1": "Macro-F1",
                                                                  "weighted_f1": "Weighted-F1", "params_m": "Params (M)", "latency_ms": "Latency (ms/img)"})
    best = comp.loc[comp["Macro-F1"].idxmax(), "Model"]
    kpi([("Chosen model", best, "highest macro-F1"), ("Macro-F1", f"{comp['Macro-F1'].max():.3f}", "primary metric"),
         ("Accuracy", f"{models[best]['accuracy']:.1f}%", "unseen test set"), ("Parameters", f"{models[best]['params_m']:.2f} M", "")])
    tabs = st.tabs(["Comparison", "Training curves", "Confusion matrix", "Per-class & ROC", "Selective prediction", "Feature space"])

    with tabs[0]:
        c1, c2 = st.columns(2)
        with c1:
            fig = px.bar(comp.melt("Model", ["Macro-F1", "Weighted-F1"]), x="Model", y="value", color="variable", barmode="group",
                         text_auto=".3f", color_discrete_sequence=["#2E86AB", "#F6A02D"], title="F1 scores by model")
            plot(fig, 380)
        with c2:
            fig = px.scatter(comp, x="Latency (ms/img)", y="Macro-F1", size="Params (M)", color="Model", text="Model",
                             color_discrete_sequence=["#E76F51", "#2E86AB"], size_max=48, title="Accuracy vs speed trade-off (bubble = parameters)")
            fig.update_traces(textposition="top center")
            fig.update_yaxes(range=[comp["Macro-F1"].min() - 0.03, comp["Macro-F1"].max() + 0.03])
            fig.update_xaxes(range=[0, comp["Latency (ms/img)"].max() * 1.25])
            fig.update_layout(showlegend=False)
            plot(fig, 380)
        show_df(comp.round(3))
        insight(f"MobileNetV2 wins on macro-F1 (**{models['MobileNetV2']['macro_f1']:.3f}** vs {models['Custom CNN']['macro_f1']:.3f}) but is ~{models['MobileNetV2']['latency_ms'] / max(models['Custom CNN']['latency_ms'], 1e-6):.1f}× slower per image in Keras eager mode "
                f"({models['MobileNetV2']['latency_ms']:.0f} ms vs {models['Custom CNN']['latency_ms']:.0f} ms)."
                + (f" The exported **TFLite** version runs in **{R['audit']['tflite_ms']:.0f} ms** and is {R['audit']['tflite_mb']} MB (vs {R['audit']['keras_mb']} MB) "
                   "— its post-quantisation accuracy still needs re-measuring (see roadmap)." if R["audit"].get("tflite_ms") else ""))

    with tabs[1]:
        fig = make_subplots(rows=1, cols=2, subplot_titles=["Loss", "Accuracy"])
        pal = {"Custom CNN": "#E76F51", "MobileNetV2": "#2E86AB"}
        for key, y in R["history"].items():
            name, kind = key.split("|")
            mname, split = [s.strip() for s in name.split("·")]
            col = 1 if kind == "loss" else 2
            fig.add_trace(go.Scatter(x=list(range(1, len(y) + 1)), y=y, name=f"{mname} · {split}", legendgroup=mname, showlegend=(col == 1),
                                     line=dict(color=pal[mname], dash="dot" if split == "val" else "solid")), row=1, col=col)
        fig.update_xaxes(title_text="epoch")
        fig.update_layout(title="Training vs validation (dotted = validation)")
        plot(fig, 430)
        insight("Validation accuracy is noisy for both models (the label noise of FER2013), yet MobileNetV2 trends steadily upward as the top 50 layers are fine-tuned at a low learning rate — more epochs would likely help.")

    with tabs[2]:
        mname = st.radio("Model", list(R["confusion"]), index=1, horizontal=True)
        cm = np.array(R["confusion"][mname])
        fig = px.imshow(cm, x=EMOTIONS, y=EMOTIONS, text_auto=".0%", color_continuous_scale="Blues", zmin=0, zmax=1,
                        labels=dict(x="Predicted", y="Actual", color="share"), title=f"{mname} — normalised confusion matrix (rows sum to 100%)")
        plot(fig, 560)
        off = [(EMOTIONS[i], EMOTIONS[j], cm[i, j]) for i in range(7) for j in range(7) if i != j]
        top = pd.DataFrame(sorted(off, key=lambda t: -t[2])[:6], columns=["Actual", "Predicted as", "Share of actual"])
        top["Share of actual"] = (top["Share of actual"] * 100).round(1).astype(str) + "%"
        st.markdown("**Most frequent confusions**")
        show_df(top)

    with tabs[3]:
        pc = R["per_class"]
        df = pd.DataFrame(pc, index=EMOTIONS).reset_index().rename(columns={"index": "emotion"}).melt("emotion", var_name="metric")
        fig = px.bar(df, x="emotion", y="value", color="metric", barmode="group", color_discrete_sequence=["#2E86AB", "#F6A02D", "#2A9D8F"],
                     title="MobileNetV2 — per-class precision / recall / F1")
        fig.update_yaxes(range=[0, 1])
        plot(fig, 400)
        fig = go.Figure(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="#999"), name="chance"))
        for e in EMOTIONS:
            d = R["roc"][e]
            fig.add_trace(go.Scatter(x=d["fpr"], y=d["tpr"], mode="lines", name=f"{e} (AUC {d['auc']:.2f})", line=dict(color=EMO_COLORS[e], width=3)))
        fig.update_layout(title="One-vs-rest ROC curves", xaxis_title="False-positive rate", yaxis_title="True-positive rate")
        plot(fig, 460)
        
        # Robust per-class F1 extraction
        pc = R.get("per_class", {})

        # Support common metric naming conventions
        _f1 = pc.get("f1", pc.get("f1-score", pc.get("f1_score")))

        # Calculate F1 from precision and recall if not exported
        if _f1 is None and "precision" in pc and "recall" in pc:
            _precision = np.asarray(pc["precision"], dtype=float)
            _recall = np.asarray(pc["recall"], dtype=float)

            _f1 = (
                2 * _precision * _recall /
                np.maximum(_precision + _recall, 1e-12)
            )

        if _f1 is not None and len(_f1) == len(EMOTIONS):
            _f1 = np.asarray(_f1, dtype=float)

            _valid = np.isfinite(_f1)

            if _valid.any():
                _worst_idx = int(np.nanargmin(_f1))
                _w = EMOTIONS[_worst_idx]

                insight(
                    f"Even where F1 is lowest (**{_w}**, "
                    f"F1 {_f1[_worst_idx]:.2f}), "
                    f"ROC-AUC is **{R['roc'][_w]['auc']:.2f}**. "
                    "Per-class threshold calibration is a potential next improvement."
                )
            else:
                st.warning("Per-class F1 scores contain no valid values.")
        else:
            st.warning(
                "Per-class F1 scores are missing or incomplete. "
                "Check the deepfer_results.json export."
            )


    with tabs[4]:
        cor, wr = np.array(R["confidence"]["correct"]), np.array(R["confidence"]["wrong"])
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=cor, name="correct", opacity=0.65, nbinsx=30, marker_color=TEAL))
        fig.add_trace(go.Histogram(x=wr, name="wrong", opacity=0.65, nbinsx=30, marker_color=RED))
        fig.update_layout(barmode="overlay", title="Prediction confidence — correct vs wrong", xaxis_title="confidence (max softmax)")
        plot(fig, 360)
        thr = st.slider("Confidence threshold — only auto-accept predictions at or above", 0.20, 0.90, 0.50, 0.05)
        grid = np.linspace(0.15, 0.95, 33)
        n = len(cor) + len(wr)
        cov = [((cor >= t).sum() + (wr >= t).sum()) / n for t in grid]
        acc = [(cor >= t).sum() / max(1, (cor >= t).sum() + (wr >= t).sum()) for t in grid]
        c_now = ((cor >= thr).sum() + (wr >= thr).sum()) / n
        a_now = (cor >= thr).sum() / max(1, (cor >= thr).sum() + (wr >= thr).sum())
        kpi([("Auto-accepted", f"{c_now:.0%}", "coverage"), ("Accuracy on accepted", f"{a_now:.1%}", f"vs {len(cor) / n:.1%} with no threshold"),
             ("Sent to human review", f"{1 - c_now:.0%}", "")], AMBER)
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Scatter(x=grid, y=acc, name="accuracy on accepted", line=dict(color=TEAL, width=3)), secondary_y=False)
        fig.add_trace(go.Scatter(x=grid, y=cov, name="coverage", line=dict(color=AMBER, width=3, dash="dot")), secondary_y=True)
        fig.add_vline(x=thr, line_dash="dash", line_color="#888")
        fig.update_xaxes(title_text="confidence threshold")
        fig.update_yaxes(title_text="accuracy", tickformat=".0%", secondary_y=False)
        fig.update_yaxes(title_text="coverage", tickformat=".0%", secondary_y=True)
        fig.update_layout(title="Selective prediction: trade coverage for reliability")
        plot(fig, 400)
        insight("This is the main **deployment lever**: instead of trusting every prediction, accept only confident ones and escalate the rest. It is computed directly from the test-set confidences produced in the notebook.")

    with tabs[5]:
        rows = []
        for e, d in R["tsne"].items():
            for x, y, p in zip(d["x"], d["y"], d["pred"] or [""] * len(d["x"])):
                rows.append(dict(x=x, y=y, actual=e, predicted=p))
        fig = px.scatter(pd.DataFrame(rows), x="x", y="y", color="actual", color_discrete_map=EMO_COLORS, hover_data=["predicted"], opacity=0.75,
                         title="t-SNE of MobileNetV2 embeddings — hover to see the model's prediction")
        fig.update_xaxes(visible=False)
        fig.update_yaxes(visible=False)
        plot(fig, 560)
        insight("Compared with the raw-pixel PCA, **happy** and **surprise** form tight clusters; **angry / fear / sad / neutral** still overlap — the same pairs the confusion matrix flags.")


# ───────────────────────────── PAGE 4 · LIVE PREDICTION ─────────────────────────────
def get_input(prefix: str):
    src = st.radio("Input", ["Upload image", "Camera snapshot"], horizontal=True, key=f"{prefix}_src")
    if src == "Upload image":
        f = st.file_uploader("Face image (jpg / png)", type=["jpg", "jpeg", "png", "webp"], key=f"{prefix}_up")
    else:
        f = st.camera_input("Take a photo", key=f"{prefix}_cam")
    return src, f


def render_analysis(img, result, key):
    left, right = st.columns([1.25, 1])
    with left:
        show_img(annotate(img, result), caption=f"{len(result['faces'])} face(s) · {result['latency_ms']:.0f} ms per face"
                 + ("" if result["detected"] else " · no face detected → centre crop used"))
    faces = result["faces"]
    idx = 0
    if len(faces) > 1:
        idx = st.selectbox("Inspect face", range(len(faces)), format_func=lambda i: f"Face {i + 1} — {faces[i]['label']} ({faces[i]['conf']:.0%})", key=f"{key}_face")
    f = faces[idx]
    with right:
        st.markdown(f"### {EMO_ICON.get(f['label'], '')} {f['label'].title()}")
        st.metric("Confidence", f"{f['conf']:.0%}", f"runner-up: {f['runner']} {f['runner_conf']:.0%}", delta_color="off")
        if f["uncertain"]:
            insight(f"Confidence is below your **{conf_thr:.0%}** threshold → treat as **uncertain / needs human review**.", warn=True)
        fig = go.Figure(go.Indicator(mode="gauge+number", value=f["conf"] * 100, number={"suffix": "%"},
                                     gauge={"axis": {"range": [0, 100]}, "bar": {"color": EMO_COLORS.get(f["label"], TEAL)},
                                            "threshold": {"line": {"color": "#333", "width": 3}, "value": conf_thr * 100}}))
        fig.update_layout(height=200, margin=dict(l=20, r=20, t=10, b=0))
        try:
            st.plotly_chart(fig, width="stretch", key=f"{key}_gauge")
        except Exception:
            st.plotly_chart(fig, use_container_width=True, key=f"{key}_gauge")
    c1, c2 = st.columns([1, 1.25])
    with c1:
        plot(probs_chart(f["probs"]), 360, key=f"{key}_probs")
    with c2:
        if GRADCAM_PARTS is not None:
            try:
                cam, cls, pr = gradcam(f["face"])
                plot(gradcam_figure(f["face"], cam, LABELS[cls], pr), 360, key=f"{key}_cam")
                rs = region_share(cam)
                focus = max(rs, key=rs.get)
                st.caption(f"Plain-English rationale: the model predicted **{f['label']}** with {f['conf']:.0%} confidence "
                           f"(runner-up {f['runner']} {f['runner_conf']:.0%}), focusing {rs[focus]:.0%} of its attention on the **{focus}** region.")
            except Exception as e:                          # noqa: BLE001
                st.caption(f"Grad-CAM unavailable for this model ({str(e)[:90]}).")
        else:
            st.caption("Grad-CAM needs the notebook's saved model structure (pre / MobileNetV2 backbone / head); not found in this file.")
    return f


def page_live():
    page_header("🎯 Live Prediction", "Upload a photo or use your camera. The app finds faces, classifies each, and explains *why* with Grad-CAM.")
    if not need_model():
        return
    detection_note()
    src, f = get_input("live")
    if f is None:
        insight("Tip: use a clear, front-facing face with even lighting. Try the same person with different expressions to see how confidence changes.")
        return
    img = to_pil(f)
    res = analyze(img, use_detect, use_tta, conf_thr)
    render_analysis(img, res, "live")


# ───────────────────────────── PAGE 5 · LIVE WEBCAM (real-time) ─────────────────────────────
@st.cache_resource
def live_state():
    """One shared object between Streamlit reruns and the video thread (module globals are re-created on every rerun)."""
    return dict(lock=threading.Lock(), cfg=dict(detect=True, tta=False, thr=0.40, smooth=0.60, every=2), n=0, ema=None, last=None,
                fps=0.0, t_prev=None, ms=0.0, faces=0, history=collections.deque(maxlen=1800))


LIVE = live_state()


def rtc_config():
    ice = [{"urls": ["stun:stun.l.google.com:19302"]}]
    if os.getenv("TURN_URL"):                               # optional TURN relay for strict corporate / mobile networks
        ice.append({"urls": [os.getenv("TURN_URL")], "username": os.getenv("TURN_USER", ""), "credential": os.getenv("TURN_PASS", "")})
    return {"iceServers": ice}


def live_callback(frame):
    """Runs in the video thread for every webcam frame: detect -> classify -> smooth -> draw. Never raises (the stream must survive)."""
    import av
    S = LIVE
    try:
        cfg = S["cfg"]
        img = Image.fromarray(frame.to_ndarray(format="rgb24"))
        now = time.perf_counter()
        if S["t_prev"]:
            S["fps"] = 0.9 * S["fps"] + 0.1 / max(now - S["t_prev"], 1e-3)
        S["t_prev"] = now
        S["n"] += 1
        if MODEL is not None and (S["last"] is None or S["n"] % cfg["every"] == 0):
            with S["lock"]:
                res = analyze(img, cfg["detect"], cfg["tta"], cfg["thr"])
            if DETECTOR is not None and cfg["detect"] and not res["detected"]:
                res, S["ema"] = dict(faces=[], detected=False, latency_ms=res["latency_ms"]), None
            else:
                f, a = res["faces"][0], 1.0 - cfg["smooth"]           # smooth the largest face with an exponential moving average
                p = f["probs"] if S["ema"] is None else a * f["probs"] + (1 - a) * S["ema"]
                S["ema"], order = p, np.argsort(-p)
                f.update(probs=p, label=LABELS[int(order[0])], conf=float(p[order[0]]), runner=LABELS[int(order[1])],
                         runner_conf=float(p[order[1]]), uncertain=float(p[order[0]]) < cfg["thr"])
                S["history"].append((time.time(), p.copy()))
            S["last"], S["ms"], S["faces"] = res, res["latency_ms"], len(res["faces"])
        out = annotate(img, S["last"]) if S["last"] and S["last"]["faces"] else img
        return av.VideoFrame.from_ndarray(np.asarray(out), format="rgb24")
    except Exception:                                       # noqa: BLE001
        return frame


def ph_plot(ph, fig, height, key):
    fig.update_layout(font=dict(family="Inter, Segoe UI, Arial, sans-serif", size=12), template="plotly_white",
                      margin=dict(l=40, r=20, t=50, b=40), height=height, title=dict(x=0.01, font=dict(size=15)))
    try:
        ph.plotly_chart(fig, width="stretch", key=key)
    except Exception:                                       # noqa: BLE001  (older Streamlit)
        ph.plotly_chart(fig, use_container_width=True, key=key)


def render_live(ph_kpi, ph_bar, ph_tl, i):
    hist = list(LIVE["history"])
    if not hist or time.time() - hist[-1][0] > 2.0:
        ph_kpi.markdown(kpi_html([("Emotion", "no face", ""), ("Confidence", "—", ""), ("FPS", f"{LIVE['fps']:.0f}", ""), ("Latency", f"{LIVE['ms']:.0f} ms", "per face")], AMBER),
                        unsafe_allow_html=True)
        return
    t_now, p = hist[-1]
    top = int(np.argmax(p))
    ph_kpi.markdown(kpi_html([("Emotion", f"{EMO_ICON.get(LABELS[top], '')} {LABELS[top]}", ""), ("Confidence", f"{p[top]:.0%}", "smoothed"),
                              ("FPS", f"{LIVE['fps']:.0f}", "video"), ("Latency", f"{LIVE['ms']:.0f} ms", f"{LIVE['faces']} face(s)")], EMO_COLORS.get(LABELS[top], TEAL)),
                    unsafe_allow_html=True)
    ph_plot(ph_bar, probs_chart(p, "Live emotion probabilities"), 330, f"live_bar_{i}")
    win = [(t - t_now, q) for t, q in hist if t_now - t <= 60]
    T, P = np.array([w[0] for w in win]), np.array([w[1] for w in win])
    fig = go.Figure()
    for k in range(P.shape[1]):
        fig.add_trace(go.Scatter(x=T, y=P[:, k], name=f"{EMO_ICON.get(LABELS[k], '')} {LABELS[k]}", stackgroup="one", mode="lines",
                                 line=dict(width=0.5, color=EMO_COLORS.get(LABELS[k], "#888")), hovertemplate="%{y:.0%}<extra>" + LABELS[k] + "</extra>"))
    fig.update_xaxes(title="seconds ago (last 60 s)")
    fig.update_yaxes(tickformat=".0%", range=[0, 1])
    fig.update_layout(title="Emotion timeline — how the expression evolves", legend=dict(orientation="h", y=-0.3))
    ph_plot(ph_tl, fig, 320, f"live_tl_{i}")


def live_summary():
    hist = list(LIVE["history"])
    if len(hist) < 10:
        return
    st.markdown("#### 📈 Session summary")
    P = np.array([h[1] for h in hist])
    dom = pd.Series([LABELS[int(k)] for k in P.argmax(1)]).value_counts().reindex([LABELS[i] for i in range(P.shape[1])], fill_value=0)
    l, r = st.columns([1, 1.2])
    with l:
        fig = go.Figure(go.Pie(labels=[f"{EMO_ICON.get(e, '')} {e}" for e in dom.index], values=dom.values, hole=0.55, sort=False,
                               marker=dict(colors=[EMO_COLORS.get(e, "#888") for e in dom.index]), textinfo="percent"))
        fig.update_layout(title="Share of the session spent in each emotion")
        plot(fig, 340, key="live_summary_pie")
    with r:
        span = hist[-1][0] - hist[0][0]
        kpi([("Frames analysed", f"{len(hist):,}", f"{span:.0f} s of video"), ("Dominant emotion", dom.idxmax(), f"{dom.max() / dom.sum():.0%} of the time"),
             ("Mean confidence", f"{P.max(1).mean():.0%}", "")], AMBER)
        csv_df = pd.DataFrame(P, columns=[LABELS[i] for i in range(P.shape[1])])
        csv_df.insert(0, "timestamp", [datetime.fromtimestamp(h[0]).isoformat(timespec="milliseconds") for h in hist])
        st.download_button("⬇️ Download session timeline (CSV)", csv_df.to_csv(index=False).encode(), "deepfer_live_session.csv", "text/csv")
        insight("Expression models read *apparent* expression frame by frame; smoothing removes flicker, so the timeline shows **trends**, not single-frame verdicts.")


def page_webcam():
    page_header("📹 Live Webcam", "Real-time emotion recognition on your webcam stream — face boxes, temporally-smoothed predictions, live charts and a session summary.")
    if not need_model():
        return
    if not WEBRTC_OK:
        insight("Real-time video needs **streamlit-webrtc**: `pip install streamlit-webrtc` and restart Streamlit (it is in `requirements.txt`). "
                "Meanwhile the **Live Prediction** page works with a camera snapshot.", warn=True)
        return
    detection_note()
    c1, c2, c3 = st.columns([1, 1, 0.7])
    smooth = c1.slider("Temporal smoothing", 0.0, 0.9, 0.6, 0.05, help="Exponential moving average over frames. Higher = steadier label, slower reaction.")
    every = c2.select_slider("Run the model every N frames", [1, 2, 3, 5, 8], value=2, help="Higher = smoother video on slow CPUs.")
    c3.write("")
    if c3.button("Clear history"):
        LIVE["history"].clear()
    LIVE["cfg"].update(detect=use_detect, tta=use_tta, thr=conf_thr, smooth=smooth, every=every)
    left, right = st.columns([1.15, 1])
    with left:
        ctx = webrtc_streamer(key="deepfer-live", mode=WebRtcMode.SENDRECV, rtc_configuration=rtc_config(), video_frame_callback=live_callback,
                              media_stream_constraints={"video": {"width": {"ideal": 640}, "height": {"ideal": 480}}, "audio": False}, async_processing=True)
        st.caption("Click **START**, allow camera access. Your video is processed in this app's memory and is **not stored**.")
    with right:
        ph_kpi, ph_bar = st.empty(), st.empty()
    ph_tl = st.empty()
    if not ctx.state.playing:
        insight("Press **START** to begin. Tips: face the camera, even lighting; try a smile → surprise → neutral sequence and watch the timeline.")
        live_summary()
        return
    i = 0
    while ctx.state.playing:
        render_live(ph_kpi, ph_bar, ph_tl, i)
        i += 1
        time.sleep(0.5)


# ───────────────────────────── PAGE 6 · REAL-WORLD TESTING ─────────────────────────────
def read_feedback() -> pd.DataFrame:
    if not FEEDBACK_CSV.exists():
        return pd.DataFrame(columns=FB_COLUMNS)
    try:
        return pd.read_csv(FEEDBACK_CSV)
    except Exception:                                       # noqa: BLE001
        return pd.DataFrame(columns=FB_COLUMNS)


def write_feedback(row: dict):
    FEEDBACK_DIR.mkdir(exist_ok=True)
    new = not FEEDBACK_CSV.exists()
    with open(FEEDBACK_CSV, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FB_COLUMNS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in FB_COLUMNS})


def synthetic_feedback(n=240, seed=7) -> pd.DataFrame:
    """Clearly-labelled DEMO data (session only) generated from the notebook's real confusion matrix; never written to disk."""
    rng = np.random.default_rng(seed)
    cm = np.array(R["confusion"]["MobileNetV2"])
    tc = np.array([R["test_counts"][e] for e in EMOTIONS], float)
    rows = []
    t0 = pd.Timestamp.now() - pd.Timedelta(days=14)
    penal = {("Dim", ): 0.10, ("Harsh / backlit",): 0.12, ("Profile / tilted",): 0.15, ("Face mask",): 0.18, ("Glasses",): 0.04}
    for k in range(n):
        true = rng.choice(len(EMOTIONS), p=tc / tc.sum())
        sc, li, po, oc = rng.choice(SCENARIOS), rng.choice(LIGHTING, p=[.6, .2, .2]), rng.choice(POSE, p=[.6, .25, .15]), rng.choice(OCCLUSION, p=[.6, .2, .1, .1])
        p = cm[true].copy()
        hit = sum(penal.get((v,), 0) for v in (li, po, oc))
        p[true] *= max(0.2, 1 - hit)
        p /= p.sum()
        pred = rng.choice(len(EMOTIONS), p=p)
        conf = float(np.clip(rng.normal(0.58 if pred == true else 0.40, 0.12), 0.2, 0.95))
        rows.append(dict(timestamp=(t0 + pd.Timedelta(hours=k * 1.4)).isoformat(timespec="seconds"), session_id="demo", scenario=sc, lighting=li, pose=po,
                         occlusion=oc, input_source="demo", predicted=EMOTIONS[pred], confidence=round(conf, 3), runner_up="", correct="Yes" if pred == true else "No",
                         true_label=EMOTIONS[true], latency_ms=round(float(rng.normal(240, 40)), 1), face_detected=bool(rng.random() > 0.08), tta=False, comment="", image_file=""))
    return pd.DataFrame(rows)


def llm(prompt):
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        return None
    try:
        from google import genai
        return genai.Client(api_key=key).models.generate_content(model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"), contents=prompt).text
    except Exception:                                       # noqa: BLE001
        return None


def feedback_facts(df: pd.DataFrame) -> dict:
    lab = df[df.correct.isin(["Yes", "No"])].copy()
    lab["ok"] = lab.correct == "Yes"
    facts = dict(tests=len(df), rated=len(lab), user_accuracy=round(float(lab.ok.mean()), 3) if len(lab) else None,
                 mean_conf=round(float(df.confidence.mean()), 3), p95_latency_ms=round(float(df.latency_ms.quantile(.95)), 0),
                 face_detect_rate=round(float(df.face_detected.astype(str).str.lower().eq("true").mean()), 3))
    for col in ("scenario", "lighting", "pose", "occlusion"):
        g = lab.groupby(col).ok.agg(["mean", "count"])
        g = g[g["count"] >= 5]
        if len(g):
            facts[f"weakest_{col}"] = f"{g['mean'].idxmin()} ({g['mean'].min():.0%}, n={int(g.loc[g['mean'].idxmin(), 'count'])})"
    wrong = lab[~lab.ok]
    if len(wrong):
        top = wrong.groupby(["true_label", "predicted"]).size().sort_values(ascending=False).head(1)
        if len(top):
            (t, p), n = next(iter(top.items()))
            facts["top_user_reported_confusion"] = f"{t} predicted as {p} ({int(n)} cases)"
    return facts


def improvement_backlog(f: dict) -> pd.DataFrame:
    rows = []
    base = R["models"]["MobileNetV2"]["accuracy"] / 100
    if f["user_accuracy"] is not None and f["user_accuracy"] < base - 0.03:
        rows.append(("High", "Field accuracy is below the offline benchmark", f"User-rated {f['user_accuracy']:.0%} vs {base:.0%} offline → domain shift", "Collect consented field crops, fine-tune on them"))
    for col, fix in (("lighting", "Add stronger brightness/gamma/CLAHE augmentation; normalise illumination before inference"),
                     ("pose", "Train with rotation/perspective augmentation; add a face-alignment step (landmarks)"),
                     ("occlusion", "Add occlusion augmentation (random erasing, masks/glasses overlays); use partial-face cues"),
                     ("scenario", "Gather scenario-specific samples; consider a per-scenario threshold")):
        w = f.get(f"weakest_{col}")
        if w:
            rows.append(("High" if col != "scenario" else "Medium", f"Weakest {col}: {w}", "Feedback breakdown", fix))
    if f.get("top_user_reported_confusion"):
        rows.append(("Medium", f"Most-reported confusion: {f['top_user_reported_confusion']}", "User corrections", "Hard-negative mining + per-class threshold calibration; consider merging/relabelling ambiguous pairs"))
    if f["face_detect_rate"] < 0.9:
        rows.append(("High", f"Face detection succeeds only {f['face_detect_rate']:.0%}", "Detector log", "Replace Haar cascade with MediaPipe / MTCNN / YuNet"))
    if f["p95_latency_ms"] > 200:
        rows.append(("Medium", f"p95 latency {f['p95_latency_ms']:.0f} ms", "Latency log", "Serve the TFLite model (≈20 ms) after re-validating accuracy"))
    if f["mean_conf"] < 0.5:
        rows.append(("Medium", f"Mean confidence only {f['mean_conf']:.0%}", "Confidence log", "Label smoothing + temperature scaling; route low-confidence cases to human review"))
    if not rows:
        rows.append(("Low", "No critical issue detected yet", "Need more feedback (≥ 30 rated tests)", "Keep collecting; re-run this analysis weekly"))
    return pd.DataFrame(rows, columns=["Priority", "Finding", "Evidence", "Recommended action"])


def tab_run_test():
    if not need_model():
        return
    detection_note()
    st.markdown("**1 · Describe the test condition** — this is what lets the feedback explain *where* the model fails.")
    c = st.columns(4)
    scenario = c[0].selectbox("Use-case scenario", SCENARIOS)
    lighting = c[1].selectbox("Lighting", LIGHTING)
    pose = c[2].selectbox("Head pose", POSE)
    occ = c[3].selectbox("Occlusion", OCCLUSION)
    st.markdown("**2 · Provide a face**")
    src, f = get_input("rw")
    if f is None:
        return
    img = to_pil(f)
    key = hashlib.md5(f.getvalue()).hexdigest()[:10]
    res = analyze(img, use_detect, use_tta, conf_thr)
    face = render_analysis(img, res, f"rw{key}")
    st.markdown("**3 · Was the prediction right?** Your answer becomes the improvement signal.")
    saved = st.session_state.setdefault("saved_keys", set())
    if key in saved:
        st.success("Feedback for this image is already saved. Upload another image to continue testing.")
        return
    with st.form(f"fb_{key}"):
        c1, c2 = st.columns(2)
        correct = c1.radio("Prediction correct?", ["Yes", "No", "Unsure"], horizontal=True)
        true_label = c2.selectbox("If wrong, the real emotion is", ["—"] + EMOTIONS)
        comment = st.text_input("Comment (optional)", placeholder="e.g. subtle smile read as neutral")
        consent = st.checkbox("I consent to storing this 48×48 face crop for model improvement (otherwise only the metadata is stored).")
        if st.form_submit_button("Save feedback", type="primary"):
            img_file = ""
            if consent:
                (FEEDBACK_DIR / "images").mkdir(parents=True, exist_ok=True)
                img_file = f"images/{key}_{face['label']}.png"
                Image.fromarray(face["face"].astype("uint8")).save(FEEDBACK_DIR / img_file)
            tl = face["label"] if correct == "Yes" else (true_label if (correct == "No" and true_label != "—") else "")
            write_feedback(dict(timestamp=datetime.now().isoformat(timespec="seconds"), session_id=st.session_state.setdefault("sid", uuid.uuid4().hex[:8]),
                                scenario=scenario, lighting=lighting, pose=pose, occlusion=occ, input_source=src, predicted=face["label"],
                                confidence=round(face["conf"], 3), runner_up=face["runner"], correct=correct, true_label=tl,
                                latency_ms=round(res["latency_ms"], 1), face_detected=res["detected"], tta=use_tta, comment=comment, image_file=img_file))
            saved.add(key)
            st.success("Saved — thank you! See the **Feedback analytics** tab.")
            st.rerun()


def labels_from_name(name: str):
    low = name.lower().replace("\\", "/")
    for e in EMOTIONS:
        if re.search(rf"(^|[/_\-. ]){e}([/_\-. 0-9]|$)", low):
            return e
    return None


def tab_batch():
    if not need_model():
        return
    st.markdown("Evaluate many images at once. Name files or folders with the true emotion (e.g. `happy_01.jpg`, or upload a **.zip** with `test/happy/…` folders) to get accuracy, macro-F1 and a confusion matrix.")
    files = st.file_uploader("Images or a .zip", type=["jpg", "jpeg", "png", "zip"], accept_multiple_files=True, key="batch_up")
    cropped = st.toggle("Images are already tight face crops (skip face detection) — recommended for dataset images", value=True)
    if not files:
        return
    items = []
    for f in files:
        if f.name.lower().endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(f.getvalue())) as z:
                for n in z.namelist():
                    if n.lower().endswith((".jpg", ".jpeg", ".png")) and "__MACOSX" not in n:
                        items.append((n, z.read(n)))
        else:
            items.append((f.name, f.getvalue()))
    items = items[:600]
    prog = st.progress(0.0, text="Running inference…")
    rows, t0 = [], time.perf_counter()
    for k, (name, data) in enumerate(items):
        try:
            res = analyze(to_pil(data), detect=not cropped and use_detect, tta=use_tta, threshold=conf_thr)
        except Exception:                                   # noqa: BLE001
            continue
        fc = res["faces"][0]
        rows.append(dict(file=name, actual=labels_from_name(name), predicted=fc["label"], confidence=round(fc["conf"], 3), uncertain=fc["uncertain"]))
        prog.progress((k + 1) / len(items), text=f"Running inference… {k + 1}/{len(items)}")
    prog.empty()
    df = pd.DataFrame(rows)
    if df.empty:
        st.warning("No readable images.")
        return
    st.caption(f"{len(df)} images in {time.perf_counter() - t0:.1f}s")
    lab = df.dropna(subset=["actual"])
    if len(lab):
        from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
        acc, mf1 = accuracy_score(lab.actual, lab.predicted), f1_score(lab.actual, lab.predicted, average="macro", labels=EMOTIONS)
        kpi([("Labelled images", f"{len(lab)}", ""), ("Accuracy", f"{acc:.1%}", ""), ("Macro-F1", f"{mf1:.3f}", f"offline benchmark {R['models']['MobileNetV2']['macro_f1']:.3f}")], AMBER)
        cm = confusion_matrix(lab.actual, lab.predicted, labels=EMOTIONS, normalize="true")
        fig = px.imshow(cm, x=EMOTIONS, y=EMOTIONS, text_auto=".0%", color_continuous_scale="Blues", zmin=0, zmax=1,
                        labels=dict(x="Predicted", y="Actual"), title="Batch confusion matrix (normalised)")
        plot(fig, 520)
    else:
        insight("No emotion could be read from the file/folder names, so only predictions are shown (no accuracy).")
    fig = px.histogram(df, x="predicted", color="predicted", color_discrete_map=EMO_COLORS, title="Predicted emotion distribution")
    fig.update_layout(showlegend=False)
    plot(fig, 320)
    show_df(df)
    st.download_button("⬇️ Download batch results (CSV)", df.to_csv(index=False).encode(), "deepfer_batch_results.csv", "text/csv")


def tab_analytics():
    real = read_feedback()
    demo = False
    if real.empty:
        st.info("No feedback has been collected yet. Run a test in the first tab — or preview this dashboard with clearly-labelled synthetic demo data.")
        demo = st.toggle("Preview with synthetic demo data", value=False)
        if not demo:
            return
        df = synthetic_feedback()
        st.markdown("<div class='warn'>⚠️ <b>SYNTHETIC DEMO DATA</b> — generated from the notebook's confusion matrix to show the dashboard. It is not real user feedback and is not saved.</div>", unsafe_allow_html=True)
    else:
        df = real
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    lab = df[df.correct.isin(["Yes", "No"])].copy()
    lab["ok"] = lab.correct == "Yes"
    facts = feedback_facts(df)
    kpi([("Tests logged", f"{len(df)}", f"{len(lab)} rated"), ("User-rated accuracy", f"{facts['user_accuracy']:.0%}" if facts["user_accuracy"] is not None else "—",
                                                            f"offline {R['models']['MobileNetV2']['accuracy']:.0f}%"),
         ("Mean confidence", f"{facts['mean_conf']:.0%}", ""), ("p95 latency", f"{facts['p95_latency_ms']:.0f} ms", ""),
         ("Face-detect rate", f"{facts['face_detect_rate']:.0%}", "")], AMBER)
    if len(lab) >= 5:
        dim = st.radio("Break accuracy down by", ["scenario", "lighting", "pose", "occlusion", "predicted"], horizontal=True)
        g = lab.groupby(dim).ok.agg(["mean", "count"]).reset_index()
        fig = go.Figure(go.Bar(x=g[dim], y=g["mean"], text=[f"{m:.0%}<br>n={c}" for m, c in zip(g["mean"], g["count"])], textposition="outside",
                               marker_color=[TEAL if m >= R["models"]["MobileNetV2"]["accuracy"] / 100 else RED for m in g["mean"]]))
        fig.add_hline(y=R["models"]["MobileNetV2"]["accuracy"] / 100, line_dash="dash", annotation_text="offline benchmark")
        fig.update_yaxes(range=[0, 1.05], tickformat=".0%", title="user-rated accuracy")
        fig.update_layout(title=f"Field accuracy by {dim} (green = at/above offline benchmark)")
        plot(fig, 400)
        c1, c2 = st.columns(2)
        with c1:
            cc = lab[lab.true_label.isin(EMOTIONS)]
            if len(cc):
                m = pd.crosstab(cc.true_label, cc.predicted).reindex(index=EMOTIONS, columns=EMOTIONS, fill_value=0)
                fig = px.imshow(m, text_auto=True, color_continuous_scale="Reds", labels=dict(x="Predicted", y="User-reported truth"), title="Where users say the model is wrong")
                plot(fig, 430)
        with c2:
            fig = px.box(lab, x=lab.ok.map({True: "correct", False: "wrong"}), y="confidence", color=lab.ok.map({True: "correct", False: "wrong"}),
                         color_discrete_map={"correct": TEAL, "wrong": RED}, title="Confidence: correct vs wrong (field data)", points="all")
            fig.update_layout(showlegend=False, xaxis_title="")
            plot(fig, 430)
        t = lab.sort_values("timestamp").reset_index(drop=True)
        t["running accuracy"] = t.ok.expanding().mean()
        fig = px.line(t, x="timestamp", y="running accuracy", title="Running field accuracy over time")
        fig.update_yaxes(tickformat=".0%", range=[0, 1])
        plot(fig, 320)
    else:
        insight("Rate at least **5** predictions as Yes/No to unlock the breakdown charts.")

    st.markdown("#### 🛠️ Improvement backlog (auto-generated from the feedback)")
    show_df(improvement_backlog(facts))
    if st.button("🤖 Generate AI improvement report"):
        prompt = ("You are a senior ML engineer writing a concise improvement report for a hiring manager. Use ONLY these verified field-test facts (JSON): "
                  f"{json.dumps(facts)} and the offline benchmark accuracy {R['models']['MobileNetV2']['accuracy']}% / macro-F1 {R['models']['MobileNetV2']['macro_f1']}. "
                  "Write: 1) a 3-sentence summary, 2) three prioritised improvements, 3) how to validate each. Do not invent numbers.")
        out = llm(prompt)
        if out:
            st.markdown(out)
        else:
            st.markdown(f"**Summary.** Across {facts['tests']} field tests ({facts['rated']} rated), users judged {facts['user_accuracy']:.0%} of predictions correct "
                        f"versus {R['models']['MobileNetV2']['accuracy']:.0f}% offline; mean confidence {facts['mean_conf']:.0%}, p95 latency {facts['p95_latency_ms']:.0f} ms.\n\n"
                        + "\n".join(f"- **{r['Priority']}** — {r['Finding']} → {r['Recommended action']}" for _, r in improvement_backlog(facts).iterrows())
                        + "\n\n*(Template report — set `GEMINI_API_KEY` for an LLM-written version; it only narrates the numbers above.)*"
                        if facts["user_accuracy"] is not None else "Collect more rated feedback first.")
    st.markdown("#### Raw log")
    show_df(df.sort_values("timestamp", ascending=False).head(200))
    if not demo:
        st.download_button("⬇️ Download feedback log (CSV)", df.to_csv(index=False).encode(), "deepfer_feedback_log.csv", "text/csv")
        st.caption("Rows with a stored face crop live in `feedback/images/` — use them as the fine-tuning set for the next model version.")


def page_realworld():
    page_header("🧪 Real-World Testing & Feedback", "Deploy → test in realistic conditions → capture feedback → turn it into an improvement backlog.")
    a, b, c = st.tabs(["① Run a field test", "② Batch evaluation", "③ Feedback analytics & backlog"])
    with a:
        tab_run_test()
    with b:
        tab_batch()
    with c:
        tab_analytics()
    with st.expander("🔒 Privacy & responsible-use notes"):
        st.markdown("- Images are processed in memory and **not stored** unless the tester ticks the consent box; then only the **48×48 grayscale crop** is saved.\n"
                    "- Facial-expression models infer *apparent* expression, not true internal emotion; accuracy differs across lighting, pose, age and demographics.\n"
                    "- Do **not** use for hiring, policing, grading or other high-stakes decisions. Run a demographic fairness audit before any production use.")


# ───────────────────────────── PAGE 7 · DEPLOYMENT GUIDE ─────────────────────────────
def page_deploy():
    page_header("🚀 Deployment Guide", "From notebook to a live, monitored app — step by step.")
    st.markdown("**Folder layout**")
    st.code("DeepFER/\n├── app.py\n├── requirements.txt\n├── deepfer_results.json        # evaluation numbers used by the dashboards\n├── logo.png                    # optional: your real INNOVEXIS logo (overrides the built-in wordmark)\n"
            "├── .streamlit/config.toml\n├── models/\n│   ├── deepfer_mobilenetv2.keras   # from notebook step 8\n│   └── emotion_labels.json\n└── feedback/                   # created automatically (feedback_log.csv, images/)", language="text")
    steps = [
        ("1 · Create a clean environment", "python -m venv deepfer311\n# Windows: deepfer311\\Scripts\\activate     |  macOS/Linux: source deepfer311/bin/activate\npip install -r requirements.txt"),
        ("2 · Export the model from the notebook", "# notebook step 8 already writes:\n#   models/deepfer_mobilenetv2.keras\n#   models/emotion_labels.json\n# copy both into the models/ folder next to app.py"),
        ("3 · Run locally", "streamlit run app.py\n# opens http://localhost:8501"),
        ("4 · Smoke-test before sharing", "# Live Prediction  -> upload a face, check probabilities + Grad-CAM\n# Real-World Testing -> batch-upload ~100 labelled test images; compare macro-F1 with the offline value on the Model Performance page"),
        ("5 · Deploy to Streamlit Community Cloud (free)", "git init && git add . && git commit -m \"DeepFER app\"\n# push to GitHub (the ~26 MB model file is below GitHub's 100 MB limit)\n# share.streamlit.io -> New app -> pick repo, branch, app.py\n# Advanced settings -> Python 3.11 (TensorFlow lacks wheels for the newest Python releases)\n# requirements.txt already pins tensorflow-cpu + opencv-python-headless 4.x (OpenCV 5 has no Haar CascadeClassifier)"),
        ("6 · Or ship a container", "FROM python:3.11-slim\nWORKDIR /app\nCOPY . .\nRUN pip install --no-cache-dir -r requirements.txt\nEXPOSE 8501\nCMD [\"streamlit\", \"run\", \"app.py\", \"--server.port=8501\", \"--server.address=0.0.0.0\"]"),
        ("7 · Collect field feedback", "# Share the URL with testers -> Real-World Testing -> every test logs scenario, lighting, pose, occlusion, confidence, latency, verdict\n# NOTE: Community Cloud storage is ephemeral — download feedback_log.csv regularly or write to a DB/S3 for production"),
        ("8 · Close the loop", "# Feedback analytics -> improvement backlog -> fine-tune on consented crops -> re-run notebook evaluation -> replace the model file -> redeploy\n# Track: user-rated accuracy, macro-F1 on batch test, p95 latency, low-confidence share"),
    ]
    for t, code in steps:
        with st.expander(t, expanded=t.startswith(("1", "3"))):
            st.code(code, language="bash" if not code.startswith("FROM") else "dockerfile")
    st.markdown("#### Production hardening checklist")
    show_df(pd.DataFrame([
        ("Face detection", "Haar cascade (fast, misses angled faces)", "MediaPipe / YuNet / MTCNN"),
        ("Serving", "Keras eager (see Model Performance for ms/face)", "TFLite after re-checking accuracy; batch requests"),
        ("Real-time video", "streamlit-webrtc over STUN (TURN optional via env vars)", "Managed TURN (Twilio / Metered) for strict corporate networks"),
        ("Feedback storage", "Local CSV", "Postgres / S3 + a consent record"),
        ("Monitoring", "Manual review", "Drift alerts on confidence & class mix; weekly retrain job"),
        ("Fairness & privacy", "Disclaimer in app", "Demographic audit, data-retention policy, opt-out"),
    ], columns=["Area", "Now", "Next"]))


# ───────────────────────────── ROUTER ─────────────────────────────
{"🏠 Overview": page_overview, "📊 Data Explorer": page_data, "🧠 Model Performance": page_model,
 "🎯 Live Prediction": page_live, "📹 Live Webcam": page_webcam, "🧪 Real-World Testing": page_realworld, "🚀 Deployment Guide": page_deploy}[page]()

st.markdown(f"<div class='foot'>DeepFER · {COMPANY} Data Science &amp; Gen AI Internship · Project 5 · Built by {AUTHOR}</div>", unsafe_allow_html=True)
