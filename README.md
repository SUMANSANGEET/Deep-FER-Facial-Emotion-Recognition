# 🙂 DeepFER — Facial Emotion Recognition (Streamlit)

Seven-emotion classifier (custom CNN vs two-phase **MobileNetV2** transfer learning) with an audited, leak-free dataset, honest metrics, **Grad-CAM** explanations, **real-time webcam inference** and a field-feedback loop.
Built by **P Suman Sangeet** · INNOVEXIS Data Science & Gen AI Internship · Project 5.

## What a reviewer sees
| Page | Highlights |
|---|---|
| 🏠 Overview | KPI cards, pipeline, auto-written findings (all numbers come from your results file) |
| 📊 Data Explorer | Audit funnel (duplicates / train↔test leakage), sunburst, mean faces, pixel stats, PCA, class weights |
| 🧠 Model Performance | Model comparison, training curves, confusion matrix, ROC, **selective prediction** (accuracy ↔ coverage), t-SNE |
| 🎯 Live Prediction | Upload / camera snapshot → face detection → probabilities → **Grad-CAM** + plain-English rationale |
| 📹 Live Webcam | **Real-time video**, smoothed emotions, live probability bars + timeline, session summary + CSV |
| 🧪 Real-World Testing | Scenario test-bench, batch evaluation (.zip), feedback capture, analytics, auto improvement backlog |
| 🚀 Deployment Guide | Local, Streamlit Cloud, Docker, monitoring loop |

## Setup (3 steps)
1. **Notebook:** run through step 8 (model export), then paste `export_results_cell.py` as one new cell and run it → writes `deepfer_results.json`.
   ⚠️ Skip the notebook's old `%writefile app.py` cell — it would overwrite this app.
2. Put these next to `app.py`: `models/deepfer_mobilenetv2.keras`, `models/emotion_labels.json`, `deepfer_results.json` (optional: `logo.png`).
3. ```bash
   python -m venv deepfer311 && source deepfer311/bin/activate     # Windows: deepfer311\Scripts\activate
   pip install -r requirements.txt
   streamlit run app.py
   ```
Check everything boots: `python tests/smoke_test.py`

## Deploy
- **Streamlit Community Cloud:** push to GitHub (model ≈ 26 MB, fine) → share.streamlit.io → New app → `app.py` → *Advanced settings → Python 3.11*.
- **Docker:** `docker build -t deepfer . && docker run -p 8501:8501 deepfer`
- **Webcam behind strict firewalls:** set `TURN_URL`, `TURN_USER`, `TURN_PASS` (managed TURN such as Twilio / Metered).
- Set `GITHUB_URL` at the top of `app.py` to show the repo button.

## Notes
- `streamlit-webrtc` must be imported **before** TensorFlow (already handled in `app.py`; otherwise the process crashes).
- Use `opencv-python-headless` 4.x: OpenCV 5 lacks `CascadeClassifier`, which silently disables face detection.
- Expression models infer *apparent* expression, not inner emotion. Not for hiring, policing or grading.
