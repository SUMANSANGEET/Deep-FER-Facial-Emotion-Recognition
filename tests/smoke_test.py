"""Headless smoke test: boots every page of app.py and fails on any exception.   Run:  python tests/smoke_test.py   (from the project folder)"""
import os, sys
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
try:
    import streamlit_webrtc  # noqa: F401  (must be imported before TensorFlow, same rule as app.py)
except Exception:
    pass
from streamlit.testing.v1 import AppTest

PAGES = ["🏠 Overview", "📊 Data Explorer", "🧠 Model Performance", "🎯 Live Prediction", "📹 Live Webcam", "🧪 Real-World Testing", "🚀 Deployment Guide"]
at = AppTest.from_file("app.py", default_timeout=180).run()
failed = []
for page in PAGES:
    at.sidebar.radio[0].set_value(page).run()
    if at.exception and "_session_mgr" in str(at.exception[0].value):      # Streamlit's AppTest cannot host streamlit-webrtc
        print(f"SKIP {page} (AppTest limitation — verify manually with `streamlit run app.py`)"); continue
    print(f"{'OK ' if not at.exception else 'FAIL'} {page}")
    if at.exception:
        failed.append(page); print("   ", at.exception[0].value[:300])
print("\nALL PAGES OK" if not failed else f"\n{len(failed)} page(s) failed")
sys.exit(1 if failed else 0)
