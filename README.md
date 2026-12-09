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

# 🧠 DeepFER – AI-Powered Facial Emotion Recognition

\<p align="center">   \<strong>Deep Learning | Computer Vision | MobileNetV2 | Grad-CAM | Streamlit\</strong> \</p>

\<p align="center">   \<a href="[https://deep-fer-facial-emotion-recognition-p3bffxmfgtalxlnwbldxaq.streamlit.app/](https://deep-fer-facial-emotion-recognition-p3bffxmfgtalxlnwbldxaq.streamlit.app/)">     🚀 Live Demo   \</a>   |   \<a href="[https://github.com/sumansangeet789](https://github.com/sumansangeet789)">     💻 GitHub Profile   \</a>   |   \<a href="[https://huggingface.co/sumansangeet789/deepfer-facial-emotion-model](https://huggingface.co/sumansangeet789/deepfer-facial-emotion-model)">     🤗 Model Repository   \</a> \</p>

\<p align="center">   \<img src="[https://img.shields.io/badge/Python-3.11%2B-blue?logo=python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python)" />   \<img src="[https://img.shields.io/badge/TensorFlow-Deep%20Learning-orange?logo=tensorflow](https://img.shields.io/badge/TensorFlow-Deep%20Learning-orange?logo=tensorflow)" />   \<img src="[https://img.shields.io/badge/Keras-Neural%20Networks-red?logo=keras](https://img.shields.io/badge/Keras-Neural%20Networks-red?logo=keras)" />   \<img src="[https://img.shields.io/badge/MobileNetV2-CNN-success](https://img.shields.io/badge/MobileNetV2-CNN-success)" />   \<img src="[https://img.shields.io/badge/Explainable%20AI-Grad--CAM-purple](https://img.shields.io/badge/Explainable%20AI-Grad--CAM-purple)" />   \<img src="[https://img.shields.io/badge/Deployment-Streamlit-FF4B4B?logo=streamlit](https://img.shields.io/badge/Deployment-Streamlit-FF4B4B?logo=streamlit)" /> \</p>

## 📌 Project Overview

**DeepFER (Deep Learning-Based Facial Emotion Recognition)** is an AI-powered computer vision application designed to detect and classify facial expressions from uploaded images.

The project uses a deep learning-based MobileNetV2 architecture to extract facial features and predict emotion categories. It combines image processing, neural network inference, confidence-based predictions, and Grad-CAM explainability into an interactive Streamlit application.

The primary objective is to demonstrate an end-to-end computer vision workflow, from model development and inference to explainable predictions and web deployment.

### 🚀 Live Application

**Try the application:**
[https://deep-fer-facial-emotion-recognition-p3bffxmfgtalxlnwbldxaq.streamlit.app/](https://deep-fer-facial-emotion-recognition-p3bffxmfgtalxlnwbldxaq.streamlit.app/)

## 🎯 Project Objectives

- Develop an automated facial emotion classification system.
- Apply transfer learning using MobileNetV2.
- Build an image-based prediction pipeline.
- Visualize model prediction probabilities.
- Implement Grad-CAM for model explainability.
- Develop an interactive Streamlit interface.
- Deploy a deep learning application for real-world demonstration.

## ✨ Key Features

| Feature                | Description                                                           |
| ---------------------- | --------------------------------------------------------------------- |
| Image Upload           | Upload facial images for emotion prediction.                          |
| Facial Detection       | Identify faces using the application's configured detection pipeline. |
| Emotion Classification | Predict emotion categories using the trained deep learning model.     |
| MobileNetV2            | Leverage a lightweight CNN architecture.                              |
| Confidence Scores      | Display prediction confidence and class probabilities.                |
| Grad-CAM               | Generate visual explanations of model attention.                      |
| Interactive Interface  | Access predictions through Streamlit.                                 |
| Model Integration      | Load trained model weights and emotion label mappings.                |

## 🏗️ System Architecture

The application follows a modular computer vision inference pipeline.

```mermaid
flowchart TD
    A[User Input] --> B{Input Type}
    B --> C[Image Upload]
    B --> D[Camera Input]
    C --> E[Image Preprocessing]
    D --> E
    E --> F[Face Detection]
    F --> G[Face Extraction]
    G --> H[MobileNetV2 Model]
    H --> I[Emotion Probabilities]
    I --> J[Predicted Emotion]
    I --> K[Confidence Visualization]
    H --> L[Grad-CAM]
    L --> M[Explainability Heatmap]
    J --> N[Streamlit Dashboard]
    K --> N
    M --> N
```

*Note: The diagram represents the intended application workflow. Actual input modes and processing stages depend on the implemented application.*

## 🧠 Model Architecture – MobileNetV2

MobileNetV2 is a lightweight convolutional neural network architecture designed for efficient image recognition.

It uses depthwise separable convolutions and inverted residual blocks to reduce computational complexity while extracting meaningful image features.

### Why MobileNetV2?

- Efficient feature extraction.
- Lower computational requirements compared with many heavier CNN architectures.
- Suitable for transfer learning.
- Practical for deployment-oriented computer vision applications.
- Supports fine-tuning for specialized image classification tasks.

### Model Workflow

1. Receive an input image.
2. Preprocess the image according to the trained model's requirements.
3. Extract relevant facial features using MobileNetV2.
4. Generate emotion-class probabilities.
5. Identify the highest-probability class.
6. Visualize predictions and, where supported, Grad-CAM explanations.

## 🔍 Explainable AI – Grad-CAM

A significant component of DeepFER is explainability.

Grad-CAM (Gradient-weighted Class Activation Mapping) helps visualize image regions that contribute to a model's prediction.

Instead of presenting only a predicted emotion, the application can provide a heatmap showing which regions influenced the selected class.

**Benefits:**

- Improves model interpretability.
- Helps investigate prediction behavior.
- Supports qualitative error analysis.
- Makes deep learning predictions easier to communicate.

Grad-CAM visualizations indicate model attention, not proof that the model understands a person's actual emotional state.

## 📊 Interactive Visual Analytics

The following visualizations are recommended for the application and its GitHub documentation.

| Visualization                    | Business / Technical Value                     |
| -------------------------------- | ---------------------------------------------- |
| Emotion Probability Distribution | Compare confidence across predicted classes.   |
| Prediction Confidence Indicator  | Understand model certainty.                    |
| Grad-CAM Heatmap                 | Inspect influential image regions.             |
| Emotion Distribution Chart       | Analyze predictions across multiple images.    |
| Confusion Matrix                 | Identify classification errors.                |
| Precision–Recall–F1 Comparison   | Evaluate class-wise model performance.         |
| Training and Validation Curves   | Investigate training behavior and overfitting. |

**Recommended visual dashboard:**

```mermaid
flowchart LR
    A[Prediction Analytics] --> B[Emotion Distribution]
    A --> C[Confidence Analysis]
    A --> D[Grad-CAM Visualization]
    E[Model Evaluation] --> F[Confusion Matrix]
    E --> G[Precision and Recall]
    E --> H[Training Curves]
```

Evaluation metrics must be calculated using a separate labeled test dataset. Prediction confidence should not be presented as model accuracy.

## 🛠️ Technology Stack

| Technology                | Application                                             |
| ------------------------- | ------------------------------------------------------- |
| Python                    | Core programming                                        |
| TensorFlow                | Deep learning framework                                 |
| Keras                     | Neural network development                              |
| MobileNetV2               | CNN architecture                                        |
| OpenCV                    | Computer vision and image processing, where implemented |
| NumPy                     | Numerical operations                                    |
| Pandas                    | Data analysis, where required                           |
| Matplotlib / Seaborn      | Model evaluation visualizations                         |
| Grad-CAM                  | Explainable AI                                          |
| Streamlit                 | Interactive web application                             |
| Git & GitHub              | Version control and project management                  |
| Hugging Face              | Model artifact hosting                                  |
| Streamlit Community Cloud | Application deployment                                  |

## 📂 Repository Structure

```text
DeepFER-Facial-Emotion-Recognition/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── LICENSE
│
├── models/
│   ├── deepfer_mobilenetv2.keras
│   └── emotion_labels.json
│
├── notebooks/
│   └── DeepFER_Model_Development.ipynb
│
├── src/
│   ├── preprocessing.py
│   ├── prediction.py
│   ├── evaluation.py
│   └── gradcam.py
│
├── assets/
│   ├── architecture.png
│   ├── dashboard_preview.png
│   └── gradcam_example.png
│
├── visualizations/
│   ├── confusion_matrix.png
│   ├── training_curves.png
│   └── emotion_distribution.png
│
└── docs/
    ├── methodology.md
    └── model_evaluation.md
```

*This is a suggested documentation structure. Retain your actual existing filenames and add modules only when implemented.*

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/DeepFER-Facial-Emotion-Recognition.git
```

### 2. Navigate to the project

```bash
cd DeepFER-Facial-Emotion-Recognition
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Configure model files

The application requires the trained model and its corresponding emotion label configuration.

Expected artifacts:

- `deepfer_mobilenetv2.keras`
- `emotion_labels.json`

Download or configure these artifacts using the project's Hugging Face model repository:

[https://huggingface.co/sumansangeet789/deepfer-facial-emotion-model](https://huggingface.co/sumansangeet789/deepfer-facial-emotion-model)

Ensure that the model files are placed in the paths expected by `app.py`.

### 6. Run the application

```bash
streamlit run app.py
```

Open the local application in your browser.

## 📈 Model Evaluation

A professional evaluation should report the following metrics using an independent labeled test dataset.

| Metric           | Purpose                                    |
| ---------------- | ------------------------------------------ |
| Accuracy         | Overall classification correctness         |
| Precision        | Correct positive predictions               |
| Recall           | Ability to identify actual class instances |
| F1-Score         | Balance between precision and recall       |
| Confusion Matrix | Class-wise prediction errors               |
| ROC-AUC          | Class discrimination, where appropriate    |

### Evaluation Visualization Examples

Add your actual evaluation outputs here after running the model evaluation pipeline.

**Confusion Matrix**

```text
assets/confusion_matrix.png
```

**Training and Validation Performance**

```text
assets/training_curves.png
```

**Class-wise Performance**

```text
assets/classification_report.png
```

Do not publish placeholder metrics as measured results.

## ☁️ Deployment

DeepFER is deployed using Streamlit Community Cloud.

**Live deployment:**
[https://deep-fer-facial-emotion-recognition-p3bffxmfgtalxlnwbldxaq.streamlit.app/](https://deep-fer-facial-emotion-recognition-p3bffxmfgtalxlnwbldxaq.streamlit.app/)

The deployment workflow includes:

1. Maintaining application code in GitHub.
2. Managing Python dependencies.
3. Hosting model artifacts separately when appropriate.
4. Connecting the repository to Streamlit Community Cloud.
5. Configuring model download and loading paths.
6. Testing predictions in the deployed environment.

## 🔮 Future Enhancements

Potential improvements to make DeepFER more production-oriented:

- Real-time webcam inference with optimized frame processing.
- Multi-face detection and independent predictions.
- Model benchmarking against alternative CNN architectures.
- Improved class imbalance handling.
- Model performance monitoring.
- Prediction history and downloadable reports.
- Batch image inference.
- Model quantization and inference optimization.
- Automated evaluation pipeline.
- Docker-based deployment.
- Unit tests and continuous integration.

## ⚠️ Limitations and Responsible AI

Facial expression classification is not equivalent to identifying a person's actual internal emotional state.

Predictions may be affected by:

- Lighting and image quality.
- Face orientation and occlusion.
- Demographic representation in training data.
- Dataset imbalance.
- Differences between training and real-world images.

This project should be used for research, learning, and computer vision experimentation, not for consequential decisions about individuals.

Use facial images only with appropriate consent, privacy safeguards, and applicable legal requirements.

## 👨‍💻 Author

**P Suman Sangeet**

PGDM – Big Data Analytics
Asia Pacific Institute of Management

**Areas of Interest:**

- Data Science and Artificial Intelligence
- Deep Learning
- Computer Vision
- Explainable AI
- Machine Learning Engineering
- AI Application Development

GitHub: [https://github.com/sumansangeet789](https://github.com/sumansangeet789)

## ⭐ Acknowledgements

Thanks to the open-source Python, TensorFlow, Keras, Streamlit, and Hugging Face communities for providing tools and resources that support the development of machine learning applications.

---

\<p align="center">
&#x20; \<strong>DeepFER – Making Computer Vision Predictions More Interactive and Explainable.\</strong>
\</p>

\<p align="center">
&#x20; If you find this project interesting, consider giving the repository a ⭐.
\</p>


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
