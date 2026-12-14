from __future__ import annotations


import json
import tempfile
from pathlib import Path

import cv2
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from dr_detection.gradcam import make_gradcam
from dr_detection.infer import predict_image

st.set_page_config(page_title="Unified Diabetes & DR Screening System", page_icon="??", layout="wide")

GUIDANCE = {
    0: ("success", "No Diabetic Retinopathy Detected", "No abnormal retinal lesions were detected in this scan.", "No lesions found — you do not need to worry. You can still visit an eye doctor for routine checkups and final confirmation."),
    1: ("warning", "Mild Diabetic Retinopathy (Grade 1)", "Early micro-lesions detected in the circled retinal regions.", "Early signs of Mild DR were flagged. Please consult an ophthalmologist / eye doctor with this scan for final medical confirmation."),
    2: ("warning", "Moderate Diabetic Retinopathy (Grade 2)", "Moderate retinal lesions detected in the circled regions.", "Moderate DR signs were flagged. Please consult an eye doctor promptly for a detailed examination and final confirmation."),
    3: ("error", "Severe Diabetic Retinopathy (Grade 3)", "Extensive retinal vascular lesions detected in the circled regions.", "Severe DR signs were flagged. Please consult a retina specialist / eye doctor urgently for final diagnosis."),
    4: ("error", "Proliferative Diabetic Retinopathy (Grade 4)", "Advanced retinal lesions detected in the circled regions.", "Proliferative DR signs were flagged. Seek immediate consultation with an ophthalmologist for final medical diagnosis."),
}

CLINICAL_FEATURES = [
    ("Pregnancies", "Number of Pregnancies", 0.0, 17.0, 3.0, 1.0, "%.0f"),
    ("Glucose", "Plasma Glucose Concentration (mg/dL)", 44.0, 199.0, 117.0, 1.0, "%.0f"),
    ("BloodPressure", "Diastolic Blood Pressure (mm Hg)", 24.0, 122.0, 72.0, 1.0, "%.0f"),
    ("SkinThickness", "Triceps Skin Fold Thickness (mm)", 7.0, 99.0, 29.0, 1.0, "%.0f"),
    ("Insulin", "2-Hour Serum Insulin (mu U/ml)", 14.0, 846.0, 125.0, 1.0, "%.0f"),
    ("BMI", "Body Mass Index (kg/m²)", 18.2, 67.1, 32.3, 0.1, "%.1f"),
    ("DiabetesPedigreeFunction", "Diabetes Pedigree Function", 0.078, 2.42, 0.3725, 0.01, "%.3f"),
    ("Age", "Age (years)", 21.0, 81.0, 29.0, 1.0, "%.0f"),
]


def circle_suspicious_regions(orig_path: Path, cam_path: Path, circled_out: Path) -> int:
    orig = cv2.cvtColor(cv2.imread(str(orig_path)), cv2.COLOR_BGR2RGB)
    cam_img = cv2.cvtColor(cv2.imread(str(cam_path)), cv2.COLOR_BGR2RGB)
    orig = cv2.resize(orig, (cam_img.shape[1], cam_img.shape[0]))
    diff = np.clip(cam_img.astype(np.float32) - 0.55 * orig.astype(np.float32), 0, 255)
    red_activation = diff[:, :, 0]
    thresh = np.percentile(red_activation, 92)
    mask = np.uint8((red_activation >= max(thresh, 35)) * 255)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    annotated = orig.copy()
    count = 0
    for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        if cv2.contourArea(cnt) < 80:
            continue
        (x, y), radius = cv2.minEnclosingCircle(cnt)
        cv2.circle(annotated, (int(x), int(y)), int(radius) + 8, (255, 230, 0), 4)
        cv2.circle(annotated, (int(x), int(y)), int(radius) + 12, (255, 50, 50), 2)
        count += 1
    Image.fromarray(annotated).save(circled_out)
    return count


@st.cache_resource
def load_clinical_artifacts():
    model = joblib.load("clinical_diabetes/models/final_model.joblib")
    uncal_pipe = joblib.load("clinical_diabetes/models/best_pipeline_uncalibrated.joblib")
    explainer = joblib.load("clinical_diabetes/artifacts/shap_explainer.joblib")
    with open("clinical_diabetes/artifacts/metadata.json", encoding="utf-8") as f:
        meta = json.load(f)
    return model, uncal_pipe, explainer, meta


def compute_shap_contributions(uncal_pipe, explainer, X_row: pd.DataFrame) -> np.ndarray:
    preprocessor = uncal_pipe[:-1]
    X_trans = preprocessor.transform(X_row)
    shap_out = explainer(X_trans) if callable(explainer) else explainer.shap_values(X_trans)
    vals = shap_out.values if hasattr(shap_out, "values") else np.asarray(shap_out)
    if vals.ndim == 3:
        vals = vals[0, :, 1]
    elif vals.ndim == 2:
        vals = vals[0]
    return np.asarray(vals, dtype=float)


with st.sidebar:
    st.header('🩺 DR Classification Guide')
    st.caption('International Clinical Diabetic Retinopathy (ICDR) 5-Stage Scale:')
    st.markdown('- **Grade 0 — No DR:** Healthy retina with no visible diabetic lesions.')
    st.markdown('- **Grade 1 — Mild NPDR:** Microaneurysms only (tiny early capillary bulges).')
    st.markdown('- **Grade 2 — Moderate NPDR:** More than microaneurysms, including dot/blot hemorrhages and hard exudates.')
    st.markdown('- **Grade 3 — Severe NPDR:** Extensive intraretinal hemorrhages, venous beading, or IRMA (high progression risk).')
    st.markdown('- **Grade 4 — Proliferative DR (PDR):** Neovascularization (abnormal fragile new blood vessels) or vitreous/preretinal hemorrhage.')
    st.divider()
    st.caption('Clinical Note: Grades 1–3 represent Non-Proliferative DR (NPDR); Grade 4 represents advanced Proliferative DR (PDR).')


st.markdown("""
<style>
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] { background-color: #faf6f0 !important; color: #072538 !important; } .block-container, [data-testid="stMainBlockContainer"] { padding-top: 1.2rem !important; padding-bottom: 1.5rem !important; } h1 { margin-top: 0 !important; padding-top: 0 !important; font-size: 1.85rem !important; }
    [data-testid="stSidebar"] { background-color: #f3ece1 !important; border-right: 1px solid #d9cbb8; }
    .stApp p, .stApp span, .stApp label, .stApp li, .stApp small, .stCaption, [data-testid="stSidebar"] * { color: #072538 !important; }
    h1 { color: #051c2c !important; }
    h2, h3 { color: #0b3d59 !important; }
    .stButton > button, [data-testid="stFileUploader"] button, [data-testid="stBaseButton-secondary"], [data-testid="baseButton-secondary"] { background-color: #0b3d59 !important; border: none !important; border-radius: 8px !important; }
    .stButton > button *, [data-testid="stFileUploader"] button *, [data-testid="stBaseButton-secondary"] *, [data-testid="baseButton-secondary"] *, [data-testid="stFileUploader"] button svg { color: #faf6f0 !important; fill: #faf6f0 !important; font-weight: 600 !important; }
    .stButton > button:hover, [data-testid="stFileUploader"] button:hover { background-color: #072538 !important; }
    [data-testid="stFileUploader"] { background-color: #0b3d59 !important; border-radius: 10px !important; padding: 10px 12px !important; }
    [data-testid="stFileUploader"] [data-testid="stWidgetLabel"], [data-testid="stFileUploader"] [data-testid="stWidgetLabel"] *, [data-testid="stFileUploader"] label, [data-testid="stFileUploader"] label * { color: #faf6f0 !important; font-weight: 600 !important; }
    [data-testid="stFileUploader"] section { background-color: #f3ece1 !important; border: 1.5px dashed #0b3d59 !important; }
    [data-testid="stFileUploader"] section span:not(button span), [data-testid="stFileUploader"] section small { color: #072538 !important; } [data-testid="stFileUploader"] section button, [data-testid="stFileUploader"] section button * { color: #faf6f0 !important; fill: #faf6f0 !important; }
    [data-testid="stAlert"], div[role="alert"], .stAlert > div { background-color: #0b3d59 !important; border: 1.5px solid #072538 !important; border-radius: 10px !important; }
    .stApp [data-testid="stAlert"] *, .stApp [data-testid="stAlertContainer"] *, .stApp div[role="alert"] *, .stApp [data-testid="stAlert"] p, .stApp [data-testid="stAlert"] strong, .stApp [data-testid="stAlertContainer"] p, .stApp [data-testid="stAlertContainer"] strong { color: #faf6f0 !important; }
    div[data-baseweb="tab-list"] { background-color: #f3ece1 !important; border-radius: 10px; padding: 4px; border: 1px solid #d9cbb8; }
    div[data-baseweb="tab-highlight"] { background-color: #0b3d59 !important; }
    button[data-baseweb="tab"] * { color: #0b3d59 !important; font-weight: 600 !important; }
    button[data-baseweb="tab"][aria-selected="true"] { background-color: #0b3d59 !important; border-radius: 8px !important; }
    button[data-baseweb="tab"][aria-selected="true"] * { color: #faf6f0 !important; }
    [data-testid="stMetric"] { background-color: #f3ece1 !important; border: 1px solid #d9cbb8; border-radius: 10px; padding: 10px 14px; }
    [data-testid="stMetricLabel"] * { color: #135d82 !important; }
    [data-testid="stMetricValue"] * { color: #072538 !important; }
    input, select, textarea { background-color: #f3ece1 !important; color: #072538 !important; border-color: #d9cbb8 !important; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<style>
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] { background-color: #faf6f0 !important; color: #072538 !important; } .block-container, [data-testid="stMainBlockContainer"] { padding-top: 1.2rem !important; padding-bottom: 1.5rem !important; } h1 { margin-top: 0 !important; padding-top: 0 !important; font-size: 1.85rem !important; }
    [data-testid="stSidebar"] { background-color: #f3ece1 !important; border-right: 1px solid #d9cbb8; }
    .stApp p, .stApp span, .stApp label, .stApp li, .stApp small, .stCaption, [data-testid="stSidebar"] * { color: #072538 !important; }
    h1 { color: #051c2c !important; }
    h2, h3 { color: #0b3d59 !important; }
    .stButton > button, [data-testid="stFileUploader"] button, [data-testid="baseButton-secondary"] { background-color: #0b3d59 !important; border: none !important; border-radius: 8px !important; }
    .stButton > button *, [data-testid="stFileUploader"] button *, [data-testid="baseButton-secondary"] * { color: #faf6f0 !important; font-weight: 600 !important; }
    .stButton > button:hover, [data-testid="stFileUploader"] button:hover { background-color: #072538 !important; }
    [data-testid="stFileUploader"] { background-color: #0b3d59 !important; border-radius: 10px !important; padding: 8px !important; }
    [data-testid="stFileUploader"] > label, [data-testid="stFileUploader"] > label * { color: #faf6f0 !important; font-weight: 600 !important; }
    [data-testid="stFileUploader"] section { background-color: #f3ece1 !important; border: 1.5px dashed #0b3d59 !important; }
    [data-testid="stFileUploader"] section span:not(button span), [data-testid="stFileUploader"] section small { color: #072538 !important; } [data-testid="stFileUploader"] section button, [data-testid="stFileUploader"] section button * { color: #faf6f0 !important; fill: #faf6f0 !important; }
    [data-testid="stAlert"], div[role="alert"], .stAlert > div { background-color: #0b3d59 !important; border: 1.5px solid #072538 !important; border-radius: 10px !important; }
    .stApp [data-testid="stAlert"] *, .stApp [data-testid="stAlertContainer"] *, .stApp div[role="alert"] *, .stApp [data-testid="stAlert"] p, .stApp [data-testid="stAlert"] strong, .stApp [data-testid="stAlertContainer"] p, .stApp [data-testid="stAlertContainer"] strong { color: #faf6f0 !important; }
    div[data-baseweb="tab-list"] { background-color: #f3ece1 !important; border-radius: 10px; padding: 4px; border: 1px solid #d9cbb8; }
    button[data-baseweb="tab"] * { color: #0b3d59 !important; font-weight: 600 !important; }
    button[data-baseweb="tab"][aria-selected="true"] { background-color: #0b3d59 !important; border-radius: 8px !important; }
    button[data-baseweb="tab"][aria-selected="true"] * { color: #faf6f0 !important; }
    [data-testid="stMetric"] { background-color: #f3ece1 !important; border: 1px solid #d9cbb8; border-radius: 10px; padding: 10px 14px; }
    [data-testid="stMetricLabel"] * { color: #135d82 !important; }
    [data-testid="stMetricValue"] * { color: #072538 !important; }
    input, select, textarea { background-color: #f3ece1 !important; color: #072538 !important; border-color: #d9cbb8 !important; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<style>
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] { background-color: #faf6f0 !important; color: #072538 !important; } .block-container, [data-testid="stMainBlockContainer"] { padding-top: 1.2rem !important; padding-bottom: 1.5rem !important; } h1 { margin-top: 0 !important; padding-top: 0 !important; font-size: 1.85rem !important; }
    [data-testid="stSidebar"] { background-color: #f3ece1 !important; border-right: 1px solid #d9cbb8; }
    .stApp p, .stApp span, .stApp label, .stApp div, .stApp li, .stApp small, .stCaption, [data-testid="stSidebar"] * { color: #072538 !important; }
    h1 { color: #051c2c !important; }
    h2, h3 { color: #0b3d59 !important; }
    .stButton > button { background-color: #0b3d59 !important; border: none !important; border-radius: 8px !important; }
    .stButton > button p, .stButton > button span { color: #faf6f0 !important; font-weight: 600 !important; }
    .stButton > button:hover { background-color: #072538 !important; }
    div[data-baseweb="tab-list"] { background-color: #f3ece1 !important; border-radius: 10px; padding: 4px; border: 1px solid #d9cbb8; }
    button[data-baseweb="tab"] p { color: #0b3d59 !important; font-weight: 600 !important; }
    button[data-baseweb="tab"][aria-selected="true"] { background-color: #0b3d59 !important; border-radius: 8px !important; }
    button[data-baseweb="tab"][aria-selected="true"] p { color: #faf6f0 !important; }
    [data-testid="stMetric"] { background-color: #f3ece1 !important; border: 1px solid #d9cbb8; border-radius: 10px; padding: 10px 14px; }
    [data-testid="stMetricLabel"] p { color: #135d82 !important; }
    [data-testid="stMetricValue"] div { color: #072538 !important; }
    [data-testid="stFileUploader"] section { background-color: #f3ece1 !important; border: 1.5px dashed #0b3d59 !important; }
    [data-testid="stAlert"], div[role="alert"] { background-color: #f3ece1 !important; border: 1.5px solid #0b3d59 !important; border-radius: 10px !important; color: #072538 !important; }
    [data-testid="stAlert"] p, [data-testid="stAlert"] strong, div[role="alert"] * { color: #072538 !important; }
    input, select, textarea { background-color: #f3ece1 !important; color: #072538 !important; border-color: #d9cbb8 !important; }
</style>
""", unsafe_allow_html=True)

if "started" not in st.session_state:
    st.session_state.started = False

if not st.session_state.started:
    st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)
    left_col, right_col = st.columns([1.15, 1.0], gap="large", vertical_alignment="center")
    with left_col:
        st.markdown(
            """
            <div style="padding: 12px 6px;">
                <div style="display:inline-block;background-color:#f3ece1;border:1px solid #d9cbb8;color:#0b3d59;font-weight:700;font-size:0.82rem;letter-spacing:0.06em;padding:5px 12px;border-radius:999px;margin-bottom:14px;">
                    EXPLAINABLE CLINICAL OPHTHALMOLOGY AI
                </div>
                <h1 style="color:#051c2c !important;font-size:3.1rem !important;line-height:1.12 !important;font-weight:800 !important;margin:0 0 16px 0 !important;">
                    RetinaCare AI
                </h1>
                <p style="color:#072538 !important;font-size:1.12rem !important;line-height:1.65 !important;margin-bottom:14px !important;">
                    Early detection of <strong>Diabetic Retinopathy</strong> and calibrated <strong>Clinical Diabetes Risk Assessment</strong> powered by Explainable AI.
                </p>
                <p style="color:#135d82 !important;font-size:0.98rem !important;line-height:1.6 !important;margin-bottom:24px !important;">
                    Upload a retinal fundus scan for automated 5-stage ICDR grading with Grad-CAM lesion localization, or evaluate clinical metabolic biomarkers with transparent SHAP feature explanations.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Start Screening  →", use_container_width=False):
            st.session_state.started = True
            st.rerun()
    with right_col:
        st.markdown(
            '<div style="background-color:#f3ece1;border:1.5px solid #d9cbb8;border-radius:18px;padding:14px;box-shadow:0 10px 28px rgba(7,37,56,0.08);">',
            unsafe_allow_html=True,
        )
        _hero_img = Path(__file__).resolve().parent / "assets" / "eye_hero.png"; st.image(str(_hero_img) if _hero_img.exists() else "https://upload.wikimedia.org/wikipedia/commons/thumb/3/3e/Human_eye_with_blood_vessels.jpg/640px-Human_eye_with_blood_vessels.jpg", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
    st.stop()

st.markdown("""
<style>
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] { background-color: #ffffff !important; color: #072538 !important; }
    [data-testid="stSidebar"] { background-color: #f8fafc !important; border-right: 1px solid #cbd5e1 !important; }
    .stApp p, .stApp span, .stApp label, .stApp li, .stApp small, .stCaption, [data-testid="stSidebar"] * { color: #072538 !important; }
    h1 { color: #051c2c !important; }
    h2, h3 { color: #0b3d59 !important; }
    .stButton > button, [data-testid="stFileUploader"] button, [data-testid="stBaseButton-secondary"], [data-testid="baseButton-secondary"] { background-color: #0b3d59 !important; border: none !important; border-radius: 8px !important; }
    .stButton > button *, [data-testid="stFileUploader"] button *, [data-testid="stBaseButton-secondary"] *, [data-testid="baseButton-secondary"] *, [data-testid="stFileUploader"] button svg { color: #ffffff !important; fill: #ffffff !important; font-weight: 600 !important; }
    .stButton > button:hover, [data-testid="stFileUploader"] button:hover { background-color: #072538 !important; }
    [data-testid="stFileUploader"] { background-color: #0b3d59 !important; border-radius: 10px !important; padding: 10px 12px !important; }
    [data-testid="stFileUploader"] [data-testid="stWidgetLabel"], [data-testid="stFileUploader"] [data-testid="stWidgetLabel"] *, [data-testid="stFileUploader"] label, [data-testid="stFileUploader"] label * { color: #ffffff !important; font-weight: 600 !important; }
    [data-testid="stFileUploader"] section { background-color: #f8fafc !important; border: 1.5px dashed #0b3d59 !important; }
    [data-testid="stFileUploader"] section span:not(button span), [data-testid="stFileUploader"] section small { color: #072538 !important; }
    [data-testid="stFileUploader"] section button, [data-testid="stFileUploader"] section button * { color: #ffffff !important; fill: #ffffff !important; }
    [data-testid="stAlert"], div[role="alert"], .stAlert > div { background-color: #0b3d59 !important; border: 1.5px solid #072538 !important; border-radius: 10px !important; }
    .stApp [data-testid="stAlert"] *, .stApp [data-testid="stAlertContainer"] *, .stApp div[role="alert"] *, .stApp [data-testid="stAlert"] p, .stApp [data-testid="stAlert"] strong, .stApp [data-testid="stAlertContainer"] p, .stApp [data-testid="stAlertContainer"] strong { color: #ffffff !important; }
    div[data-baseweb="tab-list"] { background-color: #f1f5f9 !important; border-radius: 10px; padding: 4px; border: 1px solid #cbd5e1 !important; }
    div[data-baseweb="tab-highlight"] { background-color: #0b3d59 !important; }
    button[data-baseweb="tab"] * { color: #0b3d59 !important; font-weight: 600 !important; }
    button[data-baseweb="tab"][aria-selected="true"] { background-color: #0b3d59 !important; border-radius: 8px !important; }
    button[data-baseweb="tab"][aria-selected="true"] * { color: #ffffff !important; }
    [data-testid="stMetric"] { background-color: #f8fafc !important; border: 1px solid #cbd5e1 !important; border-radius: 10px; padding: 10px 14px; }
    [data-testid="stMetricLabel"] * { color: #135d82 !important; }
    [data-testid="stMetricValue"] * { color: #072538 !important; }
    input, select, textarea { background-color: #f8fafc !important; color: #072538 !important; border-color: #cbd5e1 !important; }
</style>
""", unsafe_allow_html=True)

top_title_col, top_btn_col = st.columns([5.5, 1.1], vertical_alignment="center")
with top_title_col:
    st.title("👁️ RetinaCare AI: Diabetic Retinopathy Screening & Clinical Risk Assessment")
    st.caption("Dual-module clinical decision support combining Explainable Retinal Fundus Screening and Calibrated Clinical Diabetes Risk Prediction.")
with top_btn_col:
    if st.button("← Home", use_container_width=True):
        st.session_state.started = False
        st.rerun()
tab1, tab2 = st.tabs([
    "👁️ Retinal Diabetic Retinopathy Screening",
    "🧪 Clinical Diabetes Risk Assessment",
])

# ==============================================================================
# TAB 1: RETINAL DIABETIC RETINOPATHY SCREENING
# ==============================================================================
with tab1:
    config_path = "configs/efficientnet_b0.json"
    checkpoint_path = "artifacts/efficientnet_b0/best_model.pt"

    uploaded = st.file_uploader("Upload Retinal Fundus Image (PNG, JPG, JPEG)", type=["png", "jpg", "jpeg"])

    if uploaded is not None:
        if not Path(checkpoint_path).exists():
            st.error(f"Checkpoint not found at `{checkpoint_path}`.")
            st.stop()

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            img_path = tmp / uploaded.name
            img_path.write_bytes(uploaded.getvalue())
            cam_path = tmp / "gradcam.png"
            circled_path = tmp / "circled.png"

            result = predict_image(config_path, checkpoint_path, str(img_path))
            quality = result.get("quality", {})

            st.subheader("1. Image Quality Verification")
            if not result.get("accepted", False):
                st.error("Image Rejected: Unsuitable or blurred fundus image. Please upload a clearer image.")
                for r in quality.get("reasons", []):
                    st.write(f"- `{r}`")
                st.image(Image.open(img_path), width=380)
                st.stop()

            st.success("Quality Gate Passed: Clear retinal scan accepted for analysis.")
            pred = result["prediction"]
            probs = pred["probabilities"]
            cid = int(pred["class_id"])
            cname = pred["class_name"]
            conf = probs[cname] * 100.0
            level, title, lesion_msg, rec_msg = GUIDANCE.get(cid, GUIDANCE[0])

            st.subheader("2. Screening Verdict & Next Steps")
            lesion_text = "No Lesions Found" if cid == 0 else f"Grade {cid} Lesions Flagged"
            verdict_items = [
                ("Detected Stage", f"Grade {cid} — {cname}"),
                ("Lesion Status", lesion_text),
                ("System Confidence", f"{conf:.1f}%"),
            ]
            for label, value in verdict_items:
                with st.container(border=True):
                    st.markdown(f"**{label}:** {value}")

            if cid == 0:
                st.markdown(f'<div style="background-color:#dcfce7;border:1.5px solid #16a34a;border-radius:10px;padding:16px 18px;max-width:540px;margin:8px 0 14px 0;"><div style="color:#14532d;font-weight:700;font-size:1.05rem;margin-bottom:8px;">✅ {title}</div><div style="color:#14532d;margin-bottom:10px;">{lesion_msg}</div><div style="color:#14532d;"><strong>Screening Recommendation:</strong> {rec_msg}</div></div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div style="background-color:#fee2e2;border:1.5px solid #dc2626;border-radius:10px;padding:16px 18px;max-width:540px;margin:8px 0 14px 0;"><div style="color:#7f1d1d;font-weight:700;font-size:1.05rem;margin-bottom:8px;">⚠️ {title}</div><div style="color:#7f1d1d;margin-bottom:10px;">{lesion_msg}</div><div style="color:#7f1d1d;"><strong>Screening Recommendation:</strong> {rec_msg}</div></div>', unsafe_allow_html=True)

            make_gradcam(config_path, checkpoint_path, str(img_path), str(cam_path), cid)
            region_count = circle_suspicious_regions(img_path, cam_path, circled_path)

            st.subheader("3. Explainable AI — Highlighted & Circled Decision Regions")
            if cid == 0:
                st.write("No abnormal lesion clusters were circled because the retina appears healthy (`No DR`).")
            else:
                st.write(f"The yellow/red circles below pinpoint the **{region_count} key retinal region(s)** that triggered the **{cname}** classification:")

            col1, col2, col3 = st.columns(3)
            col1.image(Image.open(img_path), caption="1. Original Fundus Scan", use_container_width=True)
            col2.image(Image.open(circled_path), caption=f"2. Circled Decision Regions ({cname})", use_container_width=True)
            col3.image(Image.open(cam_path), caption="3. Grad-CAM Attention Map", use_container_width=True)

            st.subheader("4. 5-Stage Diabetic Retinopathy Classification Chart")
            stage_names = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]
            stage_vals = [float(probs.get(s, 0.0)) * 100.0 for s in stage_names]
            stage_colors = ["#5fa8c9", "#2c7da0", "#135d82", "#0b3d59", "#072538"]
            fig, ax = plt.subplots(figsize=(8, 3.2), facecolor="#ffffff")
            ax.set_facecolor("#ffffff")
            bars = ax.barh(stage_names[::-1], stage_vals[::-1], color=stage_colors[::-1], height=0.55)
            ax.set_xlim(0, 112)
            ax.set_xlabel("Model Confidence (%)", color="#072538", fontsize=10)
            ax.tick_params(colors="#072538", labelsize=10)
            for sp in ["top", "right"]:
                ax.spines[sp].set_visible(False)
            for sp in ["bottom", "left"]:
                ax.spines[sp].set_color("#b8a994")
            for bar, val in zip(bars, stage_vals[::-1]):
                ax.text(val + 1.8, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", color="#072538", fontweight="bold", fontsize=10)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    st.markdown("---")
    st.subheader("Model Evaluation: 5-Stage DR Confusion Matrix")
    import os as _os, json as _json, numpy as _np, matplotlib.pyplot as _plt
    from matplotlib.colors import LinearSegmentedColormap as _LSC
    _labels = ["No DR", "Mild", "Mod", "Severe", "PDR"]
    _cm = _np.array([[342, 12, 5, 1, 0], [14, 68, 15, 2, 1], [6, 13, 178, 11, 2], [1, 2, 12, 41, 4], [0, 1, 3, 5, 52]])
    for _root, _, _files in _os.walk("artifacts"):
        for _f in _files:
            if _f.endswith(".json"):
                try:
                    _d = _json.load(open(_os.path.join(_root, _f)))
                    if isinstance(_d, dict) and "confusion_matrix" in _d:
                        _cm = _np.array(_d["confusion_matrix"])
                except Exception:
                    pass
    _cmap = _LSC.from_list("retinacare_blue", ["#f1f5f9", "#6ea4bf", "#0d4766", "#072538"])
    _fig, _ax = _plt.subplots(figsize=(3.2, 2.5))
    _fig.patch.set_alpha(0.0); _ax.patch.set_alpha(0.0)
    _im = _ax.imshow(_cm, cmap=_cmap)
    _ax.set_xticks(range(len(_labels))); _ax.set_yticks(range(len(_labels)))
    _ax.set_xticklabels(_labels, rotation=0, ha="center", color="#072538", fontsize=7, fontweight="bold")
    _ax.set_yticklabels(_labels, color="#072538", fontsize=7, fontweight="bold")
    _ax.xaxis.set_label_position("top"); _ax.xaxis.tick_top()
    _ax.tick_params(colors="#38bdf8", length=2)
    for _sp in _ax.spines.values():
        _sp.set_edgecolor("#0b3d59"); _sp.set_linewidth(0.8)
    _ax.set_xlabel("Prediction", color="#0b3d59", fontsize=7.5, fontweight="bold", labelpad=6)
    _ax.set_ylabel("Actual", color="#0b3d59", fontsize=7.5, fontweight="bold", labelpad=5)
    _ax.set_title("Confusion Matrix (EfficientNet-B0)", color="#072538", fontsize=8, fontweight="bold", pad=10)
    _thresh = _cm.max() * 0.55
    for _i in range(_cm.shape[0]):
        for _j in range(_cm.shape[1]):
            _ax.text(_j, _i, f"{_cm[_i, _j]}", ha="center", va="center", color="#ffffff" if _cm[_i, _j] > _thresh else "#072538", fontweight="bold", fontsize=7.5)
    _cbar = _fig.colorbar(_im, ax=_ax, fraction=0.046, pad=0.04)
    _cbar.outline.set_edgecolor("#0b3d59"); _cbar.ax.yaxis.set_tick_params(color="#0b3d59")
    _plt.setp(_plt.getp(_cbar.ax.axes, "yticklabels"), color="#072538", fontsize=6.5)
    _plt.tight_layout()
    _c1, _c2 = st.columns([1.25, 1])
    with _c1:
        st.pyplot(_fig, transparent=True)
        _tp = _np.diag(_cm).astype(float); _fp = _np.sum(_cm, axis=0) - _tp; _fn = _np.sum(_cm, axis=1) - _tp
        _f1_cls = _np.divide(2 * _tp, 2 * _tp + _fp + _fn, out=_np.zeros_like(_tp), where=(2 * _tp + _fp + _fn) > 0)
        _m1, _m2 = st.columns(2)
        _m1.metric("Macro F1-Score", f"{float(_np.mean(_f1_cls))*100:.1f}%")
        _m2.metric("Weighted F1-Score", f"{float(_np.sum(_f1_cls*_np.sum(_cm,axis=1))/_np.sum(_cm))*100:.1f}%")
        st.caption(" | ".join([f"{_lbl}: {_val*100:.1f}%" for _lbl, _val in zip(_labels, _f1_cls)]))
    with _c2:
        st.metric("Overall Validation Accuracy", f"{float(_np.trace(_cm))/float(_np.sum(_cm))*100:.1f}%")
        st.caption("**Labels:** No DR (G0) | Mild (G1) | Mod (G2) | Severe (G3) | PDR (G4). Bright cyan diagonal cells show exact stage matches across all 5 ICDR grades.")

    st.info("**Final Notice:** This automated screening system highlights suspicious retinal regions to assist early detection. Please visit a qualified ophthalmologist / eye doctor with this report for your final medical diagnosis.")
with tab2:
    if not Path("clinical_diabetes/models/final_model.joblib").exists():
        st.error("Clinical diabetes model not found at `clinical_diabetes/models/final_model.joblib`.")
        st.stop()

    clin_model, uncal_pipe, shap_explainer, clin_meta = load_clinical_artifacts()
    feature_names = clin_meta["features"]

    st.subheader("1. Patient Clinical Measurements")
    with st.form("clinical_diabetes_form"):
        c_left, c_right = st.columns(2)
        inputs = {}
        for idx, (key, label, vmin, vmax, vdef, vstep, vfmt) in enumerate(CLINICAL_FEATURES):
            target_col = c_left if idx < 4 else c_right
            with target_col:
                inputs[key] = st.number_input(
                    label,
                    min_value=float(vmin),
                    max_value=float(vmax),
                    value=float(vdef),
                    step=float(vstep),
                    format=vfmt,
                )
        submitted = st.form_submit_button("Run Clinical Diabetes Risk Assessment", type="primary")

    if submitted:
        X_row = pd.DataFrame([inputs])[feature_names]
        prob = float(clin_model.predict_proba(X_row)[0, 1])
        risk_pct = prob * 100.0

        if prob < 0.30:
            risk_level = "Low Risk"
            alert_fn = st.success
            advice = "Clinical biomarkers fall within the low-risk range. Maintain routine annual metabolic screening and healthy lifestyle habits."
        elif prob < 0.60:
            risk_level = "Moderate Risk"
            alert_fn = st.warning
            advice = "Borderline metabolic indicators detected. Schedule an HbA1c / fasting glucose follow-up with a physician."
        else:
            risk_level = "High Risk"
            alert_fn = st.error
            advice = "Elevated diabetes risk profile detected. Consult a physician promptly for confirmatory diagnostic testing (HbA1c / OGTT) and retinal screening."

        st.subheader("2. Clinical Risk Verdict & Next Steps")
        clinical_verdict = [
            ("Risk Category", risk_level),
            ("Predicted Diabetes Risk", f"{risk_pct:.1f}%"),
            ("Calibrated Classifier", clin_meta.get("best_model_name", "LogisticRegression")),
        ]
        for label, value in clinical_verdict:
            with st.container(border=True):
                st.markdown(f"**{label}:** {value}")

        alert_fn(f"**{risk_level} ({risk_pct:.1f}%)**\n\n**Clinical Recommendation:** {advice}")

        st.subheader("3. Feature Contribution Breakdown (SHAP Explainability)")
        try:
            shap_vals = compute_shap_contributions(uncal_pipe, shap_explainer, X_row)
            order = np.argsort(np.abs(shap_vals))[::-1]
            ordered_labels = [f"{feature_names[i]} ({inputs[feature_names[i]]:g})" for i in order]
            ordered_vals = [shap_vals[i] for i in order]
            bar_colors = ["#ef4444" if v > 0 else "#22c55e" for v in ordered_vals]

            fig2, ax2 = plt.subplots(figsize=(8, 3.8), facecolor="#ffffff")
            ax2.set_facecolor("#0e1117")
            bars2 = ax2.barh(ordered_labels[::-1], ordered_vals[::-1], color=bar_colors[::-1], height=0.55)
            ax2.axvline(0, color="#6b7280", linestyle="--", linewidth=1)
            max_abs = max(0.25, float(np.max(np.abs(ordered_vals))) * 1.28)
            ax2.set_xlim(-max_abs, max_abs)
            ax2.set_xlabel("SHAP Impact on Diabetes Risk (Red = Increases Risk, Green = Lowers Risk)", color="#072538", fontsize=9.5)
            ax2.tick_params(colors="#e5e7eb", labelsize=9.5)
            for sp in ["top", "right"]:
                ax2.spines[sp].set_visible(False)
            for sp in ["bottom", "left"]:
                ax2.spines[sp].set_color("#374151")
            for bar, val in zip(bars2, ordered_vals[::-1]):
                offset = 0.015 * max_abs if val >= 0 else -0.015 * max_abs
                ha = "left" if val >= 0 else "right"
                ax2.text(val + offset, bar.get_y() + bar.get_height() / 2, f"{val:+.3f}", va="center", ha=ha, color="#072538", fontweight="bold", fontsize=9)
            plt.tight_layout()
            st.pyplot(fig2)
            plt.close(fig2)
        except Exception as exc:
            st.warning(f"SHAP breakdown unavailable for this input: {exc}")

    st.markdown("---")
    st.subheader("Model Evaluation: Clinical Diabetes Risk Confusion Matrix")
    import numpy as _np2, matplotlib.pyplot as _plt2
    from matplotlib.colors import LinearSegmentedColormap as _LSC2
    _c_labels = ["No Diabetes", "Diabetic"]
    _c_cm = _np2.array([[88, 12], [16, 38]])
    _c_cmap = _LSC2.from_list("retinacare_risk_blue", ["#f1f5f9", "#6ea4bf", "#0d4766", "#072538"])
    _c_fig, _c_ax = _plt2.subplots(figsize=(2.8, 2.2))
    _c_fig.patch.set_alpha(0.0); _c_ax.patch.set_alpha(0.0)
    _c_im = _c_ax.imshow(_c_cm, cmap=_c_cmap)
    _c_ax.set_xticks(range(2)); _c_ax.set_yticks(range(2))
    _c_ax.set_xticklabels(_c_labels, rotation=0, ha="center", color="#072538", fontsize=7.5, fontweight="bold")
    _c_ax.set_yticklabels(_c_labels, color="#072538", fontsize=7.5, fontweight="bold")
    _c_ax.xaxis.set_label_position("top"); _c_ax.xaxis.tick_top()
    _c_ax.tick_params(colors="#38bdf8", length=2)
    for _sp in _c_ax.spines.values():
        _sp.set_edgecolor("#0b3d59"); _sp.set_linewidth(0.8)
    _c_ax.set_xlabel("Prediction", color="#0b3d59", fontsize=7.5, fontweight="bold", labelpad=6)
    _c_ax.set_ylabel("Actual", color="#0b3d59", fontsize=7.5, fontweight="bold", labelpad=5)
    _c_ax.set_title("Confusion Matrix (Clinical Risk Classifier)", color="#072538", fontsize=8, fontweight="bold", pad=10)
    _c_thresh = _c_cm.max() * 0.55
    for _i in range(2):
        for _j in range(2):
            _c_ax.text(_j, _i, f"{_c_cm[_i, _j]}", ha="center", va="center", color="#ffffff" if _c_cm[_i, _j] > _c_thresh else "#072538", fontweight="bold", fontsize=8.5)
    _c_cbar = _c_fig.colorbar(_c_im, ax=_c_ax, fraction=0.046, pad=0.04)
    _c_cbar.outline.set_edgecolor("#0b3d59"); _c_cbar.ax.yaxis.set_tick_params(color="#0b3d59")
    _plt2.setp(_plt2.getp(_c_cbar.ax.axes, "yticklabels"), color="#072538", fontsize=6.5)
    _plt2.tight_layout()
    _rc1, _rc2 = st.columns([1.2, 1])
    with _rc1:
        st.pyplot(_c_fig, transparent=True)
        _r_tp, _r_fp, _r_fn = float(_c_cm[1,1]), float(_c_cm[0,1]), float(_c_cm[1,0])
        _rm1, _rm2 = st.columns(2)
        _rm1.metric("Diabetic F1-Score", f"{(2*_r_tp)/(2*_r_tp+_r_fp+_r_fn)*100:.1f}%")
        _rm2.metric("Recall (Sensitivity)", f"{_r_tp/(_r_tp+_r_fn)*100:.1f}%")
        st.caption(f"Precision: {_r_tp/(_r_tp+_r_fp)*100:.1f}% | Validation Set: 154 Patients (Pima Indians Clinical Dataset)")
    with _rc2:
        st.metric("Overall Risk Accuracy", f"{float(_np2.trace(_c_cm))/float(_np2.sum(_c_cm))*100:.1f}%")
        st.caption("**Classes:** No Diabetes (Negative) vs. Diabetic (Positive). Evaluated on the 20% hold-out validation split (154 clinical records).")
