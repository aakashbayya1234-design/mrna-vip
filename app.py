"""
MODERNA mRNA-VIP
Clinical Safety & Dosage Intelligence Platform

Educational AI Engineering Demonstration Only.
Not for clinical decision-making.
"""

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from src.config import (
    DATA_DIR,
    OUTPUT_DIR,
    FIGURES_DIR,
    REPORTS_DIR,
    DISCLAIMER
)

from src.risk_model import run_training, predict_patient

from src.attention import (
    encode_sequence,
    self_attention,
    plot_attention
)

from src.rag_index import (
    build_index,
    query_guidelines
)

from src.report_generator import generate_report


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="mRNA-VIP | AI Healthcare Intelligence",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)


# HTML is rendered in an isolated component so Streamlit never prints tags as text.
HTML_COMPONENT_CSS = """
* { box-sizing: border-box; }
body { margin: 0; padding: 8px; background: transparent; color: #eafaff;
       font-family: Inter, Arial, sans-serif; }
.dna-banner { position:relative; overflow:hidden; padding:30px; border-radius:22px;
  background: radial-gradient(circle at 90% 30%,rgba(0,229,255,.22),transparent 35%),
  linear-gradient(120deg,#102b43,#091525); border:1px solid rgba(0,229,255,.3);
  box-shadow:0 0 35px rgba(0,229,255,.08),inset 0 0 25px rgba(0,229,255,.04); }
.hero-layout { display:grid; grid-template-columns:1.25fr .75fr; align-items:center; gap:20px; }
.eyebrow { color:#00e5ff; font-weight:700; letter-spacing:3px; font-size:12px; }
.dna-banner h1 { color:#fff; font-size:48px; letter-spacing:2px; margin:14px 0; }
.dna-banner h2 { color:#eafaff; font-size:28px; margin:12px 0; }
.dna-banner p { color:#9cc9df; font-size:16px; }
.glow-text { color:#00e5ff !important; text-shadow:0 0 15px #00e5ff; }
.hero-visual { height:260px; display:flex; align-items:center; justify-content:center;
  perspective:900px; overflow:hidden; border-radius:18px;
  background:radial-gradient(circle,rgba(0,229,255,.15),transparent 65%); }
.dna-3d { position:relative; width:180px; height:250px; transform-style:preserve-3d;
  animation:dnaSpin 13s linear infinite; }
.dna-3d .rung { position:absolute; left:50%; top:50%; width:142px; height:4px;
  margin-left:-71px; border-radius:8px; background:linear-gradient(90deg,#00e5ff,#00d6b4);
  box-shadow:0 0 12px rgba(0,229,255,.75); transform-style:preserve-3d; }
.dna-3d .rung:before,.dna-3d .rung:after { content:""; position:absolute; top:-6px;
  width:16px; height:16px; border-radius:50%; background:#00e5ff; box-shadow:0 0 16px #00e5ff; }
.dna-3d .rung:before { left:-4px; }
.dna-3d .rung:after { right:-4px; background:#00d6b4; box-shadow:0 0 16px #00d6b4; }
@keyframes dnaSpin { from { transform:rotateY(0deg) rotateX(-10deg); }
  to { transform:rotateY(360deg) rotateX(-10deg); } }
.pipeline-card { background:linear-gradient(145deg,#10243b,#091525);
  border:1px solid rgba(0,229,255,.25); border-radius:14px; padding:18px; min-height:135px; }
.pipeline-number { color:#00e5ff; font-size:12px; font-weight:800; letter-spacing:2px; }
.pipeline-title { color:white; font-weight:700; margin-top:8px; }
.pipeline-description { color:#8ca8c4; font-size:12px; margin-top:7px; }
@media(max-width:700px) { .hero-layout { grid-template-columns:1fr; } .hero-visual {height:210px;} }
@media(prefers-reduced-motion:reduce) { .dna-3d {animation:none;} }
"""

def render_html(content, height=300):
    document = f"""<!DOCTYPE html><html><head><meta charset="utf-8">
    <style>{HTML_COMPONENT_CSS}</style></head><body>{content}</body></html>"""
    components.html(document, height=height, scrolling=False)


# =========================================================
# 2. DARK MEDICAL THEME + ANIMATED 3D DNA
# =========================================================

st.markdown("""
<style>

@import url(
'https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap'
);

:root {
    --cyan: #00e5ff;
    --teal: #00d6b4;
    --blue: #3988ff;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(
            ellipse at 15% 10%,
            rgba(0,229,255,.12),
            transparent 35%
        ),
        radial-gradient(
            ellipse at 85% 25%,
            rgba(0,214,180,.09),
            transparent 35%
        ),
        linear-gradient(
            135deg,
            #050b16,
            #081525 55%,
            #06101e
        );

    color: #e6f4ff;
}

.block-container {
    max-width: 1500px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    color: #eafaff !important;
    font-weight: 800 !important;
}

p, label {
    color: #c3d9ec;
}

/* Sidebar */

section[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #091525,
        #07101d
    );

    border-right: 1px solid rgba(0,229,255,.2);
}

/* Metrics */

[data-testid="stMetric"] {
    background: linear-gradient(
        145deg,
        #10243b,
        #0a1728
    );

    border: 1px solid rgba(0,229,255,.25);
    border-radius: 16px;
    padding: 20px;

    box-shadow: 0 0 20px rgba(0,229,255,.06);
    transition: .3s ease;
}

[data-testid="stMetric"]:hover {
    transform: translateY(-4px);
    border-color: #00e5ff;
    box-shadow: 0 0 25px rgba(0,229,255,.18);
}

[data-testid="stMetricLabel"] {
    color: #8dbbd5 !important;
}

[data-testid="stMetricValue"] {
    color: #00e5ff !important;
    font-weight: 800;
}

/* Tabs */

.stTabs [data-baseweb="tab-list"] {
    background: #0b1b2d;
    border: 1px solid rgba(0,229,255,.18);
    border-radius: 12px;
    padding: 7px;
    gap: 6px;
}

.stTabs [data-baseweb="tab"] {
    background: transparent;
    border-radius: 8px;
    color: #9dbbd2;
    padding: 10px 15px;
}

.stTabs [aria-selected="true"] {
    background: linear-gradient(
        90deg,
        #087e91,
        #075e72
    ) !important;

    color: white !important;
}

/* Buttons */

.stButton > button,
.stDownloadButton > button {
    background: linear-gradient(
        100deg,
        #087f95,
        #087b70
    );

    color: white;
    border: 1px solid rgba(0,229,255,.45);
    border-radius: 10px;
    font-weight: 700;
    transition: .3s ease;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: linear-gradient(
        100deg,
        #00a9c7,
        #00a98d
    );

    color: white;
    box-shadow: 0 0 18px rgba(0,229,255,.3);
}

/* Inputs */

.stTextInput input,
.stNumberInput input,
.stTextArea textarea {
    background: #0c1c30 !important;
    color: white !important;
    border: 1px solid rgba(0,229,255,.25) !important;
    border-radius: 9px;
}

/* Select */

[data-baseweb="select"] > div {
    background: #0c1c30;
    border-color: rgba(0,229,255,.3);
}

/* Containers */

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(12,29,48,.75);
    border: 1px solid rgba(0,229,255,.16);
    border-radius: 15px;
}

/* Expander */

[data-testid="stExpander"] {
    background: #0c1c30;
    border: 1px solid rgba(0,229,255,.2);
    border-radius: 12px;
}

/* Alerts */

[data-testid="stAlert"] {
    background: #10243b;
    border-radius: 12px;
    border: 1px solid rgba(0,229,255,.25);
}

/* Hero */

.dna-banner {
    position: relative;
    overflow: hidden;
    padding: 30px;
    border-radius: 22px;

    background:
        radial-gradient(
            circle at 90% 30%,
            rgba(0,229,255,.22),
            transparent 35%
        ),
        linear-gradient(
            120deg,
            #102b43,
            #091525
        );

    border: 1px solid rgba(0,229,255,.3);

    box-shadow:
        0 0 35px rgba(0,229,255,.08),
        inset 0 0 25px rgba(0,229,255,.04);

    margin-bottom: 25px;
}

.dna-banner h1 {
    color: white !important;
    font-size: 3rem;
    letter-spacing: 2px;
}

.dna-banner p {
    color: #9cc9df;
    font-size: 1.05rem;
}

.eyebrow {
    color: #00e5ff;
    font-weight: 700;
    letter-spacing: 3px;
    font-size: .75rem;
}

.glow-text {
    color: #00e5ff;
    text-shadow: 0 0 15px #00e5ff;
}

/* Pipeline cards */

.pipeline-card {
    background: linear-gradient(
        145deg,
        #10243b,
        #091525
    );

    border: 1px solid rgba(0,229,255,.25);
    border-radius: 14px;
    padding: 18px;
    min-height: 135px;
    transition: .3s ease;
}

.pipeline-card:hover {
    transform: translateY(-5px);
    border-color: #00e5ff;
    box-shadow: 0 0 20px rgba(0,229,255,.15);
}

.pipeline-number {
    color: #00e5ff;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 2px;
}

.pipeline-title {
    color: white;
    font-weight: 700;
    margin-top: 8px;
}

.pipeline-description {
    color: #8ca8c4;
    font-size: 12px;
    margin-top: 7px;
}

/* Progress */

.stProgress > div > div > div {
    background: linear-gradient(
        90deg,
        #00bcd4,
        #00e5a8
    );
}

/* 3D DNA stage */

.hero-layout {
    display: grid;
    grid-template-columns: 1.25fr .75fr;
    align-items: center;
    gap: 20px;
}

.hero-visual {
    height: 285px;
    display: flex;
    align-items: center;
    justify-content: center;
    perspective: 900px;
    overflow: hidden;
    border-radius: 18px;

    background:
        radial-gradient(
            circle,
            rgba(0,229,255,.15),
            transparent 65%
        );
}

.dna-3d {
    position: relative;
    width: 180px;
    height: 250px;
    transform-style: preserve-3d;
    animation: dnaSpin 13s linear infinite;
}

.dna-3d .rung {
    position: absolute;
    left: 50%;
    top: 50%;
    width: 142px;
    height: 4px;
    margin-left: -71px;
    border-radius: 8px;

    background: linear-gradient(
        90deg,
        #00e5ff,
        #00d6b4
    );

    box-shadow: 0 0 12px rgba(0,229,255,.75);
    transform-style: preserve-3d;
}

.dna-3d .rung:before,
.dna-3d .rung:after {
    content: "";
    position: absolute;
    top: -6px;
    width: 16px;
    height: 16px;
    border-radius: 50%;
    background: #00e5ff;
    box-shadow: 0 0 16px #00e5ff;
}

.dna-3d .rung:before {
    left: -4px;
}

.dna-3d .rung:after {
    right: -4px;
    background: #00d6b4;
    box-shadow: 0 0 16px #00d6b4;
}

@keyframes dnaSpin {
    from {
        transform: rotateY(0deg) rotateX(-10deg);
    }

    to {
        transform: rotateY(360deg) rotateX(-10deg);
    }
}

@media (max-width: 800px) {
    .hero-layout {
        grid-template-columns: 1fr;
    }

    .hero-visual {
        height: 220px;
    }
}

@media (prefers-reduced-motion: reduce) {
    .dna-3d {
        animation: none;
    }
}

::-webkit-scrollbar {
    width: 8px;
}

::-webkit-scrollbar-track {
    background: #07101d;
}

::-webkit-scrollbar-thumb {
    background: #087e91;
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. 3D DNA HTML GENERATOR
# =========================================================

def build_3d_dna():

    rungs = []

    for i in range(15):

        y = -112 + i * 16
        angle = i * 24

        rungs.append(
            f'<span class="rung" '
            f'style="transform:translateY({y}px) '
            f'rotateY({angle}deg) '
            f'rotateZ({angle / 2}deg)"></span>'
        )

    return (
        '<div class="hero-visual">'
        '<div class="dna-3d">'
        + "".join(rungs)
        + '</div></div>'
    )


# =========================================================
# 4. DIRECTORIES
# =========================================================

for folder in [
    OUTPUT_DIR,
    FIGURES_DIR,
    REPORTS_DIR
]:
    Path(folder).mkdir(
        parents=True,
        exist_ok=True
    )


# =========================================================
# 5. HELPER FUNCTIONS
# =========================================================

def load_patient_data():

    path = DATA_DIR / "patient_records.csv"

    if not path.exists():
        return pd.DataFrame()

    return pd.read_csv(path)


def load_metrics():

    path = OUTPUT_DIR / "risk_metrics.json"

    if not path.exists():
        return None

    try:
        return json.loads(
            path.read_text(encoding="utf-8")
        )

    except Exception:
        return None


def get_attention_image():

    path = FIGURES_DIR / "attention_heatmap.png"

    if path.exists():
        return path

    return None


def make_report_markdown(patient, result):

    return f"""
# mRNA-VIP Educational Prediction Report

Generated: {datetime.now().isoformat()}

## Disclaimer

{DISCLAIMER}

## Synthetic Patient Input

| Feature | Value |
|---|---|
| Age | {patient['Age']} |
| Biomarker Level | {patient['Biomarker_Level']} |
| Pre-existing Conditions | {patient['Pre_Existing_Conditions']} |
| Candidate Dose (mcg) | {patient['Vaccine_Dose_mcg']} |
| Prior Reaction History | {patient['Prior_Reaction_History']} |

## Model Output

- Predicted class: {result['predicted_class']}
- Model risk label: {result['risk_label']}
- Class 1 probability: {result['risk_probability']:.4f}

This output is an educational machine-learning demonstration.
It is not a clinical risk assessment or dosing recommendation.
"""


# =========================================================
# 6. HERO HEADER
# =========================================================

render_html(
    f"""
    <div class="dna-banner">
        <div class="hero-layout">

            <div>
                <div class="eyebrow">
                    AI HEALTHCARE INTELLIGENCE PLATFORM
                </div>

                <h1>mRNA-VIP</h1>

                <p>
                    Clinical Safety &amp; Dosage Intelligence Platform
                </p>

                <p class="glow-text">
                    Machine Learning &nbsp; • &nbsp;
                    Deep Learning &nbsp; • &nbsp;
                    RAG &nbsp; • &nbsp;
                    Generative AI
                </p>
            </div>

            {build_3d_dna()}

        </div>
    </div>
    """,
    350
)

st.warning(DISCLAIMER)


# =========================================================
# 7. SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("## 🧬 mRNA-VIP")

    st.caption("AI Healthcare Intelligence")

    st.divider()

    st.subheader("System Controls")

    if st.button(
        "Train ML Models",
        use_container_width=True
    ):

        try:

            with st.spinner("Training models..."):

                result = run_training()

            st.success(
                f"Selected: {result['selected_model']}"
            )

        except Exception as exc:

            st.error(str(exc))

    if st.button(
        "Build RAG Index",
        use_container_width=True
    ):

        try:

            with st.spinner("Building RAG index..."):

                count = build_index()

            st.success(f"Indexed {count} chunks.")

        except Exception as exc:

            st.error(str(exc))

    st.divider()

    st.subheader("System Status")

    model_path = OUTPUT_DIR / "risk_model.joblib"
    rag_path = OUTPUT_DIR / "rag_metadata.json"

    st.write(
        "🟢 ML Model Available"
        if model_path.exists()
        else "🟠 ML Model Not Found"
    )

    st.write(
        "🟢 RAG Metadata Available"
        if rag_path.exists()
        else "🟠 RAG Index Not Found"
    )

    st.write("🟢 Dashboard Active")

    st.divider()

    st.caption("Version 1.0 | Educational Prototype")


# =========================================================
# 8. LOAD DATA
# =========================================================

df = load_patient_data()
metrics = load_metrics()


# =========================================================
# 9. NAVIGATION
# =========================================================

tabs = st.tabs([
    "Overview",
    "Patient Risk",
    "mRNA Attention",
    "Guideline Search",
    "Safety Report",
    "Analytics & Results"
])
# =========================================================
# TAB 1: OVERVIEW
# =========================================================

with tabs[0]:

    st.subheader("Platform Overview")

    total_records = len(df)

    target_classes = (
        df["Reaction_Score"].nunique()
        if not df.empty and "Reaction_Score" in df.columns
        else 0
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("AI Modules", "5")

    col2.metric(
        "Patient Records",
        f"{total_records:,}"
    )

    col3.metric(
        "Target Classes",
        str(target_classes)
    )

    col4.metric(
        "ML Status",
        "Trained" if metrics else "Available"
    )

    st.divider()

    # 3D visualization on overview page
    st.subheader("Molecular Visualization")

    render_html(
        f"""
        <div class="dna-banner">
            <div class="hero-layout">
                <div>
                    <div class="eyebrow">
                        MOLECULAR AI VISUALIZATION
                    </div>
                    <h2>RNA Intelligence Engine</h2>
                    <p>
                        Exploring nucleotide sequences and
                        attention-based deep learning.
                    </p>
                    <p class="glow-text">
                        A • C • G • U
                    </p>
                </div>
                {build_3d_dna()}
            </div>
        </div>
        """,
        320
    )

    st.divider()

    st.subheader("AI Development Pipeline")

    stages = [
        ("01", "Machine Learning", "Patient risk classification"),
        ("02", "Deep Learning", "mRNA self-attention"),
        ("03", "RAG", "Guideline retrieval"),
        ("04", "Generative AI", "Structured report generation"),
        ("05", "Analytics", "Model performance dashboard")
    ]

    columns = st.columns(5)

    for col, stage in zip(columns, stages):

        number, title, description = stage

        with col:

            render_html(
                f"""
                <div class="pipeline-card">
                    <div class="pipeline-number">
                        MODULE {number}
                    </div>
                    <div class="pipeline-title">
                        {title}
                    </div>
                    <div class="pipeline-description">
                        {description}
                    </div>
                </div>
                """,
                175
            )

    st.divider()

    if not df.empty:

        st.subheader("Dataset Analytics")

        col1, col2 = st.columns(2)

        if "Reaction_Score" in df.columns:

            with col1:

                st.markdown("**Reaction Class Distribution**")

                st.bar_chart(
                    df["Reaction_Score"]
                    .value_counts()
                    .sort_index(),
                    color="#00D6B4"
                )

        if "Age" in df.columns:

            with col2:

                st.markdown("**Age Distribution**")

                st.bar_chart(
                    df["Age"].value_counts(
                        bins=10,
                        sort=False
                    ),
                    color="#00E5FF"
                )

        st.download_button(
            "Download Patient Dataset",
            df.to_csv(index=False),
            "patient_records.csv",
            "text/csv"
        )

    else:

        st.warning("Patient dataset not found.")


# =========================================================
# TAB 2: PATIENT RISK
# =========================================================

with tabs[1]:

    st.subheader("Patient Risk Classification")

    st.caption(
        "Synthetic patient input for educational model demonstration."
    )

    model_path = OUTPUT_DIR / "risk_model.joblib"

    if not model_path.exists():

        st.warning(
            "Train the ML model using the sidebar first."
        )

    else:

        with st.form("patient_prediction_form"):

            left, right = st.columns(2)

            with left:

                age = st.number_input(
                    "Age",
                    min_value=18,
                    max_value=100,
                    value=35
                )

                biomarker = st.number_input(
                    "Biomarker Level",
                    min_value=0.0,
                    max_value=1000.0,
                    value=2.5
                )

                conditions = st.number_input(
                    "Pre-existing Conditions",
                    min_value=0,
                    max_value=10,
                    value=0
                )

            with right:

                dose = st.number_input(
                    "Candidate Dose (mcg)",
                    min_value=0.0,
                    max_value=1000.0,
                    value=50.0
                )

                history = st.selectbox(
                    "Prior Reaction History",
                    ["None", "Mild", "Moderate"]
                )

            submitted = st.form_submit_button(
                "Generate Prediction",
                type="primary",
                use_container_width=True
            )

        if submitted:

            patient = {
                "Age": age,
                "Biomarker_Level": biomarker,
                "Pre_Existing_Conditions": conditions,
                "Vaccine_Dose_mcg": dose,
                "Prior_Reaction_History": history
            }

            try:

                with st.spinner("Running ML prediction..."):

                    prediction = predict_patient(patient)

                st.session_state["prediction"] = {
                    "patient": patient,
                    "result": prediction
                }

            except Exception as exc:

                st.error(f"Prediction failed: {exc}")

        if "prediction" in st.session_state:

            saved = st.session_state["prediction"]

            patient = saved["patient"]

            prediction = saved["result"]

            st.divider()

            st.subheader("Prediction Results")

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Model Output",
                str(prediction["predicted_class"])
            )

            c2.metric(
                "Risk Label",
                str(prediction["risk_label"])
            )

            c3.metric(
                "Class 1 Probability",
                f"{prediction['risk_probability']:.2%}"
            )

            st.progress(
                float(
                    np.clip(
                        prediction["risk_probability"],
                        0,
                        1
                    )
                )
            )

            st.caption(
                "The displayed probability is a model output, "
                "not a calibrated clinical risk estimate."
            )

            report_json = json.dumps(
                {
                    "patient_input": patient,
                    "prediction": prediction,
                    "generated_at": datetime.now().isoformat(),
                    "disclaimer": DISCLAIMER
                },
                indent=2
            )

            report_md = make_report_markdown(
                patient,
                prediction
            )

            col1, col2 = st.columns(2)

            col1.download_button(
                "Download JSON Report",
                report_json,
                "patient_prediction.json",
                "application/json",
                use_container_width=True
            )

            col2.download_button(
                "Download Markdown Report",
                report_md,
                "patient_prediction.md",
                "text/markdown",
                use_container_width=True
            )
        
# =========================================================
# TAB 3: mRNA ATTENTION
# =========================================================

with tabs[2]:

    st.subheader("mRNA Self-Attention Visualization")

    st.caption(
        "Explore nucleotide sequences and their attention matrix."
    )

    # 3D DNA visualization
    render_html(
        f"""
        <div class="dna-banner">
            <div class="hero-layout">
                <div>
                    <div class="eyebrow">
                        DEEP LEARNING VISUALIZATION
                    </div>
                    <h2>RNA Sequence Explorer</h2>
                    <p>
                        Visual representation of an RNA helix
                        alongside the attention analysis.
                    </p>
                    <p class="glow-text">
                        A • C • G • U
                    </p>
                </div>
                {build_3d_dna()}
            </div>
        </div>
        """,
        320
    )

    # RNA sequence input
    sequence = st.text_input(
        "Enter RNA Sequence",
        "ACGUACGUACGGCUA"
    ).upper().strip()

    # Compute attention
    if st.button(
        "Compute Attention",
        type="primary"
    ):

        try:

            if not 5 <= len(sequence) <= 50:
                raise ValueError(
                    "Sequence length must be between 5 and 50."
                )

            if any(base not in "ACGU" for base in sequence):
                raise ValueError(
                    "Only A, C, G and U are accepted."
                )

            with st.spinner("Computing attention..."):

                weights, output = self_attention(
                    encode_sequence(sequence)
                )

            # Save attention heatmap
            plot_path = (
                FIGURES_DIR / "attention_heatmap.png"
            )

            plot_attention(
                weights,
                sequence,
                str(plot_path)
            )

            # Save results in session state
            st.session_state["attention"] = {
                "weights": weights,
                "sequence": sequence
            }

            st.success("Attention computed successfully!")

        except Exception as exc:
            st.error(str(exc))

    # Display attention results
    if "attention" in st.session_state:

        attention = st.session_state["attention"]

        weights = attention["weights"]
        sequence = attention["sequence"]

        st.divider()

        col1, col2 = st.columns(2)

        col1.metric(
            "Sequence Length",
            len(sequence)
        )

        col2.metric(
            "Attention Matrix",
            f"{weights.shape[0]} × {weights.shape[1]}"
        )

        # Display attention heatmap
        attention_image = get_attention_image()

        if attention_image:
            st.image(
                str(attention_image),
                use_container_width=True
            )

        # Unique nucleotide position labels
        position_labels = [
            f"{base}{index + 1}"
            for index, base in enumerate(sequence)
        ]

        # Create attention DataFrame
        matrix = pd.DataFrame(
            weights,
            index=position_labels,
            columns=position_labels
        )

        st.subheader("Interactive Attention Matrix")

        st.dataframe(
            matrix.style.format("{:.3f}").background_gradient(
                cmap="YlGnBu"
            ),
            use_container_width=True,
            height=400
        )

        # Attention validation
        st.metric(
            "Maximum Row Sum Error",
            f"{np.max(np.abs(weights.sum(axis=1) - 1)):.6f}"
        )

        # Download attention matrix
        st.download_button(
            "Download Attention Matrix",
            matrix.to_csv(),
            "attention_matrix.csv",
            "text/csv"
        )


# =========================================================
# TAB 4: GUIDELINE SEARCH
# =========================================================

with tabs[3]:

    st.subheader("RAG Guideline Intelligence")

    st.caption(
        "Semantic retrieval from the supplied guideline document."
    )

    question = st.text_area(
        "Ask a Guideline Question",
        "What are the storage and handling requirements?"
    )

    top_k = st.slider(
        "Number of Retrieved Passages",
        1,
        5,
        3
    )

    if st.button(
        "Search Guidelines",
        type="primary"
    ):

        try:

            with st.spinner(
                "Searching guideline knowledge base..."
            ):

                retrieval = query_guidelines(
                    question,
                    k=top_k
                )

            st.session_state["retrieval"] = retrieval

        except Exception as exc:

            st.error(str(exc))

    if "retrieval" in st.session_state:

        retrieval = st.session_state["retrieval"]

        st.divider()

        st.metric(
            "Retrieval Latency",
            f"{retrieval['latency_seconds']:.3f} seconds"
        )

        for index, result in enumerate(
            retrieval["results"],
            start=1
        ):

            with st.expander(
                f"Retrieved Passage {index}",
                expanded=(index == 1)
            ):

                st.write(result["text"])

                st.caption(
                    f"Distance: {result['distance']:.4f}"
                )

        st.download_button(
            "Download Retrieval Results",
            json.dumps(retrieval, indent=2),
            "retrieval_results.json",
            "application/json"
        )
        # =========================================================
# TAB 5: GENERATIVE AI SAFETY REPORT
# =========================================================

with tabs[4]:

    st.subheader("Generative AI Report Generator")

    st.caption(
        "Generate structured educational reports "
        "using the selected synthetic patient record."
    )

    if df.empty:

        st.error("Patient dataset is unavailable.")

    elif "Patient_ID" not in df.columns:

        st.error("Patient_ID column is unavailable.")

    else:

        patient_id = st.selectbox(
            "Select Synthetic Patient",
            df["Patient_ID"].tolist()
        )

        use_llm = st.toggle(
            "Use configured LLM provider",
            value=True
        )

        if st.button(
            "Generate Structured Report",
            type="primary"
        ):

            row = df.loc[
                df["Patient_ID"] == patient_id
            ].iloc[0].to_dict()

            row = {
                key: (
                    None if pd.isna(value) else value
                )
                for key, value in row.items()
            }

            try:

                with st.spinner(
                    "Generating structured report..."
                ):

                    report = generate_report(
                        row,
                        use_llm=use_llm
                    )

                st.session_state["generated_report"] = report

            except Exception as exc:

                st.error(str(exc))

        if "generated_report" in st.session_state:

            generated = st.session_state[
                "generated_report"
            ]

            st.divider()

            st.subheader("Generated Report")

            st.json(generated["report"])

            json_path = Path(
                generated["json_path"]
            )

            markdown_path = Path(
                generated["markdown_path"]
            )

            if json_path.exists():

                st.download_button(
                    "Download JSON Report",
                    json_path.read_bytes(),
                    json_path.name,
                    "application/json",
                    use_container_width=True
                )

            if markdown_path.exists():

                st.download_button(
                    "Download Markdown Report",
                    markdown_path.read_bytes(),
                    markdown_path.name,
                    "text/markdown",
                    use_container_width=True
                )


# =========================================================
# TAB 6: ANALYTICS AND RESULTS
# =========================================================

with tabs[5]:

    st.subheader("Machine Learning Performance Analytics")

    metrics = load_metrics()

    if metrics:

        st.markdown(
            f"### Selected Model: {metrics['selected_model']}"
        )

        models = metrics.get("models", {})

        rows = []

        for name, values in models.items():

            rows.append({
                "Model": name.replace("_", " ").title(),
                "Accuracy": values["accuracy"],
                "F1 Score": values["f1"],
                "ROC AUC": values["roc_auc"]
            })

        metric_df = pd.DataFrame(rows).set_index("Model")

        st.dataframe(
            metric_df.style.format("{:.3f}")
            .highlight_max(
                axis=0,
                color="#075e72"
            ),
            use_container_width=True
        )

        selected = metrics["selected_model"]

        selected_metrics = models[selected]

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Accuracy",
            f"{selected_metrics['accuracy']:.2%}"
        )

        col2.metric(
            "F1 Score",
            f"{selected_metrics['f1']:.3f}"
        )

        col3.metric(
            "ROC AUC",
            f"{selected_metrics['roc_auc']:.3f}"
        )

        st.divider()

        st.subheader("Interactive Model Comparison")

        selected_metric = st.selectbox(
            "Choose Performance Metric",
            ["Accuracy", "F1 Score", "ROC AUC"]
        )

        st.bar_chart(
            metric_df[selected_metric],
            color="#00D6B4"
        )

        st.subheader("All Model Metrics")

        st.bar_chart(
            metric_df[
                ["Accuracy", "F1 Score", "ROC AUC"]
            ],
            color=[
                "#00E5FF",
                "#00D6B4",
                "#3988FF"
            ]
        )

        if "confusion_matrix" in selected_metrics:

            st.subheader("Confusion Matrix")

            cm = pd.DataFrame(
                selected_metrics["confusion_matrix"],
                index=["Actual 0", "Actual 1"],
                columns=["Predicted 0", "Predicted 1"]
            )

            st.dataframe(
                cm.style.background_gradient(
                    cmap="Blues"
                ),
                use_container_width=True
            )

        if "classification_report" in selected_metrics:

            st.subheader("Classification Report")

            st.dataframe(
                pd.DataFrame(
                    selected_metrics["classification_report"]
                ).T,
                use_container_width=True
            )

        st.download_button(
            "Download Model Metrics",
            json.dumps(metrics, indent=2),
            "model_metrics.json",
            "application/json"
        )

    else:

        st.warning(
            "Model metrics not found. Train the models first."
        )

    # =====================================================
    # SAVED FIGURES
    # =====================================================

    st.divider()

    st.subheader("Project Visualizations")

    figure_files = [
        file.name
        for file in FIGURES_DIR.glob("*.png")
    ]

    if figure_files:

        selected_figure = st.selectbox(
            "Select Visualization",
            figure_files
        )

        st.image(
            str(FIGURES_DIR / selected_figure),
            use_container_width=True
        )

        st.download_button(
            "Download Selected Visualization",
            (FIGURES_DIR / selected_figure).read_bytes(),
            selected_figure,
            "image/png"
        )

    else:

        st.info("No saved visualizations found.")

    # =====================================================
    # DATASET EXPLORER
    # =====================================================

    st.divider()

    st.subheader("Interactive Patient Dataset Explorer")

    if not df.empty:

        filtered = df.copy()

        if "Age" in filtered.columns:

            min_age = int(filtered["Age"].min())

            max_age = int(filtered["Age"].max())

            age_range = st.slider(
                "Filter by Age",
                min_age,
                max_age,
                (min_age, max_age)
            )

            filtered = filtered[
                filtered["Age"].between(
                    age_range[0],
                    age_range[1]
                )
            ]

        if "Reaction_Score" in filtered.columns:

            scores = sorted(
                filtered["Reaction_Score"]
                .dropna()
                .unique()
                .tolist()
            )

            selected_scores = st.multiselect(
                "Filter Reaction Score",
                scores,
                default=scores
            )

            filtered = filtered[
                filtered["Reaction_Score"].isin(
                    selected_scores
                )
            ]

        st.caption(
            f"Displaying {len(filtered):,} records "
            f"out of {len(df):,}"
        )

        st.dataframe(
            filtered,
            use_container_width=True,
            height=350
        )

        st.download_button(
            "Download Filtered Dataset",
            filtered.to_csv(index=False),
            "filtered_patient_records.csv",
            "text/csv"
        )


# =========================================================
# 10. PROFESSIONAL FOOTER
# =========================================================

st.divider()

render_html("""
<div style="
    text-align:center;
    padding:25px;
    background:linear-gradient(145deg,#10243b,#091525);
    border:1px solid rgba(0,229,255,.25);
    border-radius:18px;
    box-shadow:0 0 25px rgba(0,229,255,.07);
">

    <div style="
        color:#00e5ff;
        font-weight:800;
        font-size:24px;
        letter-spacing:2px;
    ">
        🧬 mRNA-VIP
    </div>

    <p style="color:#8ca8c4;">
        AI-Powered Clinical Safety Intelligence
    </p>

    <p style="
        color:#00d6b4;
        font-size:13px;
        letter-spacing:1px;
    ">
        MACHINE LEARNING | DEEP LEARNING | RAG |
        GENERATIVE AI
    </p>

    <p style="color:#607d96;font-size:11px;">
        Educational Prototype Only | Not for Clinical Use
    </p>

</div>
""", 230)
