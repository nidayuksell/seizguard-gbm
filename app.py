"""
SeizGuard-GBM | Streamlit Web App v5
Page-based navigation — no tabs, instant transitions.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
import os
import io
import base64
import pathlib
import time
from groq import Groq
from PIL import Image as PILImage
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

from synthetic_generator import generate_gbm_cohort

st.set_page_config(page_title="SeizGuard-GBM", page_icon="🧠", layout="wide")

st.markdown("""
<style>
    /* ── Canvas ── */
    .stApp { background-color: #0A1628; }
    [data-testid="stSidebar"] { display: none; }

    /* ── Tighten default Streamlit block padding so navbar hugs the top ── */
    .main .block-container,
    [data-testid="stAppViewBlockContainer"],
    [data-testid="stMainBlockContainer"],
    section[data-testid="stMain"] > div {
        padding-top: 0.6rem !important;
    }

    /* ── Clinical cards ── */
    .clinical-card {
        background: #0F2040; border: 1px solid #1A3A5C;
        border-radius: 10px; padding: 20px; margin-bottom: 16px;
    }
    .risk-high     { background: linear-gradient(135deg, #1a0808, #2d0f0f); border-left: 5px solid #FF4B4B; border-radius: 10px; padding: 24px; }
    .risk-moderate { background: linear-gradient(135deg, #1a1208, #2d200f); border-left: 5px solid #FFA500; border-radius: 10px; padding: 24px; }
    .risk-low      { background: linear-gradient(135deg, #081a0d, #0f2d15); border-left: 5px solid #00CC44; border-radius: 10px; padding: 24px; }
    .metric-box    { background: #0F2040; border: 1px solid #1A3A5C; border-radius: 8px;  padding: 14px; text-align: center; }
    .landing-stat  { background: #0F2040; border: 1px solid #1A3A5C; border-radius: 12px; padding: 28px; text-align: center; }

    /* ── Step indicator ── */
    .step-indicator { display: flex; justify-content: center; gap: 8px; margin-bottom: 24px; align-items: center; }
    .step-active  { background: #00BCD4; color: white; border-radius: 20px; padding: 6px 18px; font-size: 13px; font-weight: 600; }
    .step-done    { background: #0F2040; color: #00BCD4; border: 1px solid #00BCD4; border-radius: 20px; padding: 6px 18px; font-size: 13px; font-weight: 600; }
    .step-pending { background: #0F2040; color: #2A4A6A; border: 1px solid #1A3A5C; border-radius: 20px; padding: 6px 18px; font-size: 13px; }

    hr { border-color: #1A3A5C; }
    h1, h2, h3 { color: white !important; }
    p { color: #B0C4D8; }
</style>
""", unsafe_allow_html=True)

# --- PATHS ---
_APP_DIR = pathlib.Path(__file__).resolve().parent
LOGO_PATH = _APP_DIR / "logo.png"

def _chroma_key(img: PILImage.Image) -> PILImage.Image:
    """
    Remove the solid #09182B logo background via a smooth Euclidean fall-off:
      dist < 8   → fully transparent
      dist 8–30  → gradient (anti-aliased edges preserved)
      dist > 30  → fully opaque (text / icon pixels)
    Returns a new RGBA image.
    """
    arr = np.array(img.convert("RGBA"), dtype=np.float32)
    bg  = np.array([9.0, 24.0, 43.0])
    dist = np.sqrt(np.sum((arr[:, :, :3] - bg) ** 2, axis=2))
    arr[:, :, 3] = np.clip((dist - 8.0) / 22.0 * 255.0, 0.0, 255.0)
    return PILImage.fromarray(arr.astype(np.uint8))


@st.cache_data
def _logo_b64_nav() -> str:
    """
    Navbar logo — 120 px CSS height, 300 px HiDPI source (2.5×).
    Background keyed transparent; crisp on Retina displays.
    """
    img = _chroma_key(PILImage.open(LOGO_PATH))
    h   = 300                                        # 120 px CSS @ 2.5×
    w   = round(h * img.width / img.height)
    img = img.resize((w, h), PILImage.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


@st.cache_data
def _logo_b64_hero() -> str:
    """
    Landing-page hero logo — 500 px CSS width, 1000 px HiDPI source (2×).
    Background keyed transparent; scales responsively with the viewport.
    """
    img = _chroma_key(PILImage.open(LOGO_PATH))
    w   = 1000                                       # 500 px CSS @ 2×
    h   = round(w * img.height / img.width)
    img = img.resize((w, h), PILImage.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()

# --- CONSTANTS ---
# Feature set must match synthetic_generator.generate_gbm_cohort() columns exactly.
FEATURES = [
    'age', 'cortex_proximity', 'tumor_volume_cm3',
    'multifocal', 'flair_energy', 'flair_entropy',
    'location_enc',
    'p53_overexpression',   # binary; Mistry et al. 2017
    'eor_enc',              # ordinal 0-2; Englot et al. 2012
]
FEATURE_LABELS = [
    'Age', 'Cortex Proximity', 'Tumor Volume',
    'Multifocal', 'FLAIR Energy', 'FLAIR Entropy',
    'Location', 'p53 Overexpression', 'Extent of Resection',
]

LOCATION_MAP = {'Frontal': 0, 'Temporal': 1, 'Parietal': 2, 'Occipital': 3, 'Deep': 4}
LOCATION_RISK = {
    'Frontal':  ('High Risk Zone',     '#FF4B4B'),
    'Temporal': ('High Risk Zone',     '#FF4B4B'),
    'Parietal': ('Moderate Risk Zone', '#FFA500'),
    'Occipital':('Lower Risk Zone',    '#00CC44'),
    'Deep':     ('Lower Risk Zone',    '#00CC44'),
}

# EOR ordinal encoding (matches synthetic_generator)
EOR_MAP   = {'Biopsy': 0, 'STR': 1, 'GTR': 2}
EOR_RISK  = {
    'Biopsy': ('Higher Residual Burden', '#FF4B4B'),
    'STR':    ('Partial Resection',       '#FFA500'),
    'GTR':    ('Optimal Resection',       '#00CC44'),
}

# --- GROQ ---
_groq_client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

# --- MODEL ---
@st.cache_resource
def load_model():
    df = generate_gbm_cohort(n_patients=500)
    df['location_enc'] = df['location'].map(LOCATION_MAP)
    X = df[FEATURES]
    y = df['seizure']
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    sm = SMOTE(random_state=42)
    X_bal, y_bal = sm.fit_resample(X_train, y_train)
    rf = RandomForestClassifier(n_estimators=100, max_depth=8,
                                min_samples_leaf=5, max_features='sqrt', random_state=42)
    rf.fit(X_bal, y_bal)
    return rf

def generate_clinical_report(age, location, cortex_proximity, tumor_volume,
                              multifocal, p53_overexpression, eor,
                              flair_energy, flair_entropy, risk_pct, risk_level):
    prompt = f"""You are a clinical decision support AI specialized in neuro-oncology.
Write a concise professional clinical summary for the treating neurologist.

Patient profile:
- Age: {age} years
- GBM location: {location} lobe
- Cortex proximity: {cortex_proximity} cm
- Tumour volume: {tumor_volume} cm³
- Multifocal disease: {"Yes" if multifocal else "No"}
- p53 overexpression (>40 %): {"Positive" if p53_overexpression else "Negative"}
- Extent of resection: {eor}
- Peritumoral FLAIR energy (placeholder): {flair_energy:.0f}
- Peritumoral FLAIR entropy (placeholder): {flair_entropy:.2f}

SeizGuard-GBM AI prediction: {risk_pct:.1f} % seizure risk — {risk_level}.

Provide:
1) Clinical interpretation of the risk level
2) Key modifiable and non-modifiable risk factors for this patient
3) Antiepileptic drug (AED) recommendations per SNO/EANO guidelines
4) Suggested follow-up plan and monitoring frequency

Under 300 words. Use professional medical language."""

    response = _groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.4,
        max_tokens=512,
    )
    return response.choices[0].message.content

# --- SESSION STATE ---
def reset_patient():
    st.session_state.page             = 'patient_info'
    st.session_state.location         = 'Frontal'
    st.session_state.eor              = 'STR'
    st.session_state.postop_available = False   # postop section collapsed by default
    st.session_state.flair_energy     = None
    st.session_state.flair_entropy    = None
    st.session_state.mri_analyzed     = False
    st.session_state.result           = None
    st.session_state.report           = None

defaults = {
    'page': 'landing', 'location': 'Frontal', 'eor': 'STR',
    'postop_available': False,
    'flair_energy': None, 'flair_entropy': None,
    'mri_analyzed': False, 'result': None, 'report': None,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# --- HEADER / LOGO CSS ---
# Single source of truth for all logo-related styles; injected once per page.
_LOGO_CSS = """
<style>
/* ── Navbar row: vertically centre brand + button ── */
[data-testid="stHorizontalBlock"]:has(.sz-nav-logo) {
    align-items: center;
    padding: 4px 0 0 0;
}
/* ── Navbar logo: 120 px tall, width tracks aspect ratio ── */
.sz-nav-logo {
    height: 120px;
    width: auto;
    display: block;
    image-rendering: -webkit-optimize-contrast;
    image-rendering: crisp-edges;
}
/* ── Landing hero logo: fluid width, max 500 px ── */
.sz-hero-logo {
    width: min(500px, 90%);
    height: auto;
    display: block;
    margin: 0 auto;
    image-rendering: -webkit-optimize-contrast;
    image-rendering: crisp-edges;
}
/* ── Navbar divider ── */
.sz-nav-divider {
    border: none;
    border-bottom: 1px solid #1A3A5C;
    margin: 6px 0 24px 0;
}
</style>
"""

def render_header(show_new_patient=True):
    st.markdown(_LOGO_CSS, unsafe_allow_html=True)

    col_brand, _col_gap, col_btn = st.columns([4, 4, 2])

    with col_brand:
        st.markdown(
            f'<img class="sz-nav-logo"'
            f' src="data:image/png;base64,{_logo_b64_nav()}"'
            f' alt="SeizGuard-GBM">',
            unsafe_allow_html=True,
        )

    with col_btn:
        if show_new_patient:
            if st.button("🔄 New Patient", use_container_width=True):
                reset_patient()
                st.rerun()

    st.markdown("<hr class='sz-nav-divider'>", unsafe_allow_html=True)

def render_steps(current):
    steps = ['Patient Info', 'MRI Analysis', 'Results']
    html = "<div class='step-indicator'>"
    for i, s in enumerate(steps):
        if i < current:
            html += f"<span class='step-done'>✓ {s}</span>"
            if i < len(steps)-1: html += "<span style='color:#1A3A5C;'>──</span>"
        elif i == current:
            html += f"<span class='step-active'>● {s}</span>"
            if i < len(steps)-1: html += "<span style='color:#1A3A5C;'>──</span>"
        else:
            html += f"<span class='step-pending'>{s}</span>"
            if i < len(steps)-1: html += "<span style='color:#1A3A5C;'>──</span>"
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)


# ===================== LANDING =====================
if st.session_state.page == 'landing':
    # Inject shared logo CSS (navbar pages call render_header; landing calls it here)
    st.markdown(_LOGO_CSS, unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    _, col_c, _ = st.columns([1, 2, 1])
    with col_c:
        # Hero logo: actual brand PNG, transparent bg, responsive width
        st.markdown(
            f'<div style="text-align:center; padding:28px 0 4px 0;">'
            f'<img class="sz-hero-logo"'
            f' src="data:image/png;base64,{_logo_b64_hero()}"'
            f' alt="SeizGuard-GBM">'
            f'</div>',
            unsafe_allow_html=True,
        )
        # Description — separate call avoids Streamlit's mixed-HTML sanitiser
        st.markdown(
            "<p style='text-align:center; font-size:17px; color:#7B9DC4;"
            " margin:20px 0 32px 0;'>"
            "An AI-powered two-stage clinical decision support system<br>"
            "for seizure risk prediction in Glioblastoma Multiforme patients."
            "</p>",
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""
        <div class='landing-stat'>
            <p style='font-size:48px; font-weight:800; color:#00BCD4; margin:0;'>40-70%</p>
            <p style='color:#7B9DC4; margin:8px 0 0 0; font-size:14px;'>
            of GBM patients develop seizures during the disease course</p>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div class='landing-stat'>
            <p style='font-size:48px; font-weight:800; color:#FF4B4B; margin:0;'>14-16</p>
            <p style='color:#7B9DC4; margin:8px 0 0 0; font-size:14px;'>
            months median survival - uncontrolled seizures can shorten this further</p>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown("""
        <div class='landing-stat'>
            <p style='font-size:48px; font-weight:800; color:#00CC44; margin:0;'>2-stage</p>
            <p style='color:#7B9DC4; margin:8px 0 0 0; font-size:14px;'>
            AI model - preoperative + postoperative longitudinal risk profiling</p>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br><br>", unsafe_allow_html=True)
    _, col_c2, _ = st.columns([1, 1, 1])
    with col_c2:
        if st.button("🚀 Start Patient Assessment", type="primary", use_container_width=True):
            st.session_state.page = 'patient_info'
            st.rerun()

    st.markdown("""
    <p style='text-align:center; color:#2A4A6A; font-size:12px; margin-top:24px;'>
    Proof-of-concept · Clinical validation required · SeizGuard-GBM | Team Seizora
    </p>""", unsafe_allow_html=True)


# ===================== PATIENT INFO =====================
elif st.session_state.page == 'patient_info':
    render_header()
    render_steps(0)
    st.markdown("#### 👤 Patient Clinical Information")

    # ─────────────────────────────────────────────────────────────────────
    # STAGE 1 — Preoperative variables (always required)
    # ─────────────────────────────────────────────────────────────────────
    st.markdown("""
    <div style='display:flex; align-items:center; gap:12px; margin:8px 0 14px 0;'>
        <span style='font-size:15px; font-weight:700; color:#E8F4FD;'>
            Stage 1 — Preoperative Variables
        </span>
        <span style='background:#00BCD4; color:#071428; font-size:10px;
                     font-weight:800; letter-spacing:1.5px; padding:3px 10px;
                     border-radius:20px;'>REQUIRED</span>
    </div>""", unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    # ── Left column: continuous / binary inputs ───────────────────────────
    with col1:
        st.markdown("**Patient Age**")
        age = st.number_input("Age", min_value=25, max_value=90, value=64,
                              step=1, key="age_input", label_visibility="collapsed")
        st.caption("CDC/CBTRUS 2022 — median onset 64 yrs")

        st.markdown("<br>**Multifocal Disease**", unsafe_allow_html=True)
        multifocal_label = st.radio(
            "Multifocal", ["No", "Yes"], horizontal=True,
            key="multifocal_input", label_visibility="collapsed",
        )
        st.caption("Walbert & Chasteen (2021) — prevalence ≈ 17 %")

        st.markdown("<br>**Cortex Proximity (cm)**", unsafe_allow_html=True)
        cortex_proximity = st.number_input(
            "Cortex Proximity", min_value=0.0, max_value=10.0, value=2.5, step=0.1,
            key="cortex_input", label_visibility="collapsed",
        )
        st.caption("0 = cortical; 10 = deep (Akeret et al. 2019 — OR 0.85/cm)")

        st.markdown("<br>**Tumor Volume (cm³)**", unsafe_allow_html=True)
        tumor_volume = st.number_input(
            "Tumor Volume", min_value=2.0, max_value=200.0, value=20.0, step=0.5,
            key="volume_input", label_visibility="collapsed",
        )
        st.caption("Median 20 cm³, IQR 8–43 cm³ (Lau et al. 2023)")

    # ── Right column: location selector ──────────────────────────────────
    with col2:
        st.markdown("**Tumor Location**")
        for loc in ['Frontal', 'Temporal', 'Parietal', 'Occipital', 'Deep']:
            risk_label, risk_color = LOCATION_RISK[loc]
            selected = st.session_state.location == loc
            border = "#00BCD4" if selected else "#1A3A5C"
            bg     = "#0A2A3A" if selected else "#0F2040"
            tc     = "#00BCD4" if selected else "#7B9DC4"
            st.markdown(f"""
            <div style='background:{bg}; border:2px solid {border}; border-radius:8px;
            padding:10px 16px; margin-bottom:6px;
            display:flex; justify-content:space-between; align-items:center;'>
                <span style='color:{tc}; font-weight:600;'>{loc}</span>
                <span style='color:{risk_color}; font-size:11px;'>{risk_label}</span>
            </div>""", unsafe_allow_html=True)
            if st.button(f"Select {loc}", key=f"loc_{loc}", use_container_width=True):
                st.session_state.location = loc
                st.rerun()
        st.caption("Kaya et al. (2023) — Frontal/Temporal highest seizure risk")

    st.markdown("<br>", unsafe_allow_html=True)
    st.info(
        f"📍 Location: **{st.session_state.location}** — "
        f"{LOCATION_RISK[st.session_state.location][0]}"
    )

    # ─────────────────────────────────────────────────────────────────────
    # STAGE 2 — Postoperative variables (optional)
    # ─────────────────────────────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("""
    <div style='display:flex; align-items:center; gap:12px; margin:4px 0 14px 0;'>
        <span style='font-size:15px; font-weight:700; color:#E8F4FD;'>
            Stage 2 — Postoperative Variables
        </span>
        <span style='background:#00CC44; color:#071428; font-size:10px;
                     font-weight:800; letter-spacing:1.5px; padding:3px 10px;
                     border-radius:20px;'>OPTIONAL</span>
    </div>""", unsafe_allow_html=True)

    postop_available = st.checkbox(
        "Post-operative data is available (pathology + surgical report received)",
        value=st.session_state.get('postop_available', False),
        key="postop_checkbox",
    )
    st.session_state.postop_available = postop_available

    if postop_available:
        col3, col4 = st.columns(2)

        with col3:
            st.markdown("**p53 Overexpression (>40 % immunopositivity)**")
            p53_label = st.radio(
                "p53 Overexpression", ["Negative", "Positive"], horizontal=True,
                key="p53_input", label_visibility="collapsed",
            )
            st.caption("Mistry et al. (2017) — OR ≈ 1.8 for seizure onset")

        with col4:
            st.markdown("**Extent of Resection (EOR)**")
            for eor_opt in ['GTR', 'STR', 'Biopsy']:
                eor_label, eor_color = EOR_RISK[eor_opt]
                selected = st.session_state.eor == eor_opt
                border = "#00BCD4" if selected else "#1A3A5C"
                bg     = "#0A2A3A" if selected else "#0F2040"
                tc     = "#00BCD4" if selected else "#7B9DC4"
                st.markdown(f"""
                <div style='background:{bg}; border:2px solid {border}; border-radius:8px;
                padding:10px 16px; margin-bottom:6px;
                display:flex; justify-content:space-between; align-items:center;'>
                    <span style='color:{tc}; font-weight:600;'>{eor_opt}</span>
                    <span style='color:{eor_color}; font-size:11px;'>{eor_label}</span>
                </div>""", unsafe_allow_html=True)
                if st.button(f"Select {eor_opt}", key=f"eor_{eor_opt}",
                             use_container_width=True):
                    st.session_state.eor = eor_opt
                    st.rerun()
            st.caption("Englot et al. (2012) — GTR associated with lower seizure risk")

        st.markdown("<br>", unsafe_allow_html=True)
        st.info(
            f"🔬 p53: **{p53_label}**   |   "
            f"✂️ EOR: **{st.session_state.eor}** — "
            f"{EOR_RISK[st.session_state.eor][0]}"
        )
        # Capture actual postop values
        p53_enc  = 1 if p53_label == "Positive" else 0
        eor_val  = st.session_state.eor
        eor_enc  = EOR_MAP[eor_val]
        postop_provided = True

    else:
        # Neutral defaults — model uses STR (partial resection) and p53 negative
        st.markdown("""
        <div style='background:#0D2235; border:1px solid #1A3A5C; border-radius:10px;
                    padding:16px 20px; margin-top:8px;'>
            <p style='color:#4A7FA5; font-size:11px; letter-spacing:2px;
                      margin:0 0 10px 0;'>MODEL DEFAULTS (NEUTRAL)</p>
            <div style='display:flex; gap:32px; flex-wrap:wrap;'>
                <div>
                    <p style='color:#7B9DC4; font-size:12px; margin:0 0 4px 0;'>
                        p53 Overexpression</p>
                    <p style='color:#E8F4FD; font-weight:600; margin:0;'>Negative</p>
                </div>
                <div>
                    <p style='color:#7B9DC4; font-size:12px; margin:0 0 4px 0;'>
                        Extent of Resection</p>
                    <p style='color:#E8F4FD; font-weight:600; margin:0;'>
                        STR (Partial Resection)</p>
                </div>
            </div>
            <p style='color:#4A7FA5; font-size:11px; margin:12px 0 0 0;'>
                ℹ️ Post-operative data will be applied when available. The model
                currently runs with conservative neutral defaults.
            </p>
        </div>""", unsafe_allow_html=True)
        # Neutral defaults
        p53_enc  = 0       # Negative
        eor_val  = 'STR'
        eor_enc  = EOR_MAP['STR']   # 1
        postop_provided = False

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("Next: MRI Analysis ➜", type="primary", use_container_width=True):
        st.session_state.patient_data = {
            'age':                age,
            'multifocal':         1 if multifocal_label == "Yes" else 0,
            'p53_overexpression': p53_enc,
            'cortex_proximity':   cortex_proximity,
            'tumor_volume':       tumor_volume,
            'eor':                eor_val,
            'eor_enc':            eor_enc,
            'postop_provided':    postop_provided,
        }
        st.session_state.page = 'mri_analysis'
        st.rerun()


# ===================== MRI ANALYSIS =====================
elif st.session_state.page == 'mri_analysis':
    render_header()
    render_steps(1)
    st.markdown("#### 🧲 Peritumoral FLAIR Radiomic Feature Extraction")

    st.markdown("""
    <div class='clinical-card'>
        <p style='color:#7B9DC4; font-size:13px; margin:0;'>
        Upload a peritumoral FLAIR MRI slice. SeizGuard-GBM will automatically
        extract radiomic features (energy, entropy).
        <br><br>
        <b style='color:#00BCD4;'>Note:</b> Feature extraction is simulated in this
        proof-of-concept. Full PyRadiomics integration is planned for Phase 2.
        </p>
    </div>""", unsafe_allow_html=True)

    uploaded_file = st.file_uploader("Upload MRI Slice (DICOM / PNG / JPG)",
                                     type=["png", "jpg", "jpeg", "dcm"])

    col_a, col_b = st.columns(2)
    with col_a:
        if uploaded_file:
            st.image(uploaded_file, caption="Uploaded MRI Slice", use_container_width=True)

    with col_b:
        if uploaded_file:
            if st.button("Auto-Extract FLAIR Features", type="primary"):
                with st.spinner("Analyzing peritumoral region..."):
                    progress = st.progress(0)
                    for i in range(100):
                        time.sleep(0.02)
                        progress.progress(i + 1)
                    np.random.seed(hash(uploaded_file.name) % 1000)
                    st.session_state.flair_energy  = round(np.random.uniform(800, 4500), 2)
                    st.session_state.flair_entropy = round(np.random.uniform(1.8, 5.5), 3)
                    st.session_state.mri_analyzed  = True
                st.success("Feature extraction complete!")

        if st.session_state.mri_analyzed:
            st.markdown(f"""
            <div class='clinical-card'>
                <p style='color:#4A7FA5; font-size:11px; letter-spacing:2px; margin-bottom:12px;'>EXTRACTED FEATURES</p>
                <div style='display:flex; gap:16px;'>
                    <div class='metric-box' style='flex:1;'>
                        <p style='color:#4A7FA5; font-size:11px; margin:0;'>FLAIR ENERGY</p>
                        <p style='color:#00BCD4; font-size:24px; font-weight:700; margin:4px 0;'>{st.session_state.flair_energy}</p>
                    </div>
                    <div class='metric-box' style='flex:1;'>
                        <p style='color:#4A7FA5; font-size:11px; margin:0;'>FLAIR ENTROPY</p>
                        <p style='color:#00BCD4; font-size:24px; font-weight:700; margin:4px 0;'>{st.session_state.flair_entropy}</p>
                    </div>
                </div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>**Or enter FLAIR values manually:**", unsafe_allow_html=True)
    col_m1, col_m2 = st.columns(2)
    with col_m1:
        manual_energy  = st.number_input("FLAIR Energy",  min_value=500.0,
                                         max_value=5000.0, value=2500.0, step=10.0)
    with col_m2:
        manual_entropy = st.number_input("FLAIR Entropy", min_value=1.5,
                                         max_value=6.0,   value=3.5,    step=0.1)

    if not st.session_state.mri_analyzed:
        st.session_state.flair_energy  = manual_energy
        st.session_state.flair_entropy = manual_entropy

    st.markdown("<br>", unsafe_allow_html=True)
    col_back, col_next = st.columns(2)
    with col_back:
        if st.button("Back", use_container_width=True):
            st.session_state.page = 'patient_info'
            st.rerun()
    with col_next:
        if st.button("Run Risk Assessment", type="primary", use_container_width=True):
            p = st.session_state.patient_data
            with st.spinner("Running model..."):
                model = load_model()
                patient = pd.DataFrame([{
                    'age':               p['age'],
                    'cortex_proximity':  p['cortex_proximity'],
                    'tumor_volume_cm3':  p['tumor_volume'],
                    'multifocal':        p['multifocal'],
                    'flair_energy':      st.session_state.flair_energy,
                    'flair_entropy':     st.session_state.flair_entropy,
                    'location_enc':      LOCATION_MAP[st.session_state.location],
                    'p53_overexpression': p['p53_overexpression'],
                    'eor_enc':           p['eor_enc'],
                }])
                risk_prob = model.predict_proba(patient)[0][1]
                st.session_state.result = {
                    'risk_prob':          risk_prob,
                    'patient':            patient,
                    **p,
                    'location':           st.session_state.location,
                    'flair_energy':       st.session_state.flair_energy,
                    'flair_entropy':      st.session_state.flair_entropy,
                }
                st.session_state.report = None
            st.session_state.page = 'results'
            st.rerun()


# ===================== RESULTS =====================
elif st.session_state.page == 'results':
    render_header()
    render_steps(2)

    r = st.session_state.result
    risk_prob = r['risk_prob']
    risk_pct  = risk_prob * 100

    if risk_prob >= 0.60:
        risk_level = "HIGH RISK"
        risk_class = "risk-high"
        risk_color = "#FF4B4B"
        risk_emoji = "🔴"
        recommendation = "Prophylactic antiepileptic therapy evaluation is recommended."
    elif risk_prob >= 0.35:
        risk_level = "MODERATE RISK"
        risk_class = "risk-moderate"
        risk_color = "#FFA500"
        risk_emoji = "🟡"
        recommendation = "Close neurological follow-up is recommended."
    else:
        risk_level = "LOW RISK"
        risk_class = "risk-low"
        risk_color = "#00CC44"
        risk_emoji = "🟢"
        recommendation = "Standard follow-up protocol may be applied."

    col_r1, col_r2 = st.columns([1, 1])

    with col_r1:
        st.markdown(f"""
        <div class='{risk_class}'>
            <p style='color:{risk_color}; font-size:13px; font-weight:700;
            letter-spacing:2px; margin:0;'>{risk_emoji} {risk_level}</p>
            <p style='color:white; font-size:56px; font-weight:800; margin:8px 0;'>{risk_pct:.1f}%</p>
            <p style='color:#B0C4D8; margin:0; font-size:14px;'>Seizure development probability</p>
        </div><br>""", unsafe_allow_html=True)

        st.markdown(f"""
        <div class='clinical-card'>
            <p style='color:#4A7FA5; font-size:11px; letter-spacing:2px; margin-bottom:8px;'>PATIENT SUMMARY</p>
            <table style='width:100%; color:#B0C4D8; font-size:13px;'>
                <tr><td style='padding:4px 0; color:#4A7FA5;'>Age</td>
                    <td>{r['age']} years</td></tr>
                <tr><td style='padding:4px 0; color:#4A7FA5;'>Location</td>
                    <td>{r['location']}</td></tr>
                <tr><td style='padding:4px 0; color:#4A7FA5;'>Cortex Proximity</td>
                    <td>{r['cortex_proximity']} cm</td></tr>
                <tr><td style='padding:4px 0; color:#4A7FA5;'>Tumor Volume</td>
                    <td>{r['tumor_volume']} cm³</td></tr>
                <tr><td style='padding:4px 0; color:#4A7FA5;'>Multifocal</td>
                    <td>{"Yes" if r['multifocal'] else "No"}</td></tr>
                <tr><td style='padding:4px 0; color:#4A7FA5;'>p53 Overexpression</td>
                    <td>{"Positive" if r['p53_overexpression'] else "Negative"}
                    {"" if r.get("postop_provided") else
                     " <span style='color:#4A7FA5; font-size:10px;'>(default)</span>"
                    }</td></tr>
                <tr><td style='padding:4px 0; color:#4A7FA5;'>Extent of Resection</td>
                    <td>{r['eor']}
                    {"" if r.get("postop_provided") else
                     " <span style='color:#4A7FA5; font-size:10px;'>(default)</span>"
                    }</td></tr>
                <tr><td style='padding:4px 0; color:#4A7FA5;'>FLAIR Energy †</td>
                    <td>{r['flair_energy']:.0f}</td></tr>
                <tr><td style='padding:4px 0; color:#4A7FA5;'>FLAIR Entropy †</td>
                    <td>{r['flair_entropy']:.2f}</td></tr>
            </table>
            <p style='color:#2A4A6A; font-size:10px; margin:10px 0 0 0;'>
            † FLAIR radiomic features are synthetic placeholders. Phase 2 will
            replace these with PyRadiomics values from BraTS-TCGA-GBM.</p>
        </div>""", unsafe_allow_html=True)

        st.info(f"Recommendation: {recommendation}")
        st.caption("Clinical decision support only. Final decision rests with the clinician.")

    with col_r2:
        st.markdown("**🔬 Risk Factor Analysis (SHAP)**")
        try:
            model       = load_model()
            explainer   = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(r['patient'])

            if isinstance(shap_values, list):
                sv = shap_values[1][0]
            elif shap_values.ndim == 3:
                sv = shap_values[0, :, 1]
            else:
                sv = shap_values[0]

            fig, ax = plt.subplots(figsize=(7, 4))
            fig.patch.set_facecolor('#0F2040')
            ax.set_facecolor('#0F2040')
            colors = ['#FF4B4B' if v > 0 else '#00BCD4' for v in sv]
            ax.barh(FEATURE_LABELS, sv, color=colors)
            ax.axvline(x=0, color='#4A7FA5', linewidth=0.8)
            ax.set_xlabel('SHAP Value', color='#7B9DC4')
            ax.tick_params(colors='#7B9DC4')
            for spine in ['top', 'right']:
                ax.spines[spine].set_visible(False)
            ax.spines['bottom'].set_color('#1A3A5C')
            ax.spines['left'].set_color('#1A3A5C')
            plt.tight_layout()
            st.pyplot(fig, clear_figure=True)
            plt.close()
        except Exception as e:
            st.error(f"SHAP error: {e}")

        st.markdown("**🤖 AI Clinical Report**")
        if st.session_state.get('report') is None:
            with st.spinner("Generating clinical report..."):
                try:
                    report = generate_clinical_report(
                        r['age'], r['location'], r['cortex_proximity'],
                        r['tumor_volume'], r['multifocal'],
                        r['p53_overexpression'], r['eor'],
                        r['flair_energy'], r['flair_entropy'],
                        risk_pct, risk_level,
                    )
                    st.session_state.report = report
                except Exception as e:
                    st.error(f"Report generation failed: {e}")

        if st.session_state.get('report'):
            st.markdown(f"""
            <div class='clinical-card' style='line-height:1.7; font-size:13px; color:#B0C4D8;'>
            {st.session_state.report}
            </div>""", unsafe_allow_html=True)

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("""
    <p style='text-align:center; color:#2A4A6A; font-size:12px;'>
    SeizGuard-GBM | Team Seizora | Proof-of-concept - Clinical validation required.
    </p>""", unsafe_allow_html=True)