import streamlit as st
import time
import numpy as np
import io

from pathlib import Path
from PIL import Image

from streamlit_drawable_canvas import st_canvas
import streamlit.elements.image as st_image
from streamlit.elements.lib.image_utils import image_to_url as streamlit_image_to_url
from streamlit.elements.lib.layout_utils import create_layout_config

from utils import (
    load_img2img_pipeline,
    load_inpaint_pipeline,
    load_base_pipeline,
    load_lora_img2img_pipeline,
    load_lora_inpaint_pipeline,
    load_lora_pipeline,
    generate_image,
)

if not hasattr(st_image, "image_to_url"):
    def _canvas_image_to_url(image, width, clamp, channels, output_format, image_id):
        layout_config = create_layout_config(width=width)
        image_url = streamlit_image_to_url(
            image, layout_config, clamp, channels, output_format, image_id
        )
        if image_url and not image_url.startswith(("/", "http://", "https://", "data:")):
            image_url = f"/{image_url}"
        return image_url
    st_image.image_to_url = _canvas_image_to_url


# ──────────────────────────────────────────────
# PAGE CONFIG  — favicon points to the .ico file
# ──────────────────────────────────────────────

FAVICON = Path(__file__).resolve().parents[1] / "favicon.ico"

st.set_page_config(
    page_title="Lumina · AI Image Studio",
    page_icon=str(FAVICON) if FAVICON.exists() else "✦",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ──────────────────────────────────────────────
# SESSION STATE — quick-prompt injection
# ──────────────────────────────────────────────

if "prompt_value" not in st.session_state:
    st.session_state.prompt_value = ""

if "prompt_textarea" not in st.session_state:
    st.session_state.prompt_textarea = st.session_state.prompt_value


def set_prompt(text: str):
    st.session_state.prompt_value = text
    st.session_state.prompt_textarea = text


# ──────────────────────────────────────────────
# CSS  — theme-aware (works in both dark & light)
# ──────────────────────────────────────────────

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;500;600;700;800&family=DM+Sans:ital,opsz,wght@0,9..40,300;0,9..40,400;0,9..40,500;1,9..40,300&display=swap');

*, *::before, *::after { box-sizing: border-box; }

/* ── Typography ── */
html, body, [data-testid="stApp"],
[data-testid="stAppViewContainer"] {
    font-family: 'DM Sans', sans-serif !important;
}

/* ── Only hide the decorative stripe & bottom status bar.
       Toolbar (Deploy / ⋮) and header are left alone. ── */
footer                          { display: none !important; }
[data-testid="stDecoration"]    { display: none !important; }
[data-testid="stStatusWidget"]  { display: none !important; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: rgba(124,106,247,0.3); border-radius: 2px; }

/* ── Sidebar toggle always visible ── */
[data-testid="stSidebarCollapseButton"],
button[data-testid="collapsedControl"] {
    display:      flex       !important;
    visibility:   visible   !important;
    opacity:      1         !important;
}

/* ── Main content padding reset ── */
.main .block-container {
    padding: 0 !important;
    max-width: 100% !important;
}

/* ── PAGE HEADER — adapts to theme via CSS vars ── */
.page-header {
    border-bottom: 1px solid var(--border-color, rgba(124,106,247,0.15));
    padding: 26px 48px 22px;
    position: relative;
    overflow: hidden;
}
.page-header::before {
    content: '';
    position: absolute;
    top: -60px; right: -60px;
    width: 300px; height: 300px;
    background: radial-gradient(circle, rgba(124,106,247,0.07) 0%, transparent 70%);
    pointer-events: none;
}
.page-title {
    font-family: 'Syne', sans-serif;
    font-size: 26px;
    font-weight: 800;
    letter-spacing: -1px;
    margin: 0 0 4px 0;
    line-height: 1;
}
.page-title .dot { color: #63d2c7; }
.page-subtitle {
    font-size: 12px;
    opacity: 0.45;
    margin: 0;
    font-weight: 300;
}

/* ── Mode badge ── */
.mode-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 12px;
    border-radius: 100px;
    font-size: 11px;
    font-weight: 500;
    letter-spacing: 0.5px;
    text-transform: uppercase;
    margin-top: 12px;
}
.mode-badge.text2img { background:rgba(124,106,247,0.12); color:#9d8ff9; border:1px solid rgba(124,106,247,0.25); }
.mode-badge.img2img  { background:rgba(99,210,199,0.12);  color:#2bb5a8; border:1px solid rgba(99,210,199,0.25);  }
.mode-badge.inpaint  { background:rgba(247,167,106,0.12); color:#d4813a; border:1px solid rgba(247,167,106,0.25); }
.mode-badge .bdot { width:5px; height:5px; border-radius:50%; }
.mode-badge.text2img .bdot { background:#7c6af7; }
.mode-badge.img2img  .bdot { background:#63d2c7; }
.mode-badge.inpaint  .bdot { background:#f7a76a; }

/* ── Panel title ── */
.panel-title {
    font-family: 'Syne', sans-serif;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1px;
    text-transform: uppercase;
    opacity: 0.5;
    margin: 0 0 14px 0;
    display: flex;
    align-items: center;
    gap: 8px;
}
.panel-title::before {
    content: '';
    display: inline-block;
    width: 3px; height: 14px;
    border-radius: 2px;
    background: #7c6af7;
    opacity: 1;
}

/* ── Sidebar brand ── */
.sidebar-brand {
    padding: 22px 20px 16px;
    border-bottom: 1px solid rgba(124,106,247,0.12);
    margin-bottom: 4px;
}
.sidebar-brand h1 {
    font-family: 'Syne', sans-serif !important;
    font-size: 20px !important;
    font-weight: 800 !important;
    letter-spacing: -0.5px;
    margin: 0 !important;
    line-height: 1 !important;
}
.sidebar-brand .accent { color: #7c6af7; }
.sidebar-brand p {
    font-size: 10px;
    opacity: 0.35;
    margin: 5px 0 0 !important;
    letter-spacing: 0.5px;
    text-transform: uppercase;
}

/* Section labels */
.sidebar-section-label {
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    opacity: 0.35;
    padding: 14px 20px 5px;
}

/* Control descriptions */
.ctrl-desc {
    font-size: 11px;
    line-height: 1.55;
    opacity: 0.5;
    padding: 3px 8px 8px;
    border-left: 2px solid rgba(124,106,247,0.25);
    margin: 0 20px 6px;
}
.ctrl-desc strong { opacity: 1; color: #9d8ff9; }

/* ── Buttons ── */

/* Primary action buttons */
.stButton > button {
    background: linear-gradient(135deg, #7c6af7 0%, #6355e0 100%) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 12px 28px !important;
    font-family: 'Syne', sans-serif !important;
    font-size: 13px !important;
    font-weight: 700 !important;
    letter-spacing: 0.8px !important;
    text-transform: uppercase !important;
    cursor: pointer !important;
    transition: all 0.22s ease !important;
    width: 100% !important;
}
.stButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 8px 28px rgba(124,106,247,0.35) !important;
}
.stButton > button:active { transform: translateY(0) !important; }

/* Quick-prompt ghost buttons — scoped with wrapper class */
.quick-btn .stButton > button {
    background: transparent !important;
    color: #7c6af7 !important;
    border: 1px solid rgba(124,106,247,0.3) !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 12px !important;
    font-weight: 400 !important;
    letter-spacing: 0 !important;
    text-transform: none !important;
    border-radius: 8px !important;
    padding: 8px 12px !important;
    box-shadow: none !important;
    transition: all 0.18s ease !important;
}
.quick-btn .stButton > button:hover {
    background: rgba(124,106,247,0.08) !important;
    border-color: #7c6af7 !important;
    transform: none !important;
    box-shadow: none !important;
}

/* Download button */
.stDownloadButton > button {
    background: transparent !important;
    color: #7c6af7 !important;
    border: 1px solid rgba(124,106,247,0.3) !important;
    border-radius: 8px !important;
    padding: 8px 20px !important;
    font-size: 12px !important;
    font-weight: 500 !important;
    letter-spacing: 0.5px !important;
    text-transform: uppercase !important;
    width: auto !important;
    transition: all 0.2s ease !important;
}
.stDownloadButton > button:hover {
    background: rgba(124,106,247,0.08) !important;
    border-color: #7c6af7 !important;
    transform: none !important;
    box-shadow: none !important;
}

/* ── File uploader ── */
[data-testid="stFileUploader"] {
    border: 1.5px dashed rgba(124,106,247,0.25) !important;
    border-radius: 12px !important;
    padding: 14px !important;
    transition: border-color 0.2s ease !important;
}
[data-testid="stFileUploader"]:hover {
    border-color: #7c6af7 !important;
}
[data-testid="stFileUploader"] > label,
[data-testid="stFileUploader"] [data-testid="stWidgetLabel"] {
    font-size: 12px !important;
    font-weight: 500 !important;
    text-transform: uppercase !important;
    opacity: 0.55 !important;
}
[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"] {
    background: transparent !important;
    border: none !important;
}

/* ── Slider accent ── */
[data-testid="stSlider"] > label,
[data-testid="stSlider"] [data-testid="stWidgetLabel"] {
    font-size: 12px !important;
    font-weight: 500 !important;
    opacity: 0.6 !important;
}
[data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"] {
    background: #7c6af7 !important;
    border: 2px solid #9d8ff9 !important;
}

/* ── Text area ── */
[data-testid="stTextArea"] textarea {
    border: 1px solid rgba(124,106,247,0.2) !important;
    border-radius: 10px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 14px !important;
    resize: vertical !important;
    transition: border-color 0.2s ease !important;
    line-height: 1.6 !important;
    padding: 12px 16px !important;
}
[data-testid="stTextArea"] textarea:focus {
    border-color: #7c6af7 !important;
    box-shadow: 0 0 0 3px rgba(124,106,247,0.1) !important;
}
[data-testid="stTextArea"] > label,
[data-testid="stTextArea"] [data-testid="stWidgetLabel"] {
    font-size: 12px !important;
    font-weight: 500 !important;
    opacity: 0.55 !important;
    letter-spacing: 0.3px !important;
    text-transform: uppercase !important;
}

/* ── Expander ── */
[data-testid="stExpander"] {
    border: 1px solid rgba(124,106,247,0.12) !important;
    border-radius: 10px !important;
    margin: 4px 0 !important;
}
[data-testid="stExpander"] summary {
    font-size: 12px !important;
    font-weight: 500 !important;
    letter-spacing: 0.5px !important;
    text-transform: uppercase !important;
    opacity: 0.6 !important;
}

/* ── Checkbox ── */
[data-testid="stCheckbox"] { padding: 4px 0 !important; }
[data-testid="stCheckbox"] label,
[data-testid="stCheckbox"] [data-testid="stWidgetLabel"] p {
    font-size: 13px !important;
    opacity: 0.75 !important;
}

/* ── Info tags ── */
.info-tag {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 3px 10px;
    border-radius: 100px;
    font-size: 10px;
    font-weight: 500;
    letter-spacing: 0.5px;
    text-transform: uppercase;
}
.info-tag.lora { background:rgba(124,106,247,0.12); color:#7c6af7; border:1px solid rgba(124,106,247,0.2); }
.info-tag.base { background:rgba(99,210,199,0.1);   color:#2bb5a8; border:1px solid rgba(99,210,199,0.2); }

/* ── Metrics ── */
.metrics-row { display:flex; gap:10px; flex-wrap:wrap; margin-top:10px; }
.metric-chip {
    padding: 4px 10px;
    border: 1px solid rgba(124,106,247,0.15);
    border-radius: 6px;
    font-size: 11px;
    opacity: 0.7;
}
.metric-chip span { color: #9d8ff9; font-weight: 600; opacity: 1; }

/* ── Divider ── */
.divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(124,106,247,0.15) 30%,
                rgba(124,106,247,0.15) 70%, transparent);
    margin: 12px 0;
}

/* ── Tip / instruction boxes ── */
.tip-box {
    background: rgba(124,106,247,0.05);
    border: 1px solid rgba(124,106,247,0.12);
    border-radius: 10px;
    padding: 12px 16px;
    font-size: 12px;
    opacity: 0.8;
    margin-top: 10px;
    line-height: 1.6;
}
.tip-box strong { color: #9d8ff9; opacity: 1; }

.canvas-instruction {
    background: rgba(247,167,106,0.07);
    border: 1px solid rgba(247,167,106,0.18);
    border-radius: 10px;
    padding: 12px 16px;
    font-size: 13px;
    color: #d4813a;
    margin-bottom: 10px;
}

/* ── Column labels ── */
.col-label       { font-size:10px; opacity:0.45; letter-spacing:1px; text-transform:uppercase; margin-bottom:6px; }
.col-label.teal  { color: #2bb5a8; opacity: 0.8; }
.col-label.amber { color: #d4813a; opacity: 0.8; }

/* ── Result header ── */
.result-card-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0 0 10px 0;
    margin-bottom: 8px;
    border-bottom: 1px solid rgba(124,106,247,0.12);
}
.result-card-label  { font-size:11px; font-weight:600; letter-spacing:1px; text-transform:uppercase; opacity:0.45; }
.result-card-status { font-size:11px; color:#2bb5a8; display:flex; align-items:center; gap:5px; }
.status-dot { width:5px; height:5px; border-radius:50%; background:#63d2c7; animation:blink 2s ease-in-out infinite; }

/* ── Animations ── */
@keyframes float {
    0%,100% { transform: translateY(0); }
    50%      { transform: translateY(-8px); }
}
@keyframes pulse-ring {
    0%   { transform: scale(0.8); opacity: 1; }
    100% { transform: scale(2.2); opacity: 0; }
}
@keyframes bar-bounce {
    0%,100% { height: 8px;  opacity: 0.4; }
    50%      { height: 36px; opacity: 1;   }
}
@keyframes blink {
    0%,100% { opacity: 1; }
    50%      { opacity: 0.3; }
}
@keyframes shimmer {
    0%   { background-position: -200% center; }
    100% { background-position:  200% center; }
}

/* Generation animation */
.gen-animation-wrap {
    border: 1px solid rgba(124,106,247,0.15);
    border-radius: 16px;
    padding: 48px 32px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 22px;
    min-height: 340px;
}
.gen-orb {
    width: 80px; height: 80px;
    border-radius: 50%;
    background: radial-gradient(circle at 30% 30%, #9d8ff9, #7c6af7, #5445c7);
    animation: float 2.5s ease-in-out infinite;
    box-shadow: 0 0 40px rgba(124,106,247,0.4), 0 0 80px rgba(124,106,247,0.15);
    position: relative;
}
.gen-orb::before {
    content:''; position:absolute; inset:-8px; border-radius:50%;
    border:1px solid rgba(124,106,247,0.3);
    animation: pulse-ring 2s ease-out infinite;
}
.gen-orb::after {
    content:''; position:absolute; inset:-16px; border-radius:50%;
    border:1px solid rgba(124,106,247,0.15);
    animation: pulse-ring 2s ease-out infinite 0.5s;
}
.gen-bars { display:flex; gap:5px; align-items:flex-end; height:36px; }
.gen-bar  { width:4px; border-radius:2px; background:#7c6af7;
             animation: bar-bounce 1.2s ease-in-out infinite; }
.gen-bar:nth-child(1){animation-delay:0s}
.gen-bar:nth-child(2){animation-delay:.15s}
.gen-bar:nth-child(3){animation-delay:.3s}
.gen-bar:nth-child(4){animation-delay:.45s}
.gen-bar:nth-child(5){animation-delay:.6s}
.gen-label    { font-family:'Syne',sans-serif; font-size:15px; font-weight:700; }
.gen-sublabel { font-size:12px; opacity:0.5; }

/* Empty state */
.empty-state {
    border: 1px dashed rgba(124,106,247,0.18);
    border-radius: 16px;
    padding: 80px 32px;
    text-align: center;
    min-height: 340px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 12px;
    opacity: 0.55;
}
.empty-state .es-icon  { font-size:32px; }
.empty-state .es-title { font-family:'Syne',sans-serif; font-size:14px; font-weight:600; }
.empty-state .es-sub   { font-size:12px; }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────

def image_to_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def gen_anim(label: str, sublabel: str) -> str:
    return f"""
    <div class="gen-animation-wrap">
        <div class="gen-orb"></div>
        <div class="gen-bars">
            <div class="gen-bar"></div><div class="gen-bar"></div>
            <div class="gen-bar"></div><div class="gen-bar"></div>
            <div class="gen-bar"></div>
        </div>
        <div class="gen-label">{label}</div>
        <div class="gen-sublabel">{sublabel}</div>
    </div>
    """


def show_result(img: Image.Image, header: str, fname: str, key: str):
    st.markdown(f"""
    <div class="result-card-header">
        <span class="result-card-label">{header}</span>
        <span class="result-card-status">
            <span class="status-dot"></span>Complete
        </span>
    </div>
    """, unsafe_allow_html=True)
    st.image(img, use_container_width=True)
    st.download_button(
        "↓  Download Image",
        data=image_to_bytes(img),
        file_name=fname,
        mime="image/png",
        key=key,
    )


# ──────────────────────────────────────────────
# SIDEBAR
# ──────────────────────────────────────────────

with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
        <h1>Lumina<span class="accent">.</span></h1>
        <p>AI Image Studio</p>
    </div>
    """, unsafe_allow_html=True)

    # ── MODE ──────────────────────────────────
    st.markdown('<div class="sidebar-section-label">Generation Mode</div>',
                unsafe_allow_html=True)

    mode = st.radio("Mode",
                    ["Text to Image", "Image Editing", "Inpainting"],
                    label_visibility="collapsed")

    mode_desc = {
        "Text to Image": (
            "Type a description and the model generates a brand-new image from scratch. "
            "The more detailed your prompt, the better the result."
        ),
        "Image Editing": (
            "Upload a photo and describe the change you want — the model rewrites parts "
            "of the image while keeping the overall structure intact."
        ),
        "Inpainting": (
            "Upload a photo, paint a white mask over the area you want to change, "
            "then describe what should appear there. "
            "Only the painted region is modified — everything else stays the same."
        ),
    }
    st.markdown(f'<div class="ctrl-desc">{mode_desc[mode]}</div>', unsafe_allow_html=True)

    # ── MODEL ─────────────────────────────────
    st.markdown('<div class="sidebar-section-label">Model</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="ctrl-desc">'
        'The <strong>base model</strong> is Stable Diffusion v1.5 — a general-purpose '
        'image generator. The <strong>LoRA</strong> option layers fine-tuned weights '
        'trained on Flickr8k (natural outdoor photography). '
        'Currently only 5 epochs of training — results may look washed-out, '
        'so leave this off unless you want to experiment.</div>',
        unsafe_allow_html=True,
    )
    use_lora = st.checkbox("Use Flickr8k LoRA", value=False)

    # ── ADVANCED CONTROLS ─────────────────────
    st.markdown('<div class="sidebar-section-label">Advanced Controls</div>',
                unsafe_allow_html=True)

    with st.expander("Show / Hide Controls"):

        st.markdown(
            '<div class="ctrl-desc" style="margin-top:6px;">'
            '<strong>Inference Steps</strong> — '
            'How many denoising passes the model makes. More steps = finer detail but slower. '
            '20–30 is the sweet spot; 50 is near the quality ceiling.</div>',
            unsafe_allow_html=True,
        )
        steps = st.slider("Inference Steps", 10, 50, 30, label_visibility="collapsed")

        st.markdown(
            '<div class="ctrl-desc">'
            '<strong>Guidance Scale</strong> — '
            'How strictly the model follows your prompt. '
            '1–4 = creative but vague. 10–15 = tight but may look over-saturated. '
            '<strong>6–8 is the best range</strong> for most prompts.</div>',
            unsafe_allow_html=True,
        )
        guidance_scale = st.slider("Guidance Scale", 1.0, 15.0, 7.5, 0.5,
                                   label_visibility="collapsed")

        st.markdown(
            '<div class="ctrl-desc">'
            '<strong>Negative Prompt</strong> — '
            'Tell the model what to avoid. '
            '"blurry, distorted, watermark" are common choices. '
            'The more specific, the more reliably the model avoids those qualities.</div>',
            unsafe_allow_html=True,
        )
        negative_prompt = st.text_area(
            "Negative Prompt",
            value="blurry, distorted, low quality, watermark, text, ugly, deformed",
            label_visibility="collapsed",
            height=80,
        )

    # Seed is fixed — not shown to user
    seed = 42

    tag_class = "lora" if use_lora else "base"
    tag_text  = "LoRA Active" if use_lora else "Base Model"
    st.markdown(f"""
    <div style="padding:8px 0 4px;">
        <div class="info-tag {tag_class}">{tag_text}</div>
    </div>
    """, unsafe_allow_html=True)


# ──────────────────────────────────────────────
# LOAD PIPELINE
# ──────────────────────────────────────────────

@st.cache_resource
def get_pipeline(mode, use_lora):
    if mode == "Image Editing":
        return load_lora_img2img_pipeline() if use_lora else load_img2img_pipeline()
    if mode == "Inpainting":
        return load_lora_inpaint_pipeline() if use_lora else load_inpaint_pipeline()
    return load_lora_pipeline() if use_lora else load_base_pipeline()


# Page header
badge_cfg = {
    "Text to Image": ("text2img", "✦", "Text to Image"),
    "Image Editing": ("img2img",  "◈", "Image Editing"),
    "Inpainting":    ("inpaint",  "◎", "Inpainting"),
}
badge_class, badge_icon, badge_text = badge_cfg[mode]

st.markdown(f"""
<div class="page-header">
    <div class="page-title">Lumina<span class="dot">.</span></div>
    <div class="page-subtitle">Stable Diffusion · LoRA Fine-tuning · Real-time Generation</div>
    <div class="mode-badge {badge_class}">
        <span class="bdot"></span>{badge_icon}&nbsp; {badge_text}
    </div>
</div>
""", unsafe_allow_html=True)

# Pipeline loading indicator
pipeline_ph = st.empty()
pipeline_ph.markdown("""
<div style="display:flex;flex-direction:column;align-items:center;justify-content:center;
            padding:56px 40px;gap:16px;">
    <div style="font-family:'Syne',sans-serif;font-size:17px;font-weight:700;">
        Loading Model
    </div>
    <div style="font-size:12px;opacity:0.45;">Initializing diffusion pipeline…</div>
    <div style="width:120px;height:2px;
                background:linear-gradient(90deg,#7c6af7,#63d2c7,#7c6af7);
                background-size:200% 100%;
                border-radius:1px;
                animation:shimmer 1.5s linear infinite;"></div>
</div>
""", unsafe_allow_html=True)

pipe = get_pipeline(mode, use_lora)
pipeline_ph.empty()


# ──────────────────────────────────────────────
# TEXT TO IMAGE
# ──────────────────────────────────────────────

QUICK_PROMPTS = [
    "A child playing near a lake, golden hour",
    "A dog running in a grassy field",
    "Two people cycling through a city street",
    "Mountain landscape at sunset, moody",
]

if mode == "Text to Image":

    col_in, col_out = st.columns([1, 1], gap="large")

    with col_in:
        st.markdown(
            '<div style="padding:24px 28px 0;"><div class="panel-title">Prompt</div></div>',
            unsafe_allow_html=True)
        st.markdown('<div style="padding:0 28px;">', unsafe_allow_html=True)

        st.markdown("""
        <div class="ctrl-desc" style="margin:0 0 10px 0;">
            Describe your image in plain language. Include details like
            <em>subject, setting, lighting, style</em> and camera feel
            (e.g. <em>"cinematic lighting, shallow depth of field"</em>)
            for richer, more accurate results.
        </div>
        """, unsafe_allow_html=True)

        # Text area — value driven by session state so quick prompts fill it
        prompt = st.text_area(
            "Prompt",
            placeholder=(
                "e.g. A golden retriever running through a sunlit meadow, "
                "cinematic lighting, shallow depth of field, 35mm film look"
            ),
            height=130,
            label_visibility="collapsed",
            key="prompt_textarea",
        )

        # Quick examples
        st.markdown("""
        <div style="margin:10px 0 6px;font-size:10px;opacity:0.4;
                    letter-spacing:1px;text-transform:uppercase;">
            Quick examples — click to fill prompt
        </div>
        """, unsafe_allow_html=True)

        qp_cols = st.columns(2)
        for i, qp in enumerate(QUICK_PROMPTS):
            label = (qp[:32] + "…") if len(qp) > 32 else qp
            with qp_cols[i % 2]:
                st.markdown('<div class="quick-btn">', unsafe_allow_html=True)
                if st.button(label, key=f"qp_{i}", use_container_width=True,
                             on_click=set_prompt, args=(qp,)):
                    pass   # on_click handles everything
                st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
        gen_btn = st.button("Generate Image", key="gen_t2i", use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with col_out:
        st.markdown(
            '<div style="padding:24px 28px 0;"><div class="panel-title">Output</div></div>',
            unsafe_allow_html=True)
        st.markdown('<div style="padding:0 28px;">', unsafe_allow_html=True)

        out_ph = st.empty()

        # Use whichever is non-empty: typed text or quick-prompt injected value
        active_prompt = st.session_state.prompt_textarea

        if gen_btn:
            if not active_prompt.strip():
                st.warning("Please enter a prompt before generating.")
            else:
                with out_ph.container():
                    anim = st.empty()
                    anim.markdown(
                        gen_anim("Generating", "Diffusing pixels through the latent space…"),
                        unsafe_allow_html=True,
                    )
                    image = generate_image(
                        pipe=pipe,
                        prompt=active_prompt,
                        negative_prompt=negative_prompt,
                        steps=steps,
                        guidance_scale=guidance_scale,
                        seed=seed,
                    )
                    anim.empty()

                show_result(image, "Generated Image", "lumina_output.png",
                            f"dl_t2i_{int(time.time())}")
                st.markdown(f"""
                <div class="metrics-row" style="padding-bottom:14px;">
                    <div class="metric-chip">Steps <span>{steps}</span></div>
                    <div class="metric-chip">CFG <span>{guidance_scale}</span></div>
                    <div class="metric-chip">Seed <span>{seed}</span></div>
                </div>
                """, unsafe_allow_html=True)
        else:
            out_ph.markdown("""
            <div class="empty-state">
                <div class="es-icon">◎</div>
                <div class="es-title">Your image will appear here</div>
                <div class="es-sub">Enter a prompt and click Generate</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)


# ──────────────────────────────────────────────
# IMAGE EDITING
# ──────────────────────────────────────────────

elif mode == "Image Editing":

    col_in, col_out = st.columns([1, 1], gap="large")

    with col_in:
        st.markdown(
            '<div style="padding:24px 28px 0;"><div class="panel-title">Input</div></div>',
            unsafe_allow_html=True)
        st.markdown('<div style="padding:0 28px;">', unsafe_allow_html=True)

        st.markdown("""
        <div class="ctrl-desc" style="margin:0 0 10px 0;">
            Upload any photo. The model keeps the image's overall structure
            and applies only the changes you describe below.
            Supports PNG, JPG, JPEG.
        </div>
        """, unsafe_allow_html=True)

        uploaded = st.file_uploader("Upload Image", type=["png", "jpg", "jpeg"],
                                    label_visibility="visible")

        st.markdown("""
        <div class="ctrl-desc" style="margin:10px 0 6px 0;">
            <strong>Editing Prompt</strong> —
            Describe what you want changed. Mention what should
            <em>stay the same</em> too — e.g.
            <em>"Give the dog a red cowboy hat, keep the same background and fur color."</em>
        </div>
        """, unsafe_allow_html=True)

        prompt = st.text_area(
            "Editing Prompt",
            placeholder="e.g. Give this dog a red cowboy hat, keep everything else the same",
            height=90,
            label_visibility="collapsed",
        )

        st.markdown("""
        <div class="ctrl-desc" style="margin-top:8px;">
            <strong>Edit Strength</strong> —
            How aggressively the model rewrites the image.<br>
            • 0.3–0.5 → subtle (add accessory, change color)<br>
            • 0.6–0.75 → moderate (change style or object)<br>
            • 0.8–1.0 → heavy rewrite (nearly a new image)
        </div>
        """, unsafe_allow_html=True)

        strength = st.slider("Edit Strength", 0.1, 1.0, 0.55, 0.05,
                             label_visibility="collapsed")

        edit_btn = st.button("Edit Image", key="gen_img2img", use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with col_out:
        st.markdown(
            '<div style="padding:24px 28px 0;"><div class="panel-title">Result</div></div>',
            unsafe_allow_html=True)
        st.markdown('<div style="padding:0 28px;">', unsafe_allow_html=True)

        if uploaded is not None:
            image = Image.open(uploaded).convert("RGB").resize((512, 512))

            if edit_btn:
                if not prompt or not prompt.strip():
                    st.warning("Please describe the edit you want to apply.")
                else:
                    anim_ph = st.empty()
                    anim_ph.markdown(
                        gen_anim("Editing", "Applying transformation to your image…"),
                        unsafe_allow_html=True,
                    )
                    result = pipe(
                        prompt=prompt,
                        negative_prompt=negative_prompt,
                        image=image,
                        strength=strength,
                        guidance_scale=guidance_scale,
                        num_inference_steps=steps,
                    ).images[0]
                    anim_ph.empty()

                    c1, c2 = st.columns(2)
                    with c1:
                        st.markdown('<div class="col-label">Original</div>',
                                    unsafe_allow_html=True)
                        st.image(image, use_container_width=True)
                    with c2:
                        st.markdown('<div class="col-label teal">Edited</div>',
                                    unsafe_allow_html=True)
                        st.image(result, use_container_width=True)

                    st.markdown('<div style="margin-top:10px;"></div>', unsafe_allow_html=True)
                    st.download_button(
                        "↓  Download Edited Image",
                        data=image_to_bytes(result),
                        file_name="lumina_edited.png",
                        mime="image/png",
                        key=f"dl_img2img_{int(time.time())}",
                    )
                    st.markdown(f"""
                    <div class="metrics-row" style="padding:8px 0 12px;">
                        <div class="metric-chip">Strength <span>{strength}</span></div>
                        <div class="metric-chip">Steps <span>{steps}</span></div>
                        <div class="metric-chip">CFG <span>{guidance_scale}</span></div>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.markdown('<div class="col-label" style="margin-bottom:8px;">Preview</div>',
                            unsafe_allow_html=True)
                st.image(image, use_container_width=True)
                st.markdown("""
                <div style="text-align:center;opacity:0.35;font-size:12px;margin-top:10px;">
                    Describe your edit and click "Edit Image"
                </div>
                """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="empty-state">
                <div class="es-icon">◈</div>
                <div class="es-title">Upload an image to edit</div>
                <div class="es-sub">Supports PNG, JPG, JPEG</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)


# ──────────────────────────────────────────────
# INPAINTING
# ──────────────────────────────────────────────

elif mode == "Inpainting":

    col_in, col_out = st.columns([1, 1], gap="large")

    with col_in:
        st.markdown(
            '<div style="padding:24px 28px 0;"><div class="panel-title">Input & Mask</div></div>',
            unsafe_allow_html=True)
        st.markdown('<div style="padding:0 28px;">', unsafe_allow_html=True)

        st.markdown("""
        <div class="ctrl-desc" style="margin:0 0 10px 0;">
            Upload a photo. Paint a white mask over the exact region you want to replace.
            Only the painted area will be changed — everything else stays pixel-perfect.
        </div>
        """, unsafe_allow_html=True)

        uploaded = st.file_uploader("Upload Image", type=["png", "jpg", "jpeg"],
                                    label_visibility="visible")

        st.markdown("""
        <div class="ctrl-desc" style="margin:10px 0 6px 0;">
            <strong>Inpainting Prompt</strong> —
            Describe only what should appear <em>inside</em> the painted area.
            Keep it short and object-focused.
            Example: <em>"A red cowboy hat"</em>.
        </div>
        """, unsafe_allow_html=True)

        prompt = st.text_area(
            "Inpainting Prompt",
            placeholder="e.g. A red cowboy hat",
            height=70,
            label_visibility="collapsed",
        )

        if uploaded is not None:
            image = Image.open(uploaded).convert("RGB").resize((512, 512))

            st.markdown("""
            <div class="canvas-instruction">
                ✎ &nbsp;Paint <strong>white</strong> over the area you want to replace.
                Use a thick brush and cover the full region generously.
            </div>
            """, unsafe_allow_html=True)

            canvas_result = st_canvas(
                fill_color="rgba(255,255,255,1)",
                stroke_width=24,
                stroke_color="#FFFFFF",
                background_image=image,
                update_streamlit=True,
                height=512,
                width=512,
                drawing_mode="freedraw",
                key="canvas",
            )

            st.markdown("""
            <div class="tip-box">
                <strong>Tip:</strong> If the result looks wrong, paint a larger area —
                the model needs context around the edges to blend smoothly.
                Be specific: <em>"red cowboy hat"</em> works much better than just
                <em>"hat"</em>.
            </div>
            """, unsafe_allow_html=True)

            inpaint_btn = st.button("Generate Inpainting", key="gen_inpaint",
                                    use_container_width=True)
        else:
            inpaint_btn = False

        st.markdown('</div>', unsafe_allow_html=True)

    with col_out:
        st.markdown(
            '<div style="padding:24px 28px 0;"><div class="panel-title">Result</div></div>',
            unsafe_allow_html=True)
        st.markdown('<div style="padding:0 28px;">', unsafe_allow_html=True)

        if uploaded is None:
            st.markdown("""
            <div class="empty-state">
                <div class="es-icon">◎</div>
                <div class="es-title">Upload an image to start</div>
                <div class="es-sub">Paint the area to replace, then generate</div>
            </div>
            """, unsafe_allow_html=True)

        elif inpaint_btn:
            if canvas_result.image_data is None:
                st.warning("Please paint a mask area on the image first.")
            elif not prompt or not prompt.strip():
                st.warning("Please describe what should appear in the masked area.")
            else:
                anim_ph = st.empty()
                anim_ph.markdown(
                    gen_anim("Inpainting", "Filling the masked region…"),
                    unsafe_allow_html=True,
                )

                mask_alpha = canvas_result.image_data[:, :, 3]
                mask_arr   = (mask_alpha > 0).astype(np.uint8) * 255
                mask_image = Image.fromarray(mask_arr).convert("L")

                result = pipe(
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    image=image,
                    mask_image=mask_image,
                    guidance_scale=guidance_scale,
                    num_inference_steps=steps,
                    strength=0.99,
                ).images[0]

                anim_ph.empty()

                c1, c2 = st.columns(2)
                with c1:
                    st.markdown('<div class="col-label">Original</div>',
                                unsafe_allow_html=True)
                    st.image(image, use_container_width=True)
                with c2:
                    st.markdown('<div class="col-label amber">Inpainted</div>',
                                unsafe_allow_html=True)
                    st.image(result, use_container_width=True)

                st.markdown('<div style="margin-top:10px;"></div>', unsafe_allow_html=True)
                st.download_button(
                    "↓  Download Inpainted Image",
                    data=image_to_bytes(result),
                    file_name="lumina_inpainted.png",
                    mime="image/png",
                    key=f"dl_inpaint_{int(time.time())}",
                )

        elif uploaded is not None:
            st.markdown("""
            <div class="empty-state" style="min-height:260px;">
                <div class="es-icon">✎</div>
                <div class="es-title">Paint the area and click Generate</div>
                <div class="es-sub">Result will appear here</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)
