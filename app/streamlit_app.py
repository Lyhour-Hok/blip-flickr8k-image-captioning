import base64
from concurrent.futures import ThreadPoolExecutor
import html
import io
import os
import time
import zipfile
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from transformers import (
    BlipForConditionalGeneration,
    BlipProcessor,
    CLIPModel,
    CLIPProcessor,
)

try:
    from gemini_captioner import (
        AVAILABLE_GEMINI_MODELS,
        DEFAULT_GEMINI_MODEL,
        FLICKR8K_STYLE_PROMPT,
        PROMPT_CACHE_VERSION,
        RPM_COOLDOWN_SECONDS,
        call_gemini_api_raw,
        finalize_gemini_future,
        init_rate_limit_state,
        prepare_gemini_request,
        resolve_gemini_api_key,
    )
except ImportError:
    from app.gemini_captioner import (
        AVAILABLE_GEMINI_MODELS,
        DEFAULT_GEMINI_MODEL,
        FLICKR8K_STYLE_PROMPT,
        PROMPT_CACHE_VERSION,
        RPM_COOLDOWN_SECONDS,
        call_gemini_api_raw,
        finalize_gemini_future,
        init_rate_limit_state,
        prepare_gemini_request,
        resolve_gemini_api_key,
    )

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"

st.set_page_config(
    page_title="BLIP Studio — Group 4",
    layout="wide",
    initial_sidebar_state="collapsed",
)

STUDIO_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    color: #F4F4F5;
}

/* Deep Obsidian Canvas + Subtle Linear-style Ambient Top Glow */
.stApp {
    background-color: #09090B;
    background-image:
        radial-gradient(ellipse 75% 35% at 50% -8%, rgba(99, 102, 241, 0.16), transparent 70%),
        radial-gradient(ellipse 40% 25% at 85% 0%, rgba(34, 211, 238, 0.08), transparent 65%);
}

#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] {
    background: rgba(9, 9, 11, 0.72);
    backdrop-filter: blur(12px);
    border-bottom: 1px solid rgba(255, 255, 255, 0.05);
}

.block-container {
    padding-top: 2.2rem;
    padding-bottom: 3rem;
    max-width: 1320px;
}

/* Top Navigation Header */
.studio-nav {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 1rem;
    padding: 0.25rem 0 1.4rem 0;
    margin-bottom: 1.5rem;
    border-bottom: 1px solid rgba(255, 255, 255, 0.08);
}
.brand-wrap {
    display: flex;
    align-items: center;
    gap: 0.9rem;
}
.brand-mark {
    width: 38px;
    height: 38px;
    border-radius: 10px;
    background: linear-gradient(135deg, #6366F1 0%, #22D3EE 100%);
    display: flex;
    align-items: center;
    justify-content: center;
    box-shadow: 0 0 22px rgba(99, 102, 241, 0.35);
    flex-shrink: 0;
}
.brand-title {
    font-size: 1.35rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: #FAFAFA;
    margin: 0;
    line-height: 1.15;
}
.brand-sub {
    font-size: 0.82rem;
    color: #A1A1AA;
    margin: 0.2rem 0 0 0;
}
.pill-row {
    display: flex;
    gap: 0.55rem;
    flex-wrap: wrap;
}
.glass-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.36rem 0.8rem;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 500;
    font-family: 'JetBrains Mono', monospace;
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid rgba(255, 255, 255, 0.09);
    color: #D4D4D8;
}
.dot-live {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #22D3EE;
    box-shadow: 0 0 8px rgba(34, 211, 238, 0.85);
}
.dot-ready {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #34D399;
    box-shadow: 0 0 8px rgba(52, 211, 153, 0.8);
}
.dot-warn {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #FBBF24;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 1.75rem;
    border-bottom: 1px solid rgba(255, 255, 255, 0.08);
    margin-bottom: 1.6rem;
}
.stTabs [data-baseweb="tab"] {
    padding: 0.65rem 0.1rem;
    font-size: 0.88rem;
    font-weight: 500;
    color: #71717A;
}
.stTabs [aria-selected="true"] {
    color: #FAFAFA !important;
    font-weight: 600 !important;
}

/* Micro Section Label */
.sec-kicker {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: #71717A;
    margin-bottom: 0.7rem;
}

/* Glass Cards */
.glass-card {
    background: rgba(255, 255, 255, 0.025);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 14px;
    padding: 1.35rem 1.5rem;
    margin-bottom: 1rem;
    position: relative;
    overflow: hidden;
}
.glass-card-ft {
    background: linear-gradient(180deg, rgba(99, 102, 241, 0.09) 0%, rgba(17, 17, 22, 0.65) 100%);
    border: 1px solid rgba(99, 102, 241, 0.35);
    box-shadow: 0 8px 30px rgba(0, 0, 0, 0.35), inset 0 1px 0 rgba(255, 255, 255, 0.08);
}
.glass-card-ft::before {
    content: "";
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 2px;
    background: linear-gradient(90deg, #6366F1 0%, #22D3EE 100%);
}
.glass-card-ref {
    background: rgba(16, 185, 129, 0.05);
    border: 1px solid rgba(52, 211, 153, 0.22);
}
.glass-card-vlm {
    background: linear-gradient(180deg, rgba(34, 211, 238, 0.08) 0%, rgba(17, 17, 22, 0.65) 100%);
    border: 1px solid rgba(34, 211, 238, 0.32);
    box-shadow: 0 8px 30px rgba(0, 0, 0, 0.32), inset 0 1px 0 rgba(255, 255, 255, 0.07);
}
.glass-card-vlm::before {
    content: "";
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 2px;
    background: linear-gradient(90deg, #22D3EE 0%, #34D399 100%);
}
.glass-card-winner {
    background: linear-gradient(180deg, rgba(16, 185, 129, 0.13) 0%, rgba(17, 17, 22, 0.78) 100%);
    border: 1px solid rgba(52, 211, 153, 0.45);
    box-shadow: 0 10px 32px rgba(0, 0, 0, 0.4), inset 0 1px 0 rgba(110, 231, 183, 0.14);
}
.glass-card-winner::before {
    content: "";
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 2.5px;
    background: linear-gradient(90deg, #10B981 0%, #34D399 50%, #22D3EE 100%);
}
.badge-winner {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.69rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    padding: 0.22rem 0.65rem;
    border-radius: 6px;
    background: rgba(16, 185, 129, 0.2);
    color: #6EE7B7;
    border: 1px solid rgba(52, 211, 153, 0.45);
}
.clip-breakdown {
    margin-top: 0.7rem;
    padding-top: 0.65rem;
    border-top: 1px dashed rgba(255, 255, 255, 0.09);
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.73rem;
    color: #A1A1AA;
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem 0.85rem;
}
.clip-breakdown b {
    color: #E4E4E7;
}
.badge-margin {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    font-weight: 600;
    padding: 0.22rem 0.55rem;
    border-radius: 6px;
    background: rgba(34, 211, 238, 0.14);
    color: #67E8F9;
    border: 1px solid rgba(34, 211, 238, 0.35);
}
.winner-badges {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.45rem;
}
.cand-card {
    min-height: 190px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    padding: 1.05rem 1.15rem;
    margin-bottom: 0.75rem;
}
.cand-card-selected {
    border: 1.5px solid rgba(52, 211, 153, 0.58) !important;
    box-shadow: 0 0 0 1px rgba(52, 211, 153, 0.18), 0 8px 24px rgba(0, 0, 0, 0.35) !important;
}
.badge-selected {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.64rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    padding: 0.18rem 0.48rem;
    border-radius: 5px;
    background: rgba(16, 185, 129, 0.22);
    color: #6EE7B7;
    border: 1px solid rgba(52, 211, 153, 0.48);
}
.cand-head {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 0.4rem;
    margin-bottom: 0.65rem;
}
.cand-title {
    font-size: 0.82rem;
    font-weight: 700;
    color: #F4F4F5;
    line-height: 1.25;
}
.cand-sub {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.66rem;
    color: #71717A;
    margin-top: 0.15rem;
}
.cand-caption {
    font-size: 0.92rem;
    font-weight: 500;
    line-height: 1.5;
    color: #FAFAFA;
    margin: 0 0 0.85rem 0;
    flex-grow: 1;
}
.cand-footer {
    padding-top: 0.6rem;
    border-top: 1px solid rgba(255, 255, 255, 0.07);
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    color: #A1A1AA;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.35rem;
    flex-wrap: wrap;
}
.cand-footer b {
    color: #E4E4E7;
    font-weight: 600;
}
.vlm-notice {
    font-size: 0.85rem;
    line-height: 1.55;
    color: #CBD5E1;
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 10px;
    padding: 0.75rem 0.95rem;
    margin: 0;
}

.card-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.6rem;
    margin-bottom: 0.9rem;
}
.card-title {
    font-size: 0.86rem;
    font-weight: 600;
    color: #E4E4E7;
}
.badge-ft {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.69rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    padding: 0.22rem 0.6rem;
    border-radius: 6px;
    background: rgba(99, 102, 241, 0.2);
    color: #A5B4FC;
    border: 1px solid rgba(129, 140, 248, 0.35);
}
.badge-base {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.69rem;
    font-weight: 500;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    padding: 0.22rem 0.6rem;
    border-radius: 6px;
    background: rgba(255, 255, 255, 0.05);
    color: #A1A1AA;
    border: 1px solid rgba(255, 255, 255, 0.08);
}
.badge-ref {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.69rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    padding: 0.22rem 0.6rem;
    border-radius: 6px;
    background: rgba(16, 185, 129, 0.16);
    color: #6EE7B7;
    border: 1px solid rgba(52, 211, 153, 0.3);
}
.badge-vlm {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.69rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    padding: 0.22rem 0.6rem;
    border-radius: 6px;
    background: rgba(34, 211, 238, 0.14);
    color: #67E8F9;
    border: 1px solid rgba(34, 211, 238, 0.34);
}
.caption-output {
    font-size: 1.15rem;
    font-weight: 500;
    line-height: 1.62;
    color: #FAFAFA;
    margin: 0 0 1.05rem 0;
}
.metrics-strip {
    display: flex;
    gap: 1.25rem;
    padding-top: 0.75rem;
    border-top: 1px solid rgba(255, 255, 255, 0.07);
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    color: #A1A1AA;
}
.metrics-strip b {
    color: #E4E4E7;
    font-weight: 600;
}

/* Empty Glass Placeholder */
.empty-glass {
    background: rgba(255, 255, 255, 0.015);
    border: 1px dashed rgba(255, 255, 255, 0.12);
    border-radius: 14px;
    padding: 2.75rem 1.5rem;
    text-align: center;
}
.empty-head {
    font-size: 0.94rem;
    font-weight: 600;
    color: #D4D4D8;
    margin-bottom: 0.3rem;
}
.empty-body {
    font-size: 0.83rem;
    color: #71717A;
    margin: 0;
}

/* KPI Grid */
.kpi-glass {
    background: rgba(255, 255, 255, 0.025);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 14px;
    padding: 1.15rem 1.3rem;
}
.kpi-k {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #71717A;
}
.kpi-v {
    font-size: 1.8rem;
    font-weight: 700;
    color: #FAFAFA;
    font-variant-numeric: tabular-nums;
    margin: 0.25rem 0;
}
.kpi-d {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.76rem;
    color: #34D399;
    font-weight: 600;
}

/* File Uploader & Images */
div[data-testid="stFileUploader"] section {
    background: rgba(255, 255, 255, 0.025);
    border: 1px dashed rgba(255, 255, 255, 0.16);
    border-radius: 12px;
}
div[data-testid="stImage"] img {
    border-radius: 12px;
    border: 1px solid rgba(255, 255, 255, 0.1);
}
.img-caption-meta {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    color: #71717A;
    margin-top: 0.45rem;
}

/* Primary Button */
.stButton > button[kind="primary"] {
    background: linear-gradient(90deg, #4F46E5 0%, #6366F1 100%);
    color: #FFFFFF;
    border: 1px solid rgba(165, 180, 252, 0.35);
    border-radius: 10px;
    font-weight: 600;
    padding: 0.58rem 1.2rem;
    box-shadow: 0 4px 18px rgba(99, 102, 241, 0.32);
    transition: all 0.15s ease;
}
.stButton > button[kind="primary"]:hover {
    background: linear-gradient(90deg, #4338CA 0%, #4F46E5 100%);
    box-shadow: 0 6px 24px rgba(99, 102, 241, 0.45);
}

/* Secondary Sample Buttons */
.stButton > button[kind="secondary"] {
    background: rgba(255, 255, 255, 0.035);
    color: #D4D4D8;
    border: 1px solid rgba(255, 255, 255, 0.1);
    border-radius: 8px;
    font-size: 0.78rem;
    font-weight: 500;
    padding: 0.3rem 0.6rem;
}
.stButton > button[kind="secondary"]:hover {
    background: rgba(99, 102, 241, 0.14);
    border-color: rgba(129, 140, 248, 0.45);
    color: #FFFFFF;
}

/* Methodology 4-Layer Architecture */
.pipeline-flow {
    display: flex;
    align-items: stretch;
    gap: 0.6rem;
    margin-bottom: 1.75rem;
    flex-wrap: wrap;
}
.pipe-node {
    flex: 1 1 210px;
    background: rgba(255, 255, 255, 0.025);
    border: 1px solid rgba(255, 255, 255, 0.09);
    border-radius: 14px;
    padding: 1.15rem 1.2rem;
    display: flex;
    flex-direction: column;
    gap: 0.45rem;
}
.pipe-step {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #A5B4FC;
    background: rgba(99, 102, 241, 0.16);
    border: 1px solid rgba(129, 140, 248, 0.3);
    border-radius: 6px;
    padding: 0.18rem 0.5rem;
    align-self: flex-start;
}
.pipe-title {
    font-size: 0.92rem;
    font-weight: 700;
    color: #FAFAFA;
}
.pipe-desc {
    font-size: 0.81rem;
    line-height: 1.55;
    color: #A1A1AA;
    margin: 0;
}
.pipe-arrow {
    display: flex;
    align-items: center;
    justify-content: center;
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.15rem;
    color: #52525B;
    padding: 0 0.1rem;
    user-select: none;
}
.spec-row {
    padding: 0.55rem 0;
    border-top: 1px solid rgba(255, 255, 255, 0.06);
}
.spec-row:first-of-type {
    border-top: none;
    padding-top: 0.2rem;
}
.spec-key {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #71717A;
    margin-bottom: 0.18rem;
}
.spec-val {
    font-size: 0.84rem;
    line-height: 1.5;
    color: #E4E4E7;
}
.spec-card-body {
    font-size: 0.86rem;
    line-height: 1.65;
    color: #D4D4D8;
    margin: 0;
}

/* Footer */
.studio-footer {
    margin-top: 2.5rem;
    padding-top: 1rem;
    border-top: 1px solid rgba(255, 255, 255, 0.07);
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.75rem;
    font-size: 0.76rem;
    color: #71717A;
}
</style>
"""


@st.cache_data
def load_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


CLIP_RERANKER_MODEL: str = "openai/clip-vit-base-patch32"


@st.cache_resource
def load_blip_model(model_path_or_id: str, device_str: str):
    processor = BlipProcessor.from_pretrained(model_path_or_id)
    model = BlipForConditionalGeneration.from_pretrained(model_path_or_id).to(device_str)
    model.eval()
    return processor, model


@st.cache_resource
def load_clip_reranker(device_str: str, model_id: str = CLIP_RERANKER_MODEL):
    """Load and cache lightweight CLIP model/processor for image-text reranking."""
    try:
        processor = CLIPProcessor.from_pretrained(model_id)
        model = CLIPModel.from_pretrained(model_id).to(device_str)
        model.eval()
        return processor, model
    except Exception:
        return None, None


def rank_captions_with_clip(
    image: Image.Image,
    candidates: dict[str, str],
    device_str: str = "cpu",
) -> tuple[list[dict], float]:
    """Rank non-empty candidate captions by normalized CLIPScore against the input image.

    Computes ``CLIPScore = max(100 * cos_sim(e_img, e_txt), 0)`` in a single batched
    forward pass over all candidate captions.

    Time complexity: O(K) candidate texts in one batched CLIP forward pass + O(K log K) sort.
    """
    valid = [(name, cap.strip()) for name, cap in candidates.items() if cap and cap.strip()]
    if not valid:
        return [], 0.0

    processor, model = load_clip_reranker(device_str)
    if processor is None or model is None:
        return [], 0.0

    names, texts = zip(*valid)
    start = time.perf_counter()
    inputs = processor(
        text=list(texts),
        images=image.convert("RGB"),
        return_tensors="pt",
        padding=True,
        truncation=True,
    ).to(device_str)

    with torch.no_grad():
        with torch.amp.autocast("cuda", enabled=(device_str == "cuda")):
            outputs = model(**inputs)
            img_emb = F.normalize(outputs.image_embeds.float(), p=2, dim=-1)
            txt_emb = F.normalize(outputs.text_embeds.float(), p=2, dim=-1)
            cos_sims = (txt_emb @ img_emb.T).squeeze(-1).detach().cpu().tolist()

    if isinstance(cos_sims, float):
        cos_sims = [cos_sims]

    ranked = []
    for name, cap, cos_val in zip(names, texts, cos_sims):
        cos_f = float(cos_val)
        clip_score = max(100.0 * cos_f, 0.0)
        ranked.append({
            "model": name,
            "caption": cap,
            "cosine": round(cos_f, 4),
            "clip_score": round(clip_score, 2),
        })

    ranked.sort(key=lambda item: item["clip_score"], reverse=True)
    elapsed = time.perf_counter() - start
    return ranked, elapsed


@st.cache_data
def load_sample_gallery(cfg: dict, max_samples: int = 6):
    """Load up to 6 curated Flickr8k test images (with references) from local SSD or Drive zip."""
    err_csv = PROJECT_ROOT / "outputs" / "error_analysis_all.csv"
    test_csv = PROJECT_ROOT / cfg["data"]["test_csv"]
    local_dir = Path(cfg["data"].get("local_images_dir", "/content/flickr8k_images"))
    drive_img_dir = PROJECT_ROOT / cfg["data"]["raw_images_dir"]
    zip_path = PROJECT_ROOT / cfg["data"].get("raw_images_zip", "data/raw/Flickr8k_Dataset.zip")

    candidates = []
    if err_csv.exists():
        df = pd.read_csv(err_csv)
        # Pick diverse high-scoring examples where fine-tuned BLIP performs well
        top = df.sort_values("cider_delta", ascending=False).head(30)
        step = max(1, len(top) // max_samples)
        for _, row in top.iloc[::step].head(max_samples).iterrows():
            candidates.append((str(row["image"]), str(row["ref_sample"])))
    elif test_csv.exists():
        df = pd.read_csv(test_csv).drop_duplicates(subset=["image"]).head(max_samples)
        for _, row in df.iterrows():
            candidates.append((str(row["image"]), str(row["caption"])))

    if not candidates:
        return []

    samples = []
    zf = None
    zip_index = {}
    if zip_path.exists():
        zf = zipfile.ZipFile(zip_path, "r")
        zip_index = {Path(m).name: m for m in zf.namelist() if m.lower().endswith(".jpg")}

    try:
        for idx, (fname, ref_cap) in enumerate(candidates, 1):
            img_bytes = None
            if (local_dir / fname).exists():
                img_bytes = (local_dir / fname).read_bytes()
            elif (drive_img_dir / fname).exists():
                img_bytes = (drive_img_dir / fname).read_bytes()
            elif zf is not None and fname in zip_index:
                img_bytes = zf.read(zip_index[fname])

            if img_bytes:
                samples.append({
                    "id": idx,
                    "name": fname,
                    "label": f"Sample {idx}",
                    "ref": ref_cap,
                    "bytes": img_bytes,
                })
    finally:
        if zf is not None:
            zf.close()

    return samples


def generate_caption(image: Image.Image, processor, model, device_str: str, gen_cfg: dict):
    start = time.perf_counter()
    inputs = processor(images=image, return_tensors="pt").to(device_str)
    with torch.no_grad():
        with torch.amp.autocast("cuda", enabled=(device_str == "cuda")):
            out_ids = model.generate(
                **inputs,
                max_new_tokens=int(gen_cfg["max_new_tokens"]),
                min_length=int(gen_cfg["min_length"]),
                num_beams=int(gen_cfg["num_beams"]),
                repetition_penalty=float(gen_cfg["repetition_penalty"]),
            )
    caption = processor.decode(out_ids[0], skip_special_tokens=True).strip()
    elapsed = time.perf_counter() - start
    return caption, elapsed


def render_output_card(
    title: str,
    subtitle: str,
    caption: str,
    latency: float,
    variant: str = "base",
    clip_score: Optional[float] = None,
    is_winner: bool = False,
):
    if variant == "ft":
        base_cls = "glass-card glass-card-ft cand-card"
    elif variant == "vlm":
        base_cls = "glass-card glass-card-vlm cand-card"
    else:
        base_cls = "glass-card cand-card"
    card_cls = f"{base_cls} cand-card-selected" if is_winner else base_cls
    selected_pill = '<span class="badge-selected">SELECTED</span>' if is_winner else ""
    words = len(caption.split())
    safe_cap = html.escape(caption)
    clip_str = f"CLIP <b>{clip_score:.1f}</b>" if clip_score is not None else "CLIP <b>--</b>"
    st.markdown(
        f"""
        <div class="{card_cls}">
            <div>
                <div class="cand-head">
                    <div>
                        <div class="cand-title">{html.escape(title)}</div>
                        <div class="cand-sub">{html.escape(subtitle)}</div>
                    </div>
                    {selected_pill}
                </div>
                <p class="cand-caption">{safe_cap}</p>
            </div>
            <div class="cand-footer">
                <span>{clip_str}</span>
                <span>|</span>
                <span><b>{latency:.2f}s</b></span>
                <span>|</span>
                <span><b>{words}w</b></span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_consensus_winner_card(ranked: list[dict], rerank_sec: float):
    if not ranked:
        return
    winner = ranked[0]
    words = len(winner["caption"].split())
    safe_cap = html.escape(winner["caption"])
    margin_html = ""
    if len(ranked) >= 2:
        margin = round(float(winner["clip_score"]) - float(ranked[1]["clip_score"]), 1)
        sign = "+" if margin >= 0 else ""
        margin_html = f'<span class="badge-margin">{sign}{margin:.1f} vs Runner-up</span>'

    st.markdown(
        f"""
        <div class="glass-card glass-card-winner" style="margin-bottom:0.65rem;">
            <div class="card-top">
                <span class="card-title">Consensus Best Caption · CLIP-Score Reranked</span>
                <div class="winner-badges">
                    <span class="badge-winner">CLIP-SCORE WINNER · {html.escape(winner['model'])}</span>
                    {margin_html}
                </div>
            </div>
            <p class="caption-output">{safe_cap}</p>
            <div class="metrics-strip">
                <span>CLIPSCORE <b>{winner['clip_score']:.1f}</b></span>
                <span>COSINE <b>{winner['cosine']:.3f}</b></span>
                <span>LATENCY <b>{rerank_sec:.2f}s</b></span>
                <span>WORDS <b>{words}</b></span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.code(winner["caption"], language=None)


def render_vlm_status_card(message: str, model_id: str = DEFAULT_GEMINI_MODEL):
    st.markdown(
        f"""
        <div class="glass-card glass-card-vlm cand-card">
            <div>
                <div class="cand-head">
                    <div>
                        <div class="cand-title">Frontier VLM</div>
                        <div class="cand-sub">{html.escape(model_id)}</div>
                    </div>
                </div>
                <p class="vlm-notice">{html.escape(message)}</p>
            </div>
            <div class="cand-footer">
                <span>CLIP <b>--</b></span>
                <span>|</span>
                <span><b>--</b></span>
                <span>|</span>
                <span><b>--</b></span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_reference_card(ref_caption: str):
    safe_ref = html.escape(ref_caption)
    st.markdown(
        f"""
        <div class="glass-card glass-card-ref">
            <div class="card-top">
                <span class="card-title">Human Reference Caption</span>
                <span class="badge-ref">Flickr8k Ground Truth</span>
            </div>
            <p class="caption-output" style="margin-bottom:0;">{safe_ref}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_benchmarks(cfg: dict):
    bench_dir = PROJECT_ROOT / "app" / "benchmarks"
    metrics_path = PROJECT_ROOT / cfg["outputs"]["metrics_csv"]
    if not metrics_path.exists():
        metrics_path = bench_dir / "metrics_comparison.csv"

    chart_path = PROJECT_ROOT / "outputs" / "metrics_comparison.png"
    if not chart_path.exists():
        chart_path = bench_dir / "metrics_comparison.png"

    loss_path = PROJECT_ROOT / "outputs" / "loss_curve.png"
    if not loss_path.exists():
        loss_path = bench_dir / "loss_curve.png"

    if not metrics_path.exists():
        st.markdown(
            """
            <div class="empty-glass">
                <div class="empty-head">Evaluation artifacts not found locally</div>
                <p class="empty-body">Run Notebook 05 in Google Colab or sync <code>outputs/</code> from Drive to inspect metrics and charts here.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    df = pd.read_csv(metrics_path)
    base_row, ft_row, diff_row = df.iloc[0], df.iloc[1], df.iloc[2]

    st.markdown('<div class="sec-kicker">Held-Out Test Set · 1,000 Flickr8k Images</div>', unsafe_allow_html=True)
    cols = st.columns(4)
    for col, metric in zip(cols, ["CIDEr", "METEOR", "BLEU-4", "BLEU-1"]):
        val = float(ft_row[metric])
        delta = float(diff_row[metric])
        base_val = float(base_row[metric])
        sign = "+" if delta >= 0 else ""
        with col:
            st.markdown(
                f"""
                <div class="kpi-glass">
                    <div class="kpi-k">{metric}</div>
                    <div class="kpi-v">{val:.2f}</div>
                    <div class="kpi-d">{sign}{delta:.2f} vs. Baseline ({base_val:.2f})</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="sec-kicker">Full Metric Breakdown</div>', unsafe_allow_html=True)
    st.dataframe(df, use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2, gap="large")
    with c1:
        if chart_path.exists():
            st.markdown('<div class="sec-kicker">Metric Comparison</div>', unsafe_allow_html=True)
            st.image(str(chart_path), use_container_width=True)
    with c2:
        if loss_path.exists():
            st.markdown('<div class="sec-kicker">Training vs. Validation Loss</div>', unsafe_allow_html=True)
            st.image(str(loss_path), use_container_width=True)


def render_methodology(cfg: dict):
    pretrained_name = cfg["model"]["pretrained_name"]
    hub_id = cfg["model"].get("finetuned_hub_id") or cfg["model"]["finetuned_dir"]
    gen = cfg["generation"]
    trn = cfg["training"]
    dat = cfg["data"]
    seed = cfg["project"]["seed"]

    # Layer 1: End-to-End 4-Stage Pipeline Flow
    st.markdown('<div class="sec-kicker">Layer 1 · End-to-End Pipeline Architecture</div>', unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="pipeline-flow">
            <div class="pipe-node">
                <span class="pipe-step">01 · Dataset &amp; Split</span>
                <div class="pipe-title">Cleaned Flickr8k Corpus</div>
                <p class="pipe-desc">Image-level split (6,000 train / {dat['val_images']:,} val / {dat['test_images']:,} held-out test) with normalized captions and zero image leakage.</p>
            </div>
            <div class="pipe-arrow">&rarr;</div>
            <div class="pipe-node">
                <span class="pipe-step">02 · Fine-Tuning</span>
                <div class="pipe-title">Supervised BLIP Adaptation</div>
                <p class="pipe-desc">ViT image encoder + autoregressive Transformer text decoder trained with AdamW, FP16, and validation-loss early stopping.</p>
            </div>
            <div class="pipe-arrow">&rarr;</div>
            <div class="pipe-node">
                <span class="pipe-step">03 · 3-Way Inference</span>
                <div class="pipe-title">Controlled Comparison</div>
                <p class="pipe-desc">Side-by-side generation across Original BLIP, Fine-Tuned BLIP (<code>{html.escape(hub_id)}</code>), and Frontier VLM (<code>{html.escape(DEFAULT_GEMINI_MODEL)}</code>).</p>
            </div>
            <div class="pipe-arrow">&rarr;</div>
            <div class="pipe-node">
                <span class="pipe-step">04 · Hybrid Evaluation</span>
                <div class="pipe-title">Metrics + Blind Human Rubric</div>
                <p class="pipe-desc">Corpus metrics (BLEU-1..4, METEOR, CIDEr) paired with n={cfg['human_eval']['sample_size']} blind human ratings (Correctness, Detail, Fluency, Hallucination).</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Layer 2: 3-Model Architecture & Decoding Comparison
    st.markdown('<div class="sec-kicker">Layer 2 · 3-Model Architecture &amp; Decoding Comparison</div>', unsafe_allow_html=True)
    m1, m2, m3 = st.columns(3, gap="medium")

    with m1:
        st.markdown(
            f"""
            <div class="glass-card" style="height:100%;">
                <div class="card-top">
                    <span class="card-title">Original BLIP</span>
                    <span class="badge-base">PRETRAINED BASELINE</span>
                </div>
                <div class="spec-row">
                    <div class="spec-key">Backbone</div>
                    <div class="spec-val"><code>{html.escape(pretrained_name)}</code> (ViT-Base + Transformer Decoder)</div>
                </div>
                <div class="spec-row">
                    <div class="spec-key">Training Regime</div>
                    <div class="spec-val">Zero-shot pretrained weights (129M web pairs + MS COCO); no Flickr8k updates.</div>
                </div>
                <div class="spec-row">
                    <div class="spec-key">Decoding Strategy</div>
                    <div class="spec-val">Deterministic beam search (<code>num_beams={gen['num_beams']}</code>, <code>max_new_tokens={gen['max_new_tokens']}</code>, <code>min_length={gen['min_length']}</code>, <code>repetition_penalty={gen['repetition_penalty']}</code>).</div>
                </div>
                <div class="spec-row">
                    <div class="spec-key">Experimental Role</div>
                    <div class="spec-val">Control baseline measuring out-of-the-box caption accuracy and generalization.</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with m2:
        st.markdown(
            f"""
            <div class="glass-card glass-card-ft" style="height:100%;">
                <div class="card-top">
                    <span class="card-title">Fine-Tuned BLIP</span>
                    <span class="badge-ft">DOMAIN-ADAPTED</span>
                </div>
                <div class="spec-row">
                    <div class="spec-key">Backbone</div>
                    <div class="spec-val"><code>{html.escape(hub_id)}</code> (fine-tuned from BLIP-Base)</div>
                </div>
                <div class="spec-row">
                    <div class="spec-key">Training Regime</div>
                    <div class="spec-val">Supervised fine-tuning on cleaned Flickr8k train split; best checkpoint selected at Epoch 2 (<code>val_loss=1.9086</code>).</div>
                </div>
                <div class="spec-row">
                    <div class="spec-key">Decoding Strategy</div>
                    <div class="spec-val">Identical beam search (<code>num_beams={gen['num_beams']}</code>, <code>max_new_tokens={gen['max_new_tokens']}</code>, <code>repetition_penalty={gen['repetition_penalty']}</code>) for fair evaluation.</div>
                </div>
                <div class="spec-row">
                    <div class="spec-key">Experimental Role</div>
                    <div class="spec-val">Primary experimental model testing domain adaptation gains on Flickr8k style and detail.</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with m3:
        st.markdown(
            f"""
            <div class="glass-card glass-card-vlm" style="height:100%;">
                <div class="card-top">
                    <span class="card-title">Frontier VLM (Gemini)</span>
                    <span class="badge-vlm">ZERO-SHOT UPPER BOUND</span>
                </div>
                <div class="spec-row">
                    <div class="spec-key">Backbone</div>
                    <div class="spec-val"><code>{html.escape(DEFAULT_GEMINI_MODEL)}</code> (default) or <code>gemini-4-hydrogen</code> via <code>google-genai</code></div>
                </div>
                <div class="spec-row">
                    <div class="spec-key">Training Regime</div>
                    <div class="spec-val">General-purpose multimodal foundation model; zero task-specific fine-tuning.</div>
                </div>
                <div class="spec-row">
                    <div class="spec-key">Prompt Strategy</div>
                    <div class="spec-val">Constrained Flickr8k-style prompt (1 complete fluent sentence, 10–16 words, <code>temperature=0.3</code>, uncapped output tokens).</div>
                </div>
                <div class="spec-row">
                    <div class="spec-key">Experimental Role</div>
                    <div class="spec-val">Frontier reference illustrating the upper bound of zero-shot visual reasoning vs. lightweight local BLIP.</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Layer 3: Training, Inference & Evaluation Protocol (2x2 Spec Grid)
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="sec-kicker">Layer 3 · Training, Inference &amp; Evaluation Protocol</div>', unsafe_allow_html=True)
    r1c1, r1c2 = st.columns(2, gap="medium")
    with r1c1:
        st.markdown(
            f"""
            <div class="glass-card">
                <div class="sec-kicker" style="color:#A5B4FC;">Data Hygiene &amp; Anti-Leakage</div>
                <p class="spec-card-body">
                    All captions are lowercased, punctuation-normalized, deduplicated, and length-filtered
                    (<code>{dat['min_words']}–{dat['max_words']}</code> words), with low-consensus outlier captions flagged for manual review.
                    Partitioning is enforced strictly at the <b>unique image ID</b> level (seed <code>{seed}</code>) so all 5 captions per image
                    stay within a single split and the {dat['test_images']:,}-image held-out test set remains untouched during training and model selection.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with r1c2:
        st.markdown(
            f"""
            <div class="glass-card">
                <div class="sec-kicker" style="color:#A5B4FC;">Training Objective &amp; Optimization</div>
                <p class="spec-card-body">
                    Minimizes token-level cross-entropy loss with teacher forcing (padding tokens masked with <code>-100</code>).
                    Trained with <b>AdamW</b> (<code>lr={trn['learning_rate']}</code>, <code>weight_decay={trn['weight_decay']}</code>,
                    <code>max_grad_norm={trn['max_grad_norm']}</code>), linear warmup (<code>{int(trn['warmup_ratio']*100)}%</code>),
                    mixed precision (<code>fp16={trn['fp16']}</code>), batch size <code>{trn['batch_size']}</code>, and early stopping
                    (<code>patience={trn['early_stopping_patience']}</code>) with atomic mid-epoch Drive checkpoints.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    r2c1, r2c2 = st.columns(2, gap="medium")
    with r2c1:
        st.markdown(
            f"""
            <div class="glass-card">
                <div class="sec-kicker" style="color:#67E8F9;">Deterministic Caching &amp; Resilience</div>
                <p class="spec-card-body">
                    Remote Gemini calls are cached via <code>@st.cache_data</code> keyed by canonical JPEG <b>SHA-256</b> digest,
                    <code>model_id</code>, and prompt version (<code>{html.escape(PROMPT_CACHE_VERSION)}</code>) for <code>O(1)</code> repeat lookups.
                    A non-blocking HTTP <code>429</code> circuit breaker (zero <code>time.sleep()</code> calls) separates per-minute throttling
                    (<code>{int(RPM_COOLDOWN_SECONDS)}s</code> auto-recovering cooldown) from daily quota exhaustion (Local-Only Mode),
                    keeping both local BLIP models responsive at all times.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with r2c2:
        st.markdown(
            f"""
            <div class="glass-card">
                <div class="sec-kicker" style="color:#6EE7B7;">Hybrid Evaluation Protocol</div>
                <p class="spec-card-body">
                    Quantitative evaluation scores every test image against all 5 human reference captions using
                    <b>BLEU-1 to BLEU-4</b>, <b>METEOR</b> (<code>evaluate</code>), and <b>CIDEr</b> (<code>pycocoevalcap</code>).
                    To balance n-gram metric limitations, Group 4 completed a <b>blind A/B human evaluation</b> on
                    <code>n={cfg['human_eval']['sample_size']}</code> randomly sampled test images rating <b>Correctness</b>,
                    <b>Detail</b>, and <b>Fluency</b> (1–5 scale) plus binary <b>Hallucination Rate (%)</b>.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Layer 4: Expandable Technical Appendix
    st.markdown("<br>", unsafe_allow_html=True)
    with st.expander("Technical Specifications & Reproducibility Details", expanded=False):
        t1, t2 = st.columns(2, gap="large")
        with t1:
            st.markdown("**Model Checkpoints & Endpoints**")
            st.code(
                f"Baseline BLIP : {pretrained_name}\n"
                f"Fine-Tuned Hub: {hub_id}\n"
                f"Local Ckpt Dir: {cfg['model']['finetuned_dir']}\n"
                f"Frontier VLMs : {', '.join(AVAILABLE_GEMINI_MODELS)}\n"
                f"Cache Key     : SHA-256(JPEG) + model_id + {PROMPT_CACHE_VERSION}",
                language="text",
            )
            st.markdown("**Shared BLIP Decoding & Training Config (`config.yaml`)**")
            st.json({"seed": seed, "generation": gen, "training": trn})
        with t2:
            st.markdown("**Gemini VLM Prompt Instruction**")
            st.code(FLICKR8K_STYLE_PROMPT, language="text")
            st.markdown("**Hardware & Runtime Notes**")
            st.markdown(
                """
                - **Training Environment:** Google Colab Tesla T4 GPU (`fp16`), ~34 min/epoch; best checkpoint saved at Epoch 2 (`val_loss = 1.9086`), early-stopped at Epoch 4.
                - **Live Inference Latency:** `< 1s` per image on Colab Tesla T4 GPU (`torch.amp.autocast`); `~5–10s` per image on local CPU fallback; `~1–2s` for `gemini-3.5-flash-lite` (0s on SHA-256 cache hits).
                - **Privacy & Reproducibility:** Uploaded images are decoded in memory (`PIL.Image`) and never written to disk; all splits and human-eval sampling use fixed seed `42`.
                """
            )


def _img_data_uri(path: Path) -> str:
    if not path.exists():
        return ""
    mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def render_about():
    assets_dir = PROJECT_ROOT / "app" / "assets"
    itc_uri = _img_data_uri(assets_dir / "itc_logo.png")
    ams_uri = _img_data_uri(assets_dir / "ams_logo.jpg")
    lyhour_uri = _img_data_uri(assets_dir / "hok_lyhour.jpg")

    logos_html = ""
    if itc_uri or ams_uri:
        itc_tag = (
            f'<div style="background:#FFFFFF; border-radius:12px; padding:6px; width:64px; height:64px; '
            f'display:flex; align-items:center; justify-content:center; box-shadow:0 4px 14px rgba(0,0,0,0.35);">'
            f'<img src="{itc_uri}" alt="ITC Logo" style="max-width:100%; max-height:100%; object-fit:contain;" /></div>'
            if itc_uri
            else ""
        )
        ams_tag = (
            f'<div style="background:#FFFFFF; border-radius:12px; padding:6px 10px; height:64px; '
            f'display:flex; align-items:center; justify-content:center; box-shadow:0 4px 14px rgba(0,0,0,0.35);">'
            f'<img src="{ams_uri}" alt="AMS Logo" style="max-height:50px; width:auto; object-fit:contain;" /></div>'
            if ams_uri
            else ""
        )
        logos_html = f'<div style="display:flex; align-items:center; gap:0.75rem; flex-shrink:0;">{itc_tag}{ams_tag}</div>'

    lyhour_avatar = (
        f'<img src="{lyhour_uri}" alt="HOK LYHOUR" style="width:72px; height:72px; border-radius:50%; '
        f'object-fit:cover; object-position:top; border:2px solid rgba(99,102,241,0.65); '
        f'box-shadow:0 4px 16px rgba(99,102,241,0.28); flex-shrink:0;" />'
        if lyhour_uri
        else '<div style="width:72px; height:72px; border-radius:50%; background:rgba(99,102,241,0.2); '
        'border:1px solid rgba(129,140,248,0.4); display:flex; align-items:center; justify-content:center; '
        'font-weight:700; font-size:1.1rem; color:#C7D2FE; flex-shrink:0;">HL</div>'
    )

    st.markdown(
        f"""
        <div class="glass-card glass-card-ft">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:1.25rem; margin-bottom:1.25rem;">
                <div>
                    <div class="sec-kicker" style="margin-bottom:0.35rem;">About the Project &amp; Team</div>
                    <div style="font-size:1.18rem; font-weight:700; color:#FAFAFA; margin-bottom:0.2rem;">
                        Institute of Technology of Cambodia
                    </div>
                    <div style="font-size:0.86rem; color:#A1A1AA;">
                        Department of Applied Mathematics and Statistics &mdash; Financial Engineering (FIE)
                    </div>
                </div>
                {logos_html}
            </div>
            <p style="font-size:0.92rem; line-height:1.7; color:#D4D4D8; margin:0 0 1.25rem 0;">
                Built for <b>Advanced Programming for Data Science</b>, this studio provides a fair side-by-side
                comparison between pretrained <b>Salesforce/blip-image-captioning-base</b> and our fine-tuned
                model trained on a cleaned <b>Flickr8k</b> dataset, evaluated using BLEU-1 to BLEU-4, METEOR,
                CIDEr, and blind human ratings.
            </p>
            <div class="sec-kicker" style="padding-top:1rem; border-top:1px solid rgba(255,255,255,0.08); margin-bottom:0.9rem;">
                Group 4 &middot; Financial Engineering (FIE)
            </div>
            <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap:1rem;">
                <div style="display:flex; align-items:center; gap:0.95rem; background:rgba(255,255,255,0.03); border:1px solid rgba(99,102,241,0.32); border-radius:12px; padding:0.95rem 1.1rem;">
                    {lyhour_avatar}
                    <div>
                        <div style="font-size:0.96rem; font-weight:700; color:#FAFAFA;">HOK LYHOUR</div>
                        <div style="font-size:0.78rem; color:#A5B4FC; font-family:'JetBrains Mono', monospace; margin-top:0.15rem;">GROUP 4 · FIE</div>
                    </div>
                </div>
                <div style="display:flex; align-items:center; gap:0.95rem; background:rgba(255,255,255,0.025); border:1px solid rgba(255,255,255,0.08); border-radius:12px; padding:0.95rem 1.1rem;">
                    <div style="width:72px; height:72px; border-radius:50%; background:rgba(34,211,238,0.12); border:1px solid rgba(34,211,238,0.32); display:flex; align-items:center; justify-content:center; font-weight:700; font-size:1.15rem; color:#67E8F9; flex-shrink:0;">SP</div>
                    <div>
                        <div style="font-size:0.96rem; font-weight:700; color:#FAFAFA;">SOU Pichchomrong</div>
                        <div style="font-size:0.78rem; color:#A1A1AA; font-family:'JetBrains Mono', monospace; margin-top:0.15rem;">GROUP 4 · FIE</div>
                    </div>
                </div>
                <div style="display:flex; align-items:center; gap:0.95rem; background:rgba(255,255,255,0.025); border:1px solid rgba(255,255,255,0.08); border-radius:12px; padding:0.95rem 1.1rem;">
                    <div style="width:72px; height:72px; border-radius:50%; background:rgba(52,211,153,0.12); border:1px solid rgba(52,211,153,0.32); display:flex; align-items:center; justify-content:center; font-weight:700; font-size:1.15rem; color:#6EE7B7; flex-shrink:0;">KM</div>
                    <div>
                        <div style="font-size:0.96rem; font-weight:700; color:#FAFAFA;">KE Manut</div>
                        <div style="font-size:0.78rem; color:#A1A1AA; font-family:'JetBrains Mono', monospace; margin-top:0.15rem;">GROUP 4 · FIE</div>
                    </div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main():
    st.markdown(STUDIO_CSS, unsafe_allow_html=True)
    init_rate_limit_state()

    cfg = load_config()
    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    hw_label = f"{torch.cuda.get_device_name(0)} · CUDA" if device_str == "cuda" else "CPU MODE"
    pretrained_name = cfg["model"]["pretrained_name"]
    finetuned_dir = PROJECT_ROOT / cfg["model"]["finetuned_dir"]
    local_ft_ready = finetuned_dir.exists() and (finetuned_dir / "config.json").exists()
    hub_ft_id = (os.getenv("FINETUNED_MODEL_ID") or cfg["model"].get("finetuned_hub_id") or "").strip()
    finetuned_source = str(finetuned_dir) if local_ft_ready else (hub_ft_id if hub_ft_id else None)
    has_finetuned = finetuned_source is not None
    gen_cfg = dict(cfg["generation"])

    with st.sidebar:
        st.markdown("#### Decoding Parameters")
        st.caption("Defaults match `config.yaml` used in evaluation.")
        gen_cfg["num_beams"] = st.slider("Beam Width", 1, 8, int(gen_cfg["num_beams"]))
        gen_cfg["max_new_tokens"] = st.slider("Max New Tokens", 12, 50, int(gen_cfg["max_new_tokens"]))
        gen_cfg["repetition_penalty"] = st.slider(
            "Repetition Penalty", 1.0, 1.5, float(gen_cfg["repetition_penalty"]), 0.05
        )
        st.divider()
        st.markdown("#### Frontier VLM Reference")
        sidebar_gemini_key = st.text_input(
            "GEMINI_API_KEY (Optional Override)",
            type="password",
            placeholder="Uses env / Colab Secret if empty",
        )
        gemini_api_key = resolve_gemini_api_key(sidebar_gemini_key)
        enable_gemini = st.toggle(
            "Enable Frontier VLM Reference (Gemini)",
            value=bool(gemini_api_key),
        )
        selected_gemini_model = st.selectbox(
            "Gemini Model",
            options=list(AVAILABLE_GEMINI_MODELS),
            index=0,
            disabled=not enable_gemini,
        )
        st.divider()
        st.caption("Checkpoint Path")
        st.code(cfg["model"]["finetuned_dir"], language=None)

    ft_dot = "dot-ready" if has_finetuned else "dot-warn"
    ft_label = "FINE-TUNED READY" if has_finetuned else "BASELINE ONLY"

    # Top Studio Bar with minimal geometric SVG logo
    st.markdown(
        f"""
        <div class="studio-nav">
            <div class="brand-wrap">
                <div class="brand-mark">
                    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                        <rect x="3" y="3" width="18" height="18" rx="4"></rect>
                        <circle cx="9" cy="9" r="2"></circle>
                        <path d="m21 15-4.5-4.5a2 2 0 0 0-2.8 0L6 18"></path>
                    </svg>
                </div>
                <div>
                    <h1 class="brand-title">BLIP Caption Studio</h1>
                    <p class="brand-sub">Vision-Language Model Evaluation</p>
                </div>
            </div>
            <div class="pill-row">
                <span class="glass-pill"><span class="dot-live"></span>{html.escape(hw_label)}</span>
                <span class="glass-pill"><span class="{ft_dot}"></span>{ft_label}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_studio, tab_bench, tab_method, tab_about = st.tabs(
        ["Caption Studio", "Evaluation Benchmarks", "Methodology", "About"]
    )

    with tab_studio:
        col_left, col_right = st.columns([0.82, 1.38], gap="large")

        samples = load_sample_gallery(cfg, max_samples=6)

        with col_left:
            st.markdown('<div class="sec-kicker">1. Upload Image or Choose a Test Sample</div>', unsafe_allow_html=True)
            uploaded = st.file_uploader(
                "Upload image",
                type=["jpg", "jpeg", "png", "webp"],
                label_visibility="collapsed",
            )

            # Determine active image (upload takes priority over selected sample)
            active_image = None
            active_name = None
            active_ref = None

            if uploaded is not None:
                active_image = Image.open(uploaded).convert("RGB")
                active_name = uploaded.name
                # Clear sample selection if user uploaded a new file
                st.session_state["selected_sample_id"] = None
            elif st.session_state.get("selected_sample_id") is not None and samples:
                chosen = next((s for s in samples if s["id"] == st.session_state["selected_sample_id"]), None)
                if chosen:
                    active_image = Image.open(io.BytesIO(chosen["bytes"])).convert("RGB")
                    active_name = chosen["name"]
                    active_ref = chosen["ref"]

            if active_image is not None:
                st.image(active_image, use_container_width=True)
                st.markdown(
                    f'<div class="img-caption-meta">{html.escape(active_name)} &middot; {active_image.width}x{active_image.height}px &middot; IN-MEMORY ONLY</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    """
                    <div class="empty-glass">
                        <div class="empty-head">Drop an image or pick a sample below</div>
                        <p class="empty-body">Supports JPG, PNG, and WebP. Images are never saved to disk.</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # Built-in 1-Click Sample Image Gallery
            if samples:
                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown('<div class="sec-kicker">Quick Demo · Flickr8k Held-Out Test Samples</div>', unsafe_allow_html=True)
                grid_cols = st.columns(3, gap="small")
                for idx, sample in enumerate(samples):
                    with grid_cols[idx % 3]:
                        thumb = Image.open(io.BytesIO(sample["bytes"])).convert("RGB")
                        st.image(thumb, use_container_width=True)
                        if st.button(sample["label"], key=f"sample_btn_{sample['id']}", use_container_width=True):
                            st.session_state["selected_sample_id"] = sample["id"]
                            st.session_state["auto_run_sample"] = True
                            st.rerun()

        with col_right:
            st.markdown('<div class="sec-kicker">2. Side-by-Side Model Inference</div>', unsafe_allow_html=True)

            if active_image is None:
                st.markdown(
                    """
                    <div class="empty-glass">
                        <div class="empty-head">Ready for inference</div>
                        <p class="empty-body">Upload an image or click any Flickr8k test sample on the left to compare Original BLIP vs. Fine-Tuned BLIP.</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                auto_run = st.session_state.pop("auto_run_sample", False)
                clicked_run = st.button("Generate Captions", type="primary", use_container_width=True)

                if clicked_run or auto_run:
                    with st.spinner("Running parallel 3-model inference & CLIP-Score reranking..."):
                        # Pre-flight Gemini check & SHA-256 cache lookup on main thread (thread-safe)
                        immediate_vlm = None
                        pending_vlm = None
                        if enable_gemini:
                            immediate_vlm, pending_vlm = prepare_gemini_request(
                                active_image,
                                api_key=gemini_api_key,
                                model_id=selected_gemini_model,
                            )

                        # Run Gemini API network call concurrently while main thread executes local BLIP models
                        with ThreadPoolExecutor(max_workers=1) as pool:
                            gemini_future = None
                            if pending_vlm is not None:
                                g_client, g_bytes, g_sha256, g_model_id = pending_vlm
                                gemini_future = pool.submit(call_gemini_api_raw, g_client, g_bytes, g_model_id)

                            base_proc, base_model = load_blip_model(pretrained_name, device_str)
                            base_cap, base_sec = generate_caption(active_image, base_proc, base_model, device_str, gen_cfg)

                            if has_finetuned:
                                ft_proc, ft_model = load_blip_model(finetuned_source, device_str)
                                ft_cap, ft_sec = generate_caption(active_image, ft_proc, ft_model, device_str, gen_cfg)
                            else:
                                ft_cap, ft_sec = None, 0.0

                            if enable_gemini:
                                if gemini_future is not None:
                                    vlm_res = finalize_gemini_future(gemini_future, g_sha256, g_model_id)
                                else:
                                    vlm_res = immediate_vlm
                                gemini_payload = {
                                    "enabled": True,
                                    "ok": vlm_res.ok,
                                    "caption": vlm_res.caption,
                                    "latency": vlm_res.latency,
                                    "status": vlm_res.status,
                                    "message": vlm_res.message,
                                    "model_id": vlm_res.model_id,
                                }
                            else:
                                gemini_payload = {"enabled": False}

                        # CLIP-Score reranking across all available non-empty candidate captions
                        clip_candidates = {"Original BLIP": base_cap}
                        if ft_cap:
                            clip_candidates["Fine-Tuned BLIP"] = ft_cap
                        if gemini_payload.get("enabled") and gemini_payload.get("ok") and gemini_payload.get("caption"):
                            clip_candidates["Frontier VLM"] = gemini_payload["caption"]

                        clip_ranked, clip_sec = rank_captions_with_clip(
                            active_image,
                            clip_candidates,
                            device_str=device_str,
                        )
                        clip_score_map = {item["model"]: item["clip_score"] for item in clip_ranked}

                    st.session_state["studio_result"] = {
                        "name": active_name,
                        "base_cap": base_cap,
                        "base_sec": base_sec,
                        "ft_cap": ft_cap,
                        "ft_sec": ft_sec,
                        "gemini": gemini_payload,
                        "clip_ranked": clip_ranked,
                        "clip_sec": clip_sec,
                        "clip_scores": clip_score_map,
                    }

                res = st.session_state.get("studio_result")
                if res and res.get("name") == active_name:
                    clip_scores = res.get("clip_scores") or {}
                    clip_ranked = res.get("clip_ranked") or []
                    winner_model = clip_ranked[0]["model"] if clip_ranked else None

                    if clip_ranked:
                        render_consensus_winner_card(clip_ranked, float(res.get("clip_sec", 0.0)))

                    st.markdown('<div class="sec-kicker" style="margin-top:0.5rem;">Individual Candidate Models</div>', unsafe_allow_html=True)
                    c_ft, c_base, c_vlm = st.columns(3, gap="small")

                    with c_ft:
                        if res["ft_cap"] is not None:
                            render_output_card(
                                "Fine-Tuned BLIP",
                                "Flickr8k Adapted",
                                res["ft_cap"],
                                res["ft_sec"],
                                variant="ft",
                                clip_score=clip_scores.get("Fine-Tuned BLIP"),
                                is_winner=(winner_model == "Fine-Tuned BLIP"),
                            )
                        else:
                            st.markdown(
                                """
                                <div class="glass-card cand-card">
                                    <div>
                                        <div class="cand-title" style="margin-bottom:0.35rem;">Fine-Tuned BLIP</div>
                                        <p class="empty-body">
                                            Checkpoint not found locally. Open via Notebook 07 or download from Drive.
                                        </p>
                                    </div>
                                    <div class="cand-footer"><span>CLIP <b>--</b></span><span>|</span><span><b>--</b></span><span>|</span><span><b>--</b></span></div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )

                    with c_base:
                        render_output_card(
                            "Original BLIP",
                            "Pretrained Baseline",
                            res["base_cap"],
                            res["base_sec"],
                            variant="base",
                            clip_score=clip_scores.get("Original BLIP"),
                            is_winner=(winner_model == "Original BLIP"),
                        )

                    with c_vlm:
                        gemini_res = res.get("gemini") or {}
                        vlm_model_label = gemini_res.get("model_id") or selected_gemini_model
                        if gemini_res.get("enabled"):
                            if gemini_res.get("ok") and gemini_res.get("caption"):
                                render_output_card(
                                    "Frontier VLM",
                                    vlm_model_label,
                                    gemini_res["caption"],
                                    float(gemini_res.get("latency", 0.0)),
                                    variant="vlm",
                                    clip_score=clip_scores.get("Frontier VLM"),
                                    is_winner=(winner_model == "Frontier VLM"),
                                )
                            else:
                                render_vlm_status_card(
                                    gemini_res.get("message") or "Gemini VLM unavailable; local BLIP models remain active.",
                                    model_id=vlm_model_label,
                                )
                        else:
                            render_vlm_status_card(
                                "Gemini VLM is toggled off in the sidebar.",
                                model_id=vlm_model_label,
                            )

                    if active_ref:
                        render_reference_card(active_ref)
                else:
                    st.markdown(
                        """
                        <div class="empty-glass">
                            <div class="empty-head">Image loaded</div>
                            <p class="empty-body">Click <b>Generate Captions</b> above to run both models with identical beam search settings.</p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

    with tab_bench:
        render_benchmarks(cfg)

    with tab_method:
        render_methodology(cfg)

    with tab_about:
        render_about()

    st.markdown(
        """
        <div class="studio-footer">
            <span>PRIVACY · Images are processed strictly in memory and never stored.</span>
            <span>DISCLAIMER · Captions are AI-generated and may contain errors or hallucinations.</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
