# Image Captioning via BLIP Fine-Tuning on Flickr8k

![Institution](https://img.shields.io/badge/Institution-Institute%20of%20Technology%20of%20Cambodia-blue)
![Program](https://img.shields.io/badge/Program-Financial%20Engineering%20(I5--FIE)-00599C)
![Base Model](https://img.shields.io/badge/Base%20Model-Salesforce%2Fblip--image--captioning--base-orange)
![Fine-Tuned Weights](https://img.shields.io/badge/Hugging%20Face-lyhour--hok%2Fblip--flickr8k--finetuned-yellow?logo=huggingface)
![Framework](https://img.shields.io/badge/Framework-PyTorch%20%7C%20Transformers%20%7C%20Streamlit-red)

## Overview

An end-to-end Vision-Language Modeling (VLM) pipeline that adapts **Salesforce BLIP (`blip-image-captioning-base`)** to domain-specific visual description on the **Flickr8k** dataset (~8,000 images, 5 reference captions per image). The workflow spans automated data ingestion, leak-free train/validation/test splitting, mixed-precision (`fp16`) GPU fine-tuning with early stopping, multi-metric NLG evaluation, blind A/B human evaluation, and an interactive **Caption Studio** web interface for side-by-side model inference.

---

## Project Metadata & Team

* **Course:** I5 Advanced Programming for Data Science
* **Department:** Applied Mathematics and Statistics (AMS), Institute of Technology of Cambodia (ITC)
* **Group:** Group 4 (`I5-FIE`)
* **Team Members:**
  * **SOU Pichchomrong**
  * **HOK Lyhour** (`e20220759`)
  * **KE Manut**
* **Fine-Tuned Checkpoint:** [`lyhour-hok/blip-flickr8k-finetuned`](https://huggingface.co/lyhour-hok/blip-flickr8k-finetuned)

---

## Key Benchmark Results (Held-Out Test Set)

Fine-tuning on Flickr8k substantially improves lexical overlap and consensus-based visual grounding over the zero-shot pretrained baseline:

| Model | BLEU-4 | CIDEr | Notes |
| :--- | :---: | :---: | :--- |
| **Pretrained BLIP (Baseline)** | 24.92 | 44.83 | Zero-shot inference (`Salesforce/blip-image-captioning-base`) |
| **Fine-Tuned BLIP (Ours)** | **32.67** | **75.25** | Fine-tuned on Flickr8k with `fp16` & early stopping |

---

## Pipeline Architecture & Notebooks

Execute the notebooks sequentially in Google Colab (**Runtime → Change runtime type → T4 GPU** is recommended for Notebooks `03`, `04`, and `07`):

| Stage | Notebook / Module | Description |
| :--- | :--- | :--- |
| **1 & 2a** | `notebooks/01_setup_and_download_data.ipynb` | Mounts Google Drive, validates `config.yaml`, and downloads Flickr8k into `data/raw/`. |
| **2b–d** | `notebooks/02_clean_and_split_data.ipynb` | Normalizes text, flags noisy captions for review, and generates leak-free splits (`train.csv` ~6,000 / `val.csv` ~1,000 / `test.csv` ~1,000 images). |
| **3** | `notebooks/03_baseline_blip.ipynb` | Evaluates pretrained BLIP on the held-out test set and exports `outputs/baseline_predictions.json`. |
| **4** | `notebooks/04_finetune_blip.ipynb` | Fine-tunes BLIP on T4 GPU with `fp16`, early stopping, and Drive checkpointing; generates `outputs/finetuned_predictions.json`. |
| **5** | `notebooks/05_evaluate_and_analyze.ipynb` | Computes BLEU-1..4, METEOR, and CIDEr metrics alongside error and bias analysis grids. |
| **6** | `notebooks/06_human_eval_tool.ipynb` | Generates a blind 100-image A/B rating sheet (`blind_rating_sheet.csv`) and aggregates human quality & hallucination scores. |
| **7** | `notebooks/07_launch_streamlit_colab.ipynb` | Launches the Streamlit **Caption Studio** on a Colab T4 GPU with public tunnel forwarding (`localhost.run` / `cloudflared`). |
| **App** | `app/streamlit_app.py` | Interactive web application for real-time side-by-side caption comparison across baseline, fine-tuned, and frontier VLM models. |

---

## Repository Structure

```text
BLIP_Flickr8k_Project/
├── config.yaml                                  # Hyperparameters, paths, and runtime configuration
├── requirements.txt                             # Python dependencies
├── Dockerfile                                   # Container specification for reproducible deployment
├── .dockerignore
├── notebooks/
│   ├── 01_setup_and_download_data.ipynb
│   ├── 02_clean_and_split_data.ipynb
│   ├── 03_baseline_blip.ipynb
│   ├── 04_finetune_blip.ipynb
│   ├── 05_evaluate_and_analyze.ipynb
│   ├── 06_human_eval_tool.ipynb
│   └── 07_launch_streamlit_colab.ipynb
└── app/
    ├── streamlit_app.py                         # Caption Studio UI entry point
    └── gemini_captioner.py                      # Frontier VLM comparison & fallback handler
