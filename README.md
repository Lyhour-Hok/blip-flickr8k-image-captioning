# Image Captioning Using BLIP Fine-Tuning (Group 4, FIE)

**Course:** Advanced Programming for Data Science  
**Team Members:** SOU Pichchomrong, HOK LYHOUR, KE Manut  
**Model:** `Salesforce/blip-image-captioning-base`  
**Dataset:** Flickr8k (~8,000 images, 5 captions each)

---

## Quick Start in Google Colab

1. Upload this entire folder to your Google Drive at:
   `MyDrive/BLIP_Flickr8k_Project/`
2. Open the notebooks in Google Colab **in order** (enable **Runtime → Change runtime type → T4 GPU** for Notebooks 03 and 04):
   - **Part 1 & 2a:** `notebooks/01_setup_and_download_data.ipynb` — Mounts Drive, verifies `config.yaml`, and downloads Flickr8k automatically into `data/raw/`.
   - **Part 2b–d:** `notebooks/02_clean_and_split_data.ipynb` — Normalizes captions, flags noisy captions for manual review, and creates leak-free `train.csv` / `val.csv` / `test.csv` (~6,000 / 1,000 / 1,000 images).
   - **Part 3:** `notebooks/03_baseline_blip.ipynb` — Runs pretrained BLIP on the held-out test set and saves `outputs/baseline_predictions.json`.
   - **Part 4:** `notebooks/04_finetune_blip.ipynb` — Fine-tunes BLIP on Colab GPU with `fp16`, early stopping, and Drive checkpointing, then generates `outputs/finetuned_predictions.json`.
   - **Part 5:** `notebooks/05_evaluate_and_analyze.ipynb` — Computes BLEU-1..4, METEOR, and CIDEr plus error & bias analysis grids.
   - **Part 6:** `notebooks/06_human_eval_tool.ipynb` — Creates a blind 100-image A/B rating sheet and aggregates human evaluation scores.
   - **Part 7:** `app/streamlit_app.py` — Side-by-side comparison web app (can be launched from Colab via `cloudflared` or run locally with `streamlit run app/streamlit_app.py`).

## Project Structure

```text
BLIP_Flickr8k_Project/
├── config.yaml
├── requirements.txt
├── notebooks/
│   ├── 01_setup_and_download_data.ipynb
│   ├── 02_clean_and_split_data.ipynb
│   ├── 03_baseline_blip.ipynb
│   ├── 04_finetune_blip.ipynb
│   ├── 05_evaluate_and_analyze.ipynb
│   └── 06_human_eval_tool.ipynb
└── app/
    └── streamlit_app.py
```
