FROM python:3.11-slim

# Hugging Face Spaces requires running as non-root user 1000
RUN useradd -m -u 1000 user
USER user

ENV HOME=/home/user \
    PATH="/home/user/.local/bin:$PATH" \
    HF_HOME=/home/user/.cache/huggingface \
    PYTHONUNBUFFERED=1

WORKDIR /home/user/app

# Install lightweight CPU-only PyTorch first for fast builds & low image size
RUN pip install --no-cache-dir --user \
    torch==2.5.1+cpu torchvision==0.20.1+cpu \
    --index-url https://download.pytorch.org/whl/cpu

# Install app dependencies
RUN pip install --no-cache-dir --user \
    "transformers>=4.40.0" \
    "accelerate>=0.28.0" \
    "Pillow>=10.0.0" \
    "pyyaml>=6.0.1" \
    "pandas>=2.0.0" \
    "streamlit>=1.35.0" \
    "huggingface_hub>=0.24.0" \
    "google-genai>=1.0.0"

# Copy application files
COPY --chown=user . /home/user/app

EXPOSE 7860

CMD ["streamlit", "run", "app/streamlit_app.py", \
     "--server.port=7860", \
     "--server.address=0.0.0.0", \
     "--server.headless=true", \
     "--server.enableCORS=false", \
     "--server.enableXsrfProtection=false", \
     "--server.enableWebsocketCompression=false"]
