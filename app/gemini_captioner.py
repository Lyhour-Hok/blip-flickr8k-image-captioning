"""Modular Gemini VLM captioning helper with SHA-256 caching and 429 circuit breaking.

Provides a zero-shot frontier VLM reference alongside local Original BLIP and
Fine-Tuned BLIP models without blocking the Streamlit UI on rate limits.
"""

from __future__ import annotations

import hashlib
import io
import math
import os
import time
from dataclasses import dataclass
from typing import Optional

import streamlit as st
from PIL import Image

try:
    from google import genai
    from google.genai import errors as genai_errors
    from google.genai import types as genai_types

    _GENAI_AVAILABLE = True
except ImportError:  # pragma: no cover - handled gracefully when SDK is absent
    genai = None  # type: ignore[assignment]
    genai_errors = None  # type: ignore[assignment]
    genai_types = None  # type: ignore[assignment]
    _GENAI_AVAILABLE = False

DEFAULT_GEMINI_MODEL: str = "gemini-3.5-flash-lite"
AVAILABLE_GEMINI_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-4-hydrogen",
)
RPM_COOLDOWN_SECONDS: float = 60.0
RPD_KEYWORDS: tuple[str, ...] = ("perday", "requestsperday", "daily")

FLICKR8K_STYLE_PROMPT: str = (
    "Write one complete, natural, fluent English sentence (10 to 16 words) "
    "describing this image in the style of the Flickr8k dataset. Describe only "
    "the clearly visible subjects, colors, actions, and setting without speculating. "
    "Output only the caption sentence."
)
PROMPT_CACHE_VERSION: str = "v4"


@dataclass(frozen=True)
class GeminiCaptionResult:
    """Structured result for a Gemini VLM caption request."""

    ok: bool
    caption: Optional[str] = None
    latency: float = 0.0
    status: str = "ok"  # ok | disabled | missing_key | rpm_cooldown | rpd_exhausted | error
    message: str = ""
    model_id: str = DEFAULT_GEMINI_MODEL


def init_rate_limit_state() -> None:
    """Initialize non-blocking rate-limit circuit-breaker keys in session state.

    Time complexity: O(1).
    """
    if "api_cooldown_until" not in st.session_state:
        st.session_state["api_cooldown_until"] = 0.0
    if "api_disabled_rpd" not in st.session_state:
        st.session_state["api_disabled_rpd"] = False


def resolve_gemini_api_key(sidebar_override: str = "") -> str:
    """Resolve GEMINI_API_KEY in priority order without raising on missing secrets.toml.

    Priority:
        1. Sidebar password override
        2. Environment variable ``GEMINI_API_KEY``
        3. ``st.secrets.get("GEMINI_API_KEY")``

    Time complexity: O(1).
    """
    override = (sidebar_override or "").strip()
    if override:
        return override

    env_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    if env_key:
        return env_key

    try:
        secret_key = st.secrets.get("GEMINI_API_KEY", "")
        if secret_key:
            return str(secret_key).strip()
    except Exception:
        # Missing .streamlit/secrets.toml or inaccessible secrets store
        pass

    return ""


def image_to_jpeg_bytes_and_sha256(image: Image.Image) -> tuple[bytes, str]:
    """Encode a PIL image to canonical RGB JPEG bytes and compute its SHA-256 digest.

    Time complexity: O(W * H) pixels for encoding and hashing.
    """
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=90)
    raw_bytes = buf.getvalue()
    digest = hashlib.sha256(raw_bytes).hexdigest()
    return raw_bytes, digest


def is_rpd_quota_error(error_text: str) -> bool:
    """Return True if a 429 error string indicates daily (RPD) quota exhaustion.

    Time complexity: O(len(error_text)).
    """
    lowered = error_text.lower()
    return any(keyword in lowered for keyword in RPD_KEYWORDS)


@st.cache_resource
def get_gemini_client(api_key: str):
    """Create and cache a reusable ``google.genai.Client`` instance per API key.

    Time complexity: O(1) cache lookup after initial client construction.
    """
    if not _GENAI_AVAILABLE:
        raise RuntimeError("google-genai is not installed. Run `pip install google-genai`.")
    return genai.Client(api_key=api_key)


@st.cache_data(show_spinner=False)
def _generate_gemini_caption_cached(
    image_sha256: str,
    model_id: str,
    prompt_version: str,
    _image_bytes: bytes,
    _api_key: str,
    _mime_type: str = "image/jpeg",
) -> tuple[str, float]:
    """Call Gemini VLM for an image and cache successful outputs by SHA-256 + model_id.

    Underscore-prefixed arguments are excluded from Streamlit's cache key so cache
    lookups remain O(1) on ``(image_sha256, model_id, prompt_version)`` without
    re-hashing raw bytes.

    Time complexity:
        - Cache hit: O(1) dictionary lookup (zero API calls).
        - Cache miss: O(N_tokens) remote VLM inference.
    """
    _ = (image_sha256, prompt_version)  # explicitly retained as primary cache key
    client = get_gemini_client(_api_key)
    start = time.perf_counter()

    response = client.models.generate_content(
        model=model_id,
        contents=[
            genai_types.Part.from_bytes(data=_image_bytes, mime_type=_mime_type),
            FLICKR8K_STYLE_PROMPT,
        ],
        config=genai_types.GenerateContentConfig(
            temperature=0.3,
        ),
    )

    raw_text = (response.text or "").strip().strip('"').strip("'")
    caption = " ".join(raw_text.splitlines()).strip()
    elapsed = time.perf_counter() - start
    return caption, elapsed


def generate_gemini_caption(
    image: Image.Image,
    api_key: str,
    model_id: str = DEFAULT_GEMINI_MODEL,
) -> GeminiCaptionResult:
    """Generate a Flickr8k-style caption via Gemini with SHA-256 caching and 429 handling.

    Implements a non-blocking circuit breaker (zero ``time.sleep()`` calls) that
    separates daily quota exhaustion (RPD) from per-minute throttling (RPM) and
    automatically recovers once the 60-second RPM cooldown expires.

    Time complexity:
        - Circuit open / missing key / cache hit: O(1) (plus image SHA-256 hashing).
        - Cache miss: O(N_tokens) remote VLM inference.
    """
    init_rate_limit_state()

    if not _GENAI_AVAILABLE:
        return GeminiCaptionResult(
            ok=False,
            status="error",
            message="The `google-genai` package is not installed in this environment.",
            model_id=model_id,
        )

    if not api_key:
        return GeminiCaptionResult(
            ok=False,
            status="missing_key",
            message="No GEMINI_API_KEY configured — add one in Colab Secrets, environment, or the sidebar to enable Gemini.",
            model_id=model_id,
        )

    # 1. Check daily quota (RPD) circuit breaker
    if st.session_state.get("api_disabled_rpd", False):
        return GeminiCaptionResult(
            ok=False,
            status="rpd_exhausted",
            message="Daily API quota (RPD) reached — running Local-Only Mode (Original + Fine-Tuned BLIP) until daily reset.",
            model_id=model_id,
        )

    # 2. Check per-minute (RPM) cooldown circuit breaker (auto-recovers when expired)
    now = time.time()
    cooldown_until = float(st.session_state.get("api_cooldown_until", 0.0))
    if now < cooldown_until:
        remaining = max(1, int(math.ceil(cooldown_until - now)))
        return GeminiCaptionResult(
            ok=False,
            status="rpm_cooldown",
            message=(
                "RPM rate limit active — using Original & Fine-Tuned BLIP while waiting "
                f"for quota reset ({remaining}s remaining)."
            ),
            model_id=model_id,
        )

    # 3. Execute cached Gemini call (O(1) on repeat images; O(N_tokens) on cache miss)
    image_bytes, image_sha256 = image_to_jpeg_bytes_and_sha256(image)
    try:
        caption, latency = _generate_gemini_caption_cached(
            image_sha256=image_sha256,
            model_id=model_id,
            prompt_version=PROMPT_CACHE_VERSION,
            _image_bytes=image_bytes,
            _api_key=api_key,
        )
        if not caption:
            return GeminiCaptionResult(
                ok=False,
                status="error",
                message="Gemini returned an empty caption; local BLIP outputs remain unaffected.",
                model_id=model_id,
            )
        return GeminiCaptionResult(
            ok=True,
            caption=caption,
            latency=latency,
            status="ok",
            model_id=model_id,
        )
    except genai_errors.APIError as exc:
        if getattr(exc, "code", None) == 429:
            if is_rpd_quota_error(str(exc)):
                st.session_state["api_disabled_rpd"] = True
                return GeminiCaptionResult(
                    ok=False,
                    status="rpd_exhausted",
                    message=(
                        "Daily API quota (RPD) reached — running Local-Only Mode "
                        "(Original + Fine-Tuned BLIP) until daily reset."
                    ),
                    model_id=model_id,
                )
            st.session_state["api_cooldown_until"] = time.time() + RPM_COOLDOWN_SECONDS
            return GeminiCaptionResult(
                ok=False,
                status="rpm_cooldown",
                message=(
                    "RPM rate limit active — using Original & Fine-Tuned BLIP while waiting "
                    f"for quota reset ({int(RPM_COOLDOWN_SECONDS)}s remaining)."
                ),
                model_id=model_id,
            )

        return GeminiCaptionResult(
            ok=False,
            status="error",
            message=f"Gemini API error (HTTP {getattr(exc, 'code', 'unknown')}): running local BLIP models only.",
            model_id=model_id,
        )
    except Exception as exc:
        return GeminiCaptionResult(
            ok=False,
            status="error",
            message=f"Gemini VLM unavailable ({type(exc).__name__}): local BLIP models remain active.",
            model_id=model_id,
        )


def call_gemini_api_raw(
    client,
    image_bytes: bytes,
    model_id: str = DEFAULT_GEMINI_MODEL,
    mime_type: str = "image/jpeg",
) -> tuple[str, float]:
    """Thread-safe raw Gemini API call (zero Streamlit calls inside worker threads).

    Time complexity: O(N_tokens) remote VLM inference.
    """
    start = time.perf_counter()
    response = client.models.generate_content(
        model=model_id,
        contents=[
            genai_types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
            FLICKR8K_STYLE_PROMPT,
        ],
        config=genai_types.GenerateContentConfig(
            temperature=0.3,
        ),
    )
    raw_text = (response.text or "").strip().strip('"').strip("'")
    caption = " ".join(raw_text.splitlines()).strip()
    elapsed = time.perf_counter() - start
    return caption, elapsed


def prepare_gemini_request(
    image: Image.Image,
    api_key: str,
    model_id: str = DEFAULT_GEMINI_MODEL,
) -> tuple[Optional[GeminiCaptionResult], Optional[tuple]]:
    """Main-thread pre-flight check & SHA-256 cache lookup before parallel execution.

    Returns ``(immediate_result, None)`` on cache hit, missing key, or open circuit
    breaker; otherwise returns ``(None, (client, image_bytes, image_sha256, model_id))``
    ready to submit to ``ThreadPoolExecutor``.

    Time complexity: O(1) cache lookup + O(W * H) JPEG SHA-256 hashing.
    """
    init_rate_limit_state()

    if not _GENAI_AVAILABLE:
        return (
            GeminiCaptionResult(
                ok=False,
                status="error",
                message="The `google-genai` package is not installed in this environment.",
                model_id=model_id,
            ),
            None,
        )

    if not api_key:
        return (
            GeminiCaptionResult(
                ok=False,
                status="missing_key",
                message="No GEMINI_API_KEY configured — add one in Colab Secrets, environment, or the sidebar to enable Gemini.",
                model_id=model_id,
            ),
            None,
        )

    if st.session_state.get("api_disabled_rpd", False):
        return (
            GeminiCaptionResult(
                ok=False,
                status="rpd_exhausted",
                message="Daily API quota (RPD) reached — running Local-Only Mode (Original + Fine-Tuned BLIP) until daily reset.",
                model_id=model_id,
            ),
            None,
        )

    now = time.time()
    cooldown_until = float(st.session_state.get("api_cooldown_until", 0.0))
    if now < cooldown_until:
        remaining = max(1, int(math.ceil(cooldown_until - now)))
        return (
            GeminiCaptionResult(
                ok=False,
                status="rpm_cooldown",
                message=(
                    "RPM rate limit active — using Original & Fine-Tuned BLIP while waiting "
                    f"for quota reset ({remaining}s remaining)."
                ),
                model_id=model_id,
            ),
            None,
        )

    image_bytes, image_sha256 = image_to_jpeg_bytes_and_sha256(image)
    cache = st.session_state.setdefault("gemini_caption_cache", {})
    cache_key = (image_sha256, model_id, PROMPT_CACHE_VERSION)
    if cache_key in cache:
        cached_cap, cached_lat = cache[cache_key]
        return (
            GeminiCaptionResult(
                ok=True,
                caption=cached_cap,
                latency=cached_lat,
                status="ok",
                model_id=model_id,
            ),
            None,
        )

    try:
        client = get_gemini_client(api_key)
    except Exception as exc:
        return (
            GeminiCaptionResult(
                ok=False,
                status="error",
                message=f"Gemini client initialization failed ({type(exc).__name__}): local BLIP models remain active.",
                model_id=model_id,
            ),
            None,
        )

    return None, (client, image_bytes, image_sha256, model_id)


def finalize_gemini_future(
    future,
    image_sha256: str,
    model_id: str = DEFAULT_GEMINI_MODEL,
) -> GeminiCaptionResult:
    """Resolve a worker future on the main Streamlit thread and update cache/429 state.

    Time complexity: O(1) cache write and circuit-breaker update.
    """
    try:
        caption, latency = future.result()
        if not caption:
            return GeminiCaptionResult(
                ok=False,
                status="error",
                message="Gemini returned an empty caption; local BLIP outputs remain unaffected.",
                model_id=model_id,
            )
        cache = st.session_state.setdefault("gemini_caption_cache", {})
        cache[(image_sha256, model_id, PROMPT_CACHE_VERSION)] = (caption, latency)
        return GeminiCaptionResult(
            ok=True,
            caption=caption,
            latency=latency,
            status="ok",
            model_id=model_id,
        )
    except genai_errors.APIError as exc:
        if getattr(exc, "code", None) == 429:
            if is_rpd_quota_error(str(exc)):
                st.session_state["api_disabled_rpd"] = True
                return GeminiCaptionResult(
                    ok=False,
                    status="rpd_exhausted",
                    message=(
                        "Daily API quota (RPD) reached — running Local-Only Mode "
                        "(Original + Fine-Tuned BLIP) until daily reset."
                    ),
                    model_id=model_id,
                )
            st.session_state["api_cooldown_until"] = time.time() + RPM_COOLDOWN_SECONDS
            return GeminiCaptionResult(
                ok=False,
                status="rpm_cooldown",
                message=(
                    "RPM rate limit active — using Original & Fine-Tuned BLIP while waiting "
                    f"for quota reset ({int(RPM_COOLDOWN_SECONDS)}s remaining)."
                ),
                model_id=model_id,
            )
        return GeminiCaptionResult(
            ok=False,
            status="error",
            message=f"Gemini API error (HTTP {getattr(exc, 'code', 'unknown')}): running local BLIP models only.",
            model_id=model_id,
        )
    except Exception as exc:
        return GeminiCaptionResult(
            ok=False,
            status="error",
            message=f"Gemini VLM unavailable ({type(exc).__name__}): local BLIP models remain active.",
            model_id=model_id,
        )
