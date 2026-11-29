"""AI Text Summarizer - Streamlit UI."""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List

import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv
from openai import OpenAI

from prompts import FORMATS, LENGTHS, TONES
from summarizer import (
    AllModelsFailedError,
    EmptyInputError,
    InvalidAPIKeyError,
    MAX_MODELS_TRIED,
    MissingAPIKeyError,
    SummarizerError,
    TextTooShortError,
    fetch_free_models,
    get_client,
    summarize,
)
from utils import (
    FileReadError,
    count_chars,
    count_words,
    list_samples,
    load_css,
    load_sample,
    read_uploaded_file,
    to_markdown,
)

load_dotenv()
st.set_page_config(page_title="AI Text Summarizer", page_icon="📝", layout="wide")
st.markdown(f"<style>{load_css()}</style>", unsafe_allow_html=True)

PLACEHOLDER = "— choose a sample —"


@st.cache_data(ttl=3600, show_spinner=False)
def live_models() -> List[str]:
    """Current free models from OpenRouter (public data, safe to cache)."""
    return fetch_free_models()


@st.cache_resource(show_spinner=False)
def cached_client(api_key: str) -> OpenAI:
    """Cache only the API client (never the text or the summaries)."""
    return get_client(api_key)


# ----------------------------- session state -----------------------------
st.session_state.setdefault("input_text", "")
st.session_state.setdefault("current", None)
st.session_state.setdefault("history", [])
st.session_state.setdefault("uploader_n", 0)
st.session_state.setdefault("file_error", "")
st.session_state.setdefault("sample_choice", PLACEHOLDER)


# ------------------------------- callbacks -------------------------------
def on_upload() -> None:
    """Extract text from the uploaded file into the text area."""
    f = st.session_state.get(f"uploader_{st.session_state.uploader_n}")
    st.session_state.file_error = ""
    if f is None:
        return
    try:
        st.session_state.input_text = read_uploaded_file(f.name, f.getvalue())
    except FileReadError as exc:
        st.session_state.file_error = str(exc)


def on_sample_change() -> None:
    """Load the chosen sample article."""
    choice = st.session_state.sample_choice
    if choice != PLACEHOLDER:
        st.session_state.input_text = load_sample(choice)


def on_load_sample_button() -> None:
    """Load the selected sample (or the first one) for quick demos."""
    samples = list_samples()
    if not samples:
        return
    if st.session_state.sample_choice == PLACEHOLDER:
        st.session_state.sample_choice = samples[0]
    st.session_state.input_text = load_sample(st.session_state.sample_choice)


def on_clear() -> None:
    """Reset input, output and uploader."""
    st.session_state.input_text = ""
    st.session_state.current = None
    st.session_state.file_error = ""
    st.session_state.sample_choice = PLACEHOLDER
    st.session_state.uploader_n += 1


def reopen(idx: int) -> None:
    """Re-open a past summary from history."""
    st.session_state.current = st.session_state.history[idx]


# -------------------------------- sidebar --------------------------------
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    available = live_models()
    preferred = st.selectbox("Preferred free model", available)
    fallback_models = ([preferred] + [m for m in available if m != preferred])[:MAX_MODELS_TRIED]
    st.caption("If a model fails or is rate-limited, the next one is tried automatically.")

    st.markdown("### 🕘 History")
    if not st.session_state.history:
        st.caption("Your last 5 summaries will appear here.")
    for i in reversed(range(len(st.session_state.history))):
        h = st.session_state.history[i]
        st.button(
            f"{h['length']} · {h['preview'][:28]}…",
            key=f"hist_{i}_{h['ts']}",
            on_click=reopen,
            args=(i,),
            use_container_width=True,
        )

# --------------------------------- header ---------------------------------
st.markdown(
    '<div class="hero"><h1>📝 AI Text Summarizer</h1>'
    "<p>Turn long articles and documents into clear, concise summaries - "
    "in the length and tone you choose.</p></div>",
    unsafe_allow_html=True,
)

# -------------------------------- workspace --------------------------------
left, right = st.columns(2, gap="large")

with left:
    with st.container(border=True):
        st.markdown("#### ✍️ Your text")
        samples = list_samples()
        s1, s2 = st.columns([3, 2])
        with s1:
            st.selectbox(
                "Sample Articles",
                [PLACEHOLDER] + samples,
                key="sample_choice",
                on_change=on_sample_change,
            )
        with s2:
            st.write("")
            st.write("")
            st.button("Load sample article", on_click=on_load_sample_button, use_container_width=True)

        st.file_uploader(
            "Upload a file (.txt, .pdf, .docx)",
            type=["txt", "pdf", "docx"],
            key=f"uploader_{st.session_state.uploader_n}",
            on_change=on_upload,
        )
        if st.session_state.file_error:
            st.error(f"📄 {st.session_state.file_error}")

        text = st.text_area(
            "Paste your article here",
            key="input_text",
            height=320,
            placeholder="Paste a long article or document here (press Ctrl+Enter to update the counter)…",
        )
        st.markdown(
            f'<div class="counter">{count_words(text):,} words · {count_chars(text):,} characters</div>',
            unsafe_allow_html=True,
        )

        length = st.radio(
            "Summary length",
            list(LENGTHS.keys()),
            index=1,
            horizontal=True,
            captions=[str(v["description"]) for v in LENGTHS.values()],
        )
        o1, o2 = st.columns(2)
        tone = o1.selectbox("Tone", list(TONES.keys()))
        out_fmt = o2.selectbox("Output format", list(FORMATS.keys()))

        b1, b2 = st.columns([3, 1])
        go = b1.button("✨ Summarize", type="primary", use_container_width=True)
        b2.button("Clear", on_click=on_clear, use_container_width=True)

# ------------------------------ run summarizer ------------------------------
if go:
    bar = None
    try:
        if not api_key:
            raise MissingAPIKeyError("missing key")
        bar = right.progress(0.0, text="Starting…")

        def progress(done: int, total: int, msg: str) -> None:
            bar.progress(min(done / max(total, 1), 1.0), text=msg)

        with right, st.spinner("Summarizing…"):
            result = summarize(
                text,
                api_key=api_key,
                models=fallback_models,
                length=length,
                tone=tone,
                output_format=out_fmt,
                client=cached_client(api_key),
                progress_cb=progress,
            )
        bar.empty()
        entry: Dict[str, Any] = {
            "summary": result.summary,
            "length": result.length,
            "model": result.model_used,
            "original_words": result.original_words,
            "summary_words": result.summary_words,
            "compression": result.compression_pct,
            "elapsed": result.elapsed_seconds,
            "chunks": result.chunks,
            "preview": text.strip().replace("\n", " "),
            "ts": __import__("time").time_ns(),
        }
        st.session_state.current = entry
        st.session_state.history = (st.session_state.history + [entry])[-5:]
    except MissingAPIKeyError:
        right.error("🔑 No API key found. Add `OPENROUTER_API_KEY` to your `.env` file and restart the app.")
    except InvalidAPIKeyError:
        right.error("🔑 OpenRouter rejected your API key. Please check it and try again.")
    except EmptyInputError:
        right.warning("📭 Please paste or upload some text first.")
    except TextTooShortError as exc:
        right.warning(f"✂️ {exc}")
    except AllModelsFailedError as exc:
        if exc.rate_limited:
            right.error("⏳ All free models are rate-limited right now. Wait a minute and try again.")
        else:
            right.error(f"⚠️ Every model failed. Details: {exc}")
    except SummarizerError as exc:
        right.error(f"⚠️ {exc}")
    except Exception as exc:  # noqa: BLE001
        right.error(f"⚠️ Unexpected error: {exc}")
    finally:
        if bar is not None:
            bar.empty()


def copy_button(payload: str) -> None:
    """Render a clipboard copy button."""
    data = json.dumps(payload).replace("</", "<\\/")
    components.html(
        f"""<button id="b" style="width:100%;padding:8px 14px;border-radius:999px;border:1px solid #3A4150;
        background:#1F232B;color:#ECEFF4;font:600 14px Inter,sans-serif;cursor:pointer">📋 Copy</button>
        <script>
        const t={data}, b=document.getElementById('b');
        b.onclick=async()=>{{try{{await navigator.clipboard.writeText(t);}}catch(e){{
          const a=document.createElement('textarea');a.value=t;document.body.appendChild(a);
          a.select();document.execCommand('copy');a.remove();}}
          b.textContent='✅ Copied!';setTimeout(()=>b.textContent='📋 Copy',1500);}};
        </script>""",
        height=46,
    )


with right:
    with st.container(border=True):
        st.markdown("#### 📄 Summary")
        cur = st.session_state.current
        if not cur:
            st.info("Your summary will appear here. Paste text on the left and click **Summarize**.")
        else:
            st.markdown(f'<div class="summary-box">\n\n{cur["summary"]}\n\n</div>', unsafe_allow_html=True)
            stats = [
                (f'{cur["original_words"]:,}', "Original words"),
                (f'{cur["summary_words"]:,}', "Summary words"),
                (f'{cur["compression"]:.0f}%', "Compression"),
                (f'{cur["elapsed"]:.1f}s', "Time taken"),
                (cur["model"].split("/")[-1].replace(":free", ""), "Model"),
            ]
            st.markdown(
                '<div class="stats">'
                + "".join(f'<div class="stat"><div class="v">{v}</div><div class="l">{l}</div></div>' for v, l in stats)
                + "</div>",
                unsafe_allow_html=True,
            )
            if cur.get("chunks", 1) > 1:
                st.caption(f"Long document: processed in {cur['chunks']} sections (map-reduce).")
            d1, d2, d3 = st.columns(3)
            with d1:
                copy_button(cur["summary"])
            d2.download_button("⬇ .txt", cur["summary"], "summary.txt", "text/plain", use_container_width=True)
            d3.download_button(
                "⬇ .md", to_markdown(cur["summary"], cur), "summary.md", "text/markdown", use_container_width=True
            )