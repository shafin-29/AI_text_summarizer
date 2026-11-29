# Project Report: AI Text Summarizer

## 1. Introduction
Readers face more text than they can process. This project builds a web application that produces a
faithful, concise summary of a long article or document in a length chosen by the user, powered by a free
large language model accessed through OpenRouter.

## 2. Objectives
- Summarize long articles and documents.
- Generate concise, readable summaries.
- Support Short, Medium and Detailed lengths.
- Provide an AI-powered text interface with file upload.
- Remain free to run and safe with credentials (no hardcoded keys).

## 3. Tech Stack
| Layer | Technology |
|---|---|
| UI | Streamlit, custom CSS (Inter font) |
| LLM access | OpenRouter API via the `openai` Python SDK |
| Models | Free `:free` models (Llama 3.3 70B, Gemma 2 9B, Mistral 7B, Qwen 2.5 72B, DeepSeek V3) |
| File parsing | `pypdf`, `python-docx` |
| Config | `python-dotenv` |

## 4. System Architecture
```mermaid
flowchart LR
    U[User] --> A[app.py<br/>Streamlit UI]
    A -->|paste / upload| B[utils.py<br/>file readers, counters]
    A --> C[summarizer.py]
    C --> D[prompts.py]
    C -->|> 6000 words| E[chunk_text -> map -> reduce]
    C --> F{Model fallback loop}
    F -->|OpenRouter API| G[(Free LLMs)]
    G --> F
    C --> A
    A --> H[Summary card, stats, history, downloads]
```

## 5. Prompt Design
All prompts are in `prompts.py`.
- **System prompt** requires faithfulness to the source, forbids invented facts, outside knowledge and
  preamble, and asks for the source's language.
- **Length prompts:** Short = 2-3 sentences (~50 words); Medium = one paragraph + 3-5 bullets (~150 words);
  Detailed = Overview / Key Points / Important Details / Conclusion (300+ words).
- **Tone** (Neutral, Simple/ELI5, Professional) and **Format** (Paragraph, Bullet points) are appended as
  independent instruction lines, so any combination works.
- Source text is delimited by `--- SOURCE START/END ---` to separate instructions from content.
- Temperature 0.3 favours accuracy over creativity; `max_tokens` is set per length.
- For long documents a dedicated chunk prompt creates 120-200 word section summaries, and the final prompt
  is told it is merging partial summaries.

## 6. Implementation Steps
1. Built `utils.py` (readers for txt/pdf/docx, counters, sample loader).
2. Wrote `prompts.py` with length/tone/format templates.
3. Implemented `summarizer.py`: OpenRouter client, validation, model fallback, map-reduce chunking.
4. Designed the UI in `app.py` and `styles.css` (two-column layout, cards, stats, history).
5. Added four 600+ word sample articles and `test_summarizer.py`.
6. Wrote the README and this report.

## 7. Testing & Results
Run `python test_summarizer.py`; it writes one markdown file per article/length into `sample_outputs/` and
a ready-to-paste `sample_outputs/results_table.md`. Fill the table below from that file
(results depend on the model and current load, so no numbers are pre-filled here).

| Article | Length | Original words | Summary words | Compression | Time | Model |
|---|---|---|---|---|---|---|
| tech_on_device_ai | Short / Medium / Detailed | | | | | |
| health_sleep_and_memory | Short / Medium / Detailed | | | | | |
| business_four_day_week | Short / Medium / Detailed | | | | | |
| science_webb_telescope | Short / Medium / Detailed | | | | | |

Evaluation checklist per summary: (a) length near target, (b) no facts absent from the source, (c) key
points covered, (d) requested structure respected.

## 8. Challenges & Solutions
| Challenge | Solution |
|---|---|
| Free models are rate-limited or occasionally removed | Ordered fallback list; each failure is logged and the next model is tried |
| Context limits on long documents | Map-reduce chunking (~4,000-word chunks, repeated if needed) |
| Hallucination risk | Strict system prompt, low temperature, delimited source |
| Models ignoring word targets | Explicit target sizes in the prompt and per-length `max_tokens` |
| Streamlit re-runs resetting widgets | Callbacks and `st.session_state` for sample loading, upload and clear |
| API key safety | `.env` + `.gitignore`; sidebar key kept in memory only |

## 9. Limitations
- Free models vary in quality, speed and availability; output can differ between runs.
- Word-count targets are approximate.
- Scanned PDFs need OCR (not included).
- Map-reduce may lose fine detail in very long documents.
- No automatic factuality scoring; checking is manual.

## 10. Future Scope
Streaming output, URL input, multi-language selection, OCR for scans, ROUGE/LLM-as-judge evaluation,
user-defined custom prompts, and deployment on Streamlit Community Cloud.

## 11. Conclusion
The application meets the stated goals: it ingests pasted or uploaded documents, summarizes them at three
lengths through a free LLM, handles very long inputs, recovers from model failures, and presents results in a
clean interface with stats, history and export.
