# 📝 AI Text Summarizer

A Streamlit web app that turns long articles and documents into concise summaries
(**Short / Medium / Detailed**) using a **free** LLM from [OpenRouter](https://openrouter.ai).

## Features
- Paste text or upload `.txt`, `.pdf`, `.docx` files (text is extracted automatically)
- Live word / character counter, sample articles, one-click clear
- Three summary lengths, plus Tone (Neutral, Simple/ELI5, Professional) and Format (Paragraph, Bullet points)
- Free-model dropdown with **automatic fallback** if a model fails or is rate-limited
- **Map-reduce** summarization for inputs over ~6,000 words
- Stats (words, compression, time, model), copy button, `.txt` / `.md` download, last-5 history

## Setup

```bash
# 1. Create & activate a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add your API key
cp .env.example .env               # Windows: copy .env.example .env
# then edit .env and set OPENROUTER_API_KEY=sk-or-v1-...

# 4. Run the app
streamlit run app.py

# 5. Run the batch test (4 samples x 3 lengths)
python test_summarizer.py
```

## How to get a free OpenRouter API key
1. Go to <https://openrouter.ai> and sign up (Google/GitHub login works).
2. Open <https://openrouter.ai/keys> and click **Create Key**.
3. Copy the key (starts with `sk-or-v1-`) into your `.env` file.
4. Free models (ids ending in `:free`) cost nothing but have rate limits
   (roughly 20 requests/minute and a daily cap, which is higher once you add a small credit balance).

> The free model catalogue changes often. If a model in the dropdown is retired, the app skips it
> automatically. Update `FREE_MODELS` in `summarizer.py` using <https://openrouter.ai/models?max_price=0>.

## Project structure
```
app.py              Streamlit UI            summarizer.py   client, chunking, fallback
prompts.py          prompt templates        utils.py        file readers & helpers
styles.css          custom styling          test_summarizer.py  batch test
samples/            4 sample articles       sample_outputs/ generated summaries
```

## Screenshots
Run the app, then save screenshots into a `screenshots/` folder and update the links below.

| Screen | Image |
|---|---|
| Home page with Key Features | `![Home](screenshots/01_home.png)` |
| Short summary | `![Short](screenshots/02_short.png)` |
| Medium summary | `![Medium](screenshots/03_medium.png)` |
| Detailed summary with stats | `![Detailed](screenshots/04_detailed.png)` |
| Sidebar history & model selector | `![Sidebar](screenshots/05_sidebar.png)` |

## Troubleshooting
- **"No API key found"** - check `.env` exists in the project root, or paste a key in the sidebar.
- **Rate limited** - wait a minute; raise `--delay` for the batch test.
- **Empty PDF text** - the PDF is probably a scanned image (needs OCR).
