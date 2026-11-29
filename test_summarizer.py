"""Batch test: run every sample article through all three summary lengths.

Usage:
    python test_summarizer.py [--delay 3] [--model meta-llama/llama-3.3-70b-instruct:free]
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import List

from dotenv import load_dotenv

from prompts import LENGTHS
from summarizer import MAX_MODELS_TRIED, SummarizerError, fetch_free_models, summarize

BASE = Path(__file__).parent
SAMPLES = BASE / "samples"
OUT = BASE / "sample_outputs"


def main() -> int:
    """Run all samples x all lengths, save markdown, print a results table."""
    load_dotenv()
    parser = argparse.ArgumentParser(description="Batch-test the summarizer.")
    parser.add_argument("--model", default=None, help="Preferred model id (default: first live free model)")
    parser.add_argument("--delay", type=float, default=3.0, help="Seconds between calls (rate limits)")
    args = parser.parse_args()

    key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not key:
        print("ERROR: set OPENROUTER_API_KEY in your .env file first.")
        return 1

    live = fetch_free_models()
    first = args.model or live[0]
    models = ([first] + [m for m in live if m != first])[:MAX_MODELS_TRIED]
    print("Models (in fallback order):", ", ".join(models))
    OUT.mkdir(exist_ok=True)
    files = sorted(SAMPLES.glob("*.txt"))
    if not files:
        print("No sample articles found in samples/.")
        return 1

    rows: List[tuple] = []
    for f in files:
        text = f.read_text(encoding="utf-8")
        for length in LENGTHS:
            print(f"-> {f.stem} [{length}] ...", flush=True)
            t0 = time.perf_counter()
            try:
                r = summarize(text, api_key=key, models=models, length=length)
            except SummarizerError as exc:
                print(f"   FAILED: {exc}")
                rows.append((f.stem, length, "-", "-", "-", "FAILED", "-"))
                continue
            elapsed = time.perf_counter() - t0
            (OUT / f"{f.stem}_{length.lower()}.md").write_text(
                f"# {f.stem.replace('_', ' ').title()} - {length} summary\n\n"
                f"*Model: {r.model_used} | {r.original_words} -> {r.summary_words} words | {elapsed:.1f}s*\n\n"
                f"{r.summary}\n",
                encoding="utf-8",
            )
            rows.append((f.stem, length, r.original_words, r.summary_words,
                         f"{r.compression_pct:.0f}%", f"{elapsed:.1f}s", r.model_used.split("/")[-1]))
            time.sleep(args.delay)

    header = ("Article", "Length", "Orig words", "Summ words", "Compress", "Time", "Model")
    widths = [max(len(str(x)) for x in col) for col in zip(header, *rows)]
    line = lambda r: " | ".join(str(c).ljust(w) for c, w in zip(r, widths))  # noqa: E731
    table = [line(header), "-+-".join("-" * w for w in widths)] + [line(r) for r in rows]
    print("\n" + "\n".join(table))

    md = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    (OUT / "results_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nSaved summaries and results_table.md to {OUT}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())