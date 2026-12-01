"""Score transcript sections with FinBERT and build 5 features per section."""

# Run from the project root after split_transcript_sections.py:
# python -m pip install torch transformers
# python scripts/finbert_features.py               # all needed calls
# python scripts/finbert_features.py --max-calls 50 # quick timing test
#
# Chunk scores are cached in data/interim/finbert_chunks/, one file per batch
# of calls. A rerun skips calls that are already scored.

import argparse
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
SECTIONS_PATH = ROOT / "data/interim/transcript_sections.parquet"
LABELS_PATH = ROOT / "data/interim/event_labels_audit.parquet"
CHUNKS_DIR = ROOT / "data/interim/finbert_chunks"
FEATURES_PATH = ROOT / "data/interim/finbert_features.parquet"

MODEL_NAME = "ProsusAI/finbert"
SECTIONS = ["prepared_remarks", "analyst_questions", "management_answers"]
PRIOR_CALLS = 4
CHUNK_TOKENS = 126  # 128 including the [CLS] and [SEP] tokens
BATCH_SIZE = 64
CALLS_PER_FILE = 100

SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n\s*\n")


def calls_to_score():
    """Transcript rows of eligible events plus each one's 4 previous calls."""
    sections = pd.read_parquet(
        SECTIONS_PATH, columns=["transcript_row", "symbol", "date"]
    )
    labels = pd.read_parquet(
        LABELS_PATH, columns=["transcript_row", "is_eligible"]
    )
    eligible = set(labels.loc[labels["is_eligible"], "transcript_row"])

    needed = set()
    for _, calls in sections.sort_values("date").groupby("symbol"):
        rows = calls["transcript_row"].tolist()
        for position, row in enumerate(rows):
            if row in eligible:
                needed.update(rows[max(0, position - PRIOR_CALLS):position + 1])
    return sorted(needed)


def make_chunks(text, tokenizer):
    """Split text into chunks of whole sentences, at most CHUNK_TOKENS long.

    Returns lists of token ids. A sentence longer than CHUNK_TOKENS is cut
    into pieces of CHUNK_TOKENS.
    """
    sentences = [s for s in SENTENCE_END.split(text) if s.strip()]
    if not sentences:
        return []
    token_lists = tokenizer(sentences, add_special_tokens=False)["input_ids"]

    chunks, current = [], []
    for tokens in token_lists:
        if len(current) + len(tokens) > CHUNK_TOKENS and current:
            chunks.append(current)
            current = []
        while len(tokens) > CHUNK_TOKENS:
            chunks.append(tokens[:CHUNK_TOKENS])
            tokens = tokens[CHUNK_TOKENS:]
        current = current + tokens
    if current:
        chunks.append(current)
    return chunks


def score(chunks, tokenizer, model, device):
    """Return an array of [positive, negative, neutral] probabilities."""
    results = []
    for start in range(0, len(chunks), BATCH_SIZE):
        batch = [
            [tokenizer.cls_token_id, *tokens, tokenizer.sep_token_id]
            for tokens in chunks[start:start + BATCH_SIZE]
        ]
        inputs = tokenizer.pad({"input_ids": batch}, return_tensors="pt")
        inputs = {key: value.to(device) for key, value in inputs.items()}
        with torch.no_grad():
            logits = model(**inputs).logits
        results.append(torch.softmax(logits, dim=-1).cpu().numpy())
    return np.concatenate(results)


def score_calls(rows, tokenizer, model, device):
    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)
    done = set()
    for path in CHUNKS_DIR.glob("*.parquet"):
        done.update(pd.read_parquet(path, columns=["transcript_row"])["transcript_row"])
    todo = [row for row in rows if row not in done]
    print(f"Calls needed: {len(rows):,}; already scored: {len(rows) - len(todo):,}")
    if not todo:
        return

    sections = pd.read_parquet(SECTIONS_PATH, columns=["transcript_row"] + SECTIONS)
    sections = sections.set_index("transcript_row")
    started = time.time()
    total_chunks = 0

    for start in range(0, len(todo), CALLS_PER_FILE):
        batch_rows = todo[start:start + CALLS_PER_FILE]
        keys, chunks = [], []
        for row in batch_rows:
            for section in SECTIONS:
                for index, chunk in enumerate(
                    make_chunks(sections.at[row, section], tokenizer)
                ):
                    keys.append((row, section, index, len(chunk)))
                    chunks.append(chunk)

        probabilities = (
            score(chunks, tokenizer, model, device)
            if chunks else np.empty((0, 3))
        )
        result = pd.DataFrame(
            keys, columns=["transcript_row", "section", "chunk", "tokens"]
        )
        result[["positive", "negative", "neutral"]] = probabilities
        # Record calls without any chunks so they are not rescored.
        empty = set(batch_rows) - set(result["transcript_row"])
        if empty:
            result = pd.concat([result, pd.DataFrame({
                "transcript_row": sorted(empty), "section": None,
            })], ignore_index=True)
        result.to_parquet(CHUNKS_DIR / f"part-{batch_rows[0]:06d}.parquet", index=False)

        total_chunks += len(chunks)
        done_calls = start + len(batch_rows)
        elapsed = time.time() - started
        remaining = elapsed / done_calls * (len(todo) - done_calls)
        print(
            f"{done_calls:,}/{len(todo):,} calls, {total_chunks:,} chunks, "
            f"{total_chunks / elapsed:.0f} chunks/s, "
            f"about {remaining / 60:.0f} min left"
        )


def build_features(rows):
    chunks = pd.read_parquet(CHUNKS_DIR)
    chunks = chunks[chunks["transcript_row"].isin(rows)].dropna(subset=["section"])
    chunks["net_tone"] = chunks["positive"] - chunks["negative"]
    chunks["is_negative"] = (
        chunks[["positive", "negative", "neutral"]].idxmax(axis=1) == "negative"
    )

    summary = chunks.groupby(["transcript_row", "section"]).agg(
        mean_positive=("positive", "mean"),
        mean_negative=("negative", "mean"),
        mean_neutral=("neutral", "mean"),
        std_net_tone=("net_tone", lambda x: x.std(ddof=0)),
        negative_share=("is_negative", "mean"),
    )
    features = summary.unstack("section")
    features.columns = [f"{section}_{value}" for value, section in features.columns]
    columns = [
        f"{section}_{value}" for section in SECTIONS for value in summary.columns
    ]
    # Empty sections have no chunks; all 5 values are set to 0.
    features = features.reindex(index=rows, columns=columns).fillna(0)
    features.index.name = "transcript_row"

    info = pd.read_parquet(SECTIONS_PATH, columns=["transcript_row", "symbol", "date"])
    features = info.merge(features.reset_index(), on="transcript_row")
    features.to_parquet(FEATURES_PATH, index=False)

    print(f"\nChunks used: {len(chunks):,}")
    print(f"Median tokens per chunk: {chunks['tokens'].median():.0f}")
    print("Chunks per call by section (median):")
    print(
        chunks.groupby(["transcript_row", "section"]).size()
        .unstack().reindex(columns=SECTIONS).median().to_string()
    )
    print(f"\nCalls with features: {len(features):,}")
    print("Feature means:")
    print(features[columns].mean().round(3).to_string())
    print(f"\nSaved features to {FEATURES_PATH}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-calls", type=int, help="score only this many calls")
    args = parser.parse_args()

    device = (
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    model.to(device).eval()
    # Column order below assumes this label order.
    assert model.config.id2label == {0: "positive", 1: "negative", 2: "neutral"}
    print(f"Device: {device}")

    rows = calls_to_score()
    if args.max_calls:
        rows = rows[:args.max_calls]
    score_calls(rows, tokenizer, model, device)
    build_features(rows)


if __name__ == "__main__":
    main()
