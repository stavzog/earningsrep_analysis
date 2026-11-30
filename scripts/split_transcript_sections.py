"""Split each transcript into prepared remarks, analyst questions, and answers."""

# Run from the project root:
# python scripts/split_transcript_sections.py

import random
import re
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
TRANSCRIPT_PATH = ROOT / "data/raw/transcripts/transcripts_raw.parquet"
OUTPUT_PATH = ROOT / "data/interim/transcript_sections.parquet"
SAMPLE_SIZE = 20

# Operator phrases that mark the start of the Q&A.
QA_START = re.compile(
    r"question[- ]and[- ]answer|q\s*&\s*a|operator instructions"
    r"|first question|open (?:it |the (?:call|line|lines|floor) )?(?:up )?"
    r"for questions|floor is (?:now )?open|begin the question"
    r"|question (?:comes|is coming|is|will come) from|introducing",
    re.IGNORECASE,
)
# Transcript placeholder for omitted operator instructions; removed from text.
PLACEHOLDER = re.compile(r"[\[(]operator instructions?[\])]", re.IGNORECASE)

# Some calls mark Q&A speakers as "Q - Jane Doe" or "A - John Roe".
QA_PREFIX = re.compile(r"^[QA]\s*[-\u2013\u2014]\s*")

# Speaker labels that give the role directly.
ANALYST_LABELS = {"analyst", "unidentified analyst"}
MANAGEMENT_LABELS = {"unidentified company representative"}

# Many calls start with participant lists instead of speech, e.g. speaker
# "Executives" with text "Jane Doe - CEO, John Roe - CFO". They are used to
# identify roles and are never included in a section.
MANAGEMENT_LISTS = {"executives", "company representatives"}
ANALYST_LISTS = {"analysts"}
NOT_SPEECH = MANAGEMENT_LISTS | ANALYST_LISTS | {
    "transcript sponsor",
    "presentation",
}


def is_operator(speaker):
    return speaker.lower() == "operator"


def base_name(speaker):
    """Drop Q/A prefixes and firm suffixes: "Jane Doe - Acme" -> "Jane Doe"."""
    speaker = QA_PREFIX.sub("", speaker)
    return re.split(r"\s+[-\u2013\u2014]\s+", speaker)[0].strip()


def find_qa_start(segments):
    management_has_spoken = False
    for index, (speaker, text) in enumerate(segments):
        if not is_operator(speaker):
            management_has_spoken = True
        elif management_has_spoken and QA_START.search(text):
            return index

    # Calls without an operator: the Q&A starts at the first "Q -"/"A -" speaker.
    for index, (speaker, _) in enumerate(segments):
        if index > 0 and QA_PREFIX.match(speaker):
            return index
    return None


def mentioned(name, text):
    """True if the text contains this person's full name or last name."""
    if not name:
        return False
    if name.lower() in text:
        return True
    last_name = name.split()[-1].lower()
    return len(last_name) >= 3 and re.search(
        rf"\b{re.escape(last_name)}\b", text
    ) is not None


def qa_role(speaker, prepared_speakers, lists, operator_text):
    label = speaker.lower()
    name = base_name(speaker)
    prefix = QA_PREFIX.match(speaker)
    if label in ANALYST_LABELS or (prefix and label.startswith("q")):
        return "analyst", False
    if (
        label in MANAGEMENT_LABELS
        or (prefix and label.startswith("a"))
        or name in prepared_speakers
        or mentioned(name, lists["management"])
    ):
        return "management", False
    if mentioned(name, lists["analyst"]) or mentioned(name, operator_text):
        return "analyst", False
    # Not in a participant list, the prepared remarks, or an operator intro.
    return "management", True


def split_call(structured_content):
    segments, lists = [], {"management": "", "analyst": ""}
    for item in structured_content or []:
        speaker = (item["speaker"] or "").strip()
        text = item["text"] or ""
        if speaker.lower() in MANAGEMENT_LISTS:
            lists["management"] += " " + text.lower()
        elif speaker.lower() in ANALYST_LISTS:
            lists["analyst"] += " " + text.lower()
        if speaker.lower() not in NOT_SPEECH:
            segments.append((speaker, text))
    qa_start = find_qa_start(segments)
    end = len(segments) if qa_start is None else qa_start

    prepared = [
        (speaker, text)
        for speaker, text in segments[:end]
        if not is_operator(speaker)
    ]
    prepared_speakers = {base_name(s) for s, _ in prepared if s}
    questions, answers, roles = [], [], {}
    unknown_segments = 0

    if qa_start is not None:
        qa = segments[qa_start:]
        operator_text = " ".join(
            text for speaker, text in qa if is_operator(speaker)
        ).lower()
        for speaker, text in qa:
            if is_operator(speaker):
                continue
            role, unknown = qa_role(
                speaker, prepared_speakers, lists, operator_text
            )
            roles[speaker] = role
            unknown_segments += unknown
            (questions if role == "analyst" else answers).append(text)

    if not segments:
        note = "no_speech_segments"
    elif qa_start is None:
        note = "no_qa_found"
    elif not questions:
        note = "no_analyst_segments"
    elif not answers:
        note = "no_management_answers"
    else:
        note = None

    texts = {
        "prepared_remarks": [text for _, text in prepared],
        "analyst_questions": questions,
        "management_answers": answers,
    }
    row = {"qa_found": qa_start is not None, "split_note": note}
    for name, parts in texts.items():
        parts = [PLACEHOLDER.sub("", part).strip() for part in parts]
        parts = [part for part in parts if part]
        row[name] = "\n\n".join(parts)
        row[f"{name}_segments"] = len(parts)
        row[f"{name}_words"] = len(row[name].split())
    row["unknown_speaker_segments"] = unknown_segments
    return row, roles


def main():
    records, roles_by_row = [], {}
    row_number = 0

    for batch in pq.ParquetFile(TRANSCRIPT_PATH).iter_batches(
        columns=["symbol", "date", "structured_content"],
        batch_size=1000,
    ):
        for transcript in batch.to_pylist():
            row, roles = split_call(transcript["structured_content"])
            records.append({
                "transcript_row": row_number,
                "symbol": transcript["symbol"],
                "date": transcript["date"],
                **row,
            })
            roles_by_row[row_number] = roles
            row_number += 1

    sections = pd.DataFrame(records)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    sections.to_parquet(OUTPUT_PATH, index=False)

    print(f"Transcripts: {len(sections):,}")
    print(f"Fully split: {sections['split_note'].isna().sum():,}")
    print("\nSplit notes:")
    print(sections["split_note"].value_counts().to_string())
    print(
        "\nQ&A segments from unknown speakers treated as management: "
        f"{sections['unknown_speaker_segments'].sum():,} in "
        f"{(sections['unknown_speaker_segments'] > 0).sum():,} calls"
    )
    word_columns = [c for c in sections.columns if c.endswith("_words")]
    print("\nMedian words per section (fully split calls):")
    print(
        sections.loc[sections["split_note"].isna(), word_columns]
        .median()
        .to_string()
    )

    print(f"\nSample of {SAMPLE_SIZE} calls for hand-checking:")
    random.seed(7)
    for row_id in sorted(random.sample(range(len(sections)), SAMPLE_SIZE)):
        call = sections.loc[row_id]
        print(
            f"\n[{row_id}] {call['symbol']} {call['date']} "
            f"note={call['split_note']} "
            f"segments={call['prepared_remarks_segments']}/"
            f"{call['analyst_questions_segments']}/"
            f"{call['management_answers_segments']}"
        )
        for role in ["analyst", "management"]:
            names = [n for n, r in roles_by_row[row_id].items() if r == role]
            print(f"  Q&A {role}: {', '.join(names) or '-'}")

    print(f"\nSaved sections to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
