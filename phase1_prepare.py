"""
Phase 1 - CANDOR transcripts -> COVID segment table.

Expects the CANDOR "no_media" release layout, one folder per conversation:

    <candor_root>/<conversation_id>/
        metadata.json                      (optional)
        survey.csv                         (optional; pre/post survey rows)
        transcription/transcript_backbiter.csv   (or _audiophile / _cliffhanger)

Outputs (in --out):
    turns.csv           every turn from every conversation (pseudonymised text)
    conversations.csv   one row per conversation: date, n_turns, COVID keyword hits, is_covid flag
    segments.csv        COVID segments: windows of turns around keyword hits, merged when they overlap
    filter_check.csv    50 flagged + 50 unflagged conversations with snippets, for checking the filter by hand

Usage:
    python phase1_prepare.py --candor /path/to/candor --out out/ [--transcript backbiter]
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from config import (COVID_PATTERNS, MIN_KEYWORD_HITS, SEGMENT_WINDOW, MAX_SEGMENT_TURNS, TRIM_EDGE_TURNS,
                    TEXT_COLUMNS, SPEAKER_COLUMNS, START_COLUMNS, DATE_COLUMNS,
                    CHECK_SAMPLE_SIZE, RANDOM_SEED)

COVID_RE = re.compile("|".join(COVID_PATTERNS), flags=re.IGNORECASE)

# --- Pseudonymisation ------------------------------------------------------
# Removes the obvious direct identifiers before any text goes to an external API.
# Names of people and places are NOT reliably caught by regex: run a NER pass
# (e.g. spaCy en_core_web_trf or Presidio) in Colab before Phase 4 - see README.
PII_PATTERNS = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "[EMAIL]"),
    (re.compile(r"https?://\S+|www\.\S+"), "[URL]"),
    (re.compile(r"\b(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}\b"), "[PHONE]"),
    (re.compile(r"\b\d{1,5}\s+\w+\s+(?:street|st|avenue|ave|road|rd|drive|dr|lane|ln|boulevard|blvd)\b", re.I), "[ADDRESS]"),
]


def pseudonymise(text: str, extra_names: list[str] | None = None) -> str:
    if not isinstance(text, str):
        return ""
    for pat, repl in PII_PATTERNS:
        text = pat.sub(repl, text)
    for name in extra_names or []:
        text = re.sub(rf"\b{re.escape(name)}\b", "[NAME]", text, flags=re.IGNORECASE)
    return text


# --- Loading ---------------------------------------------------------------
def _pick(df: pd.DataFrame, candidates: list[str], what: str, required=True):
    for c in candidates:
        if c in df.columns:
            return c
    if required:
        raise KeyError(f"No {what} column found. Looked for {candidates}; file has {list(df.columns)}. "
                       f"Add the right name to config.py.")
    return None


def load_conversation(folder: Path, transcript: str) -> tuple[pd.DataFrame, dict] | None:
    tpath = folder / "transcription" / f"transcript_{transcript}.csv"
    if not tpath.exists():
        return None
    t = pd.read_csv(tpath)
    text_col = _pick(t, TEXT_COLUMNS, "text")
    spk_col = _pick(t, SPEAKER_COLUMNS, "speaker")
    start_col = _pick(t, START_COLUMNS, "start time", required=False)

    turns = pd.DataFrame({
        "conversation_id": folder.name,
        "turn_index": range(len(t)),
        "speaker_id": t[spk_col].astype(str),
        "start_s": t[start_col] if start_col else pd.NA,
        "text": t[text_col].fillna("").astype(str),
    })

    meta = {"conversation_id": folder.name, "date": pd.NaT}
    # Date: survey.csv first, then metadata.json
    spath = folder / "survey.csv"
    if spath.exists():
        s = pd.read_csv(spath)
        dcol = _pick(s, DATE_COLUMNS, "date", required=False)
        if dcol:
            meta["date"] = pd.to_datetime(s[dcol], errors="coerce").min()
    mpath = folder / "metadata.json"
    if pd.isna(meta["date"]) and mpath.exists():
        try:
            m = json.loads(mpath.read_text())
            for k in DATE_COLUMNS:
                if k in m:
                    meta["date"] = pd.to_datetime(m[k], errors="coerce")
                    break
        except json.JSONDecodeError:
            pass
    return turns, meta


def _read_table(base: Path):
    """Read <base>.parquet if present, else <base>.csv (CANDOR v1.1 ships both)."""
    pq, csv = base.with_suffix(".parquet"), base.with_suffix(".csv")
    if pq.exists():
        try:
            return pd.read_parquet(pq)
        except ImportError:                       # no pyarrow/fastparquet: use the CSV copy
            if not csv.exists():
                raise
    if csv.exists():
        return pd.read_csv(csv, keep_default_na=False, na_values=[""])
    return None


def iter_conversations(root: Path, transcript: str, limit=None):
    """Yield (turns, meta) for each conversation.

    Supports both layouts:
      v1.1 Hugging Face (betterup/candor-tabular): whole-corpus tables
          transcripts/transcript_<model>.parquet|csv  and  surveys/survey.parquet|csv
      v1.0 / no_media.zip: one folder per conversation
    """
    table = _read_table(root / "transcripts" / f"transcript_{transcript}")
    if table is not None:
        text_col = _pick(table, TEXT_COLUMNS, "text")
        spk_col = _pick(table, SPEAKER_COLUMNS, "speaker")
        start_col = _pick(table, START_COLUMNS, "start time", required=False)
        if "is_primary" in table.columns:          # NaturalTurn: keep speaker turns, drop listener rows
            table = table[table["is_primary"].astype(str).str.lower().isin(["true", "1"])]
        dates = {}
        survey = _read_table(root / "surveys" / "survey")
        if survey is not None:
            dcol = _pick(survey, DATE_COLUMNS, "date", required=False)
            if dcol:
                dates = (survey.assign(_d=pd.to_datetime(survey[dcol], errors="coerce"))
                         .groupby("conversation_id")["_d"].min().to_dict())
            else:
                print(f"! No date column found in surveys/survey (columns: {list(survey.columns)[:40]}...). "
                      "Add the right name to DATE_COLUMNS in config.py.")
        sort_cols = ["conversation_id"] + (["turn_id"] if "turn_id" in table.columns else [])
        for n, (cid, t) in enumerate(table.sort_values(sort_cols).groupby("conversation_id", sort=False)):
            if limit and n >= limit:
                break
            turns = pd.DataFrame({
                "conversation_id": cid,
                "turn_index": range(len(t)),
                "speaker_id": t[spk_col].astype(str).values,
                "start_s": t[start_col].values if start_col else pd.NA,
                "text": t[text_col].fillna("").astype(str).str.replace(r"<<|>>", "", regex=True).values,
            })
            yield turns, {"conversation_id": cid, "date": dates.get(cid, pd.NaT)}
        return

    folders = sorted(p for p in root.iterdir() if p.is_dir())[:limit]
    for f in folders:
        loaded = load_conversation(f, transcript)
        if loaded is not None:
            yield loaded


# --- Segmenting ------------------------------------------------------------
def make_segments(turns: pd.DataFrame, window: int) -> pd.DataFrame:
    """Take `window` turns either side of each keyword turn; merge windows that touch."""
    hits = turns.index[turns["covid_hits"] > 0].tolist()
    if not hits:
        return pd.DataFrame()
    spans = []
    for h in hits:
        lo, hi = max(0, h - window), min(len(turns) - 1, h + window)
        if spans and lo <= spans[-1][1] + 1:
            spans[-1][1] = max(spans[-1][1], hi)
        else:
            spans.append([lo, hi])
    # Long merged spans are cut into pieces of at most MAX_SEGMENT_TURNS, so a segment stays quote-sized
    capped = []
    for lo, hi in spans:
        for s in range(lo, hi + 1, MAX_SEGMENT_TURNS):
            capped.append((s, min(hi, s + MAX_SEGMENT_TURNS - 1)))
    rows = []
    for i, (lo, hi) in enumerate(capped):
        chunk = turns.iloc[lo:hi + 1]
        rows.append({
            "segment_id": f"{turns['conversation_id'].iat[0]}_s{i:02d}",
            "conversation_id": turns["conversation_id"].iat[0],
            "first_turn": int(lo),
            "last_turn": int(hi),
            "n_turns": int(hi - lo + 1),
            "keyword_hits": int(chunk["covid_hits"].sum()),
            "keywords": ", ".join(sorted({k.lower() for txt in chunk["text"] for k in COVID_RE.findall(txt)})),
            # Speaker labels A/B keep who-said-what without exposing participant IDs
            "text": "\n".join(f"{r.speaker_label}: {r.text}" for r in chunk.itertuples()),
        })
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--candor", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--transcript", default="backbiter", choices=["backbiter", "audiophile", "cliffhanger"])
    ap.add_argument("--window", type=int, default=SEGMENT_WINDOW)
    ap.add_argument("--limit", type=int, default=None, help="only the first N conversations (for a quick test)")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    all_turns, convs, segs = [], [], []
    skipped = 0
    for turns, meta in iter_conversations(args.candor, args.transcript, args.limit):
        # CANDOR's first/last turns can hold pre-join or post-call audio (dataset card advice): drop them
        if TRIM_EDGE_TURNS and len(turns) > 2:
            turns = turns.iloc[1:-1].reset_index(drop=True)
        # Speaker A = first to speak; IDs are dropped from the text outputs
        order = list(dict.fromkeys(turns["speaker_id"]))
        turns["speaker_label"] = turns["speaker_id"].map({s: "AB"[i] if i < 2 else f"S{i}" for i, s in enumerate(order)})
        turns["text"] = turns["text"].map(pseudonymise)
        turns["covid_hits"] = turns["text"].map(lambda x: len(COVID_RE.findall(x)))

        n_hits = int(turns["covid_hits"].sum())
        meta.update(n_turns=len(turns), n_words=int(turns["text"].str.split().str.len().sum()),
                    covid_hits=n_hits, is_covid=n_hits >= MIN_KEYWORD_HITS)
        convs.append(meta)
        all_turns.append(turns)
        if meta["is_covid"]:
            s = make_segments(turns.reset_index(drop=True), args.window)
            if len(s):
                s["date"] = meta["date"]
                segs.append(s)

    turns_df = pd.concat(all_turns, ignore_index=True) if all_turns else pd.DataFrame()
    conv_df = pd.DataFrame(convs)
    seg_df = pd.concat(segs, ignore_index=True) if segs else pd.DataFrame(columns=[
        "segment_id", "conversation_id", "first_turn", "last_turn", "n_turns", "keyword_hits", "keywords", "text", "date"])
    if len(conv_df):
        conv_df["month"] = pd.to_datetime(conv_df["date"]).dt.to_period("M").astype(str)
    if len(seg_df):
        seg_df["month"] = pd.to_datetime(seg_df["date"]).dt.to_period("M").astype(str)

    turns_df.drop(columns=["speaker_id"], errors="ignore").to_csv(args.out / "turns.csv", index=False)
    conv_df.to_csv(args.out / "conversations.csv", index=False)
    seg_df.to_csv(args.out / "segments.csv", index=False)

    # Hand-check sample for the keyword filter (step 4 of Phase 1)
    rng = RANDOM_SEED
    flagged = conv_df[conv_df.is_covid].sample(min(CHECK_SAMPLE_SIZE, conv_df.is_covid.sum()), random_state=rng)
    unflagged = conv_df[~conv_df.is_covid].sample(min(CHECK_SAMPLE_SIZE, (~conv_df.is_covid).sum()), random_state=rng)
    check = pd.concat([flagged, unflagged])
    snippets = (turns_df.groupby("conversation_id")["text"]
                .apply(lambda t: " | ".join(t.iloc[::max(1, len(t) // 8)].str[:120])))
    check = check.merge(snippets.rename("sample_text"), left_on="conversation_id", right_index=True, how="left")
    check["really_about_covid (fill in Y/N)"] = ""
    check.to_csv(args.out / "filter_check.csv", index=False)

    print(f"Conversations read: {len(conv_df)} (skipped {skipped} without a {args.transcript} transcript)")
    if len(conv_df):
        print(f"COVID conversations: {int(conv_df.is_covid.sum())} ({conv_df.is_covid.mean():.0%})")
    print(f"COVID segments: {len(seg_df)}")
    if len(seg_df):
        print("Segments per month:\n" + seg_df.groupby("month").size().to_string())
    print(f"Wrote turns.csv, conversations.csv, segments.csv, filter_check.csv to {args.out}")


if __name__ == "__main__":
    main()
