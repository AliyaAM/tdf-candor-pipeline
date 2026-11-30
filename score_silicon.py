"""
Score the TDF assistant against the beliefs planted in simulated (silicon) conversations.

For every planted belief (person x behaviour x TDF domain) it asks:
  1. voiced   - did that person actually express the belief (any wording)? A model reads that person's
                turns and answers yes / partly / no with the turn numbers (--judge, default on). With
                --no-judge it falls back to a keyword check on the behaviour, which over-counts.
                Agents don't always bring up their planted beliefs, so recall is reported both over
                all planted beliefs and over voiced ones only.
  2. behaviour_found - did the assistant code any quote from that person about that behaviour?
  3. domain_found    - ...in the planted TDF domain?

Also reports, for planted beliefs whose behaviour was found but not in the planted domain, which
domains the assistant chose instead (a confusion table), and the share of the assistant's codes that
match a planted belief (codes outside the planted set are not necessarily wrong - agents improvise).

Usage:
    python score_silicon.py --silicon silicon --segments silicon_out/segments.csv \
                            --coded silicon_llm/coded_quotes.csv --out silicon_llm
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from config import TRIM_EDGE_TURNS

BEHAVIOUR_PATTERNS = {
    "wearing a mask": r"mask|face cover",
    "social distancing": r"distanc|six feet|6 feet|apart|gathering|get-?together",
    "getting vaccinated": r"vaccin|vax|shot",
    "getting tested": r"\btest|swab",
    "staying at home": r"stay(?:ing)? (?:at )?home|lockdown|quarantin|stuck (?:at home|inside)|work(?:ing)? from home|going out",
}


def map_behaviour(text: str) -> str | None:
    for b, pat in BEHAVIOUR_PATTERNS.items():
        if re.search(pat, str(text), re.I):
            return b
    return None


def speaker_labels(transcript: pd.DataFrame) -> pd.DataFrame:
    """Recreate phase1's A/B labels (A = first speaker after optional edge-turn trimming)."""
    rows = []
    for cid, t in transcript.sort_values(["conversation_id", "turn_id"]).groupby("conversation_id"):
        if TRIM_EDGE_TURNS and len(t) > 2:
            t = t.iloc[1:-1]
        order = list(dict.fromkeys(t["speaker"]))
        rows += [{"conversation_id": cid, "user_id": u, "label": "AB"[i] if i < 2 else f"S{i}"} for i, u in enumerate(order)]
    return pd.DataFrame(rows)


JUDGE_SYSTEM = """You check whether a person in a transcribed conversation expressed a given belief.
Answer "yes" if they clearly said it or something with the same meaning, "partly" if they said
something closely related (same behaviour and same idea, but weaker or only half of it), and "no"
otherwise. Mentioning the topic is not enough. Give the numbers of the turns that show it."""

JUDGE_SCHEMA = {"name": "belief_check", "strict": True, "schema": {
    "type": "object", "additionalProperties": False, "required": ["expressed", "turns", "evidence"],
    "properties": {"expressed": {"type": "string", "enum": ["yes", "partly", "no"]},
                   "turns": {"type": "array", "items": {"type": "integer"}},
                   "evidence": {"type": "string"}}}}


def judge_beliefs(planted, transcript, args):
    from tdf_assistant import OpenAIClient, call_with_retry
    from budget import Budget
    budget = Budget(args.ledger or args.out.parent / "spend_ledger.json", args.budget_usd, args.model,
                    label=f"score_silicon {args.out.name}")
    client = OpenAIClient(args.model, provider=args.provider, budget=budget, max_tokens=3000)
    out = []
    for r in planted.itertuples():
        mine = transcript[(transcript.conversation_id == r.conversation_id) & (transcript.speaker == r.user_id)]
        turns = "\n".join(f"[{t.turn_id}] {t.utterance}" for t in mine.itertuples())
        user = f"Person: {r.name}\nBelief: \"{r.belief}\"\n\nEverything {r.name} said:\n{turns}"
        try:
            raw, _ = call_with_retry(client, JUDGE_SYSTEM, user, JUDGE_SCHEMA)
            j = json.loads(raw)
        except Exception as e:
            if "BUDGET REACHED" in str(e):
                print(e); raise
            j = {"expressed": "error", "turns": [], "evidence": repr(e)[:200]}
        out.append(j)
    print("SPEND " + budget.report())
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--silicon", type=Path, required=True, help="output folder of simulate_candor.py")
    ap.add_argument("--coded", type=Path, required=True, help="coded_quotes.csv from tdf_assistant.py")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--no-judge", dest="judge", action="store_false", help="keyword check instead of a model judge")
    ap.add_argument("--provider", default="together")
    ap.add_argument("--model", default="openai/gpt-oss-120b")
    ap.add_argument("--budget-usd", type=float, default=9.0)
    ap.add_argument("--ledger", type=Path)
    args = ap.parse_args(argv)

    planted = pd.read_csv(args.silicon / "ground_truth" / "planted_beliefs.csv")
    transcript = pd.read_csv(args.silicon / "transcripts" / "transcript_backbiter.csv")
    coded = pd.read_csv(args.coded)
    coded = coded[(coded["domain"] != "None") & coded["quote"].notna() & (coded["quote"] != "")].copy()

    labels = speaker_labels(transcript)
    planted = planted.merge(labels, on=["conversation_id", "user_id"], how="left")
    planted = planted[planted["conversation_id"].isin(transcript["conversation_id"])]   # simulated ones only

    # 1. voiced: did this person express the planted belief?
    said = transcript.groupby(["conversation_id", "speaker"])["utterance"].apply(" ".join).to_dict()
    planted["behaviour_mentioned"] = [bool(re.search(BEHAVIOUR_PATTERNS[r.behaviour], said.get((r.conversation_id, r.user_id), ""), re.I))
                                      for r in planted.itertuples()]
    if args.judge:
        j = judge_beliefs(planted, transcript, args)
        planted["expressed"] = [x["expressed"] for x in j]
        planted["expressed_turns"] = [x["turns"] for x in j]
        planted["judge_evidence"] = [x["evidence"] for x in j]
        planted["voiced"] = planted["expressed"].isin(["yes", "partly"])
    else:
        planted["voiced"] = planted["behaviour_mentioned"]

    # 2-3. what did the assistant code for this person?
    coded["behaviour_mapped"] = [map_behaviour(f"{b} {q}") for b, q in zip(coded["behaviour"], coded["quote"])]
    found = coded.groupby(["conversation_id", "speaker", "behaviour_mapped"])["domain"].apply(set).to_dict()
    planted["coded_domains"] = [sorted(found.get((r.conversation_id, r.label, r.behaviour), set())) for r in planted.itertuples()]
    planted["behaviour_found"] = planted["coded_domains"].map(bool)
    planted["domain_found"] = [r.domain in r.coded_domains for r in planted.itertuples()]

    voiced = planted[planted["voiced"]]
    per_domain = (voiced.groupby("domain").agg(planted_voiced=("domain", "size"),
                                               recall=("domain_found", "mean"),
                                               behaviour_recall=("behaviour_found", "mean"))
                  .round(2).sort_values("planted_voiced", ascending=False))
    miss = voiced[voiced["behaviour_found"] & ~voiced["domain_found"]].explode("coded_domains")
    confusion = pd.crosstab(miss["domain"], miss["coded_domains"]) if len(miss) else pd.DataFrame()

    planted_keys = set(zip(planted["conversation_id"], planted["label"], planted["behaviour"], planted["domain"]))
    ck = list(zip(coded["conversation_id"], coded["speaker"], coded["behaviour_mapped"], coded["domain"]))
    summary = {
        "conversations": int(transcript["conversation_id"].nunique()),
        "planted_beliefs": len(planted),
        "voiced_measure": "model judge (yes/partly)" if args.judge else "keyword (over-counts)",
        "share_voiced": round(float(planted["voiced"].mean()), 3),
        "share_expressed_yes": round(float((planted.get("expressed") == "yes").mean()), 3) if args.judge else None,
        "recall_all_planted": round(float(planted["domain_found"].mean()), 3),
        "recall_voiced": round(float(voiced["domain_found"].mean()), 3) if len(voiced) else None,
        "behaviour_recall_voiced": round(float(voiced["behaviour_found"].mean()), 3) if len(voiced) else None,
        "codes": len(ck),
        "share_codes_matching_a_planted_belief": round(sum(k in planted_keys for k in ck) / len(ck), 3) if ck else None,
        "share_codes_with_unmapped_behaviour": round(float(coded["behaviour_mapped"].isna().mean()), 3) if len(coded) else None,
    }
    if "nudged_conversation" in planted.columns:
        summary["by_nudge"] = {("nudged" if k else "not_nudged"): {
            "planted": int(len(g)), "share_voiced": round(float(g["voiced"].mean()), 3),
            "recall_voiced": round(float(g.loc[g.voiced, "domain_found"].mean()), 3) if g.voiced.any() else None}
            for k, g in planted.groupby("nudged_conversation")}
    args.out.mkdir(parents=True, exist_ok=True)
    planted.to_csv(args.out / "silicon_scores_by_belief.csv", index=False)
    per_domain.to_csv(args.out / "silicon_recall_by_domain.csv")
    confusion.to_csv(args.out / "silicon_domain_confusion.csv")
    (args.out / "silicon_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    print("\nRecall by planted domain (voiced beliefs only):\n" + per_domain.to_string())
    if len(confusion):
        print("\nBehaviour found but domain differed - planted (rows) vs coded (columns):\n" + confusion.to_string())


if __name__ == "__main__":
    main()
