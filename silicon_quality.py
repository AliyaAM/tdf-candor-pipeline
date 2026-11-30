"""
Quality checks for simulated (silicon) CANDOR transcripts - no API calls, free to run.

Checks the goal's data criteria:
  * number of conversations, turns per conversation (each >= --min-turns)
  * median words per turn (<= --max-median-words)
  * invented actions: turns where a speaker claims to do something impossible on a video call
    (send/share a link or photo, look something up, message/forward/email during the call)
  * runaway topic loops: in any window of --loop-window consecutive turns, the share of turns that
    contain the window's most frequent specific word (generic words excluded). Flagged above
    --loop-threshold (default: one word in >= 60% of 14 consecutive turns). Calibrated on run 1, where
    4 of 5 conversations visibly looped (a podcast mystery, beer pairings, guitar pedals, an owl).
  * echoing: share of turns that repeat >= 60% of the previous turn's content words

Writes <silicon>/quality_report.json and prints a pass/fail line for each criterion.

    python silicon_quality.py --silicon tdf_out/silicon_v2
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

INVENTED = re.compile(
    r"\b(?:i(?:'| wi)ll|let me|i'm going to|i can)\s+(?:just\s+)?(?:send|share|forward|email|text|dm|message|"
    r"pull (?:it |that )?up|look (?:it |that )?up|google|check (?:the|that|their) (?:post|link|site|page|comments)|"
    r"screenshot|drop (?:you )?(?:a|the) link)|\b(?:here'?s|sending you) (?:the|a) (?:link|photo|pic|screenshot)\b|"
    r"\bi just (?:checked|looked up|pulled up|googled)\b", re.I)
STOP = set("""a an the and or but so of to in on at for with from by about as is are was were be been being am i
you he she it we they me him her us them my your his our their this that these those there here what which who
whom whose when where why how not no yes yeah just like really very so too also then than if do does did have
has had can could would should will shall may might must oh um uh ok okay well know think mean get got gonna
lot one some any all more most out up down over into off again still even back much many thing things kind sort
going go its it's i'm you're that's don't i've i'll can't didn't isn't there's what's""".split())


def content_words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z']+", text.lower()) if w not in STOP and len(w) > 2]


GENERIC = set("""feel love maybe sounds sound great nice cool actually pretty little sure time day days way good right
make made want try trying tried see seen say said tell people guess first last next new old big bit usually always
never ever something anything everything someone favorite fun interesting awesome totally definitely probably
honestly especially lately now today week weekend year years spot stuff place work home""".split())


def max_topic_share(turns: list[str], window: int) -> tuple[float, str]:
    """Highest share of turns, in any window of consecutive turns, that mention the window's top specific word."""
    best, word = 0.0, ""
    for i in range(0, max(1, len(turns) - window + 1)):
        sets = [{w for w in content_words(t) if w not in GENERIC} for t in turns[i:i + window]]
        c = Counter(w for s in sets for w in s)
        if not c:
            continue
        w, n = c.most_common(1)[0]
        if n / len(sets) > best:
            best, word = n / len(sets), w
    return best, word


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--silicon", type=Path, required=True)
    ap.add_argument("--min-conversations", type=int, default=10)
    ap.add_argument("--min-turns", type=int, default=30)
    ap.add_argument("--max-median-words", type=float, default=30)
    ap.add_argument("--loop-window", type=int, default=14)
    ap.add_argument("--loop-threshold", type=float, default=0.6)
    args = ap.parse_args(argv)

    t = pd.read_csv(args.silicon / "transcripts" / "transcript_backbiter.csv")
    t["n_words"] = t["utterance"].fillna("").str.split().str.len()
    rows = []
    for cid, g in t.sort_values(["conversation_id", "turn_id"]).groupby("conversation_id"):
        utt = g["utterance"].fillna("").tolist()
        invented = [u for u in utt if INVENTED.search(u)]
        share, word = max_topic_share(utt, args.loop_window)
        echo = 0
        for a, b in zip(utt, utt[1:]):
            ca, cb = set(content_words(a)), set(content_words(b))
            if cb and len(ca & cb) / len(cb) >= 0.6:
                echo += 1
        rows.append({"conversation_id": cid, "turns": len(g), "median_words": float(g["n_words"].median()),
                     "invented_action_turns": len(invented), "invented_examples": " | ".join(invented[:2])[:300],
                     "max_topic_share": round(share, 3), "loop_word": word,
                     "echo_share": round(echo / max(1, len(utt) - 1), 3)})
    per = pd.DataFrame(rows)
    per["loop_flag"] = per["max_topic_share"] > args.loop_threshold

    checks = {
        "conversations": (len(per) >= args.min_conversations, f"{len(per)} (need >= {args.min_conversations})"),
        "turns_per_conversation": (bool((per["turns"] >= args.min_turns).all()),
                                   f"min {per['turns'].min()} (need >= {args.min_turns})"),
        "median_words_per_turn": (float(t["n_words"].median()) <= args.max_median_words,
                                  f"{t['n_words'].median():.0f} (need <= {args.max_median_words:.0f})"),
        "invented_actions": (int(per["invented_action_turns"].sum()) == 0,
                             f"{int(per['invented_action_turns'].sum())} turns in {int((per['invented_action_turns'] > 0).sum())} conversations"),
        "topic_loops": (int(per["loop_flag"].sum()) == 0,
                        f"{int(per['loop_flag'].sum())} of {len(per)} conversations keep one word in >{args.loop_threshold:.0%} of {args.loop_window} straight turns"),
    }
    report = {"silicon": str(args.silicon), "checks": {k: {"pass": bool(v[0]), "value": v[1]} for k, v in checks.items()},
              "echo_share_mean": round(float(per["echo_share"].mean()), 3), "per_conversation": per.to_dict("records")}
    (args.silicon / "quality_report.json").write_text(json.dumps(report, indent=1, default=str))
    for k, (ok, v) in checks.items():
        print(f"{'PASS' if ok else 'FAIL'}  {k}: {v}")
    print(f"      mean echo share: {report['echo_share_mean']:.0%} of turns repeat most of the previous turn's content words")
    print(per[["conversation_id", "turns", "median_words", "invented_action_turns", "max_topic_share", "loop_word", "echo_share"]]
          .assign(conversation_id=lambda d: d.conversation_id.str[:8]).to_string(index=False))


if __name__ == "__main__":
    main()
