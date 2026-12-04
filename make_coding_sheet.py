"""Make a readable workbook for hand-coding half of the TDF assistant's quotes.

Usage:
    python make_coding_sheet.py --coded out/llm_development/coded_quotes.csv \
        --segments out/annotation_sample.csv --out out/llm_development

Half the quotes (random within each LLM domain, seed 42) go into the workbook for a human
to code into domains and group into belief statements; the other half are written to
handbook_holdout_half.csv and kept aside to test the coding handbook later.
"""
import argparse
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation

from tdf_assistant import DOMAINS

F = "Arial"


def context(row, segs, width=250):
    text = segs.loc[row.segment_id, "text"]
    i = text.find(" ".join(str(row.quote).split()[:4]))
    i = max(i, 0)
    lo, hi = max(0, i - width), i + len(str(row.quote)) + width
    return ("…" if lo else "") + text[lo:hi] + ("…" if hi < len(text) else "")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--coded", required=True, type=Path)
    ap.add_argument("--segments", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    q = pd.read_csv(args.coded).dropna(subset=["quote"]).reset_index(drop=True)
    q["quote_id"] = [f"Q{i + 1:03d}" for i in range(len(q))]
    segs = pd.read_csv(args.segments).set_index("segment_id")

    idx = []
    for _, g in q.groupby("domain"):
        idx += list(g.sample(frac=0.5, random_state=args.seed).index) if len(g) > 1 else list(g.index)
    code = q.loc[idx].sort_values(["behaviour", "domain"]).copy()
    hold = q.drop(idx)
    code["context"] = [context(r, segs) for r in code.itertuples()]
    code.to_csv(args.out / "handbook_coding_half.csv", index=False)
    hold.to_csv(args.out / "handbook_holdout_half.csv", index=False)

    hdr, body = Font(name=F, bold=True, color="FFFFFF"), Font(name=F, size=10)
    hfill = PatternFill("solid", fgColor="305496")
    fill_in = PatternFill("solid", fgColor="FFF2CC")
    exfill = PatternFill("solid", fgColor="E2EFDA")
    wrap, thin = Alignment(wrap_text=True, vertical="top"), Side(style="thin", color="BFBFBF")

    wb = Workbook()
    ins = wb.active
    ins.title = "How to code"
    ws = wb.create_sheet("Code these")
    cols = [("quote_id", 9), ("behaviour (LLM)", 16), ("domain (LLM)", 22), ("quote", 55),
            ("context (A/B = speakers)", 60), ("your_domain", 24), ("LLM domain OK? (Y/N)", 11),
            ("belief_statement (one sentence)", 40), ("belief_group", 14), ("notes", 25)]
    for j, (c, w) in enumerate(cols, 1):
        cell = ws.cell(1, j, c)
        cell.font, cell.fill, cell.alignment = hdr, hfill, wrap
        ws.column_dimensions[cell.column_letter].width = w
    example = ["EXAMPLE", "wearing a mask", "Beliefs about consequences",
               "I wear a mask so I don't give it to my grandma.",
               "A: …I wear a mask so I don't give it to my grandma. B: Yeah, same…",
               "Beliefs about consequences", "Y", "Wearing a mask protects vulnerable family members.",
               "MASK-PROTECT", "Invented example row showing the format"]
    for j, v in enumerate(example, 1):
        c = ws.cell(2, j, v)
        c.font, c.fill, c.alignment = Font(name=F, size=10, italic=True), exfill, wrap
    for i, r in enumerate(code.itertuples(), 3):
        for j, v in enumerate([r.quote_id, r.behaviour, r.domain, r.quote, r.context], 1):
            c = ws.cell(i, j, v)
            c.font, c.alignment = body, wrap
        for j in range(6, 11):
            c = ws.cell(i, j)
            c.fill, c.font, c.alignment = fill_in, body, wrap
        for j in range(1, 11):
            ws.cell(i, j).border = Border(bottom=thin)
    last = 2 + len(code)

    dom = wb.create_sheet("TDF domains")
    for j, h in enumerate(["domain", "definition (Cane et al., 2012)"], 1):
        c = dom.cell(1, j, h)
        c.font, c.fill = hdr, hfill
    for i, (k, v) in enumerate(DOMAINS.items(), 2):
        dom.cell(i, 1, k).font = body
        d = dom.cell(i, 2, v)
        d.font, d.alignment = body, wrap
    dom.cell(len(DOMAINS) + 2, 1, "Not codable").font = body
    dom.column_dimensions["A"].width, dom.column_dimensions["B"].width = 40, 100

    dv = DataValidation(type="list", formula1=f"='TDF domains'!$A$2:$A${len(DOMAINS) + 2}", allow_blank=True)
    yn = DataValidation(type="list", formula1='"Y,N"', allow_blank=True)
    ws.add_data_validation(dv)
    ws.add_data_validation(yn)
    dv.add(f"F3:F{last}")
    yn.add(f"G3:G{last}")
    ws.freeze_panes = "B2"
    ws.auto_filter.ref = f"A1:J{last}"

    lines = [
        "Hand-coding half of the TDF assistant's development-set quotes (CANDOR)", "",
        f"{len(code)} of {len(q)} quotes, chosen at random within each LLM domain (seed {args.seed}). "
        f"The other {len(hold)} are kept aside to test the coding handbook later.",
        "Rows are sorted by behaviour, then by LLM domain, so similar beliefs sit near each other.", "",
        'Fill in only the yellow columns on "Code these":',
        '  your_domain: pick from the list (definitions on "TDF domains"); "Not codable" if it is not a belief about a health behaviour.',
        "  LLM domain OK?: Y or N.",
        "  belief_statement: one sentence, in your words, giving the underlying belief.",
        "  belief_group: a short label reused for every quote with the same underlying belief (same label = same belief).",
        "  notes: anything else, e.g. why a quote is ambiguous, or a rule worth adding to the handbook.", "",
        "The green row is an invented example showing the format.", "",
        "Data: CANDOR Corpus (BetterUp), used under the CANDOR Corpus License. Do not share outside the project team.",
    ]
    for i, line in enumerate(lines, 1):
        c = ins.cell(i, 1, line)
        c.font = Font(name=F, bold=(i == 1), size=12 if i == 1 else 10)
    ins.column_dimensions["A"].width = 130
    out = args.out / "handbook_coding_half.xlsx"
    wb.save(out)
    print(f"{len(code)} quotes to code, {len(hold)} held out -> {out}")


if __name__ == "__main__":
    main()
