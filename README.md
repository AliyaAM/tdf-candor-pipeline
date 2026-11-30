# TDF assistant × CANDOR — pipeline, Phases 1–2

Code for the first two phases of the analysis plan, plus the set-up for Phase 3.

| File | What it does |
| --- | --- |
| `config.py` | All settings: COVID keywords, segment size, number of topics, annotation split |
| `phase1_prepare.py` | Reads CANDOR transcripts, flags COVID conversations, cuts them into segments, strips obvious identifiers |
| `phase2_topics.py` | Topic modelling of the segments, topics by month, and the stratified annotation sample for Phase 3 |
| `tdf_assistant.py` | Phase 4: the TDF assistant, rebuilt from `tdf_assistant.ipynb` (see the top of the file for what changed) |
| `simulate_candor.py` | Simulated (silicon) CANDOR conversations with Concordia generative agents, with planted beliefs as ground truth |
| `silicon_quality.py` | Free checks on simulated transcripts: turn counts, words per turn, invented actions, topic loops |
| `score_silicon.py` | Scores the TDF assistant against the planted beliefs |
| `make_fake_candor.py` | Builds a small **fake** corpus in the CANDOR layout so you can test the code before the real data arrives |
| `run_in_colab.ipynb` | Runs everything in Colab with your Google Drive |

## Run it

```bash
# test on fake data
python make_fake_candor.py fake_candor
python phase1_prepare.py --candor fake_candor --out out
python phase2_topics.py --out out

# real data: CANDOR v1.1 from Hugging Face (after your access is approved)
hf download betterup/candor-tabular --repo-type dataset \
  --include "transcripts/transcript_backbiter.parquet" "surveys/survey.parquet" "docs/data_dictionary/*" --local-dir candor
python phase1_prepare.py --candor candor --out out --transcript backbiter
pip install bertopic sentence-transformers   # optional, better topics
python phase2_topics.py --out out
```

## What comes out

| File | Use |
| --- | --- |
| `conversations.csv` | One row per conversation: date, words, COVID keyword hits, `is_covid` |
| `filter_check.csv` | 50 flagged + 50 unflagged conversations. Fill in the Y/N column, then add missed terms to `COVID_PATTERNS` |
| `segments.csv` | COVID segments (≤ 12 turns, speakers shown as A/B) — the unit the coders and the TDF assistant work on |
| `topics.csv` | Topics with top words and examples. Fill in a label for each |
| `topic_by_month.csv` / `.png` | How COVID topics change from January to November 2020 |
| `annotation_sample.csv` | 300 segments across topic × month, split **by conversation** into development (20%), calibration (30%) and test (50%), with empty coder columns |

## Things the code assumes — check against the real files

- Both CANDOR layouts work: the v1.1 whole-corpus tables (`transcripts/transcript_<model>.parquet`, `surveys/survey.parquet`) and the older one-folder-per-conversation layout. `--transcript natural_turn` also works (listener rows are dropped).
- The first and last turn of each conversation are dropped by default, as the dataset card advises (they can hold audio from before or after the call). Set `TRIM_EDGE_TURNS = False` to keep them.
- The conversation date comes from the survey table. I couldn't see its column names before access; if the script warns that no date column was found, look in `docs/data_dictionary/` and add the name to `DATE_COLUMNS`.
- **Pseudonymisation is partial.** It removes emails, URLs, phone numbers and street addresses, and replaces participant IDs with A/B. It does not catch people's or place names. Run a named-entity pass (e.g. Microsoft Presidio or spaCy) on `segments.csv` before sending any text to an external LLM in Phase 4, and check this fits the CANDOR data-use agreement.

## Phase 4: the TDF assistant

```bash
export TOGETHER_API_KEY=...      # Colab: Secrets panel; Together AI is the default (--provider openai for OpenAI)
python tdf_assistant.py --segments out/annotation_sample.csv --set calibration --out out/llm_cal --dry-run   # see the prompt
python tdf_assistant.py --segments out/annotation_sample.csv --set calibration --out out/llm_cal              # code it
python tdf_assistant.py --out out/llm_cal --beliefs                                                         # belief statements
```

Outputs: `coded_quotes.csv` (one row per quote: segment, speaker A/B, verbatim quote, behaviour, domain, reason, `quote_verbatim` check), `belief_statements.csv`, the exact prompt (`prompt_<hash>.txt`) and a run log (model, settings, token counts, failures).

- Tune prompts on `--set calibration` only. Run `--set test` once, after the prompt is frozen.
- `--codebook codebook.csv` (columns `quote, domain, behaviour`) swaps the clinician examples for your own CANDOR examples from the development set.
- `--allow-multiple` lets one quote take several domains; the default follows the one-domain-per-quote rule.
- `--transcripts "txt/*.txt"` codes plain-text interview transcripts instead of CANDOR segments. A turn starts at a `Name:` line (also `**Name:**`). Lines without a label continue that turn. Text before the first label (a title or scenario description) is skipped. Interviewer turns (`--interviewer-labels`, default Researcher, Interviewer, Facilitator, Moderator, Q, Int, I) are shown to the model as context but never coded. The script prints each file's speakers and roles, so check that list on the first run.
- `--context` sets the one-paragraph description of the data in the prompt: `candor`, `interview`, or your own sentence.
- `--mock` runs with a fake offline model, to test without spending API credit.

## Not built yet

Phase 5 (kappa, F1, confusion matrix, theme overlap, run-to-run stability). It needs the human-coded test set from Phase 3.

## Silicon CANDOR (simulated participants)

`simulate_candor.py` uses Concordia (Google DeepMind, tested against v2.4.0, commit d7da449 of 19 Nov 2026) to simulate video calls between two US strangers in a chosen month of 2020. Each person gets a profile (age 19–66, state, job, education, politics, household, hobbies, conversational style), the COVID situation that month as shared memories, and 1–3 **planted beliefs** about COVID behaviours, each tied to a TDF domain (e.g. *getting tested · Environmental context and resources · "The nearest testing site is an hour away"*). Nobody is told to talk about COVID.

The output uses the CANDOR v1.1 layout, so the same pipeline runs on it. `score_silicon.py` then reports how many planted beliefs were voiced, and how many the assistant recovered in the right domain.

```bash
export TOGETHER_API_KEY=...
pip install "gdm-concordia[together] @ git+https://github.com/google-deepmind/concordia@d7da449" openai sentence-transformers
python simulate_candor.py --out silicon --n 5 --turns 40          # start small
python phase1_prepare.py --candor silicon --out silicon/out
python tdf_assistant.py --segments silicon/out/segments.csv --out silicon/llm
python score_silicon.py --silicon silicon --coded silicon/llm/coded_quotes.csv --out silicon/llm
```

- `--turns` is speaking turns; a real CANDOR call has ~275 (Backbiter). Cost grows with turns: Concordia's conversational agent makes several model calls per turn.
- `--months 4 5 6` restricts the months; `--beliefs-per-person` sets how many beliefs are planted.
- `--formative-memories` lets Concordia invent childhood memories for each person (richer, many more calls).
- `--mock` tests the plumbing offline.
- Ground truth is only as good as its uptake: check `share_voiced` before reading recall.

## Model provider

Both `simulate_candor.py` and `tdf_assistant.py` default to **Together AI** with `openai/gpt-oss-120b` (key in `TOGETHER_API_KEY`). Change with `--model` (any Together model string, e.g. `deepseek-ai/DeepSeek-V4-Flash-0731`) or switch to OpenAI with `--provider openai --model gpt-4o-mini`. If a model rejects JSON-schema output, the assistant falls back to JSON mode and says so. Record the exact model string in the methods section; the run logs save it.

## Spending cap

`simulate_candor.py`, `tdf_assistant.py` and `score_silicon.py` record the real token usage of every API call in one ledger (`--ledger`, e.g. `tdf_out/spend_ledger.json`) priced from `budget.PRICES`, and stop before `--budget-usd` (default $9) is reached. The simulation also skips starting a batch it can't afford, based on what the previous batch cost. Re-running resumes; raising `--budget-usd` lets a stopped run continue.
