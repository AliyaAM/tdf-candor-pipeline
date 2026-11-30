"""
TDF assistant - Phase 4. Codes CANDOR segments into the 14 Theoretical Domains Framework domains.

Rebuilt from tdf_assistant.ipynb. What changed, and why:
  * Output is structured JSON, checked against a schema: one record per verbatim quote with
    speaker, behaviour, domain and a one-line reason. The old notebook parsed free text by
    splitting on "Domain: ", and 21 of the 86 rows in its saved output had broken labels
    (markdown, preamble text, misspelled domain names). It also stored the whole utterance,
    not the quote, so quote-level agreement with human coders could not be computed.
  * Domains are restricted to the 14 canonical names (+ "None"), with short definitions in the prompt.
  * Every quote is checked against the segment text (`quote_verbatim`); paraphrased quotes are flagged.
  * Health behaviours are identified first, then each quote is tied to a behaviour (plan to-do:
    "check which behaviours participants mention and how they talk about them").
  * Few-shot examples: the original 14 clinician quotes (typos fixed) by default, or your own
    codebook from Phase 3 (`--codebook`), which is what the plan calls for.
  * Reproducible: temperature 0, fixed seed, the prompt's SHA-256 and the model name logged
    with every run; the API key is read from the environment, never written in the code.
  * Robust batch running: bounded parallelism, retries with backoff on rate limits and errors,
    and resume - segments already coded are skipped if the run is interrupted.
  * Belief statements (`--beliefs`): quotes grouped by behaviour x domain and summarised,
    with counts, mirroring the human TDF procedure.

Usage:
    export TOGETHER_API_KEY=...          # or Colab: userdata.get('TOGETHER_API_KEY'); --provider openai for OpenAI
    python tdf_assistant.py --segments out/annotation_sample.csv --set calibration --out out/llm
    python tdf_assistant.py --segments out/segments.csv --out out/llm_all --codebook codebook.csv
    python tdf_assistant.py --out out/llm --beliefs          # belief statements from coded quotes
    python tdf_assistant.py --transcripts "txt/*.txt" --out out/interviews   # plain-text interview transcripts
        (speaker turns start "Name:"; unlabelled lines continue the turn; text before the first label is
         skipped as preamble; interviewer turns - Researcher/Interviewer/... - are context, never coded)
    python tdf_assistant.py --segments ... --out ... --dry-run   # print the prompt, call nothing
"""
from __future__ import annotations

import argparse
import glob
import datetime as dt
import hashlib
import json
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

# --------------------------------------------------------------------------- domains
# Definitions: Cane, O'Connor & Michie (2012), Implementation Science 7:37 (Table 3).
DOMAINS = {
    "Knowledge": "An awareness of the existence of something.",
    "Skills": "An ability or proficiency acquired through practice.",
    "Social/professional role and identity": "A coherent set of behaviours and displayed personal qualities of an individual in a social or work setting.",
    "Beliefs about capabilities": "Acceptance of the truth, reality or validity about an ability, talent or facility that a person can put to constructive use.",
    "Optimism": "The confidence that things will happen for the best or that desired goals will be attained.",
    "Beliefs about consequences": "Acceptance of the truth, reality or validity about outcomes of a behaviour in a given situation.",
    "Reinforcement": "Increasing the probability of a response by arranging a dependent relationship, or contingency, between the response and a given stimulus.",
    "Intentions": "A conscious decision to perform a behaviour or a resolve to act in a certain way.",
    "Goals": "Mental representations of outcomes or end states that an individual wants to achieve.",
    "Memory, attention and decision processes": "The ability to retain information, focus selectively on aspects of the environment and choose between two or more alternatives.",
    "Environmental context and resources": "Any circumstance of a person's situation or environment that discourages or encourages the development of skills and abilities, independence, social competence and adaptive behaviour.",
    "Social influences": "Those interpersonal processes that can cause individuals to change their thoughts, feelings or behaviours.",
    "Emotion": "A complex reaction pattern, involving experiential, behavioural and physiological elements, by which the individual attempts to deal with a personally significant matter or event.",
    "Behavioural regulation": "Anything aimed at managing or changing objectively observed or measured actions.",
}
NONE_LABEL = "None"
ALIASES = {  # spellings seen in the old notebook's output -> canonical
    "environment context and resources": "Environmental context and resources",
    "environmental contextand resources": "Environmental context and resources",
    "behavioral regulation": "Behavioural regulation",
    "behaviour regulation": "Behavioural regulation",
    "memory, attention, and decision processes": "Memory, attention and decision processes",
}


def canonical_domain(label: str) -> str:
    s = re.sub(r"[*\"`]", "", str(label)).strip()
    low = s.lower()
    for d in list(DOMAINS) + [NONE_LABEL]:
        if low == d.lower():
            return d
    return ALIASES.get(low, s)


# --------------------------------------------------------------------------- prompt
SYSTEM_TEMPLATE = """You are a health psychologist who specialises in qualitative research methods. \
You annotate transcribed conversations using the Theoretical Domains Framework (TDF). \
The TDF was developed by behavioural scientists and implementation researchers, who grouped \
constructs from 33 behaviour change theories into 14 domains, to identify the barriers to and \
enablers of a behaviour.

{context}

Your task:
1. List the HEALTH behaviours the speakers talk about doing, not doing, or wanting to do. Only \
behaviours that affect health or the spread of illness count; hobbies, chores and work tasks do not \
(cleaning fishing gear is not a health behaviour; disinfecting surfaces is). Name each behaviour with \
one of these labels: {behaviour_list}. Use "other: <short name>" only if none fits. If there are none, \
return an empty list.
2. Extract every quote in which a speaker expresses a belief, experience or circumstance that \
influences one of those behaviours. Copy each quote EXACTLY as it appears in the segment, \
without the speaker label. Each quote should cover one idea (monothematic): split longer passages.
3. Assign each quote to {assign_rule} of the 14 TDF domains below, and give a one-sentence reason.

The 14 TDF domains and their definitions:
{domain_list}

Rules:
- Use the domain names exactly as written above.
- {overlap_rule}
- Only code what the speakers themselves say about their own or others' behaviour. Do not infer \
beyond the text.
- Do not code questions unless they state a belief, and do not code quotes about non-health behaviours.
- Lines marked [CONTEXT - DO NOT CODE] (for example an interviewer's question) are there only to \
help you understand the answer. Never quote or code them.
- If a segment mentions a topic only in passing, with nothing about a behaviour, return no quotes.

Examples of quotes coded into domains:
{examples}"""


def default_examples() -> list[dict]:
    """The 14 examples from the original notebook, with domain names and typos fixed.
    They come from interviews with health professionals; replace them with CANDOR examples
    from your Phase 3 development set (--codebook) as soon as you have them."""
    return [
        {"quote": "You educate the patients on, you know, safety awareness between hot, cold and sharp objects and what not, but in terms of rehabilitation... I'm just not aware of what to do.", "domain": "Knowledge"},
        {"quote": "I think a lot of it is to do with the training. I was talking to a few junior doctors in respiratory and a lot of them haven't even heard about the training package on the website, but they're putting tubes down.", "domain": "Skills"},
        {"quote": "A sense that I was not a medical professional, and this might be out of my realm of service.", "domain": "Social/professional role and identity"},
        {"quote": "I think there might also be an issue with confidence.", "domain": "Beliefs about capabilities"},
        {"quote": "I feel a mix of excitement and scepticism, to be honest.", "domain": "Optimism"},
        {"quote": "Because my credibility, you know, if I start saying smoking increases your risk of lung cancer and I'm standing there as a skin cancer specialist nurse, I think it all just turns into a bit of a blah blah blah.", "domain": "Beliefs about consequences"},
        {"quote": "I think everyone's very happy to do things if they feel the patient is going to get a better outcome from it, and I think that's one of the biggest drivers.", "domain": "Reinforcement"},
        {"quote": "I'm keen to apply it more broadly, I guess, across the board rather than just the ones that are really severe.", "domain": "Intentions"},
        {"quote": "There's so many other things we need to look at, like home assessments and other functions and mobility, so yeah, it's a bit low on the priority list.", "domain": "Goals"},
        {"quote": "When you're doing risk assessments, just those few seconds away where you're looking at the computer or typing, you miss moments with the patient where they might open up.", "domain": "Memory, attention and decision processes"},
        {"quote": "I think time constraints from an inpatient point of view, because everyone is so stretched; they feel that they have to just treat what's in front of them in the time that they have.", "domain": "Environmental context and resources"},
        {"quote": "If my boss told me to do one it would be very difficult for me not to... they'd be like 'I said get a chest x-ray', you'd be like 'oh alright'.", "domain": "Social influences"},
        {"quote": "I think the nurses are still quite anxious because it's so big; they just want to know that it's in the right place.", "domain": "Emotion"},
        {"quote": "I did some reading up on this immediately, because I felt that was a gap in my knowledge, and now it's something that I do mention to couples.", "domain": "Behavioural regulation"},
    ]


def load_codebook(path: Path, per_domain: int = 3, seed: int = 42) -> list[dict]:
    """Codebook CSV with columns quote, domain [, behaviour]. Up to `per_domain` examples per domain."""
    cb = pd.read_csv(path)
    missing = {"quote", "domain"} - set(cb.columns)
    if missing:
        raise SystemExit(f"Codebook {path} needs columns quote, domain (missing {missing})")
    cb["domain"] = cb["domain"].map(canonical_domain)
    bad = set(cb["domain"]) - set(DOMAINS) - {NONE_LABEL}
    if bad:
        raise SystemExit(f"Codebook has unknown domains: {bad}")
    cb = cb.sample(frac=1, random_state=seed).groupby("domain").head(per_domain).sort_values("domain")
    return cb.to_dict("records")


CONTEXTS = {
    "candor": ("The text you receive is a segment of an unscripted video call between two adult strangers "
               "in the United States, recorded in 2020. The speakers are labelled A and B. Nobody asked them "
               "about health; they chose what to talk about."),
    "interview": ("The text you receive is one answer from a transcribed semi-structured research interview "
                  "about health behaviour. The interviewer's question, if shown, is marked "
                  "[CONTEXT - DO NOT CODE]. Code only what the participant says."),
}


# --------------------------------------------------------------------------- generic transcripts
SPEAKER_LINE = re.compile(r"^\s*\**\s*([A-Z][\w .'-]{0,40}?)\s*\**\s*:\s*\**\s*(.*)$")
DEFAULT_INTERVIEWER_LABELS = ("researcher", "interviewer", "facilitator", "moderator", "q", "int", "i")


def parse_transcript(text: str, interviewer_labels=DEFAULT_INTERVIEWER_LABELS,
                     participant_labels=None) -> tuple[list[dict], str]:
    """Split a plain-text transcript into speaker turns.

    - A turn starts at a line beginning "Name:" (also **Name:**). Lines without a label continue
      the previous speaker's turn, so a multi-paragraph answer stays together.
    - Text before the first speaker label (a title, consent note or scenario description) is
      returned separately as the preamble and is never coded.
    - Every turn is kept and tagged with its role; nothing is skipped by position. Interviewer
      turns become context for the next participant answer, and are not coded.
    - participant_labels: optionally list the participant names; anything else is then treated
      as a non-participant. Otherwise every speaker not in interviewer_labels is a participant.
    Returns (turns, preamble).
    """
    interviewer = {s.lower() for s in interviewer_labels}
    participants = {s.lower() for s in participant_labels} if participant_labels else None
    turns, preamble, current = [], [], None
    for raw in text.replace("\r\n", "\n").split("\n"):
        line = raw.strip()
        if not line:
            continue
        m = SPEAKER_LINE.match(line)
        # a label must look like a name: few words, not a sentence that happens to contain a colon
        if m and len(m.group(1).split()) <= 4:
            spk = m.group(1).strip()
            role = ("interviewer" if spk.lower() in interviewer else
                    "participant" if participants is None or spk.lower() in participants else "other")
            current = {"speaker": spk, "role": role, "text": m.group(2).strip()}
            turns.append(current)
        elif current is None:
            preamble.append(line)
        else:
            current["text"] = (current["text"] + "\n" + line).strip()
    return [t for t in turns if t["text"]], "\n".join(preamble)


def transcripts_to_segments(paths: list[Path], **kw) -> pd.DataFrame:
    """One segment per participant answer, with the preceding interviewer question as context."""
    rows = []
    for p in paths:
        turns, preamble = parse_transcript(p.read_text(encoding="utf-8", errors="replace"), **kw)
        speakers = pd.Series([f"{t['speaker']} ({t['role']})" for t in turns]).value_counts().to_dict()
        print(f"  {p.name}: turns by speaker {speakers}"
              + (f"; skipped {len(preamble.split())}-word preamble" if preamble else ""))
        if not turns:
            print(f"  ! {p.name}: no 'Name:' speaker labels found - the file was not coded")
            continue
        question, n = None, 0
        for t in turns:
            if t["role"] != "participant":
                question = f"{question} {t['text']}" if question else t["text"]   # keep consecutive questions
                continue
            ctx = f"[CONTEXT - DO NOT CODE] Interviewer: {question}\n" if question else ""
            rows.append({"segment_id": f"{p.stem}_t{n:03d}", "conversation_id": p.stem, "speaker_label": t["speaker"],
                         "codable_text": t["text"], "text": f"{ctx}{t['speaker']}: {t['text']}"})
            n += 1
            question = None
    df = pd.DataFrame(rows)
    print(f"  {len(paths)} transcripts -> {len(df)} participant answers to code")
    return df


BEHAVIOURS = ["wearing a mask", "social distancing", "staying at home", "getting tested", "getting vaccinated",
              "hand hygiene and disinfecting", "self-isolating or quarantining", "physical activity", "diet",
              "sleep", "alcohol use", "smoking", "seeking medical care"]


def build_system_prompt(examples: list[dict], allow_multiple: bool, context: str = "candor") -> str:
    domain_list = "\n".join(f"- {d}: {defn}" for d, defn in DOMAINS.items())
    ex = "\n".join(
        f'Quote: "{e["quote"]}"\n'
        + (f'Behaviour: {e["behaviour"]}\n' if e.get("behaviour") and str(e["behaviour"]) != "nan" else "")
        + f'Domain: {e["domain"]}\n'
        for e in examples)
    return SYSTEM_TEMPLATE.format(
        context=CONTEXTS.get(context, context),
        behaviour_list="; ".join(f'"{b}"' for b in BEHAVIOURS),
        assign_rule="one or more" if allow_multiple else "exactly one",
        overlap_rule=("A quote may belong to more than one domain; list every domain that clearly applies."
                      if allow_multiple else
                      "Assign each quote to the single best-fitting domain; do not code the same quote twice."),
        domain_list=domain_list, examples=ex)


def response_schema(allow_multiple: bool) -> dict:
    enum = list(DOMAINS) + [NONE_LABEL]
    domain_field = ({"type": "array", "items": {"type": "string", "enum": enum}} if allow_multiple
                    else {"type": "string", "enum": enum})
    return {
        "name": "tdf_coding",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["behaviours", "quotes"],
            "properties": {
                "behaviours": {"type": "array", "items": {"type": "string"}},
                "quotes": {"type": "array", "items": {
                    "type": "object", "additionalProperties": False,
                    "required": ["speaker", "quote", "behaviour", "domain", "reason"],
                    "properties": {
                        "speaker": {"type": "string"},
                        "quote": {"type": "string"},
                        "behaviour": {"type": "string"},
                        "domain": domain_field,
                        "reason": {"type": "string"},
                    }}},
            },
        },
    }


# --------------------------------------------------------------------------- model client
PROVIDERS = {  # OpenAI-compatible endpoints: (base_url, env vars holding the key)
    "together": ("https://api.together.xyz/v1", ["TOGETHER_API_KEY", "TOGETHER_AI_API_KEY"]),
    "openai": (None, ["OPENAI_API_KEY"]),
}


class OpenAIClient:
    """Chat client for any OpenAI-compatible API (Together AI by default, or OpenAI)."""

    def __init__(self, model: str, temperature: float = 0.0, seed: int = 42, max_tokens: int = 6000,
                 provider: str = "together", budget=None):
        import openai  # imported here so --dry-run / --mock work without the package
        base_url, env = PROVIDERS[provider]
        key = next((os.environ[e] for e in env if os.environ.get(e)), None)
        if not key:
            raise SystemExit(f"Set {env[0]} (in Colab: Secrets panel, then os.environ['{env[0]}'] = userdata.get('{env[0]}')).")
        self.client = openai.OpenAI(api_key=key, base_url=base_url)
        self.provider = provider
        self.model, self.temperature, self.seed, self.max_tokens = model, temperature, seed, max_tokens
        self.json_fallback = False   # set if the model rejects json_schema
        self.budget = budget         # budget.Budget: records real usage, stops at the cap
        self.retryable = (openai.RateLimitError, openai.APITimeoutError, openai.APIConnectionError,
                          openai.InternalServerError)

    def complete(self, system: str, user: str, schema: dict) -> tuple[str, dict]:
        import openai
        if self.budget is not None:
            self.budget.check()
        kw = dict(model=self.model, temperature=self.temperature, max_tokens=self.max_tokens)
        if self.provider == "openai":
            kw["seed"] = self.seed
        if not self.json_fallback:
            try:
                r = self.client.chat.completions.create(
                    **kw, messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                    response_format={"type": "json_schema", "json_schema": schema})
                return self._unpack(r, self.budget)
            except openai.BadRequestError as e:   # model without schema support: fall back to JSON mode
                print(f"  json_schema not accepted by {self.model} ({str(e)[:120]}); falling back to JSON mode")
                self.json_fallback = True
        r = self.client.chat.completions.create(
            **kw, response_format={"type": "json_object"},
            messages=[{"role": "system", "content": system + "\n\nReply with JSON only, matching this schema:\n"
                       + json.dumps(schema["schema"])}, {"role": "user", "content": user}])
        return self._unpack(r, self.budget)

    @staticmethod
    def _unpack(r, budget=None):
        if budget is not None and getattr(r, "usage", None) is not None:
            budget.record(r.usage.prompt_tokens, r.usage.completion_tokens)
        content = r.choices[0].message.content or ""
        content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip())   # strip code fences if any
        usage = {"input_tokens": r.usage.prompt_tokens, "output_tokens": r.usage.completion_tokens,
                 "system_fingerprint": getattr(r, "system_fingerprint", None)}
        return content, usage


class MockClient:
    """Offline stand-in for testing the pipeline: returns plausible JSON, no API calls."""
    model = "mock"
    retryable = ()
    RULES = [(r"mask", "wearing a mask", "Social influences"), (r"vaccin", "getting vaccinated", "Beliefs about consequences"),
             (r"distanc|six feet", "social distancing", "Behavioural regulation"), (r"test|swab", "getting tested", "Emotion"),
             (r"lockdown|quarantin", "staying at home", "Environmental context and resources")]

    def complete(self, system, user, schema):
        seg = user.split("Segment:\n", 1)[-1]
        quotes, behaviours = [], []
        for line in seg.splitlines():
            m = None if line.startswith("[CONTEXT") else re.match(r"([\w .'-]{1,40}):\s*(.+)", line)
            if not m:
                continue
            for pat, beh, dom in self.RULES:
                if re.search(pat, m.group(2), re.I):
                    quotes.append({"speaker": m.group(1), "quote": m.group(2), "behaviour": beh, "domain": dom,
                                   "reason": "mock"})
                    behaviours.append(beh)
                    break
        return json.dumps({"behaviours": sorted(set(behaviours)), "quotes": quotes}), {"input_tokens": 0, "output_tokens": 0}


def call_with_retry(client, system, user, schema, max_tries=6):
    for attempt in range(max_tries):
        try:
            return client.complete(system, user, schema)
        except client.retryable as e:  # noqa: PERF203
            wait = min(60, 2 ** attempt + random.random())
            print(f"  retry {attempt + 1}/{max_tries} in {wait:.0f}s: {type(e).__name__}")
            time.sleep(wait)
    raise RuntimeError(f"Gave up after {max_tries} tries")


# --------------------------------------------------------------------------- coding
def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


def code_segment(client, system, schema, seg: dict) -> list[dict]:
    user = f"Segment:\n{seg['text']}"
    raw, usage = call_with_retry(client, system, user, schema)
    parsed = json.loads(raw)
    # check quotes against the codable text only (not the interviewer context line)
    codable = seg.get("codable_text")
    seg_norm = _norm(codable if isinstance(codable, str) and codable else seg["text"])
    rows = []
    for q in parsed.get("quotes", []):
        doms = q["domain"] if isinstance(q["domain"], list) else [q["domain"]]
        for d in doms:
            rows.append({
                "segment_id": seg["segment_id"], "conversation_id": seg.get("conversation_id"),
                "speaker": q["speaker"], "quote": q["quote"], "behaviour": q["behaviour"].strip().lower(),
                "domain": canonical_domain(d), "reason": q["reason"],
                "quote_verbatim": _norm(q["quote"]) in seg_norm,
            })
    if not rows:  # keep a row so the segment counts as coded (and coded as having nothing)
        rows.append({"segment_id": seg["segment_id"], "conversation_id": seg.get("conversation_id"),
                     "speaker": "", "quote": "", "behaviour": "", "domain": NONE_LABEL, "reason": "no quotes returned",
                     "quote_verbatim": True})
    return [{**r, "behaviours_in_segment": "; ".join(parsed.get("behaviours", [])), **usage} for r in rows]


def run_coding(args):
    if args.transcripts:
        paths = sorted({Path(f) for pat in args.transcripts for f in (glob.glob(pat) or [pat])})
        seg = transcripts_to_segments(paths, interviewer_labels=args.interviewer_labels,
                                      participant_labels=args.participant_labels)
        if args.context == "candor":
            args.context = "interview"
    else:
        seg = pd.read_csv(args.segments)
    if args.set:
        if "set" not in seg.columns:
            raise SystemExit("--set needs annotation_sample.csv (it has the 'set' column)")
        seg = seg[seg["set"] == args.set]
    if args.limit:
        seg = seg.head(args.limit)
    if seg.empty:
        raise SystemExit("No segments to code (no COVID talk found in Phase 1?) - nothing to do.")

    examples = load_codebook(args.codebook) if args.codebook else default_examples()
    system = build_system_prompt(examples, args.allow_multiple, args.context)
    schema = response_schema(args.allow_multiple)
    prompt_hash = hashlib.sha256((system + json.dumps(schema)).encode()).hexdigest()[:12]

    if args.dry_run:
        print(system, "\n\n--- user message for the first segment ---\n")
        print(f"Segment:\n{seg.iloc[0]['text']}")
        print(f"\n[prompt sha256 {prompt_hash}; {len(seg)} segments would be coded]")
        return

    client = MockClient() if args.mock else OpenAIClient(args.model, args.temperature, args.seed, provider=args.provider,
                                                          budget=make_budget(args, "tdf_assistant"))
    args.out.mkdir(parents=True, exist_ok=True)
    jsonl = args.out / "coded_quotes.jsonl"
    done = set()
    if jsonl.exists():
        done = {json.loads(l)["segment_id"] for l in jsonl.read_text().splitlines() if l.strip()}
    todo = seg[~seg["segment_id"].isin(done)].to_dict("records")
    print(f"{len(seg)} segments; {len(done)} already coded; coding {len(todo)} with {client.model} "
          f"(prompt {prompt_hash}, {'multi' if args.allow_multiple else 'single'}-domain)")

    if args.transcripts:
        args.out.mkdir(parents=True, exist_ok=True)
        seg.to_csv(args.out / "transcript_segments.csv", index=False)
    log = {"started": dt.datetime.now(dt.timezone.utc).isoformat(), "model": client.model, "provider": "mock" if args.mock else args.provider, "temperature": args.temperature,
           "context": args.context,
           "seed": args.seed, "prompt_sha256": prompt_hash, "allow_multiple": args.allow_multiple,
           "codebook": str(args.codebook) if args.codebook else "default (original notebook examples)",
           "source": [str(x) for x in (args.transcripts or [args.segments])], "set": args.set, "n_segments": len(seg)}
    (args.out / f"prompt_{prompt_hash}.txt").write_text(system + "\n\nSCHEMA:\n" + json.dumps(schema, indent=1))

    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool, jsonl.open("a") as f:
        futs = {pool.submit(code_segment, client, system, schema, s): s["segment_id"] for s in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            sid = futs[fut]
            try:
                for row in fut.result():
                    f.write(json.dumps({**row, "model": client.model, "prompt_sha256": prompt_hash}) + "\n")
                f.flush()
            except Exception as e:  # keep going; failed segments are retried on the next run
                failures.append({"segment_id": sid, "error": repr(e)[:300]})
                if "BUDGET REACHED" in str(e):
                    print(str(e)); pool.shutdown(wait=False, cancel_futures=True); break
            if i % 25 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} done, {len(failures)} failed")

    coded = pd.read_json(jsonl, lines=True) if jsonl.exists() and jsonl.stat().st_size else pd.DataFrame()
    coded.to_csv(args.out / "coded_quotes.csv", index=False)
    log.update(finished=dt.datetime.now(dt.timezone.utc).isoformat(), failures=failures)
    if len(coded):
        q = coded[coded["quote"] != ""]
        log.update(n_quotes=len(q), share_quotes_verbatim=round(float(q["quote_verbatim"].mean()), 3) if len(q) else None,
                   domain_counts=q["domain"].value_counts().to_dict(),
                   input_tokens=int(coded.drop_duplicates("segment_id")["input_tokens"].sum()),
                   output_tokens=int(coded.drop_duplicates("segment_id")["output_tokens"].sum()))
    (args.out / f"run_log_{dt.datetime.now():%Y%m%d_%H%M%S}.json").write_text(json.dumps(log, indent=1, default=str))
    print(json.dumps({k: log.get(k) for k in ["n_quotes", "share_quotes_verbatim", "domain_counts"]}, indent=1))
    if failures:
        print(f"{len(failures)} segments failed - run the same command again to retry them.")
    if getattr(client, "budget", None) is not None:
        print("SPEND " + client.budget.report())


# --------------------------------------------------------------------------- belief statements
BELIEF_SYSTEM = """You are a health psychologist doing Theoretical Domains Framework analysis. \
You receive quotes that coders assigned to one TDF domain for one health behaviour. Group quotes \
that express the same idea and write a belief statement for each group: one short first-person \
sentence that a participant could have said (for example "Wearing a mask protects other people"). \
Every quote must support exactly one belief statement. Use quote numbers to show which."""

BELIEF_SCHEMA = {"name": "beliefs", "strict": True, "schema": {
    "type": "object", "additionalProperties": False, "required": ["beliefs"],
    "properties": {"beliefs": {"type": "array", "items": {
        "type": "object", "additionalProperties": False, "required": ["statement", "quote_numbers"],
        "properties": {"statement": {"type": "string"}, "quote_numbers": {"type": "array", "items": {"type": "integer"}}}}}}}}


def run_beliefs(args):
    coded = pd.read_csv(args.out / "coded_quotes.csv")
    coded = coded[(coded["domain"] != NONE_LABEL) & (coded["quote"].fillna("") != "")]
    groups = [(b, d, g) for (b, d), g in coded.groupby(["behaviour", "domain"]) if len(g) >= args.min_quotes]
    client = MockClient() if args.mock else OpenAIClient(args.model, args.temperature, args.seed, provider=args.provider,
                                                          budget=make_budget(args, "tdf_assistant"))
    rows = []
    for b, d, g in groups:
        g = g.reset_index(drop=True)
        if args.mock:
            beliefs = [{"statement": f"[mock] {d} belief about {b}", "quote_numbers": list(range(1, len(g) + 1))}]
        else:
            user = f"Behaviour: {b}\nDomain: {d}\nQuotes:\n" + "\n".join(f"{i+1}. {q}" for i, q in enumerate(g["quote"]))
            raw, _ = call_with_retry(client, BELIEF_SYSTEM, user, BELIEF_SCHEMA)
            beliefs = json.loads(raw)["beliefs"]
        for bel in beliefs:
            idx = [n - 1 for n in bel["quote_numbers"] if 0 < n <= len(g)]
            rows.append({"behaviour": b, "domain": d, "belief_statement": bel["statement"],
                         "n_quotes": len(idx), "n_conversations": g.loc[idx, "conversation_id"].nunique(),
                         "example_quotes": " | ".join(g.loc[idx, "quote"].head(3))})
    out = pd.DataFrame(rows).sort_values(["behaviour", "domain", "n_conversations"], ascending=[True, True, False])
    out.to_csv(args.out / "belief_statements.csv", index=False)
    print(f"{len(out)} belief statements from {len(groups)} behaviour x domain groups -> belief_statements.csv")


def make_budget(args, label):
    from budget import Budget
    b = Budget(args.ledger or args.out.parent / "spend_ledger.json", args.budget_usd, args.model,
               args.price_in, args.price_out, label=f"{label} {args.out.name}")
    print(f"Budget: ${b.total():.2f} already spent of ${b.cap:.2f}")
    b.check()
    return b


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--segments", type=Path, help="segments.csv or annotation_sample.csv from Phases 1-2")
    ap.add_argument("--transcripts", nargs="+", help="plain-text transcripts with 'Name:' speaker labels "
                    "(files or globs, e.g. 'txt/*.txt'); coded one participant answer at a time")
    ap.add_argument("--context", default="candor",
                    help="'candor', 'interview', or your own sentence describing the data for the prompt")
    ap.add_argument("--interviewer-labels", nargs="+", default=list(DEFAULT_INTERVIEWER_LABELS),
                    help="speaker labels treated as the interviewer (case-insensitive)")
    ap.add_argument("--participant-labels", nargs="+",
                    help="only code these speakers (default: everyone who is not an interviewer)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--set", choices=["development", "calibration", "test"], help="code only this annotation set")
    ap.add_argument("--codebook", type=Path, help="CSV with quote, domain[, behaviour] from Phase 3")
    ap.add_argument("--provider", choices=list(PROVIDERS), default="together")
    ap.add_argument("--model", default="openai/gpt-oss-120b",
                    help="Together model string (default) or an OpenAI model with --provider openai; record the exact one in the paper")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--allow-multiple", action="store_true", help="allow several domains per quote")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--dry-run", action="store_true", help="print the prompt and stop")
    ap.add_argument("--mock", action="store_true", help="offline fake model, for testing")
    ap.add_argument("--beliefs", action="store_true", help="write belief statements from coded_quotes.csv")
    ap.add_argument("--min-quotes", type=int, default=2, help="min quotes in a behaviour x domain group for --beliefs")
    ap.add_argument("--budget-usd", type=float, default=9.0, help="hard cap on total spend across all scripts")
    ap.add_argument("--ledger", type=Path, help="spending ledger shared with the other scripts")
    ap.add_argument("--price-in", type=float, help="USD per 1M input tokens, if the model isn't in budget.PRICES")
    ap.add_argument("--price-out", type=float)
    args = ap.parse_args(argv)
    if args.beliefs:
        run_beliefs(args)
    else:
        if not (args.segments or args.transcripts):
            ap.error("give --segments (CANDOR pipeline) or --transcripts (plain-text interviews)")
        run_coding(args)


if __name__ == "__main__":
    main()
