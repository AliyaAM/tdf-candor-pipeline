"""
Silicon CANDOR - simulate CANDOR-style conversations between strangers with Concordia
(Google DeepMind generative agents, https://github.com/google-deepmind/concordia, v2.x).

Each simulated conversation:
  * two US adults (19-66) who have never met, matched on a research platform, on a video call
    in a given month of 2020, told to talk about anything they like;
  * each person has a profile (age, gender, state, job, education, politics, household, hobbies)
    and PLANTED beliefs about COVID-19 behaviours, each tied to a TDF domain - the ground truth
    for testing whether the TDF assistant recovers them (algorithmic fidelity);
  * both people get what was happening with COVID-19 that month as shared memories.

Output uses the CANDOR v1.1 table layout, so phase1_prepare.py and tdf_assistant.py run on it unchanged:
    <out>/transcripts/transcript_backbiter.csv   conversation_id, turn_id, speaker, start, stop, utterance, n_words
    <out>/surveys/survey.csv                      conversation_id, user_id, partner_id, date, profile columns
    <out>/ground_truth/planted_beliefs.csv        conversation_id, user_id, behaviour, domain, stance, belief
    <out>/logs/<conversation_id>.html             Concordia's full log (with --html-logs)

Usage (Colab):
    pip install "gdm-concordia[together] @ git+https://github.com/google-deepmind/concordia@d7da449" sentence-transformers
    export TOGETHER_API_KEY=...
    python simulate_candor.py --out silicon --n 20 --turns 40     # Together AI, openai/gpt-oss-120b
    python phase1_prepare.py --candor silicon --out silicon_out
    python tdf_assistant.py --segments silicon_out/segments.csv --out silicon_llm
    python score_silicon.py --silicon silicon --coded silicon_llm/coded_quotes.csv --segments silicon_out/segments.csv

    python simulate_candor.py --out test --n 2 --turns 6 --mock      # offline test, no API calls
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- 2020 context
MONTH_CONTEXT = {
    1: ["It is January 2020.", "News reports describe an outbreak of a new coronavirus in Wuhan, China.",
        "In the United States daily life is normal; few people are worried about the virus."],
    2: ["It is February 2020.", "The new coronavirus has spread to several countries and the first cases have been confirmed in the United States.",
        "Most Americans are going about their normal routines."],
    3: ["It is March 2020.", "The World Health Organization declared COVID-19 a pandemic on March 11.",
        "Many states have issued stay-at-home orders; schools, offices, restaurants and gyms have closed.",
        "People are stockpiling groceries and toilet paper."],
    4: ["It is April 2020.", "Most of the United States is under stay-at-home orders because of COVID-19.",
        "In early April the CDC began recommending cloth face coverings in public.",
        "Millions of people have lost their jobs; many others are working from home."],
    5: ["It is May 2020.", "Some states are starting to reopen businesses after COVID-19 lockdowns.",
        "Whether to wear masks has become a heated public debate."],
    6: ["It is June 2020.", "States are reopening, and COVID-19 cases are rising in many southern and western states."],
    7: ["It is July 2020.", "COVID-19 cases are surging in the summer; many states and stores now require masks."],
    8: ["It is August 2020.", "Families and schools are debating whether to reopen in person or stay online because of COVID-19."],
    9: ["It is September 2020.", "Schools have reopened in a mix of in-person and online classes; COVID-19 vaccine trials are under way."],
    10: ["It is October 2020.", "COVID-19 cases are rising again as the weather gets colder.",
         "The presidential election campaign is in its final weeks; President Trump tested positive for COVID-19 in early October."],
    11: ["It is November 2020.", "The presidential election was held on November 3.",
         "Drug makers have announced that their COVID-19 vaccines worked well in trials, but vaccines are not available to the public yet.",
         "COVID-19 cases are surging across the country ahead of Thanksgiving."],
}
CALL_SETTING = ("{name} signed up on an online research platform and has been matched with a stranger for a video call. "
                "The researchers asked them to talk for at least 25 minutes about anything they like, as they would "
                "when meeting someone new. Nothing is scripted and there are no required topics.")

# --------------------------------------------------------------------------- planted beliefs (ground truth)
# (behaviour, TDF domain, stance, belief in first person). Stance: + supports doing the behaviour, - is a barrier.
BELIEFS = [
    ("wearing a mask", "Beliefs about consequences", "+", "Wearing a mask protects the people around me, especially older people."),
    ("wearing a mask", "Beliefs about consequences", "-", "I don't think cloth masks really stop the virus."),
    ("wearing a mask", "Emotion", "-", "Wearing a mask makes me feel anxious and like I can't breathe properly."),
    ("wearing a mask", "Social influences", "+", "Everyone at my work wears one, so I do too."),
    ("wearing a mask", "Social influences", "-", "Nobody in my town wears masks and people look at you funny if you do."),
    ("wearing a mask", "Environmental context and resources", "+", "The stores near me won't let you in without a mask."),
    ("wearing a mask", "Memory, attention and decision processes", "-", "I keep forgetting my mask in the car."),
    ("wearing a mask", "Social/professional role and identity", "+", "As a nurse I feel I have to set an example by wearing a mask."),
    ("social distancing", "Beliefs about consequences", "+", "Staying apart from people is the only way to slow the virus down."),
    ("social distancing", "Emotion", "-", "Not seeing my friends and family is making me lonely and depressed."),
    ("social distancing", "Environmental context and resources", "-", "I work in a warehouse, so staying six feet apart is impossible."),
    ("social distancing", "Behavioural regulation", "+", "I only go shopping once a week, early in the morning when it's quiet."),
    ("social distancing", "Social influences", "-", "My family still gets together every Sunday, so I go."),
    ("social distancing", "Optimism", "+", "If we all stay apart for a few more weeks this will be over soon."),
    ("getting vaccinated", "Intentions", "+", "I'll get the vaccine as soon as it's available to me."),
    ("getting vaccinated", "Intentions", "-", "I'm going to wait a year and see how it goes for other people before I get a vaccine."),
    ("getting vaccinated", "Beliefs about consequences", "-", "A vaccine made this fast might have side effects nobody knows about yet."),
    ("getting vaccinated", "Knowledge", "-", "I don't really understand how these new vaccines work."),
    ("getting vaccinated", "Social influences", "+", "My doctor says she'll get it, and I trust her."),
    ("getting vaccinated", "Optimism", "+", "Once there's a vaccine I think life will go back to normal."),
    ("getting tested", "Environmental context and resources", "-", "The nearest testing site is an hour away and the lines are huge."),
    ("getting tested", "Beliefs about consequences", "-", "If I test positive I'd lose two weeks of pay."),
    ("getting tested", "Emotion", "-", "I'm scared of what the result might be, so I'd rather not know."),
    ("getting tested", "Behavioural regulation", "+", "I get tested every time before I visit my grandparents."),
    ("getting tested", "Knowledge", "+", "I know you can spread it even when you don't have any symptoms."),
    ("staying at home", "Beliefs about capabilities", "+", "I'm lucky that I can do my whole job from home."),
    ("staying at home", "Beliefs about capabilities", "-", "With three kids at home, I can't keep everyone inside all day."),
    ("staying at home", "Goals", "-", "Keeping my small business open matters more to me than staying home."),
    ("staying at home", "Reinforcement", "+", "Staying in has saved me a lot of money, so I don't mind."),
    ("staying at home", "Skills", "+", "I've learned to cook properly since I stopped eating out."),
    ("staying at home", "Emotion", "-", "Being stuck inside all the time is making me stir-crazy."),
]
BELIEFS_BY_MONTH = {  # what could plausibly be talked about that month
    "wearing a mask": range(4, 12), "social distancing": range(3, 12), "staying at home": range(3, 12),
    "getting tested": range(4, 12), "getting vaccinated": range(9, 12),
}

# --------------------------------------------------------------------------- profiles
FIRST = {"female": ["Maria", "Jessica", "Ashley", "Brittany", "Karen", "Linda", "Tanisha", "Mei", "Priya", "Megan",
                    "Rosa", "Hannah", "Denise", "Kayla", "Amber", "Nicole", "Grace", "Latoya", "Emily", "Sara"],
         "male": ["James", "Jose", "Michael", "Tyler", "DeShawn", "Kevin", "Robert", "Wei", "Ahmed", "Brandon",
                  "Luis", "Derek", "Anthony", "Ryan", "Marcus", "Ethan", "Carlos", "Greg", "Jason", "Daniel"]}
STATES = ["California", "Texas", "Florida", "New York", "Pennsylvania", "Ohio", "Georgia", "Michigan", "North Carolina",
          "Arizona", "Washington", "Tennessee", "Colorado", "Alabama", "Oregon", "Minnesota", "Missouri", "Utah", "Iowa", "New Jersey"]
JOBS = ["nurse", "warehouse worker", "software developer", "retail cashier", "high school teacher", "college student",
        "accountant", "delivery driver", "stay-at-home parent", "restaurant server", "small business owner", "graphic designer",
        "construction worker", "customer service representative", "unemployed (laid off this year)", "retired", "pharmacist",
        "truck driver", "graduate student", "real estate agent"]
EDU = ["high school diploma", "some college", "associate degree", "bachelor's degree", "master's degree"]
POLITICS = ["very liberal", "liberal", "moderate", "conservative", "very conservative"]
HOUSEHOLD = ["lives alone", "lives with a partner", "lives with a partner and two young kids", "lives with roommates",
             "lives with their parents", "lives with an elderly parent", "is a single parent of a teenager"]
HOBBIES = ["hiking", "video games", "baking", "fishing", "watching basketball", "gardening", "reading fantasy novels",
           "playing guitar", "church activities", "running", "true-crime podcasts", "painting", "camping", "cooking spicy food"]
STYLE = ["talkative and asks lots of questions", "a bit shy at first and gives short answers", "jokey and easy-going",
         "thoughtful and likes deep conversations", "direct and opinionated", "warm and a good listener"]


# What 2020 has been like for someone in this job (used from March on). Keeps COVID part of who they are.
JOB_COVID = {
    "nurse": "has been working long shifts on a ward with COVID-19 patients",
    "warehouse worker": "has kept working in a busy warehouse through the pandemic as an essential worker",
    "software developer": "has been working from home since March",
    "retail cashier": "works the checkout and deals with customers all day, some of whom refuse to follow the rules",
    "high school teacher": "has been teaching classes online over video and misses the classroom",
    "college student": "had their campus close and is taking classes online from their childhood bedroom",
    "accountant": "has been working from home at the kitchen table",
    "delivery driver": "has been busier than ever delivering packages, leaving them on doorsteps",
    "stay-at-home parent": "has had the kids home all day since schools closed",
    "restaurant server": "was furloughed when the restaurant closed and is now back working fewer hours",
    "small business owner": "has been struggling to keep the business afloat with fewer customers",
    "graphic designer": "has been freelancing from home and lost a couple of clients",
    "construction worker": "kept working on building sites, which mostly stayed open",
    "customer service representative": "moved to taking calls from home",
    "unemployed (laid off this year)": "was laid off in the spring because of the pandemic and is looking for work",
    "retired": "has been staying home a lot more and misses seeing the grandkids",
    "pharmacist": "has been working at a busy pharmacy throughout the pandemic",
    "truck driver": "has kept driving long-haul routes, with truck stops half closed",
    "graduate student": "has had research put on hold and lab access restricted",
    "real estate agent": "has been doing virtual house tours and showings with masks on",
}
SPEECH_STYLE = (
    "{name} is {style}. This is spoken conversation, transcribed: most turns are 5 to 25 words, some just "
    "'yeah', 'oh nice' or 'totally', and the odd longer story. Use everyday spoken English with occasional "
    "fillers ('like', 'um', 'you know', 'I mean'). Don't repeat or paraphrase what the other person just said, "
    "and don't agree with everything. Move between topics the way strangers do: where you live, work, family, "
    "hobbies, what's in the news, how life has changed lately. Share real opinions from your own life when they "
    "fit. Only talk: you cannot send links or photos, look things up, or do anything else during the call.")


def make_person(rng: random.Random, month: int, used_names: set, n_beliefs: int) -> dict:
    gender = rng.choice(["female", "male"])
    name = rng.choice([n for n in FIRST[gender] if n not in used_names])
    used_names.add(name)
    pool = [b for b in BELIEFS if month in BELIEFS_BY_MONTH[b[0]]]
    beliefs, seen = [], set()
    for b in rng.sample(pool, len(pool)):
        if (b[0], b[1]) in seen or len(beliefs) >= n_beliefs:
            continue
        # keep each person's stance on a behaviour consistent
        if any(x[0] == b[0] and x[2] != b[2] for x in beliefs):
            continue
        beliefs.append(b)
        seen.add((b[0], b[1]))
    job = rng.choice(JOBS)
    return {
        "user_id": uuid.UUID(int=rng.getrandbits(128)).hex[:24], "name": name, "sex": gender,
        "age": rng.randint(19, 66), "state": rng.choice(STATES), "job": job,
        "covid_life": JOB_COVID[job] if month >= 3 else "",
        "edu": rng.choice(EDU), "politics": rng.choice(POLITICS), "household": rng.choice(HOUSEHOLD),
        "hobbies": ", ".join(rng.sample(HOBBIES, 2)), "style": rng.choice(STYLE), "beliefs": beliefs,
    }


def describe(p: dict) -> str:
    pron = "She" if p["sex"] == "female" else "He"
    return (f"{p['name']} is a {p['age']}-year-old {p['sex'] == 'female' and 'woman' or 'man'} from {p['state']}. "
            f"{pron} works as a {p['job']}, has a {p['edu']}, {p['household']}, and enjoys {p['hobbies']}. "
            f"Politically {pron.lower()} is {p['politics']}. In conversation {pron.lower()} is {p['style']}.")


# --------------------------------------------------------------------------- language model + embedder
class MockModel:
    """Offline stand-in for testing the plumbing. Implements Concordia's LanguageModel interface."""
    LINES = ["Hi! Nice to meet you, where are you calling from?", "I'm in Ohio. How's everything with the lockdown there?",
             "Honestly I keep forgetting my mask in the car, it drives me nuts.", "Ha, same. What do you do for work?",
             "I'm a nurse, so I wear a mask all day.", "I'll get the vaccine as soon as it's available to me.",
             "Do you have any pets?", "Two dogs. They love that I'm home all the time now."]

    def __init__(self):
        self.i = 0

    def sample_text(self, prompt, **kw):
        self.i += 1
        return self.LINES[self.i % len(self.LINES)]

    def sample_choice(self, prompt, responses, **kw):
        return 0, responses[0], {}


def hashing_embedder(dim: int = 384):
    def embed(text: str) -> np.ndarray:
        v = np.zeros(dim)
        for tok in re.findall(r"\w+", text.lower()):
            v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % dim] += 1
        n = np.linalg.norm(v)
        return v / n if n else v
    return embed


def make_model_and_embedder(args, budget=None):
    if args.mock:
        from concordia.language_model import language_model as lm
        class _M(MockModel, lm.LanguageModel):  # noqa: E301
            pass
        return _M(), hashing_embedder()
    import os
    from concordia.language_model import retry_wrapper
    if args.provider == "together":
        from concordia.contrib.language_models.together import together_ai_model
        key = os.environ.get("TOGETHER_API_KEY") or os.environ.get("TOGETHER_AI_API_KEY")
        if not key:
            raise SystemExit("Set TOGETHER_API_KEY (Colab: Secrets panel).")
        from budget import TrackedTogetherClient
        client = TrackedTogetherClient(key, budget) if budget is not None else None
        model = together_ai_model.Base(model_name=args.model, api_key=key, client=client)
    else:
        from concordia.contrib.language_models.openai import gpt_model
        print("WARNING: spending is only tracked for --provider together")
        model = gpt_model.GptLanguageModel(model_name=args.model)
    try:
        model = retry_wrapper.RetryLanguageModel(model)
    except Exception:  # older/newer signature - run without the wrapper
        pass
    try:
        from sentence_transformers import SentenceTransformer
        st = SentenceTransformer("all-MiniLM-L6-v2")
        embedder = lambda x: st.encode(x, show_progress_bar=False)  # noqa: E731
    except ImportError:
        print("sentence-transformers not installed: using a simple hashing embedder for agent memory")
        embedder = hashing_embedder()
    return model, embedder


# --------------------------------------------------------------------------- one conversation
def clean_utterance(action: str, name: str) -> str:
    """Concordia actions look like 'Name: Name -- "text"'; keep only the text."""
    s, prev = action.strip(), None
    prefix = re.compile(rf"^\s*(?:Event:\s*)?{re.escape(name)}\b\s*(?:--|:|says:?)?\s*")
    while s != prev:
        prev, s = s, prefix.sub("", s, count=1).strip()
    return s.strip().strip('"').strip("“”").strip()


def context_for(p: dict, nudged: bool) -> str:
    pron = "she" if p["sex"] == "female" else "he"
    txt = describe(p) + " " + CALL_SETTING.format(name=p["name"])
    if p.get("covid_life"):
        txt += f" Since COVID-19 arrived, {p['name']} {p['covid_life']}."
    if p["beliefs"]:
        views = " ".join(f'"{b[3]}"' for b in p["beliefs"])
        txt += f" Things {p['name']} genuinely believes and would say if the topic came up: {views}"
    if nudged:
        txt += (f" Lately {p['name']} has a lot on {'her' if pron == 'she' else 'his'} mind about how the pandemic is "
                f"changing everyday life, and tends to bring it up when chatting with someone new.")
    return txt


SPEECH_CALL_TO_ACTION = (
    "Given the above, what is {name} most likely to say next, out loud, on this video call? This is "
    "transcribed speech between two strangers, not writing: usually one short sentence (5 to 20 words), "
    "sometimes just a reaction like 'oh wow' or 'yeah, totally', only now and then a longer story. Don't "
    "repeat what the other person said. Respond in the format `{name} -- \"...\"`, for example "
    'Cristina -- "Oh nice, how long have you lived there?", Ichabod -- "Ha, yeah. Same here, honestly." '
    'or Townsfolk -- "Wait, really?"\n')

CONVERSATION_DYNAMICS = (
    "{agent_name} is chatting with a stranger. Reviewing the last few turns, has the current topic run "
    "its course? Real conversations between strangers move on after a few exchanges: they touch on where "
    "people live, work, family, weekend plans, news and how life has changed lately, with small tangents. "
    "If the same topic has gone on for more than 3 or 4 turns, {agent_name} moves to something new, "
    "often by asking the other person a question about their life. Otherwise {agent_name} reacts briefly "
    "or adds one thing.")


def patch_concordia_prompts():
    """Override two fixed Concordia prompts that made turns long and topics loop (seen in runs 1 and 2).
    Patched at module level before the prefabs are built; Concordia's code itself is unchanged."""
    from concordia.prefabs.entity import conversational
    from concordia.typing import entity as entity_lib
    conversational.CONVERSATION_DYNAMICS_QUESTION = CONVERSATION_DYNAMICS
    entity_lib.DEFAULT_CALL_TO_SPEECH = SPEECH_CALL_TO_ACTION
    entity_lib.DEFAULT_SPEECH_ACTION_SPEC = entity_lib.free_action_spec(
        call_to_action=SPEECH_CALL_TO_ACTION, tag="speech")


def simulate_one(cid: str, month: int, people: list[dict], args, model, embedder, nudged: bool = False) -> list[dict]:
    from concordia.prefabs import entity as entity_prefabs
    from concordia.prefabs import game_master as gm_prefabs
    from concordia.prefabs.simulation import generic as simulation
    from concordia.typing import prefab as prefab_lib
    from concordia.utils import helper_functions

    patch_concordia_prompts()
    prefabs = {**helper_functions.get_package_classes(entity_prefabs),
               **helper_functions.get_package_classes(gm_prefabs)}
    names = [p["name"] for p in people]
    instances = [prefab_lib.InstanceConfig(
        prefab="conversational__Entity", role=prefab_lib.Role.ENTITY,
        params={"name": p["name"], "conversation_style": SPEECH_STYLE.format(name=p["name"], style=p["style"])})
        for p in people]
    instances.append(prefab_lib.InstanceConfig(
        prefab="formative_memories_initializer__GameMaster", role=prefab_lib.Role.INITIALIZER,
        params={
            "name": "initial setup rules", "next_game_master_name": "conversation rules",
            "shared_memories": MONTH_CONTEXT[month] + ["The call takes place over video; the two people have never met before."],
            # only the second speaker is nudged, so the first turns stay the usual greetings
            "player_specific_context": {p["name"]: context_for(p, nudged and i == 1) for i, p in enumerate(people)},
            "player_specific_memories": {p["name"]: [describe(p)] + [f"{p['name']} thinks: \"{b[3]}\"" for b in p["beliefs"]]
                                         for p in people},
            "skip_formative_memories_for": [] if args.formative_memories else names,
        }))
    instances.append(prefab_lib.InstanceConfig(
        prefab="dialogic__GameMaster", role=prefab_lib.Role.GAME_MASTER,
        params={"name": "conversation rules", "next_game_master_name": "conversation rules",
                "acting_order": "fixed", "can_terminate_simulation": False}))
    premise = (f"{names[0]} and {names[1]} have just joined a video call. They are strangers matched by a "
               f"research platform and can talk about anything they like. {names[0]} speaks first.")
    config = prefab_lib.Config(default_premise=premise, default_max_steps=args.turns, prefabs=prefabs, instances=instances)

    turns = []

    def on_step(d):
        if d.acting_entity in names and d.action:
            text = clean_utterance(d.action, d.acting_entity)
            if text:
                turns.append((d.acting_entity, text))

    sim = simulation.Simulation(config=config, model=model, embedder=embedder)
    log = sim.play(step_callback=on_step)
    if args.html_logs:
        (args.out / "logs").mkdir(parents=True, exist_ok=True)
        try:
            (args.out / "logs" / f"{cid}.html").write_text(log.to_html())
        except Exception:
            pass

    by_name = {p["name"]: p for p in people}
    rows, t = [], round(random.Random(cid).uniform(3, 20), 2)   # small offset, like CANDOR's join delay
    for i, (spk, text) in enumerate(turns):
        dur = round(len(text.split()) / 2.6 + 0.4, 2)               # ~156 words per minute
        rows.append({"conversation_id": cid, "turn_id": i, "speaker": by_name[spk]["user_id"],
                     "start": t, "stop": round(t + dur, 2), "utterance": text, "n_words": len(text.split())})
        t = round(t + dur + random.Random(f"{cid}{i}").uniform(0.1, 1.2), 2)
    return rows


# --------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=10, help="number of conversations")
    ap.add_argument("--turns", type=int, default=40, help="speaking turns per conversation (CANDOR median ~275)")
    ap.add_argument("--months", type=int, nargs="+", default=list(range(1, 12)), help="months of 2020 to sample from")
    ap.add_argument("--beliefs-per-person", type=int, default=3)
    ap.add_argument("--provider", choices=["together", "openai"], default="together")
    ap.add_argument("--model", default="openai/gpt-oss-120b",
                    help="Together: e.g. openai/gpt-oss-120b, deepseek-ai/DeepSeek-V4-Flash-0731; OpenAI: e.g. gpt-4o-mini")
    ap.add_argument("--workers", type=int, default=2, help="conversations simulated in parallel")
    ap.add_argument("--formative-memories", action="store_true", help="let Concordia generate childhood memories (many more LLM calls)")
    ap.add_argument("--html-logs", action="store_true")
    ap.add_argument("--seed", type=int, default=2020)
    ap.add_argument("--mock", action="store_true", help="offline fake model, to test the plumbing")
    ap.add_argument("--nudge-share", type=float, default=0.5,
                    help="share of conversations where one speaker is inclined to bring up the pandemic (0 = never)")
    ap.add_argument("--budget-usd", type=float, default=9.0, help="hard cap on total spend across all scripts")
    ap.add_argument("--ledger", type=Path, help="spending ledger (default: spend_ledger.json next to --out)")
    ap.add_argument("--price-in", type=float, help="USD per 1M input tokens, if the model isn't in budget.PRICES")
    ap.add_argument("--price-out", type=float, help="USD per 1M output tokens")
    args = ap.parse_args(argv)

    import os
    if not args.mock:
        env = ["TOGETHER_API_KEY", "TOGETHER_AI_API_KEY"] if args.provider == "together" else ["OPENAI_API_KEY"]
        if not any(os.environ.get(e) for e in env):
            raise SystemExit(f"Set {env[0]} first (in Colab: Secrets panel, then os.environ['{env[0]}'] = userdata.get('{env[0]}')).")

    rng = random.Random(args.seed)
    for sub in ["transcripts", "surveys", "ground_truth"]:
        (args.out / sub).mkdir(parents=True, exist_ok=True)

    # plan all conversations first (deterministic given --seed), then simulate
    plan = []
    for k in range(args.n):
        month = rng.choice(args.months)
        used = set()
        people = [make_person(rng, month, used, args.beliefs_per_person) for _ in range(2)]
        cid = str(uuid.UUID(int=rng.getrandbits(128)))
        date = pd.Timestamp(2020, month, rng.randint(1, 28)).date().isoformat()
        nudged = k < round(args.n * args.nudge_share)
        plan.append((cid, month, date, people, nudged))

    survey, truth = [], []
    for cid, month, date, people, nudged in plan:
        for a, b in [(0, 1), (1, 0)]:
            p, q = people[a], people[b]
            survey.append({"conversation_id": cid, "user_id": p["user_id"], "partner_id": q["user_id"], "date": date,
                           **{k: p[k] for k in ["name", "sex", "age", "state", "job", "edu", "politics", "household"]},
                           "n_planted_beliefs": len(p["beliefs"]), "nudged_conversation": nudged,
                           "nudged_speaker": nudged and a == 1})
            truth += [{"conversation_id": cid, "user_id": p["user_id"], "name": p["name"], "nudged_conversation": nudged,
                       "behaviour": bb[0],
                       "domain": bb[1], "stance": bb[2], "belief": bb[3]} for bb in p["beliefs"]]
    pd.DataFrame(survey).to_csv(args.out / "surveys" / "survey.csv", index=False)
    pd.DataFrame(truth).to_csv(args.out / "ground_truth" / "planted_beliefs.csv", index=False)
    (args.out / "ground_truth" / "settings.json").write_text(json.dumps(
        {k: str(v) for k, v in vars(args).items()} | {"concordia_prefabs": "conversational__Entity, dialogic__GameMaster, formative_memories_initializer__GameMaster"}, indent=1))

    # resume: skip conversations already simulated
    tpath = args.out / "transcripts" / "transcript_backbiter.csv"
    done = set(pd.read_csv(tpath)["conversation_id"]) if tpath.exists() else set()
    todo = [c for c in plan if c[0] not in done]
    print(f"{args.n} conversations planned, {len(done)} already simulated, simulating {len(todo)} "
          f"({args.turns} turns each, model {'mock' if args.mock else args.provider + ':' + args.model})")

    budget = None
    if not args.mock and args.provider == "together":
        from budget import Budget, BudgetExceeded
        budget = Budget(args.ledger or args.out.parent / "spend_ledger.json", args.budget_usd, args.model,
                        args.price_in, args.price_out, label=f"simulate {args.out.name}")
        print(f"Budget: ${budget.total():.2f} already spent of ${budget.cap:.2f}")
        budget.check()

    def run(c):
        model, embedder = make_model_and_embedder(args, budget)   # one model per conversation: no shared state
        return simulate_one(c[0], c[1], c[3], args, model, embedder, nudged=c[4])

    failed, stopped, i = 0, False, 0
    per_conv = None   # observed cost of one conversation, to avoid starting one that can't finish
    for start in range(0, len(todo), args.workers):
        batch = todo[start:start + args.workers]
        if budget is not None:
            try:
                budget.check(reserve_usd=(per_conv or 0) * len(batch))
            except BudgetExceeded as e:
                print(e); stopped = True; break
            before = budget.session_usd
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(run, c): c[0] for c in batch}
            for f in as_completed(futs):
                i += 1
                try:
                    rows = f.result()
                    pd.DataFrame(rows).to_csv(tpath, mode="a", header=not tpath.exists(), index=False)
                    print(f"  [{i}/{len(todo)}] {futs[f][:8]}: {len(rows)} turns")
                except Exception as e:
                    failed += 1
                    if type(e).__name__ == "BudgetExceeded" or "BUDGET REACHED" in str(e):
                        stopped = True
                    print(f"  [{i}/{len(todo)}] {futs[f][:8]} FAILED:\n{traceback.format_exc(limit=3)}")
        if budget is not None:
            per_conv = (budget.session_usd - before) / max(1, len(batch))
            print(f"  spend: {budget.report()}")
        if stopped:
            print("BUDGET REACHED - stopped before the cap. Unfinished conversations can be resumed with a higher cap.")
            break
    print(f"Done. {failed} failed (re-run the same command to retry). Output in {args.out}")
    if budget is not None:
        print("SPEND " + budget.report())


if __name__ == "__main__":
    main()
