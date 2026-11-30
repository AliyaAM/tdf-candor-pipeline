"""Make a small FAKE corpus in the CANDOR folder layout, only to test the pipeline. Not real data."""
import random
import uuid
from pathlib import Path
import sys

import pandas as pd

random.seed(0)
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "fake_candor")

SMALL = ["So where are you calling from?", "I'm in Ohio, near Columbus.", "Oh nice, I've never been.",
         "What do you do for work?", "I'm a teacher, middle school.", "That must be hard.", "Yeah, it is.",
         "Do you have any pets?", "Two dogs, they keep me busy.", "I love hiking on weekends.",
         "We watched a lot of movies lately.", "My family is big, five siblings.", "I'm studying nursing."]
COVID = {
    "masks": ["I always wear a mask at the store now.", "Some people still refuse to wear masks, it's frustrating.",
              "My mask fogs up my glasses so I hate it, honestly.", "Our governor made masks mandatory last week."],
    "vaccine": ["I would get the vaccine as soon as it's out.", "I'm nervous about a rushed vaccine.",
                "My doctor says the vaccine trials look promising.", "I don't trust the vaccine yet."],
    "lockdown": ["The lockdown has been rough, I'm stuck at home.", "Quarantine made me start baking bread.",
                 "Since the lockdown I barely see my parents.", "Working from home during quarantine is weird."],
    "distancing": ["We do social distancing when we see friends outside.", "Staying six feet apart at the park.",
                   "My neighbors still have parties, no social distancing at all."],
    "testing": ["My roommate tested positive last month.", "I got a swab test, it was so uncomfortable.",
                "I tested negative thank goodness."],
}
MONTHS = pd.date_range("2020-01-15", "2020-11-15", freq="MS") + pd.Timedelta(days=14)

for i in range(60):
    cid = str(uuid.UUID(int=random.getrandbits(128)))
    d = OUT / cid / "transcription"
    d.mkdir(parents=True, exist_ok=True)
    month_i = random.randrange(len(MONTHS))
    covid_prob = 0.05 if month_i < 2 else 0.45   # COVID talk rises after March
    spk = ["5f" + uuid.uuid4().hex[:22], "60" + uuid.uuid4().hex[:22]]
    rows, t = [], 0.0
    themes = random.sample(list(COVID), 2)
    for k in range(40):
        if random.random() < covid_prob:
            text = random.choice(COVID[random.choice(themes)])
        else:
            text = random.choice(SMALL)
        dur = 2 + random.random() * 6
        rows.append({"turn_id": k, "speaker": spk[k % 2], "start": round(t, 2), "stop": round(t + dur, 2),
                     "utterance": text})
        t += dur + 0.3
    pd.DataFrame(rows).to_csv(d / "transcript_backbiter.csv", index=False)
    pd.DataFrame({"user_id": spk, "date": [MONTHS[month_i].date()] * 2}).to_csv(OUT / cid / "survey.csv", index=False)
print(f"Wrote 60 fake conversations to {OUT}")
