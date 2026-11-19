"""Deterministic synthetic corpus: 15 'service guides', each with 5 fact-bearing sections buried in boilerplate.
Questions are PARAPHRASED (keep/retain, cap/limit, reply/response, availability/uptime...) so retrieval is not trivial.
10 extra questions target a service that does not exist, to measure false answers."""
import json, random, sys
from pathlib import Path

SERVICES = ["Helios", "Orion", "Vega", "Atlas", "Nimbus", "Quartz", "Ember", "Lumen", "Tidal", "Cobalt",
            "Zephyr", "Marlin", "Sable", "Pylon", "Fjord"]
FILLER = [
    "This section is reviewed every {a} months by the platform governance committee.",
    "Exceptions require written approval from two department heads and are logged for audit.",
    "Customers on legacy contracts may be subject to different terms until their renewal date.",
    "The operations team publishes a summary of changes in the internal newsletter each quarter.",
    "Regional regulations can override the defaults described here for specific jurisdictions.",
    "Questions about this policy should be directed to the account manager assigned to the customer.",
    "Historical figures are archived and available on request, typically within {b} working days.",
]
FACTS = [
    ("Data Retention", "{s} retains audit logs for {n} days before they are deleted.",
     "How long does {s} keep its audit logs?", (30, 400)),
    ("Rate Limits", "Each {s} API key may send up to {n} requests per minute.",
     "What is the per-minute request cap for a {s} API key?", (100, 900)),
    ("Support", "Priority tickets for {s} receive a first response within {n} hours.",
     "How fast does {s} support reply to urgent tickets?", (2, 48)),
    ("Pricing", "The {s} team plan costs {n} dollars per seat each month.",
     "What does one seat on the {s} team plan cost monthly?", (9, 99)),
    ("Uptime", "{s} commits to a monthly service availability of {n} percent.",
     "What availability does {s} guarantee?", (95, 99)),
]


def main(out: str):
    random.seed(7)
    out = Path(out); (out / "docs").mkdir(parents=True, exist_ok=True)
    qs, nums = [], {}
    for s in SERVICES:
        body = [f"# {s} Service Guide\n"]
        for sec, fact, q, (lo, hi) in FACTS:
            n = random.randint(lo, hi)
            sents = [random.choice(FILLER).format(a=random.randint(3, 12), b=random.randint(2, 9)) for _ in range(3)]
            sents.insert(random.randint(1, 3), fact.format(s=s, n=n))
            sents += [random.choice(FILLER).format(a=random.randint(3, 12), b=random.randint(2, 9)) for _ in range(2)]
            body.append(f"## {sec}\n{' '.join(sents)}\n")
            nums[(s, sec)] = n
            qs.append({"question": q.format(s=s), "expected_source": f"{s.lower()}.md", "keywords": [str(n)]})
        (out / "docs" / f"{s.lower()}.md").write_text("\n".join(body))
    for sec, _, q, _ in random.sample(FACTS * 2, 10):
        qs.append({"question": q.format(s="Kestrel"), "expected_source": "NONE", "keywords": []})
    (out / "questions.jsonl").write_text("\n".join(json.dumps(x) for x in qs))
    # --- multi-turn follow-ups (separate RNG so the corpus above is unchanged) ---
    rng = random.Random(11)
    topic = {"Data Retention": "log retention", "Rate Limits": "rate limit", "Support": "support response time",
             "Pricing": "price per seat", "Uptime": "uptime"}
    secs = [f[0] for f in FACTS]
    qtmpl = {f[0]: f[2] for f in FACTS}
    fu = []
    for s in SERVICES:   # kind 1: same topic, different service ("And what about Orion?")
        sec = rng.choice(secs)
        s2 = rng.choice([x for x in SERVICES if x != s])
        fu.append({"history": [{"q": qtmpl[sec].format(s=s), "a": "(answered)"}],
                   "question": f"And what about {s2}?", "expected_source": f"{s2.lower()}.md",
                   "keywords": [str(nums[(s2, sec)])], "kind": "switch_service"})
    for s in SERVICES:   # kind 2: same service, different topic ("What about its uptime?")
        sec_prev, sec = rng.sample(secs, 2)
        fu.append({"history": [{"q": qtmpl[sec_prev].format(s=s), "a": "(answered)"}],
                   "question": f"What about its {topic[sec]}?", "expected_source": f"{s.lower()}.md",
                   "keywords": [str(nums[(s, sec)])], "kind": "switch_topic"})
    (out / "questions_followup.jsonl").write_text("\n".join(json.dumps(x) for x in fu))
    # --- Set B: hard paraphrases with little word overlap with the fact sentence (no randomness) ---
    hard = {"Data Retention": "After how many days does {s} purge its audit trail?",
            "Rate Limits": "How many calls can a {s} key make each minute?",
            "Support": "What is the turnaround for {s}'s top-severity tickets, in hours?",
            "Pricing": "What is the monthly fee per user on {s}'s team tier?",
            "Uptime": "What percentage of the time is {s} promised to be reachable?"}
    hq = [{"question": hard[sec].format(s=s), "expected_source": f"{s.lower()}.md", "keywords": [str(nums[(s, sec)])]}
          for s in SERVICES for sec in secs]
    (out / "questions_hard.jsonl").write_text("\n".join(json.dumps(x) for x in hq))
    print(f"{len(SERVICES)} docs, {len(qs)} questions, {len(fu)} follow-ups, {len(hq)} hard paraphrases -> {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "bench/corpus")
