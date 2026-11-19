import json, os, sys, tempfile
from pathlib import Path
ROOT = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "bench", "real"))
import lib, gen_questions, review, fetch_corpus

SAMPLE = os.path.join(ROOT, "sample_docs")


def test_quote_matching_is_format_tolerant_and_strict():
    chunk = "## Processing\nApproved refunds are issued to the  original payment method within 5 to 7 business days."
    assert lib.quote_covered(chunk, "Approved refunds are issued to the original payment method within 5 to 7 business days.")
    assert not lib.quote_covered(chunk, "Approved refunds are issued within 30 business days to a gift card account.")
    assert lib.quote_covered("Access reviews are performed quarterly.", "performed quarterly")        # short quote: all words


def test_split_is_deterministic_and_balanced_and_filters():
    assert lib.assign_split("q001") == lib.assign_split("q001")
    assert 30 < sum(lib.assign_split(f"q{i}") == "test" for i in range(100)) < 70
    qs = lib.load_questions(os.path.join(ROOT, "bench/real/example_questions.jsonl"), "dev")
    assert qs and all(q["split"] == "dev" for q in qs)


def test_bootstrap_and_paired_diff():
    m, lo, hi = lib.bootstrap_ci([1, 1, 1, 0, 0, 1, 0, 1, 1, 1])
    assert lo <= m <= hi and abs(m - 0.7) < 1e-9
    d = lib.paired_diff_ci([0] * 30, [1] * 30)
    assert d == (1.0, 1.0, 1.0)
    d0 = lib.paired_diff_ci([0, 1] * 15, [0, 1] * 15)
    assert d0[0] == 0 and d0[1] <= 0 <= d0[2]


class Stub:
    model = "stub"
    def __init__(self, fn): self.fn, self.calls = fn, 0
    def complete(self, system, prompt, max_tokens=300):
        self.calls += 1
        return self.fn(system, prompt), 10, 5


def test_judge_parses_and_caches():
    cache = tempfile.mkdtemp() + "/j.json"
    j = lib.Judge(Stub(lambda s, p: 'ok {"correct": true, "reason": "same"}'), cache)
    assert j.correct("q", "gold", "ans") and j.correct("q", "gold", "ans") and j.calls == 1
    assert lib.Judge(Stub(lambda s, p: "garbage"), None).correct("q", "g", "a") is False   # unparsable -> not correct


def _mkcorpus():
    d = Path(tempfile.mkdtemp())
    body = ("The orbital relay forwards telemetry packets to ground stations every ninety seconds during nominal "
            "operation. Engineers may lengthen the interval to five minutes when battery reserves fall below thirty "
            "percent. Packet loss above two percent triggers an automatic diagnostic routine on the relay hardware. ")
    (d / "relay.md").write_text("# Relay Guide\n\n## Telemetry\n" + body * 2)
    return d


def test_question_drafting_rejects_hallucinated_quotes_and_copied_wording():
    d = _mkcorpus()
    def good(system, prompt):
        return json.dumps({"question": "How often does the relay send data down to Earth?",
                           "answer": "Every ninety seconds.",
                           "quote": "The orbital relay forwards telemetry packets to ground stations every ninety seconds during nominal operation."})
    out, rej = gen_questions.draft_answerable(d, Stub(good), 1)
    assert len(out) == 1 and out[0]["evidence"][0]["source"] == "relay.md" and out[0]["overlap"] < 0.5
    fake = lambda s, p: json.dumps({"question": "What is the interval?", "answer": "x", "quote": "The relay uses quantum entanglement."})
    out, rej = gen_questions.draft_answerable(d, Stub(fake), 1)
    assert out == [] and rej["not_verbatim"] > 0
    copy = lambda s, p: json.dumps({"question": "The orbital relay forwards telemetry packets to ground stations every ninety seconds during nominal operation",
                                    "answer": "x", "quote": "The orbital relay forwards telemetry packets to ground stations every ninety seconds during nominal operation."})
    out, rej = gen_questions.draft_answerable(d, Stub(copy), 1)
    assert out == [] and rej["too_much_overlap"] > 0
    un = gen_questions.draft_unanswerable(d, Stub(lambda s, p: '{"questions": ["Who built the relay?", "What does it cost?"]}'), 2)
    assert len(un) == 2 and all(u["type"] == "unanswerable" and not u["evidence"] for u in un)


def test_review_commit_validates_against_real_documents():
    d = _mkcorpus(); out = tempfile.mkdtemp() + "/q.jsonl"
    good = {"type": "factoid", "question": "How often are packets sent?", "gold_answer": "Every ninety seconds.",
            "evidence": [{"source": "relay.md", "quote": "forwards telemetry packets to ground stations every ninety seconds"}]}
    assert review.commit(d, good, out)[0]
    bad = {**good, "evidence": [{"source": "relay.md", "quote": "this sentence is not in the document at all really"}]}
    ok, errs = review.commit(d, bad, out)
    assert not ok and "not found verbatim" in errs[0]
    assert not review.commit(d, {**good, "evidence": [{"source": "missing.md", "quote": "x"}]}, out)[0]
    assert review.commit(d, {"type": "unanswerable", "question": "Who built it?", "gold_answer": "", "evidence": []}, out)[0]
    ids = [json.loads(l)["id"] for l in open(out)]
    assert ids == ["q001", "q002"]


def test_html_to_markdown_keeps_headings_and_drops_scripts():
    md = fetch_corpus.html_to_md("<html><script>x=1</script><h1>Title</h1><p>Hello <b>world</b>.</p><h2>Sub</h2><p>More.</p></html>")
    assert "# Title" in md and "## Sub" in md and "x=1" not in md and "Hello world." in md


def test_end_to_end_report_on_sample_docs():
    qs = lib.load_questions(os.path.join(ROOT, "bench/real/example_questions.jsonl"), "all")
    res = lib.evaluate(SAMPLE, qs, lib.DEFAULT_GRID[:2] + lib.DEFAULT_GRID[-1:])
    assert set(res["configs"]) == {"vector", "bm25", "hybrid+rerank+rewrite"}
    out = tempfile.mkdtemp()
    md = open(lib.write_report(res, out)).read()
    assert "Paired difference" in md and "Bias check" in md and os.path.exists(out + "/report.json")
    s = lib.summarize(res)
    assert all(0 <= v["evidence_hit"][0] <= 1 for v in s["configs"].values())
