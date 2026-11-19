import os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from docqa import DocQA, Config
from docqa.chunking import chunk_text
from docqa.quality import groundedness, citation_check
from docqa.store import Hit

DOCS = os.path.join(os.path.dirname(os.path.dirname(__file__)), "sample_docs")


def make_qa():
    d = tempfile.mkdtemp()
    return DocQA(Config(db_path=f"{d}/t.db", jsonl_log=None))


def test_chunking_respects_budget_and_headings():
    text = "# A\n" + " ".join(f"Sentence number {i} is here." for i in range(200))
    cs = chunk_text(text, chunk_tokens=100, overlap_tokens=20)
    assert len(cs) > 1 and all(c.n_tokens <= 130 for c in cs) and all(c.heading == "A" for c in cs)


def test_ingest_idempotent_and_retrieval():
    qa = make_qa()
    assert qa.ingest(DOCS)["ingested"] == 3
    assert qa.ingest(DOCS)["skipped_unchanged"] == 3
    r = qa.ask("How quickly are refunds processed?")
    assert "refunds.md" in r["retrieved"][0]["source"]
    assert "5 to 7" in r["answer"] and r["quality"]["citations_valid"]


def test_unanswerable_abstains_and_logs():
    qa = make_qa(); qa.ingest(DOCS)
    r = qa.ask("What is the CEO's favorite color?")
    assert r["quality"]["abstained"]
    rep = qa.log.report()
    assert rep["queries"] == 1 and rep["latency_ms"]["p50"] >= 0


def test_quality_signals():
    h = [Hit(1, "x", "", "Refunds are issued within seven business days.", 0.9)]
    assert groundedness("Refunds are issued within seven business days. [1]", h) > 0.9
    assert groundedness("The moon is made of cheese and rockets.", h) < 0.3
    assert not citation_check("Foo [3]", 1)["citations_valid"]
