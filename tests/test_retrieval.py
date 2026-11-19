import os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from docqa import DocQA, Config
from docqa.citations import rank_citations, split_answer
from docqa.reranker import FeatureReranker, LLMReranker
from docqa.retrieval import BM25, rrf
from docqa.rewriter import LLMRewriter, RuleRewriter, Rewrite
from docqa.store import Hit

DOCS = os.path.join(os.path.dirname(os.path.dirname(__file__)), "sample_docs")


def qa(**kw):
    return DocQA(Config(db_path=tempfile.mkdtemp() + "/t.db", jsonl_log=None, **kw))


def test_bm25_prefers_rare_term_and_rrf_fuses():
    bm = BM25([["audit", "log", "retain"], ["audit", "log", "helio"], ["billing", "plan"]])
    sc = bm.score({"helio": 1.0, "audit": 1.0})
    assert max(sc, key=sc.get) == 1
    f = rrf([[1, 2, 3], [3, 1, 2]], [1.0, 1.0])
    assert f[1] > f[2] and f[3] > f[2]


def test_hybrid_recovers_exact_token_that_vector_misses():
    q = qa(retrieval="hybrid", reranker="none", rewriter="none")
    q.ingest(DOCS)
    r = q.ask("AES-256")
    assert any("security.md" in h["source"] for h in r["retrieved"])


def test_rule_rewriter_followups_and_synonyms():
    rr = RuleRewriter()
    h = [{"q": "How long does Helios keep its audit logs?", "a": ""}]
    assert rr.rewrite("And what about Orion?", h).standalone == "How long does Orion keep its audit logs?"
    h2 = [{"q": "What does one seat on the Atlas team plan cost monthly?", "a": ""}]
    assert "Atlas" in rr.rewrite("What about its uptime?", h2).standalone
    r = rr.rewrite("How long do you keep logs?", [])
    assert len(r.variants) == 2 and "retain" in r.variants[1]
    assert rr.rewrite("Unrelated new question about refunds", h).standalone == "Unrelated new question about refunds"


def test_feature_reranker_promotes_answer_bearing_chunk():
    rw = Rewrite("q", "How long are audit logs kept?", ["How long are audit logs kept?"])
    good = Hit(1, "a.md", "Retention", "Audit logs are kept for 90 days.", 0.01, title="Guide", vec_score=0.2, bm25=2.0)
    bad = Hit(2, "b.md", "Misc", "The cafeteria serves lunch daily. Logs of visitors exist.", 0.02, title="Other",
              vec_score=0.25, bm25=2.2)
    out, _, _ = FeatureReranker().rerank(rw, [bad, good], lambda t: 1.0)
    assert out[0].chunk_id == 1 and out[0].rerank >= out[1].rerank


class FakeLLM:
    model = "fake"
    def __init__(self, reply): self.reply, self.calls = reply, 0
    def complete(self, system, prompt, max_tokens=300):
        self.calls += 1
        return self.reply, 120, 30


def test_llm_rewriter_and_reranker_parse_and_fall_back():
    rw = LLMRewriter(FakeLLM('noise {"standalone": "refund window length", "variants": ["how many days to refund"]} x'))
    r = rw.rewrite("and how long?", [{"q": "refunds?", "a": "yes"}])
    assert r.standalone == "refund window length" and len(r.variants) == 2 and r.in_tokens == 120
    bad = LLMRewriter(FakeLLM("not json")).rewrite("hello there", [])
    assert bad.standalone == "hello there"
    hits = [Hit(1, "a", "h", "x", 0.1, fused=0.1), Hit(2, "b", "h", "y", 0.2, fused=0.2)]
    out, tin, tout = LLMReranker(FakeLLM('{"scores": {"1": 9, "2": 2}}')).rerank(r, hits, None)
    assert out[0].chunk_id == 1 and (tin, tout) == (120, 30)


def test_citation_repair_ranks_and_flags_unsupported():
    hits = [Hit(1, "a.md", "PTO", "Paid time off accrues at 1.5 days per month. Unused days up to 10 may be carried over.", 0.5, title="HR"),
            Hit(2, "b.md", "Refunds", "Refunds take 5 days.", 0.4, title="Pay")]
    raw = "Unused days up to 10 carry over. [2] Refunds take 5 days. [2] The moon orbits quietly nightly. [1]"
    r = rank_citations(raw, hits)
    assert r["precision"] < 1 and r["dropped"] >= 2
    rank_of = {c["source"]: c["rank"] for c in r["citations"]}
    assert set(rank_of) == {"a.md", "b.md"} and sorted(rank_of.values()) == [1, 2]
    assert r["unsupported"] == ["The moon orbits quietly nightly."]
    first, second = r["answer"].split("Refunds")[0], "Refunds" + r["answer"].split("Refunds")[1]
    assert f"[{rank_of['a.md']}]" in first and f"[{rank_of['b.md']}]" in second   # wrong [2] repaired to a.md
    assert split_answer("Costs 1.5 dollars. [1]")[0][1] == [1]


def test_pipeline_reports_trace_citations_and_aux_cost():
    q = qa()
    q.ingest(DOCS)
    r = q.ask("And what about activated licenses?", [{"q": "Can I get a refund?", "a": ""}])
    assert "refund" in r["trace"]["rewritten"].lower() and r["citations"][0]["rank"] == 1
    assert r["latency_ms"]["rerank"] >= 0 and "aux_input_tokens" in r["cost"]
    assert q.log.report()["quality"]["avg_citation_precision"] in (None, 1.0)
