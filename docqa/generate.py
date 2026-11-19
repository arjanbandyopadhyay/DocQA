"""Answer generators. Both return an Answer with token usage so cost can be logged."""
from __future__ import annotations
import re
from dataclasses import dataclass
from .text_utils import content_words, sentences, est_tokens

NO_ANSWER = "I don't know based on the provided documents."

SYSTEM = (
    "You answer questions using ONLY the numbered context passages. "
    "Cite the passages you used inline like [1] or [2][3]. "
    f"If the passages do not contain the answer, reply exactly: {NO_ANSWER} "
    "Be concise. Never use outside knowledge."
)


@dataclass
class Answer:
    text: str
    input_tokens: int
    output_tokens: int
    model: str


def build_context(hits) -> str:
    return "\n\n".join(f"[{i}] (source: {h.doc_source}{' > ' + h.heading if h.heading else ''}) {h.text}"
                        for i, h in enumerate(hits, 1))


class ExtractiveLLM:
    """Offline fallback: returns the most question-relevant sentences from the retrieved chunks,
    with citations. No generation, so it cannot hallucinate (and cannot synthesise either)."""
    model = "extractive"

    def generate(self, question: str, hits, max_tokens: int = 500) -> Answer:
        q = set(content_words(question))
        # Entity guard: a capitalised word in the question (not the first word) is treated as a named entity.
        # If it never appears in the retrieved text, the evidence is about something else: abstain.
        ctx_words = set(content_words(" ".join(f"{h.doc_source} {h.heading} {h.text}" for h in hits)))
        ents = {w for w in content_words(" ".join(re.findall(r"(?<!^)(?<![.?!] )\b[A-Z][a-z]{2,}\b", question)))}
        if ents - ctx_words:
            return Answer(NO_ANSWER, est_tokens(question), est_tokens(NO_ANSWER), self.model)
        scored = []
        for ci, h in enumerate(hits, 1):
            hw = set(content_words(h.heading))  # section heading counts as context for matching
            for s in sentences(h.text):
                sw = set(content_words(s))
                if not sw:
                    continue
                overlap = len(q & (sw | hw))
                if overlap:
                    scored.append((overlap / (len(q) ** 0.5 * len(sw) ** 0.25), ci, s))
        scored.sort(key=lambda x: -x[0])
        picked = [x for x in scored[:2] if scored and x[0] >= 0.3 * scored[0][0]]
        if not picked or picked[0][0] < 0.35:
            return Answer(NO_ANSWER, est_tokens(question), est_tokens(NO_ANSWER), self.model)
        text = " ".join(f"{s} [{ci}]" for _, ci, s in picked)
        return Answer(text, est_tokens(question), est_tokens(text), self.model)


class AnthropicLLM:
    def __init__(self, model: str):
        import anthropic  # pip install anthropic ; needs ANTHROPIC_API_KEY
        self.client, self.model = anthropic.Anthropic(), model

    def generate(self, question: str, hits, max_tokens: int = 500) -> Answer:
        msg = self.client.messages.create(
            model=self.model, max_tokens=max_tokens, temperature=0, system=SYSTEM,
            messages=[{"role": "user", "content": f"Context:\n{build_context(hits)}\n\nQuestion: {question}"}])
        text = "".join(b.text for b in msg.content if b.type == "text").strip()
        return Answer(text, msg.usage.input_tokens, msg.usage.output_tokens, self.model)

    def complete(self, system: str, prompt: str, max_tokens: int = 300):
        """Generic helper used by the LLM rewriter/reranker. Returns (text, input_tokens, output_tokens)."""
        msg = self.client.messages.create(model=self.model, max_tokens=max_tokens, temperature=0, system=system,
                                          messages=[{"role": "user", "content": prompt}])
        return ("".join(b.text for b in msg.content if b.type == "text"),
                msg.usage.input_tokens, msg.usage.output_tokens)

    def judge(self, question: str, answer: str, hits) -> dict:
        """LLM-as-judge: faithfulness (supported by context) and relevance (addresses question), 1-5."""
        import json
        prompt = (f"Context:\n{build_context(hits)}\n\nQuestion: {question}\nAnswer: {answer}\n\n"
                  'Return ONLY JSON: {"faithfulness": 1-5, "relevance": 1-5, "reason": "<short>"}. '
                  "faithfulness=5 means every claim is supported by the context.")
        msg = self.client.messages.create(model=self.model, max_tokens=200, temperature=0,
                                          messages=[{"role": "user", "content": prompt}])
        raw = "".join(b.text for b in msg.content if b.type == "text")
        try:
            d = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
        except Exception:
            d = {}
        d["judge_in"], d["judge_out"] = msg.usage.input_tokens, msg.usage.output_tokens
        return d


def make_llm(kind: str, model: str):
    return ExtractiveLLM() if kind == "extractive" else AnthropicLLM(model)
