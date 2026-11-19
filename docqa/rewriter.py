"""Query rewriting.
- RuleRewriter (offline): cleans filler, resolves follow-ups from chat history ("And what about Orion?"), adds
  synonym expansions as an extra query variant + per-term alternatives used by BM25-coverage and the reranker.
- LLMRewriter (needs --llm anthropic): standalone question + paraphrase variants from an LLM. Tokens are logged."""
from __future__ import annotations
import json
import re
from dataclasses import dataclass, field
from .text_utils import content_words, entities, stem

# Small, general-purpose QA vocabulary (hand-written; extend for your domain).
_SYN_GROUPS = [
    "keep retain store preserve hold", "delete remove erase purge", "cost price pricing fee charge rate",
    "cap limit maximum quota ceiling", "reply respond response answer", "urgent priority critical emergency",
    "availability uptime reliability", "refund reimburse", "notify inform alert", "encrypt encryption cipher",
    "login signin authenticate authentication", "employee staff worker", "vacation leave holiday pto",
    "begin start launch", "end finish terminate stop", "buy purchase order", "cancel terminate", "fix repair resolve",
    "secure security protect", "price cost",
]
SYNONYMS: dict[str, set[str]] = {}
for _g in _SYN_GROUPS:
    _stems = {stem(w) for w in _g.split()}
    for _s in _stems:
        SYNONYMS.setdefault(_s, set()).update(_stems - {_s})

_FILLER = re.compile(
    r"^(?:please\s+)?(?:(?:can|could|would|will) you (?:please )?(?:tell|show|explain|help|let)(?: me)?(?: know)?"
    r"(?: with| about| to know)?|i (?:want|need|would like) to know|tell me|do you know|i was wondering)\s*[,:]?\s*",
    re.I)
_PRONOUN = re.compile(r"\b(it|its|their|they|them|that|this|those|these)\b", re.I)
_FOLLOW_START = re.compile(r"^(and|also|then|what about|how about|what of)\b", re.I)


@dataclass
class Rewrite:
    original: str
    standalone: str
    variants: list
    term_alts: dict = field(default_factory=dict)   # stem -> set of alternative stems
    in_tokens: int = 0
    out_tokens: int = 0

    @property
    def changed(self) -> bool:
        return self.standalone.strip() != self.original.strip() or len(self.variants) > 1

    def groups(self):
        """[(primary_stem, {primary + alternatives})] in query order, de-duplicated."""
        seen, out = set(), []
        for t in content_words(self.standalone):
            if t not in seen:
                seen.add(t)
                out.append((t, {t} | self.term_alts.get(t, set())))
        return out


class NoRewriter:
    name = "none"

    def rewrite(self, question, history):
        return Rewrite(question, question, [question])


class RuleRewriter:
    name = "rules"

    @staticmethod
    def resolve(question: str, history: list) -> str:
        if not history:
            return question
        prev = history[-1].get("q", "")
        new_e, prev_e = entities(question), entities(prev)
        cw = set(content_words(question))
        ent_stems = {s for e in new_e for s in content_words(e)}
        topic_words = cw - ent_stems
        follow = bool(_FOLLOW_START.match(question.strip())) or len(topic_words) <= 2 or bool(_PRONOUN.search(question))
        if not follow:
            return question
        if new_e and prev_e and len(topic_words) <= 2:                     # "And what about Orion?"
            return re.sub(rf"\b{re.escape(prev_e[0])}\b", new_e[0], prev)
        if prev_e and not new_e and _PRONOUN.search(question):             # "What about its uptime?"
            return _PRONOUN.sub(prev_e[0], question, count=1)
        if not new_e and len(cw) <= 3:                                     # bare fragment: borrow the topic
            return f"{prev.rstrip('?. ')} {question}"
        return question

    def rewrite(self, question, history):
        q = _FILLER.sub("", question.strip()).strip() or question.strip()
        q = self.resolve(q, history)
        alts: dict[str, set] = {}
        for t in dict.fromkeys(content_words(q)):
            if t in SYNONYMS:
                alts[t] = set(SYNONYMS[t])
        variants = [q]
        if alts:
            extra = sorted({a for s in alts.values() for a in s})
            variants.append(f"{q} {' '.join(extra)}")
        return Rewrite(question, q, variants, alts)


class LLMRewriter:
    name = "llm"
    SYSTEM = ("You rewrite a user's latest question for document search. Using the chat history, produce a "
              "standalone question (resolve pronouns and follow-ups) and up to 2 alternative phrasings that use "
              'different vocabulary. Reply ONLY with JSON: {"standalone": "...", "variants": ["...", "..."]}')

    def __init__(self, llm):
        if not hasattr(llm, "complete"):
            raise ValueError("rewriter='llm' needs llm='anthropic'")
        self.llm = llm

    def rewrite(self, question, history):
        hist = "\n".join(f"User: {h['q']}\nAssistant: {h['a'][:300]}" for h in history[-3:])
        text, tin, tout = self.llm.complete(self.SYSTEM, f"Chat history:\n{hist or '(none)'}\n\nLatest question: {question}", 250)
        try:
            d = json.loads(text[text.index("{"): text.rindex("}") + 1])
            standalone = str(d.get("standalone") or question).strip()
            variants = [standalone] + [str(v).strip() for v in d.get("variants", [])[:2] if str(v).strip()]
        except Exception:  # fall back safely: never fail a query because the rewriter misbehaved
            standalone, variants = question, [question]
        return Rewrite(question, standalone, variants, {}, tin, tout)


def make_rewriter(name: str, llm):
    return {"none": lambda: NoRewriter(), "rules": lambda: RuleRewriter(), "llm": lambda: LLMRewriter(llm)}[name]()
