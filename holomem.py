"""HoloMem's source-preserving retrieval and reader-context pipeline.

    memory = HoloMem(records, encoder, tokenizer)
    messages = memory.messages(question, select)

Supply records grouped by source in passage order, each with "session" and
"text" fields. The encoder follows SentenceTransformer.encode and the
tokenizer follows the reader's Hugging Face encode/decode interface.
The select(prompt) callback returns the selector model's response text.
Pass the resulting messages to your chat model to generate the answer.
"""

import json
import re

import numpy as np


SELECT_PROMPT = (
    "Given a question and numbered memory passages of DIFFERENT granularity "
    "(single utterances, consolidated findings, session excerpts), return the "
    "numbers of the {k} passages most useful for answering the question. "
    "Prefer whatever granularity answers it best.\n"
    'Output STRICT JSON only: {{"selected": [1, 3, ...]}}\n\n'
    "Question: {q}\n\n{passages}"
)
SYSTEM = (
    "You are an AI assistant that remembers past conversations with the user. "
    "Answer briefly. If the information is not mentioned in the conversation history, "
    "reply exactly: Not mentioned in the conversation."
)
DEW = (
    "Give only the direct answer, without an introduction or explanation. "
    "For a list, separate the answer items with commas. Preserve necessary names and dates. "
    "Do not add related facts that the question did not ask for. "
    "If the answer is unsupported, use the prescribed refusal."
)


def _anchors(reply, ranked):
    """Map one-based preview numbers to corpus positions, backfilling by rank."""
    match = re.search(r"\{.*\}", reply, re.DOTALL)
    try:
        result = json.loads(match.group()) if match else {}
    except json.JSONDecodeError:
        result = {}
    picks = result.get("selected", [])
    anchors = []
    if isinstance(picks, list):
        anchors = [ranked[n - 1] for n in picks if type(n) is int and 1 <= n <= len(ranked)]
    return list(dict.fromkeys([*anchors, *ranked]))[:5]


def _pack(texts, tokenizer, budget):
    """Keep the longest verbatim token prefix that fits the reader's budget."""
    full = "\n".join("- " + text for text in texts)
    tokens = tokenizer.encode(full, add_special_tokens=False)
    if len(tokens) <= budget:
        return full
    for end in range(budget, -1, -1):
        prefix = tokenizer.decode(tokens[:end], skip_special_tokens=False,
                                  clean_up_tokenization_spaces=False)
        if full.startswith(prefix) and len(tokenizer.encode(prefix, add_special_tokens=False)) <= budget:
            return prefix
    raise ValueError("Tokenizer could not decode a verbatim prefix")


class HoloMem:
    def __init__(self, records, encoder, tokenizer):
        self._texts, self._sessions = [], []
        for row in records:
            self._texts.append(row["text"])
            self._sessions.append(str(row["session"]))
        self._encoder = encoder
        self._tokenizer = tokenizer
        if self._texts:
            self._vectors = encoder.encode(self._texts, normalize_embeddings=True)

    def context(self, question, select, *, kind="passage", budget=2048):
        """Select up to five anchors and append their same-source neighbors."""
        if budget < 0:
            raise ValueError("Token budget must be nonnegative")
        if not self._texts or budget == 0:
            return ""
        query = self._encoder.encode([question], normalize_embeddings=True)[0]
        scores = self._vectors @ query
        ranked = np.argsort(-scores, kind="stable")[:20].tolist()
        previews = "\n".join(f"{n}. [{kind}] {self._texts[i][:400]}"
                             for n, i in enumerate(ranked, 1))
        reply = select(SELECT_PROMPT.format(q=question, k=min(5, len(ranked)), passages=previews))
        anchors = _anchors(reply, ranked)
        order = dict.fromkeys(anchors)
        for i in anchors:
            for neighbor in (i - 1, i + 1):
                if 0 <= neighbor < len(self._texts) and self._sessions[neighbor] == self._sessions[i]:
                    order[neighbor] = None
        return _pack((self._texts[i] for i in order), self._tokenizer, budget)

    def messages(self, question, select, *, kind="passage", budget=2048, dew=True):
        context = self.context(question, select, kind=kind, budget=budget)
        evidence = context if context.strip() else "(no relevant memory retrieved)"
        system = SYSTEM + "\n\nRetrieved memory context from past conversations:\n" + evidence
        if dew:
            system += "\n\n" + DEW
        return [{"role": "system", "content": system}, {"role": "user", "content": question}]
