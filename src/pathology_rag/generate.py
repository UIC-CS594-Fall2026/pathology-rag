import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

import requests

from .data import normalize_answer

YESNO_STARTS = ("is ", "are ", "does ", "do ", "did ", "was ", "were ", "can ", "has ", "have ", "will ",
                "could ", "should ")


def is_yesno_question(q):
    return q.lower().strip().startswith(YESNO_STARTS)


SYSTEM = ("You help describe pathology teaching images for research and teaching. You cannot see the "
          "query image. You only see question and answer pairs from reference images that look similar "
          "to it. Use only what the references support. Never give a diagnosis for a patient.")


def format_references(neighbors, per_image=8):
    lines = []
    for i, nb in enumerate(neighbors, 1):
        # open answers carry the most content, then yes/no pairs answered yes
        qa = [q for q in nb["qa"] if q["type"] == "open"] + \
             [q for q in nb["qa"] if q["type"] == "yesno" and normalize_answer(q["a"]) == "yes"]
        seen, pairs = set(), []
        for q in qa:
            key = (q["q"].lower(), q["a"].lower())
            if key not in seen:
                seen.add(key)
                pairs.append(f"   - Q: {q['q']} A: {q['a']}")
        lines.append(f"[{i}] similarity {nb['score']:.3f}")
        lines.extend(pairs[:per_image])
    return "\n".join(lines)


def describe_prompt(neighbors):
    return f"""Reference images, most similar first, with their question and answer pairs:
{format_references(neighbors)}

Write a description of the query image in 3 to 5 sentences: the likely organ or tissue, the main
findings, and anything about stain or technique. State only what the references support and cite
them like [1] or [2][3] at the end of each sentence. If the references disagree, say so. If the
similarity scores are low (below about 0.90), say the match is weak.
Then add a line "Evidence: [..]" listing the references you used, and a line
"Confidence: low", "Confidence: medium" or "Confidence: high"."""


def closed_describe_prompt():
    return """Describe a pathology image in 3 to 5 sentences: the likely organ or tissue, the main
findings, and anything about stain or technique. End with a line "Confidence: low", "Confidence: medium" or
"Confidence: high"."""


def answer_prompt(question, evidence):
    refs = "\n".join(f"[{e['ref']}] Q: {e['q']} A: {e['a']}" for e in evidence)
    return f"""Question and answer pairs from reference images similar to the query image:
{refs}

Question about the query image: {question}
{answer_format(question)}"""


def closed_answer_prompt(question):
    return f"""Question about a pathology image: {question}
{answer_format(question)}"""


def answer_format(question):
    if is_yesno_question(question):
        return "Reply with exactly one word: yes or no."
    return "Reply with a short phrase of at most 5 words and nothing else."


def clean_answer(text, question):
    text = text.strip().split("\n")[0].strip().strip('."\'')
    text = re.sub(r"^(answer|a)\s*:\s*", "", text, flags=re.I)
    if is_yesno_question(question):
        t = text.lower()
        if t.startswith("yes"):
            return "yes"
        if t.startswith("no"):
            return "no"
        return "yes" if "yes" in t and "no" not in t else "no"
    return " ".join(text.split()[:8])


class DiskCache:
    def __init__(self, path):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)

    def key(self, **parts):
        return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()

    def get(self, key):
        f = self.path / key[:2] / f"{key}.json"
        if f.exists():
            return json.loads(f.read_text())["text"]
        return None

    def put(self, key, text, **meta):
        f = self.path / key[:2] / f"{key}.json"
        f.parent.mkdir(exist_ok=True)
        f.write_text(json.dumps({"text": text, **meta}))


class LLMGenerator:
    """Shared prompt logic. Subclasses implement _call(system, prompt)."""

    def __init__(self, model, cache_dir, temperature=0.0, num_ctx=4096, timeout=300, seed=42):
        self.model = model
        self.temperature = temperature
        self.num_ctx = num_ctx
        self.timeout = timeout
        self.seed = seed
        self.cache = DiskCache(cache_dir)
        self.last_cached = False

    def generate(self, prompt, system=SYSTEM, max_tokens=300):
        key = self.cache.key(backend=type(self).__name__, model=self.model, system=system, prompt=prompt,
                             temperature=self.temperature, num_ctx=self.num_ctx, max_tokens=max_tokens,
                             seed=self.seed)
        hit = self.cache.get(key)
        self.last_cached = hit is not None
        if hit is not None:
            return hit
        text = self._call(system, prompt, max_tokens)
        self.cache.put(key, text, model=self.model)
        return text

    def describe(self, neighbors):
        if not neighbors:
            return self.generate(closed_describe_prompt(), system=SYSTEM.split(" You cannot")[0])
        return self.generate(describe_prompt(neighbors))

    def answer(self, question, evidence):
        if not evidence:
            text = self.generate(closed_answer_prompt(question), system=SYSTEM.split(" You cannot")[0],
                                 max_tokens=20)
        else:
            text = self.generate(answer_prompt(question, evidence), max_tokens=20)
        return clean_answer(text, question)


class OllamaGenerator(LLMGenerator):
    def __init__(self, model, cache_dir, url="http://localhost:11434", **kw):
        super().__init__(model, cache_dir, **kw)
        self.url = url.rstrip("/")

    def _call(self, system, prompt, max_tokens):
        r = requests.post(f"{self.url}/api/chat", timeout=self.timeout, json={
            "model": self.model, "stream": False,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            "options": {"temperature": self.temperature, "num_ctx": self.num_ctx, "seed": self.seed,
                        "num_predict": max_tokens}})
        r.raise_for_status()
        return r.json()["message"]["content"]


class OpenAICompatibleGenerator(LLMGenerator):
    """Any server with the OpenAI chat completions API. Needs OPENAI_API_KEY (and OPENAI_BASE_URL)."""

    def __init__(self, model, cache_dir, **kw):
        super().__init__(model, cache_dir, **kw)
        self.url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.key = os.environ["OPENAI_API_KEY"]

    def _call(self, system, prompt, max_tokens):
        r = requests.post(f"{self.url}/chat/completions", timeout=self.timeout,
                          headers={"Authorization": f"Bearer {self.key}"}, json={
                              "model": self.model, "temperature": self.temperature, "max_tokens": max_tokens,
                              "messages": [{"role": "system", "content": system},
                                           {"role": "user", "content": prompt}]})
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]


class ExtractiveGenerator:
    """No LLM. Answers by a similarity weighted vote over the evidence answers, and
    describes with a template built from the best supported answers."""

    model = "extractive"
    last_cached = False

    def answer(self, question, evidence):
        if not evidence:
            return "yes" if is_yesno_question(question) else ""
        votes = Counter()
        yesno = is_yesno_question(question)
        for e in evidence:
            a = normalize_answer(e["a"])
            if yesno != (a in ("yes", "no")):
                continue
            votes[a] += max(e["score"], 0) + 1e-6
        if not votes:
            return "yes" if yesno else normalize_answer(evidence[0]["a"])
        return votes.most_common(1)[0][0]

    def describe(self, neighbors):
        if not neighbors:
            return "No reference images, so there is nothing to describe.\nConfidence: low"
        organ_w, finding_w, finding_refs = Counter(), Counter(), defaultdict(set)
        for i, nb in enumerate(neighbors, 1):
            w = max(nb["score"], 0)
            for o in nb["organs"]:
                organ_w[o] += w
            for q in nb["qa"]:
                a = normalize_answer(q["a"])
                if q["type"] == "open" and len(a) > 2 and not q["q"].lower().startswith("how many"):
                    finding_w[a] += w
                    finding_refs[a].add(i)
        parts = []
        if organ_w:
            organ, _ = organ_w.most_common(1)[0]
            refs = [i for i, nb in enumerate(neighbors, 1) if organ in nb["organs"]]
            parts.append(f"The most similar reference images point to the {organ.replace('_', ' ')} "
                         f"system {cite(refs)}.")
        top = [a for a, _ in finding_w.most_common(4)]
        if top:
            parts.append("Their descriptions mention " + "; ".join(f"{a} {cite(sorted(finding_refs[a]))}"
                                                                  for a in top) + ".")
        best = neighbors[0]["score"]
        conf = "high" if best >= 0.95 else "medium" if best >= 0.9 else "low"
        if conf == "low":
            parts.append("The closest reference is not very similar, so treat this with caution.")
        refs_used = sorted({i for a in top for i in finding_refs[a]})
        return " ".join(parts) + f"\nEvidence: {cite(refs_used)}\nConfidence: {conf}"


def cite(refs):
    return "".join(f"[{r}]" for r in refs)


def get_generator(cfg, backend=None, model=None):
    g = cfg["generation"]
    backend = backend or g["backend"]
    cache = Path(cfg["paths"]["cache"]) / "llm"
    kw = dict(temperature=g["temperature"], num_ctx=g["num_ctx"], timeout=g["timeout"], seed=cfg["seed"])
    if backend == "extractive":
        return ExtractiveGenerator()
    if backend == "ollama":
        return OllamaGenerator(model or g["model"], cache, g["ollama_url"], **kw)
    if backend == "openai":
        return OpenAICompatibleGenerator(model or g["model"], cache, **kw)
    raise ValueError(f"unknown generator backend {backend}")
