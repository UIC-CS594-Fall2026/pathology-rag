"""Experiments A (retrieval), B (question answering), C (descriptions), F (abstention)
and G (knowledge base size). All of them use the saved embeddings and an exact index."""
import csv
import json
import random
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np

from .config import run_info, save_json
from .data import load_records, normalize_answer, tag_organs
from .generate import ExtractiveGenerator, get_generator
from .retrieve import Retriever, confidence
from .store import build_collections

SIGNALS = ["top1", "gap", "organ_agreement", "answer_agreement"]


# ---------- metrics ----------

def exact_match(pred, gold):
    return float(normalize_answer(pred) == normalize_answer(gold))


def token_f1(pred, gold):
    p, g = normalize_answer(pred).split(), normalize_answer(gold).split()
    if not p or not g:
        return float(p == g)
    common = sum((Counter(p) & Counter(g)).values())
    if common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(g)
    return 2 * prec * rec / (prec + rec)


def contains(pred, gold):
    g = normalize_answer(gold)
    return float(bool(g) and re.search(r"\b" + re.escape(g) + r"\b", normalize_answer(pred)) is not None)


def bootstrap_ci(values, n=1000, seed=42):
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    means = [values[rng.integers(0, len(values), len(values))].mean() for _ in range(n)]
    return [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)]


def summarize(values):
    return {"mean": round(float(np.mean(values)), 4) if len(values) else None, "ci95": bootstrap_ci(values),
            "n": len(values)}


# ---------- shared setup ----------

class EvalContext:
    def __init__(self, cfg, include_near_duplicates=False, image_subset=None):
        self.cfg = cfg
        self.records = load_records(cfg["paths"]["records"])
        self.by_key = {(r["split"], r["id"]): r for r in self.records}
        emb = Path(cfg["paths"]["embeddings"])
        self.img_vecs = np.load(emb / "images.npy")
        self.img_row = {tuple(x): i for i, x in enumerate(json.load(open(emb / "images_ids.json")))}
        self.q_vecs = np.load(emb / "questions.npy")
        self.q_row = {tuple(x): i for i, x in enumerate(json.load(open(emb / "qa_ids.json")))}
        images, qa = build_collections(cfg, self.records, emb, "flat", image_subset=image_subset)
        self.retriever = Retriever(images, qa, [r for r in self.records
                                                if r["split"] == "train" and (image_subset is None
                                                                              or r["id"] in image_subset)],
                                   self.q_vecs, json.load(open(emb / "qa_ids.json")), cfg["seed"])
        leak = json.load(open(Path(cfg["paths"]["results"]) / "leakage.json"))
        self.excluded = {s: {x["id"] for x in leak.get(s, [])} for s in ["validation", "test"]}
        self.include_near_duplicates = include_near_duplicates
        self._nb_cache = {}

    def neighbors(self, rec, k):
        # the exact index always gives the same answer, so remember it per image
        key = (rec["split"], rec["id"], k)
        if key not in self._nb_cache:
            self._nb_cache[key] = self.retriever.image_neighbors(self.image_vec(rec), k)
        return self._nb_cache[key]

    def split(self, split):
        skip = set() if self.include_near_duplicates else self.excluded.get(split, set())
        return [r for r in self.records if r["split"] == split and r["id"] not in skip]

    def image_vec(self, rec):
        return self.img_vecs[self.img_row[(rec["split"], rec["id"])]]

    def question_vec(self, rec, j):
        return self.q_vecs[self.q_row[(rec["split"], rec["id"], j)]]


def qa_sample(ctx, split, n_per_type, seed=42):
    """Stratified sample of (record, qa index) pairs: n yes/no and n open questions."""
    pairs = {"yesno": [], "open": []}
    for r in ctx.split(split):
        for j, q in enumerate(r["qa"]):
            pairs[q["type"]].append((r["id"], j))
    rng = random.Random(seed)
    out = []
    for t in ["yesno", "open"]:
        out += rng.sample(pairs[t], min(n_per_type, len(pairs[t])))
    return [(ctx.by_key[(split, iid)], j) for iid, j in out]


# ---------- A: retrieval quality ----------

def organ_precision(ctx, recs, ks=(1, 5, 10), method="image", seed=42):
    rng = random.Random(seed)
    out = {k: [] for k in ks}
    for r in recs:
        if not r["organs"]:
            continue
        if method == "image":
            nbs = ctx.neighbors(r, max(ks))
        else:
            nbs = ctx.retriever.random_neighbors(max(ks), rng)
        for k in ks:
            out[k].append(np.mean([bool(set(nb["organs"]) & set(r["organs"])) for nb in nbs[:k]]))
    return {f"p@{k}": summarize(v) for k, v in out.items()}


def evidence_for(ctx, method, rec, j, k, n, weight, rng=None):
    qvec = ctx.question_vec(rec, j)
    if method == "text_only":
        return ctx.retriever.text_only_context(qvec, n)
    if method == "random":
        nbs = ctx.retriever.random_neighbors(k, rng)
    else:
        nbs = ctx.neighbors(rec, k)
    w = 0.0 if method == "image" else weight
    return ctx.retriever.question_context(nbs, qvec, n, w)


def answer_recall(ctx, recs, methods, k, n, weight, seed=42):
    """Share of open test questions whose gold answer appears among the evidence answers."""
    rng = random.Random(seed)
    hits = {m: [] for m in methods}
    for r in recs:
        for j, q in enumerate(r["qa"]):
            if q["type"] != "open":
                continue
            gold = normalize_answer(q["a"])
            for m in methods:
                ev = evidence_for(ctx, m, r, j, k, n, weight, rng)
                hits[m].append(float(gold in {normalize_answer(e["a"]) for e in ev}))
    return {m: summarize(v) for m, v in hits.items()}


def image_answer_recall(ctx, recs, ks=(1, 5, 10), seed=42):
    """Same, but the evidence is every QA pair of the top k images (no question scoring)."""
    rng = random.Random(seed)
    out = {"image": {k: [] for k in ks}, "random": {k: [] for k in ks}}
    for r in recs:
        opens = [normalize_answer(q["a"]) for q in r["qa"] if q["type"] == "open"]
        if not opens:
            continue
        for method in out:
            nbs = (ctx.neighbors(r, max(ks)) if method == "image"
                   else ctx.retriever.random_neighbors(max(ks), rng))
            for k in ks:
                pool = {normalize_answer(q["a"]) for nb in nbs[:k] for q in nb["qa"]}
                out[method][k].extend(float(g in pool) for g in opens)
    return {m: {f"recall@{k}": summarize(v) for k, v in d.items()} for m, d in out.items()}


def tune_on_validation(ctx, n=12):
    """Pick k and the question weight by answer recall on validation open questions."""
    val = ctx.split("validation")
    grid = []
    for k in [3, 5, 10]:
        for w in [0.0, 0.25, 0.5, 1.0, 2.0]:
            res = answer_recall(ctx, val, ["question_aware"], k, n, w)["question_aware"]
            grid.append({"k": k, "weight": w, "n": n, "recall": res["mean"]})
            print(f"  tune k={k} w={w}: {res['mean']:.4f}")
    best = max(grid, key=lambda g: g["recall"])
    return best, grid


def run_retrieval_eval(cfg):
    out_dir = Path(cfg["paths"]["results"])
    ctx = EvalContext(cfg)
    best, grid = tune_on_validation(ctx, cfg["retrieval"]["n_qa"])
    print("best on validation:", best)
    save_json({"best": best, "grid": grid, "run": run_info(cfg)}, out_dir / "tuning.json")
    k, n, w = best["k"], best["n"], best["weight"]

    res = {"tuned": best}
    for label, c in [("excluding_near_duplicates", ctx), ("all_test_images", EvalContext(cfg, True))]:
        test = c.split("test")
        res[label] = {
            "n_test_images": len(test),
            "organ_precision": {m: organ_precision(c, test, method=m) for m in ["image", "random"]},
            "image_answer_recall": image_answer_recall(c, test),
            "evidence_answer_recall": {
                f"n={nn}": answer_recall(c, test, ["image", "question_aware", "text_only", "random"], k, nn, w)
                for nn in [5, n, 25]},
        }
    res["run"] = run_info(cfg)
    save_json(res, out_dir / "A_retrieval.json")
    write_retrieval_md(res, out_dir / "A_retrieval.md")
    plot_retrieval(res, out_dir / "figures")
    return res


def write_retrieval_md(res, path):
    r = res["excluding_near_duplicates"]
    lines = [f"# A. Retrieval quality ({r['n_test_images']} test images, near duplicates excluded)", "",
             "| Organ precision | image retrieval | random |", "|---|---|---|"]
    for key in ["p@1", "p@5", "p@10"]:
        a, b = r["organ_precision"]["image"][key], r["organ_precision"]["random"][key]
        lines.append(f"| {key} | {a['mean']:.3f} {a['ci95']} | {b['mean']:.3f} {b['ci95']} |")
    lines += ["", "| Answer recall, all QA of top k images | image | random |", "|---|---|---|"]
    for key in ["recall@1", "recall@5", "recall@10"]:
        a, b = r["image_answer_recall"]["image"][key], r["image_answer_recall"]["random"][key]
        lines.append(f"| {key} | {a['mean']:.3f} | {b['mean']:.3f} |")
    lines += ["", f"Evidence answer recall (tuned k={res['tuned']['k']}, weight={res['tuned']['weight']})", "",
              "| QA pairs kept | image only | question aware | text only | random images |", "|---|---|---|---|---|"]
    for nn, d in r["evidence_answer_recall"].items():
        lines.append(f"| {nn} | " + " | ".join(f"{d[m]['mean']:.3f}" for m in
                                                 ["image", "question_aware", "text_only", "random"]) + " |")
    a = res["all_test_images"]
    lines += ["", f"With the near duplicate test images included ({a['n_test_images']} images): organ p@1 "
              f"{a['organ_precision']['image']['p@1']['mean']:.3f}, answer recall@5 "
              f"{a['image_answer_recall']['image']['recall@5']['mean']:.3f}."]
    Path(path).write_text("\n".join(lines) + "\n")


def plot_retrieval(res, fig_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig_dir.mkdir(parents=True, exist_ok=True)
    r = res["excluding_near_duplicates"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ks = [1, 5, 10]
    for m in ["image", "random"]:
        ax[0].plot(ks, [r["organ_precision"][m][f"p@{k}"]["mean"] for k in ks], "o-", label=m)
        ax[1].plot(ks, [r["image_answer_recall"][m][f"recall@{k}"]["mean"] for k in ks], "o-", label=m)
    ax[0].set(title="Organ tag precision@k", xlabel="k", ylim=(0, 1))
    ax[1].set(title="Answer recall@k (all QA of top k images)", xlabel="k", ylim=(0, 1))
    for a in ax:
        a.legend()
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "A_retrieval.png", dpi=150)
    plt.close(fig)


# ---------- B: question answering ----------

CONDITIONS = ["closed_book", "extractive", "rag", "rag_random"]


def answer_one(ctx, gen, extractive, condition, rec, j, k, n, w, rng):
    q = rec["qa"][j]["q"]
    if condition == "closed_book":
        return gen.answer(q, []), None
    if condition == "rag_random":
        nbs = ctx.retriever.random_neighbors(k, rng)
    else:
        nbs = ctx.neighbors(rec, k)
    ev = ctx.retriever.question_context(nbs, ctx.question_vec(rec, j), n, w)
    g = extractive if condition == "extractive" else gen
    return g.answer(q, ev), confidence(nbs)


def score_rows(rows):
    out = {}
    yn = [r for r in rows if r["type"] == "yesno"]
    op = [r for r in rows if r["type"] == "open"]
    out["yesno_accuracy"] = summarize([exact_match(r["pred"], r["gold"]) for r in yn])
    out["open_exact_match"] = summarize([exact_match(r["pred"], r["gold"]) for r in op])
    out["open_token_f1"] = summarize([token_f1(r["pred"], r["gold"]) for r in op])
    out["open_contains"] = summarize([contains(r["pred"], r["gold"]) for r in op])
    out["latency_mean_s"] = round(float(np.mean([r["seconds"] for r in rows])), 4) if rows else None
    return out


def run_qa(ctx, cfg, sample, conditions, model, tuned, log_every=200):
    gen = get_generator(cfg, "ollama", model)
    extractive = ExtractiveGenerator()
    rng = random.Random(cfg["seed"])
    k, n, w = tuned["k"], tuned["n"], tuned["weight"]
    results = {}
    for cond in conditions:
        rows = []
        t0 = time.time()
        for i, (rec, j) in enumerate(sample):
            t = time.time()
            pred, conf = answer_one(ctx, gen, extractive, cond, rec, j, k, n, w, rng)
            qa = rec["qa"][j]
            rows.append({"image_id": rec["id"], "qa_index": j, "type": qa["type"], "question": qa["q"],
                         "gold": qa["a"], "pred": pred, "seconds": time.time() - t,
                         "cached": getattr(gen, "last_cached", False) if cond != "extractive" else False,
                         "confidence": conf})
            if log_every and (i + 1) % log_every == 0:
                print(f"  {cond}: {i + 1}/{len(sample)} ({time.time() - t0:.0f}s)", flush=True)
        results[cond] = rows
    return results


def load_tuned(cfg):
    f = Path(cfg["paths"]["results"]) / "tuning.json"
    if f.exists():
        return json.load(open(f))["best"]
    r = cfg["retrieval"]
    return {"k": r["k_images"], "n": r["n_qa"], "weight": r["question_weight"]}


def run_qa_eval(cfg, n_per_type=1000, extra_model=None, extra_only=False):
    """extra_only: keep the saved predictions and only add the extra model's conditions."""
    out_dir = Path(cfg["paths"]["results"])
    ctx = EvalContext(cfg)
    tuned = load_tuned(cfg)
    sample = qa_sample(ctx, "test", n_per_type, cfg["seed"])
    model = cfg["generation"]["model"]
    print(f"B: {len(sample)} test QA pairs, model {model}, tuned {tuned}")
    if extra_only:
        results = json.load(open(out_dir / "B_qa_predictions.json"))
    else:
        results = run_qa(ctx, cfg, sample, CONDITIONS, model, tuned)
    if extra_model:
        # skip conditions we already have, so their saved latencies stay real (not cache hits)
        todo = [c for c in ["closed_book", "rag"] if f"{c}_{extra_model}" not in results]
        for c, rows in run_qa(ctx, cfg, sample, todo, extra_model, tuned).items():
            results[f"{c}_{extra_model}"] = rows
    summary = {c: score_rows(rows) for c, rows in results.items()}
    # latency without cache hits, for an honest number on reruns
    for c, rows in results.items():
        fresh = [r["seconds"] for r in rows if not r["cached"]]
        summary[c]["latency_uncached_mean_s"] = round(float(np.mean(fresh)), 4) if fresh else None
        rows_yn = [r for r in rows if r["type"] == "yesno"]
        summary[c]["yes_share_of_yesno_predictions"] = round(
            float(np.mean([normalize_answer(r["pred"]) == "yes" for r in rows_yn])), 4) if rows_yn else None
    gold_yn = [normalize_answer(rec["qa"][j]["a"]) for rec, j in sample if rec["qa"][j]["type"] == "yesno"]
    out = {"model": model, "tuned": tuned, "n_pairs": len(sample), "summary": summary,
           "gold_yes_share_of_yesno": round(float(np.mean([a == "yes" for a in gold_yn])), 4), "run": run_info(cfg)}
    save_json(out, out_dir / "B_qa.json")
    save_json(results, out_dir / "B_qa_predictions.json")
    write_qa_md(out, out_dir / "B_qa.md")
    return out


def write_qa_md(out, path):
    lines = [f"# B. Question answering ({out['n_pairs']} test QA pairs, {out['model']})", "",
             "| Condition | yes/no accuracy | open exact match | open token F1 | open contains | latency (s) |",
             "|---|---|---|---|---|---|"]
    for c, s in out["summary"].items():
        cells = [f"{s[m]['mean']:.3f} [{s[m]['ci95'][0]:.3f}, {s[m]['ci95'][1]:.3f}]"
                 for m in ["yesno_accuracy", "open_exact_match", "open_token_f1", "open_contains"]]
        lat = s.get("latency_uncached_mean_s") or s["latency_mean_s"]
        lines.append(f"| {c} | " + " | ".join(cells) + f" | {lat:.3f} |")
    Path(path).write_text("\n".join(lines) + "\n")


# ---------- C: descriptions ----------

def fact_recall(text, rec):
    facts = {normalize_answer(q["a"]) for q in rec["qa"]
             if q["type"] == "open" and not q["q"].lower().startswith("how many")}
    facts = {f for f in facts if len(f) > 2}
    if not facts:
        return None
    norm = normalize_answer(text)
    return sum(re.search(r"\b" + re.escape(f) + r"\b", norm) is not None for f in facts) / len(facts)


def organ_hit(text, rec):
    if not rec["organs"]:
        return None
    return float(bool(set(tag_organs(text)) & set(rec["organs"])))


def run_description_eval(cfg, n_images=100):
    out_dir = Path(cfg["paths"]["results"])
    ctx = EvalContext(cfg)
    tuned = load_tuned(cfg)
    rng = random.Random(cfg["seed"])
    test = [r for r in ctx.split("test") if fact_recall("", r) is not None]
    chosen = rng.sample(test, min(n_images, len(test)))
    gen = get_generator(cfg, "ollama", cfg["generation"]["model"])
    extractive = ExtractiveGenerator()
    rows = []
    for i, rec in enumerate(chosen):
        nbs = ctx.neighbors(rec, tuned["k"])
        texts = {"rag": gen.describe(nbs), "closed_book": gen.describe([]), "extractive": extractive.describe(nbs)}
        for cond, text in texts.items():
            rows.append({"image_id": rec["id"], "path": rec["path"], "condition": cond, "text": text,
                         "fact_recall": fact_recall(text, rec), "organ_hit": organ_hit(text, rec),
                         "confidence": confidence(nbs)})
        if (i + 1) % 20 == 0:
            print(f"  C: {i + 1}/{len(chosen)}", flush=True)
    summary = {}
    for cond in ["rag", "closed_book", "extractive"]:
        rs = [r for r in rows if r["condition"] == cond]
        summary[cond] = {"fact_recall": summarize([r["fact_recall"] for r in rs]),
                         "organ_hit_rate": summarize([r["organ_hit"] for r in rs if r["organ_hit"] is not None])}
    out = {"n_images": len(chosen), "model": cfg["generation"]["model"], "summary": summary, "run": run_info(cfg)}
    save_json(out, out_dir / "C_descriptions.json")
    save_json(rows, out_dir / "C_description_texts.json")
    lines = [f"# C. Descriptions ({len(chosen)} test images, {out['model']})", "",
             "| Condition | fact recall | organ tag hit rate |", "|---|---|---|"]
    for c, s in summary.items():
        lines.append(f"| {c} | {s['fact_recall']['mean']:.3f} {s['fact_recall']['ci95']} | "
                     f"{s['organ_hit_rate']['mean']:.3f} {s['organ_hit_rate']['ci95']} |")
    (out_dir / "C_descriptions.md").write_text("\n".join(lines) + "\n")
    write_manual_review(rows, ctx, out_dir / "manual_review.csv", n=20, seed=cfg["seed"])
    return out


def write_manual_review(rows, ctx, path, n=20, seed=42):
    if Path(path).exists():
        print(f"  {path} exists, not overwriting (it may hold the team's ratings)")
        return
    rag = [r for r in rows if r["condition"] == "rag"]
    pick = random.Random(seed).sample(rag, min(n, len(rag)))
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "image_path", "generated_description", "ground_truth_qa",
                    "rating (correct / partly correct / wrong)", "unsupported_claim (yes/no)", "notes"])
        for r in pick:
            rec = ctx.by_key[("test", r["image_id"])]
            truth = " | ".join(f"{q['q']} -> {q['a']}" for q in rec["qa"])
            w.writerow([r["image_id"], r["path"], r["text"], truth, "", "", ""])


# ---------- F: abstention ----------

def risk_coverage(scores, correct):
    """Sort by confidence, high first. For each coverage level, accuracy on the answered part."""
    order = np.argsort(-np.asarray(scores), kind="stable")
    c = np.asarray(correct, dtype=float)[order]
    cum = np.cumsum(c) / np.arange(1, len(c) + 1)
    coverage = np.arange(1, len(c) + 1) / len(c)
    return coverage, cum


def aurc(scores, correct):
    cov, acc = risk_coverage(scores, correct)
    return float(np.mean(1 - acc))


def correctness(row):
    if row["type"] == "yesno":
        return exact_match(row["pred"], row["gold"])
    return token_f1(row["pred"], row["gold"])


def run_abstention_eval(cfg, n_val_per_type=1000, target_coverage=0.8):
    out_dir = Path(cfg["paths"]["results"])
    ctx = EvalContext(cfg)
    tuned = load_tuned(cfg)
    model = cfg["generation"]["model"]
    # validation run to choose the signal and the threshold
    val_sample = qa_sample(ctx, "validation", n_val_per_type, cfg["seed"])
    print(f"F: {len(val_sample)} validation QA pairs")
    val_rows = run_qa(ctx, cfg, val_sample, ["rag"], model, tuned)["rag"]
    val_correct = [correctness(r) for r in val_rows]
    choice = {}
    for s in SIGNALS:
        choice[s] = aurc([r["confidence"][s] for r in val_rows], val_correct)
    best = min(choice, key=choice.get)
    vals = np.array([r["confidence"][best] for r in val_rows])
    threshold = float(np.quantile(vals, 1 - target_coverage))
    th = {"signal": best, "value": round(threshold, 4), "target_coverage": target_coverage,
          "validation_aurc": {k: round(v, 4) for k, v in choice.items()}}
    save_json(th, out_dir / "abstain" / "threshold.json")
    print("  chosen:", th)

    # test: the RAG rows from B, and the descriptions from C
    test_rows = json.load(open(out_dir / "B_qa_predictions.json"))["rag"]
    test_correct = [correctness(r) for r in test_rows]
    res = {"threshold": th, "test_qa": {}, "test_descriptions": {}}
    for s in SIGNALS:
        sc = [r["confidence"][s] for r in test_rows]
        res["test_qa"][s] = {"aurc": round(aurc(sc, test_correct), 4)}
    res["test_qa"]["random_order_aurc"] = round(float(1 - np.mean(test_correct)), 4)
    sc = np.array([r["confidence"][best] for r in test_rows])
    answered = sc >= threshold
    res["test_qa"]["at_threshold"] = {
        "coverage": round(float(answered.mean()), 4),
        "score_answered": round(float(np.mean(np.array(test_correct)[answered])), 4),
        "score_abstained": round(float(np.mean(np.array(test_correct)[~answered])), 4) if (~answered).any() else None,
        "score_all": round(float(np.mean(test_correct)), 4)}
    desc = [r for r in json.load(open(out_dir / "C_description_texts.json")) if r["condition"] == "rag"]
    dsc = np.array([r["confidence"][best] for r in desc])
    dfr = np.array([r["fact_recall"] for r in desc])
    d_ans = dsc >= threshold
    res["test_descriptions"] = {
        "coverage": round(float(d_ans.mean()), 4),
        "fact_recall_answered": round(float(dfr[d_ans].mean()), 4) if d_ans.any() else None,
        "fact_recall_abstained": round(float(dfr[~d_ans].mean()), 4) if (~d_ans).any() else None,
        "fact_recall_all": round(float(dfr.mean()), 4)}
    res["run"] = run_info(cfg)
    save_json(res, out_dir / "F_abstention.json")
    save_json(val_rows, out_dir / "abstain" / "validation_predictions.json")
    plot_abstention(test_rows, test_correct, desc, dfr, th, out_dir / "figures" / "F_risk_coverage.png")
    lines = ["# F. Abstention", "",
             f"Signal chosen on validation: {best}, threshold {th['value']} (target coverage {target_coverage}).", "",
             "| Signal | test AURC (lower is better) |", "|---|---|"]
    for s in SIGNALS:
        lines.append(f"| {s} | {res['test_qa'][s]['aurc']:.4f} |")
    lines.append(f"| random order | {res['test_qa']['random_order_aurc']:.4f} |")
    a = res["test_qa"]["at_threshold"]
    lines += ["", f"At the threshold on test QA: coverage {a['coverage']:.3f}, score on answered "
              f"{a['score_answered']:.3f}, on abstained {a['score_abstained']}, overall {a['score_all']:.3f}. "
              "Score is accuracy for yes/no and token F1 for open questions.",
              f"Descriptions: coverage {res['test_descriptions']['coverage']:.3f}, fact recall answered "
              f"{res['test_descriptions']['fact_recall_answered']}, abstained "
              f"{res['test_descriptions']['fact_recall_abstained']}."]
    (out_dir / "F_abstention.md").write_text("\n".join(lines) + "\n")
    return res


def plot_abstention(rows, correct, desc, dfr, th, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    for t, title, a in [("yesno", "Yes/no accuracy", ax[0]), ("open", "Open token F1", ax[1])]:
        idx = [i for i, r in enumerate(rows) if r["type"] == t]
        for s in SIGNALS:
            cov, acc = risk_coverage([rows[i]["confidence"][s] for i in idx], [correct[i] for i in idx])
            a.plot(cov, acc, label=s)
        a.axhline(np.mean([correct[i] for i in idx]), color="gray", ls="--", lw=1, label="no abstention")
        a.set(title=f"{title} on answered questions", xlabel="coverage")
    for s in SIGNALS:
        cov, acc = risk_coverage([r["confidence"][s] for r in desc], dfr)
        ax[2].plot(cov, acc, label=s)
    ax[2].set(title="Description fact recall on answered images", xlabel="coverage")
    for a in ax:
        a.axvline(th["target_coverage"], color="k", lw=0.8, ls=":")
        a.grid(alpha=0.3)
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------- G: knowledge base size ----------

def kb_summary(rows):
    metrics = [k for k in rows[0] if k not in ("fraction", "seed", "train_images")]
    out = {}
    for frac in dict.fromkeys(r["fraction"] for r in rows):
        rs = [r for r in rows if r["fraction"] == frac]
        out[str(frac)] = {"train_images": rs[0]["train_images"], "seeds": len(rs),
                          **{m: {"mean": round(float(np.mean([r[m] for r in rs])), 4),
                                 "std": round(float(np.std([r[m] for r in rs])), 4)} for m in metrics}}
    return out


def run_kb_size_eval(cfg, fractions=(0.1, 0.25, 0.5, 1.0), seeds=(42, 43, 44), n_per_type=500):
    out_dir = Path(cfg["paths"]["results"])
    full = EvalContext(cfg)
    tuned = load_tuned(cfg)
    train_ids = sorted(r["id"] for r in full.records if r["split"] == "train")
    test = full.split("test")
    rows = []
    for frac in fractions:
        for seed in (seeds if frac < 1.0 else seeds[:1]):
            subset = set(random.Random(seed).sample(train_ids, int(round(frac * len(train_ids)))))
            ctx = EvalContext(cfg, image_subset=subset)
            op = organ_precision(ctx, test, ks=(5,))["p@5"]["mean"]
            ir = image_answer_recall(ctx, test, ks=(5,))["image"]["recall@5"]["mean"]
            qr = answer_recall(ctx, test, ["question_aware"], tuned["k"], tuned["n"], tuned["weight"])
            sample = qa_sample(ctx, "test", n_per_type, cfg["seed"])
            qa_rows = run_qa(ctx, cfg, sample, ["rag"], cfg["generation"]["model"], tuned, log_every=0)["rag"]
            s = score_rows(qa_rows)
            rows.append({"fraction": frac, "seed": seed, "train_images": len(subset), "organ_p@5": op,
                         "image_answer_recall@5": ir, "question_aware_recall": qr["question_aware"]["mean"],
                         "rag_yesno_accuracy": s["yesno_accuracy"]["mean"],
                         "rag_open_token_f1": s["open_token_f1"]["mean"],
                         "rag_open_exact_match": s["open_exact_match"]["mean"]})
            print("  G:", rows[-1], flush=True)
    out = {"rows": rows, "summary": kb_summary(rows), "n_qa_pairs": 2 * n_per_type, "tuned": tuned,
           "run": run_info(cfg)}
    save_json(out, out_dir / "G_kb_size.json")
    metrics = ["organ_p@5", "image_answer_recall@5", "question_aware_recall", "rag_yesno_accuracy",
               "rag_open_token_f1"]
    lines = ["# G. Knowledge base size", "", "| train images | " + " | ".join(metrics) + " |",
             "|---" * (len(metrics) + 1) + "|"]
    agg = {}
    for frac in fractions:
        rs = [r for r in rows if r["fraction"] == frac]
        agg[frac] = {m: (float(np.mean([r[m] for r in rs])), float(np.std([r[m] for r in rs]))) for m in metrics}
        lines.append(f"| {frac:.0%} ({rs[0]['train_images']}) | " +
                     " | ".join(f"{agg[frac][m][0]:.3f} ± {agg[frac][m][1]:.3f}" for m in metrics) + " |")
    lines.append("\nMean ± std over seeds 42, 43, 44 (one run at 100%).")
    (out_dir / "G_kb_size.md").write_text("\n".join(lines) + "\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 4))
    xs = [rows[[r["fraction"] for r in rows].index(f)]["train_images"] for f in fractions]
    for m in metrics:
        ax.errorbar(xs, [agg[f][m][0] for f in fractions], yerr=[agg[f][m][1] for f in fractions],
                    marker="o", capsize=3, label=m)
    ax.set(xscale="log", xlabel="train images in the knowledge base", ylabel="score", ylim=(0, 1),
           title="How many described images do we need?")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "figures" / "G_kb_size.png", dpi=150)
    plt.close(fig)
    return out


# ---------- failure cases ----------

def run_failure_cases(cfg, n=10):
    """Descriptions that the abstention rule let through but that recovered no facts."""
    from PIL import Image
    out_dir = Path(cfg["paths"]["results"])
    ctx = EvalContext(cfg)
    tuned = load_tuned(cfg)
    th = json.load(open(out_dir / "abstain" / "threshold.json"))
    rows = [r for r in json.load(open(out_dir / "C_description_texts.json")) if r["condition"] == "rag"]
    bad = [r for r in rows if r["confidence"][th["signal"]] >= th["value"] and r["fact_recall"] == 0]
    bad.sort(key=lambda r: -r["confidence"][th["signal"]])
    bad = bad[:n]
    lines = ["# Failure cases", "",
             f"RAG descriptions ({cfg['generation']['model']}) that passed the abstention rule "
             f"({th['signal']} >= {th['value']}) but mention none of the image's open answers.", ""]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(bad), 4, figsize=(9, 2.3 * len(bad)))
    for i, r in enumerate(bad):
        rec = ctx.by_key[("test", r["image_id"])]
        nbs = ctx.neighbors(rec, tuned["k"])
        truth = sorted({q["a"] for q in rec["qa"] if q["type"] == "open"})
        lines += [f"## {i + 1}. {r['image_id']} ({', '.join(rec['organs']) or 'no organ tag'})", "",
                  f"Ground truth open answers: {'; '.join(truth)}", "",
                  "Top neighbors: " + "; ".join(
                      f"[{j + 1}] {nb['score']:.3f} {next((q['a'] for q in nb['qa'] if q['type'] == 'open'), '')}"
                      for j, nb in enumerate(nbs[:3])), "",
                  "Output: " + r["text"].replace("\n", " "), ""]
        paths = [rec["path"]] + [nb["path"] for nb in nbs[:3]]
        titles = ["query"] + [f"[{j + 1}] {nbs[j]['score']:.2f}" for j in range(3)]
        for ax, p, t in zip(axes[i], paths, titles):
            ax.imshow(Image.open(p).convert("RGB"))
            ax.set_title(t, fontsize=8)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_dir / "figures" / "failure_cases.png", dpi=90)
    plt.close(fig)
    (out_dir / "failure_cases.md").write_text("\n".join(lines) + "\n")
    return bad
