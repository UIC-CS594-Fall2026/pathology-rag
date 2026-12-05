import hashlib
import io
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from .config import run_info, save_json

# Organ systems we tag images with, from words in their own QA text.
# Word boundaries matter: \bmale\b does not match inside "female".
ORGAN_KEYWORDS = {
    "hepatobiliary": ["hepatobiliary", "liver", "livers", "hepatic", "hepatocytes?", "gallbladder",
                      "biliary", "bile ducts?", "cirrhosis", "hepatitis", "hepatocellular"],
    "cardiovascular": ["cardiovascular", "heart", "cardiac", "myocardi\\w*", "aorta", "aortic",
                       "coronary", "arter(?:y|ies)", "endocardi\\w*", "pericardi\\w*", "atheroma\\w*"],
    "respiratory": ["respiratory", "lungs?", "pulmonary", "bronch\\w*", "alveol\\w*", "pleura\\w*",
                    "trachea\\w*"],
    "gastrointestinal": ["gastrointestinal", "stomach", "gastric", "colon\\w*", "intestin\\w*",
                         "esophag\\w*", "bowel", "duoden\\w*", "rect(?:um|al)", "appendix",
                         "pancrea\\w*", "ileum", "jejunum"],
    "urinary": ["urinary", "kidneys?", "renal", "glomerul\\w*", "bladder", "ureters?", "nephr\\w*"],
    "nervous": ["nervous", "brain", "cerebr\\w*", "cerebell\\w*", "neurons?", "spinal cord",
                "mening\\w*", "cns"],
    "female_reproductive": ["female reproductive", "uter(?:us|ine)", "ovar(?:y|ian|ies)", "cervix",
                            "endometri\\w*", "placenta\\w*", "breasts?", "fallopian"],
    "male_reproductive": ["male reproductive", "test(?:is|es|icular)", "prostat\\w*", "epididym\\w*",
                          "penis", "scrot\\w*"],
    "endocrine": ["endocrine", "thyroid", "adrenal", "pituitary", "parathyroid", "islets?"],
    "hematologic": ["hematologic", "lymph nodes?", "spleen", "splenic", "bone marrow", "lymphoid",
                    "thymus"],
    "musculoskeletal": ["musculoskeletal", "bones?(?! marrow)", "joints?", "skeletal muscle",
                        "cartilage", "osteo\\w*"],
    "skin": ["skin", "dermis", "epiderm\\w*", "cutaneous"],
    "oral": ["oral", "mouth", "tongue", "teeth", "tooth", "gingiva\\w*", "jaw", "mandible", "maxilla"],
}
ORGAN_PATTERNS = {
    organ: re.compile(r"\b(?:" + "|".join(words) + r")\b", re.IGNORECASE)
    for organ, words in ORGAN_KEYWORDS.items()
}


def tag_organs(text):
    return sorted(o for o, pat in ORGAN_PATTERNS.items() if pat.search(text))


def normalize_answer(a):
    a = a.lower().strip()
    a = re.sub(r"[^a-z0-9 ]", " ", a)
    a = re.sub(r"\b(a|an|the)\b", " ", a)
    return " ".join(a.split())


def qa_type(answer):
    return "yesno" if normalize_answer(answer) in ("yes", "no") else "open"


def image_hash(raw):
    return hashlib.sha1(raw).hexdigest()[:16]


def thumb_hash(img):
    # 8x8 average hash, catches the same picture saved with different encoding
    a = np.asarray(img.convert("L").resize((8, 8)), dtype=np.float32)
    bits = (a > a.mean()).reshape(-1)
    return "".join("1" if b else "0" for b in bits)


def load_records(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def prepare(cfg, max_per_split=None):
    """Download PathVQA, group QA by image, save images and one JSONL record per image."""
    from datasets import Image as HFImage
    from datasets import load_dataset

    img_dir = Path(cfg["paths"]["images"])
    img_dir.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(cfg["dataset"]["name"])

    records, thumbs = [], {}
    split_ids = {}
    for split in cfg["dataset"]["splits"]:
        part = ds[split].cast_column("image", HFImage(decode=False))
        groups = {}
        for row in part:
            raw = row["image"]["bytes"]
            iid = image_hash(raw)
            if iid not in groups:
                if max_per_split and len(groups) >= max_per_split:
                    continue
                img = Image.open(io.BytesIO(raw))
                mode = img.mode
                img = img.convert("RGB")  # some images are CMYK or palette
                path = img_dir / f"{iid}.jpg"
                if not path.exists():
                    img.save(path, quality=95)
                thumbs[iid] = thumb_hash(img)
                groups[iid] = {"id": iid, "split": split, "path": str(path.relative_to(img_dir.parent.parent)),
                               "width": img.width, "height": img.height, "mode": mode, "qa": []}
            groups[iid]["qa"].append({"q": row["question"], "a": row["answer"], "type": qa_type(row["answer"])})
        for rec in groups.values():
            text = " ".join(q["q"] + " " + q["a"] for q in rec["qa"])
            rec["organs"] = tag_organs(text)
            records.append(rec)
        split_ids[split] = set(groups)
        print(f"{split}: {len(part)} QA pairs on {len(groups)} unique images")

    out = Path(cfg["paths"]["records"])
    with open(out, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    stats = dataset_stats(records, split_ids, thumbs)
    stats["run"] = run_info(cfg)
    save_json(stats, Path(cfg["paths"]["results"]) / "data_stats.json")
    return records, stats


def dataset_stats(records, split_ids, thumbs):
    stats = {"splits": {}}
    for split in split_ids:
        recs = [r for r in records if r["split"] == split]
        qas = [q for r in recs for q in r["qa"]]
        open_answers = [normalize_answer(q["a"]) for q in qas if q["type"] == "open"]
        stats["splits"][split] = {
            "images": len(recs),
            "qa_pairs": len(qas),
            "distinct_qa_pairs": len({(q["q"].lower(), q["a"].lower()) for q in qas}),
            "qa_per_image_mean": round(len(qas) / max(len(recs), 1), 2),
            "qa_per_image_max": max((len(r["qa"]) for r in recs), default=0),
            "yesno_share": round(sum(q["type"] == "yesno" for q in qas) / max(len(qas), 1), 3),
            "open_answer_words_mean": round(float(np.mean([len(a.split()) for a in open_answers])), 2)
            if open_answers else 0,
            "top_open_answers": Counter(open_answers).most_common(15),
            "images_with_organ_tag": sum(bool(r["organs"]) for r in recs),
            "organ_tag_coverage": round(sum(bool(r["organs"]) for r in recs) / max(len(recs), 1), 3),
            "organ_counts": Counter(o for r in recs for o in r["organs"]).most_common(),
            "non_rgb_modes": Counter(r["mode"] for r in recs if r["mode"] != "RGB").most_common(),
        }
    # leakage check: exact byte hash and 8x8 average hash across splits
    names = list(split_ids)
    exact, near = {}, {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            exact[f"{a}-{b}"] = len(split_ids[a] & split_ids[b])
            ta = {thumbs[x] for x in split_ids[a]}
            tb = {thumbs[x] for x in split_ids[b]}
            near[f"{a}-{b}"] = len(ta & tb)
    stats["cross_split_exact_duplicates"] = exact
    stats["cross_split_thumbnail_matches"] = near
    return stats


def organ_spot_check(records, n=30, seed=42):
    tagged = [r for r in records if r["organs"]]
    rng = random.Random(seed)
    lines = []
    for r in rng.sample(tagged, min(n, len(tagged))):
        qa = " / ".join(f"{q['q']} -> {q['a']}" for q in r["qa"][:4])
        lines.append(f"{r['id']} [{', '.join(r['organs'])}]  {qa}")
    return lines


def split_records(records, split):
    return [r for r in records if r["split"] == split]


def group_by_split(records):
    out = defaultdict(list)
    for r in records:
        out[r["split"]].append(r)
    return out


def find_near_duplicates(records, img_vecs, img_ids, query_split, cos_min=0.97, pix_max=10.0):
    """Images in query_split that are the same photo as a train image (re-cropped or re-encoded).

    PLIP cosine finds candidates, then a 64x64 grayscale pixel difference confirms
    them, since different photos of the same organ can also have high cosine.
    """
    rec = {(r["split"], r["id"]): r for r in records}
    train = [i for i, (s, _) in enumerate(img_ids) if s == "train"]
    query = [i for i, (s, _) in enumerate(img_ids) if s == query_split]
    sims = img_vecs[query] @ img_vecs[train].T
    found = []
    for qi, row in zip(query, sims):
        best = int(row.argmax())
        if row[best] < cos_min:
            continue
        a, b = rec[tuple(img_ids[qi])], rec[tuple(img_ids[train[best]])]
        pa = np.asarray(Image.open(a["path"]).convert("L").resize((64, 64)), dtype=np.float32)
        pb = np.asarray(Image.open(b["path"]).convert("L").resize((64, 64)), dtype=np.float32)
        diff = float(np.abs(pa - pb).mean())
        if diff < pix_max:
            found.append({"id": a["id"], "train_match": b["id"], "cosine": round(float(row[best]), 4),
                          "pixel_diff": round(diff, 2)})
    return found
