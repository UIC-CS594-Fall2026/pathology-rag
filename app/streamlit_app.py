import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pathology_rag.config import load_config  # noqa: E402  (sets up faiss before torch)

import requests  # noqa: E402
import streamlit as st  # noqa: E402
from PIL import Image  # noqa: E402

from pathology_rag.data import ORGAN_KEYWORDS  # noqa: E402
from pathology_rag.rag import DISCLAIMER, Pipeline, parse_confidence, split_citations  # noqa: E402
from pathology_rag.retrieve import Retriever, confidence  # noqa: E402
from pathology_rag.store import build_collections  # noqa: E402

st.set_page_config(page_title="Pathology image RAG", layout="wide")


@st.cache_resource
def get_pipeline():
    cfg = load_config()
    return Pipeline(cfg, backend="extractive")


@st.cache_resource
def get_retriever(index_type):
    pipe = get_pipeline()
    if index_type == pipe.images.index_type:
        return pipe.retriever
    images, qa = build_collections(pipe.cfg, pipe.records, pipe.cfg["paths"]["embeddings"], index_type)
    return Retriever.from_disk(pipe.cfg, pipe.records, images, qa)


@st.cache_data(ttl=60)
def ollama_models(url):
    try:
        return sorted(m["name"] for m in requests.get(f"{url}/api/tags", timeout=2).json()["models"])
    except Exception:
        return []


def qa_table(qa, limit=None):
    rows = [{"question": q["q"], "answer": q["a"]} for q in qa[:limit]]
    st.dataframe(rows, hide_index=True, width="stretch")


pipe = get_pipeline()
cfg = pipe.cfg
test_records = [r for r in pipe.records if r["split"] == "test"]
test_by_id = {r["id"]: r for r in test_records}

# sidebar
st.sidebar.header("Settings")
k = st.sidebar.slider("Reference images (k)", 1, 10, cfg["retrieval"]["k_images"])
index_type = st.sidebar.selectbox("Index", ["hnsw", "flat", "ivf_flat", "ivf_pq"])
organ = st.sidebar.selectbox("Organ filter", ["(none)"] + sorted(ORGAN_KEYWORDS))
models = ollama_models(cfg["generation"]["ollama_url"])
choices = ["extractive (no LLM)"] + models
default = cfg["generation"]["demo_model"]
model = st.sidebar.selectbox("Generator", choices, index=choices.index(default) if default in choices else 0)
use_abstain = st.sidebar.checkbox("Abstain when references are weak", value=True)
if pipe.threshold:
    st.sidebar.caption(f"Abstain if {pipe.threshold['signal']} < {pipe.threshold['value']:.3f} "
                       "(chosen on validation)")
st.sidebar.caption(DISCLAIMER)

if model.startswith("extractive"):
    pipe.set_generator("extractive")
else:
    pipe.set_generator("ollama", model)
retriever = get_retriever(index_type)
filters = {"organ": organ} if organ != "(none)" else None

st.title("Describing pathology images from similar described images")
st.caption("PLIP embeddings, a FAISS + SQLite vector store over PathVQA train images, and a local LLM. "
           + DISCLAIMER)

tab_img, tab_text = st.tabs(["Describe an image", "Text to image search"])

with tab_img:
    c1, c2, c3 = st.columns([3, 1, 3])
    if "image_id" not in st.session_state:
        st.session_state.image_id = test_records[0]["id"]
    if c2.button("Random test image"):
        st.session_state.image_id = random.choice(test_records)["id"]
    ids = [r["id"] for r in test_records]
    picked = c1.selectbox("Test image", ids, index=ids.index(st.session_state.image_id))
    st.session_state.image_id = picked
    upload = c3.file_uploader("...or upload an image", type=["png", "jpg", "jpeg", "tif", "tiff"])

    truth = None
    if upload is not None:
        image = Image.open(upload).convert("RGB")
    else:
        truth = test_by_id[picked]
        image = Image.open(ROOT / truth["path"]).convert("RGB")

    left, right = st.columns([1, 2])
    left.image(image, caption="Query image", width="stretch")
    if truth:
        with left.expander("Real QA pairs for this image (hidden from the system)"):
            qa_table(truth["qa"])

    t = time.time()
    vec = pipe.embed_image(image)
    t_embed = time.time() - t
    t = time.time()
    neighbors = retriever.image_neighbors(vec, k, filters)
    t_search = time.time() - t
    conf = confidence(neighbors)

    with right:
        st.subheader("Most similar described train images")
        cols = st.columns(min(len(neighbors), 5) or 1)
        for i, nb in enumerate(neighbors):
            with cols[i % len(cols)]:
                st.image(str(ROOT / nb["path"]), width="stretch")
                st.markdown(f"**[{i + 1}]** similarity {nb['score']:.3f}")
                st.caption(", ".join(nb["organs"]) or "no organ tag")
                with st.expander("QA pairs"):
                    qa_table(nb["qa"], 12)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Top 1 similarity", f"{conf['top1']:.3f}")
        m2.metric("Top 1 minus top k", f"{conf['gap']:.3f}")
        m3.metric("Organ agreement", f"{conf['organ_agreement']:.2f}")
        m4.metric("Answer agreement", f"{conf['answer_agreement']:.2f}")

    abstain = use_abstain and pipe.should_abstain(conf)
    st.subheader("Description")
    if abstain:
        st.warning("Not enough similar described images. The closest reference images are too far from "
                   "this one to describe it, so the system does not answer.")
    elif st.button("Generate description", type="primary"):
        t = time.time()
        with st.spinner("Generating..."):
            text = pipe.generator.describe(neighbors)
        t_gen = time.time() - t
        for s in split_citations(text, neighbors):
            sc1, sc2 = st.columns([4, 2])
            sc1.write(s["text"])
            if s["refs"]:
                thumbs = sc2.columns(len(s["refs"]))
                for col, r in zip(thumbs, s["refs"]):
                    col.image(str(ROOT / neighbors[r - 1]["path"]), caption=f"[{r}]", width=70)
        level = parse_confidence(text)
        if level:
            st.caption(f"Model's own confidence: {level}")
        st.caption(f"embed {t_embed * 1000:.0f} ms, search {t_search * 1000:.1f} ms, generate {t_gen:.2f} s"
                   + (" (cached)" if pipe.generator.last_cached else ""))

    st.subheader("Ask a question")
    question = st.text_input("Question about the query image", "what does this image show?")
    if st.button("Answer") and question:
        rc = cfg["retrieval"]
        qvec = pipe.embedder.embed_texts([question])[0]
        evidence = retriever.question_context(neighbors, qvec, rc["n_qa"], rc["question_weight"])
        if abstain:
            st.warning("Not enough similar described images to answer.")
        else:
            t = time.time()
            answer = pipe.generator.answer(question, evidence)
            st.success(f"Answer: {answer}")
            st.caption(f"generate {time.time() - t:.2f} s")
        with st.expander("Evidence QA pairs used"):
            st.dataframe([{"ref": e["ref"], "score": round(e["score"], 3), "question": e["q"], "answer": e["a"]}
                          for e in evidence], hide_index=True, width="stretch")

with tab_text:
    query = st.text_input("Describe what you are looking for", "granulomas in the lung")
    if query:
        t = time.time()
        qv = pipe.embedder.embed_texts([query])
        hits = retriever.text_to_image(qv, 10, filters)
        st.caption(f"{(time.time() - t) * 1000:.0f} ms. Text queries score lower than image queries "
                   "because they come from the other side of PLIP's shared space.")
        cols = st.columns(5)
        for i, h in enumerate(hits):
            with cols[i % 5]:
                st.image(str(ROOT / h["path"]), width="stretch")
                first = next((q for q in h["qa"] if q["type"] == "open"), None)
                st.caption(f"{h['score']:.3f}  {first['a'] if first else ''}")
