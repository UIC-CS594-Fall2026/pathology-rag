# Pathology RAG: describing pathology images from similar described images

CS 594: Vector Databases, University of Illinois Chicago, Fall 2026. Instructor: A. Asudeh. Course website: https://asudeh.github.io/teaching/archive/cs594fall26

Research and teaching use only. Nothing here is a diagnosis.

I embed PathVQA images with PLIP, keep them in my own FAISS + SQLite vector store, and for a new image retrieve the most similar described training images. Their QA pairs become evidence for a local LLM that writes a cited description and answers questions. Three findings:

1. **Retrieval works, and a small LLM wastes some of it.** The nearest train image shares an organ tag with the query 57.7% of the time (random: 14.1%). RAG with llama3.2 3B beats closed book on yes/no questions (0.598 vs 0.488), but a plain similarity weighted vote over the neighbors' answers beats it on open questions (token F1 0.270 vs 0.115).
2. **Refusing helps descriptions more than answers.** Abstaining when the neighbors disagree (threshold set on validation) keeps 78.0% of test images and raises description fact recall from 0.253 to 0.325. For single questions the gain is small (0.356 to 0.362).
3. **Text queries are out of distribution for the image index.** On a 200,000 vector image set, HNSW at efSearch 64 finds 0.987 of the true top 10 for image queries but 0.673 for text queries. Text needs about 8 times the efSearch (256 vs 32) or nprobe (64 vs 8) to reach 0.9 recall.

Video demo: https://drive.google.com/file/d/1mXHMW-Ms7-PzOdqeyrNqNUS1GeQPykEh/view?usp=sharing

## Team

Shaunak Khedekar (solo project, no teammates).

## Problem and objectives

Pathology images often have no written description. Can descriptions of visually similar images stand in for the missing one? In PathVQA, each training image's QA pairs are its description, and test images play the undescribed ones. The system finds similar described images, writes a cited description, answers questions, abstains when the neighbors are too weak, and supports text to image search.

## Dataset and assumptions

PathVQA (`flaviagiammarino/path-vqa`, MIT) has 2,599 train, 832 validation and 858 test images with 19,654 / 6,259 / 6,719 QA pairs, half of them yes/no. There is no image id and some images are CMYK, so I hash the raw bytes for ids and convert to RGB.

I assume an image's QA pairs are a fair stand in for a description. PathVQA has no organ labels, so I tag organ systems by keyword matching on each image's own QA text, which covers 84.7% of test images. These are weak labels. No test image matches a train image byte for byte, but 10 are re-crops of train photos (PLIP cosine at least 0.97 and nearly equal pixels). I leave them out of all test numbers.

## Architecture

```mermaid
flowchart LR
    Q[Query image or text] --> E[PLIP encoder]
    E --> S[(FAISS index + SQLite metadata)]
    S --> N[Top k train images + their QA pairs]
    N --> C{Neighbors agree?}
    C -->|no| A[Abstain]
    C -->|yes| L[Ollama LLM or extractive vote]
    L --> O[Description or answer with citations]
```

Embedding. PLIP (`vinid/plip`, CLIP fine tuned on pathology images and captions) maps images and text into one 512 dimensional space. Vectors are normalized, so inner product is cosine. All 4,289 images embed in 20.4 s on the laptop GPU.

Vector storage and retrieval. `src/pathology_rag/store.py` holds two collections: `images` (one vector per train image) and `qa` (one per train QA pair). Each is a FAISS index (flat, HNSW, IVF flat or IVF PQ) plus a SQLite table of image id, split, organ tags and text. An organ filter runs exact search over the matching rows when few rows match, and otherwise searches the ANN index with growing over fetch and filters afterwards.

RAG. A description prompt lists the top k neighbors as [1] to [k] with their similarity and QA pairs, says the model cannot see the image, and asks for citations. For a question I score every QA pair of the top k images by image similarity plus 0.5 times question similarity and keep the best 12. The extractive generator replaces the LLM with a similarity weighted vote.

## Design decisions

- FAISS + SQLite instead of Chroma, Qdrant or Milvus: no server for a grader to run, and I control the index types I benchmark. I gave up a query language and built in persistence.
- k = 10, the question weight and the 12 pair budget were tuned on validation. Evaluation uses exact search so RAG numbers do not depend on ANN error. The app uses HNSW.
- llama3.2 3B for evaluation because it is fast, and qwen2.5 7B for the demo because it answers better. Temperature 0, and every call is cached on disk so long runs resume.
- torch and faiss-cpu each ship their own OpenMP library and crash together on macOS, so I run with one OpenMP thread. Index builds are single threaded as a result.

## Installation and running

Tested on an Apple Silicon MacBook (M5 Pro, 24 GB) with Python 3.11 and Ollama.

| Step | Command |
|---|---|
| Set up | `python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt` |
| Models | `ollama pull llama3.2 && ollama pull qwen2.5:7b` |
| Data, embeddings, indexes | `.venv/bin/python run.py prepare && .venv/bin/python run.py embed && .venv/bin/python run.py index` |
| Demo | `.venv/bin/python run.py app` |
| Describe | `.venv/bin/python run.py describe --image 585a957d` |
| Ask | `.venv/bin/python run.py ask --image 585a957d --question "what organ is this?"` |
| Text search | `.venv/bin/python run.py search --text "granulomas in the lung"` |
| Evaluation | `.venv/bin/python run.py eval --part all` and `.venv/bin/python run.py bench --part all` |
| Tests (offline) | `.venv/bin/pytest -q` |

On a fresh clone the data step took 217 s and the folder grew to about 10,044 MB, mostly the Hugging Face cache (5,734 MB of it is PathVQA, which stores image bytes once per QA pair; `.cache/hf/datasets` can be deleted after `prepare`). Without Ollama, add `--backend extractive`.

Troubleshooting: exit code 139 (segmentation fault) means torch and FAISS both started OpenMP threads. My package sets `OMP_NUM_THREADS=1` on import, so import it before torch in your own scripts. If the app only offers "extractive", start Ollama with `ollama serve`.

## Evaluation

All numbers are on the test split (848 images), seed 42. Method details, confidence intervals and the full tables are in [docs/evaluation.md](docs/evaluation.md).

Retrieval. Answer recall is the share of open test questions whose answer appears in the evidence, a cap on what RAG can recover.

| 12 QA pairs of evidence from | answer recall |
|---|---|
| top images, scored with the question (ours) | 0.526 |
| top images, image similarity only | 0.376 |
| the question alone, no image | 0.144 |
| random images | 0.146 |

Question answering on 2,000 test QA pairs, half yes/no:

| Condition | yes/no accuracy | open exact match | open token F1 |
|---|---|---|---|
| closed book, llama3.2 3B | 0.488 | 0.001 | 0.018 |
| RAG with random references | 0.497 | 0.004 | 0.034 |
| RAG, llama3.2 3B | 0.598 | 0.010 | 0.115 |
| extractive vote, no LLM | 0.593 | 0.245 | 0.270 |
| closed book, qwen2.5 7B | 0.539 | 0.001 | 0.024 |
| RAG, qwen2.5 7B | 0.729 | 0.137 | 0.208 |

Descriptions of 100 test images. Fact recall is the share of the image's distinct open answers that the description mentions: RAG 0.253, closed book 0.015, extractive 0.348.

Knowledge base size. Rebuilt from 10% to 100% of train images (three seeds), every retrieval metric keeps rising: organ precision@5 goes from 0.281 with 260 images to 0.445 with 2,599, about the same gain per doubling, so more described images would still help. RAG yes/no accuracy moves less (0.543 to 0.584), so the small LLM is the bottleneck.

Index benchmark. Exact search over 19,654 QA vectors already takes 0.49 ms. On a synthetic 200,000 vector set, HNSW (efSearch 64) reaches 0.962 recall in 0.079 ms against 5.4 ms for exact search. IVF PQ shrinks the index from 410 MB to 9 MB, but its recall falls to 0.145 without reranking. A surprise: on the real `qa` set, where only 9,142 of 19,654 QA texts are distinct, HNSW reaches only 0.872 because the duplicates make the graph hard to navigate.

![Text queries against the image index](results/figures/H_crossmodal.png)

What did not work: llama3.2 paraphrases instead of copying the reference wording, and it answers "yes" to only 22.2% of yes/no questions when 54.0% of the true answers are "yes". In a typical confident failure, a bone image's neighbors are all lung and the model describes lung (`results/failure_cases.md`).

## Known limitations

PathVQA images are textbook figures, not whole slide images, and QA pairs only approximate descriptions. Fact recall counts exact phrases, so paraphrases score zero. Organ tags are heuristic. The LLM never sees the image, so it repeats the neighbors' mistakes. I ran a 3B model on one laptop. In a manual review of 20 descriptions, only 1 was fully correct, 9 partly correct and 10 wrong, and all 20 contained an unsupported claim such as a guessed stain (`results/manual_review.csv`). PLIP's terms rule out clinical use.

## AI usage

See [AI_USAGE.md](AI_USAGE.md).

## References

- He et al. PathVQA: 30000+ Questions for Medical Visual Question Answering. 2020.
- Huang et al. A visual-language foundation model for pathology image analysis using medical Twitter (PLIP). Nature Medicine, 2023.
- Douze et al. The Faiss library. 2024.
- Malkov and Yashunin. Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs. IEEE TPAMI, 2020.
- Llama 3.2 3B Instruct (Meta) and Qwen2.5 7B Instruct (Qwen team), run with Ollama.
