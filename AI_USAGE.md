# AI Usage Disclosure

## Tool
Claude (claude.ai web chat), model: [model name shown in the app].
No other AI tools were used. No IDE plugins or code completion.

## How I used it

**Concept questions.** I asked how HNSW (efSearch), IVF (nprobe) and IVF PQ trade recall for speed, and why cosine similarity equals inner product on normalized vectors. This helped me understand my index benchmark results. I checked the answers against the FAISS docs and the HNSW paper.

**Syntax and API questions.** I asked how to set efSearch on a FAISS HNSW index, how to save and load FAISS indexes, how to load PLIP with Hugging Face CLIPModel, and how to convert CMYK images to RGB in Pillow. These affected individual lines in `src/pathology_rag/store.py` and the embedding step. I checked each answer against the official docs and my tests.

**Debugging.** I asked why torch and faiss-cpu crash together on macOS (exit code 139). Claude explained the OpenMP conflict. I fixed it by setting `OMP_NUM_THREADS=1` and confirmed the full pipeline runs without crashing.

**Proofreading.** I pasted finished README paragraphs and asked for grammar fixes. I accepted or rejected each change by hand. No numbers or findings were changed.

## What AI was not used for
The retrieval and RAG pipeline design, evidence scoring, abstention rule, hyperparameter tuning, experiments, evaluation and results are my own work. No functions or modules were written by AI.