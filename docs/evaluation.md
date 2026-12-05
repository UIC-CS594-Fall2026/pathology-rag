# Evaluation details

This page has the method details and full tables behind the README. Every number here is pasted from a file in `results/`, and each JSON file there also stores the config, seed, model names, library versions, hardware and timestamp of the run that produced it.

## Setup

- Hardware: Apple M5 Pro laptop, 24 GB, PLIP on MPS, FAISS on one CPU thread, Ollama on the GPU.
- Data: PathVQA test split for all reported numbers. The validation split was used only for tuning k, the question weight and the abstention threshold. Indexes hold train images only.
- Near duplicates: 10 test images are re-crops of train photos (PLIP cosine at least 0.97 and mean 64x64 grayscale pixel difference under 10). They are left out of every test number. Section A also reports retrieval with them included.
- Retrieval for A, B, C, F and G uses an exact (flat) index, so these numbers do not depend on ANN error. D and H study the ANN indexes on their own.
- LLM: llama3.2 3B (`llama3.2:latest`) at temperature 0 with seed 42, plus qwen2.5 7B for two extra conditions in B. All calls are cached on disk.
- Confidence intervals are 95% bootstrap intervals (1000 resamples, seed 42).

## Tuning on validation

I tried k in {3, 5, 10} and question weight in {0, 0.25, 0.5, 1, 2}, with 12 QA pairs of evidence, scoring by answer recall on validation open questions. The best was k = 10 and weight = 0.5 (validation recall 0.513). Any weight above zero gave nearly the same result, so the important choice is to use the question at all. Full grid: `results/tuning.json`.

## A. Retrieval quality

Organ precision@k is the share of the top k neighbors that share at least one organ tag with the query (test images with a tag only). Answer recall asks, for each open test question, whether its normalized answer appears among the evidence. I report it two ways: over all QA pairs of the top k images, and with a fixed budget of n QA pairs chosen by each method. The question only baseline searches the `qa` collection with the question and never looks at the image.

| Organ precision | image retrieval | random |
|---|---|---|
| p@1 | 0.577 [0.5418, 0.6114] | 0.141 [0.1156, 0.1672] |
| p@5 | 0.445 [0.4225, 0.4702] | 0.130 [0.1184, 0.1423] |
| p@10 | 0.389 [0.3687, 0.4109] | 0.128 [0.1188, 0.1369] |

| Answer recall, all QA of top k images | image | random |
|---|---|---|
| recall@1 | 0.341 | 0.014 |
| recall@5 | 0.485 | 0.075 |
| recall@10 | 0.539 | 0.138 |

Evidence answer recall (tuned k=10, weight=0.5)

| QA pairs kept | image only | question aware | text only | random images |
|---|---|---|---|---|
| n=5 | 0.252 | 0.483 | 0.063 | 0.102 |
| n=12 | 0.376 | 0.526 | 0.144 | 0.146 |
| n=25 | 0.462 | 0.536 | 0.160 | 0.157 |

With the near duplicate test images included (858 images): organ p@1 0.581, answer recall@5 0.487.

![A](../results/figures/A_retrieval.png)

## B. Question answering

A stratified sample of 2,000 test QA pairs (half yes/no, half open), seed 42. Conditions: closed book (question only), extractive (similarity weighted vote over the evidence answers, no LLM), RAG (top 10 images, 12 question aware QA pairs, LLM), RAG with random references (same pipeline, random train images), and closed book and RAG with qwen2.5 7B. Yes/no answers are scored by accuracy. Open answers are scored by exact match, token F1 and contains (the gold answer appears as a phrase in the prediction), after lower casing and removing punctuation and articles. Latency is the mean time per LLM call, excluding cache hits.

| Condition | yes/no accuracy | open exact match | open token F1 | open contains | latency (s) |
|---|---|---|---|---|---|
| closed_book | 0.488 [0.460, 0.522] | 0.001 [0.000, 0.003] | 0.018 [0.013, 0.023] | 0.006 [0.002, 0.011] | 0.076 |
| extractive | 0.593 [0.561, 0.623] | 0.245 [0.219, 0.272] | 0.270 [0.244, 0.297] | 0.248 [0.222, 0.275] | 0.000 |
| rag | 0.598 [0.569, 0.631] | 0.010 [0.004, 0.016] | 0.115 [0.102, 0.128] | 0.160 [0.137, 0.182] | 0.165 |
| rag_random | 0.497 [0.468, 0.528] | 0.004 [0.001, 0.008] | 0.034 [0.026, 0.042] | 0.031 [0.020, 0.043] | 0.149 |
| rag_qwen2.5:7b | 0.729 [0.700, 0.757] | 0.137 [0.116, 0.158] | 0.208 [0.185, 0.230] | 0.194 [0.171, 0.218] | 0.287 |
| closed_book_qwen2.5:7b | 0.539 [0.509, 0.571] | 0.001 [0.000, 0.003] | 0.024 [0.018, 0.030] | 0.016 [0.009, 0.024] | 0.144 |

Share of yes/no predictions that are "yes" (the true share is 54.0%): closed book 16.6%, RAG 22.2%, RAG with qwen2.5 30.7%.

Retrieval helps. RAG with random references is no better than closed book, so the gain comes from the neighbors and not from the prompt format. With qwen2.5 7B, retrieval raises yes/no accuracy from 0.539 (closed book) to 0.729. Two things hold llama3.2 back. It rephrases ("Hepatobiliary system structures present" where the answer is "liver"), which is why its contains score is higher than its exact match. It also says "no" much more often than the data does. The extractive vote copies reference wording exactly and wins on open questions. I did not tune the prompt on test data to fix this.

## C. Descriptions

100 test images (seed 42) that have at least one open answer. RAG gets the top 10 neighbors. Closed book gets only "describe a pathology image", so it writes the same text for every image. Fact recall is the share of the image's distinct open answers (excluding "how many" answers) that appear as a phrase in the description. Organ hit rate is the share of tagged images whose description names one of the image's organ systems, using the same keyword tagger.

| Condition | fact recall | organ tag hit rate |
|---|---|---|
| rag | 0.253 [0.1809, 0.3215] | 0.483 [0.3793, 0.5862] |
| closed_book | 0.015 [0.0, 0.035] | 0.126 [0.0575, 0.1954] |
| extractive | 0.348 [0.2774, 0.4146] | 0.678 [0.5747, 0.7701] |

Manual review. 20 RAG descriptions were rated against the image and its real QA pairs (`results/manual_review.csv`): 1 correct, 9 partly correct and 10 wrong, and 20 of 20 contain at least one claim the references do not support. The partly correct ones usually get the organ or site right and miss the specific finding. The wrong ones usually copy a finding from one unrelated reference (a kidney image described as thyroid, small intestine tuberculosis described as liver). The most common unsupported claims are a guessed H&E stain and calling a gross photo, radiograph or schematic a "histological section", which the model cannot know because it never sees the image. Some descriptions also call a match "strong" while giving low confidence, or say outright that the model cannot see the image. This is harsher than the automatic fact recall above, which gives credit for any matching phrase.

## D. Vector index benchmark

Base sets: the train `qa` collection, the train `images` collection, and a synthetic set of 200,000 vectors. Each synthetic vector mixes two random real `qa` vectors with a random weight, adds small Gaussian noise and is normalized again. That spreads points over the region the real data covers, instead of piling near copies around each real vector. Queries are validation embeddings (1000 QA texts, or all 832 images). Recall@10 is measured against exact search. Latency is per query, one at a time, on one thread. HNSW uses M=32 and efConstruction=200. IVF uses about 4 times the square root of n lists. IVF PQ uses 8 bit codes with 16 or 64 sub-quantizers.

Recall@10 against exact search (tie aware), single thread, one query at a time.

### qa (real)

| index | param | recall@10 | mean ms | p95 ms | build s | size MB |
|---|---|---|---|---|---|---|
| flat | - | 1.0000 | 0.494 | 0.527 | 0.00 | 40.2 |
| hnsw | 8 | 0.7626 | 0.013 | 0.023 | 2.92 | 45.6 |
| hnsw | 16 | 0.8119 | 0.016 | 0.028 | 2.92 | 45.6 |
| hnsw | 32 | 0.8429 | 0.025 | 0.047 | 2.92 | 45.6 |
| hnsw | 64 | 0.8724 | 0.040 | 0.070 | 2.92 | 45.6 |
| hnsw | 128 | 0.9373 | 0.078 | 0.128 | 2.92 | 45.6 |
| hnsw | 256 | 0.9503 | 0.167 | 0.279 | 2.92 | 45.6 |
| hnsw | 512 | 0.9681 | 0.376 | 0.576 | 2.92 | 45.6 |
| ivf_flat | 1 | 0.7374 | 0.017 | 0.021 | 0.19 | 41.6 |
| ivf_flat | 2 | 0.8116 | 0.019 | 0.024 | 0.19 | 41.6 |
| ivf_flat | 4 | 0.8733 | 0.023 | 0.030 | 0.19 | 41.6 |
| ivf_flat | 8 | 0.9160 | 0.031 | 0.038 | 0.19 | 41.6 |
| ivf_flat | 16 | 0.9475 | 0.046 | 0.058 | 0.19 | 41.6 |
| ivf_flat | 32 | 0.9745 | 0.073 | 0.096 | 0.19 | 41.6 |
| ivf_flat | 64 | 0.9895 | 0.123 | 0.153 | 0.19 | 41.6 |
| ivf_flat | 128 | 0.9963 | 0.211 | 0.256 | 0.19 | 41.6 |
| ivf_pq_m16 | 1 | 0.6852 | 0.022 | 0.022 | 1.36 | 2.1 |
| ivf_pq_m16 | 2 | 0.7159 | 0.022 | 0.023 | 1.36 | 2.1 |
| ivf_pq_m16 | 4 | 0.7347 | 0.023 | 0.024 | 1.36 | 2.1 |
| ivf_pq_m16 | 8 | 0.7427 | 0.025 | 0.026 | 1.36 | 2.1 |
| ivf_pq_m16 | 16 | 0.7477 | 0.028 | 0.029 | 1.36 | 2.1 |
| ivf_pq_m16 | 32 | 0.7490 | 0.034 | 0.036 | 1.36 | 2.1 |
| ivf_pq_m16 | 64 | 0.7496 | 0.045 | 0.049 | 1.36 | 2.1 |
| ivf_pq_m16 | 128 | 0.7500 | 0.064 | 0.070 | 1.36 | 2.1 |
| ivf_pq_m64 | 1 | 0.7210 | 0.061 | 0.070 | 3.63 | 3.1 |
| ivf_pq_m64 | 2 | 0.7759 | 0.073 | 0.102 | 3.63 | 3.1 |
| ivf_pq_m64 | 4 | 0.8137 | 0.069 | 0.092 | 3.63 | 3.1 |
| ivf_pq_m64 | 8 | 0.8335 | 0.071 | 0.086 | 3.63 | 3.1 |
| ivf_pq_m64 | 16 | 0.8479 | 0.079 | 0.099 | 3.63 | 3.1 |
| ivf_pq_m64 | 32 | 0.8558 | 0.100 | 0.131 | 3.63 | 3.1 |
| ivf_pq_m64 | 64 | 0.8600 | 0.137 | 0.203 | 3.63 | 3.1 |
| ivf_pq_m64 | 128 | 0.8613 | 0.171 | 0.209 | 3.63 | 3.1 |

### images (real)

| index | param | recall@10 | mean ms | p95 ms | build s | size MB |
|---|---|---|---|---|---|---|
| flat | - | 1.0000 | 0.068 | 0.074 | 0.00 | 5.3 |
| hnsw | 8 | 0.9440 | 0.010 | 0.015 | 0.21 | 6.0 |
| hnsw | 16 | 0.9869 | 0.017 | 0.034 | 0.21 | 6.0 |
| hnsw | 32 | 0.9989 | 0.024 | 0.046 | 0.21 | 6.0 |
| hnsw | 64 | 0.9999 | 0.034 | 0.041 | 0.21 | 6.0 |
| hnsw | 128 | 1.0000 | 0.069 | 0.112 | 0.21 | 6.0 |
| hnsw | 256 | 1.0000 | 0.141 | 0.232 | 0.21 | 6.0 |
| hnsw | 512 | 1.0000 | 0.307 | 0.445 | 0.21 | 6.0 |
| ivf_flat | 1 | 0.4382 | 0.008 | 0.010 | 0.01 | 5.8 |
| ivf_flat | 2 | 0.6351 | 0.008 | 0.009 | 0.01 | 5.8 |
| ivf_flat | 4 | 0.8097 | 0.009 | 0.010 | 0.01 | 5.8 |
| ivf_flat | 8 | 0.9225 | 0.011 | 0.013 | 0.01 | 5.8 |
| ivf_flat | 16 | 0.9782 | 0.015 | 0.017 | 0.01 | 5.8 |
| ivf_flat | 32 | 0.9977 | 0.024 | 0.028 | 0.01 | 5.8 |
| ivf_flat | 64 | 0.9998 | 0.040 | 0.049 | 0.01 | 5.8 |
| ivf_flat | 128 | 1.0000 | 0.068 | 0.078 | 0.01 | 5.8 |
| ivf_pq_m16 | 1 | 0.3907 | 0.015 | 0.017 | 0.32 | 1.0 |
| ivf_pq_m16 | 2 | 0.4945 | 0.015 | 0.017 | 0.32 | 1.0 |
| ivf_pq_m16 | 4 | 0.5456 | 0.015 | 0.017 | 0.32 | 1.0 |
| ivf_pq_m16 | 8 | 0.5613 | 0.016 | 0.018 | 0.32 | 1.0 |
| ivf_pq_m16 | 16 | 0.5641 | 0.022 | 0.039 | 0.32 | 1.0 |
| ivf_pq_m16 | 32 | 0.5641 | 0.021 | 0.024 | 0.32 | 1.0 |
| ivf_pq_m16 | 64 | 0.5642 | 0.026 | 0.027 | 0.32 | 1.0 |
| ivf_pq_m16 | 128 | 0.5642 | 0.034 | 0.035 | 0.32 | 1.0 |
| ivf_pq_m64 | 1 | 0.4242 | 0.051 | 0.057 | 2.05 | 1.1 |
| ivf_pq_m64 | 2 | 0.5893 | 0.047 | 0.056 | 2.05 | 1.1 |
| ivf_pq_m64 | 4 | 0.6990 | 0.049 | 0.058 | 2.05 | 1.1 |
| ivf_pq_m64 | 8 | 0.7472 | 0.049 | 0.057 | 2.05 | 1.1 |
| ivf_pq_m64 | 16 | 0.7637 | 0.056 | 0.062 | 2.05 | 1.1 |
| ivf_pq_m64 | 32 | 0.7689 | 0.056 | 0.064 | 2.05 | 1.1 |
| ivf_pq_m64 | 64 | 0.7691 | 0.069 | 0.078 | 2.05 | 1.1 |
| ivf_pq_m64 | 128 | 0.7691 | 0.085 | 0.091 | 2.05 | 1.1 |

### qa synthetic 200k

| index | param | recall@10 | mean ms | p95 ms | build s | size MB |
|---|---|---|---|---|---|---|
| flat | - | 1.0000 | 5.366 | 6.341 | 0.01 | 409.6 |
| hnsw | 8 | 0.8497 | 0.027 | 0.045 | 45.71 | 464.0 |
| hnsw | 16 | 0.9008 | 0.032 | 0.054 | 45.71 | 464.0 |
| hnsw | 32 | 0.9337 | 0.048 | 0.080 | 45.71 | 464.0 |
| hnsw | 64 | 0.9618 | 0.079 | 0.137 | 45.71 | 464.0 |
| hnsw | 128 | 0.9751 | 0.142 | 0.242 | 45.71 | 464.0 |
| hnsw | 256 | 0.9857 | 0.278 | 0.458 | 45.71 | 464.0 |
| hnsw | 512 | 0.9905 | 0.599 | 0.922 | 45.71 | 464.0 |
| ivf_flat | 1 | 0.8147 | 0.054 | 0.066 | 6.09 | 414.9 |
| ivf_flat | 2 | 0.8592 | 0.057 | 0.074 | 6.09 | 414.9 |
| ivf_flat | 4 | 0.8994 | 0.066 | 0.088 | 6.09 | 414.9 |
| ivf_flat | 8 | 0.9276 | 0.087 | 0.111 | 6.09 | 414.9 |
| ivf_flat | 16 | 0.9470 | 0.126 | 0.158 | 6.09 | 414.9 |
| ivf_flat | 32 | 0.9678 | 0.197 | 0.236 | 6.09 | 414.9 |
| ivf_flat | 64 | 0.9824 | 0.336 | 0.395 | 6.09 | 414.9 |
| ivf_flat | 128 | 0.9900 | 0.692 | 0.898 | 6.09 | 414.9 |
| ivf_pq_m16 | 1 | 0.1406 | 0.053 | 0.059 | 11.11 | 9.0 |
| ivf_pq_m16 | 2 | 0.1409 | 0.053 | 0.056 | 11.11 | 9.0 |
| ivf_pq_m16 | 4 | 0.1437 | 0.054 | 0.057 | 11.11 | 9.0 |
| ivf_pq_m16 | 8 | 0.1440 | 0.058 | 0.063 | 11.11 | 9.0 |
| ivf_pq_m16 | 16 | 0.1450 | 0.063 | 0.068 | 11.11 | 9.0 |
| ivf_pq_m16 | 32 | 0.1452 | 0.076 | 0.083 | 11.11 | 9.0 |
| ivf_pq_m16 | 64 | 0.1453 | 0.096 | 0.104 | 11.11 | 9.0 |
| ivf_pq_m16 | 128 | 0.1455 | 0.140 | 0.152 | 11.11 | 9.0 |
| ivf_pq_m64 | 1 | 0.3044 | 0.089 | 0.102 | 25.04 | 18.6 |
| ivf_pq_m64 | 2 | 0.3216 | 0.091 | 0.105 | 25.04 | 18.6 |
| ivf_pq_m64 | 4 | 0.3370 | 0.097 | 0.108 | 25.04 | 18.6 |
| ivf_pq_m64 | 8 | 0.3449 | 0.104 | 0.118 | 25.04 | 18.6 |
| ivf_pq_m64 | 16 | 0.3496 | 0.123 | 0.140 | 25.04 | 18.6 |
| ivf_pq_m64 | 32 | 0.3523 | 0.167 | 0.202 | 25.04 | 18.6 |
| ivf_pq_m64 | 64 | 0.3541 | 0.227 | 0.263 | 25.04 | 18.6 |
| ivf_pq_m64 | 128 | 0.3552 | 0.365 | 0.486 | 25.04 | 18.6 |

![D](../results/figures/D_recall_latency.png)

At the real collection sizes, exact search is already under a millisecond, so the index choice only matters for the synthetic set. There HNSW gives the best recall per millisecond, IVF flat builds in 6 s instead of 46 s, and IVF PQ with 16 sub-quantizers trades almost all of its recall for a 9 MB index instead of 410 MB (I did not add a reranking step). The real `qa` collection is a warning about duplicates: it has only 9,142 distinct QA texts among 19,654 rows, and HNSW plateaus well below IVF there. Plain id based recall made this look even worse, so recall here is tie aware: a returned vector counts if its similarity is at least the exact 10th neighbor's.

## E. End to end latency

| model | embed | search | describe (LLM) | ask (total) |
|---|---|---|---|---|
| llama3.2:latest | 27.9 ms (p95 31.4) | 0.6 ms (p95 0.8) | 1.89 s (p95 2.40) | 272.2 ms (p95 312.3) |
| qwen2.5:7b | 27.5 ms (p95 32.0) | 0.5 ms (p95 0.7) | 2.74 s (p95 3.30) | 407.6 ms (p95 498.5) |

The LLM dominates. Embedding one image and searching the HNSW index take milliseconds.

## F. Abstention

Four confidence signals come from the neighbors alone: top 1 similarity, the gap between the top 1 and top k similarity, organ agreement (weighted share of neighbors behind the most common organ tag) and answer agreement (weighted share behind the most common open answer). I ran RAG on 2000 validation QA pairs, picked the signal with the lowest area under the risk coverage curve, and set the threshold so 80% of validation questions are answered. Then I applied that rule unchanged to the test results of B and C.

Signal chosen on validation: answer_agreement, threshold 0.2013 (target coverage 0.8).

| Signal | test AURC (lower is better) |
|---|---|
| top1 | 0.6088 |
| gap | 0.6060 |
| organ_agreement | 0.6036 |
| answer_agreement | 0.5966 |
| random order | 0.6435 |

At the threshold on test QA: coverage 0.814, score on answered 0.362, on abstained 0.3302, overall 0.356. Score is accuracy for yes/no and token F1 for open questions.
Descriptions: coverage 0.780, fact recall answered 0.3249, abstained 0.0.

![F](../results/figures/F_risk_coverage.png)

Every signal beats a random abstention order, but not by much for single questions. For descriptions the effect is larger: the test images under the threshold had a fact recall of 0.0, so leaving them out raises the average on the rest. Top 1 similarity alone was the weakest signal on validation. A close neighbor is not enough when the next ones disagree.

## G. Knowledge base size

I rebuilt both collections from 10%, 25%, 50% and 100% of the train images (seeds 42, 43 and 44 for the subsets) and reran the retrieval metrics on all test images, plus RAG on a 1000 pair subset of B.

| train images | organ_p@5 | image_answer_recall@5 | question_aware_recall | rag_yesno_accuracy | rag_open_token_f1 |
|---|---|---|---|---|---|
| 10% (260) | 0.281 ± 0.018 | 0.302 ± 0.007 | 0.349 ± 0.007 | 0.543 ± 0.011 | 0.085 ± 0.006 |
| 25% (650) | 0.341 ± 0.015 | 0.365 ± 0.007 | 0.415 ± 0.004 | 0.567 ± 0.011 | 0.102 ± 0.003 |
| 50% (1300) | 0.384 ± 0.004 | 0.423 ± 0.008 | 0.463 ± 0.012 | 0.573 ± 0.004 | 0.107 ± 0.005 |
| 100% (2599) | 0.445 ± 0.000 | 0.485 ± 0.000 | 0.526 ± 0.000 | 0.584 ± 0.000 | 0.124 ± 0.000 |

Mean ± std over seeds 42, 43, 44 (one run at 100%).

![G](../results/figures/G_kb_size.png)

Retrieval metrics grow roughly linearly in the log of the knowledge base size and show no plateau at 2,599 images. Seed to seed variation is small compared to the gaps between sizes. RAG accuracy grows more slowly than retrieval recall, which points at the generator as the bottleneck.

## H. Text queries against the image index

Text to image search sends PLIP text embeddings into an index built from image embeddings, so the queries come from a different distribution than the data (the setting studied by OOD-DiskANN and RoarGraph). I compare 800 validation image queries with 800 validation QA text queries, on the real image index and on a 200,000 vector synthetic image set built the same way as in D.

| queries | mean top 1 similarity to a train image | mean cosine to image centroid |
|---|---|---|
| image queries | 0.926 | 0.843 |
| text queries | 0.290 | 0.250 |

Smallest efSearch (HNSW) or nprobe (IVF) that reaches the recall target:

| dataset | index | target | image queries | text queries |
|---|---|---|---|---|
| images (real) | hnsw | 0.9 | <= 8 | 64 |
| images (real) | hnsw | 0.95 | 16 | 128 |
| images (real) | hnsw | 0.99 | 32 | 256 |
| images (real) | ivf_flat | 0.9 | 8 | 32 |
| images (real) | ivf_flat | 0.95 | 16 | 64 |
| images (real) | ivf_flat | 0.99 | 32 | 128 |
| images synthetic 200k | hnsw | 0.9 | 32 | 256 |
| images synthetic 200k | hnsw | 0.95 | 32 | 512 |
| images synthetic 200k | hnsw | 0.99 | 128 | not reached |
| images synthetic 200k | ivf_flat | 0.9 | 8 | 64 |
| images synthetic 200k | ivf_flat | 0.95 | 16 | 128 |
| images synthetic 200k | ivf_flat | 0.99 | 64 | not reached |

Full sweep:

| dataset | index | param | queries | recall@10 | mean ms |
|---|---|---|---|---|---|
| images (real) | hnsw | 8 | image queries | 0.9446 | 0.009 |
| images (real) | hnsw | 8 | text queries | 0.5421 | 0.008 |
| images (real) | hnsw | 16 | image queries | 0.9874 | 0.012 |
| images (real) | hnsw | 16 | text queries | 0.6964 | 0.012 |
| images (real) | hnsw | 32 | image queries | 0.9990 | 0.018 |
| images (real) | hnsw | 32 | text queries | 0.8221 | 0.019 |
| images (real) | hnsw | 64 | image queries | 0.9999 | 0.030 |
| images (real) | hnsw | 64 | text queries | 0.9320 | 0.034 |
| images (real) | hnsw | 128 | image queries | 1.0000 | 0.054 |
| images (real) | hnsw | 128 | text queries | 0.9786 | 0.062 |
| images (real) | hnsw | 256 | image queries | 1.0000 | 0.107 |
| images (real) | hnsw | 256 | text queries | 0.9951 | 0.119 |
| images (real) | hnsw | 512 | image queries | 1.0000 | 0.248 |
| images (real) | hnsw | 512 | text queries | 0.9994 | 0.262 |
| images (real) | ivf_flat | 1 | image queries | 0.4386 | 0.007 |
| images (real) | ivf_flat | 1 | text queries | 0.1981 | 0.006 |
| images (real) | ivf_flat | 2 | image queries | 0.6355 | 0.008 |
| images (real) | ivf_flat | 2 | text queries | 0.3231 | 0.007 |
| images (real) | ivf_flat | 4 | image queries | 0.8107 | 0.009 |
| images (real) | ivf_flat | 4 | text queries | 0.4760 | 0.008 |
| images (real) | ivf_flat | 8 | image queries | 0.9230 | 0.011 |
| images (real) | ivf_flat | 8 | text queries | 0.6361 | 0.010 |
| images (real) | ivf_flat | 16 | image queries | 0.9785 | 0.015 |
| images (real) | ivf_flat | 16 | text queries | 0.7901 | 0.013 |
| images (real) | ivf_flat | 32 | image queries | 0.9979 | 0.023 |
| images (real) | ivf_flat | 32 | text queries | 0.9075 | 0.020 |
| images (real) | ivf_flat | 64 | image queries | 0.9997 | 0.043 |
| images (real) | ivf_flat | 64 | text queries | 0.9724 | 0.033 |
| images (real) | ivf_flat | 128 | image queries | 1.0000 | 0.060 |
| images (real) | ivf_flat | 128 | text queries | 0.9991 | 0.057 |
| images synthetic 200k | hnsw | 8 | image queries | 0.7739 | 0.028 |
| images synthetic 200k | hnsw | 8 | text queries | 0.2239 | 0.025 |
| images synthetic 200k | hnsw | 16 | image queries | 0.8891 | 0.036 |
| images synthetic 200k | hnsw | 16 | text queries | 0.3450 | 0.037 |
| images synthetic 200k | hnsw | 32 | image queries | 0.9614 | 0.055 |
| images synthetic 200k | hnsw | 32 | text queries | 0.5038 | 0.058 |
| images synthetic 200k | hnsw | 64 | image queries | 0.9871 | 0.094 |
| images synthetic 200k | hnsw | 64 | text queries | 0.6730 | 0.100 |
| images synthetic 200k | hnsw | 128 | image queries | 0.9978 | 0.178 |
| images synthetic 200k | hnsw | 128 | text queries | 0.8124 | 0.185 |
| images synthetic 200k | hnsw | 256 | image queries | 0.9996 | 0.350 |
| images synthetic 200k | hnsw | 256 | text queries | 0.9226 | 0.353 |
| images synthetic 200k | hnsw | 512 | image queries | 1.0000 | 0.705 |
| images synthetic 200k | hnsw | 512 | text queries | 0.9775 | 0.749 |
| images synthetic 200k | ivf_flat | 1 | image queries | 0.5734 | 0.051 |
| images synthetic 200k | ivf_flat | 1 | text queries | 0.4115 | 0.047 |
| images synthetic 200k | ivf_flat | 2 | image queries | 0.7199 | 0.053 |
| images synthetic 200k | ivf_flat | 2 | text queries | 0.5400 | 0.050 |
| images synthetic 200k | ivf_flat | 4 | image queries | 0.8215 | 0.063 |
| images synthetic 200k | ivf_flat | 4 | text queries | 0.6491 | 0.056 |
| images synthetic 200k | ivf_flat | 8 | image queries | 0.9071 | 0.081 |
| images synthetic 200k | ivf_flat | 8 | text queries | 0.7474 | 0.068 |
| images synthetic 200k | ivf_flat | 16 | image queries | 0.9551 | 0.114 |
| images synthetic 200k | ivf_flat | 16 | text queries | 0.8254 | 0.094 |
| images synthetic 200k | ivf_flat | 32 | image queries | 0.9826 | 0.179 |
| images synthetic 200k | ivf_flat | 32 | text queries | 0.8921 | 0.148 |
| images synthetic 200k | ivf_flat | 64 | image queries | 0.9950 | 0.308 |
| images synthetic 200k | ivf_flat | 64 | text queries | 0.9470 | 0.257 |
| images synthetic 200k | ivf_flat | 128 | image queries | 0.9989 | 0.550 |
| images synthetic 200k | ivf_flat | 128 | text queries | 0.9794 | 0.488 |

![H](../results/figures/H_crossmodal.png)

Text embeddings sit far from the image embeddings (mean cosine 0.25 to the image centroid, against 0.84 for image queries). Both index types lose recall on them at the same settings, and the gap grows with the collection: on the synthetic set, HNSW at efSearch 64 drops from 0.987 to 0.673. Reaching 0.9 recall takes about 8 times the efSearch or nprobe, and 0.99 is not reached at all within my sweep. In the app this means text search should use a larger efSearch than image search, or exact search, since the real image index is small.

## Failure cases

RAG descriptions (llama3.2:latest) that passed the abstention rule (answer_agreement >= 0.2013) but mention none of the image's open answers.

### 1. a54d1044c6f77d37 (musculoskeletal, respiratory)

Ground truth open answers: extremities; pulmonary osteoarthropathy; this great toe

Top neighbors: [1] 0.928 3; [2] 0.928 dead typical very long fingers; [3] 0.928 that

Output: Based on the reference images, the query image likely shows a gangrenous toe in an infant, with the main findings being gangrene and a band constriction in the skin above the ankle (similar to [3] and [4]). The image is likely stained with a hematoxylin and eosin (H&E) stain, as this is a common staining technique used in pathology. However, it is unclear whether the image shows the distal and middle phalanges, as this is not consistently mentioned across the reference images (similar to [5] and [6]).   Evidence: [1][2][3][4][5][6]  Confidence: low

### 2. 1138ebd69f0b2e7c (musculoskeletal)

Ground truth open answers: bone; musculoskeletal

Top neighbors: [1] 0.926 lungs; [2] 0.899 lungs; [3] 0.897 lungs

Output: Based on the reference images, the query image likely shows lungs, with respiratory findings present. The main findings include hyaline membrane disease, which is characterized by yellow discoloration due to hyperbilirubinemia [1-5]. The image is likely stained using a hematoxylin and eosin (H&E) stain, as this is a common staining technique used in pathology [1-5]. However, it is unclear whether the image shows a specific type of hyaline membrane disease, such as respiratory distress syndrome (RDS) in newborns [1-5].  Evidence: [1-5]  Confidence: low

### 3. 2bcc01ba1a4fca40 (no organ tag)

Ground truth open answers: abdomen; gross; natural; nodular tumor; nodular tumor cut surface natural color yellow and white typical gross sarcoma; peritoneum; retroperitoneal liposarcoma; surface natural color yellow and white typical gross sarcoma; typical; white; yellow

Top neighbors: [1] 0.947 oral; [2] 0.941 oral; [3] 0.933 excellent example of brenner tumor

Output: Based on the reference images, the query image appears to show a lesion in the larynx, with hypopharyngeal edema present [1, 6]. The image likely shows an ulcerative lesion, possibly a squamous cell carcinoma, which is well shown [2]. The stain or technique used is not specified, but it appears to be a high-quality image that shows the lesion and surrounding tissue in detail [1, 2].  Evidence: [1, 2, 6]  Confidence: medium

### 4. 87eaabbaee49a104 (no organ tag)

Ground truth open answers: extremities; hand; simian crease

Top neighbors: [1] 0.918 foot; [2] 0.906 7; [3] 0.902 early lesion with erythematous appearance

Output: I'm unable to view the query image. Based on the reference images provided, I can only make educated guesses. Here's my attempt:  The query image likely shows a musculoskeletal structure, specifically the foot, as it is mentioned in reference [1]. The main findings appear to be related to the musculoskeletal system, with possible involvement of rheumatoid arthritis, as suggested by reference [1]. The image may be stained or processed using a technique that highlights the musculoskeletal details, such as a radiograph or histopathological section.  However, I must note that the similarity scores are relatively low, with most references showing a similarity score below 0.90. This suggests that the match is weak, and I should exercise caution in making any definitive statements.  Evidence: [1], [2], [3], [4], [5], [6], [7], [8], [9], [10]  Confidence: low

### 5. 3d70e61979f73841 (skin)

Ground truth open answers: skin

Top neighbors: [1] 0.891 right coronary artery; [2] 0.887 stomach; [3] 0.885 oral

Output: I'm unable to describe the query image as I don't have the ability to see it. However, based on the reference images provided, I can make an educated guess about the query image.  The query image likely shows a cardiovascular structure, possibly with atherosclerosis and acute thrombus, given the high similarity score with reference image [1]. The image may also show signs of cardiovascular disease, such as atherosclerosis or myocardial infarction. The stain or technique used is not specified, but it appears to be a radiographic image, given the mention of a cardiovascular structure and atherosclerosis.  Evidence: [1][2][3][4][5][6][7][8][9][10]  Confidence: low

### 6. e4bff9230708ac9a (hematologic)

Ground truth open answers: lymph nodes

Top neighbors: [1] 0.975 lymph nodes; [2] 0.909 lymph nodes; [3] 0.873 lymph nodes

Output: I'm unable to describe the query image as I don't have the ability to see it. However, based on the reference images provided, I can make an educated guess about the query image.  The likely organ or tissue is a lymph node, as suggested by the reference images [1], [2], and [3]. The main findings appear to be related to lymphoma, specifically nodular sclerosing Hodgkin's disease, as indicated by the reference images [1], [2], and [3]. The stain or technique used is not specified, but it appears to be a histopathological image, as suggested by the reference images [1], [2], and [3].  The match is strong, with similarity scores above 0.90, indicating a high degree of similarity between the query image and the reference images.  Evidence: [1], [2], [3]  Confidence: high

### 7. 9ea92248ddc4bb68 (endocrine)

Ground truth open answers: 20; 30; adrenal; adrenal of premature 30 week gestation gram infant lesion; endocrine; endocrine system; fixed tissue hemorrhage hematoma in left adrenal of premature 30 week gestation gram infant; fixed tissue hemorrhage hematoma in left adrenal of premature 30 week gestation gram infant lesion had ruptured causing 20 ml hemoperitoneum unusual lesion; hemorrhage in newborn; ruptured 20 ml hemoperitoneum unusual

Top neighbors: [1] 0.968 fixed tissue but not bad color stillborn infant maternal sepsis e coli hemorrhaged into peritoneum; [2] 0.908 spleen; [3] 0.903 adrenal medullary tumor

Output: Based on the reference images, the query image likely shows a fixed tissue with a hematoma, possibly in the adrenal gland. The main findings are a cortical nodule and a hematoma, which are consistent with adrenal gland pathology [1]. The stain or technique used is not specified, but the image appears to be a histological section. The similarity score is 0.893, indicating a moderate match.  Evidence: [1][7]  Confidence: medium

### 8. 416456eaf6cbd8de (cardiovascular)

Ground truth open answers: cardiovascular; coronary artery; intimal smooth muscle cells with lipid in cytoplasm and precipitated lipid in interstitial space; vasculature; with lipid in cytoplasm and precipitated lipid in interstitial space

Top neighbors: [1] 0.948 dr garcia tumors 14; [2] 0.935 intimal smooth muscle cell with lipochrome pigment; [3] 0.932 urinary

Output: Based on the reference images, the query image appears to show a tumor in the brain, specifically a glioblastoma multiforme [1]. The main findings are the presence of tumor cells and a characteristic appearance of the tumor [1]. The stain or technique used is not specified, but it is likely a histological section showing the tumor's cellular morphology [1].   However, it's worth noting that the similarity score is 0.948, which is relatively high, suggesting a strong match. Additionally, the reference image [2] shows a similar finding, but with a focus on intimal smooth muscle cells and lipochrome pigment, which is not present in the query image.  Evidence: [1], [5], [6]  Confidence: high

### 9. 6a8bb60096690596 (skin)

Ground truth open answers: petechial and purpuric hemorrhages; skin; white skin close-up view quite good

Top neighbors: [1] 0.851 1; [2] 0.850 but not good color many petechial and purpuric hemorrhages case of stcell leukemia; [3] 0.849 the lower lobe

Output: Based on the reference images, the query image likely shows a gastrointestinal tissue, specifically the stomach, with petechial hemorrhages. The main findings are the presence of gastrointestinal tissue and petechial hemorrhages, which are consistent with a diagnosis of disseminated intravascular coagulation and alpha-deficiency [1]. The stain or technique used is not specified, but the image appears to be a histological section, given the presence of petechial hemorrhages and the overall appearance of the tissue [1]. The similarity score of 0.851 indicates a moderate match with reference image [1].  Evidence: [1]  Confidence: low

### 10. 4ea41e3395e5c6d9 (cardiovascular)

Ground truth open answers: cardiovascular; coronary artery atherosclerosis; vasculature

Top neighbors: [1] 0.939 adrenal medullary tumor; [2] 0.935 atherosclerosis; [3] 0.918 atherosclerosis

Output: Based on the reference images, the query image likely shows a lesion in the adrenal gland, specifically a cortical nodule [9][10]. The main findings are a typical adrenal lesion with a well-defined border and a characteristic appearance under histological examination [9]. The stain or technique used is not specified, but it appears to be a hematoxylin and eosin (H&E) stain, given the presence of a clear border and the typical appearance of adrenal cortical tissue [9].   Evidence: [1][2][3][4][5][6][7][8][9][10]  Confidence: low

![failures](../results/figures/failure_cases.png)
