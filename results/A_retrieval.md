# A. Retrieval quality (848 test images, near duplicates excluded)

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
