# H. Text queries against the image index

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
