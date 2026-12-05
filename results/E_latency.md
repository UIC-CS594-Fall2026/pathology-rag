# E. End to end latency (20 test images, hnsw index)

| model | embed | search | describe (LLM) | ask (total) |
|---|---|---|---|---|
| llama3.2:latest | 27.9 ms (p95 31.4) | 0.6 ms (p95 0.8) | 1.89 s (p95 2.40) | 272.2 ms (p95 312.3) |
| qwen2.5:7b | 27.5 ms (p95 32.0) | 0.5 ms (p95 0.7) | 2.74 s (p95 3.30) | 407.6 ms (p95 498.5) |
