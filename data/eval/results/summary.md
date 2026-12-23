# Evaluation results

Questions scored: 30 of 32. Benchmark: 20 local (3 of them multi-hop), 12 global. System model: qwen/qwen3.8-27b. Judge model: openai/gpt-oss-120b.

Latency includes the pauses the script adds between calls to stay within Groq's rate limits, so compare LLM calls and tokens for cost.

| Subset | System | n | Correctness | Grounded | Keyword recall | Latency (s) | LLM calls | Tokens (in/out) |
|---|---|---|---|---|---|---|---|---|
| All | vector_rag | 30 | 0.683 | 0.983 | 0.789 | 8.77 | 1 | 470 / 89 |
| All | graphrag | 30 | 0.633 | 1.0 | 0.738 | 15.814 | 2 | 756 / 90 |
| Local (fact) | vector_rag | 20 | 0.825 | 1.0 | 0.892 | 8.392 | 1 | 505 / 38 |
| Local (fact) | graphrag | 20 | 0.775 | 1.0 | 0.867 | 15.836 | 2 | 841 / 51 |
| of which multi-hop | vector_rag | 3 | 0.333 | 1.0 | 0.444 | 9.743 | 1 | 533 / 86 |
| of which multi-hop | graphrag | 3 | 0.333 | 1.0 | 0.444 | 17.797 | 2 | 941 / 108 |
| Global (theme) | vector_rag | 10 | 0.4 | 0.95 | 0.583 | 9.527 | 1 | 400 / 190 |
| Global (theme) | graphrag | 10 | 0.35 | 1.0 | 0.482 | 15.769 | 2 | 586 / 168 |

## Router (graphrag)

| Labelled type | Routed local | Routed global |
|---|---|---|
| local | 19 | 1 |
| global | 0 | 10 |

Router accuracy: 0.967
