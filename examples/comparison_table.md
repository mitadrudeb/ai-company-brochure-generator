### Blue Bottle, all three approaches

| Approach | First word | Total | Words | Flagged terms | Confirmed errors | Cost per brochure | Hardware |
|---|---|---|---|---|---|---|---|
| OpenAI (gpt-6-luna) | 4.3 s | 7.4 s | 405 | 0 | 0 | $0.00111 | none (API) |
| Llama 3.2 3B, laptop CPU | 176.4 s | 265.7 s | 241 | 0 | 1 | no API fee | laptop CPU |
| Qwen2.5-7B, Colab T4 | 10.3 s | 77.1 s | 426 | 3 | 2 | no API fee | Colab T4 GPU (5.6 GB used) |

### Four sites, OpenAI and Qwen

| Approach | Brochures | Total time | Words | Flagged terms | Confirmed errors | Cost per brochure |
|---|---|---|---|---|---|---|
| OpenAI | 4 | 5.5-7.4 s | 331-405 | 0 | 0 | $0.00113 (mean) |
| Qwen2.5-7B, Colab T4 | 4 | 32.5-77.1 s | 252-426 | 3 | 4 | no API fee |

One run per brochure. Times cover the writing step only. Cost covers link selection and writing
(prices checked 2026-12-01, measured in a separate run). "No API fee" leaves out electricity and
hardware. Flagged terms come from an automatic check, confirmed errors from reading the brochures.
