First public release of aireliance: reliance metrics, pilot-based sample size and power simulation for human-AI
reader studies, motivated by Ramezanzade et al., Int Endod J 2026 (doi:10.1111/iej.70046).

- Library + CLI (`aireliance score | implied | samplesize | simulate`), 33 tests, CI on Python 3.10-3.12.
- E1-E3: checks from the paper's printed numbers (n = 31 per arm reproduced; assumption-free split of the agreement
  difference: +0.04 from following a correct AI, +0.03 from following a wrong AI).
- E4-E7: Collab-CXR (227 radiologists, CC BY 4.0, downloaded by script) with threshold, visibility and two-way
  bootstrap sensitivity analyses.
- E8: simulated reader trials: with 31 readers per arm and the paper-implied following rates, power is 0.79 for
  agreement and 0.09 for accuracy when calibrated to g = 0.72.
- Technical note attached (docs/technical_note.pdf).

Research and education use only. Not a medical device.
