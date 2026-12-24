# aireliance - specification (written 24 Dec 2026, before running E4-E8)

## Problem
Reader studies of AI assistance often report "agreement with AI" next to accuracy. Ramezanzade et al. (Int Endod J
2026, doi:10.1111/iej.70046; proof-of-concept RCT, 9 + 9 dental students, 292 deep-caries cases) found higher agreement
with the AI in the trained arm than in the control arm (0.83 vs 0.76; not statistically significant) with similar
accuracy (0.69 vs 0.68), and planned >= 31 students
per arm from the pilot effect size (Hedges g 0.72). Two questions follow: (1) what kind of change in reliance
produces more agreement without more accuracy, and (2) how reliable is a sample size planned from a 9 + 9 pilot?

Amendment (after S4 review, 24 Dec): assumption-free split, directional assurance, threshold 0.3/0.7 and
visible-only sensitivity, two-way bootstrap, by-design effects, simulation calibrated to g = 0.72 and rho
sensitivity were added after the first results; the pathology choice was made before E4 was run but is not
verifiable from the repository alone.

## Method of the paper (in our words)
Two-arm parallel RCT of participants (training vs no training), all reading the same 292 cases with AI predictions
shown; reader-level metrics (agreement with AI, F1, accuracy, sensitivity, specificity, time); two-sample t-test;
sample size from Hedges g with 80% power and alpha 0.05.

## What we add
* Metrics: following rates when the AI is correct / wrong, discrimination, over-/under-reliance, exact identities,
  change decomposition, switch table for paired unaided/aided reads, oracle bounds.
* Paper checks (E1-E3) from printed numbers only: sample size (normal and exact t), CI of g, assurance, pilot-planning
  simulation, Table 1 summary-statistic Welch test with rounding range, implied following rates with an AI-accuracy
  sensitivity range.
* Real data (E4-E7): Collab-CXR (Moehring et al. Sci Data 2025, OSF z7apq, CC BY 4.0; script download, not
  redistributed). Pathologies fixed in advance: airspace opacity, atelectasis, cardiomediastinal abnormality, support
  device (prevalence >= 10% and AI errors in the reference). Threshold 0.5 for reader and AI probabilities;
  reference gt_binary_simple_us. Pooled and reader-level paired changes (reader bootstrap 2,000), design-3 switches,
  emulated between-reader trial power (2,000 replicates).
* Simulation (E8): two-arm reader trial with logistic reader and case random effects, rates calibrated to the paper's
  implied values; scenario A (as implied) and B (same agreement gain, discriminating), null; 9-80 readers per arm,
  25-292 cases.

## Acceptance criteria
Tests for identities, inversion, sample-size textbook values, Welch vs scipy, simulation calibration and null size,
CLI errors; ruff clean; CI on Python 3.10-3.12; every number in README and tech note from results/*.json.

## Repo
Name `aireliance`; description "Reliance metrics, pilot-based sample size and power simulation for human-AI reader
studies"; topics dental-ai, human-ai-collaboration, reader-study, automation-bias, sample-size, randomized-trial,
radiology, python.
