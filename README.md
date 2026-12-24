# aireliance

[![tests](https://github.com/Decadentry/aireliance/actions/workflows/tests.yml/badge.svg)](https://github.com/Decadentry/aireliance/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25615063.svg)](https://doi.org/10.5281/zenodo.25615063)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10-3.12](https://img.shields.io/badge/python-3.10--3.12-blue.svg)](pyproject.toml)

**Reliance metrics, pilot-based sample size and power simulation for human-AI reader studies, with an open
re-analysis of the public Collab-CXR radiologist-AI experiment.**

> Research and education use only. Not a medical device. It analyses how readers use AI advice; it does not make
> or support clinical decisions.

`aireliance` is motivated by Ramezanzade, Dascalu, Bakhshandeh, Uribe, Ibragimov and Bjørndal,
*The Impact of Training Dental Students to Use an Artificial Intelligence-Based Platform for Pulp Exposure Prediction
Prior to Deep Caries Excavation: A Proof-of-Concept Randomised Controlled Trial*, Int Endod J 2026;59(6):1248-1256,
[doi:10.1111/iej.70046](https://doi.org/10.1111/iej.70046) (open access, PMC13158546). In that trial 18 dental students
(9 per arm) used an AI platform on 292 deep-caries cases; mean agreement with the AI was 0.83 in the arm that received
a 1-hour training session and 0.76 in the control arm (difference not statistically significant), with mean accuracy
0.69 vs 0.68, and the authors planned at least 31 students per arm for a full trial. No participant-level data or code
are publicly available as far as we could find, so this repository does **not** re-analyse the trial. It provides
(1) a small library for reader-AI studies, (2) checks that use only the numbers printed in the paper, and (3) an
analysis of the same questions on a large public dataset. It is independent code; the authors have not reviewed or endorsed this tool.

## Why agreement with AI needs a second number

For any set of reads, with AI accuracy `a`, `r_correct` = P(reader agrees with AI | AI correct) and
`r_wrong` = P(reader agrees with AI | AI wrong), two identities hold exactly:

```
agreement = a * r_correct + (1 - a) * r_wrong
accuracy  = a * r_correct + (1 - a) * (1 - r_wrong)
```

Agreement rises when readers follow the AI more in *either* situation; accuracy rises only if
`a * change(r_correct) > (1 - a) * change(r_wrong)`, because each extra agreement with a wrong AI costs exactly one
correct decision. Comparing two conditions on the same cases, the change in agreement splits without any further
assumption into `a * change(r_correct) = (change in agreement + change in accuracy) / 2` (from following a correct AI)
and `(1 - a) * change(r_wrong) = (change in agreement - change in accuracy) / 2` (from following a wrong AI). `aireliance` reports both following rates,
their difference (`discrimination`), over- and under-reliance, switches between unaided and aided reads, and the
change decomposition between two conditions.

## Install and quick start

```bash
pip install git+https://github.com/Decadentry/aireliance
aireliance implied --agreement 0.76 --accuracy 0.68 --ai-accuracy 0.78   # following rates behind published means
aireliance samplesize --d 0.72 --pilot-n 9                              # n per arm, CI of d, assurance
aireliance simulate --readers 31 --cases 292 --r-correct-2 0.833 --r-wrong-2 0.818 --reps 200
aireliance score reads.csv --by reader          # columns human, ai, truth (0/1) and a reader id
```

```python
from aireliance import reliance_summary, change_decomposition, implied_following, TrialDesign, power
s = reliance_summary(human, ai, truth)       # agreement, accuracy, sens, spec, F1, r_correct, r_wrong, ...
```

Reproduce everything (about 3 minutes on 2 CPU cores):

```bash
git clone https://github.com/Decadentry/aireliance && cd aireliance
pip install -e ".[dev,experiments]"
python experiments/run_paper.py              # E1-E3 -> results/paper_checks.json
python scripts/download_collabcxr.py         # Collab-CXR primary file (OSF z7apq, CC BY 4.0, 36 MB) into data/
python experiments/run_collabcxr.py          # E4-E7 -> results/collabcxr.json, docs/figures/collabcxr_following.png
python experiments/run_sim.py                # E8 -> results/simulation.json, docs/figures/sim_power.png
python -m pytest -q
```

## Results

All numbers below are copied from the JSON files in `results/`.

### E1-E3: checks on the published numbers (Ramezanzade et al.)

| Check | Result |
|---|---|
| n per arm for g = 0.72, 80% power, alpha 0.05 | normal approximation 30.3 -> **31** (matches the paper); exact non-central t 31.3 -> 32 (power at 31: 0.796) |
| 95% CI of g = 0.72 with 9 + 9 participants | -0.25 to 1.67 |
| Assurance (probability of a significant result in the expected direction, averaged over the pilot uncertainty) for 31 per arm | 0.65 |
| Planning from a 9 + 9 pilot when the true d is 0.72 (20,000 simulated pilots) | 6.0% of pilots give g <= 0; planned n median 31 (IQR 15-80); 50% of the planned trials have < 80% power |
| Agreement SDs back-calculated from Table 1 (t-based CIs) | training 0.091, control 0.052; Welch t 2.00, df 12.7, p 0.067; Hedges g 0.90 (0.71-1.12 over the rounding of the printed values; 0.76 with z-based CIs). The reported 0.72 lies at the lower edge of the rounding range. The Results text gives slightly different CIs (0.75-0.90, 0.72-0.81): g 0.83, p 0.088. The CI method is not stated, so symmetric t-based CIs are our assumption. |
| Internal consistency | prevalence 68/292 with the published sensitivity and specificity gives accuracy 0.682 (control) and 0.691 (training), as reported; the AI model's CV sensitivity/specificity 0.62/0.83 give 0.781 (reported 0.78) |
| Split of the agreement difference (assumption-free, from arm means) | +0.07 agreement and +0.01 accuracy: +0.04 from following a correct AI, +0.03 from following a wrong AI (rounding range 0.03-0.05 vs 0.02-0.04) |
| Accuracy from Table 1 | Hedges g 0.22, Welch p 0.63 |
| Following rates implied by Table 1 means at AI accuracy 0.78 | control r_correct 0.78, r_wrong 0.68; training r_correct 0.83, r_wrong 0.82 |

The split row needs no assumption about the AI: about four sevenths of the higher agreement in the trained arm is
agreement with a correct AI and three sevenths agreement with a wrong AI, and the second part cancels most of the
first in accuracy. Within the rounding of the printed means even the ordering of the two parts is uncertain, and the
trial's sampling uncertainty is much larger. The *rates* need the AI accuracy on the 292 cases, which the paper does
not report for the platform; we use the 10-fold CV accuracy it quotes (0.78). The platform could be more accurate on
these cases if it showed in-sample predictions. Over AI accuracies 0.70-0.86 (above 0.86 the training arm is
infeasible) the arm difference is +0.05 to +0.06 for r_correct and +0.10 to +0.21 for r_wrong
(`results/paper_checks.json`, `E3_implied_following`): the rate of following a wrong AI differs more between arms
than the rate of following a correct one. The inversion is exact for arm means of reader-level values when all readers
read the same cases with binary decisions, no missing reads and one reference standard. This is an arithmetic reading
of group means, not a re-analysis of the trial data.

### E4-E7: Collab-CXR (227 radiologists, 324 chest X-rays, AI shown or not)

Data: Moehring et al., *A Dataset for Understanding Radiologist-Artificial Intelligence Collaboration*, Sci Data
2025;12:739, [doi:10.1038/s41597-025-05054-0](https://doi.org/10.1038/s41597-025-05054-0), OSF
[z7apq](https://osf.io/z7apq/), CC BY 4.0. Four pathologies with prevalence >= 10% and AI errors (airspace opacity,
atelectasis, cardiomediastinal abnormality, support device); reader decision = reported probability >= 0.5, AI
decision = shown AI probability >= 0.5 (readers saw the continuous AI probability; the cut-off is ours), reference =
the dataset's binary US diagnostic standard; clinical-history arms pooled; 83,840 reads. The `abnormal` label is
excluded because the AI is positive in 85% of cases at 0.5 (AI accuracy 0.34). Atelectasis is nested under airspace
opacity in the reporting form (57% of its reads were not displayed and recorded as 0) and its AI is positive in only
1.2% of cases, so the four labels are not independent (`E4e_ai_profile`, `E4d_atelectasis_visible`).

| Pooled reads | AI not shown | AI shown |
|---|---|---|
| All four: agreement / accuracy | 0.845 / 0.845 | 0.872 / 0.859 |
| All four: r_correct / r_wrong | 0.888 / 0.498 | 0.912 / 0.558 |
| Airspace opacity: agreement / accuracy | 0.806 / 0.819 | 0.846 / 0.818 |
| Airspace opacity: r_correct / r_wrong | 0.871 / 0.460 | 0.894 / 0.590 |

Reader-level paired changes (AI shown minus not shown, mean over 227 readers; CIs resample readers with cases held
fixed): all four pathologies, agreement +0.029 (0.021 to 0.037), accuracy +0.016 (0.010 to 0.023), r_wrong +0.060
(0.035 to 0.087); airspace opacity, agreement +0.039 (0.026 to 0.052), accuracy -0.003 (-0.014 to 0.009), r_wrong
+0.123 (0.082 to 0.163). Resampling readers and cases together widens the pooled intervals (all four: agreement
0.017 to 0.038, accuracy 0.005 to 0.024; airspace opacity: accuracy -0.020 to 0.019; `E4b_two_way_bootstrap_ci`).
Effects are similar across the three designs (agreement +0.029, +0.023, +0.035; `E5b_by_design`).

At the 0.5 cut-off, airspace opacity shows the shape of the dental arm difference: more agreement with flat accuracy,
the extra agreement split about equally between a correct AI (+0.020) and a wrong AI (+0.021). Pooled over the four
labels the split is +0.021 vs +0.007 and accuracy rose (+0.014), although discrimination (r_correct - r_wrong) fell
slightly (-0.036): with AI accuracy near 0.89, a gain in following a correct AI outweighs a larger rate gain in
following a wrong one. This picture depends on the cut-off (`E4c_threshold_sensitivity`):

| Cut-off | Pooled: change in agreement / accuracy / r_wrong | Airspace opacity: change in agreement / accuracy / r_wrong |
|---|---|---|
| 0.3 | +0.053 / +0.005 / +0.149 | +0.097 / -0.025 / +0.196 |
| 0.5 | +0.028 / +0.014 / +0.060 | +0.040 / -0.001 / +0.130 |
| 0.7 | +0.011 / +0.009 / +0.004 | +0.001 / +0.007 / -0.023 |

For atelectasis, restricting to displayed reads changes the agreement/accuracy change from -0.000/+0.009 to
+0.028/+0.035.

Design 3 (35 radiologists read the same 50 cases without, then with AI; 7,000 paired reads): readers disagreed with
the AI on 18.0% of unaided reads and switched to the AI in 41.6% of those; they switched to a correct AI in 51.7%
and to a wrong AI in 24.4% of such disagreements; 471 switches were beneficial and 330 harmful. Aided accuracy 0.862
vs unaided 0.842, always-follow-AI 0.889 and best-of-both 0.955.

Emulated between-reader trial (each resampled reader contributes one randomly assigned condition, Welch t, 2,000
replicates; readers drawn with replacement): power to detect the AI-shown effect with 31 readers per arm is 0.39 for
agreement and 0.23 for accuracy; 80 per arm gives 0.79 and 0.43. Reader values here come from 15-50 cases per
condition and the contrast is AI shown vs not shown, not training, so these figures illustrate the method and do not
transfer to the dental design.

![Collab-CXR following rates](docs/figures/collabcxr_following.png)

### E8: simulated two-arm reader trials

Population-average following rates set to the paper-implied control (0.78 / 0.68) and training (0.833 / 0.818)
values, AI accuracy 0.78, reader SD on the logit scale 0.5 (reader-level agreement SD about 0.07, close to the
t-based Table 1 back-calculation, so the standardised agreement difference is about 1.0), correlation 0.5 between a
reader's two following propensities, case SD 1.0, 400 replicates per cell.

| Readers per arm (292 cases) | 9 | 20 | 31 | 50 | 80 |
|---|---|---|---|---|---|
| A (undiscriminating, as implied): power for agreement | 0.59 | 0.93 | 0.99 | 1.00 | 1.00 |
| A: power for accuracy | 0.07 | 0.10 | 0.12 | 0.15 | 0.26 |
| B (same +0.07 agreement, discriminating): power for accuracy | 0.98 | 1.00 | 1.00 | 1.00 | 1.00 |

Calibrated instead to the reported g = 0.72 (reader SD 0.8), power for agreement with 31 per arm is 0.79 (matching
the paper's 80% target) and power for accuracy 0.09 (`A_calibrated_g072_sd_reader_0_8`). Varying the correlation
(0, 0.5, 0.9) gives agreement power 0.97-1.00 and accuracy power 0.13-0.21 at 31 x 292 (`rho_sensitivity_A_31x292`).
So if the arm difference in following were as the pilot means imply, a 31-per-arm trial planned on agreement would
have reasonable power for agreement but little for accuracy. If training instead made following discriminating, the
same agreement gain would come with a +0.09 accuracy gain that 9 readers per arm already detect in this model. Fewer
cases (25-100) lower the power for agreement, most at small reader numbers.

![Power](docs/figures/sim_power.png)

## Honest comparison with the paper

* Reproduced: the n = 31 per arm (normal approximation for g = 0.72); the non-significant agreement difference
  (Welch p 0.067 from Table 1); the accuracies from sensitivity, specificity and prevalence.
* Not exactly reproducible from the printed summaries, consistent within rounding: Hedges g from Table 1 is 0.90
  with t-based CIs (0.83 with the CIs in the Results text); the reported 0.72 lies at the lower edge of the rounding range
  (0.71-1.12) and is close to the z-based value (0.76).
* Extends: the following-rate decomposition, the pilot-uncertainty analysis, real-data evidence from Collab-CXR, and
  power for accuracy as well as agreement.
* Not done: no re-analysis of the trial's participant- or case-level data (not public); no claim about the dental
  AI model itself.

## Limitations

The implied following rates depend on an assumed platform AI accuracy and use arm means. Collab-CXR concerns chest
radiographs read by radiologists, not dental students; its binary decisions come from a cut-off on elicited
probabilities (results change with it), its reference is a panel standard, and the four labels were chosen by us
(prevalence >= 10% and AI errors; `abnormal` excluded as above). In design 1 readers saw different cases with and
without AI; in design 2 the same 60 cases in all four AI x history conditions (repeated exposure); in design 3 the
same 50 cases first without, then with AI (order and anchoring confounded with AI). Reader-only bootstrap CIs are
conditional on the cases; per-reader r_wrong rests on few AI-wrong reads (median 5 for airspace opacity). The
simulation uses a logistic random-effects model with chosen variance components; analyses are reader-level Welch
t-tests, not crossed mixed models.

## Intended use

Planning and analysing reader studies of AI assistance (dental or other imaging), teaching, and checking published
summary numbers. Not for clinical use.

## How to cite

Software: [doi:10.5281/zenodo.25615063](https://doi.org/10.5281/zenodo.25615063) (v1.0.0; all versions [doi:10.5281/zenodo.25615062](https://doi.org/10.5281/zenodo.25615062)). Technical note (4 pages, PDF in `docs/`): [doi:10.5281/zenodo.25615099](https://doi.org/10.5281/zenodo.25615099).

Please cite the software (see `CITATION.cff`), the source paper (doi:10.1111/iej.70046), and,
when you use the Collab-CXR analysis, Moehring et al. 2025 (doi:10.1038/s41597-025-05054-0).

## Acknowledgements

The question and the published numbers come from Ramezanzade et al. (Int Endod J 2026). Collab-CXR data: Moehring,
Agarwal, Rajpurkar, Salz and colleagues (CC BY 4.0). Licence: MIT, (c) 2026 Hossein Boustani Hezarani / Decadentry.
