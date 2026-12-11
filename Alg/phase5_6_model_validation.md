# Phases 5+6 — Model Selection & Validation — Project 62: Mango Leaf Disease Classification

- **Date:** 8 Dec 2026
- **Worker:** Phases 5+6 worker (parent coordinator 0eb536b7)
- **Scope:** model selection (Phase 5) and training/validation verification (Phase 6), on the
  Phase 2/3/4 record. Originals never modified; no original file was written to.
- **Method:** (a) stored-output audit of the 36-cell work notebook
  `62-mango-leaf-disease-full-5models-executed.ipynb` (exec counts 1–36, 0 errors) and of
  `62-reexecuted.ipynb` / `62-corrected.ipynb`; (b) independent refit of **all five model rows**
  from the cached feature tables in Phase 3's scratch dirs (`reexec/` = original defective
  features, `reexec_corr/` = corrected true-hue features) with `~/workspace/venv_nb/bin/python`
  (scikit-learn 1.9.1, NumPy 2.5.5, XGBoost 3.4.1 — the same environment as the Phase 3 local
  run), using each notebook's own settings (LogReg/SVM on the train-fit scaled matrix, trees on
  raw features; StratifiedKFold(3, shuffle, seed 42); split 70/15/15, seed 42 — train 415 /
  val 89 / test 89 on the 593 clean sample rows); (c) aHash/dHash/pHash near-duplicate audit
  implemented directly (PIL + `scipy.fftpack.dct`, no imagehash package installed) over the 593
  clean sample images; (d) Wilson score CIs (z = 1.96), bootstrap macro-F1 CIs (2,000 resamples,
  seed 42, percentile method), McNemar tests (continuity-corrected χ² + exact binomial
  two-sided); (e) audit-computed feature-group ablations (LogReg only, corrected features, same
  protocol — this phase's own measurement, not project output); (f) audit-computed calibration
  (log-loss / Brier / ECE) from predicted probabilities where available. No notebook was
  re-executed; no download. Analysis script:
  `~/workspace/master-research-audit/working/62/phase5_6_analysis.py`, results
  `phase5_6_results.json`, refit tables `phase5_6_refits_original.csv` /
  `phase5_6_refits_corrected.csv`, log `phase5_6_analysis.log`; hash-label follow-up
  `phase5_6_hash_labels.py`.
- **Headline verdict: the five subset model rows are real, exactly reproducible measurements —
  but the ranking among them is noise on n=89 (no pairwise difference is significant), the
  selection that crowned LogisticRegression was made on the test set, split-draw variance across
  five seeds (±5.4 points SD, 12.4-point range) dwarfs every gap in the table including the
  hue-fix effect, the corrected-feature SVM jump (+6.8 test points) is not supported by its CV,
  and the only full-data score in the project (LogReg 0.7654) remains unverified. The honest
  subset headline is the corrected LogReg test 0.7191 (Wilson 95% CI 0.618–0.802) with macro-F1
  0.7138 — and it must never be presented as a full-data number.**

## 0. Read-this-first: what is subset and what is full-data

Every number in §§1–7 below is a **subset** measurement (593 clean rows from the 600-image
sample; test n=89) unless it is explicitly labelled full-data. The full-data run (LogReg test
0.7654, n=827, macro-F1 0.7413, CV 0.7566 ± 0.0094) is **not verified** — the full dataset is
not on disk (Phase 2 §0) — and no subset number in this phase is compared against it. The one
full-data computation in this phase is the Wilson CI in §5.1 (633/827), which is arithmetic on
the published counts and is labelled as such. Subset-vs-subset comparisons only.

## 1. All tried models — reproduced and tabulated

Every row below was reproduced **exactly** (all deltas 0.0000 to 4 decimals, including every
CV fold) by the independent refit from cached features, on the original (defective) feature
table. The five rows are therefore no longer merely "local-run values" in the unverified
sense — they are local-run values now independently reproduced bit-for-bit. They remain
local-environment subset measurements: the published Kaggle run printed scores only for the
kept model (LogReg), so the other four rows cannot be presented as published-run results, and
none of the five rows is a full-data result.

### 1.1 Original (defective) features — the stored 5-model table, refit

Split: train 415 / val 89 / test 89. Val accuracy is new in this phase (the work notebook
never evaluates val). Weighted-F1 and per-class tables for the four non-kept models are new
in this phase (§3).

| Model | Train acc | CV mean ± std (pop.) | CV folds | Val acc | Test acc | Test macro-F1 | Test weighted-F1 | Correct (n=89) |
|---|---|---|---|---|---|---|---|---|
| **LogisticRegression (multinomial, balanced) — kept** | 0.8072 | **0.6483 ± 0.0323** | 0.6043, 0.6594, 0.6812 | 0.6854 | **0.7303** | **0.7229** | 0.7238 | 65 |
| XGBoost (300 trees, depth 6, lr 0.05) | 1.0000 | 0.6314 ± 0.0204 | 0.6115, 0.6232, 0.6594 | 0.6629 | 0.6517 | 0.6472 | 0.6491 | 58 |
| SVM RBF (C=10, balanced) | 0.9542 | 0.6243 ± 0.0703 | 0.5324, 0.6377, 0.7029 | 0.6629 | 0.6404 | 0.6263 | 0.6264 | 57 |
| RandomForest (300 trees, balanced_subsample) | 1.0000 | 0.6193 ± 0.0342 | 0.6043, 0.5870, 0.6667 | 0.6404 | 0.6404 | 0.6247 | 0.6256 | 57 |
| ExtraTrees (300 trees, balanced) | 1.0000 | 0.6025 ± 0.0243 | 0.5683, 0.6232, 0.6159 | 0.6742 | 0.6292 | 0.6179 | 0.6183 | 56 |

Notes:
- Deltas vs `results_summary_all_models.csv` (and vs the work notebook's cell-28 stored
  table): **0.0000 on every cell** — train, CV mean, CV std, test, macro-F1, all five rows.
- `results_summary_all_models.csv` rows match the work notebook's stored table exactly
  (Phase 3 §5). No provenance break of the Project 61 P56-2 kind exists here: the CSV, the
  work notebook, and this refit agree.
- Train–test gaps: LogReg 0.0769, XGBoost 0.3483, SVM 0.3138, RandomForest 0.3596,
  ExtraTrees 0.3708. The three tree models memorise train perfectly (1.0000) — the ExtraTrees
  gap is what triggered the work notebook's fix cell (cell 30), which made ExtraTrees *worse*
  on test (0.6292 → 0.6067) and was correctly not kept (Phase 3 C-13).
- CV–test gaps: LogReg +0.0820 (test above CV), XGBoost +0.0203, SVM +0.0161, RF +0.0211,
  ET +0.0267. Every model scores higher on test than on CV — on n=89 that is small-test
  noise plus selection (see §5.5), not evidence of anything structural.
- The SVM's CV std (0.0703, population) is the largest by far — one fold scores 0.5324.
  Its CV estimate is the least stable of the five.
- Val accuracies (0.6404–0.6854) sit between CV and test for every model, and val was never
  used for any decision in either notebook (see §8, check 5).

### 1.2 Corrected features (true hue statistics) — all five models refit

The corrected notebook trains LogReg only. The other four rows below are **this phase's own
measurements** (audit-computed, same protocol, corrected feature table) — they are not project
output and must be labelled as such until Phase 12 folds them into the final notebook.

| Model | Train acc | CV mean ± std (pop.) | CV folds | Val acc | Test acc | Test macro-F1 | Test weighted-F1 | Correct (n=89) |
|---|---|---|---|---|---|---|---|---|
| **LogisticRegression — kept** | 0.8096 | **0.6772 ± 0.0440** | 0.6187, 0.6884, 0.7246 | 0.6629 | **0.7191** | **0.7138** | 0.7146 | 64 |
| SVM RBF (C=10, balanced) | 0.9663 | 0.6122 ± 0.0577 | 0.5324, 0.6377, 0.6667 | 0.6517 | 0.7079 | 0.6978 | 0.6985 | 63 |
| RandomForest | 1.0000 | 0.6241 ± 0.0250 | 0.6043, 0.6087, 0.6594 | 0.6067 | 0.6629 | 0.6524 | 0.6529 | 59 |
| XGBoost | 1.0000 | 0.6338 ± 0.0168 | 0.6115, 0.6377, 0.6522 | 0.6742 | 0.6629 | 0.6533 | 0.6552 | 59 |
| ExtraTrees | 1.0000 | 0.6170 ± 0.0345 | 0.5683, 0.6377, 0.6449 | 0.6629 | 0.6517 | 0.6389 | 0.6401 | 58 |

Notes:
- The corrected LogReg row reproduces the corrected notebook exactly (deltas 0.0000:
  0.8096 / 0.6772 / 0.0440 / 0.7191 / 0.7138).
- **Ranking changes under the hue fix, and it is noise:** original test order LogReg >
  XGB > SVM = RF > ET becomes LogReg > SVM > RF = XGB > ET. The SVM jumps **+6.75 test
  points** (0.6404 → 0.7079, 57 → 63 correct) while its CV *falls* 1.21 points (0.6243 →
  0.6122) and its val falls (0.6629 → 0.6517). A test jump with no CV or val support on n=89
  is the classic winner's-curse signature (§5.5), not evidence that the hue fix "helps the
  SVM". The other models move +1.1 to +2.3 test points (RF +2.25, XGB +1.12, ET +2.25) with
  CV moves of −0.5 to +1.5 points — all inside noise.
- CV ranking on corrected features (LogReg 0.6772 > XGB 0.6338 > RF 0.6241 > ET 0.6170 >
  SVM 0.6122) does **not** match the corrected test ranking (SVM 2nd on test, last on CV).
  Selection by CV would still crown LogReg; selection by test crowns LogReg too, but the
  SVM's test position is not CV-supported.
- Per-fold CV scores are printed here for the first time: the notebooks print only mean ±
  std (Phase 4 open item 8). The folds are wide — e.g. corrected LogReg spans 0.6187–0.7246
  (10.6 points) and the SVM's worst fold is 0.5324 on both feature tables.

### 1.3 Baselines

| Baseline | Full-data test (n=827) | Subset test (n=89) |
|---|---|---|
| Majority class | **0.2515** (HEALTHY 208/827) | **0.1685** (15/89 — four classes tie at 15; INSECT 14) |
| Chance (1/6) | 0.1667 | 0.1667 |
| Train majority (reference) | HEALTHY 29.37% | DIEBACK 70/415 = 0.1687 |

The subset is balanced 100/class by construction, so its majority baseline (0.1685) is far
below the full-data baseline (0.2515) — a further reason subset and full-data accuracies are
not comparable even in "points above baseline". LogReg beats the subset majority baseline by
55–56 points and the full-data LogReg beats its own baseline by 51 points; the comparison is
still not like-with-like.

### 1.4 Full-data per-class table (stored outputs only — NOT re-verified)

From the github notebook's cell-26 stored output (Kaggle full-data run; Phase 3 §5 checked
it for internal consistency only). Included so the final paper has the numbers in one place;
do not cite as verified.

| Class | Precision | Recall | F1 | Support (n=827) |
|---|---|---|---|---|
| ANTHRECNOSE | 0.7130 | 0.6777 | 0.6949 | 121 |
| DIEBACK | 0.9732 | 0.9932 | 0.9831 | 146 |
| GALL MILDGE DAMAGE | 0.6182 | 0.7312 | 0.6700 | 93 |
| HEALTHY | 0.8447 | 0.8894 | 0.8665 | 208 |
| INSECT DAMAGE WEBBER | 0.6619 | 0.6216 | 0.6411 | 148 |
| LEAF BLIGHT | 0.6421 | 0.5495 | 0.5922 | 111 |
| **Macro avg** | 0.7422 | 0.7438 | **0.7413** | 827 |

LEAF BLIGHT recall 0.5495 is the full-data weak spot; DIEBACK (0.9932) the strong spot. The
subset shows the same structure more extremely (LEAF BLIGHT recall 0.3333, DIEBACK 1.0000 —
§3), but on n=15 per class one image is 6.7 points of recall, so the subset per-class numbers
are indicative only.

## 2. Leakage analysis — what can and cannot be quantified on the sample

### 2.1 Exact duplicates: verified absent from the clean set

Brute-force MD5 over the 593 clean rows: **0 duplicate groups** (as expected — dedup already
removed them; Phase 2 verified the 7 sample sets pre-dedup). The sample's exact-duplicate
audit is closed. The full-data claim (934 MD5 sets / 1,133 removed / 26 cross-class sets)
remains unverified (Phase 2 P2-1) and nothing here touches it.

### 2.2 Near-duplicates (pHash / dHash / aHash) on the 593 clean sample rows

First perceptual-hash audit ever run on this project (Phase 4 open item 1, sample-scale).
Hashes computed from the image files on disk; pairs counted across splits only.

| Hash | Threshold | Cross-split pairs | Train–test pairs | Test images with a train partner | Same-label / cross-label (train–test) |
|---|---|---|---|---|---|
| pHash | ≤ 0 | 0 | 0 | 0 | — |
| pHash | ≤ 2 | 2 | 0 | 0 | — |
| pHash | ≤ 4 | 3 | **0** | 0 | — |
| pHash | ≤ 8 | 5 | 1 | 1 | 0 same / 1 cross |
| dHash | ≤ 0 | 2 | 0 | 0 | — |
| dHash | ≤ 2 | 3 | 0 | 0 | — |
| dHash | ≤ 4 | 7 | 1 | 1 | 0 same / 1 cross (DIE0499.JPG vs INS0148.JPG) |
| dHash | ≤ 8 | 102 | 39 | 16 | 14 same / 25 cross |
| aHash | ≤ 0 | 1 | 0 | 0 | — |
| aHash | ≤ 2 | 23 | 11 | 10 | 4 same / 7 cross |
| aHash | ≤ 4 | 173 | 81 | 32 | 23 same / 58 cross |
| aHash | ≤ 8 | 2,028 | 940 | 81 | (not tabulated — threshold meaningless) |

Reading:
- **pHash and dHash at the strict thresholds (≤4) find essentially no near-duplicate
  leakage in the sample: 0 train–test pairs at pHash ≤ 4, 1 cross-label pair at dHash ≤ 4.**
  The single pHash ≤ 8 train–test pair is cross-label (ANT0674.JPG vs HEA1190.jpg) — two
  different diseases, not a copy. There is no Hamming-0 train–test pair under any hash.
- **aHash is too coarse for this data to be evidence of anything.** At ≤ 4 it flags 32 of 89
  test images, but 58 of its 81 train–test pairs are cross-label — aHash is matching
  generic similar-looking leaves (same brightness/green mass), not near-copies. At ≤ 8 it
  flags 81/89 test images, which is absurd on its face. aHash counts must not be quoted as
  a leakage rate.
- **The aHash-flagged subset scores WORSE, not better** (corrected LogReg: flagged 29 test
  images at aHash ≤ 4, accuracy 0.5862 vs 0.7833 unflagged). That is the opposite of the
  leakage signature Project 61 measured (flagged 0.9583 vs unflagged 0.8330). On this sample
  there is **no measured leakage inflation at all** — the flagged images are harder images,
  not leaked copies. The dHash ≤ 4 flagged set is a single image (correct), n=1, meaningless.
- **Two Hamming-0 cross-split pairs deserve a record, not a verdict:**
  - `INS0966.JPG` (train, INSECT DAMAGE WEBBER) vs `LEA0276.jpg` (val, LEAF BLIGHT) share
    **both aHash = 0 and dHash = 0** yet carry different labels. Their MD5s differ (both
    survived dedup), so they are not byte-identical — but two different perceptual hashes
    colliding exactly across a label boundary is a concrete label-noise / near-duplicate
    candidate for Phase 12 manual review. It is a train–val pair, so it does not inflate the
    test score; it does put a question mark on one val image.
  - `GAL0013.jpeg` (val, GALL) vs `GAL0051.jpg` (train, GALL) share dHash = 0, same label —
    a plausible same-leaf pair across the train/val boundary (again, no test impact).
- **Limits, stated plainly:** this audit sees only the 593 sampled images. A near-duplicate
  partner outside the sample is invisible, so these counts are a **lower bound** that does
  not generalise to the full data. The sample draws ~9% of each class, so most true
  near-duplicate pairs (if they exist in the full 5,507) are not both sampled. The full-data
  near-duplicate audit + grouped-split re-run (Phase 4 open item 1) is still blocked on
  full-dataset access, and this section must not be read as having done it. The random
  stratified split still cannot be shown leaf-disjoint (no leaf/orchard IDs exist), so
  "leakage-free" remains an unclaimable word for the full-data run (Phase 4 banned-claim #5).

## 3. Per-class performance — subset (audit-computed for all models; corrected features)

Test n=89 (15 per class, INSECT 14). One image = 6.7 points of per-class recall (7.1 for
INSECT) — no strong per-class claim is supportable on the subset.

### 3.1 Corrected features (LogReg row = corrected notebook; other rows audit-computed)

| Model | ANTH F1 | DIEBACK F1 | GALL F1 | HEALTHY F1 | INSECT F1 | LEAF BLIGHT F1 |
|---|---|---|---|---|---|---|
| LogReg | 0.7333 (R 0.7333) | 1.0000 (R 1.0000) | 0.6857 (R 0.8000) | 0.8667 (R 0.8667) | 0.6400 (R 0.5714) | **0.3571 (R 0.3333)** |
| SVM | 0.6471 (R 0.7333) | 1.0000 (R 1.0000) | 0.6667 (R 0.6667) | 0.8485 (R 0.9333) | 0.6400 (R 0.5714) | 0.3846 (R 0.3333) |
| RandomForest | 0.7500 (R 0.8000) | 1.0000 (R 1.0000) | 0.6250 (R 0.6667) | 0.7879 (R 0.8667) | 0.6087 (R 0.5000) | **0.1429 (R 0.1333)** |
| XGBoost | 0.7097 (R 0.7333) | 0.9655 (R 0.9333) | 0.6471 (R 0.7333) | 0.9032 (R 0.9333) | 0.4800 (R 0.4286) | **0.2143 (R 0.2000)** |
| ExtraTrees | 0.8276 (R 0.8000) | 0.9333 (R 0.9333) | 0.5625 (R 0.6000) | 0.8235 (R 0.9333) | 0.5385 (R 0.5000) | **0.1481 (R 0.1333)** |

### 3.2 Original features (for the hue-fix comparison)

LogReg: ANTH 0.7586, DIEBACK 1.0000, GALL 0.7429, HEALTHY 0.8387, INSECT 0.6400, LEAF
BLIGHT 0.3571. The hue fix moves per-class F1 by −0.0253 (ANTH), −0.0572 (GALL), +0.0280
(HEALTHY); INSECT and LEAF BLIGHT are unchanged (0.6400 / 0.3571) and DIEBACK stays 1.0000.
Every model agrees on the structure: DIEBACK is trivially separable (F1 0.93–1.00), LEAF
BLIGHT is the hard class (F1 0.14–0.38; recall 0.13–0.33, i.e. 2–5 of 15 correct), INSECT
second-hardest. The tree models are markedly worse than LogReg/SVM on LEAF BLIGHT
(RF/ET recall 0.1333 = 2/15). The full-data stored report shows the same ordering with a
less extreme LEAF BLIGHT recall (0.5495, n=111) — the subset's 0.3333 is a small-n view of
the same difficulty, not a contradiction.

## 4. Is classical ML justified here? Ablations (audit-computed, LogReg, corrected features)

No ablation exists in either notebook or in REPORT.md (Phase 4 verdict D: Weak). The numbers
below are this phase's own measurement (LogReg, same protocol as the notebooks: train-fit
scaler, 3-fold CV seed 42). They are audit evidence, not project output, and must be folded
into the final notebook/report in Phase 12 if the paper claims anything about feature value.

Feature groups (50 total): colour moments 18 (RGB/HSV/LAB mean+std); colour-derived 5
(gr_ratio, br_ratio, exg, lum_mean/std); colour histograms 12 (hist_0–11, per-channel 4-bin);
texture 12 (lbp_0–9 + edge_mean/edge_frac); shape/green-mask 3 (green_frac, largest_frac,
n_components).

| Feature set | n | CV mean ± std | Val | Test acc | Test macro-F1 | Δ test vs full |
|---|---|---|---|---|---|---|
| **Full (50)** | 50 | 0.6772 ± 0.0440 | 0.6629 | **0.7191** | **0.7138** | — |
| Colour only (35) | 35 | 0.6508 ± 0.0545 | 0.6404 | 0.6404 | 0.6312 | −0.0787 |
| Colour moments only (18) | 18 | 0.6436 ± 0.0584 | 0.6292 | 0.6067 | 0.6027 | −0.1124 |
| Texture only (12) | 12 | 0.4289 ± 0.0215 | 0.4382 | 0.4607 | 0.4271 | −0.2584 |
| LBP only (10) | 10 | 0.3590 ± 0.0030 | 0.4157 | 0.3820 | 0.3589 | −0.3371 |
| Shape only (3) | 3 | 0.3976 ± 0.0318 | 0.4382 | 0.3933 | 0.3755 | −0.3258 |
| No hue (drop h_mean/h_std) | 48 | 0.6555 ± 0.0286 | 0.6966 | 0.7079 | 0.6997 | −0.0112 |
| No LBP (drop lbp_0–9) | 40 | 0.6676 ± 0.0475 | 0.6966 | 0.6966 | 0.6836 | −0.0225 |
| No colour hist (drop hist_0–11) | 38 | 0.6531 ± 0.0461 | 0.6404 | **0.7416** | **0.7358** | **+0.0225** |
| No texture (drop LBP+edge) | 38 | 0.6483 ± 0.0439 | 0.6517 | 0.6517 | 0.6442 | −0.0674 |
| No edge (drop edge_mean/frac) | 48 | 0.6411 ± 0.0367 | 0.6404 | 0.6966 | 0.6903 | −0.0225 |

Reading (corrected features, subset — all deltas are 1–3 test images, i.e. noise-scale, and
must be read as ordering evidence, not as established effects):
- **Colour carries the signal:** colour-only reaches 0.6404 test / 0.6312 macro-F1 — 89% of
  the full test accuracy. Colour moments alone (18 features) reach 0.6067.
- **Texture adds real value on top of colour:** dropping all texture costs 6.7 test points
  and 2.9 CV points (0.7191 → 0.6517; CV 0.6772 → 0.6483). Texture alone is weak (0.4607 /
  0.4271) — the two groups are complementary, neither sufficient alone. LBP alone is weak
  (0.3820) and edge alone was not run separately; dropping edge alone costs 2.25 test points
  and 3.6 CV points.
- **Hue is real but small:** dropping the two corrected hue features costs 1.1 test points
  and 2.2 CV points (0.7191 → 0.7079; CV 0.6772 → 0.6555). This is the direct measurement
  of what the C-01 fix bought — consistent with Phase 3's per-class hue means (0.329–0.365,
  weak separation) and with neither hue feature entering the top-15 importances.
- **Colour histograms may hurt on test — do not act on this yet:** dropping hist_0–11
  *raises* test accuracy to 0.7416 (+2.25 points, +2 images) and macro-F1 to 0.7358, while
  CV *falls* to 0.6531. Test and CV disagree in direction, which is exactly what n=89
  noise looks like. No feature should be dropped on this evidence; a repeated-seed ablation
  (Phase 10/12) is the missing measurement.
- **Classical ML is justified as a baseline, not as a solution:** the full 50-feature LogReg
  beats every single-group model by 8–34 test points, the feature groups behave
  sensibly (colour > texture > shape), and the pipeline is CPU-only and reproducible. But
  the ceiling is visible in the same table: the best handcrafted combination reaches 0.72 on
  the subset (0.77 full-data, unverified), LEAF BLIGHT recall stays at 0.33, and the
  literature's closest classical analogue (colour+LBP → cubic SVM, 95.5%, different dataset
  — Phase 4 source 19) had a segmentation step this project lacks. The honest framing is
  "classical baseline", exactly as Phase 4 verdict E states.
- Caveat: this ablation varies only LogReg. Whether the same ordering holds for the SVM
  (whose test score moved most under the hue fix) was not tested. A per-model ablation is a
  Phase 10/12 item, not done here.

## 5. Statistical rigour

### 5.1 Confidence intervals

| Model / split | Test acc | Wilson 95% CI (accuracy) | Test macro-F1 | Bootstrap 95% CI (macro-F1, 2,000 resamples) |
|---|---|---|---|---|
| LogReg, original features (n=89) | 0.7303 (65/89) | **[0.6300, 0.8116]** | 0.7229 | **[0.6302, 0.8015]** |
| LogReg, **corrected** (n=89) | 0.7191 (64/89) | **[0.6182, 0.8019]** | 0.7138 | **[0.6205, 0.7936]** |
| XGBoost, original | 0.6517 (58/89) | [0.5483, 0.7425] | 0.6472 | [0.5559, 0.7297] |
| XGBoost, corrected | 0.6629 (59/89) | [0.5598, 0.7526] | 0.6533 | [0.5651, 0.7295] |
| SVM, original | 0.6404 (57/89) | [0.5369, 0.7324] | 0.6263 | [0.5376, 0.7103] |
| SVM, corrected | 0.7079 (63/89) | [0.6064, 0.7922] | 0.6978 | [0.6013, 0.7796] |
| RandomForest, original | 0.6404 (57/89) | [0.5369, 0.7324] | 0.6247 | [0.5318, 0.7019] |
| RandomForest, corrected | 0.6629 (59/89) | [0.5598, 0.7526] | 0.6524 | [0.5629, 0.7215] |
| ExtraTrees, original | 0.6292 (56/89) | [0.5255, 0.7223] | 0.6179 | [0.5206, 0.6980] |
| ExtraTrees, corrected | 0.6517 (58/89) | [0.5483, 0.7425] | 0.6389 | [0.5503, 0.7112] |
| LogReg, **full-data published counts (n=827)** | 0.7654 (633/827) | **[0.7354, 0.7930]** | 0.7413 | *no CI possible (no predictions on disk)* |

- The full-data Wilson CI [0.735, 0.793] is **arithmetic on the published counts
  (633/827 = 0.76542)**, labelled as such — it assumes the published count is correct, which
  is precisely what is unverified. It is shown so the final paper can quote an interval for
  the headline *if* the headline is ever verified, not as a verification.
- Every subset Wilson interval is ~18 points wide and every pair of models' intervals
  overlaps heavily. On n=89, the entire 5-model ranking lives inside sampling noise — the
  CIs say so directly.
- Bootstrap means are within 0.002 of the point estimates in every row (no resampling bias).
- The corrected LogReg macro-F1 CI [0.621, 0.794] and the original [0.630, 0.802] overlap
  almost completely: the hue fix's −0.91-point macro-F1 move is not statistically decisive
  on its own — and neither is any other move in §1.2.

### 5.2 McNemar — kept model vs each other model (subset test, n=89, paired)

Original features:

| Comparison (LogReg vs …) | LogReg-only right | Other-only right | χ² (continuity-corrected) | p | Exact binomial p | Significant? |
|---|---|---|---|---|---|---|
| XGBoost (next-best) | 12 | 5 | 2.12 | 0.1456 | 0.1435 | **No** |
| SVM | 10 | 2 | 4.08 | 0.0433 | 0.0386 | Nominal only |
| RandomForest | 11 | 3 | 3.50 | 0.0614 | 0.0574 | No |
| ExtraTrees | 14 | 5 | 3.37 | 0.0665 | 0.0636 | No |

Corrected features:

| Comparison (LogReg vs …) | LogReg-only right | Other-only right | χ² (continuity-corrected) | p | Exact binomial p | Significant? |
|---|---|---|---|---|---|---|
| SVM (next-best) | 8 | 7 | 0.00 | 1.0000 | 1.0000 | **No** |
| XGBoost | 11 | 6 | 0.94 | 0.3320 | 0.3323 | No |
| RandomForest | 11 | 6 | 0.94 | 0.3320 | 0.3323 | No |
| ExtraTrees | 12 | 6 | 1.39 | 0.2386 | 0.2379 | No |

- **The LogReg win over the next-best model is NOT statistically significant on either
  feature table** (original vs XGBoost p = 0.15; corrected vs SVM p = 1.00 — one image
  separates them, 64 vs 63 correct). After Bonferroni correction for the 4 comparisons
  (α = 0.0125), **no** pairwise difference is significant on either table; the nominal
  p = 0.043 vs the original-feature SVM does not survive correction. "LogReg wins" is a
  point-estimate ranking, not an established superiority. The paper must not claim LogReg
  "beats" any other model.
- The corrected-feature SVM result (p = 1.00) is the sharpest statement of §1.2's ranking
  change: the SVM's +6.75-point test jump brings it to a dead heat with LogReg, and the
  McNemar table shows the two models disagree on only 15 of 89 test images.

### 5.3 Seed stability — the largest unquantified uncertainty in the project

No repeated-seed run exists anywhere in the project. This phase ran LogReg (corrected
features, same 70/15/15 protocol) at five split seeds:

| Seed | CV mean | CV folds | Test acc | Test macro-F1 |
|---|---|---|---|---|
| 0 | 0.6338 | 0.6115, 0.6304, 0.6594 | 0.7303 | 0.7294 |
| 1 | 0.6484 | 0.5683, 0.6739, 0.7029 | 0.7079 | 0.7009 |
| 2 | 0.6867 | 0.6978, 0.6739, 0.6884 | 0.6067 | 0.6007 |
| 42 (project seed) | 0.6530* | 0.6691, 0.6087, 0.6812* | 0.7191 | 0.7138 |
| 123 | 0.6482 | 0.6475, 0.6449, 0.6522 | 0.6404 | 0.6317 |
| **Mean ± SD** | **0.6540** | — | **0.6809 ± 0.0543** | **0.6753** |

- Test accuracy across five seeds: **range 0.6067–0.7303 (12.4 points), SD 0.0543**. CV
  means are far steadier (0.6338–0.6867, range 5.3 points). The test set (n=89) is the
  unstable quantity, not the model.
- **This dwarfs everything else in the audit:** the hue-fix test move (−1.1 points), the
  LogReg–XGB test gap (7.9 points original, 5.6 corrected), the whole 5-model test spread
  (10.1 points original, 6.7 corrected) all fit inside one seed redraw. Any claim that
  rests on a single seed-42 test number — including the ranking — is a claim about one draw.
- \*Mechanical note, recorded so Phase 10 does not mistake it for a discrepancy: the seed-42
  row's CV (0.6530) differs from the main refit's CV (0.6772) although the test accuracy is
  identical (0.7191), because `train_test_split` returns row indices in shuffled order and
  StratifiedKFold fold assignment depends on row order. The test set is the same 89 images;
  the CV folds are a different partition of the same 415 train images. The seed table's CV
  values are mutually comparable within that table; only its test accuracies are comparable
  with the main refit. A Phase 12 repeated-seed run must fix the row order (or the fold
  splitter) before comparing CVs across seeds.
- The full-data run is a single seed-42 draw on n=827, so its split-draw variance is
  smaller — but it is still unmeasured (one seed, no repeats), and the subset's 5.4-point
  test SD is a warning about what a single draw can hide, not an estimate of the
  full-data SD.

### 5.4 Overfit / underfit verdict

| Model (original features) | Train | CV | Test | Train–test gap | Verdict |
|---|---|---|---|---|---|
| LogisticRegression (kept) | 0.8072 | 0.6483 | 0.7303 | 0.0769 | Underfit / capacity-limited (CV < 0.80 by the notebook's own check); mild gap above the 0.05 flag |
| LogisticRegression (corrected) | 0.8096 | 0.6772 | 0.7191 | 0.0905 | Same verdict; gap widens slightly, still "MILD GAP ABOVE 0.05" |
| XGBoost | 1.0000 | 0.6314 | 0.6517 | 0.3483 | Overfit (perfect train memorisation) |
| SVM (original) | 0.9542 | 0.6243 | 0.6404 | 0.3138 | Overfit-leaning (near-perfect train, weakest CV) |
| SVM (corrected) | 0.9663 | 0.6122 | 0.7079 | 0.2584 | Same, with a test score its CV does not support |
| RandomForest | 1.0000 | 0.6193 | 0.6404 | 0.3596 | Overfit (perfect train memorisation, largest gap) |
| ExtraTrees | 1.0000 | 0.6025 | 0.6292 | 0.3708 | Overfit (perfect train memorisation, largest gap; fix cell made it worse) |

- Learning curve (LogReg, stored, Phase 3 §4): train 0.9939 → 0.82, CV 0.3132 → 0.6435
  (original); corrected train 0.9939 → 0.8237, CV 0.3132 → 0.6724. The CV curve is still
  rising at full training size — consistent with a capacity/data ceiling, not with a model
  that has stopped learning. The notebook's own underfit verdict (CV < 0.80) stands on both
  feature tables and on the full-data run (CV 0.7566 < 0.80).
- The full-data LogReg gap is 0.0107 (train 0.7761, test 0.7654 — "NOT OVERFIT" in the
  notebook). The subset gap (0.0769 / 0.0905) is a small-sample phenomenon, not a
  contradiction: on n=89, one image is 1.1 points of gap.

### 5.5 Test-used-for-selection assessment — FAIL (see check 1, §8)

- Work notebook **cell 28**: `res.sort_values("test_acc")`, `best_name = res.loc[0, "model"]`
  — the model is selected by held-out test accuracy, in code, explicitly ("best model:
  LogisticRegression … test accuracy: 0.7303").
- Work notebook **cell 30**: the regularisation fix is triggered by the **largest
  train–test gap** (ExtraTrees 0.3708 ≥ 0.05), i.e. the test set decides whether a second
  model is trained and with which hyperparameters.
- Both notebooks' **quality gate** (test ≥ 0.90) is evaluated on the test set (final
  notebook cell 29; work notebook cell 34 equivalent).
- The final 31-cell notebook's own "selection" (cell 24, `res.loc[0]`) is trivial — RESULTS
  holds one row — but it **inherits** the work notebook's test-selected winner: the
  `make_final.py` chain keeps LogReg because the work notebook ranked it first on test.
  There is **no untouched holdout anywhere in the project** for the selected model.
- **Mitigating fact, measured here:** selection by CV would pick the same winner on the
  original features — CV ranking (LogReg 0.6483 > XGB 0.6314 > SVM 0.6243 > RF 0.6193 > ET
  0.6025) matches the test ranking exactly. The test-selection flaw therefore did not change
  *which* model was kept on the original features; it inflates *how good the kept model
  looks* on test. The winner's test–CV gap is +8.20 points (original) / +4.19 (corrected) —
  an upper bound on the combined selection-plus-noise optimism, not a pure selection-bias
  estimate (the two cannot be separated on one split).
- **The mitigation fails on the corrected features:** CV ranking there puts the SVM last
  (0.6122) while test ranking puts it second (0.7079). Had selection been re-run on the
  corrected features by test, LogReg would still win — but the SVM's test position shows
  what test-selection rewards: the model whose test draw was luckiest, not the model whose
  CV is best. The honest correction (Phase 12) is selection on the val split or nested CV,
  with the test set touched once, at the end.
- Note the asymmetry with the val split: a 89-image val set exists in both notebooks and
  was **never used for any decision** (no val accuracy is even printed by either notebook;
  val accuracies in §1 are this phase's). The project paid for a val split and never spent
  it — the cheapest fix available in Phase 12 is to select on val.

## 6. Calibration (audit-computed — no calibration exists in the project)

No calibration is reported anywhere in either notebook or in REPORT.md: no predicted
probabilities are saved, no log-loss, Brier score, ECE, or reliability diagram exists. The
numbers below are computed post-hoc from refit probabilities on the subset test set (n=89)
and are labelled audit-computed, not project output. SVM has no probabilities
(`probability=False`) — no calibration is computable for it without refitting with
`probability=True`.

| Model | Log-loss (orig / corr) | Brier, multiclass (orig / corr) | ECE-10 (orig / corr) | Mean max-prob (orig / corr) |
|---|---|---|---|---|
| LogReg | 0.8059 / 0.8139 | 0.3973 / 0.3897 | 0.0945 / **0.0651** | 0.6932 / 0.7115 |
| XGBoost | 0.8940 / 0.8580 | 0.4540 / 0.4348 | 0.1526 / 0.1589 | 0.7895 / 0.7817 |
| RandomForest | 0.9348 / 0.9439 | 0.4652 / 0.4641 | 0.1349 / 0.1739 | 0.5512 / 0.5509 |
| ExtraTrees | 0.9787 / 0.9820 | 0.4852 / 0.4819 | 0.1265 / 0.1313 | 0.5361 / 0.5411 |
| SVM | — (no probabilities) | — | — | — |

- Reference points: chance log-loss ln 6 = 1.791; every probability model beats chance
  comfortably. LogReg is the best-calibrated model on both tables (lowest log-loss, Brier,
  and ECE) — the hue fix improves its ECE (0.0945 → 0.0651) while log-loss is flat.
- XGBoost is the worst-calibrated relative to its accuracy: mean max-probability 0.79 with
  ECE ~0.16 — overconfident. RF/ET are underconfident (mean max-prob ~0.54–0.55) with ECE
  0.13–0.17. Neither direction is usable without a reliability diagram, which n=89 cannot
  support (10 bins × 89 images ≈ 9 per bin).
- No full-data calibration is computable (no full-data predictions on disk). The final paper
  must not claim calibrated probabilities; nothing in the project supports it.

## 7. Issue list (Phases 5+6)

| # | Severity | Issue | Evidence |
|---|---|---|---|
| P56-1 | **Major** | **Test set used for model selection.** Work notebook cell 28 selects by test accuracy; cell 30 triggers the regularisation fix from the train–test gap; the quality gate is evaluated on test; the final notebook inherits the test-selected winner. No untouched holdout exists. Mitigated only in that CV ranking picks the same winner on the original features (§5.5). | Work notebook cells 28/30/34 source + stored outputs; final notebook cell 24/29 |
| P56-2 | **Major** | **LogReg's win over every other model is not statistically significant.** McNemar vs next-best: p = 0.146 (original, XGB) and p = 1.00 (corrected, SVM); after Bonferroni (α = 0.0125, 4 comparisons) no pairwise difference is significant on either table. "Best model" is a point-estimate ranking. | §5.2 |
| P56-3 | **Major** | **Split-draw variance dwarfs every gap in the table.** Five-seed LogReg test SD 0.0543, range 12.4 points (0.6067–0.7303); the hue-fix move (−1.1 pts), the LogReg–XGB gap (7.9 pts) and the whole 5-model spread all fit inside one seed redraw. Single-seed test numbers cannot support a ranking. | §5.3 |
| P56-4 | **Major** | **Full-data 5-model comparison missing, and the only full-data score is unverified.** Only LogReg has full-data scores (0.7654, n=827 — Kaggle stored outputs, data not on disk). XGBoost/SVM/RF/ET have subset scores only; their full-data ranking is unknown, and the headline itself is internally consistent only, not re-verified. | Phase 2 §0; Phase 3 §5; §1 |
| P56-5 | **Major** | **No deep-learning comparator on these splits.** No EfficientNetB0 / ConvNeXt / small CNN run exists on the project's clean split (subset or full). The classical-vs-deep gap on identical footing is unknown, and "0.7654 is a data ceiling vs a model-family ceiling" (REPORT §8) stays unanswered. Phase 4's single most important missing experiment. | Phase 4 §7.2; REPORT §10 item 6 |
| P56-6 | **Minor** | Pre-CV scaler fit (C-05) — quantified negligible in this phase: in-fold-scaler CV vs pre-scaled CV: LogReg 0.6507 vs 0.6483 (orig), 0.6724 vs 0.6772 (corr); SVM 0.6171 vs 0.6243 (orig), 0.6194 vs 0.6122 (corr). All deltas < 0.75 points. Real but immaterial. | §1 refits; C-05 follow-up computation |
| P56-7 | **Minor** | CV "±" is the population std (NumPy ddof=0): e.g. corrected LogReg ±0.0440 vs sample std 0.0538; original LogReg ±0.0323 vs 0.0396. Understates fold spread by ~20–25% relative. Per-fold scores were never printed by either notebook (measured here, §1). | §1.1/§1.2 |
| P56-8 | **Minor** | No calibration in the project (no log-loss/Brier/ECE/reliability diagram; SVM has no probabilities at all). Audit-computed calibration (§6) now exists but is not project output; needs folding into the final notebook/report in Phase 12. | §6; grep over notebooks + REPORT (no matches) |
| P56-9 | **Minor** | Per-class reports exist only for the kept model in the project; the other four models have no per-class table in the work notebook. The comparison is accuracy/macro-F1 only in project output (per-class for all five measured here, §3). | §3; work notebook cell 31 |
| P56-10 | **Minor** | Val split (n=89) exists but is never used for any decision — no val accuracy is printed by either notebook, and selection is done on test instead. The cheapest Phase 12 fix is to select on val. | §5.5; §1 val columns (this phase) |
| P56-11 | **Minor** | Lighting gap persists and grows under corrected features (LogReg 0.1333 → 0.2000, Phase 3) and is present for every model (corrected bright–dark gaps: SVM 0.2000, RF 0.1666, XGB 0.2667, ET 0.1666; original: 0.1333–0.2334). Terciles are re-cut on the test set only (C-09), so the comparison with REPORT §6's full-data terciles is approximate. No brightness normalisation was tried. | §1 lighting (this phase); C-09 |
| P56-12 | **Minor** | No repeated-seed stability in the project (single seed 42 for split, CV, and all models). Audit ran 5 seeds for LogReg only (§5.3); no other model has a repeated-seed measurement. | §5.3 |
| P56-13 | **Info** | Demo (2/3 subset, 0/3 full-data) is a 3-sample anecdote, not evidence; correctly not headlined. | Stored outputs |
| P56-14 | **Info** | No-colour-hist ablation raises subset test accuracy (+2.25 pts) while lowering CV — test/CV disagree in direction. Noise-level signal (2 images); no feature should be dropped on this evidence. | §4 |
| P56-15 | **Info** | Hash-identical cross-label pair INS0966.JPG (train, INSECT) vs LEA0276.jpg (val, LEAF BLIGHT) shares aHash = 0 and dHash = 0 with different labels — a label-noise / near-duplicate candidate for Phase 12 manual review. No test impact (train–val pair). | §2.2 |
| P56-16 | **Info** | Corrected-feature SVM test jump (+6.75 pts) has no CV or val support (CV −1.21 pts, val −1.12 pts) — a winner's-curse illustration, not a hue-fix benefit. | §1.2; §5.5 |

**Counts: Critical 0, Major 5 (P56-1–P56-5), Minor 7 (P56-6–P56-12), Info 4 (P56-13–P56-16).**

## 8. Eight-check tally (same checks as Project 61 Phases 5+6, computed honestly for 62)

| # | Check | Verdict | Evidence |
|---|---|---|---|
| 1 | Test never used for tuning | **FAIL** | Selection by test accuracy (work cell 28), fix triggered by train–test gap (cell 30), quality gate on test. The test set is a *selection* set, not an untouched holdout; headline test numbers carry an optimistic selection bias of unquantified size (bounded by the small spread between the top models, and by the +8.2/+4.2-point winner test–CV gaps in §5.5). The honest correction is selection on val or nested CV in Phase 12 — or, at minimum, leading with the CV numbers and labelling the test numbers selection-influenced. |
| 2 | Feature selection uses no test info | **PASS** | No feature selection was performed: all 50 features are used, for all models. This phase's ablation (§4) was computed *after* the fact and does not feed back into any reported model. Nothing to leak. |
| 3 | Scaling / imputation fit on train only | **PASS, with a minor caveat** | Scaler `StandardScaler().fit(X_train)` — train only, verified by code read and by exact refit. Imputation: none needed (0 NaN in `features.csv`, verified Phase 2 and in this pass). Caveat (minor, P56-6): CV runs on the pre-scaled training matrix, so scaler statistics include the validation folds. Quantified in this phase by re-running CV with the scaler inside each fold: deltas −0.0072 to +0.0072, negligible. Trees use raw features (no scaler), so C-05 touches only LogReg/SVM. |
| 4 | CV correctly implemented | **PASS, with a reporting note** | 3-fold StratifiedKFold (shuffle, seed 42) on train only; folds reproduce exactly in the independent refit (original LogReg [0.6043, 0.6594, 0.6812]; corrected [0.6187, 0.6884, 0.7246]). Two notes: (a) the reported "±" is the **population** std — sample std is larger (P56-7); (b) per-fold scores were never printed by either notebook (measured here, §1). Test sits above CV for every model on both tables — small-test noise plus selection (§5.5), not a CV error. |
| 5 | Validation independent where required | **PARTIAL** | CV itself is independent of the test set (train only) — that part is clean. But because model selection consumed the test set (check 1), there is no independent validation of the *selected* model anywhere in the project. The val split exists and is untouched by selection, but it was never used for any decision (P56-10). Same root cause as check 1, counted once (P56-1). |
| 6 | Duplicates cannot leak between splits | **PARTIAL — sample measured, full data unmeasured** | Sample: exact MD5 — 0 groups in the clean 593 (verified). Near-duplicates — pHash/dHash at ≤ 4 find 0 same-label train–test pairs; the only hash-identical cross-split pairs are train–val (§2.2); the aHash-flagged subset scores *worse*, so no leakage inflation is measured on the sample. Full data: **unmeasured** — the 934-set MD5 audit, any pHash audit, and the grouped-split re-run all require the 6,640 images, which are not on disk; the split is random, not grouped, and no leaf IDs exist. The check therefore passes at sample scale and is ungraded at full-data scale; "leakage-free" must not be claimed for the full-data run. |
| 7 | Results come from actual predictions | **PASS** | Independent refits from cached features reproduce every reported number exactly: all five original-feature rows (deltas 0.0000, §1.1), the corrected LogReg row (deltas 0.0000, §1.2), and the learning-curve endpoints (Phase 3). Nothing is a typed-in number in the *results*. No provenance break of the Project 61 P56-2 kind: CSV, work notebook, and refit agree. |
| 8 | Reported performance reproducible | **PASS for the subset run; qualified for the published run** | Subset run: bit-exact on refit (see check 7), both feature tables. Published full-data run (0.7654 / 0.7566 ± 0.0094): differs from the subset run by construction (different data) and is **not re-verified** — it is internally consistent only (Phase 3 §5). Qualifications: (a) the four non-kept rows are subset-run values, now independently reproduced (§1.1); (b) the corrected-feature rows for the four non-kept models are this phase's measurements, not project output (§1.2); (c) the published run's per-class values exist only as stored outputs (§1.4). |

**Check tally: 4 PASS (2, 3, 4, 7 — with minor caveats on 3 and 4), 1 qualified PASS (8), 2 PARTIAL (5, 6), 1 FAIL (1).**

## 9. Which headline numbers the final paper may use

**May use (with the stated qualifications):**
- Full-data, LogReg only: test accuracy **0.7654** (n=827; Wilson 95% CI 0.735–0.793,
  arithmetic on published counts — §5.1), macro-F1 **0.7413**, CV **0.7566 ± 0.0094** —
  **labelled as the published Kaggle run's stored outputs, not re-verified locally**, with the
  majority baseline 0.2515, the underfit verdict (CV < 0.80), the 90% gate not reached, the
  demo 0/3, and the LEAF BLIGHT recall 0.5495 stated alongside. This is the only
  full-data headline the project has.
- Subset, corrected features, LogReg: test accuracy **0.7191** (n=89; Wilson 95% CI
  0.618–0.802), macro-F1 **0.7138** (bootstrap 95% CI 0.621–0.794), CV **0.6772 ± 0.0440**
  (per-fold 0.6187, 0.6884, 0.7246) — **labelled as the 600-image subset run**, never as a
  full-data number, and never compared against 0.7654.
- All five subset model rows (§1.1 original, §1.2 corrected) as a comparison table — now
  independently reproduced; the corrected-feature non-LogReg rows are audit-computed and
  must stay labelled as such until Phase 12 folds them into the final notebook.
- The ablation ordering (§4) and the calibration numbers (§6) as audit evidence, clearly
  attributed as such until folded into the final notebook in Phase 12.
- The hue-fix subset deltas as stated in Phase 3 (test 0.7303 → 0.7191, CV 0.6483 → 0.6772)
  with the explicit note that the full-data effect is unmeasured.
- Licence: CC BY-SA 4.0 (Phase 2 §6, resolved) may be stated with attribution + share-alike.

**Must NOT use:**
- Any subset number (0.7303, 0.7191, 0.6517, …) as a headline or as if it were a full-data
  result; any subset-vs-full-data comparison (including "subset 0.7303 vs full-data 0.7654").
- 0.7654 as a verified score, or with any CI presented as if the underlying count had been
  re-verified (the Wilson interval assumes the published 633/827).
- Any ranking of the five models as an established result — "LogReg has the highest point
  estimate among the five subset models" is the strongest supportable wording (P56-2, P56-3).
- "SVM beats …" / "hue fix helps the SVM" — the SVM's corrected test jump has no CV support
  (P56-16).
- "Leakage-free" / "duplicate-free" for the full-data run (only exact MD5 removed, random
  split, near-duplicates unmeasured at full-data scale — Phase 4 banned-claim #5).
- Any accuracy ≥ 90%, "state-of-the-art", "beats deep learning", or diagnostic/field-ready
  claim (quality gate still BELOW 90% on both scales; Phase 4 banned claims stand).
- The no-colour-hist ablation (+2.25 test points) as a basis for dropping features — test
  and CV disagree in direction (P56-14).
- Calibrated probabilities — no calibration exists in the project (P56-8).

## 10. Open items for later phases

1. Re-run model selection on the val split (or nested CV) so a genuinely untouched holdout
   exists for the selected model (Phase 12; fixes P56-1 / check 1). The val split already
   exists and costs nothing to use.
2. Multi-model comparison on the corrected features inside the final notebook — XGBoost, SVM,
   RF, ET at minimum — so the corrected-feature rows in §1.2 become project output, not
   audit measurements (Phase 12).
3. Repeated-seed runs (3–5 seeds) for all five models, with fixed row order so CVs are
   comparable across seeds, to measure split-draw variance properly (Phase 10/12; fixes
   P56-3, P56-12). Report the seed SD alongside every headline.
4. Full-data 5-model run on the 5,507 clean images on the same splits, if access is ever
   obtained (Phase 12; fixes P56-4) — and the corrected notebook's full-data re-run with it.
5. Deep comparator (EfficientNetB0 / ConvNeXtTiny) on the same splits, subset first then
   full-data (Phase 12; fixes P56-5).
6. Near-duplicate pHash audit + grouped-split re-run on the full data (Phase 4 open item 1;
   blocked on full-dataset access) — and manual review of the INS0966/LEA0276 hash-identical
   cross-label pair (P56-15) on the sample now.
7. Fold the §4 ablation and §6 calibration into the final notebook/report, with a per-model
   ablation and a reliability diagram if the paper claims feature value or calibrated
   probabilities (Phase 12).
8. Report CV "±" as the sample std (or state ddof=0 explicitly) and print per-fold scores in
   the final notebook (Phase 12; fixes P56-7).
9. Resolve the 26 cross-class duplicate sets (Phase 2 §11) before any claim that the split
   is clean; until then the label-noise ceiling stays in the limitations.

---
*Phases 5+6 complete. All refit numbers above are computed from the cached feature tables in
Phase 3's scratch dirs with the Phase 3 environment; stored notebook outputs were used as the
comparison target, never as the source of a claimed number. No original file was modified.
Subset numbers are subset numbers throughout; the full-data headline is internally consistent
only and is not claimed as verified.*
