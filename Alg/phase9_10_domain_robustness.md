# Phases 9+10 — Domain Review & Statistical Robustness — Project 62: Mango Leaf Disease Classification

- **Date:** 8 Dec 2026
- **Worker:** Phases 9+10 worker (parent coordinator 0eb536b7)
- **Scope:** Phase 9 domain-expert review (what the numbers mean for sorting folder-labelled
  mango-leaf field photos into 6 classes, and what they do not mean for disease diagnosis in an
  orchard) and Phase 10 robustness/sensitivity (error analysis, label-noise worst-case bound,
  per-class CIs, calibration, test-selection effect, validation design, open items, verbatim
  overreaching sentences in REPORT.md).
- **Sources read first:** `audit_logs/audit_log_62.md` (Phases 1–6); `working/62/phase2_dataset_audit.md`;
  `working/62/phase3_code_audit.md`; `working/62/phase4_novelty.md`;
  `working/62/phase5_6_model_validation.md` (§§1–10); `kaggle-original/62-mango-leaf-disease/github/REPORT.md`
  (full text); `github/README.md`; `results_summary.csv` (both copies); `working/61/phase9_10_domain_robustness.md`
  (structure pattern).
- **Machine discipline:** all new numbers below come from light refits on Phase 3's cached
  `features_with_split.csv` (`reexec/` original split, `reexec_corr/` corrected split) with
  `~/workspace/venv_nb/bin/python` (scikit-learn 1.9.1, NumPy 2.5.5, XGBoost 3.4.1 — the Phase 3/5+6
  environment). **No notebook was re-executed; no original file was modified.** Analysis script:
  `~/workspace/master-research-audit/working/62/phase9_10_analysis.py`, log
  `phase9_10_analysis.log`, results `phase9_10_results.json`. All 10 refit predictions reproduce the
  Phase 5+6 stored predictions exactly (10/10, asserted in the script).
- **Headline verdict: the model is a competent sorter of folder-labelled mango-leaf field photos
  (published full-data test 0.7654, macro-F1 0.7413 — stored outputs, NOT re-verified; subset corrected
  LogReg 0.7191, macro-F1 0.7138), not a disease-diagnosis tool in any sense; its headline survives
  the only measured label-noise mechanism with a floor of 0.7340, but its model ranking does not
  survive a seed redraw (SVM wins 3 of 5 seeds), its worst class is as plausibly a labelling problem
  as a vision problem, and its errors concentrate exactly where brightness, not biology, separates
  the classes.**

## 0. Settled facts used as the starting point (Phases 2–6, not re-litigated here)

- 6,640 iPhone 14 field photos from Maharashtra, India; 6 classes; clean set 5,507 after MD5 removal
  of 1,133 files (934 sets, 26 cross-class — full-data claims, unverified locally); split 3,854/826/827.
- Full-data published run (Kaggle V1, NOT re-verified): LogReg test **0.7654** (n=827, 633 correct),
  macro-F1 0.7413, train 0.7761, 3-fold CV 0.7566 ± 0.0094 (population std); demo 0/3; 90% not reached;
  underfit (CV < 0.80). LEAF BLIGHT recall 0.5495 (n=111, worst), DIEBACK recall 0.9932 (best).
  Lighting: dark 0.7246 / normal 0.7273 / bright 0.8442 (gap 0.1196).
- Subset corrected run (600-image sample, 593 clean, n=89 test): LogReg test 0.7191, macro-F1 0.7138,
  CV 0.6772 ± 0.0440, demo 2/3; LEAF BLIGHT recall 0.3333 (worst), DIEBACK 1.0000; lighting gap 0.2000
  (dark 0.6333 / normal 0.6897 / bright 0.8333).
- Licence: CC BY-SA 4.0 (Phase 2, resolved from live Kaggle API metadata + download.log).
- Labels are folder-derived only. No agronomist/pathologist validation of any label; no leaf/orchard
  IDs; random stratified split cannot be shown leaf-disjoint.
- Leakage (sample only): pHash/dHash audit found NO measured leakage inflation (aHash-flagged subset
  scores WORSE, 0.5862 vs 0.7833); two Hamming-0 cross-split pairs recorded (INS0966.JPG train INSECT
  vs LEA0276.jpg val LEAF BLIGHT — same aHash+dHash=0, different labels; GAL0013/GAL0051 same-label
  train–val). Full-data near-duplicate audit + grouped split still blocked (no full data).
- Validation flaws (Phase 5+6): test used for selection (FAIL); LogReg win not significant (McNemar,
  Bonferroni); seed variance dwarfs the gaps (5-seed LogReg test SD 0.0543, range 12.4 pts); CV "±" is
  population std; val split never used; no calibration in the project (audit-computed: LogReg ECE
  0.0945 orig / 0.0651 corr, best-calibrated; XGB overconfident ECE ~0.16).
- Domain: mango leaf disease is a crowded field with saturated deep scores on MangoLeafBD (96–100%,
  mostly on a partly-augmented dataset with only ~1,800 distinct leaves of 4,000); the closest
  classical analogue is vein-pattern + colour/LBP + cubic SVM 95.5% (different dataset, 2021). No
  agronomic/field validation exists for this project.

---

# PART A — PHASE 9: DOMAIN REVIEW

## 1. Domain verdict (one sentence)

**On folder-labelled iPhone field photos from one Indian state, a 50-feature handcrafted
LogisticRegression sorts six mango-leaf classes at 0.7654 test accuracy (published stored output,
unverified; label-noise worst-case floor 0.7340) — good enough to be a usable classical research
baseline for this photo collection, and not evidence about diagnosing any mango disease in any
orchard, because no label was ever verified against any agronomic or pathological ground truth.**

## 2. What 0.7654 / 0.7413 actually mean

### 2.1 What they mean — as a sorting task

- The task the numbers describe is: *given a 128×128 downscale of an iPhone field photo that the
  dataset publisher placed in one of six folders, predict the folder*. The model does this at 0.7654
  on the published full-data test set (n=827) and 0.7191 on the 89-image subset test set. The two
  honest estimates bracket a **mid-0.70s sorter, not a 0.90s classifier** — and the subset number is
  the only one independently reproduced; the full-data number is a stored output from a Kaggle run on
  data that is not on disk.
- The ordering of difficulty is stable across both scales and across all five models: DIEBACK is
  trivially separable (recall 0.9932 full-data, 1.0000 subset; F1 0.9831 / 1.0000), LEAF BLIGHT is
  the hard class (recall 0.5495 / 0.3333; F1 0.5922 / 0.3571), INSECT second-hardest (recall 0.6216 /
  0.5714). That stability across two different data scales is the most robust finding in the
  project — it survives the hue fix, while the headline accuracy and the model ranking do not.
- The ablation (Phase 5+6 §4) gives the mechanism: colour alone reaches 0.6404 test / 0.6312
  macro-F1 on the subset; texture adds ~+6.7 points; hue is real but small (−1.1 test points when
  dropped). The model is, in domain terms, mostly a **colour sorter with a texture correction** —
  which is exactly what the EDA shows (GALL darkest and greenest, DIEBACK least green at green
  fraction 0.059, HEALTHY greenest mean 181.3). Any claim about the model "recognising disease" is
  unsupported; it separates colour/texture distributions of photo collections that happen to be
  labelled by symptom folder.
- Macro-F1 must lead, not accuracy: accuracy (0.7654) is flattered by the two easy classes
  (DIEBACK + HEALTHY = 354/827 test images at recall 0.9932/0.8894), while macro-F1 (0.7413)
  weights the six classes equally and therefore carries the LEAF BLIGHT failure (F1 0.5922) at full
  weight. The honest headline format is: "test accuracy 0.7654 (n=827; Wilson 95% CI 0.735–0.793,
  arithmetic on published counts); macro-F1 0.7413; per-class F1 0.59–0.98".

### 2.2 What they do NOT mean

1. **No disease-diagnosis claim is supportable.** There is no reference standard anywhere in the
   project: no agronomist adjudication, no pathologist confirmation, no laboratory test, no
   lesion segmentation, no follow-up on the tree. Labels are folder names assigned by the dataset
   publisher. A model trained on unverified folder labels cannot be "diagnostic", "field-ready", a
   "farmer advisory tool", or a "screening tool" — and REPORT.md correctly avoids the strongest
   such words while borrowing deployment framing elsewhere (see §17, O-9).
2. **No claim about real disease in an orchard.** The classes are not a differential-diagnosis list:
   ANTHRECNOSE (anthracnose, a fungal disease), DIEBACK (a syndrome, not a single pathogen),
   GALL MILDGE DAMAGE and INSECT DAMAGE WEBBER (insect damage, not disease at all), LEAF BLIGHT
   (a symptom name shared by several bacterial/fungal agents), HEALTHY. The taxonomy mixes fungal
   disease, insect damage and syndromes under the single word "disease". The model sorts symptom
   folders; it does not identify a causal agent, and no sentence in the paper should name a
   pathogen the data never established.
3. **No claim about trees, orchards, or regions.** There are no leaf IDs, tree IDs, orchard IDs,
   cultivar, season or capture-condition metadata. The same leaf photographed twice (or the same
   tree from two angles) could sit in train and test, and the audit cannot detect it at full-data
   scale (Phase 2 §2; Phase 4 verdict H: Moderate, weaker than Project 61's Strong, because the
   split is random, not grouped). "Generalises to unseen orchards" is unmeasured; the split
   measures generalisation to unseen *images from the same orchards* only.
4. **No external validity.** Single device (iPhone 14), single Indian state (Maharashtra), single
   (seed-42) split, no second dataset, no cross-device test, no independent replication. The 0.7654
   is a within-collection number from one phone model in one state.
5. **No lesion-level claim.** Features are computed on the whole 128×128 image, not inside a lesion
   region. The model cannot localise, cannot say *where* a symptom is, and its "DIEBACK" class is
   really "photos from the dieback folder" — a class the model separates largely because those
   photos are the least green in the collection (green fraction 0.059 vs 0.166–0.302 elsewhere).
6. **No claim that the classes are equally well-defined.** LEAF BLIGHT's recall of 0.5495 (full-data)
   and 0.3333 (subset) with precision 0.6421 / 0.3846 means the class is both missed *and*
   over-called (see §3): the folder itself may be the noisiest label in the collection, or the
   hardest symptom to see at 128×128, and the data as supplied cannot separate those two
   explanations (see §2.3).
7. **No per-class conclusion about LEAF BLIGHT or ANTHRECNOSE beyond "weakest, small-n on the
   subset".** Subset LEAF BLIGHT: n=15; one image is 6.7 points of recall and its F1 CI spans
   0.095–0.571 (§6). Full-data LEAF BLIGHT: n=111, recall CI [0.457, 0.639] — the weakness is real
   at full scale, but *why* it fails (visual similarity vs label noise) is unmeasured.

### 2.3 Is 0.7654 a plausible result for sorting folder-labelled field photos?

Yes — and the plausibility cuts both ways. A mid-0.70s score is exactly what a colour/texture
linear model should reach on six visually overlapping symptom folders photographed in uncontrolled
field light: well above the 0.2515 majority baseline (the classes are colour-separable in aggregate),
well below the 96–100% deep scores on MangoLeafBD (a different, partly-augmented, easier dataset
whose scores cannot be ranked against this one), and well below the closest classical analogue
(95.5% colour+LBP → cubic SVM, 2021) — which had a vein-pattern segmentation step this project
lacks, on its own small dataset, with no leakage control stated. Nothing about 0.7654 smells
fabricated: the train–test gap is 0.0107 (no memorisation), CV agrees (0.7566), the subset run
reproduces at 0.7191–0.7303 on a balanced 9% draw, and the per-class structure is stable across
scales. Plausibility is not verification — the full-data number is still a stored output, not a
reproduced measurement — but there is no internal reason to disbelieve its magnitude.

### 2.4 What it would take to claim anything about real disease diagnosis in an orchard

Four things, none of which exists, in increasing order of strength:

1. **Agronomist ground truth.** A plant pathologist (or a panel, with inter-rater agreement
   reported) re-labels a sampled subset — at minimum the 26 cross-class duplicate sets, the
   LEAF BLIGHT test images, and a random sample of each class — against the actual leaf, not the
   folder. Until then the label-error rate is unknown and every per-class number conflates model
   error with label error.
2. **Lesion-level and stage-aware evaluation.** Disease biology is stage-dependent: early
   anthracnose spots and late blight look different, and insect damage mimics both. A diagnostic
   claim needs per-lesion annotation, severity/stage strata, and a demonstration that the model
   detects *early* disease (the only stage where advice changes an outcome), not just advanced
   symptoms that any observer can see.
3. **An orchard-disjoint, region-disjoint external test.** A grouped split by leaf/tree/orchard on
   the current data (conditional on the full-data pHash audit), then a genuinely external test set:
   different orchards, preferably a different state and a different phone/camera, collected after
   the model was frozen. The current 0.7654 is a same-orchard, same-device, same-day-distribution
   number.
4. **A field trial with a decision attached.** The model would have to be run prospectively in an
   orchard, its advice compared against agronomist decisions, and the *consequence* measured
   (spray/no-spray, yield, cost) — not accuracy on held-out photos. A sorting accuracy of 0.7654
   with LEAF BLIGHT recall 0.5495 implies roughly half of blight cases missed; no trial design can
   be justified from these numbers without first fixing the worst class.

## 3. Per-class agronomic relevance — which confusions matter

Confusion matrices below are this phase's refits from cached features (they reproduce the Phase 5+6
predictions exactly, 10/10 models). Rows = true class, columns = predicted, order ANTHRECNOSE,
DIEBACK, GALL MILDGE DAMAGE, HEALTHY, INSECT DAMAGE WEBBER, LEAF BLIGHT. The full-data matrix is
recovered from the stored figure fig11 (github notebook) — counts read from the figure, cross-checked
against the stored per-class precision/recall/support (TP sums 633, predicted totals 827, both exact).

### 3.1 Full-data test (n=827; 194 errors, 23.5%) — recovered from stored fig11

| True \ Pred | ANTH | DIEBACK | GALL | HEALTHY | INSECT | LEAF BLIGHT | Errors |
|---|---|---|---|---|---|---|---|
| ANTHRECNOSE (121) | **82** | 0 | 14 | 5 | 8 | 12 | 39 |
| DIEBACK (146) | 0 | **145** | 0 | 0 | 0 | 1 | 1 |
| GALL MILDGE DAMAGE (93) | 10 | 0 | **68** | 1 | 11 | 3 | 25 |
| HEALTHY (208) | 5 | 0 | 3 | **185** | 9 | 6 | 23 |
| INSECT DAMAGE WEBBER (148) | 10 | 4 | 13 | 17 | **92** | 12 | 56 |
| LEAF BLIGHT (111) | 8 | 0 | 12 | 11 | 19 | **61** | 50 |

Largest single off-diagonal cells: **LEAF BLIGHT → INSECT 19**; INSECT → HEALTHY 17; ANTHRECNOSE →
GALL 14; INSECT → GALL 13; ANTHRECNOSE → LEAF BLIGHT 12; LEAF BLIGHT → GALL 12; LEAF BLIGHT →
HEALTHY 11. Error absorption (predicted − support): GALL **+17** (over-predicted), HEALTHY +11,
DIEBACK +3, while LEAF BLIGHT **−16** (under-predicted), INSECT −9, ANTHRECNOSE −6. The model
over-calls the dark class (GALL) and the majority class (HEALTHY) and under-calls the two hardest
classes.

**Ranked by consequence (as a sorting task, not a diagnostic one):**

1. **LEAF BLIGHT is the failure that matters, and it fails in both directions.** 50 of 111 blight
   images are missed (recall 0.5495, CI [0.457, 0.639]) — scattered to *every* other class except
   DIEBACK — and 34 of the 95 images predicted as blight are really something else (precision
   0.6421, CI [0.542, 0.731]). A class that is both missed and over-called is not a "hard
   boundary" problem; it is a class the features cannot pin down. REPORT §7.2's "most often
   confused with ANTHRECNOSE" is **wrong on this matrix**: blight goes to INSECT 19 times, to
   GALL 12, to HEALTHY 11, and to ANTHRECNOSE only 8 — fourth, not first (see §17, O-7). The
   most-confused *pair* in the whole matrix is LEAF BLIGHT ↔ INSECT (19 + 12 = 31 cross-errors),
   not ANTHRECNOSE ↔ LEAF BLIGHT (12 + 8 = 20).
2. **INSECT DAMAGE is the second failure (56 errors, the most in absolute terms).** Its largest
   error is INSECT → HEALTHY 17 — damaged leaves called healthy, the false-reassurance direction.
   17 of 148 insect-damage images (11.5%) read as healthy at 128×128 colour/texture statistics.
   In an orchard this is the direction that costs a farmer a treatment window; as a sorting
   result it says insect damage is the least visually distinctive of the damage classes.
3. **DIEBACK is the free class — and that should invite suspicion, not celebration.** 145/146
   correct, one error (→ LEAF BLIGHT). Its green fraction (0.059) and largest-leaf fraction
   (0.055) are extreme outliers among the six classes: dieback photos are mostly bare twig/branch
   against sky or soil, not green leaf. The model is plausibly separating "photo with almost no
   green leaf in it" from "photo of a leaf" — a composition signal, not a disease signal. REPORT
   §7.2's "its low green fraction … mark it clearly" states that correlation as an explanation
   without the ablation that would prove it (see §17, O-8).
4. **HEALTHY is over-called in the safe direction and under-called nowhere that matters.**
   HEALTHY precision 0.8447: 34 of the 219 images predicted as HEALTHY are really diseased
   (ANTHRECNOSE 5, GALL 1, INSECT 17, LEAF BLIGHT 11). 34/827 test images (4.1%) are diseased
   leaves the model calls healthy.
5. **No image is ever predicted as DIEBACK by mistake except 4** (ANTH 0, GALL 0, HEALTHY 0,
   INSECT 4, LEAF 0) — the model almost never false-alarms the easiest class, which is consistent
   with DIEBACK being a composition outlier rather than a disease the model has learned.

### 3.2 Subset test, corrected LogReg (n=89; 25 errors, 28.1%)

| True \ Pred | ANTH | DIEBACK | GALL | HEALTHY | INSECT | LEAF BLIGHT | Errors |
|---|---|---|---|---|---|---|---|
| ANTHRECNOSE (15) | **11** | 0 | 2 | 0 | 0 | 2 | 4 |
| DIEBACK (15) | 0 | **15** | 0 | 0 | 0 | 0 | 0 |
| GALL MILDGE DAMAGE (15) | 2 | 0 | **12** | 0 | 0 | 1 | 3 |
| HEALTHY (15) | 0 | 0 | 0 | **13** | 0 | 2 | 2 |
| INSECT DAMAGE WEBBER (14) | 1 | 0 | 2 | 0 | **8** | 3 | 6 |
| LEAF BLIGHT (15) | 1 | 0 | 4 | 2 | 3 | **5** | 10 |

Largest cells: LEAF BLIGHT → GALL 4; INSECT → LEAF BLIGHT 3; LEAF BLIGHT → INSECT 3. Error
absorption: GALL +5, LEAF BLIGHT −2, INSECT −3 — the same direction as full-data (GALL
over-predicted, hard classes under-predicted). The original-feature LogReg matrix is nearly
identical (25 errors; only GALL 13 vs 12 and INSECT → GALL 1 vs 2 differ) — the hue fix does not
change the confusion structure, only its level by one image.

### 3.3 Does the subset structure match the full-data structure?

In the coarse sense, yes; in the detail that the report leans on, no.

- **Matches:** DIEBACK separable (0 subset errors, 1 full-data error); LEAF BLIGHT worst on both
  scales (recall 0.3333 / 0.5495); INSECT second-worst; errors scatter to four classes and almost
  never to DIEBACK (subset: 0 errors predicted as DIEBACK from any class; full-data: 4, all from
  INSECT); GALL over-predicted on both scales.
- **Does not match:** the *specific* confusion pairs differ. Full-data LEAF BLIGHT's largest error
  is → INSECT (19); subset's is → GALL (4), with → INSECT tied second (3). Full-data ANTHRECNOSE's
  largest error is → GALL (14); subset's is tied → GALL / → LEAF (2 each). With n=15 per class, the
  subset cannot resolve which pair is largest — one image is 6.7 points — so the subset neither
  confirms nor refutes the full-data pair ranking. The report's pair-level claims (§7.2) rest on
  the full-data figure alone, and one of them is wrong even there (O-7).
- **All five models agree on the structure** (corrected test): every model scores DIEBACK F1
  0.93–1.00 and LEAF BLIGHT F1 0.14–0.38; RF/ET recall on LEAF BLIGHT is 0.1333 (2/15). The
  hard/easy ordering is a property of the features and the labels, not of the classifier.

### 3.4 LEAF BLIGHT — hardest disease, or noisiest label?

The data cannot decide, and that undecidability is itself a finding:

- **For "hardest disease":** LEAF BLIGHT is worst on both scales, for all five models, with errors
  scattered to every other class — the signature of a symptom that overlaps everything in
  colour/texture (its RGB means sit mid-table in every channel; its saturation 0.187 and value
  0.691 are unremarkable). The subset's LEAF BLIGHT → GALL 4 / → INSECT 3 / → HEALTHY 2 spread
  looks like genuine visual overlap.
- **For "noisiest label":** LEAF BLIGHT is both the most-missed *and* the most over-called class
  (precision 0.6421 full-data, 0.3846 subset — the lowest precision on the subset by 0.17 points).
  A class the model cannot learn *and* cannot avoid predicting is what a label with inconsistent
  membership looks like. The 26 cross-class duplicate sets prove that at least 26 clean-set images
  carry an arbitrary label — but their class pairs are unverified (full data absent), so whether
  any of them involve LEAF BLIGHT is unknown. The label-noise ceiling is unmeasured (§8.1), and
  the split between "hard disease" and "noisy label" for LEAF BLIGHT is unmeasured too.
- **What would decide it:** the Phase 4 open item 4 review — an agronomist re-labelling the 50
  full-data LEAF BLIGHT test errors and the 34 false alarms. If the expert agrees with the folder
  label on most errors, it is a hard disease; if the expert agrees with the model (or neither),
  it is a noisy label. Until that review exists, the final paper must present both hypotheses and
  claim neither.

## 4. The lighting confound — brightness is class-correlated, so the model can learn "dark ⇒ GALL"

This is the sharpest domain finding of this phase, and it is measured, not asserted.

- **The confound in the data (REPORT §6, verified against the file listing in Phase 2):** GALL
  MILDGE DAMAGE is dark in 64.1% of its images and bright in only 7.6%; DIEBACK is bright in
  47.6% and dark in 20.1%. Brightness is strongly class-correlated by construction of the photo
  collection, not by disease biology — there is no pathological reason gall-midge damage should be
  photographed in the dark.
- **How much signal brightness alone carries (this phase, from the REPORT §6 brightness table):**
  a rule that predicts only from the tercile — dark → GALL, normal → HEALTHY, bright → DIEBACK —
  scores **0.2402** on the 5,507 clean images (1,323/5,507), and 0.2360 on the subset test
  (21/89). That is barely below the full-data majority baseline (0.2515) — brightness alone is a
  weak classifier. But the *conditional* probabilities are what a learner exploits: P(GALL | dark)
  = 0.2168 vs prior 0.0956 (**2.27×**); P(DIEBACK | bright) = 0.2522 vs prior 0.1633 (1.54×);
  P(HEALTHY | normal) = 0.2518 vs prior 0.2937 (no lift). A dark image is more than twice as
  likely to be GALL as the base rate — so any model with luminance features in it (lum_mean,
  L_mean, v_mean, hist bins) gets a free 2.27× prior shift toward GALL on dark photos.
- **The model's behaviour matches the shortcut:** GALL is over-predicted by +17 on full-data test
  and +5 on the subset test — the largest over-prediction in both cases — and the over-prediction
  is concentrated where the shortcut fires: on the subset, GALL's dark-tercile accuracy is 0.875
  (7/8) while its normal-tercile accuracy is 0.667 (4/6). Conversely LEAF BLIGHT, whose dark share
  (40.0%) is unremarkable, is *under*-predicted (−16 full-data, −2 subset). The model has not
  been shown to use brightness as a shortcut — no ablation removing luminance features was run —
  but the data give it the opportunity, the error pattern is consistent with it, and the
  brightness-only rule shows the opportunity is worth ~24 points of accuracy on its own.
- **Per-class × tercile (subset corrected LogReg, n=89 — small-n, indicative only):** ANTHRECNOSE
  is 0/1 dark, 4/7 normal, 7/7 bright; LEAF BLIGHT is 1/6 dark, 1/4 normal, 3/5 bright — the two
  weakest classes are both worst in the dark. DIEBACK is 15/15 in every tercile. The lighting gap
  (0.2000 corrected) is therefore not a uniform penalty: it is concentrated in the classes the
  model already fails on. REPORT §10 item 4 (brightness normalisation) is the right next
  experiment, and it is still undone.
- **What the gap does not prove:** it does not prove the model *is* a brightness classifier — the
  colour-only ablation (0.6404) and the full model (0.7191) both use luminance among many features,
  and texture adds value on top. It proves brightness is available as a partial shortcut and that
  the headline mixes disease signal with illumination signal in an unmeasured proportion.

## 5. Geographic / device scope, and the demo

- **One device, one state.** Every photo is an iPhone 14 photo from Maharashtra. The model has
  never seen another phone, another sensor pipeline, another state's orchards, another cultivar, or
  another season. The MPO container (531/600 sample files) is an iPhone artefact: 88.5% of the
  sample came through Apple's multi-picture pipeline. Any claim beyond "iPhone 14 photos from
  Maharashtra" is extrapolation, and the report makes none — correctly — but neither does it state
  the scope limit in the same breath as the headline (see §7).
- **The demo is a 3-sample anecdote, twice over.** Full-data demo 0/3 (ANT0014/ANT0026/ANT0032,
  all ANTHRECNOSE, all wrong); subset demo 2/3 (ANT0009 correct, ANT0133 → LEAF BLIGHT wrong,
  ANT0187 correct — this phase's refit of the first three subset test rows). Both demos are the
  first three test rows in test order, both all-ANTHRECNOSE by the accident of test ordering, and
  they disagree with each other (0/3 vs 2/3) because n=3 cannot measure anything: the Wilson 95%
  CI on 0/3 is [0.00, 0.56] and on 2/3 is [0.29, 0.96]. The demo's only legitimate role is the one
  the report gives it — a plain display of the ANTHRECNOSE failure mode — and REPORT §9's claim
  that the three rows "happen to be the hardest class" is wrong (ANTHRECNOSE recall 0.6777 is
  second-worst; LEAF BLIGHT 0.5495 is hardest — see §17, O-11).

## 6. The "underfit" verdict's domain meaning

- **What "underfit" means here:** CV 0.7566 < 0.80 (full-data) and 0.6772 (subset corrected), with
  the learning curve still rising at the largest training size and train accuracy 0.7761 barely
  above test. A regularised linear model on 50 global colour/texture statistics has not extracted
  everything the features contain — but "more data and a more flexible model" (REPORT §8) is a
  guess about the remedy, not a measurement. The tree models, which *are* more flexible, memorise
  train perfectly (1.0000) and score *worse* on test (0.63–0.66 subset) — so flexibility alone,
  in this feature space, hurts. The underfit verdict is true of the linear model and false as a
  general statement about the task.
- **Capacity ceiling vs data ceiling — still unseparated.** Two ceilings are conflated in REPORT
  §8 ("the honest ceiling"): a *model-family* ceiling (linear on global statistics cannot see
  lesions) and a *data* ceiling (label noise, lighting, 128×128 downscale). The label-noise part
  of the data ceiling is now bounded: at most 26/5,507 clean images (0.47%) carry an arbitrary
  label by the cross-class mechanism, so label noise *cannot* explain a 23.5-point miss rate —
  the ceiling is overwhelmingly elsewhere. The remaining separation needs the two experiments that
  do not exist: a deep comparator on the same splits (Phase 4 open item 2) and a brightness
  normalisation run (REPORT §10 item 4). Until then, "underfit" describes the LogReg fit, not the
  task's difficulty.

## 7. Which metric should lead, and why

**Macro-F1 must lead; accuracy must never lead alone.**

1. The classes are not equally easy (F1 0.59–0.98 full-data) and the cost of error is not equal
   across classes (a missed blight case costs more than a missed healthy case, even as a sorting
   result). Accuracy weights the easiest, largest classes most; macro-F1 weights the six symptom
   folders equally, which matches the task ("sort into 6 classes").
2. Accuracy hides the LEAF BLIGHT failure: 0.7654 looks respectable while the model misses 45% of
   blight. Macro-F1 (0.7413) carries that failure at full weight.
3. The subset/full-data accuracy comparison is invalid as a trend (balanced subset vs 3.07×
   imbalanced full data; majority baselines 0.1685 vs 0.2515), and macro-F1 is the only headline
   comparable in construction across the two scales (0.7138 subset vs 0.7413 full-data).
4. The honest headline format is: "macro-F1 0.7413 (n=827; per-class F1 0.59–0.98); test accuracy
   0.7654 (Wilson 95% CI 0.735–0.793, arithmetic on published counts)".

## 8. TRIPOD+AI / CLAIM-style standards check

This is a model-development report on a public image collection, not a clinical or agronomic
prediction model — so TRIPOD+AI (2024) and CLAIM (2024) apply by analogy, and the
field-validity half of both checklists is largely *not applicable* rather than merely unmet. The
distinction matters: the project should not be failed for lacking a field trial it never claimed,
but it must not borrow agronomic credibility from checklist items it cannot satisfy.

### 8.1 Reproducibility half — mostly met, with the defects already recorded

| Item (TRIPOD+AI / CLAIM) | Verdict | Evidence |
|---|---|---|
| Title/abstract identify model development, data, setting | Met | REPORT §1/§2; dataset, classes, split, metrics all stated |
| Data source, eligibility, dates | Met | Kaggle collection, Version 1, 2026-01-03; 6,640 images; per-class counts reproduced exactly (Phase 2 §1) |
| Outcome definition | **Not met in substance** | "Outcome" = publisher folder label; no adjudication, no reference standard (see §8.2) |
| Predictors defined, timing, measurement | Partial | 50 features listed (REPORT §5.7); 128×128 resize; extraction code in notebook — but 2 of the 50 (h_mean/h_std) do not carry the stated hue statistics (C-01) |
| Sample size / flow | Met | Full flow 6,640 → 5,507 → 3,854/826/827 (stored outputs; Phase 2 §1) |
| Missing data | Met | 0 NaN in features.csv; 0 unreadable images in the sample (Phase 2) |
| Model development: algorithms, hyperparameters, tuning | Partial | All 5 models + hyperparameters stated; but tuning/selection was by test accuracy (P56-1) — the procedure is disclosed, the flaw is not fixed |
| Internal validation | Partial | 3-fold CV on train only (correct); but no untouched holdout; single seed 42; no repeated-seed stability in the project |
| Performance measures + uncertainty | Partial | Accuracy/macro-F1/per-class reported; **no CIs in the project** (audit adds them: Phase 5+6 §5.1, §10 here); calibration absent from the project (audit-computed §11) |
| Code / data availability | Partial | Notebook + cached CSVs present; no model file; data via Kaggle (public, CC BY-SA 4.0); `build_notebook.py` not updated with builder fixes (REPORT §12) |
| Limitations disclosed | Partial | REPORT §5 discloses the h_mean/h_std defect honestly — but §§2/4/7/8/9/10 contain the overreaching sentences catalogued in §14, and two of its verdicts ("90% not honestly reachable", "scores do not move") are now known wrong |

### 8.2 Field-validity half — not met, and mostly not applicable to this design

| Item | Verdict | Evidence |
|---|---|---|
| Reference standard / ground truth | **Absent** | No agronomist/pathologist label, no adjudication; folder labels only (Phase 2 §2) |
| Leaf/tree/orchard identity, de-duplication at leaf level | **Not verifiable** | No leaf/orchard IDs; image-level grouping only; same-leaf leakage unmeasurable at full scale |
| External validation | Absent | No second orchard/region/device, no held-out state, no independent replication (Phase 4 verdict I: Weak) |
| Subgroup / fairness analysis (orchard, cultivar, season, device) | **Impossible from the data** | No orchard/cultivar/season/device metadata exists; the only measured subgroup is lighting tercile |
| Decision thresholds / field utility / net benefit | Absent | No threshold analysis, no decision-curve, no intended-use workflow; correctly, no field use is claimed in the abstract |
| Failure / error analysis | Partial in project; now complete in audit | REPORT §7.2 gives the confusion *figure* but no off-diagonal counts and one wrong pair claim (O-7); this phase supplies the counts (§3) and recovers the full-data matrix from fig11 |
| Explainability | Weak | Handcrafted features are interpretable in principle; permutation importance top-15 only; no image-level explanation, no lesion localisation, no per-model ablation in the project (Phase 4 G: Weak) |
| Intended use, target population, care setting | Not stated as field use | Correctly research-only; the paper must keep it that way and not drift into deployment language (O-9) |

**Net assessment:** as a *reproducible benchmarking report* the work is above the field's median
(exact counts, disclosed defects, CV discipline, honest demo); as a *field diagnostic model* it
scores near zero on the validity half — which is fine, because it is not one, provided the final
paper says so in the same breath as its numbers. The standards failure in the current REPORT.md is
not the absence of field validation; it is that §§7.2/7.4/8/9 borrow field-adjacent language
("mark it clearly", "real deployment weakness", "generalises … to unseen images", "hardest class")
while the validity half is empty.

## 9. Honest scope sentence (for the final paper)

> On the 6,640-image, six-class MangoLeafDS2025 field-photo collection (iPhone 14, Maharashtra,
> India), after removing 1,133 exact-duplicate files (934 MD5 duplicate sets, including 26 sets filed
> under more than one disease label) and splitting the remaining 5,507 images stratified 70/15/15
> (seed 42), a 50-feature handcrafted colour-and-texture LogisticRegression reaches 0.7654 test
> accuracy (n=827; Wilson 95% CI 0.735–0.793, arithmetic on the published counts) and 0.7413
> macro-F1, with 3-fold cross-validation of 0.7566 ± 0.0094 — the first classical, non-deep-learning
> baseline reported for this dataset, measured against a 0.2515 majority baseline, with the honest
> caveats that the model is underfit, misses about 1 in 4 images, misses 45% of LEAF BLIGHT, scores
> 0 of 3 on the first-three-test-image demo, and was selected on the test set; the labels are
> unverified folder labels with no agronomic ground truth, no leaf identifiers and no external
> validation, and the model is a research baseline for sorting photos, not a diagnostic tool.

---

# PART B — PHASE 10: ROBUSTNESS / SENSITIVITY

## 10. Error analysis — summary (detail in §3)

- **Errors are concentrated, not diffuse.** Full-data test: 194 errors; the top 3 cells (LEAF →
  INSECT 19, INSECT → HEALTHY 17, ANTH → GALL 14) are 26% of all errors, and the top 7 cells are
  45%. Subset test: 25 errors; the top 3 cells (LEAF → GALL 4, INSECT → LEAF 3, LEAF → INSECT 3)
  are 40% of all errors.
- **Errors flow downhill in difficulty:** the hard classes (LEAF BLIGHT, INSECT) lose images to each
  other and to GALL/HEALTHY; the easy class (DIEBACK) almost never loses an image (1/146
  full-data, 0/15 subset) and almost never absorbs one (4 false alarms full-data, 0 subset).
- **The error structure is scale-stable in shape, not in pair ranking** (§3.3): the hard/easy
  ordering survives the change of scale, but the specific largest pair does not (LEAF → INSECT
  full-data vs LEAF → GALL subset) — a warning that pair-level claims need the full-data matrix,
  and that even the full-data matrix supports only the pair ranking it actually shows.
- **What the project never did:** no error review of individual images, no sampled manual review of
  the 26 cross-class duplicate sets, no analysis of whether errors track brightness beyond the
  tercile table, no ablation removing luminance features to test the brightness shortcut (§4).
  The 50-feature model could be partly learning "which lighting this photo was taken in" rather
  than "which symptom" — measured as an opportunity (§4), not yet tested as a mechanism.

## 11. Label-noise sensitivity and the worst-case bound

### 11.1 The measured effect — what label noise can and cannot do

The only *measured* label-noise mechanism is the 26 cross-class MD5 sets (full-data claim,
unverified locally): 26 clean-set images carry a label chosen by filename order
(lexicographically-first survivor, P2-4), i.e. an arbitrary label for those images. The arithmetic:

| Quantity | Value |
|---|---|
| Cross-class sets / clean-set images | 26 / 5,507 = **0.47%** of the clean set |
| Expected survivors in the test set (random 15% draw) | 26 × 827/5,507 = **3.9 images** |
| Expected headline inflation if half of those were counted correct | ~2/827 = **0.24 points** |
| Maximum possible headline effect (all 26 in test, all counted correct) | 26/827 = **3.14 points** |

Two consequences follow. First, REPORT §3's "the ceiling is set partly by the labels themselves"
(O-6) overstates the mechanism by an order of magnitude in effect size: label noise of this kind
caps the achievable accuracy at 99.5%, not at anything near 0.77 — it cannot explain a 23.5-point
miss rate. Second, the *unmeasured* part of label noise (ordinary mislabelling of non-duplicate
images — a leaf filed in the wrong folder with no duplicate to betray it) is unbounded by this
audit: no agronomist ever checked a label, so the true label-error rate could be larger than
0.47% and this bound does not cover it. The bound below is therefore a bound on the *measured*
mechanism only, stated explicitly.

### 11.2 Worst-case bound (full-data headline) — extreme, not plausible

Assume the most hostile reading of the measured mechanism: **every one of the 26 cross-class
survivors sits in the test set, and all 26 were counted correct (the model predicted the arbitrary
surviving label).** Flip all 26 to wrong:

- Accuracy floor: (633 − 26) / 827 = 607 / 827 = **0.7340**.
- Macro-F1 floor (same flip, allocated to minimise macro-F1 — all 26 flipped out of LEAF BLIGHT,
  re-predicted as DIEBACK, the allocation that costs the most): **0.6941** (vs headline 0.7413).

So the coherent worst case for the *measured* label-noise mechanism is: *if every disputed label
had helped the model, the true accuracy could be as low as 0.734 and the true macro-F1 as low as
0.694.* The plausible range is far narrower — the expected effect is ~0.24 points, and the
leak-free-subset-style measurement does not exist for this mechanism. The worst-case bound's job is
to show the *maximum* damage the known label-noise mechanism could have done, not the likely
damage: the headline 0.7654 cannot be defended below 0.7340 without an expert review of the 26
sets, and with it, the defensible statement is that label noise of this kind moves the headline by
at most ~3 points and most likely by less than half a point.

### 11.3 What cannot be bounded at all: full-data near-duplicate leakage

Unlike Project 61, this project has **no measured leakage inflation and no leakage floor** at
full-data scale. On the sample, pHash/dHash at ≤ 4 find 0 train–test pairs and the aHash-flagged
subset scores *worse* (0.5862 vs 0.7833) — there is no leakage signal to bound. But the sample sees
only 593 of 5,507 clean images (~9% per class), so most true near-duplicate pairs are invisible to
it, and the full-data pHash audit is blocked (no full data). The worst case there is
unquantifiable: if a substantial share of test images were near-copies of training images of the
same leaf, the 0.7654 would be inflated by an unknown amount, and no number in this audit bounds
it. The final paper must state this as an unmeasurable residual risk, not as a zero — and must not
claim "leakage-free" for the full-data run (Phase 4 banned-claim #5).

### 11.4 Sensitivity summary table

| Sensitivity | Measurement | Effect on headline |
|---|---|---|
| Label noise, measured mechanism (26 cross-class sets) | 0.47% of clean set; expected 3.9 in test | Expected ~0.24 pts; worst-case floor 0.7340 / 0.6941 |
| Label noise, unmeasured mechanism (ordinary mislabelling) | No expert review exists | Unbounded; must be stated as a limitation |
| Near-duplicate leakage, full data | Unmeasured (blocked on full-data access) | Unbounded; no floor computable |
| Near-duplicate leakage, sample only | pHash/dHash ≤ 4: 0 train–test pairs; aHash-flagged subset scores worse | No measured inflation on the sample |
| Hash-identical cross-label pair (LEA0276, val) | Dropping it moves subset val accuracy 0.6629 → 0.6591 (−0.38 pts); it was predicted correctly | Negligible; no test impact (train–val pair) |
| Same-label hash-identical pair (GAL0013, val) | Dropping it moves val 0.6629 → 0.6591 (−0.38 pts); both dropped together −0.77 pts | Negligible; no test impact |
| Lighting tercile (see §12) | Bright–dark gap 0.1196 full-data / 0.2000 subset corrected | Present for every model; brightness shortcut available (§4) |
| Test-selection (see §13) | Bootstrap winner's curse mean +1.82 acc pts (corrected), p95 +8.99 | Material on n=89; see §13 |

## 12. Per-class confidence intervals and subgroup analysis

### 12.1 Subset corrected LogReg (n=89; 15 per class, INSECT 14) — Wilson z=1.96; F1 bootstrap 2,000 resamples, seed 42

| Class | Support | Recall [95% CI] | Precision [95% CI] | F1 [bootstrap 95% CI] |
|---|---|---|---|---|
| ANTHRECNOSE | 15 | 0.7333 [0.481, 0.891] | 0.7333 [0.481, 0.891] | 0.7333 [0.500, 0.889] |
| DIEBACK | 15 | 1.0000 [0.796, 1.000] | 1.0000 [0.796, 1.000] | 1.0000 [1.000, 1.000] |
| GALL MILDGE DAMAGE | 15 | 0.8000 [0.548, 0.930] | 0.6000 [0.387, 0.781] | 0.6857 [0.471, 0.842] |
| HEALTHY | 15 | 0.8667 [0.621, 0.963] | 0.8667 [0.621, 0.963] | 0.8667 [0.700, 0.971] |
| INSECT DAMAGE WEBBER | 14 | 0.5714 [0.326, 0.786] | 0.7273 [0.434, 0.903] | 0.6400 [0.375, 0.833] |
| LEAF BLIGHT | 15 | 0.3333 [0.152, 0.583] | 0.3846 [0.177, 0.645] | 0.3571 [0.095, 0.571] |

Reading: on n=15, one image is 6.7 points of recall, and the intervals say so directly — LEAF
BLIGHT's F1 CI spans 0.48 points (0.095–0.571), and its recall CI [0.152, 0.583] overlaps the
full-data recall CI [0.457, 0.639] only at the top end. No subset per-class ranking beyond
"DIEBACK easiest, LEAF BLIGHT hardest" is supportable, and even that ranking rests on the full-data
numbers, not the subset. GALL's precision CI [0.387, 0.781] is the widest precision interval in the
table — the GALL over-prediction (§3) is real in direction and unquantified in size on the subset.

### 12.2 Full-data per-class CIs (arithmetic on published counts only — NOT a verification)

| Class | Support | Recall [95% CI] | Precision [95% CI] |
|---|---|---|---|
| ANTHRECNOSE | 121 | 0.6777 [0.590, 0.754] | 0.7130 [0.625, 0.788] |
| DIEBACK | 146 | 0.9932 [0.962, 0.999] | 0.9732 [0.933, 0.990] |
| GALL MILDGE DAMAGE | 93 | 0.7312 [0.633, 0.811] | 0.6182 [0.525, 0.704] |
| HEALTHY | 208 | 0.8894 [0.840, 0.925] | 0.8447 [0.791, 0.887] |
| INSECT DAMAGE WEBBER | 148 | 0.6216 [0.541, 0.696] | 0.6619 [0.580, 0.735] |
| LEAF BLIGHT | 111 | 0.5495 [0.457, 0.639] | 0.6421 [0.542, 0.731] |

Reading: even at n=827 the LEAF BLIGHT recall CI is 18 points wide, and it does not overlap
DIEBACK's [0.962, 0.999] — the easy/hard gap is real at full scale. But LEAF BLIGHT [0.457,
0.639] overlaps INSECT [0.541, 0.696] substantially: the "second-hardest" ordering of INSECT vs
LEAF BLIGHT is established (their point estimates differ by 7 points with overlapping intervals),
while ANTHRECNOSE [0.590, 0.754] vs GALL [0.633, 0.811] cannot be ordered at all. These intervals
assume the published counts are correct, which is precisely what is unverified; they are shown so
the final paper can quote an interval for the headline *if* the headline is ever verified.

### 12.3 Subgroup analysis — lighting terciles (verified in this phase)

Recomputed from cached features (qcut on test luminance, the notebook's own definition, C-09);
values reproduce Phase 5+6 exactly on both feature tables.

| Model (corrected features) | Dark (n=30) | Normal (n=29) | Bright (n=30) | Gap bright–dark |
|---|---|---|---|---|
| LogReg | 0.6333 | 0.6897 | 0.8333 | **0.2000** |
| SVM | 0.5667 | 0.7931 | 0.7667 | 0.2000 |
| RandomForest | 0.5667 | 0.6897 | 0.7333 | 0.1666 |
| XGBoost | 0.5333 | 0.6552 | 0.8000 | 0.2667 |
| ExtraTrees | 0.5667 | 0.6552 | 0.7333 | 0.1666 |

Original features: LogReg 0.6667 / 0.7241 / 0.8000 (gap 0.1333); SVM 0.1333; RF 0.2333; XGB 0.2334;
ET 0.1667. Every model on both tables shows a bright–dark gap of 0.13–0.27 points, and the hue fix
*widened* LogReg's gap (0.1333 → 0.2000) — the fix bought CV (+2.9 points) and paid for it in
lighting robustness. No demographic, orchard, cultivar, season or device subgroup exists in the data
(Phase 2 §9), so no subgroup analysis beyond per-class and lighting is possible. The per-class
tables above *are* the subgroup analysis the data supports.

## 13. Calibration (audit-computed — NOT project output)

**Status in the project: missing.** No predicted probabilities are saved, no log-loss, Brier score,
ECE, or reliability diagram exists in either notebook or in REPORT.md. The numbers below are this
phase's audit computation from refit probabilities on the subset test set (n=89). SVM has no
probabilities (`probability=False`) — no calibration is computable for it without refitting with
`probability=True`.

| Model (corrected) | Log-loss | Brier (multiclass) | ECE-10 | ECE-5 | Mean max-prob |
|---|---|---|---|---|---|
| LogReg | 0.8139 | 0.3897 | 0.0651 | 0.0399 | 0.7115 |
| XGBoost | 0.8580 | 0.4348 | 0.1589 | 0.1384 | 0.7817 |
| RandomForest | 0.9439 | 0.4641 | 0.1739 | 0.1609 | 0.5509 |
| ExtraTrees | 0.9820 | 0.4819 | 0.1313 | 0.1106 | 0.5411 |

Reference point: chance log-loss ln 6 = 1.791; every probability model beats chance comfortably.
LogReg is the best-calibrated model (lowest log-loss, Brier, ECE on both tables).

Reliability detail — corrected LogReg, 10 bins (n per bin shown, so the reader sees n=89 cannot
support 10 bins):

| Bin (confidence) | n | Mean conf | Accuracy | Gap (conf − acc) |
|---|---|---|---|---|
| [0.3, 0.4] | 5 | 0.3496 | 0.2000 | +0.1496 |
| [0.4, 0.5] | 15 | 0.4586 | 0.4000 | +0.0586 |
| [0.5, 0.6] | 15 | 0.5529 | 0.7333 | −0.1804 |
| [0.6, 0.7] | 8 | 0.6454 | 0.6250 | +0.0204 |
| [0.7, 0.8] | 10 | 0.7548 | 0.8000 | −0.0452 |
| [0.8, 0.9] | 9 | 0.8630 | 0.7778 | +0.0852 |
| [0.9, 1.0] | 27 | 0.9602 | 0.9630 | −0.0028 |

Reading: the top bin holds 27/89 test images (30.3%) at mean confidence 0.9602 vs accuracy 0.9630 —
essentially perfectly calibrated at the top. The worst bin is [0.5, 0.6] (n=15, under-confident by
0.18). But seven bins hold n ≤ 15 and the [0.3, 0.4] bin holds n=5, so every bin except the top one
is a 5–15-image estimate: a single image moving bins changes a bin's accuracy by 7–20 points. The
5-bin version is the honest one (ECE-5 0.0399 vs ECE-10 0.0651 — the ECE itself is
binning-dependent at this n): [0.2, 0.4] n=5, conf 0.3496 vs acc 0.2000; [0.4, 0.6] n=30, conf
0.5058 vs acc 0.5667; [0.6, 0.8] n=18, conf 0.7062 vs acc 0.7222; [0.8, 1.0] n=36, conf 0.9359 vs
acc 0.9167. On 5 bins LogReg looks well-calibrated throughout — but that verdict rests on 89 images.

XGBoost is the worst-calibrated relative to its accuracy: mean max-probability 0.78 with ECE-10
0.1589 — overconfident in the middle bins ([0.6, 0.7]: n=3, conf 0.6700 vs acc 0.0000; [0.7, 0.8]:
n=12, conf 0.7586 vs acc 0.5000; [0.4, 0.6]: n=16, conf ~0.50 vs acc 0.19–0.25). RF/ET are
under-confident (mean max-prob ~0.54–0.55) with ECE 0.13–0.17. Neither direction is usable without
a reliability diagram, and no full-data calibration is computable (no full-data predictions on
disk). The final paper must not claim calibrated probabilities; nothing in the project supports it.
Per-class calibration was not computed — the top-bin analysis dominates because 30% of test images
sit in it; a per-class reliability breakdown is open item P910-11.

## 14. Test-selection effect — quantified

### 14.1 What happened

Work notebook cell 28 selects by test accuracy; cell 30 triggers the regularisation fix from the
train–test gap; the quality gate is evaluated on test. There is no untouched holdout (Phase 5+6
§5.5, P56-1). The mitigating fact is that CV ranking picks the same winner on the original features
— but it fails on the corrected features (CV puts the SVM last, test puts it second).

### 14.2 Bootstrap estimate of the winner's curse (this phase)

Method: refit all five models on the seed-42 split from cached features (reproduces Phase 5+6
exactly); 2,000 bootstrap resamples of the test set (seed 7); in each resample, select the best
model by bootstrap test accuracy (and separately by bootstrap macro-F1); optimism = the selected
model's score on the bootstrap resample minus the same model's score on the *original* test set.

| Feature table | Selection criterion | Mean optimism | 95th percentile | Max over 2,000 resamples | LogReg selected |
|---|---|---|---|---|---|
| Corrected | Test accuracy | **+1.82 points** | +8.99 points | +14.61 points | 60.9% of resamples |
| Corrected | Test macro-F1 | **+1.39 points** | +7.96 points | +13.13 points | 60.1% of resamples |
| Original | Test accuracy | **+0.30 points** | +7.87 points | +15.73 points | 96.2% of resamples |
| Original | Test macro-F1 | −0.12 points | +7.05 points | +13.97 points | 94.5% of resamples |

Reading: on the original features the winner's curse is small on average (+0.30 points) because
LogReg's margin over XGBoost is the largest in the table and it wins 96% of resamples. On the
corrected features — the features the final paper will actually use — the curse is material: mean
+1.82 points of accuracy, and in 5% of bootstrap worlds the inflation exceeds 9 points. The
winner test–CV gap (+8.20 points original / +4.19 corrected) sits *inside* that p95 tail: the gap
Phase 5+6 called "an upper bound on the combined selection-plus-noise optimism" is consistent with
selection alone producing a gap of that size. The test-selection flaw is therefore a small *expected*
bias on the original features and a material *possible* bias on the corrected features — and it is
unquantifiable in the one world that actually happened, because the selection and the evaluation
used the same 89 images.

### 14.3 What the 5-seed distribution says about the seed-42 ranking (this phase — all five models)

Phase 5+6 ran 5 seeds for LogReg only. This phase runs all five models at seeds 0, 1, 2, 42, 123
(corrected features, same protocol):

| Seed | LogReg | SVM | RF | XGB | ET | Winner |
|---|---|---|---|---|---|---|
| 0 | 0.7303 | **0.7640** | 0.7303 | 0.6966 | 0.6742 | SVM |
| 1 | **0.7079** | 0.6517 | 0.6629 | 0.6966 | 0.6404 | LogReg |
| 2 | 0.6067 | **0.6742** | 0.5618 | 0.5730 | 0.5955 | SVM |
| 42 (project seed) | **0.7191** | 0.7079 | 0.6517 | 0.6742 | 0.6404 | LogReg |
| 123 | 0.6404 | **0.6629** | 0.6292 | 0.5730 | 0.6292 | SVM |
| **Mean** | 0.6809 | **0.6921** | 0.6472 | 0.6427 | 0.6359 | — |
| **SD (sample)** | 0.0543 | 0.0453 | 0.0608 | 0.0643 | 0.0282 | — |
| **Range** | 0.6067–0.7303 | 0.6517–0.7640 | 0.5618–0.7303 | 0.5730–0.6966 | 0.5955–0.6742 | — |

**LogReg wins 2 of 5 seeds; SVM wins 3 of 5 and has the higher 5-seed mean (0.6921 vs 0.6809).**
LogReg beats SVM on only 2/5 seeds, beats RF on 4/5, XGB on 5/5, ET on 5/5. Bootstrap resampling
of the seed-42 test set gives P(LogReg beats SVM) = 0.5565 — a coin flip. The probability that the
seed-42 test ranking ("LogReg first") is the true ranking is therefore roughly **40–55%**: the
ranking is a property of one draw, not of the models. This *changes the severity* of P56-2/P56-3:
it is no longer merely that the win is not significant on one split — the win does not survive a
seed redraw at all, and the model the paper keeps (LogReg) is not even the best model on average
across five seeds. The final notebook must not present LogReg as the selected best model without
the repeated-seed table beside it; the honest wording is "highest point estimate on the seed-42
test split; SVM has the higher mean across five seeds".

### 14.4 What the flaw costs the paper

The paper cannot present 0.7654 / 0.7413 — or 0.7191 / 0.7138 — as unbiased estimates of the
selected model's performance. The honest presentation is: "selected by test accuracy among five
models; CV (0.7566 full-data / 0.6772 subset corrected) is the selection-free estimate for the
fixed settings; bootstrap winner's-curse mean +1.82 points, 95th percentile +8.99 points
(corrected features); across five seeds the kept model wins 2 of 5." The fix is the design in §15.

## 15. Validation-split / nested-CV design (NOT executed — design only)

A design that would fix the test-selection flaw (P56-1), the ranking instability (§14.3) and the
lighting-confound measurement (§4) together. Nothing below was run; it is specified here for
Phase 12.

**Precondition (must happen first): the full-data perceptual-hash audit (Phase 4 open item 1).**
Run pHash (and dHash) over the 5,507 clean images, group near-duplicates at Hamming ≤ 4, and
measure how many test images have a train partner. Until this is done, any new split risks
repeating the current design's unknown: a random split that cannot be shown leaf-disjoint. If the
full data cannot be obtained (link-only rule), the design below runs on the 593-image sample
instead and its results are labelled subset results — the grouped-split part is then done at
sample scale only, and the full-data headline stays a stored output.

**Design — nested group-aware CV with a locked holdout:**

1. **Grouping (once):** group the clean set by pHash Hamming ≤ 4 (transitive closure, cap group
   size at 50 by visual inspection of mega-groups; report the largest group and the share of
   images in groups of size > 1). Drop or expert-review the 26 cross-class MD5 sets *before*
   grouping (Phase 12; fixes the arbitrary-label survivors): either drop all 26 disputed images
   (cleanest) or keep the agronomist-adjudicated label — never the filename-order survivor.
2. **Outer split (once per seed, seeds 42, 43, 44):** group-aware stratified split of the clean set
   into development (80%) and locked holdout (20%), stratified by class *within* the group
   constraint (use iterative group-stratified assignment; report the per-class shares and reject
   the draw if any class's holdout share differs from its overall share by > 3 points — this is
   the composition check the current split never had). The holdout is touched exactly once, at
   the end, for the selected model only.
3. **Inner loop (model selection, development set only):** 3-fold group-aware CV (same grouping)
   over the development set; all five models plus a small deep comparator (EfficientNetB0
   fine-tuned, or a small CNN trained from scratch if compute forbids transfer learning — the
   comparator is mandatory, P56-5); select by inner-CV macro-F1 (primary) with accuracy as
   secondary. The scaler goes inside a `Pipeline` in every fold (fixes C-05). Report per-fold
   scores and the sample std (fixes P56-7).
4. **Brightness handling (inside the inner loop):** add one arm with illumination normalisation
   (e.g. per-image luminance standardisation before feature extraction, or dropping the
   luminance-correlated features lum_mean/L_mean/v_mean/hist bins) and report the dark-tercile
   accuracy with and without it — this tests the §4 shortcut hypothesis directly instead of
   asserting it.
5. **Outer evaluation:** refit the selected model on the full development set; evaluate *once* on
   the locked holdout. Report macro-F1 (primary), accuracy, per-class F1 with bootstrap CIs,
   the lighting-tercile table, and audit-computed calibration (Brier/log-loss/ECE from a
   `CalibratedClassifierCV` wrapper, with a 5-bin reliability diagram — n=89 cannot support 10
   bins, §13). The quality gate (macro-F1 ≥ 0.90, restated from the current accuracy gate) is
   evaluated on the holdout only.
6. **Stability:** repeat steps 2–5 with seeds 43 and 44 (three outer draws total); report the mean,
   SD and range of holdout macro-F1 across seeds *for every model*, not just the winner — this
   measures the split-draw variance (P56-3) that no current number captures, and it decides
   whether LogReg or SVM is kept. Expected cost: ~3× the current compute (feature extraction is
   cached; model training is seconds; the deep comparator dominates).
7. **Reporting rule:** the holdout numbers are reported once, with their seed; the inner-CV numbers
   are the selection evidence; the two are never mixed. The subset-vs-full-data confusion is
   prevented by labelling every number with its data scale in the same table.

**What this design does not fix:** label noise beyond the 26 sets (needs the agronomist review,
§2.4 item 1); same-leaf leakage if the hash grouping misses true near-duplicates (no IDs —
unfixable from this data, must be stated as a limitation); the single-device/single-state scope
(needs a second collection, §2.4 items 3–4).

## 16. Open items (Phases 9+10; P910-* are new, others carried)

| # | Item | Owner phase |
|---|---|---|
| P910-1 | **Major — REPORT.md §7.2 "LEAF BLIGHT … most often confused with ANTHRECNOSE" is wrong on the stored fig11 matrix** (LEAF → INSECT 19 > GALL 12 > HEALTHY 11 > ANTH 8) and the "two most confused classes" pair claim is wrong (LEAF–INSECT 31 cross-errors > ANTH–LEAF 20). Rewrite §§2/3/7.2 pair claims from the matrix (see §17, O-7). | Phase 12 / 22 |
| P910-2 | **Major — the seed-42 ranking does not survive a seed redraw:** SVM wins 3/5 seeds and has the higher 5-seed mean (0.6921 vs 0.6809); LogReg wins 2/5; P(LogReg beats SVM) = 0.5565 on bootstrap. The kept-model decision must be re-made on the §15 design, not defended from seed 42. | Phase 12 |
| P910-3 | **Major — test-selection optimism quantified on the corrected features** (bootstrap winner's curse mean +1.82 acc pts, p95 +8.99 pts) — the +4.19-pt winner test–CV gap sits inside the p95 tail. The §15 design (selection on val / nested CV + locked holdout) is required before any headline is presented as unbiased. | Phase 12 |
| P910-4 | **Major — lighting is a learnable shortcut, now quantified:** brightness-only rule 0.2402 full-data; P(GALL\|dark) 2.27× prior; GALL over-predicted +17 full-data / +5 subset. Raises P56-11 (Minor) to Major: the luminance-ablation / normalisation experiment (REPORT §10 item 4) must be run, not just listed. | Phase 12 |
| P910-5 | Minor — per-class CIs (§12) and audit calibration (§13) should be folded into the final notebook/report, attributed as audit-computed until the notebook produces them itself. | Phase 12 |
| P910-6 | Minor — error analysis in the project is figure-only (no off-diagonal counts); audit supplies counts (§3) and recovers the full-data matrix from fig11. Fold the counts into the report. | Phase 12 / 22 |
| P910-7 | Minor — "50 handcrafted features" wording (§§2/4/5/6) overstates the feature set while h_mean/h_std are mislabelled (C-01): 48 real features + 2 mislabelled columns until the fix is applied. | Phase 12 / 22 |
| P910-8 | Minor — "first model" wording must be narrowed to "first classical model" in §§2/4/11 (see §17, O-1/O-2/O-3). | Phase 12 / 22 |
| P910-9 | Info — demo files differ between scales (subset 2/3 ANT0009/ANT0133/ANT0187; full-data 0/3 ANT0014/ANT0026/ANT0032) — both are first-three-test-rows, both all-ANTHRECNOSE; no action, record for traceability. | Phase 12 |
| P910-10 | Info — worst-case bound covers the measured label-noise mechanism only; full-data leakage floor is uncomputable (no pHash audit on 5,507) and must be stated as an unmeasurable residual risk, not as zero. | Phase 22 |
| P910-11 | Per-class calibration breakdown (reliability per class, esp. LEAF BLIGHT/INSECT) not computed; top-bin analysis dominates the current ECE. | Phase 12 |
| OI-12 | Carried: near-duplicate pHash audit + grouped-split re-run (highest value, blocked on full-dataset access); deep comparator on the same splits; full 5-model full-data run; resolving the 26 cross-class label-noise sets (now: agronomist review, §3.4); retrieving Thakre & Chakole 2026 scores; verifying the 97% hybrid figure; CIs + repeated seeds (partly done here for all 5 models at subset scale). | Phase 12 |

## 17. Overreaching sentences in REPORT.md — quoted verbatim with section numbers

Method: every sentence below was read in the on-disk `github/REPORT.md` and is quoted exactly; the
"why it overreaches" column cites the phase record that disproves or qualifies it. README.md (86
lines) repeats none of these — checked by grep for "first model", "100% ready", "deployment" and
"leakage-free" (no matches) — so no README double-counting applies. **16 sentences.**

| # | REPORT.md location | Verbatim sentence | Why it overreaches | Corrected wording |
|---|---|---|---|---|
| O-1 | §2 Abstract | "This is the first machine-learning model built on this dataset: no prior notebook exists on it, and the published work on it (diffusion-based generative modelling and GAN augmentation) is deep learning." | "First machine-learning model" is unqualified and false: the owners' diffusion and GAN papers *are* machine-learning models on this dataset (Phase 4 §3, banned-claim #1). "No prior notebook" is true but does not imply "first model". | "This is the first classical (non-deep-learning) model built on this dataset: no prior notebook exists on it, and the published work on it is deep learning." |
| O-2 | §4 Innovation 1 | "First model on this dataset." | Same as O-1, unqualified. | "First classical model on this dataset." |
| O-3 | §11 References | "The first model built on this dataset is this project; no prior notebook exists on it." | Same as O-1, in the reference list where it reads as a bibliographic fact. | "The first classical model built on this dataset is this project; no prior notebook exists on it." |
| O-4 | §2 Abstract | "That beats the majority baseline (always predicting HEALTHY, the largest test class at 208 of 827, would score 0.2515) by about 51 points, but 90% was not honestly reachable: the six diseases overlap heavily in colour and texture, and the two most confused classes are visually close." | "90% was not honestly reachable" is stated as a fact about the task, but only classical models were ever tried — no deep model has been run on this dataset's splits (Phase 4 open item 2; P56-5). The "two most confused classes" are also unnamed here and wrong where named (§7.2): the most-confused pair is LEAF BLIGHT ↔ INSECT (31 cross-errors), not ANTHRECNOSE ↔ LEAF BLIGHT (20). | "That beats the majority baseline … by about 51 points. No classical model in the selection run came close to 90%; whether 90% is reachable on this dataset is untested, because no deep-learning model has been run on these splits." |
| O-5 | §8 Validation, honest-ceiling point 3 | "90% was not honestly reachable." | Same as O-4, as a standalone verdict sentence. The selection run it cites was the 600-image subset run for four of the five models; only LogReg has full-data scores. | "90% was not reached by any classical model tried; no deep-learning comparator has been run on these splits, so reachability is untested." |
| O-6 | §3 Gap, label-noise bullet | "26 exact-duplicate sets span more than one class label — the same image file appears under two different disease labels — so the ceiling is set partly by the labels themselves, not only by the model." | The ceiling claim overstates the mechanism's size by an order of magnitude: 26/5,507 = 0.47% of the clean set caps accuracy at 99.5%, and the expected headline effect is ~0.24 points (max 3.14) — it cannot explain a 23.5-point miss rate (§11.1). The unmeasured part of label noise (ordinary mislabelling) is not this mechanism. | "26 exact-duplicate sets span more than one class label — the same image file appears under two different disease labels — so at most 0.47% of the clean set carries an arbitrary label by this mechanism (expected headline effect ~0.2 points); the wider label-error rate is unmeasured." |
| O-7 | §7.2 Classification report | "LEAF BLIGHT is the weakest, most often confused with ANTHRECNOSE, which is also its closest neighbour in colour." | **False on the report's own stored matrix (fig11):** LEAF BLIGHT goes to INSECT 19 times, to GALL 12, to HEALTHY 11, and to ANTHRECNOSE only 8 — fourth, not first. "Closest neighbour in colour" is also unmeasured (no colour-distance computation exists). | "LEAF BLIGHT is the weakest (recall 0.5495), most often confused with INSECT DAMAGE WEBBER (19 of its 50 errors), then GALL MILDGE DAMAGE (12) and HEALTHY (11)." |
| O-8 | §7.2 Classification report | "DIEBACK is near-perfect — its low green fraction (0.059) and tiny single-leaf area (0.055) mark it clearly." | States a correlation as an explanation ("mark it clearly") without the ablation that would prove green fraction drives DIEBACK separation — and the plausible mechanism is composition (bare twig vs leaf photo), not disease signal (§3.1 item 3). | "DIEBACK is near-perfect (recall 0.9932). Its green fraction (0.059) and largest-leaf fraction (0.055) are extreme outliers among the classes, which is consistent with — but does not prove — a composition signal; no ablation isolates the cause." |
| O-9 | §7.4 Lighting robustness | "The model is clearly better on bright field photos than on dark ones — a real deployment weakness, since GALL MILDGE DAMAGE (the darkest class, 64.1% dark) is exactly the class most often photographed in poor light." | "A real deployment weakness" borrows deployment framing for a model that is not deployed and has no field trial; "exactly the class most often photographed in poor light" is circular (64.1% dark *is* the observation, not an explanation). The lighting gap itself (0.1196) is correctly measured. | "The model is clearly better on bright field photos than on dark ones (gap 0.1196) — a robustness weakness for any future field use, since GALL MILDGE DAMAGE is dark in 64.1% of its images." |
| O-10 | §8 Validation, Cross-validation | "The CV mean (0.7566) agrees with the held-out test accuracy (0.7654) within 0.009 — the model generalises across folds and to unseen images." | CV–test agreement is not independent evidence of generalisation here: the test set was used for model selection (P56-1), so the agreement is partly selection, and "unseen images" overstates a same-collection, same-device, same-orchard test set. | "The CV mean (0.7566) agrees with the held-out test accuracy (0.7654) within 0.009 on this collection; the test set was used for model selection, so this agreement is not an unbiased generalisation estimate." |
| O-11 | §9 Final Prediction Demo + Verdict | "The demo is representative of the model's weakest area, not cherry-picked: it is the first three test rows in test order, and it sits below the full-test accuracy of 0.7654 because those three rows happen to be the hardest class." | "The hardest class" is wrong: the three rows are ANTHRECNOSE (recall 0.6777, second-worst); LEAF BLIGHT (0.5495) is the hardest. The first clause is true (first three rows, not cherry-picked); the causal clause is false. | "The demo is the first three test rows in test order, not cherry-picked; all three are ANTHRECNOSE, the second-weakest class (recall 0.6777), which is why it sits below the full-test accuracy of 0.7654." |
| O-12 | §10 Future Plan, item 1 | "Rename the histogram variable so `h_mean` and `h_std` carry real hue statistics instead of the blue-channel histogram; re-run and confirm the scores do not move (the constant column currently contributes nothing)." | "Confirm the scores do not move" is now known wrong: Phase 3's corrected re-run moved the subset scores (test 0.7303 → 0.7191, CV 0.6483 → 0.6772) because the fix supplies two real features. The full-data effect is unmeasured. | "Rename the histogram variable so `h_mean` and `h_std` carry real hue statistics; re-run and report how the scores move (on the subset the fix moved test 0.7303 → 0.7191 and CV 0.6483 → 0.6772)." |
| O-13 | §2 Abstract | "50 handcrafted features are extracted per image (RGB/HSV/LAB colour moments, colour ratios, excess green, LBP uniform texture, edge density, green-mask shape, per-channel histograms), and the data are split stratified 70/15/15 (train 3,854 / val 826 / test 827)." | "50 handcrafted features" overstates the feature set: h_mean/h_std do not carry hue statistics (C-01, disclosed only in §5) — as documented, the set is 48 real features + 2 mislabelled columns. | "48 handcrafted features plus 2 mislabelled columns (h_mean/h_std, which carry blue-channel histogram statistics, not hue — see §5) are extracted per image, and the data are split stratified 70/15/15 (train 3,854 / val 826 / test 827)." |
| O-14 | §7.1 Model comparison | "Four other models (XGBoost, SVM RBF, RandomForest, ExtraTrees) were tried in the model-selection run and removed for scoring below 90% there; the final notebook keeps only LogisticRegression, so only its full-data scores are reported." | Overreach by omission: the sentence never states that the model-selection run was the 600-image subset run, so a reader takes the four models' sub-90% scores — and the comparison — as full-data results. Only LogReg has full-data scores (Phase 4 banned-claim #8). | "Four other models (XGBoost, SVM RBF, RandomForest, ExtraTrees) were tried in the 600-image subset selection run and removed for scoring below 90% there; they were never run on the full data, so only LogisticRegression's full-data scores are reported." |
| O-15 | §6 Dataset | "5,507 ready files, 0 missing values in the feature table, 0 duplicate feature rows — 100% ready" | "100% ready" conflates file-level readiness with label readiness: 26 clean-set images carry an arbitrary label (P2-4) and near-duplicates were never checked, so the dataset is 100% ready on file checks and unestablished on label checks. | "5,507 ready files, 0 missing values in the feature table, 0 duplicate feature rows — 100% ready on file-level checks; label readiness is unestablished (26 cross-class duplicate sets unresolved, near-duplicates unmeasured)." |
| O-16 | §8 Validation, honest-ceiling discussion | "What would actually move accuracy: fixing the label noise (the 26 cross-class duplicate sets), more training images for the two confused classes (ANTHRECNOSE, LEAF BLIGHT), brightness normalisation for dark field photos, and a gradient-boosted or small neural model run on the full data for comparison." | "Would actually move accuracy" asserts unmeasured effects — and the first item cannot move accuracy much: fixing the 26 sets moves the headline by at most 3.14 points and most likely ~0.2 (§11.1). The other three items are genuine future work, not measured effects. | "What might move accuracy (all untested): resolving the 26 cross-class duplicate sets (expected effect ~0.2 points), more training images for the confused classes, brightness normalisation for dark field photos, and a gradient-boosted or small neural model run on the full data for comparison." |

**Count: 16 overreaching sentences quoted verbatim.** Of these, 3 are "first model" sentences
(O-1, O-2, O-3 — the largest cluster is the novelty cluster, not a leakage cluster: this project
never claims "leakage-free"), 2 are "90% unreachable" (O-4, O-5), 2 are confusion-pair errors
(O-4's pair clause, O-7), 2 are causal attributions without the experiment (O-6, O-8), and the rest
are deployment framing (O-9), generalisation (O-10), demo (O-11), the hue-fix prediction (O-12),
feature-count (O-13), comparison-by-omission (O-14), readiness (O-15) and future-work certainty
(O-16). The abstract alone contains 3 (O-1, O-4, O-13). Every one needs rewriting in Phase 12/22 —
O-7 in particular cannot be fixed by deleting a word, because the report's central confusion story
names the wrong pair.

## 18. Phase 9+10 issue list (new in this phase)

| # | Severity | Issue |
|---|---|---|
| P910-1 | Major | REPORT.md §7.2 "LEAF BLIGHT … most often confused with ANTHRECNOSE" is false on the stored fig11 matrix (LEAF → INSECT 19 > GALL 12 > HEALTHY 11 > ANTH 8); the most-confused pair is LEAF–INSECT (31 cross-errors), not ANTH–LEAF (20). |
| P910-2 | Major | Seed-42 test ranking does not survive a seed redraw: SVM wins 3/5 seeds, higher 5-seed mean (0.6921 vs 0.6809); LogReg wins 2/5; bootstrap P(LogReg beats SVM) = 0.5565. The kept-model decision must be re-made on the §15 design. (Extends P56-2/P56-3: the win is not merely non-significant, it is not the multi-seed winner.) |
| P910-3 | Major | Test-selection optimism on the corrected features is material: bootstrap winner's curse mean +1.82 acc pts, p95 +8.99 pts; the +4.19-pt winner test–CV gap sits inside the p95 tail. |
| P910-4 | Major | Lighting is a learnable shortcut, quantified: brightness-only rule 0.2402 full-data; P(GALL\|dark) 2.27× prior; GALL over-predicted +17 full-data / +5 subset. Raises P56-11 (Minor) to Major: the luminance-ablation / normalisation experiment must be run. |
| P910-5 | Minor | No per-class CIs in the project; audit adds them (§12) — subset LEAF BLIGHT F1 CI spans 0.095–0.571; full-data LEAF BLIGHT recall CI [0.457, 0.639] (arithmetic on published counts). |
| P910-6 | Minor | No calibration in the project; audit-computed reliability bins show n=89 cannot support 10 bins (7 bins hold n ≤ 15); 5-bin ECE-5 0.0399 vs ECE-10 0.0651 for corrected LogReg. |
| P910-7 | Minor | Error analysis in the project is figure-only (no off-diagonal counts); audit supplies counts (§3) and recovers the full-data matrix from fig11. |
| P910-8 | Minor | "50 handcrafted features" stated in REPORT §§2/4/5/6 while h_mean/h_std are mislabelled (C-01): 48 real features + 2 mislabelled columns until the fix is applied. |
| P910-9 | Info | Demo files differ between scales (subset 2/3 ANT0009/ANT0133/ANT0187; full-data 0/3 ANT0014/ANT0026/ANT0032) — both first-three-test-rows, both all-ANTHRECNOSE; recorded for traceability. |
| P910-10 | Info | Worst-case bound covers the measured label-noise mechanism only; full-data leakage floor is uncomputable (no pHash audit on 5,507) and must be stated as an unmeasurable residual risk, not as zero. |

**Counts: Critical 0, Major 4 (P910-1–P910-4), Minor 4 (P910-5–P910-8), Info 2 (P910-9–P910-10).**

---
*Phases 9+10 complete. Every new number above traces to `phase9_10_results.json` (script
`phase9_10_analysis.py`, log `phase9_10_analysis.log`) or to the cited phase record; the full-data
confusion matrix in §3.1 was read from the stored figure `github/figures/fig11_confusion_matrix.png`
and cross-checked against the stored per-class precision/recall/support (TP sum 633, predicted
totals sum 827, both exact). No notebook was re-executed; no original file was modified. Subset
numbers are subset numbers throughout; the full-data headline is internally consistent only and is
not claimed as verified.*
