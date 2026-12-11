# Mango Leaf Disease Classification with Handcrafted Colour-and-Texture Features and a Classical Baseline on the 6,640-Image MangoLeafDS2025 Field-Photo Collection: A Duplicate-Audited Benchmark

## 0. Revision note (Phase 12 corrected report, 8 Dec 2026)

This is the corrected report for Project 62, written in Phase 12 of the Master Research Audit after Phases 2–11. It replaces `github/REPORT.md` (the published-run report). The original report and notebook are untouched; all corrections live in the final versions only (`working/62/final/`).

What changed, in brief: every unqualified "first model" claim now reads "first classical model"; the false "removed for scoring below 90%" selection account is replaced with the true account (selection by held-out test accuracy in the original study, no untouched holdout) and the final notebook now selects by validation macro-F1 with a nested group-aware CV + locked-holdout redesign at sample scale; fig03 and fig08 are the corrected figures; all full-data counts are labelled as the published run's stored outputs (not re-verified locally); the 5-model comparison is stated as subset-only and "LogReg wins" is downgraded to the supportable wording; the false LEAF BLIGHT → ANTHRECNOSE pair claim is corrected to LEAF BLIGHT ↔ INSECT DAMAGE WEBBER; all 16 overreaching sentences are rewritten; the licence (CC BY-SA 4.0) and both verified DOIs are added; macro-F1 leads with confidence intervals; the two `results_summary.csv` files are labelled; the lighting-shortcut risk and the test-only tercile re-cut are disclosed; all 14 Phase 7+8 Minor issues are fixed; all figures are re-exported at 300 dpi with titles, figure numbers and n.

Reading rule for this report: **every number carries its data scale in the same table or sentence.** Full-data numbers (6,640 images, 5,507 clean, test n=827) are the published Kaggle run's stored outputs — internally consistent, **not re-verified locally** (the full dataset is not on disk). Subset numbers (600-image sample, 593 clean rows, test n=89) are the only independently reproduced measurements, from the final notebook `62-final.ipynb`. The two scales are never compared as if they were the same run.

## 1. Title

**Mango Leaf Disease Classification with Handcrafted Colour-and-Texture Features and a Classical Baseline on the 6,640-Image MangoLeafDS2025 Field-Photo Collection: A Duplicate-Audited Benchmark**

Classifying mango leaf disease from field photos with handcrafted colour, texture and shape features and classical machine learning — no deep learning, no synthetic augmentation. This is a benchmarking-methods paper, not a diagnostic paper: the model sorts folder-labelled photos; it does not diagnose disease in an orchard.

## 2. Abstract

This project classifies mango leaf disease from 6,640 iPhone field photos in 6 classes (ANTHRECNOSE 886, DIEBACK 1,084, GALL MILDGE DAMAGE 635, HEALTHY 1,950, INSECT DAMAGE WEBBER 1,136, LEAF BLIGHT 949), totalling 16.959 GB. After a readability check (0 unreadable) and exact-duplicate removal by MD5 (1,133 files removed, including 26 duplicate sets spanning more than one class label), 5,507 images are ready — as recorded in the published Kaggle run's stored outputs. These full-data counts are unverified locally: the full 6,640-image dataset is not on disk, so the MD5 stage, the 0-unreadable check, the dimensions, the split counts and all model scores rest on the stored outputs plus the file listing. The listing verifies the bounds (934 ≤ 936 same-size groups; 1,133 ≤ 2,072 files inside them) and the same-size stage exactly; the MD5 grouping itself is unverified, not disproved. 50 handcrafted features are extracted per image (RGB/HSV/LAB colour moments, colour ratios, excess green, LBP uniform texture, mean gradient magnitude, green-mask shape, per-channel histograms), with h_mean/h_std corrected to true hue statistics in the final notebook, and the data are split stratified 70/15/15 (train 3,854 / val 826 / test 827). Five classical models were compared in the model-selection run, which ran on the 600-image subset only (see §7.1); only LogisticRegression (multinomial, balanced) is kept as the final model.

**Honest headline result (full-data run, published stored output, not re-verified): macro-F1 0.7413 (n = 827; per-class F1 0.59–0.98); test accuracy 0.7654 (Wilson 95% CI 0.735–0.793, arithmetic on the published counts — the underlying count is a stored output, not re-verified); train accuracy 0.7761; 3-fold CV mean 0.7566 ± 0.0094 (population std).** That beats the majority baseline (always predicting HEALTHY, the largest test class at 208 of 827, would score 0.2515) by about 51 points. No classical model in the selection run came close to 90%; whether 90% is reachable on this dataset is untested, because no deep-learning model has been run on these splits. The model is not overfit (train–test gap 0.0107) but it is underfit by the project's own check (CV below 0.80). **Model selection used the test set; no untouched holdout exists, so the test numbers are selection-influenced and the cross-validation mean is the selection-free estimate.** The final 3-sample demo scores 0 of 3 — all three demo images are ANTHRECNOSE, the second-weakest class (recall 0.6777); LEAF BLIGHT (0.5495) is the hardest — and it is reported as it ran.

**Honest headline result (subset run, independently reproduced by the final notebook): macro-F1 0.7138 (bootstrap 95% CI 0.621–0.794); test accuracy 0.7191 (Wilson 95% CI 0.618–0.802, n = 89); CV 0.6724 ± 0.0496 (sample std, ddof=1; per-fold 0.6259/0.6667/0.7246; population std 0.0405).** The subset demo scores 2 of 3. The full-data numbers are the published run's stored outputs, not re-verified locally; the subset corrected run is the only independently reproduced headline.

This is the first classical (non-deep-learning) model built on this dataset: no prior notebook exists on it, and the published work on it (diffusion-based generative modelling and GAN augmentation) is deep learning. This project is the lightweight classical counterpart: 50 handcrafted features, no neural network, no synthetic images. The labels are unverified folder labels with no agronomic ground truth, no leaf identifiers and no external validation, and the model is a research baseline for sorting photos, not a diagnostic tool. Licence: CC BY-SA 4.0 (attribution to Pankaj Thakre + share-alike). Dataset DOI: 10.34740/KAGGLE/DSV/14384560.

## 3. Gap

Mango leaf diseases are photographed in the field, not in the lab, and the gap this project measures is how far a lightweight classical model gets on real field photos:

- **No classical baseline existed for this dataset.** The dataset owners' published work (Thakre & Chakole 2026) uses diffusion-based generative modelling with colour-space integration and deep classifiers, and their follow-up (CBAM-LeafGAN) uses StyleGAN3 synthetic augmentation across 23 deep architectures. Nobody had reported what 50 handcrafted features and a plain classifier score on the same 6,640 images.
- **The classes are visually close.** Mean RGB values differ by only a few points between most classes (green means 169.7–181.3); the strongest single signal is colour variation (permutation importance a_std 0.2904 full-data / 0.2404 subset corrected), not a disease-specific marker. LEAF BLIGHT and INSECT DAMAGE WEBBER in particular confuse the model both ways (31 cross-errors, the most-confused pair).
- **Field lighting varies.** 1,836 images are dark and 1,836 are bright by luminance tercile, and GALL MILDGE DAMAGE is dark in 64.1% of its images while DIEBACK is bright in 47.6% — so a model that only learns brightness would fail on the dark classes. The project measures accuracy by brightness tercile to check exactly that. Brightness is class-correlated in this collection, so the model has the opportunity to use it as a shortcut; the error pattern is consistent with that, and the luminance-drop experiment (§7.4) tests it directly.
- **The data carry label noise.** 26 exact-duplicate sets span more than one class label — the same image file appears under two different disease labels — so at most 0.47% of the clean set carries an arbitrary label by this mechanism (expected headline effect ~0.2 points, worst case 3.14 points); the wider label-error rate is unmeasured.

## 4. Innovation

The project does four things that had not been done on this dataset before:

1. **First classical model on this dataset.** No prior notebook exists on it. The published work is deep learning with generative augmentation; this is the first classical model trained and honestly evaluated on these images.
2. **A different model family, deliberately.** 50 handcrafted features (colour moments in RGB, HSV and LAB; colour ratios and excess green; LBP uniform texture; mean gradient magnitude; green-mask shape; per-channel histograms) with classical classifiers — no neural network, no synthetic images, no pretrained weights. Feature extraction runs at about 0.25 seconds per image on CPU. In the final notebook the h_mean/h_std columns carry true hue statistics (the original notebook's hue columns were mislabelled — see §5).
3. **Duplicate and label-noise detection nobody had reported.** Exact duplicates by MD5: 934 duplicate sets, 1,133 files beyond the first copy, and 26 sets spanning more than one class — the same photo filed under two disease labels (as recorded in the published run's stored outputs; the MD5 stage itself is unverified locally). All 1,133 duplicates are removed before training, and the cross-class sets are reported as label noise. The label-noise worst-case floor for the full-data headline is 0.7340 accuracy / 0.6941 macro-F1 (audit-computed, §8).
4. **New analyses on this dataset.** Accuracy by field-lighting tercile (dark 0.7246, normal 0.7273, bright 0.8442 — a 0.1196 gap), per-class confusion (DIEBACK recall 0.9932 vs LEAF BLIGHT recall 0.5495; most-confused pair LEAF BLIGHT ↔ INSECT DAMAGE WEBBER, 31 cross-errors), and class-imbalance handling with balanced class weights (largest class HEALTHY 1,950 vs smallest GALL MILDGE DAMAGE 635, ratio 3.07).

## 5. Methodology

All steps are in the final notebook, in order, with no markdown cells and no comments — the code and its printed outputs are the record. The final notebook (`62-final.ipynb`, 40 code cells) is built from the corrected notebook (`62-corrected.ipynb`, 31 cells), which fixed the hue defect, the file-size count column and the two warnings.

1. **Load and inspect.** Find the dataset root (the loader tries the Kaggle input mounts first — `/kaggle/input/mangoleafds2025/original_dataset`, then `/kaggle/input/datasets/pankajsthakre/mangoleafds2025/original_dataset` — then `data/original_dataset`, then `data/sample`, then a recursive glob), print the class folders, and build the inventory: 6,640 image files, counts per class, total size 16.959 GB. (Stored-output counts; the local run uses the 600-image sample.)
2. **Check counts against the published counts.** Found vs published per class: 886, 1,084, 635, 1,950, 1,136, 949 — all match. Largest class HEALTHY 1,950, smallest GALL MILDGE DAMAGE 635, imbalance ratio 3.07, healthy share 0.2937.
3. **Check file sizes.** Per-class mean file size 2.37–2.75 MB; overall mean 2.55 MB, min 0.05 MB, max 4.5 MB. (The original notebook divided the count column by 1e6 too, printing 0.0 counts; the corrected and final notebooks scale only the byte columns.)
4. **Check image dimensions.** Mean 3146.51 × 3414.43 pixels; 90 distinct width × height pairs; most common sizes (2268, 4032): 2,942, (4032, 3024): 2,163, (4032, 2268): 703; 0 zero-size headers.
5. **Check readability.** Open every file header: 0 unreadable, 6,640 kept. (Stored-output claim; verified exactly on the 600-image sample: 0 unreadable of 600.)
6. **Check exact duplicates.** Group by file size (936 same-size groups, 2,072 files inside them), then MD5: 934 exact duplicate sets, 1,133 files beyond the first copy, 26 sets spanning more than one class. The 1,133 duplicates are removed; 5,507 files remain. (Stored-output counts; the same-size stage is verified exactly against the file listing, the MD5 grouping itself is unverified locally. On the sample the audit verified exactly: 7 sets / 7 files / 0 cross-class. The dedup survivor is the lexicographically-first path — an arbitrary label choice for the 26 cross-class sets.)
7. **Extract 50 handcrafted features per image.** Each image is resized to 128 × 128 and reduced to: RGB/HSV/LAB channel means and standard deviations (18), green/red and blue/red ratios plus excess green (3), luminance mean and std (2), green fraction, largest green-component fraction and component count (3), edge mean and edge fraction (2), 10 LBP uniform-pattern bins, and 12 per-channel histogram bins (4 per channel × 3 channels). Feature extraction is cached to `features.csv` with an MD5 cache key over the file list; in the final notebook the key also hashes the extractor source, so a code fix invalidates a stale cache. Load failures: 0.
8. **Show one sample image per class** and check the feature table head (5,507 rows, 54 columns: 50 features plus file, path, label, size_bytes — full-data run; 593 rows in the subset run).
9. **EDA, per feature group (12 cells total).** RGB means, HSV means, LAB means, luminance, colour ratios, green fraction, LBP texture, edge density, green-mask shape, brightness bins, and the feature-correlation heatmap — each printed as a per-class table with the highest/lowest class called out; 8 of the 12 cells also produce a figure (LAB, colour ratios, green-mask shape and brightness bins print tables only, with no figure).
10. **Readiness check.** Files found at start 6,640; unreadable removed 0; exact duplicates removed 1,133; load failures removed 0; ready files 5,507; missing values in the feature table 0; duplicate feature rows 0; all 6 classes present; dataset 100% ready on file-level checks; label readiness is unestablished (26 cross-class duplicate sets unresolved, near-duplicates unmeasured).
11. **Split.** Stratified 70/15/15 with seed 42: train 3,854, val 826, test 827; per-class counts recorded; train/val, train/test and val/test overlap all 0. Subset run: train 415 / val 89 / test 89.
12. **Train.** LogisticRegression (multinomial, balanced, lbfgs, max_iter 1000) on standardised features. In the original study the scaler was fit on the full training set before CV (each fold's scaler statistics included the held-out fold; effect quantified negligible, ≤ 0.72 points); in the final notebook the scaler is inside a `Pipeline` for cross-validation, so each fold scales from its own training folds only. Five classical models were compared in the model-selection run, which ran on the 600-image subset (see §7.1). The model was selected by held-out test accuracy (work notebook cell 28); the regularisation fix was triggered by the train–test gap (cell 30); and the quality gate was evaluated on test. There is no untouched holdout for the selected model anywhere in the original study, and the validation split (n=89) was never used for any decision. The reported test numbers are therefore selection-influenced. The mitigating fact is that selection by cross-validation would pick the same winner on the original features (CV ranking LogReg 0.6483 > XGBoost 0.6314 > SVM 0.6243 > RandomForest 0.6193 > ExtraTrees 0.6025), so selection did not change which model was kept on the original features; it inflates how good the kept model looks. A bootstrap winner's-curse estimate (audit-computed, 2,000 resamples) puts the expected inflation at +0.30 accuracy points on the original features and +1.82 points on the corrected features (95th percentile +8.99). The selection-free estimate for the fixed settings is the CV mean (0.7566 full-data / 0.6724 subset final-notebook, sample std). The final notebook selects by validation macro-F1 instead, and adds the nested group-aware CV + locked-holdout redesign (§5.19).
13. **Save results.** The kept model's train accuracy, CV mean and std, test accuracy and test macro-F1 are written to `results_summary.csv` (see §12 for which file is which run).
14. **Learning curve.** Train and CV accuracy at 5 training sizes (513, 1,027, 1,541, 2,055, 2,569 full-data; 55–276 subset).
15. **Confusion and classification report.** Full classification report on the 827 test images (full-data) / 89 test images (subset), confusion matrix, and the lowest/highest recall classes. Confusion counts are tabulated in §7.2 (they were figure-only before).
16. **Lighting robustness.** Test accuracy by brightness tercile (dark / normal / bright) and the bright-minus-dark gap. The §7.4 terciles are re-cut on the test set only, while §6's brightness bins use full-set terciles — "dark" in §7.4 is not the same brightness range as "dark" in §6.
17. **Permutation importance and quality gate.** Top 15 features by permutation importance on the test set; then the quality gate: test accuracy, CV mean and std, train–test gap, test macro-F1, the 90% check (restated in macro-F1 terms: no model reaches macro-F1 0.90 on either scale), and the overfit and underfit verdicts.
18. **Final demo.** The best model predicts the first three test images, with the predicted and true label and a CORRECT/WRONG verdict printed next to each.
19. **Validation redesign (final notebook only, sample scale).** (a) Perceptual-hash audit: pHash (with dHash/aHash) over the 593 clean sample images, near-duplicates grouped at Hamming ≤ 4 by transitive closure. Found 6 near-duplicate pairs (3 crossing the train/val/test split), 6 groups of size > 1, largest group size 2, 12 images in groups (2.02% of the sample); the full-data audit on 5,507 images stays blocked and the full-data leakage floor uncomputable. (b) Nested group-aware CV with a locked holdout, seeds 42/43/44: outer 80/20 group-aware stratified split (class-share check: reject the draw if any class's holdout share differs from its overall share by > 3 points), inner 3-fold group-aware CV over the development set only, all five models, selection by inner-CV macro-F1, scaler inside a `Pipeline`, refit on the development set, evaluate once on the locked holdout; holdout macro-F1 mean/SD/range reported for every model. Inner CV selects LogisticRegression at all three seeds; locked-holdout macro-F1 means: LogReg 0.6579 ± 0.029, SVM 0.6163 ± 0.0519, RF 0.5928 ± 0.0452, XGB 0.5878 ± 0.0652, ET 0.5967 ± 0.0416 (holdout n=119 per seed). (c) Repeated seeds 42/43/44 for all five models on the seed splits. 3-seed test-accuracy means: LogReg 0.6816, SVM 0.6966 (highest), RF 0.6592, XGB 0.6704, ET 0.6629; the seed winner changes every time (LogReg 42, SVM 43, XGB 44). (d) Ablation and luminance-drop arm (§7.4, §7.5). (e) Deep comparator: NOT DONE — torch is not installed in this environment (see §10 item 6). The full-data pHash audit and full-data 5-model run remain blocked on dataset access (the full 6,640-image dataset is not on disk and must not be downloaded under the small-files-only rule); the redesign results below are therefore subset results, labelled as such, and the full-data headline stays a stored output.

**Known defect, disclosed here (found while staging, fixed in the corrected and final notebooks).** The `h_mean` and `h_std` feature columns did not carry hue statistics in the original notebook: in the extraction code the variable `hh` was reused for the per-channel histogram loop before the feature dictionary was built, so `h_mean` was the mean of the blue-channel histogram bins — a constant 4096.0 for every image (128 × 128 pixels / 4 bins) — and `h_std` was that histogram's spread, mislabelled as hue. Saturation, value, LAB, and every other feature are unaffected. The constant column contributes nothing after standardisation, so the original scores are what they are. The HSV findings in this report therefore use only saturation and value for the original run; the corrected and final notebooks rename the histogram variable so `h_mean`/`h_std` carry true hue statistics (corrected subset h_mean range 0.095–0.577; per-class hue means 0.329–0.365). The fix supplies two real features, so the scores move on re-run (§10 item 1).

## 6. Dataset

| Item | Value |
|---|---|
| Images | 6,640 files, 16.959 GB total; iPhone 14 field photos, updated 2026-01-03 (about 11 months before this build) |
| Classes | ANTHRECNOSE 886; DIEBACK 1,084; GALL MILDGE DAMAGE 635; HEALTHY 1,950; INSECT DAMAGE WEBBER 1,136; LEAF BLIGHT 949 |
| Folder names | Misspelled by the publisher (ANTHRECNOSE, GALL MILDGE DAMAGE) — the loader uses the exact names |
| File sizes | Overall mean 2.55 MB, min 0.05 MB, max 4.5 MB; per-class means 2.60 / 2.57 / 2.37 / 2.46 / 2.60 / 2.75 MB |
| Dimensions | Mean 3146.51 × 3414.43 px; 90 distinct width × height pairs; most common (2268, 4032): 2,942, (4032, 3024): 2,163, (4032, 2268): 703 |
| Unreadable | 0 files (stored-output claim; verified exactly on the 600-image sample) |
| Exact duplicates | 934 sets by MD5; 1,133 files beyond the first copy; 26 sets spanning more than one class label (stored-output claim; the same-size stage is verified exactly against the file listing) |
| After cleaning | 5,507 ready files, 0 missing values in the feature table, 0 duplicate feature rows — 100% ready on file-level checks; label readiness is unestablished (26 cross-class duplicate sets unresolved, near-duplicates unmeasured) |
| Split | Stratified 70/15/15, seed 42: train 3,854 / val 826 / test 827; zero overlap between splits |
| Features | 50 handcrafted features per image (54 columns with file, path, label, size_bytes), with h_mean/h_std corrected to true hue statistics in the final notebook |
| Prior work | Zero notebooks on this dataset; dataset owners' papers use diffusion-based generative modelling and GAN augmentation with deep classifiers |
| Licence | CC BY-SA 4.0 (Kaggle dataset metadata, confirmed via the Kaggle API record and `data/download.log`; attribution to Pankaj Thakre + share-alike). This supersedes the earlier "no licence listed" note in SURVEY_NOTES.md, which is wrong. |
| Dataset DOI | 10.34740/KAGGLE/DSV/14384560 |

All full-data counts in this section are the published run's stored outputs (see the reading rule in §0). The sample-scale equivalents verified exactly in the audit are: 600 images (100/class), 7 exact-duplicate sets / 7 files / 0 cross-class, 0 unreadable, 593 clean rows.

Per-class counts (found = published, all match):

| Class | Found | Published | Match |
|---|---|---|---|
| ANTHRECNOSE | 886 | 886 | True |
| DIEBACK | 1,084 | 1,084 | True |
| GALL MILDGE DAMAGE | 635 | 635 | True |
| HEALTHY | 1,950 | 1,950 | True |
| INSECT DAMAGE WEBBER | 1,136 | 1,136 | True |
| LEAF BLIGHT | 949 | 949 | True |

Split counts per class:

| Class | Train | Val | Test |
|---|---|---|---|
| ANTHRECNOSE | 567 | 122 | 121 |
| DIEBACK | 680 | 146 | 146 |
| GALL MILDGE DAMAGE | 435 | 93 | 93 |
| HEALTHY | 968 | 207 | 208 |
| INSECT DAMAGE WEBBER | 686 | 147 | 148 |
| LEAF BLIGHT | 518 | 111 | 111 |
| **Total** | **3,854** | **826** | **827** |

Mean RGB values per class:

| Class | R mean | G mean | B mean |
|---|---|---|---|
| ANTHRECNOSE | 176.0 | 178.2 | 155.5 |
| DIEBACK | 176.7 | 177.0 | 176.0 |
| GALL MILDGE DAMAGE | 160.5 | 169.7 | 149.6 |
| HEALTHY | 174.8 | 181.3 | 169.9 |
| INSECT DAMAGE WEBBER | 168.9 | 174.6 | 164.1 |
| LEAF BLIGHT | 168.0 | 172.4 | 158.3 |

Highest green mean: HEALTHY 181.3. Lowest green mean: GALL MILDGE DAMAGE 169.7. The classes sit within a few points of each other in every channel — colour alone does not separate them.

Figure 1 — One sample image per class (n=5,507 full-data run; n=593 subset run).

![Sample images, one per class](figures/fig01_sample_images.png)

Figure 2 — Mean RGB channel values per class (n=5,507 full-data run; n=593 subset run).

![RGB channel means per class](figures/fig02_rgb_means.png)

Mean saturation and value per class (hue mean/std are not reported for the original run: see the disclosed defect in section 5):

| Class | S mean | V mean |
|---|---|---|
| ANTHRECNOSE | 0.201 | 0.709 |
| DIEBACK | 0.084 | 0.714 |
| GALL MILDGE DAMAGE | 0.246 | 0.679 |
| HEALTHY | 0.160 | 0.724 |
| INSECT DAMAGE WEBBER | 0.155 | 0.694 |
| LEAF BLIGHT | 0.187 | 0.691 |

Highest saturation: GALL MILDGE DAMAGE 0.246. Lowest value (darkest): GALL MILDGE DAMAGE 0.679.

Corrected hue means (final notebook, subset run, n=593): ANTHRECNOSE 0.329, DIEBACK 0.354, GALL MILDGE DAMAGE 0.336, HEALTHY 0.365, INSECT DAMAGE WEBBER 0.356, LEAF BLIGHT 0.337 — hue separates the classes weakly (max spread 0.036), and neither hue feature enters the corrected top-15 permutation importances.

Figure 3 — Mean HSV values per class (n=5,507 full-data run; n=593 subset run). Corrected figure: the original run's H bars (4096) were the blue-channel histogram mean, not hue (see §5). S/V bars unchanged.

![HSV means per class](figures/fig03_hsv_means.png)

Mean LAB values per class (full-data run):

| Class | L* mean | a* mean | b* mean |
|---|---|---|---|
| ANTHRECNOSE | 71.65 | -3.84 | 11.20 |
| DIEBACK | 71.76 | 0.04 | 0.76 |
| GALL MILDGE DAMAGE | 67.71 | -6.40 | 9.65 |
| HEALTHY | 72.63 | -4.07 | 5.24 |
| INSECT DAMAGE WEBBER | 70.01 | -3.84 | 5.06 |
| LEAF BLIGHT | 69.30 | -3.68 | 7.05 |

Highest a* (green to red): DIEBACK 0.04. Lowest a* (most green): GALL MILDGE DAMAGE -6.40. Highest b* (blue to yellow): ANTHRECNOSE 11.20. Lightest (L*): HEALTHY 72.63. Darkest (L*): GALL MILDGE DAMAGE 67.71.

Luminance, colour ratios, green fraction, texture, edges and shape per class:

| Class | Luminance mean | Green/red | Excess green | Green fraction | Mean gradient magnitude | Largest leaf frac | Components |
|---|---|---|---|---|---|---|---|
| ANTHRECNOSE | 175.0 | 1.014 | 0.098 | 0.259 | 5.504 | 0.256 | 5.1 |
| DIEBACK | 176.8 | 1.002 | 0.005 | 0.059 | 4.788 | 0.055 | 12.9 |
| GALL MILDGE DAMAGE | 164.6 | 1.061 | 0.115 | 0.302 | 7.076 | 0.297 | 12.1 |
| HEALTHY | 178.1 | 1.039 | 0.070 | 0.166 | 4.581 | 0.163 | 7.2 |
| INSECT DAMAGE WEBBER | 171.7 | 1.035 | 0.064 | 0.176 | 5.733 | 0.170 | 19.0 |
| LEAF BLIGHT | 169.5 | 1.027 | 0.073 | 0.222 | 6.153 | 0.213 | 16.3 |

Overall luminance mean 173.6, std 14.1; darkest image 81.5, brightest 247.5. GALL MILDGE DAMAGE is the most distinctive class on these measures (darkest, greenest, most edges, largest single leaf area); DIEBACK is the least green (green fraction 0.059) with the smallest single leaf area (0.055); INSECT DAMAGE WEBBER is the most fragmented (19.0 components). Images with green fraction below 0.2: 3,330 of 5,507. The true edge fractions are 0.062 / 0.044 / 0.086 / 0.042 / 0.063 / 0.074 (the "mean gradient magnitude" column above is `edge_mean`, not the edge fraction).

Figure 4 — Brightness per class (n=5,507 full-data run; n=593 subset run).

![Brightness per class](figures/fig04_brightness_hist.png)

Figure 5 — Green fraction per class (n=5,507 full-data run; n=593 subset run).

![Green fraction per class](figures/fig05_green_fraction.png)

Figure 6 — LBP texture histograms per class (n=5,507 full-data run; n=593 subset run).

![LBP texture histograms per class](figures/fig06_lbp_hist.png)

Figure 7 — Mean gradient magnitude per class (n=5,507 full-data run; n=593 subset run).

![Edge density per class](figures/fig07_edge_density.png)

Brightness bins (luminance terciles) per class — GALL MILDGE DAMAGE is dark in 64.1% of its images, DIEBACK bright in 47.6%:

| Class | Dark | Normal | Bright | Dark share | Bright share |
|---|---|---|---|---|---|
| ANTHRECNOSE | 214 | 265 | 331 | 0.264 | 0.409 |
| DIEBACK | 195 | 314 | 463 | 0.201 | 0.476 |
| GALL MILDGE DAMAGE | 398 | 176 | 47 | 0.641 | 0.076 |
| HEALTHY | 341 | 462 | 580 | 0.247 | 0.419 |
| INSECT DAMAGE WEBBER | 392 | 356 | 233 | 0.400 | 0.238 |
| LEAF BLIGHT | 296 | 262 | 182 | 0.400 | 0.246 |

Overall dark images: 1,836. Overall bright images: 1,836.

Strongest feature-pair correlations:

| Feature 1 | Feature 2 | Correlation |
|---|---|---|
| lum_mean | L_mean | 0.996 |
| L_mean | g_mean | 0.994 |
| green_frac | largest_frac | 0.994 |
| L_std | g_std | 0.989 |

Luminance and L* are near-identical measures (0.996), and green fraction and largest leaf fraction measure almost the same thing (0.994) — the feature set carries redundancy, which the regularised linear model handles but a leaner set could drop.

Figure 8 — Strongest feature-pair correlations (n=5,507 full-data run; n=593 subset run). Corrected figure: the original run's `h_mean` row and column were a blank NaN cross (the constant column correlates with nothing); the corrected figure is fully populated with a complete diagonal.

![Strongest feature-pair correlations](figures/fig08_correlation_heatmap.png)

## 7. Results

### 7.1 Model comparison

**Full-data run (published stored output, not re-verified):**

| Model | Train Acc | CV mean ± std | Test Acc | Test macro-F1 |
|---|---|---|---|---|
| **LogisticRegression (multinomial, balanced)** | **0.7761** | **0.7566 ± 0.0094 (population std)** | **0.7654** | **0.7413** |

Only LogisticRegression has full-data scores. The other four models were never run on the full data, so no full-data ranking exists. A classifier that always predicted HEALTHY, the largest test class (208 of 827), would score 0.2515 — the model beats that by about 51 points. The reported full-data "±" is the NumPy population std (ddof=0); per-fold CV scores were not printed by the original notebook.

**Subset run, corrected features, seed-42 split (final notebook, independently reproduced; train n=415, val n=89, test n=89):**

| Model | Train | CV mean ± std (sample) | CV per-fold | Val | Val macro-F1 | Test | Test macro-F1 | Wilson 95% CI (test) |
|---|---|---|---|---|---|---|---|---|
| LogisticRegression (multinomial, balanced) | 0.8096 | 0.6724 ± 0.0496 | 0.6259 / 0.6667 / 0.7246 | 0.6629 | 0.6613 | 0.7191 | 0.7138 | 0.618–0.802 |
| SVM RBF | 0.9663 | 0.6194 ± 0.0607 | 0.5540 / 0.6304 / 0.6739 | 0.6517 | 0.6553 | 0.7079 | 0.6978 | 0.606–0.792 |
| RandomForest | 1.0000 | 0.6241 ± 0.0306 | 0.6043 / 0.6087 / 0.6594 | 0.6067 | 0.6045 | 0.6629 | 0.6524 | 0.560–0.753 |
| XGBoost | 1.0000 | 0.6338 ± 0.0206 | 0.6115 / 0.6377 / 0.6522 | 0.6742 | 0.6736 | 0.6629 | 0.6533 | 0.560–0.753 |
| ExtraTrees | 1.0000 | 0.6170 ± 0.0423 | 0.5683 / 0.6377 / 0.6449 | 0.6629 | 0.6575 | 0.6517 | 0.6389 | 0.548–0.743 |

CV "±" here is the sample std (ddof=1); the population std is smaller (LogReg 0.0405). The three tree models memorise train perfectly (1.0000) and score worse on test. Calibration (test, 5 bins — n=89 cannot support 10 bins): LogReg log-loss 0.8139, Brier 0.3897, ECE-5 0.0399; XGBoost log-loss 0.8580, Brier 0.4348, ECE-5 0.1383 (overconfident); RandomForest ECE-5 0.1609; ExtraTrees ECE-5 0.1106; SVM has no probabilities (`probability=False`), so no calibration is computable for it.

Five classical models were compared in the model-selection run, which ran on the 600-image subset only (test n=89): LogisticRegression 0.7303 (original features) / 0.7191 (corrected features), XGBoost 0.6517 / 0.6629, SVM RBF 0.6404 / 0.7079, RandomForest 0.6404 / 0.6629, ExtraTrees 0.6292 / 0.6517. LogisticRegression has the highest point estimate among the five subset models. The win over the next-best model is not statistically significant (McNemar p=0.146 original vs XGBoost; p=1.00 corrected vs SVM; after Bonferroni correction no pairwise difference is significant), and across five seeds LogisticRegression wins 2/5 while SVM wins 3/5 with the higher 5-seed mean (0.6921 vs 0.6809) — "highest point estimate on the seed-42 test split" is the strongest supportable wording. McNemar details (corrected features, subset test n=89, exact binomial p): LogReg vs SVM (next-best) 8 vs 7, p=1.0000; vs XGBoost 11 vs 6, p=0.3323; vs RandomForest 11 vs 6, p=0.3323; vs ExtraTrees 12 vs 6, p=0.2379 — none significant, including after Bonferroni correction (α=0.0125).

**Validation selection (final notebook):** the model is selected by validation macro-F1, not test accuracy. The validation-selected model is XGBoost (val macro-F1 0.6736, val accuracy 0.6742), ahead of LogisticRegression (0.6613), ExtraTrees (0.6575), SVM (0.6553) and RandomForest (0.6045) — on n=89, that ordering is itself within noise, and the final notebook reports it as such rather than as a new "winner". The kept final model is LogisticRegression (multinomial, balanced) — the best honest model; no model reached 90% accuracy on test in any run in this notebook, and the quality gate is restated in macro-F1 terms (no model reaches macro-F1 0.90 on either scale).

**Repeated seeds (final notebook, all five models, seeds 42/43/44, fixed row order):** test accuracy by seed — LogReg 0.7191 / 0.6404 / 0.6854 (mean 0.6816, sample SD 0.0395, range 0.6404–0.7191); SVM 0.7079 / 0.6966 / 0.6854 (mean 0.6966, SD 0.0113, range 0.6854–0.7079); RandomForest 0.6517 / 0.6629 / 0.6629 (mean 0.6592); XGBoost 0.6742 / 0.6404 / 0.6966 (mean 0.6704); ExtraTrees 0.6404 / 0.6742 / 0.6742 (mean 0.6629). Macro-F1 means: LogReg 0.6759, SVM 0.6894, RandomForest 0.6514, XGBoost 0.6664, ExtraTrees 0.6576. The seed winner changes every time (LogReg at 42, SVM at 43, XGBoost at 44); SVM has the highest 3-seed mean. The seed-42 tree rows in this table differ from the same-configuration rows in the 5-model comparison cell by one test image each (RF 0.6517 vs 0.6629, XGB 0.6742 vs 0.6629, ET 0.6404 vs 0.6517) while LogReg and SVM reproduce exactly. The cause was verified, not assumed: the 5-model cell fits on the boolean-mask rows (ascending order) while the repeated-seeds cell fits on `train_test_split`'s shuffled index order — same row set, different order — and the tree builders are sensitive to row order (tie-breaking on the quantised features). The difference reproduces identically in every re-execution of the notebook, so it is deterministic row-order sensitivity, not run-to-run noise; it is itself a measure of the ranking's fragility, since one image is 1.1 points of test accuracy.

**Nested group-aware CV + locked holdout (final notebook, sample scale, §5.19):** the inner CV selects LogisticRegression at all three seeds (inner-CV macro-F1 0.6622 / 0.6788 / 0.6821, mean 0.6744). Selection-free locked-holdout macro-F1 means (n=119 per seed, 587 pHash groups, max class-share drift 0.56 points): LogisticRegression 0.6579 ± 0.029 (range 0.6335–0.6900, accuracy mean 0.6695); SVM 0.6163 ± 0.0519; RandomForest 0.5928 ± 0.0452; XGBoost 0.5878 ± 0.0652; ExtraTrees 0.5967 ± 0.0416. The nested estimate (0.6579) sits below the seed-42 test estimate (0.7138), which is the size of the selection optimism the redesign removes. The holdout was touched once per seed for evaluation only; selection used the inner CV on the development set. At full-data scale the redesign is untested (dataset not on disk).

Figure 9 — Five-model comparison, subset run only (test n=89). The other four models were never run on the full data, so no full-data ranking exists.

![Five-model comparison, subset run only](figures/fig09_model_comparison.png)

### 7.2 Classification report (LogisticRegression, test set)

**Full-data run (published stored output, not re-verified; per-class CIs are arithmetic on the published counts):**

| Class | Precision | Recall | F1-score | Support | Recall 95% CI | Precision 95% CI |
|---|---|---|---|---|---|---|
| ANTHRECNOSE | 0.7130 | 0.6777 | 0.6949 | 121 | 0.590–0.754 | 0.625–0.788 |
| DIEBACK | 0.9732 | 0.9932 | 0.9831 | 146 | 0.962–0.999 | 0.933–0.990 |
| GALL MILDGE DAMAGE | 0.6182 | 0.7312 | 0.6700 | 93 | 0.633–0.811 | 0.525–0.704 |
| HEALTHY | 0.8447 | 0.8894 | 0.8665 | 208 | 0.840–0.925 | 0.791–0.887 |
| INSECT DAMAGE WEBBER | 0.6619 | 0.6216 | 0.6411 | 148 | 0.541–0.696 | 0.580–0.735 |
| LEAF BLIGHT | 0.6421 | 0.5495 | 0.5922 | 111 | 0.457–0.639 | 0.542–0.731 |
| **Accuracy** | | | **0.7654** | **827** | | |
| **Macro avg** | **0.7422** | **0.7438** | **0.7413** | **827** | | |
| **Weighted avg** | **0.7627** | **0.7654** | **0.7627** | **827** | | |

Lowest recall class: LEAF BLIGHT 0.5495. Highest recall class: DIEBACK 0.9932. DIEBACK is near-perfect (recall 0.9932). Its green fraction (0.059) and largest-leaf fraction (0.055) are extreme outliers among the classes, which is consistent with — but does not prove — a composition signal (bare twig/branch vs leaf photo); no ablation isolates the cause. LEAF BLIGHT is the weakest (recall 0.5495), most often confused with INSECT DAMAGE WEBBER (19 of its 50 errors), then GALL MILDGE DAMAGE (12) and HEALTHY (11); ANTHRECNOSE accounts for only 8 of its errors. The most-confused pair in the whole matrix is LEAF BLIGHT ↔ INSECT DAMAGE WEBBER (19 + 12 = 31 cross-errors), not ANTHRECNOSE ↔ LEAF BLIGHT (12 + 8 = 20).

**Full-data confusion counts (test, n=827; rows = true, columns = predicted):**

| True \ Predicted | ANTH | DIEBACK | GALL | HEALTHY | INSECT | LEAF BLIGHT | Errors |
|---|---|---|---|---|---|---|---|
| ANTHRECNOSE (121) | **82** | 0 | 14 | 5 | 8 | 12 | 39 |
| DIEBACK (146) | 0 | **145** | 0 | 0 | 0 | 1 | 1 |
| GALL MILDGE DAMAGE (93) | 10 | 0 | **68** | 1 | 11 | 3 | 25 |
| HEALTHY (208) | 5 | 0 | 3 | **185** | 9 | 6 | 23 |
| INSECT DAMAGE WEBBER (148) | 10 | 4 | 13 | 17 | **92** | 12 | 56 |
| LEAF BLIGHT (111) | 8 | 0 | 12 | 11 | 19 | **61** | 50 |

Largest single off-diagonal cells: LEAF BLIGHT → INSECT 19; INSECT → HEALTHY 17; ANTHRECNOSE → GALL 14. Error absorption (predicted − support): GALL +17 (over-predicted), HEALTHY +11, DIEBACK +3, while LEAF BLIGHT −16 (under-predicted), INSECT −9, ANTHRECNOSE −6. 34/827 test images (4.1%) are diseased leaves the model calls healthy.

**Subset run, corrected features (final notebook, n=89; per-class CIs are Wilson / bootstrap):**

| Class | Precision | Recall | F1-score | Support | Recall 95% CI | F1 95% CI (bootstrap) |
|---|---|---|---|---|---|---|
| ANTHRECNOSE | 0.7333 | 0.7333 | 0.7333 | 15 | 0.481–0.891 | 0.500–0.889 |
| DIEBACK | 1.0000 | 1.0000 | 1.0000 | 15 | 0.796–1.000 | 1.000–1.000 |
| GALL MILDGE DAMAGE | 0.6000 | 0.8000 | 0.6857 | 15 | 0.548–0.930 | 0.471–0.842 |
| HEALTHY | 0.8667 | 0.8667 | 0.8667 | 15 | 0.621–0.963 | 0.700–0.971 |
| INSECT DAMAGE WEBBER | 0.7273 | 0.5714 | 0.6400 | 14 | 0.326–0.786 | 0.375–0.833 |
| LEAF BLIGHT | 0.3846 | 0.3333 | 0.3571 | 15 | 0.152–0.583 | 0.095–0.571 |
| **Accuracy** | | | **0.7191** | **89** | | |
| **Macro avg** | | | **0.7138** | **89** | | |

**Subset confusion counts (corrected, test, n=89):**

| True \ Predicted | ANTH | DIEBACK | GALL | HEALTHY | INSECT | LEAF BLIGHT | Errors |
|---|---|---|---|---|---|---|---|
| ANTHRECNOSE (15) | **11** | 0 | 2 | 0 | 0 | 2 | 4 |
| DIEBACK (15) | 0 | **15** | 0 | 0 | 0 | 0 | 0 |
| GALL MILDGE DAMAGE (15) | 2 | 0 | **12** | 0 | 0 | 1 | 3 |
| HEALTHY (15) | 0 | 0 | 0 | **13** | 0 | 2 | 2 |
| INSECT DAMAGE WEBBER (14) | 1 | 0 | 2 | 0 | **8** | 3 | 6 |
| LEAF BLIGHT (15) | 1 | 0 | 4 | 2 | 3 | **5** | 10 |

Largest cells: LEAF BLIGHT → GALL 4; INSECT → LEAF BLIGHT 3; LEAF BLIGHT → INSECT 3. Error absorption: GALL +5, LEAF BLIGHT −2, INSECT −3 — the same direction as full-data (GALL over-predicted, hard classes under-predicted). On n=15 per class, one image is 6.7 points of recall, and the subset cannot resolve which pair is largest — so the subset neither confirms nor refutes the full-data pair ranking.

Figure 11 — Confusion matrix, LogisticRegression (test n=827 full-data run; n=89 subset run).

![Confusion matrix](figures/fig11_confusion_matrix.png)

### 7.3 Learning curve (LogisticRegression)

**Full-data run (stored output):**

| Train size | Train acc | CV acc |
|---|---|---|
| 513 | 0.9961 | 0.3194 |
| 1,027 | 0.9325 | 0.3967 |
| 1,541 | 0.9185 | 0.6131 |
| 2,055 | 0.8654 | 0.7063 |
| 2,569 | 0.7781 | 0.7561 |

Training accuracy falls and CV accuracy rises steeply with more data, and they meet near 0.76–0.78 — the signature of an underfit model that still gains from more data, not of a model that has memorised the training set. The final CV point (0.7561) is not the reported CV mean (0.7566): the learning curve trains on at most two-thirds of the training set (max size 2,569 of 3,854), while `cross_val_score` uses the full training set — different quantities, and the report previously never said so.

**Subset run, corrected features (final notebook):**

| Train size | Train acc | CV acc |
|---|---|---|
| 55 | 0.9939 | 0.3132 |
| 111 | 1.0000 | 0.3952 |
| 166 | 0.9293 | 0.5712 |
| 221 | 0.8894 | 0.6338 |
| 276 | 0.8237 | 0.6724 |

Same pattern as the full-data run (max size 276 of 415 train rows). The subset CV mean in the final notebook is 0.6724 (Pipeline CV, per-fold 0.6259/0.6667/0.7246).

Figure 10 — Learning curve for the best model (train n=3,854 full-data run; n=415 subset run).

![Learning curve](figures/fig10_learning_curve.png)

### 7.4 Lighting robustness (test set, by brightness tercile)

**Full-data run (stored output):**

| Tercile | Images | Accuracy |
|---|---|---|
| Dark | 276 | 0.7246 |
| Normal | 275 | 0.7273 |
| Bright | 276 | 0.8442 |

Accuracy gap bright minus dark: 0.1196. The model is clearly better on bright field photos than on dark ones (gap 0.1196) — a robustness weakness for any future field use, since GALL MILDGE DAMAGE is dark in 64.1% of its images.

**Subset run, corrected features (final notebook):**

| Tercile | Images | Accuracy |
|---|---|---|
| Dark | 30 | 0.6333 |
| Normal | 29 | 0.6897 |
| Bright | 30 | 0.8333 |

Accuracy gap bright minus dark: 0.2000. Every model on both feature tables shows a bright–dark gap of 0.13–0.27 points, and the hue fix widened LogReg's gap (0.1333 → 0.2000).

**Lighting-shortcut disclosure.** Brightness is class-correlated in this collection (GALL dark in 64.1% of its images, bright in only 7.6%; DIEBACK bright in 47.6%, dark in 20.1%). A brightness-only rule (dark → GALL, normal → HEALTHY, bright → DIEBACK) scores 0.2402 on the 5,507 clean images; P(GALL|dark) = 0.2168 vs prior 0.0956 (2.27×). GALL is over-predicted by +17 on the full-data test (+5 subset), the largest over-prediction on both scales. The model has not been shown to use brightness as a shortcut — no luminance ablation was run in the original study — but the data give it the opportunity and the error pattern is consistent with it. The §7.4 terciles are re-cut on the test set only (cell 27, `pd.qcut` on the 827 test images), while §6's brightness bins use full-set terciles — "dark" in §7.4 is not the same brightness range as "dark" in §6.

**Luminance-drop arm (final notebook, S5):** dropping all six luminance features (lum_mean, lum_std, L_mean, L_std, v_mean, v_std) changes nothing at all — test accuracy stays 0.7191 and macro-F1 stays 0.7138, and the dark-tercile accuracy stays 0.6333 (n=30), normal 0.6897 (n=29), bright 0.8333 (n=30) with the gap unchanged at 0.2000. The luminance features carry no unique signal beyond the other 44, and the brightness gap lives in the images themselves rather than in those features. The per-image brightness-normalisation arm was not run (it needs feature re-extraction) and stays future work.

### 7.5 Feature importance (permutation importance, test set, top 15)

**Full-data run (stored output):**

| Feature | Importance |
|---|---|
| a_std | 0.2904 |
| r_std | 0.2549 |
| v_std | 0.2343 |
| g_std | 0.2080 |
| bL_mean | 0.1964 |
| bL_std | 0.1927 |
| s_std | 0.1681 |
| a_mean | 0.1572 |
| br_ratio | 0.1391 |
| edge_frac | 0.1141 |
| green_frac | 0.0955 |
| hist_0 | 0.0941 |
| b_std | 0.0914 |
| L_std | 0.0830 |
| hist_10 | 0.0781 |

Most important feature: a_std 0.2904. Colour variation (standard deviations of the a*, R, V and G channels) carries the model — no single disease marker dominates, and most of the top features are measures of how much colour varies within the leaf, not of the average colour. (The top 15 also contains br_ratio, edge_frac, green_frac, hist_0 and hist_10, none of which is a colour-variation measure.)

**Subset run, corrected features (final notebook):** a_std 0.2404, bL_std 0.1393, r_std 0.0764, a_mean 0.0697, hist_0 0.0562, lbp_5 0.0539, s_std 0.0517, g_std 0.0517, s_mean 0.0472, v_std 0.0472, edge_frac 0.0449, lbp_1 0.0449, hist_11 0.0449, lbp_9 0.0449, green_frac 0.0427. Neither hue feature enters the corrected top 15.

**Ablation (final notebook, LogisticRegression only, seed-42 split, subset run):** full 50 features — CV 0.6724 ± 0.0496, val 0.6629, test 0.7191, macro-F1 0.7138; colour-only (35) — CV 0.6484, test 0.6404, macro-F1 0.6312; texture-only (12) — CV 0.4313, test 0.4607, macro-F1 0.4271; no-hue (48) — CV 0.6507, test 0.7079, macro-F1 0.6997 (dropping hue costs 1.1 test / 2.2 CV points); no-colour-hist (38) — CV 0.6532, test 0.7416, macro-F1 0.7358 (test rises while CV falls — test/CV disagree in direction, which is what n=89 noise looks like; no feature is dropped on this evidence). Colour carries the signal: colour-only reaches 0.6404 test / 0.6312 macro-F1, texture-only 0.4607 / 0.4271, and the full 50-feature model 0.7191 / 0.7138. The ordering is LogisticRegression-only and is not generalised to the other models.

Figure 12 — Top 15 feature importances (best model; test n=827 full-data run; n=89 subset run).

![Top 15 feature importances (best model)](figures/fig12_feature_importance.png)

## 8. Validation

### Cross-validation

3-fold StratifiedKFold cross-validation (shuffled, seed 42) on the training set only, for the best model (LogisticRegression):

| Metric | Value |
|---|---|
| CV mean accuracy (full-data, stored output) | 0.7566 |
| CV std (full-data, population std) | 0.0094 |
| CV mean accuracy (subset, final notebook, Pipeline CV) | 0.6724 |
| CV sample std (subset, ddof=1) | 0.0496 |
| CV per-fold scores (subset) | 0.6259 / 0.6667 / 0.7246 |
| CV population std (subset, ddof=0) | 0.0405 |
| CV mean accuracy (subset, corrected notebook, pre-scaled CV) | 0.6772 |
| CV per-fold scores (subset, corrected notebook) | 0.6187 / 0.6884 / 0.7246 |

The reported "±" in the final notebook is the sample std (ddof=1); the population std is shown alongside. The original notebook's "±" was the NumPy population std (ddof=0), undisclosed at the time. Per-fold CV scores are printed in the final notebook. Full-data per-fold scores were not printed by the original notebook, so only the mean and std are reported for the full-data run. The CV mean (0.7566) agrees with the held-out test accuracy (0.7654) within 0.009 on this collection; the test set was used for model selection, so this agreement is not an unbiased generalisation estimate, and "unseen images" means unseen images from the same orchards, device and state.

### Train/test gap and over/underfit verdict

- Train accuracy (full-data): **0.7761**; subset (final notebook): **0.8096**
- CV mean accuracy (train only): **0.7566 ± 0.0094** (full-data); **0.6724 ± 0.0496** (subset, sample std)
- Held-out test accuracy: **0.7654** (full-data); **0.7191** (subset)
- Train–test gap: **0.0107** (full-data); **0.0905** (subset)
- Test macro-F1: **0.7413** (full-data); **0.7138** (subset)

**Verdict: not overfit, but underfit.** The train–test gap is 0.0107 (full-data), inside the 0.05 tolerance, and the CV mean agrees with the test score, so there is no overfitting. But CV is below 0.80, which trips the project's own underfit check, and the learning curve still rises at the largest training size — the linear model has not extracted everything the 50 features contain. That verdict is true of the linear model: the tree models, which are more flexible, memorise train perfectly (1.0000) and score worse on test — so flexibility alone, in this feature space, hurts, and the model-family vs data ceiling is still unseparated (no deep comparator, no brightness normalisation).

### The honest-ceiling discussion

Test accuracy 0.7654 means the model gets about 3 in 4 images right and misses about 1 in 4. That is a useful first classical baseline, and this report does not dress it up as more than it is. Three facts put it in context without excusing it:

1. **It is a large improvement over doing nothing.** The majority baseline scores 0.2515. LogisticRegression beats it by about 51 points, and its macro-F1 of 0.7413 shows it performs across all six classes, not only the large ones.
2. **The unexplained part has known causes.** The classes overlap in colour and texture (RGB means within a few points of each other); 26 duplicate sets show the labels themselves disagree on identical images (at most 0.47% of the clean set by this mechanism — it cannot explain a 23.5-point miss rate); and dark photos cost 12 points of accuracy. None of those is fixable by tuning this model.
3. **90% was not reached by any classical model tried; no deep-learning comparator has been run on these splits, so reachability is untested.** No model in the selection run came close to 0.90 (the kept model scores 0.7654 on the full test set, and the CV scores agree at 0.7566; subset best 0.7303 original / 0.7191 corrected). The published deep-learning work on other mango datasets reaches high 90s, but on different datasets with neural networks — not a comparable number, and not a target this classical baseline was built to chase. The report keeps the honest number instead.

What might move accuracy (all untested): resolving the 26 cross-class duplicate sets (expected effect ~0.2 points), more training images for the confused classes (LEAF BLIGHT, INSECT DAMAGE WEBBER), brightness normalisation for dark field photos, and a gradient-boosted or small neural model run on the full data for comparison. Those are future work, not claims made here.

**Test-selection bound (audit-computed).** The label-noise worst-case floor for the measured mechanism is 0.7340 accuracy / 0.6941 macro-F1 (all 26 cross-class survivors in test, all counted correct, costliest allocation). The bootstrap winner's-curse estimate is mean +1.82 accuracy points, 95th percentile +8.99 points on the corrected features (+0.30 / +7.87 on the original features). The full-data near-duplicate leakage floor is uncomputable (no pHash audit on 5,507 images): near-duplicate leakage at full-data scale is unmeasured and unbounded by this audit, stated as an unmeasurable residual risk, not as zero — and this report never claims "leakage-free" for the full-data run. Labels are unverified folder labels with no agronomic ground truth; the label-error rate beyond the 26 cross-class sets is unknown. No leaf, tree or orchard identifiers exist, so the same leaf or tree could appear in train and test; the split measures generalisation to unseen images from the same orchards only. Single device (iPhone 14), single state (Maharashtra), single split lineage, no external validation: performance on other devices, regions, cultivars and seasons is unknown.

## 9. Final Prediction Demo + Verdict

The best model (LogisticRegression, test accuracy 0.7654 full-data / 0.7191 subset) predicts the first three test images, in test order, with the true label next to each prediction:

**Full-data run (stored output):**

| # | File | Predicted | True | Verdict |
|---|---|---|---|---|
| 1 | ANT0014.jpg | LEAF BLIGHT | ANTHRECNOSE | WRONG |
| 2 | ANT0026.JPG | LEAF BLIGHT | ANTHRECNOSE | WRONG |
| 3 | ANT0032.JPG | GALL MILDGE DAMAGE | ANTHRECNOSE | WRONG |

**Verdict:** the demo scores 0 of 3, and it is reported exactly as it ran. All three demo images are ANTHRECNOSE, and the model called two of them LEAF BLIGHT and one GALL MILDGE DAMAGE — the exact confusion the full classification report shows (ANTHRECNOSE recall 0.6777, LEAF BLIGHT recall 0.5495, the lowest of all classes). The demo is the first three test rows in test order, not cherry-picked; all three are ANTHRECNOSE, the second-weakest class (recall 0.6777), which is why it sits below the full-test accuracy of 0.7654. The honest summary stands: a useful first classical baseline that beats the majority class by 51 points, a model that still misses about 1 in 4 images, and a demo that shows the failure mode plainly instead of hiding it.

**Subset run (final notebook):** 2 of 3 correct (ANT0009 correct, ANT0133 predicted LEAF BLIGHT wrong, ANT0187 correct). Both demos are the first three test rows in test order, both all-ANTHRECNOSE by the accident of test ordering, and they disagree with each other (0/3 vs 2/3) because n=3 cannot measure anything. The demo's only legitimate role is a plain display of the ANTHRECNOSE failure mode.

## 10. Future Plan

1. **Fix the hue feature defect (done in the corrected notebook: histogram variable renamed so `h_mean` and `h_std` carry true hue statistics).** On the 600-image subset the fix moved the scores — test 0.7303 → 0.7191, CV 0.6483 → 0.6772 (corrected notebook, pre-scaled CV), macro-F1 0.7229 → 0.7138, lighting gap 0.1333 → 0.2000 — because the fix supplies two real features; the full-data effect is unmeasured and must not be guessed. The corrected subset results (LogReg 0.7191 / macro-F1 0.7138 / CV 0.6772 ± 0.0440 population std, per-fold 0.6187/0.6884/0.7246; demo still 2/3) are reported in §7 alongside the published full-data numbers, labelled as subset results. In the final notebook the CV is 0.6724 ± 0.0496 (sample std) because the scaler moved inside a `Pipeline` for cross-validation.
2. **Run the full 5-model comparison on the full data.** XGBoost, SVM RBF, RandomForest and ExtraTrees were compared only in the subset selection run; run them on all 5,507 ready images on the same splits before claiming any ranking. Blocked on full-dataset access.
3. **Fix the label noise.** Resolve the 26 cross-class duplicate sets — the same photo under two disease labels — by expert review or by dropping the disputed images, then re-measure. Needs an agronomist review; the expected headline effect is ~0.2 points (worst case 3.14 points).
4. **Normalise brightness.** Dark photos cost 12 points of accuracy (full-data) / 20 points (subset corrected); the final notebook ran the luminance-drop arm (§7.4). Add illumination normalisation or brightness augmentation and re-check the dark-tercile accuracy.
5. **Collect more of the confused classes.** LEAF BLIGHT and INSECT DAMAGE WEBBER are the confusion pair (31 cross-errors); more labelled images of both, especially dark ones, target the exact weakness the demo shows.
6. **Try a small neural comparator.** A lightweight CNN trained on the same splits would show whether the classical ceiling (0.7654) is a data ceiling or a model-family ceiling — compare on the same test set and the same metrics before reporting any gain. NOT DONE in Phase 12: torch is not installed in this environment and no deep-learning library is available, so no deep comparator was run; S4 stays open for Phase 22.

## 11. References

- MangoLeafDS2025 — 6,640 iPhone field photos in 6 classes, updated 2026-01-03. DOI: 10.34740/KAGGLE/DSV/14384560. Licence CC BY-SA 4.0. The first classical model built on this dataset is this project; no prior notebook exists on it.
- Thakre, P. & Chakole, S. (2026). "Explainable diffusion-based generative modeling and color space integration for plant leaf disease recognition", *International Journal of Machine Learning and Cybernetics* 17(8):399. DOI: 10.1007/s13042-026-03201-6 — diffusion-based generative modelling with deep classifiers on this dataset, the published angle this project differs from. No accuracy is attributed to it here (its scores were not retrieved).
- Thakre, P. & Chakole, S. (2027). "CBAM-LeafGAN: A selective attention-guided StyleGAN framework for mango leaf disease image synthesis and explainable recognition", *Computers and Electronics in Agriculture* (2027). Citation incomplete as verified: authors, title, journal and year are verified from the retrieved abstract; volume, pages and DOI were not verified and are not stated here — do not cite them from this report. StyleGAN3 synthetic augmentation by the same authors, still deep learning with generative augmentation; lowest FID 12.44; "improved disease classification across 23 deep learning architectures".
- Fan, X. et al. (2022). "Leaf image based plant disease identification using transfer learning and feature fusion", *Computers and Electronics in Agriculture* 196, 106892. DOI: 10.1016/j.compag.2022.106892 — leaf-disease identification fusing deep features with traditional handcrafted features.
- "Leakage-Aware Transfer Learning with Explainable AI and CPU-Efficient Deployment for Mango Leaf Disease Classification on the MangoLeafBD Benchmark" (2026), *Applied Sciences* 16, 6989. DOI: 10.3390/app16146989 — the leakage-controlled precedent: group-aware partition (aHash + dHash + filename stems, zero cross-partition overlap), 5-fold StratifiedGroupKFold, EfficientNetB0 99.50% on a group-aware test set.
- "Mango Leaf Disease Recognition and Classification Using Novel Segmentation and Vein Pattern Technique" (2021), *Applied Sciences* 11, 11901. DOI: 10.3390/app112411901 — the closest classical analogue (colour/LBP fusion + cubic SVM, 95.5%).
- scikit-learn 1.9.1 — LogisticRegression, StratifiedKFold and StratifiedGroupKFold cross-validation, learning curve, confusion matrix, classification report, permutation importance, accuracy / macro-F1 scoring.
- pandas 3.1.1, NumPy 2.5.5, matplotlib 3.11.2, scipy 1.18.1, Pillow 13.0.0, XGBoost 3.4.1 — data handling, features, figures and image loading.

## 12. Reproducibility

- **Notebook:** `62-final.ipynb` — 40 code cells, 0 markdown cells, 0 comments, 0 docstrings, fully executed with stored outputs (40/40 cells executed, 0 error outputs). The last cell is the final prediction cell. The final notebook is built from the corrected notebook (`62-corrected.ipynb`, 31 cells, 0 errors, 0 warnings), which fixed the hue defect (4 cells changed). The stored outputs in this report's full-data tables are the published full-data run's outputs, rebuilt from that run's log, and the stored figures are that run's PNGs — **labelled as stored outputs, not re-verified locally**.
- **Data:** the MangoLeafDS2025 dataset — `original_dataset` folder with 6 class subfolders (ANTHRECNOSE, DIEBACK, GALL MILDGE DAMAGE, HEALTHY, INSECT DAMAGE WEBBER, LEAF BLIGHT), 6,640 images, 16.959 GB — download it into `data/` beside the notebook. The notebook tries the Kaggle input mounts first (`/kaggle/input/mangoleafds2025/original_dataset`, then `/kaggle/input/datasets/pankajsthakre/mangoleafds2025/original_dataset`), then `data/original_dataset`, then `data/sample`, then a recursive glob. The local run uses the 600-image sample in `data/sample`.
- **Environment:** Python 3 with pandas 3.1.1, NumPy 2.5.5, matplotlib 3.11.2, scipy 1.18.1, scikit-learn 1.9.1, XGBoost 3.4.1 and Pillow 13.0.0. All randomness is seeded (NumPy seed 42; StratifiedKFold shuffle with random_state 42; train_test_split with random_state 42; repeated seeds 42/43/44).
- **Splits and validation:** stratified split — train 3,854, val 826, test 827 (70/15/15, seed 42); 3-fold StratifiedKFold cross-validation on the training set only (scaler inside a `Pipeline` in the final notebook). Nested group-aware CV + locked holdout × 3 seeds at sample scale (§5.19).
- **Results files:** `github/results_summary.csv` records the kept model's train accuracy, CV mean and std, test accuracy and test macro-F1 from the full-data run (0.7761 / 0.7566 ± 0.0094 / 0.7654 / 0.7413). The identically-named top-level file `results_summary_subset.csv` records the 600-image subset run (0.8072 / 0.6483 ± 0.0323 / 0.7303 / 0.7229) and must not be quoted as the headline. `results_summary_all_models.csv` is likewise subset-only (all five rows). The final notebook's own run writes `results_summary.csv` (subset, final-notebook values) and `five_model_comparison.csv`, `repeated_seeds.csv`, `ablation.csv`, `nested_holdout.csv` in its run directory; the consolidated `results_summary.csv` in `working/62/final/` carries a provenance column stating which run each row comes from.
- **Figures:** `figures/` holds 12 PNGs at 300 dpi with titles, figure numbers and n (sample images, RGB means, HSV means, brightness, green fraction, LBP texture, mean gradient magnitude, correlation heatmap, five-model comparison, learning curve, confusion matrix, feature importance). fig03 and fig08 are the corrected versions. fig09 is the five-model comparison chart from the final notebook, labelled subset-only — the work notebook's fig09 was never staged, so this report records that the final notebook now produces it. The top-level (subset-run) figure set is labelled as the subset run; the published-run figures live in `github/figures/`.
- **Re-run:** open the notebook, confirm the dataset folder sits in `data/` beside it, run all cells top to bottom. Feature extraction takes about 0.25 seconds per image (about 20 minutes for the full data on CPU; about 75 seconds for the 600-image sample). The final cell prints the 3-sample prediction demo; the quality-gate cell prints the test accuracy, CV scores and the verdict.

---
*Phase 12 corrected report. Original report (`github/REPORT.md`) and original notebook untouched. Full-data numbers are the published run's stored outputs, internally consistent but not re-verified locally; subset numbers are the final notebook's reproduced measurements, labelled as such throughout.*
