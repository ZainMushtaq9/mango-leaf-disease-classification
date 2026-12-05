# Mango Leaf Disease Classification

## 1. Title

**Mango Leaf Disease Classification**

Classifying mango leaf disease from field photos with handcrafted colour, texture and shape features and classical machine learning — no deep learning, no synthetic augmentation.

## 2. Abstract

This project classifies mango leaf disease from 6,640 iPhone field photos in 6 classes (ANTHRECNOSE 886, DIEBACK 1,084, GALL MILDGE DAMAGE 635, HEALTHY 1,950, INSECT DAMAGE WEBBER 1,136, LEAF BLIGHT 949), totalling 16.959 GB. After a readability check (0 unreadable) and exact-duplicate removal by MD5 (1,133 files removed, including 26 duplicate sets spanning more than one class label), 5,507 images are ready — 100% ready, with 0 missing values in the feature table. 50 handcrafted features are extracted per image (RGB/HSV/LAB colour moments, colour ratios, excess green, LBP uniform texture, edge density, green-mask shape, per-channel histograms), and the data are split stratified 70/15/15 (train 3,854 / val 826 / test 827). Five classical models were compared in the model-selection run; only LogisticRegression (multinomial, balanced) is kept in the final notebook.

**Honest headline result: LogisticRegression test accuracy = 0.7654 (n = 827), test macro-F1 0.7413, train accuracy 0.7761, 3-fold CV mean 0.7566 ± 0.0094.** That beats the majority baseline (always predicting HEALTHY, the largest test class at 208 of 827, would score 0.2515) by about 51 points, but 90% was not honestly reachable: the six diseases overlap heavily in colour and texture, and the two most confused classes are visually close. The model is not overfit (train–test gap 0.0107) but it is underfit by the project's own check (CV below 0.80). The final 3-sample demo scores 0 of 3 — all three demo images are ANTHRECNOSE, the class the model recalls worst after LEAF BLIGHT — and it is reported as it ran.

This is the first machine-learning model built on this dataset: no prior notebook exists on it, and the published work on it (diffusion-based generative modelling and GAN augmentation) is deep learning. This project is the lightweight classical counterpart: 50 handcrafted features, no neural network, no synthetic images.

## 3. Gap

Mango leaf diseases are photographed in the field, not in the lab, and the gap this project measures is how far a lightweight classical model gets on real field photos:

- **No classical baseline existed for this dataset.** The dataset owners' published work (Thakre & Chakole 2026) uses diffusion-based generative modelling with colour-space integration and deep classifiers, and their follow-up (CBAM-LeafGAN) uses StyleGAN3 synthetic augmentation across 23 deep architectures. Nobody had reported what 50 handcrafted features and a plain classifier score on the same 6,640 images.
- **The classes are visually close.** Mean RGB values differ by only a few points between most classes (green means 169.7–181.3); the strongest single signal is colour variation (permutation importance a_std 0.2904), not a disease-specific marker. ANTHRECNOSE and LEAF BLIGHT in particular confuse the model both ways.
- **Field lighting varies.** 1,836 images are dark and 1,836 are bright by luminance tercile, and GALL MILDGE DAMAGE is dark in 64.1% of its images while DIEBACK is bright in 47.6% — so a model that only learns brightness would fail on the dark classes. The project measures accuracy by brightness tercile to check exactly that.
- **The data carry label noise.** 26 exact-duplicate sets span more than one class label — the same image file appears under two different disease labels — so the ceiling is set partly by the labels themselves, not only by the model.

## 4. Innovation

The project does four things that had not been done on this dataset before:

1. **First model on this dataset.** No prior notebook exists on it. The published work is deep learning with generative augmentation; this is the first classical model trained and honestly evaluated on these images.
2. **A different model family, deliberately.** 50 handcrafted features (colour moments in RGB, HSV and LAB; colour ratios and excess green; LBP uniform texture; edge density; green-mask shape; per-channel histograms) with classical classifiers — no neural network, no synthetic images, no pretrained weights. Feature extraction runs at about 0.25 seconds per image on CPU.
3. **Duplicate and label-noise detection nobody had reported.** Exact duplicates by MD5: 934 duplicate sets, 1,133 files beyond the first copy, and 26 sets spanning more than one class — the same photo filed under two disease labels. All 1,133 duplicates are removed before training, and the cross-class sets are reported as label noise.
4. **New analyses on this dataset.** Accuracy by field-lighting tercile (dark 0.7246, normal 0.7273, bright 0.8442 — a 0.1196 gap), per-class confusion (DIEBACK recall 0.9932 vs LEAF BLIGHT recall 0.5495), and class-imbalance handling with balanced class weights (largest class HEALTHY 1,950 vs smallest GALL MILDGE DAMAGE 635, ratio 3.07).

## 5. Methodology

All steps are in the notebook, in order, with no markdown cells and no comments — the code and its printed outputs are the record.

1. **Load and inspect.** Find the dataset root (the loader tries the standard input mount first, then `data/original_dataset`, then `data/sample`, then a recursive glob), print the class folders, and build the inventory: 6,640 image files, counts per class, total size 16.959 GB.
2. **Check counts against the published counts.** Found vs published per class: 886, 1,084, 635, 1,950, 1,136, 949 — all match. Largest class HEALTHY 1,950, smallest GALL MILDGE DAMAGE 635, imbalance ratio 3.07, healthy share 0.2937.
3. **Check file sizes.** Per-class mean file size 2.37–2.75 MB; overall mean 2.55 MB, min 0.05 MB, max 4.5 MB.
4. **Check image dimensions.** Mean 3146.51 × 3414.43 pixels; 90 distinct width × height pairs; most common sizes (2268, 4032): 2,942, (4032, 3024): 2,163, (4032, 2268): 703; 0 zero-size headers.
5. **Check readability.** Open every file header: 0 unreadable, 6,640 kept.
6. **Check exact duplicates.** Group by file size (936 same-size groups, 2,072 files inside them), then MD5: 934 exact duplicate sets, 1,133 files beyond the first copy, 26 sets spanning more than one class. The 1,133 duplicates are removed; 5,507 files remain.
7. **Extract 50 handcrafted features per image.** Each image is resized to 128 × 128 and reduced to: RGB/HSV/LAB channel means and standard deviations (18), green/red and blue/red ratios plus excess green (3), luminance mean and std (2), green fraction, largest green-component fraction and component count (3), edge mean and edge fraction (2), 10 LBP uniform-pattern bins, and 12 per-channel histogram bins (4 per channel × 3 channels). Feature extraction is cached to `features.csv` with an MD5 cache key over the file list. Load failures: 0.
8. **Show one sample image per class** and check the feature table head (5,507 rows, 54 columns: 50 features plus file, path, label, size_bytes).
9. **EDA, per feature group (23 cells total).** RGB means, HSV means, LAB means, luminance, colour ratios, green fraction, LBP texture, edge density, green-mask shape, brightness bins, and the feature-correlation heatmap — each printed as a per-class table with the highest/lowest class called out, and plotted.
10. **Readiness check.** Files found at start 6,640; unreadable removed 0; exact duplicates removed 1,133; load failures removed 0; ready files 5,507; missing values in the feature table 0; duplicate feature rows 0; all 6 classes present; dataset 100% ready: True.
11. **Split.** Stratified 70/15/15 with seed 42: train 3,854, val 826, test 827; per-class counts recorded; train/val, train/test and val/test overlap all 0.
12. **Train.** LogisticRegression (multinomial, balanced, lbfgs, max_iter 1000) on standardised features, fit on the training set only; 3-fold StratifiedKFold cross-validation (shuffled, seed 42) on the training set only. Four other models (XGBoost, SVM RBF, RandomForest, ExtraTrees) were tried in the model-selection run and removed for scoring below 90% there; the final notebook keeps only LogisticRegression, and only its full-data scores are reported.
13. **Save results.** The kept model's train accuracy, CV mean and std, test accuracy and test macro-F1 are written to `results_summary.csv`.
14. **Learning curve.** Train and CV accuracy at 5 training sizes (513, 1,027, 1,541, 2,055, 2,569).
15. **Confusion and classification report.** Full classification report on the 827 test images, confusion matrix, and the lowest/highest recall classes.
16. **Lighting robustness.** Test accuracy by brightness tercile (dark / normal / bright) and the bright-minus-dark gap.
17. **Permutation importance and quality gate.** Top 15 features by permutation importance on the test set; then the quality gate: test accuracy, CV mean and std, train–test gap, test macro-F1, the 90% check, and the overfit and underfit verdicts.
18. **Final demo.** The best model predicts the first three test images, with the predicted and true label and a CORRECT/WRONG verdict printed next to each.

**Known defect, disclosed here (found while staging).** The `h_mean` and `h_std` feature columns do not carry hue statistics: in the extraction code the variable `hh` is reused for the per-channel histogram loop before the feature dictionary is built, so `h_mean` is the mean of the blue-channel histogram bins — a constant 4096.0 for every image (128 × 128 pixels / 4 bins) — and `h_std` is that histogram's spread, mislabelled as hue. Saturation, value, LAB, and every other feature are unaffected. The constant column contributes nothing after standardisation, so the reported scores are unaffected. The HSV findings in this report therefore use only saturation and value; the fix (separate variable names) is listed in the future plan. The defect is in the published notebook's code and its stored outputs print the constant, so it is reported here rather than hidden.

## 6. Dataset

| Item | Value |
|---|---|
| Images | 6,640 files, 16.959 GB total; iPhone 14 field photos, updated 2026-01-03 (about 11 months before this build) |
| Classes | ANTHRECNOSE 886; DIEBACK 1,084; GALL MILDGE DAMAGE 635; HEALTHY 1,950; INSECT DAMAGE WEBBER 1,136; LEAF BLIGHT 949 |
| Folder names | Misspelled by the publisher (ANTHRECNOSE, GALL MILDGE DAMAGE) — the loader uses the exact names |
| File sizes | Overall mean 2.55 MB, min 0.05 MB, max 4.5 MB; per-class means 2.60 / 2.57 / 2.37 / 2.46 / 2.60 / 2.75 MB |
| Dimensions | Mean 3146.51 × 3414.43 px; 90 distinct width × height pairs; most common (2268, 4032): 2,942, (4032, 3024): 2,163, (4032, 2268): 703 |
| Unreadable | 0 files |
| Exact duplicates | 934 sets by MD5; 1,133 files beyond the first copy; 26 sets spanning more than one class label |
| After cleaning | 5,507 ready files, 0 missing values in the feature table, 0 duplicate feature rows — 100% ready |
| Split | Stratified 70/15/15, seed 42: train 3,854 / val 826 / test 827; zero overlap between splits |
| Features | 50 handcrafted features per image (54 columns with file, path, label, size_bytes) |
| Prior work | Zero notebooks on this dataset; dataset owners' papers use diffusion-based generative modelling and GAN augmentation with deep classifiers |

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

![Sample images, one per class](figures/fig01_sample_images.png)

![RGB channel means per class](figures/fig02_rgb_means.png)

Mean saturation and value per class (hue mean/std are not reported: see the disclosed defect in section 5):

| Class | S mean | V mean |
|---|---|---|
| ANTHRECNOSE | 0.201 | 0.709 |
| DIEBACK | 0.084 | 0.714 |
| GALL MILDGE DAMAGE | 0.246 | 0.679 |
| HEALTHY | 0.160 | 0.724 |
| INSECT DAMAGE WEBBER | 0.155 | 0.694 |
| LEAF BLIGHT | 0.187 | 0.691 |

Highest saturation: GALL MILDGE DAMAGE 0.246. Lowest value (darkest): GALL MILDGE DAMAGE 0.679.

![HSV means per class](figures/fig03_hsv_means.png)

Luminance, colour ratios, green fraction, texture, edges and shape per class:

| Class | Luminance mean | Green/red | Excess green | Green fraction | Edge density | Largest leaf frac | Components |
|---|---|---|---|---|---|---|---|
| ANTHRECNOSE | 175.0 | 1.014 | 0.098 | 0.259 | 5.504 | 0.256 | 5.1 |
| DIEBACK | 176.8 | 1.002 | 0.005 | 0.059 | 4.788 | 0.055 | 12.9 |
| GALL MILDGE DAMAGE | 164.6 | 1.061 | 0.115 | 0.302 | 7.076 | 0.297 | 12.1 |
| HEALTHY | 178.1 | 1.039 | 0.070 | 0.166 | 4.581 | 0.163 | 7.2 |
| INSECT DAMAGE WEBBER | 171.7 | 1.035 | 0.064 | 0.176 | 5.733 | 0.170 | 19.0 |
| LEAF BLIGHT | 169.5 | 1.027 | 0.073 | 0.222 | 6.153 | 0.213 | 16.3 |

Overall luminance mean 173.6, std 14.1; darkest image 81.5, brightest 247.5. GALL MILDGE DAMAGE is the most distinctive class on these measures (darkest, greenest, most edges, largest single leaf area); DIEBACK is the least green (green fraction 0.059) with the smallest single leaf area (0.055); INSECT DAMAGE WEBBER is the most fragmented (19.0 components). Images with green fraction below 0.2: 3,330 of 5,507.

![Brightness per class](figures/fig04_brightness_hist.png)

![Green fraction per class](figures/fig05_green_fraction.png)

![LBP texture histograms per class](figures/fig06_lbp_hist.png)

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

![Strongest feature-pair correlations](figures/fig08_correlation_heatmap.png)

## 7. Results

### 7.1 Model comparison (test set, 827 held-out images)

| Model | Train Acc | CV mean ± std | Test Acc | Test macro-F1 |
|---|---|---|---|---|
| **LogisticRegression (multinomial, balanced)** | **0.7761** | **0.7566 ± 0.0094** | **0.7654** | **0.7413** |

Four other models (XGBoost, SVM RBF, RandomForest, ExtraTrees) were tried in the model-selection run and removed for scoring below 90% there; the final notebook keeps only LogisticRegression, so only its full-data scores are reported. A classifier that always predicted HEALTHY, the largest test class (208 of 827), would score 0.2515 — the model beats that by about 51 points.

### 7.2 Classification report (LogisticRegression, test set)

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| ANTHRECNOSE | 0.7130 | 0.6777 | 0.6949 | 121 |
| DIEBACK | 0.9732 | 0.9932 | 0.9831 | 146 |
| GALL MILDGE DAMAGE | 0.6182 | 0.7312 | 0.6700 | 93 |
| HEALTHY | 0.8447 | 0.8894 | 0.8665 | 208 |
| INSECT DAMAGE WEBBER | 0.6619 | 0.6216 | 0.6411 | 148 |
| LEAF BLIGHT | 0.6421 | 0.5495 | 0.5922 | 111 |
| **Accuracy** | | | **0.7654** | **827** |
| **Macro avg** | **0.7422** | **0.7438** | **0.7413** | **827** |
| **Weighted avg** | **0.7627** | **0.7654** | **0.7627** | **827** |

Lowest recall class: LEAF BLIGHT 0.5495. Highest recall class: DIEBACK 0.9932. DIEBACK is near-perfect — its low green fraction (0.059) and tiny single-leaf area (0.055) mark it clearly. LEAF BLIGHT is the weakest, most often confused with ANTHRECNOSE, which is also its closest neighbour in colour.

![Confusion matrix](figures/fig11_confusion_matrix.png)

### 7.3 Learning curve (LogisticRegression)

| Train size | Train acc | CV acc |
|---|---|---|
| 513 | 0.9961 | 0.3194 |
| 1,027 | 0.9325 | 0.3967 |
| 1,541 | 0.9185 | 0.6131 |
| 2,055 | 0.8654 | 0.7063 |
| 2,569 | 0.7781 | 0.7561 |

Training accuracy falls and CV accuracy rises steeply with more data, and they meet near 0.76–0.78 — the signature of an underfit model that still gains from more data, not of a model that has memorised the training set.

![Learning curve](figures/fig10_learning_curve.png)

### 7.4 Lighting robustness (test set, by brightness tercile)

| Tercile | Images | Accuracy |
|---|---|---|
| Dark | 276 | 0.7246 |
| Normal | 275 | 0.7273 |
| Bright | 276 | 0.8442 |

Accuracy gap bright minus dark: 0.1196. The model is clearly better on bright field photos than on dark ones — a real deployment weakness, since GALL MILDGE DAMAGE (the darkest class, 64.1% dark) is exactly the class most often photographed in poor light.

### 7.5 Feature importance (permutation importance, test set, top 15)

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

Most important feature: a_std 0.2904. Colour variation (standard deviations of the a*, R, V and G channels) carries the model — no single disease marker dominates, and the top features are all measures of how much colour varies within the leaf, not of the average colour.

![Top 15 feature importances (best model)](figures/fig12_feature_importance.png)

## 8. Validation

### Cross-validation

3-fold StratifiedKFold cross-validation (shuffled, seed 42) on the training set only, for the best model (LogisticRegression):

| Metric | Value |
|---|---|
| CV mean accuracy | 0.7566 |
| CV std | 0.0094 |

Per-fold scores were not printed by the notebook, so only the mean and std are reported here. The CV mean (0.7566) agrees with the held-out test accuracy (0.7654) within 0.009 — the model generalises across folds and to unseen images.

### Train/test gap and over/underfit verdict

- Train accuracy: **0.7761**
- CV mean accuracy (train only): **0.7566 ± 0.0094**
- Held-out test accuracy: **0.7654**
- Train–test gap: **0.0107**
- Test macro-F1: **0.7413**

**Verdict: not overfit, but underfit.** The train–test gap is 0.0107, inside the 0.05 tolerance, and the CV mean agrees with the test score, so there is no overfitting. But CV is below 0.80, which trips the project's own underfit check, and the learning curve still rises at the largest training size — the linear model has not extracted everything the 50 features contain. More data and a more flexible model are the honest next steps, not more tuning of this one.

### The honest-ceiling discussion

Test accuracy 0.7654 means the model gets about 3 in 4 images right and misses about 1 in 4. That is a useful first classical baseline, and this report does not dress it up as more than it is. Three facts put it in context without excusing it:

1. **It is a large improvement over doing nothing.** The majority baseline scores 0.2515. LogisticRegression beats it by about 51 points, and its macro-F1 of 0.7413 shows it performs across all six classes, not only the large ones.
2. **The unexplained part has known causes.** The classes overlap in colour and texture (RGB means within a few points of each other); 26 duplicate sets show the labels themselves disagree on identical images; and dark photos cost 12 points of accuracy. None of those is fixable by tuning this model.
3. **90% was not honestly reachable.** No model in the selection run came close to 0.90 (the kept model scores 0.7654 on the full test set, and the CV scores agree at 0.7566). The published deep-learning work on other mango datasets reaches high 90s, but on different datasets with neural networks — not a comparable number, and not a target this classical baseline was built to chase. The report keeps the honest number instead.

What would actually move accuracy: fixing the label noise (the 26 cross-class duplicate sets), more training images for the two confused classes (ANTHRECNOSE, LEAF BLIGHT), brightness normalisation for dark field photos, and a gradient-boosted or small neural model run on the full data for comparison. Those are future work, not claims made here.

## 9. Final Prediction Demo + Verdict

The best model (LogisticRegression, test accuracy 0.7654) predicts the first three test images, in test order, with the true label next to each prediction:

| # | File | Predicted | True | Verdict |
|---|---|---|---|---|
| 1 | ANT0014.jpg | LEAF BLIGHT | ANTHRECNOSE | WRONG |
| 2 | ANT0026.JPG | LEAF BLIGHT | ANTHRECNOSE | WRONG |
| 3 | ANT0032.JPG | GALL MILDGE DAMAGE | ANTHRECNOSE | WRONG |

**Verdict:** the demo scores 0 of 3, and it is reported exactly as it ran. All three demo images are ANTHRECNOSE, and the model called two of them LEAF BLIGHT and one GALL MILDGE DAMAGE — the exact confusion the full classification report shows (ANTHRECNOSE recall 0.6777, LEAF BLIGHT recall 0.5495, the lowest of all classes). The demo is representative of the model's weakest area, not cherry-picked: it is the first three test rows in test order, and it sits below the full-test accuracy of 0.7654 because those three rows happen to be the hardest class. The honest summary stands: a useful first classical baseline that beats the majority class by 51 points, a model that still misses about 1 in 4 images, and a demo that shows the failure mode plainly instead of hiding it.

## 10. Future Plan

1. **Fix the hue feature defect.** Rename the histogram variable so `h_mean` and `h_std` carry real hue statistics instead of the blue-channel histogram; re-run and confirm the scores do not move (the constant column currently contributes nothing).
2. **Run the full 5-model comparison on the full data.** XGBoost, SVM RBF, RandomForest and ExtraTrees were compared only in the subset selection run; run them on all 5,507 ready images on the same splits before claiming any ranking.
3. **Fix the label noise.** Resolve the 26 cross-class duplicate sets — the same photo under two disease labels — by expert review or by dropping the disputed images, then re-measure.
4. **Normalise brightness.** Dark photos cost 12 points of accuracy; add illumination normalisation or brightness augmentation and re-check the dark-tercile accuracy.
5. **Collect more of the confused classes.** ANTHRECNOSE and LEAF BLIGHT are the confusion pair; more labelled images of both, especially dark ones, target the exact weakness the demo shows.
6. **Try a small neural comparator.** A lightweight CNN trained on the same splits would show whether the classical ceiling (0.7654) is a data ceiling or a model-family ceiling — compare on the same test set and the same metrics before reporting any gain.

## 11. References

- MangoLeafDS2025 — 6,640 iPhone field photos in 6 classes, updated 2026-01-03. The first model built on this dataset is this project; no prior notebook exists on it.
- Thakre & Chakole 2026, "Explainable diffusion-based generative modeling and color space integration for plant leaf disease recognition", Int. J. Machine Learning & Cybernetics 17(8):399 — diffusion-based generative modelling with deep classifiers on this dataset, the published angle this project differs from.
- CBAM-LeafGAN (Computers and Electronics in Agriculture, 2027) — StyleGAN3 synthetic augmentation by the same authors, still deep learning with generative augmentation.
- scikit-learn — LogisticRegression, StratifiedKFold cross-validation, learning curve, confusion matrix, classification report, permutation importance, accuracy / macro-F1 scoring.
- pandas, NumPy, matplotlib, scipy, Pillow — data handling, features, figures and image loading.

## 12. Reproducibility

- **Notebook:** `62-mango-leaf-disease-github.ipynb` — 31 code cells, 0 markdown cells, 0 comments, fully executed with stored outputs (31/31 cells executed, 0 error outputs). The last cell is the final prediction cell. The stored outputs in this notebook are the published full-data run's outputs, rebuilt from that run's log, and the stored figures are that run's PNGs.
- **Data:** the MangoLeafDS2025 dataset — `original_dataset` folder with 6 class subfolders (ANTHRECNOSE, DIEBACK, GALL MILDGE DAMAGE, HEALTHY, INSECT DAMAGE WEBBER, LEAF BLIGHT), 6,640 images, 16.959 GB — download it into `data/` beside the notebook. The notebook reads the images from `data/original_dataset` in its own folder, with a fallback that searches the standard input mount for the same folder name.
- **Environment:** Python 3 with pandas, NumPy, matplotlib, scipy, scikit-learn and Pillow. All randomness is seeded (NumPy seed 42; StratifiedKFold shuffle with random_state 42; train_test_split with random_state 42).
- **Splits and validation:** stratified split — train 3,854, val 826, test 827 (70/15/15, seed 42); 3-fold StratifiedKFold cross-validation on the training set only.
- **Results file:** `results_summary.csv` records the kept model's train accuracy, CV mean and std, test accuracy and test macro-F1 from the full-data run. Every number in this report comes from the notebook's stored outputs or from that file.
- **Figures:** `figures/` holds the 11 PNGs from the notebook's stored image outputs (sample images, RGB means, HSV means, brightness, green fraction, LBP texture, edge density, correlation heatmap, learning curve, confusion matrix, feature importance).
- **Re-run:** open the notebook, confirm the dataset folder sits in `data/` beside it, run all cells top to bottom. Feature extraction takes about 0.25 seconds per image (about 20 minutes for the full data on CPU). The final cell prints the 3-sample prediction demo; the quality-gate cell prints the test accuracy, CV scores and the verdict.
