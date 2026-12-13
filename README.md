# Mango Leaf Disease Classification

Classifying mango leaf disease from field photos with handcrafted colour, texture and shape features and classical machine learning — no deep learning, no synthetic augmentation. 6,640 iPhone field photos in 6 classes, 5,507 images ready after exact-duplicate removal, and a stratified train/val/test split.

## Honest result

**LogisticRegression (multinomial, balanced) test accuracy = 0.7654 (n = 827), test macro-F1 0.7413, train accuracy 0.7761, 3-fold CV mean 0.7566 ± 0.0094.** That beats the majority baseline (always predicting HEALTHY, the largest test class at 208 of 827, would score 0.2515) by about 51 points, but 90% was not honestly reachable on this target: the six diseases overlap heavily in colour and texture, and the two most confused classes (ANTHRECNOSE and LEAF BLIGHT) are visually close. The model is not overfit (train–test gap 0.0107) but it is underfit by the project's own check (CV below 0.80), so the honest summary is a useful first classical baseline on this dataset, not a finished diagnostic tool.

| Model | Train | CV mean ± std | Test | Macro-F1 |
|---|---|---|---|---|
| LogisticRegression (multinomial, balanced) | 0.7761 | 0.7566 ± 0.0094 | **0.7654** | **0.7413** |

CV is 3-fold StratifiedKFold cross-validation on the training set only. Four other models (XGBoost, SVM RBF, RandomForest, ExtraTrees) were tried in the model-selection run and removed for scoring below 90% there; the final notebook keeps only LogisticRegression, and only its full-data scores are reported here. The headline uses the standard decision rule of the classifier; no threshold tuning was applied.

## Final prediction demo

The best model predicts the first three test images, in test order:

| # | File | Predicted | True | Verdict |
|---|---|---|---|---|
| 1 | ANT0014.jpg | LEAF BLIGHT | ANTHRECNOSE | WRONG |
| 2 | ANT0026.JPG | LEAF BLIGHT | ANTHRECNOSE | WRONG |
| 3 | ANT0032.JPG | GALL MILDGE DAMAGE | ANTHRECNOSE | WRONG |

Demo: **0 of 3 correct**. This is reported as it ran. All three demo images are ANTHRECNOSE, the class the model recalls worst after LEAF BLIGHT (recall 0.6777), and two of the three were called LEAF BLIGHT — the exact confusion the full test classification report shows (LEAF BLIGHT recall 0.5495, the lowest of all classes). The demo is representative of the model's weakest area, not cherry-picked: it sits below the full-test accuracy of 0.7654 because the first three test rows happen to be the hardest class.

## What is in this repo

- `62-mango-leaf-disease-github.ipynb` — the full notebook: 31 code cells, 0 markdown cells, fully executed with stored outputs from the full-data run. Inventory and counts, file-size and dimension checks, readability and exact-duplicate checks, 50 handcrafted features, 23 EDA cells, readiness check, stratified split, model training with cross-validation, learning curve, confusion matrix, lighting-robustness check, permutation importance, quality gate, and the final 3-sample prediction demo.
- `REPORT.md` — the full report: gap, innovation, methodology, dataset, results with tables and graphs, validation (including the honest-ceiling discussion and a disclosed feature-code defect), prediction demo, future plan, references, reproducibility.
- `figures/` — 11 PNGs from the notebook's stored image outputs.
- `results_summary.csv` — the kept model's train accuracy, CV mean and std, test accuracy and test macro-F1 from the full-data run.
- `data/` — download the MangoLeafDS2025 dataset and place its `original_dataset` folder (6 class subfolders, 6,640 images) into `data/` (see How to run). The data files are not in this repo: 6,640 images totalling about 17 GB, far over the 25 MB web-upload limit.

## Figures

One random sample image per class:

![Sample images, one per class](figures/fig01_sample_images.png)

Mean RGB channel values per class — GALL MILDGE DAMAGE is darkest in green, HEALTHY is greenest:

![RGB channel means per class](figures/fig02_rgb_means.png)

Mean HSV values per class — GALL MILDGE DAMAGE has the highest saturation (0.246) and the lowest value (0.679):

![HSV means per class](figures/fig03_hsv_means.png)

Brightness (luminance) per class — overall mean 173.6; GALL MILDGE DAMAGE is darkest at 164.6:

![Brightness per class](figures/fig04_brightness_hist.png)

Green fraction per class — GALL MILDGE DAMAGE has the most green cover (0.302), DIEBACK the least (0.059):

![Green fraction per class](figures/fig05_green_fraction.png)

LBP texture histograms per class — texture separates the classes weakly; GALL MILDGE DAMAGE is both the most uniform and the most non-uniform by different bins:

![LBP texture histograms per class](figures/fig06_lbp_hist.png)

Edge density per class — GALL MILDGE DAMAGE has the highest edge density (7.076), HEALTHY the lowest (4.581):

![Edge density per class](figures/fig07_edge_density.png)

Strongest feature-pair correlations — luminance and L* correlate at 0.996, green fraction and largest leaf fraction at 0.994:

![Strongest feature-pair correlations](figures/fig08_correlation_heatmap.png)

Learning curve for the best model — training accuracy falls and CV accuracy rises with more data, and they meet near 0.76–0.78, the signature of an underfit model that still gains from more data:

![Learning curve](figures/fig10_learning_curve.png)

Confusion matrix on the test set — DIEBACK is near-perfect (recall 0.9932); LEAF BLIGHT is the weakest (recall 0.5495), most often confused with ANTHRECNOSE:

![Confusion matrix](figures/fig11_confusion_matrix.png)

Top 15 features by permutation importance — colour variation (a_std, r_std, v_std, g_std) carries the model, not any single disease marker:

![Top 15 permutation importances](figures/fig12_feature_importance.png)

## How to run

1. Download the MangoLeafDS2025 dataset and place its `original_dataset` folder into `data/` in this repo, so the six class folders sit at `data/original_dataset/ANTHRECNOSE`, `data/original_dataset/DIEBACK`, `data/original_dataset/GALL MILDGE DAMAGE`, `data/original_dataset/HEALTHY`, `data/original_dataset/INSECT DAMAGE WEBBER` and `data/original_dataset/LEAF BLIGHT`. The folder names are misspelled by the dataset publisher (ANTHRECNOSE, GALL MILDGE DAMAGE) — keep them exactly as published.
2. Python 3 with pandas, NumPy, matplotlib, scipy, scikit-learn and Pillow.
3. The notebook reads the images from `data/original_dataset` (its own folder), with a fallback that searches the standard input mount for the same folder. Feature extraction takes about 0.25 seconds per image; the full run takes about 20 minutes on CPU.
4. Run all cells top to bottom. The quality-gate cell prints the test accuracy, CV scores and the verdict; the last cell prints the 3-sample prediction demo.

---

**Author:** Muhammad Zain Mushtaq — AI/ML Engineer & Data Scientist, Multan, Pakistan

**Portfolio:** [zainmushtaq9.github.io](https://zainmushtaq9.github.io/) · **Project page:** [Mango Leaf Disease Classification](https://zainmushtaq9.github.io/projects/mango-leaf-disease-classification.html) · **LinkedIn:** [Muhammad Zain Mushtaq](https://www.linkedin.com/in/muhammad-zain-mushtaq-ab54871b2)

**Free tools:** [CreatorToolbox](https://zainmushtaq9.github.io/creator-toolbox/) — 60 free online tools for creators, no sign-up
