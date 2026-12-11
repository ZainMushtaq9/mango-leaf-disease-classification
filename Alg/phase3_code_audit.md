# Phase 3 — Notebook Code Audit — Project 62: Mango Leaf Disease Classification

- **Date:** 8 Dec 2026 (runs 8 Dec 2026 01:09–01:12 UTC; 06:09–06:12 PKT)
- **Auditor:** Phase 2+3 worker (parent coordinator 0eb536b7)
- **Notebook audited:** `~/workspace/kaggle-original/62-mango-leaf-disease/62-mango-leaf-disease-original.ipynb`
  (31 code cells, 0 markdown, 0 comments, 0 docstrings — verified programmatically with `tokenize` + `ast`;
  source-identical to the staged `github/62-mango-leaf-disease-github.ipynb`: md5 `9953d3c59f0ee91b3e0622d3ceb7619f`
  (original) vs `d386d79fb0aa4fff8e7b5e45ca6667e7` (github) — same code, different stored outputs: subset vs full data)
- **Method:** every code cell read in full (`/tmp/62_cells.txt` dump + direct source inspection); hard-coded-result
  scan (literals `0.7654`, `0.7413`, `0.7566`, `0.7303`, `0.7229`, `0.8072`, `0.6483`, `3854`, `5507`, `6640`, `827`
  — none found except the legitimate 0.90 quality-gate threshold); clean-kernel re-execution via `nbclient`
  (NotebookClient, timeout 1800 s, kernel `python3`, scikit-learn 1.9.1, NumPy 2.5.5, pandas 3.1.1) in an isolated
  scratch dir (`working/62/reexec/`, data symlinked, cached `features.csv` / `features_cache_key.txt` /
  `failed_load.json` copied) so the project folder was never written to; independent recomputation of the
  feature extractor on 3 images and brute-force MD5 of all 600 sample files (Phase 2).
- **Headline verdict: NEEDS CORRECTION — one Major defect.** The notebook executes cleanly and reproduces its
  stored (subset) outputs exactly (see §1), but (1) the `h_mean`/`h_std` columns do not carry hue statistics at
  all — the disclosed defect, confirmed in code and on disk (Major, C-01); and (2) the file-size table prints
  per-class counts of 0.0 (Minor, C-02). Both are fixed in the corrected notebook (§4), which also removes the
  run's only two warnings (C-03). All other issues are Minor or Info. **The full-data headline (0.7654) is NOT
  re-verified by this phase** — the full dataset is not on disk (Phase 2 §0); the re-execution reproduces the
  subset run only, and every comparison below is subset-vs-subset, stated explicitly as such.

## 1. Clean-kernel re-execution of the ORIGINAL notebook

- **Command:** `~/workspace/venv_nb/bin/python working/62/reexecute_original.py` (nbclient; kernel cwd forced to
  `working/62/reexec/`; see `reexecution_original.log`)
- **Started:** 8 Dec 2026 01:09:28 UTC. **Finished:** 01:10:00 UTC. **Runtime: 31.7 s** (vs ~20 min for the
  published Kaggle full-data run, which extracted features for 6,640 images from scratch; the local run loads the
  cached `features.csv`, exactly as the notebook is designed to do — see the cache caveat in §3, issue C-07)
- **Exit code:** 0. **Errors:** 0. **Execution counts:** 1–31 sequential, all 31 cells.
- **Stdout/text:** programmatically compared cell-by-cell against the stored outputs — **identical in 28 of 31
  cells; the 3 differing cells differ only trivially** (cells 14 and 16: the `UserWarning` text contains the
  kernel's temp path `/tmp/ipykernel_8686/` in the stored run vs `/tmp/ipykernel_11462/` in the re-execution —
  same warning, same line; cell 21: one trailing blank line). No numeric difference anywhere.
- **Stderr:** exactly two warnings, identical in both runs — cells 14 and 16, `UserWarning: set_ticklabels()
  should only be used with a fixed number of ticks…` (fixed in the corrected notebook, issue C-03).
- **Inline images:** **11 in the re-executed notebook, same as the 11 in the stored original.** (Unlike Project 61,
  this notebook does NOT set the Agg backend — cell 0 imports plain `matplotlib.pyplot` and every figure cell
  calls `plt.show()`, so a plain execution emits `display_data` outputs. No injection was needed or done.)
- **Figure PNGs:** all 11 regenerated PNGs in `reexec/figures/` are **byte-identical** to the project top-level
  `figures/` (all 11 md5s match). The `github/figures/` PNGs all differ (they are the published Kaggle full-data
  run's figures, per REPORT §12 — same pattern as Project 61).
- **Headline numbers reproduced (local SUBSET run — compare like with like):**

| Metric (subset, n=89 test) | Stored output | Re-executed | Delta |
|---|---|---|---|
| LogReg train acc | 0.8072 | 0.8072 | 0 |
| CV mean ± std (3-fold, train only) | 0.6483 ± 0.0323 | 0.6483 ± 0.0323 | 0 |
| Test acc (n=89) | 0.7303 | 0.7303 | 0 |
| Test macro-F1 | 0.7229 | 0.7229 | 0 |
| Train–test gap | 0.0769 | 0.0769 | 0 |
| Learning curve train | 0.9939→0.82 | 0.9939→0.82 | 0 |
| Learning curve CV | 0.3132→0.6435 | 0.3132→0.6435 | 0 |
| Lighting terciles dark/normal/bright | 0.6667 / 0.7241 / 0.8000 (gap 0.1333) | identical | 0 |
| Demo | 2 of 3 (ANT0009 ✓, ANT0133 ✗, ANT0187 ✓) | identical | 0 |
| Classification report | LEAF BLIGHT recall 0.3333 (lowest), DIEBACK 1.0000 (highest) | identical | 0 |
| Permutation importance top | a_std 0.2629 | a_std 0.2629 | 0 |
| `results_summary.csv` (scratch) | — | 0.8072 / 0.6483 / 0.0323 / 0.7303 / 0.7229 | byte-identical to project root file |
| `features_with_split.csv` (scratch) | — | (593, 56) | byte-identical to project file |
| `features.csv` | — | cache loaded, untouched | byte-identical |

  The re-execution is an **exact reproduction of the stored subset run**. The full-data numbers in the github
  notebook / REPORT (test 0.7654, n=827, demo 0/3) are a different run on data that is not on disk; they were
  checked for internal consistency only (§5) and are not reproduced here.
- **Original-file integrity:** md5s recorded BEFORE any run in `working/62/pre_run_md5.txt` (all 644 project
  files, including `data/sample/`) and verified AFTER both runs in `working/62/post_run_md5.txt`:
  **all 644 files OK, byte-identical** (`diff` empty). Both executions ran in scratch dirs; the project folder
  was never written to.

## 2. Issue table (cell-by-cell)

Severity: **Major** = wrong numbers or a broken central claim; **Minor** = real defect with small or bounded
effect; **Info** = observation / limitation, no code change needed. Cell numbers are 0-based as in the dump
(`/tmp/62_cells.txt`); the notebook's own execution counts are 1-based (cell *i* = execution count *i+1*).

| # | Cell(s) | Original code (essence) | Problem | Correction | Test result |
|---|---|---|---|---|---|
| C-01 | 7, 10, 19 | `hh, ss, vv = hsv_np(arr)` computes hue; then `for ch in range(3): hh, _ = np.histogram(arr[:, :, ch], bins=4, ...)` **reuses `hh`** for the per-channel histogram counts; then `f["h_mean"] = hh.mean(); f["h_std"] = hh.std()` | **MAJOR — h_mean/h_std are not hue statistics.** After the loop `hh` is the **blue-channel** histogram (4 bin counts summing to 16,384), so `h_mean` is a constant **4096.0** for every image and `h_std` is that histogram's spread (e.g. 5027.5, 4739.1, 4476.8 on the 3 recomputed images). No hue statistic was ever measured; the feature set as documented is 48 real features + 2 mislabelled columns. Consequences: (a) cell 10's HSV table prints H mean 4096.0 for every class and fig03's H bars (4096) dwarf the S/V bars (~0.2/0.7) — the figure is visually broken as an HSV plot; (b) cell 19's correlation heatmap has a NaN row/column for the constant `h_mean`; (c) REPORT §5 already discloses this and correctly reports S/V only — but the notebook's own stored outputs still print the constant, and any Phase 7 figure check must treat fig03 as saturation/value only. **Scores are unaffected by the defect itself** (a constant column contributes nothing after standardisation — `StandardScaler` maps it to 0), but **fixing it changes scores slightly**, because the fix supplies two real, varying features (see §4). | **Fixed in corrected notebook:** histogram variable renamed `hh` → `hc`, so `hh` keeps the hue array and `h_mean`/`h_std` become the true hue mean/std. | Independent recomputation of `extract_features` on 3 images reproduces all 50 features exactly, h_mean 4096.0 in each (Phase 2 §7); `features.csv` h_mean nunique = 1. Corrected run: h_mean range 0.095–0.577, nunique 593; only h_mean/h_std columns differ between the two feature tables (§4). |
| C-02 | 3 | `sz = inv.groupby("label")["size_bytes"].agg(["count", "mean", "min", "max", "median"]); sz = sz / 1e6` | **Minor — the count column is divided by 1e6 too.** The printed per-class counts are **0.0** for every class (100 / 1e6 rounds to 0.0 at 2 decimals), in both the subset stored output and the github full-data stored output. The MB columns are correct; REPORT §6 quotes the means/min/max (which match the listing exactly, Phase 2 §1.1) and never quotes the count column, so the report is unaffected — but the notebook's own size table is wrong in a visible column. | **Fixed in corrected notebook:** only the byte columns are scaled (`sz[["mean","min","max","median"]] = ... / 1e6`); counts print as 100. | Corrected cell 3 output: counts 100 per class, MB columns unchanged (§4). |
| C-03 | 14, 16 | `ax.bar(CLASSES, ...)` then `ax.set_xticklabels(CLASSES, rotation=20, ha="right")` with no prior `set_xticks()` | **Minor — redundant call, emits the run's only two warnings** (`UserWarning: set_ticklabels() should only be used with a fixed number of ticks…`). `bar()` with a categorical x already sets the tick labels. (Cells 9/10 already use the correct pattern: `set_xticks(x)` before `set_xticklabels`.) | **Fixed in corrected notebook:** `ax.set_xticks(range(len(CLASSES)))` added before each `set_xticklabels` (keeps the 20° rotation). | Re-exec (original): warnings present in cells 14/16 in both stored and re-executed runs. Corrected run: **0 stderr outputs anywhere** (§4). |
| C-04 | 6 | Dedup keeps `sorted(v)[0]` per MD5 set, drops the rest | **Minor — survivor choice is arbitrary and undocumented.** For the 26 full-data cross-class sets this silently decides which disease label survives, by filename order, with no quality/size/source criterion. Counts unaffected. (Same pattern as Project 61's C-04.) | Not changed (any deterministic rule has the same property; a quality-based rule would be a redesign). Documented. | Phase 2 §4; sample brute-force MD5 reproduces the 7 stored sets exactly. |
| C-05 | 23, 25 | `scaler = StandardScaler(); Xtr = scaler.fit_transform(X[tr])` then `cross_val_score(lr, Xtr, y[tr], cv=skf)` and `learning_curve(best_model, best_X, …)` | **Minor — scaler fitted on the full training set before CV.** CV folds are therefore scaled with statistics that include the held-out fold (mild optimistic bias in the CV estimate). Effect is negligible (50 features, 415 samples; fold statistics barely move) and test metrics are unaffected (test is scaled with the train-fit scaler, which is correct). A fully correct design uses `Pipeline(StandardScaler(), LogisticRegression(...))` inside `cross_val_score` / `learning_curve`. | **Not changed** in the corrected notebook: fixing it would rewire cells 23–25 and shift the published CV by ~noise, for no material gain; the limitation is recorded here for Phase 6/10. | Noted; subset CV–test agreement (0.6483 vs 0.7303) shows no sign of a large effect; the gap is dominated by the small test set (n=89). |
| C-06 | 0 | `CANDIDATES` fallback chain; ROOT accepted if **≥1** class folder is found; missing classes only print `MISSING FOLDER` and the run continues | **Minor — partial data is silently accepted.** If only some class folders existed, cells 1–2 would run on a subset of classes with no hard failure (the counts check would print `False` matches, but nothing stops the run). No effect here (all 6 classes found locally and on Kaggle). | Not changed. | Cell 0 stored outputs show all 6 classes found in both runs. |
| C-07 | 7 | Feature cache key = MD5 of `path|size` list only (`features_cache_key.txt`); cache loads if the key matches and the row count fits | **Minor — stale caches are silently trusted, and the key does not cover code.** A code change to `extract_features` (exactly the C-01 fix) does **not** invalidate the cache: re-running the corrected notebook beside the old `features.csv` would reload the defective h_mean/h_std columns. This is the same cache-guard gap as Project 61's C-07. The corrected run in §4 deliberately withheld the cache to force recomputation. | **Not changed** in the corrected notebook (minimal-diff policy); recorded as a Phase 12 item: hash the extractor source into the cache key, or delete stale caches before any re-run. | Demonstrated: corrected scratch dir withheld `features.csv`/`features_cache_key.txt`/`failed_load.json` and recomputed 593 rows from scratch (§4). |
| C-08 | 4 | `except Exception: dims.append((0, 0))` in the dimension scan | **Minor — silent data loss on recompute.** If a file became unreadable, `dims` would silently record (0,0) with no warning. No effect here (0 unreadable). | Not changed. | Phase 2: 0 unreadable of 600. |
| C-09 | 27 | Lighting terciles computed by `pd.qcut` on the **test set's** `lum_mean` only | **Minor — tercile cut points are test-set-dependent.** Cell 18's terciles are computed on all ready images; cell 27 re-cuts on the 89 test images, so "dark" in cell 27 is not the same brightness range as "dark" in cell 18 or in REPORT §6 (full-data terciles). The comparison across the two tables is therefore approximate, not exact. Effect is small (test terciles 30/29/30 vs proportional 30/30/29). | Not changed (re-cutting on the full set would change the reported tercile accuracies; recorded for Phase 6/10). | Subset: dark 0.6667 / normal 0.7241 / bright 0.8000; full-data REPORT: 0.7246 / 0.7273 / 0.8442. |
| C-10 | 2 | `cmp["found"].idxmax()` / `idxmin()` for largest/smallest class | **Info — ties resolve to the first class alphabetically.** On the balanced subset all classes tie at 100, so the stored output says "largest class: ANTHRECNOSE 100 / smallest class: ANTHRECNOSE 100" — true but uninformative. On the full data (no ties) it is correct (HEALTHY 1950 / GALL 635). | Not changed. | Stored subset output; github full-data output correct. |
| C-11 | 23–24, 29 | `best_name = res.loc[0, "model"]` with only one model in RESULTS; quality gate at 0.90; gap flag at 0.05; underfit check CV < 0.80 | **Info — model selection is not performed in this notebook.** Only LogisticRegression is trained here; the 5-model comparison lives in the work notebook `62-mango-leaf-disease-full-5models-executed.ipynb` (36 cells), whose stored table matches `results_summary_all_models.csv` exactly (verified §5). Within this notebook the "best model" is a table of one. The 0.90 / 0.05 / 0.80 thresholds are the author's stated choices; the notebook reports the subset gap 0.0769 honestly ("MILD GAP ABOVE 0.05 TOLERANCE") and the full-data gap 0.0107 honestly ("NOT OVERFIT"). | Not changed. | Verified: no hard-coded metric literals (scan §0); `results_summary_all_models.csv` rows match the work notebook's cell-28 stored table exactly. |
| C-12 | 7 | `im.draft("RGB", (256, 256))` before `convert("RGB")` + `resize((128, 128))` | **Info — JPEG decoder hint.** `draft()` asks the decoder for a reduced-resolution decode; the image is then resized to 128×128 anyway, so the effect on the extracted features is negligible, but the decoded pixels are not byte-identical to a full decode + resize. Deterministic (same library, same result — verified by the exact 3-image recomputation). | Not changed. | 3-image recomputation matches `features.csv` exactly (Phase 2 §7). |
| C-13 | 30 (work nb) | The 36-cell work notebook's cell 30 ("fix cell") retrains the worst-gap model with regularisation and prints AFTER numbers — ExtraTrees test 0.6292 → **0.6067** (worse) — but never writes them back into RESULTS | **Info — the "fix" made the model worse on test and was correctly not kept.** `results_summary_all_models.csv` still carries the original ExtraTrees row (0.6292). The final 31-cell notebook drops the fix cell (and the other 4 model cells) via `make_final.py`, which also rewrites the quality-gate overfit line from "OVERFIT GAP PRESENT, see fix cell" to "MILD GAP ABOVE 0.05 TOLERANCE, see learning curve". The provenance chain (work notebook → `make_final.py` → original notebook → github notebook) is fully traceable from the files on disk. | Not changed (the fix cell is not in the audited notebook). Recorded so Phase 8 does not mistake the printed AFTER numbers for results. | Work-notebook cell-30 stored output; `results_summary_all_models.csv` unchanged. |
| C-14 | 0, 6 | Cell 0's first CANDIDATE (`/kaggle/input/mangoleafds2025/original_dataset`) was not the one used on Kaggle | **Info — fallback worked as designed.** The github notebook's stored cell-0 output shows ROOT = `/kaggle/input/datasets/pankajsthakre/mangoleafds2025/original_dataset` (the second candidate). No defect; the fallback chain is the reason the published run worked. | Not changed. | Github cell-0 stored output. |

**Issue counts:** Major 1 (C-01); Minor 8 (C-02 through C-09); Info 5 (C-10, C-11, C-12, C-13, C-14).
**No hard-coded results found.** No manually inserted outputs found (all stored outputs are genuine execution
transcripts — the 11 inline images are produced by `plt.show()` in the run itself, not injected). No imports of
unlisted packages; no paths outside the dataset candidates; no test-data use for tuning (scaler + CV on train
only; test touched only for final evaluation in cells 26–30, except the C-09 tercile cut and the C-05 pre-CV
scaler fit, both recorded above).

## 3. What the re-execution did and did not verify

- **Verified:** all 31 cells run to completion from a clean kernel with 0 errors; every printed number reproduces
  the stored subset transcript exactly (modulo the two trivial diffs in §1); the subset headline (test 0.7303,
  macro-F1 0.7229, CV 0.6483 ± 0.0323) is a genuine computation, not a literal; all 11 figure PNGs regenerate
  byte-identically; `results_summary.csv` and `features_with_split.csv` regenerate byte-identically.
- **Not verified by the re-execution alone (cache caveat):** cell 7 loaded the cached `features.csv` copied from
  the project folder, so the re-execution did not recompute feature extraction. Extraction was instead verified
  **independently** in Phase 2 (exact recomputation on 3 images spanning the range, including the smallest file
  and a duplicate-set member) and by the corrected run in §4, which recomputed all 593 rows from scratch with
  the cache withheld. The cached-CSV design means a plain re-run cannot detect a stale cache — see C-07.
- **Not verified at all in this phase (full-data limitation):** the github notebook's stored outputs (test 0.7654,
  n=827, demo 0/3, 934 MD5 sets, 1,133 removed, 26 cross-class sets) are a Kaggle run on data that is not on
  disk. They are checked for internal consistency in §5 only. The corrected notebook's full-data effect is
  therefore also unmeasured: on the subset the hue fix moves test accuracy by −0.0112 (1 image of 89); the
  corresponding full-data movement is unknown and must not be guessed (Phase 12 must re-run the corrected
  notebook on the full data if access is ever obtained).
- **The 5 non-kept model rows** (XGBoost, SVM, RandomForest, ExtraTrees) are not trained by this notebook at all;
  they come from the work notebook and are labelled subset-run values in `results_summary_all_models.csv`. This
  audit verifies that file matches the work notebook's stored table (§5) but does not re-execute the 5-model
  notebook (Phase 5/6 scope).

## 4. Corrected notebook

- **File:** `~/workspace/master-research-audit/working/62/62-corrected.ipynb` (31 code cells, 0 markdown, 0 comments,
  0 docstrings — verified programmatically with `tokenize` + `ast`; outputs/execution counts stripped before
  execution). Built by `working/62/build_corrected.py` from the original with asserted string replacements.
- **Fixes applied (exactly 4 cells changed, nothing else):**
  1. **Cell 7 (C-01):** histogram loop variable `hh` → `hc` (2 lines). `h_mean`/`h_std` now carry the true hue
     mean/std from `hsv_np()`.
  2. **Cell 3 (C-02):** only the byte columns (`mean`, `min`, `max`, `median`) are divided by 1e6; the `count`
     column is left as an integer.
  3. **Cell 14 (C-03):** `ax.set_xticks(range(len(CLASSES)))` added before `set_xticklabels`.
  4. **Cell 16 (C-03):** same fix as cell 14.
- **What was deliberately NOT changed:** the dedup survivor rule (C-04); the pre-CV scaler fit (C-05); the
  ≥1-class ROOT acceptance (C-06); the cache key (C-07); the silent `(0,0)` dims fallback (C-08); the test-set
  tercile re-cut (C-09); the asserted single-model selection (C-11); the `draft()` call (C-12). `build_notebook.py`
  and `make_final.py` were NOT updated (the executed notebook is the deliverable; the builders are build-time
  artefacts).
- **Corrected re-execution:** `working/62/reexecute_corrected.py` (nbclient, same scratch pattern as §1, but in
  `working/62/reexec_corr/` with the feature cache **withheld** so the fixed extractor recomputes all 593 rows
  from scratch). Started 8 Dec 2026 01:10:48 UTC, finished 01:12:03 UTC. **Runtime 74.4 s** (feature extraction
  ~0.25 s/image dominates). **0 errors, 31 cells, execution counts 1–31 sequential.**
  Log: `working/62/reexecution_corrected.log`. The delivered `62-corrected.ipynb` is the executed transcript;
  the pre-execution clean source is preserved as `reexec_corr/62-corrected-run.ipynb`.
- **Fix verification — feature table:** corrected `features.csv` is (593, 54), 0 NaN, same file order as the
  original; **only `h_mean` and `h_std` differ** (all other 48 feature columns byte-identical in value).
  Corrected `h_mean` range 0.095–0.577 (nunique 593, was 1); `h_std` range 0.024–0.416 (nunique 593).
  Per-class hue means: ANTHRECNOSE 0.329, DIEBACK 0.354, GALL 0.336, HEALTHY 0.365, INSECT 0.356, LEAF BLIGHT
  0.337 — hue separates the classes weakly (max spread 0.036), which is consistent with the small score movement
  below. Neither `h_mean` nor `h_std` enters the corrected top-15 permutation importances.

### Corrected-run results (subset, like-with-like — compare ONLY against the subset original, never against 0.7654)

| Metric | Original (subset) | Corrected (subset) | Delta |
|---|---|---|---|
| Train acc | 0.8072 | 0.8096 | +0.0024 |
| CV mean ± std | 0.6483 ± 0.0323 | **0.6772 ± 0.0440** | +0.0289 / +0.0117 |
| Test acc (n=89) | 0.7303 | **0.7191** | −0.0112 (1 image: 65 → 64 correct) |
| Test macro-F1 | 0.7229 | **0.7138** | −0.0091 |
| Train–test gap | 0.0769 | 0.0905 | +0.0136 (still "MILD GAP ABOVE 0.05") |
| Learning curve train (sizes 55–276) | 0.9939 / 1.0000 / 0.9293 / 0.9045 / 0.8200 | 0.9939 / 1.0000 / 0.9293 / **0.8894** / **0.8237** | −0.0151 / +0.0037 at the two largest sizes |
| Learning curve CV | 0.3132 / 0.3928 / 0.5639 / 0.6338 / 0.6435 | 0.3132 / **0.3952** / **0.5712** / 0.6338 / **0.6724** | +0.0024 / +0.0073 / +0.0289 at the largest size |
| Lighting dark / normal / bright | 0.6667 / 0.7241 / 0.8000 (gap 0.1333) | **0.6333 / 0.6897 / 0.8333 (gap 0.2000)** | −0.0334 / −0.0344 / +0.0333 |
| Demo | 2 of 3 (ANT0009 ✓, ANT0133 ✗, ANT0187 ✓) | **2 of 3, same files, same verdicts** | 0 |
| Per-class F1 | ANTH 0.7586, GALL 0.7429, HEALTHY 0.8387 (others unchanged) | ANTH **0.7333**, GALL **0.6857**, HEALTHY **0.8667** | −0.0253 / −0.0572 / +0.0280 |
| Permutation importance top | a_std 0.2629 | a_std **0.2404** (still #1); top-15 reordered (hist_11, lbp_9, green_frac enter; lbp_6, edge_mean, largest_frac leave) | — |
| Cell 3 counts | 0.0 per class | **100 per class** | fixed |
| Cell 10 HSV H mean | 4096.0 per class | **0.329–0.365 per class** | fixed |
| Warnings (stderr) | 2 (cells 14, 16) | **0** | fixed |
| Figures changed vs original run | — | fig03 (HSV), fig08 (correlation), fig10 (learning curve), fig11 (confusion), fig12 (importance) — exactly the 5 figures the fixes touch; the other 6 are byte-identical | as expected |

  **Reading:** REPORT §10 item 1's expectation ("re-run and confirm the scores do not move") is **wrong as
  stated** — the fix does not merely relabel a constant column, it supplies two real features, so movement is
  expected, and it is small and directionally mixed: CV *rises* 2.9 points while test *falls* 1.1 points (one
  test image). On n=89 that is within noise; no claim about the full-data effect can be made from this run.
  The honest statement for Phase 12/22 is: "the hue fix changes the subset test accuracy from 0.7303 to 0.7191
  and CV from 0.6483 to 0.6772; the full-data effect is unmeasured."
- **Post-run original-file md5 verification:** all 644 files in `pre_run_md5.txt` OK after both runs
  (`post_run_md5.txt`, `diff` empty). The corrected runs wrote only to their scratch dirs.

## 5. Evidence — the github (full-data) notebook's stored outputs, checked for internal consistency

The github notebook's code is identical to the original's (verified: all 31 cell sources equal); only its stored
outputs differ — they are the Kaggle full-data run's transcript. Spot-verified against REPORT.md (this is a
consistency check, not a re-execution):

| Check (github notebook stored output) | Value | REPORT.md | Match |
|---|---|---|---|
| Total files / per-class counts | 6,640; 886/1,084/635/1,950/1,136/949; 16.959 GB | §2/§6 | ✅ (and §1.1 of Phase 2, from the listing) |
| Counts match published | all True; HEALTHY 1950 largest; GALL 635 smallest; ratio 3.07; healthy share 0.2937 | §6 | ✅ |
| File sizes (cell 3) | means 2.60/2.57/2.37/2.46/2.60/2.75; min 0.05; max 4.50; **counts 0.0 (C-02 present)** | §6 | ✅ values; ❌ counts (C-02) |
| Dimensions (cell 4) | mean 3146.51 × 3414.43; 90 pairs; (2268,4032): 2,942; (4032,3024): 2,163; (4032,2268): 703; 0 zero-size | §6 | ✅ |
| Duplicates (cell 6) | 936 same-size groups / 2,072 files; 934 MD5 sets; 1,133 beyond first; 26 cross-class | §5.6/§6 | ✅ same-size stage (Phase 2); MD5 stage unverifiable locally |
| Readiness (cell 20) | 6,640 found; 0 unreadable; 1,133 removed; 5,507 ready; 0 NaN; 0 dup rows | §6 | ✅ internally |
| Split (cell 21) | train 3,854 / val 826 / test 827; per-class table as REPORT §6 | §6 | ✅ |
| Model (cell 23) | train 0.7761, CV 0.7566 ± 0.0094, test 0.7654, macro-F1 0.7413 | §7.1 | ✅ |
| Lighting (cell 27) | dark 0.7246 (276), normal 0.7273 (275), bright 0.8442 (276), gap 0.1196 | §7.4 | ✅ |
| Quality gate (cell 29) | gap 0.0107, NOT OVERFIT, underfit CHECK (CV < 0.80), 90% not reached | §8 | ✅ |
| Demo (cell 30) | 0/3: ANT0014, ANT0026, ANT0032 — all true ANTHRECNOSE | §9 | ✅ |
| Work notebook cell 28 vs `results_summary_all_models.csv` | 5 rows identical (LogReg 0.7303, XGB 0.6517, SVM 0.6404, RF 0.6404, ET 0.6292) | §7.1 (subset values cited as selection-run) | ✅ |

No internal contradiction was found between the github notebook's stored outputs and REPORT.md/README.md other
than C-02 (present in both notebooks' stored outputs) and the known two-results-files discrepancy (Phase 2 §8).

## 6. Open items for later phases

1. Re-run the corrected notebook on the **full data** if access is ever obtained, and report the full-data
   deltas for the hue fix (test/CV/demo) — currently unmeasured; do not infer them from the subset.
2. Strengthen the feature-cache key (C-07) or delete stale caches before any re-run (Phase 12).
3. Decide the pre-CV scaler design (C-05) and the test-set tercile cut (C-09) in Phase 6/10.
4. Resolve the 26 cross-class duplicate sets and run the pHash near-duplicate audit (Phase 2 §11; Phase 4
   open item 1) — both blocked on full-dataset access.
5. Reconcile the two `results_summary.csv` files (Phase 8); cite only the full-data row in the final paper.

---
*Phase 3 code audit complete. Original notebook and all 644 original files verified byte-identical after both
runs (see §1/§4). All subset-vs-subset comparisons are labelled as such; no full-data number is claimed as
re-executed.*
