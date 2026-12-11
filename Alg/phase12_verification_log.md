# Phase 12 verification log — Project 62 (Mango Leaf Disease Classification)

- Worker: Phase 12 subagent (depth 2/2), parent orchestrator 0eb536b7
- Date: 8 Dec 2026 (runs 03:22–03:35 UTC; delivered run 03:27–03:35 UTC)
- Deliverables in `working/62/final/`: `62-final.ipynb` (executed, delivered),
  `62-final-clean.ipynb` (pre-execution source), `REPORT-corrected.md` (497 lines),
  `results_summary.csv` (21 rows), `figures/` (12 PNGs, 300 dpi),
  `build_final.py`, `run_final.py`, `execution_final.log`,
  `62-final-run2-executed.ipynb` + `execution_final_run2.log` (archived run 2, superseded only by the fig11 margin fix),
  `run/` (scratch: executed-run CSVs + figures + features).

## 1. Execution evidence (three runs — only the third is the delivered transcript)

| Run | Start (UTC) | Outcome | Wall time | Errors | Exec counts | Inline images |
|---|---|---|---|---|---|---|
| 1 | 01:46:20 | KILLED by a runtime restart at ~02:27 (kernel pid 18010 + run_final.py gone; no transcript written). Progress at kill: through N4 (ablation.csv written), N7/N8 pending. No deliverable. | — | — | — | — |
| 2 | 02:27 | COMPLETED, exit 0. 0 errors, exec 1–40 sequential, 12 inline images, 0 stderr. Archived as `62-final-run2-executed.ipynb`. | 3316.2 s (55.3 min) | 0 | 1–40 | 12 |
| 3 (delivered) | 03:27 | COMPLETED, exit 0. 0 errors, exec 1–40 sequential, 12 inline images, 0 stderr. Machine quiet (sibling worker 63 finished before this run). | 479.5 s (8.0 min) | 0 | 1–40 | 12 |

- Runs 1–2 ran under heavy CPU contention (sibling worker 63's `phase5_6_analysis.py`
  at ~70% CPU on a 1.5-CPU cell; XGB `hist` fits are the bottleneck — 63's own log
  shows one XGB 5-fold CV taking 306 s). The sibling process was never touched.
- Run 3 was a full clean re-execution from the rebuilt clean notebook (cache withheld,
  features recomputed from scratch). All run-3 CSV values are **identical** to run 2
  on every row (five_model, repeated_seeds, ablation, nested_holdout, results_summary).
- No image injection was needed: the inline backend stored all 12 figure images
  natively (12 `image/png` display_data outputs). The Agg fallback in the task was not triggered.
- `execution_final.log` (run 3) records: `EXECUTION COMPLETED, exit 0`, `cells with error
  outputs: 0`, `sequential 1..N: True`, `inline image/png display_data outputs: 12`,
  `stderr stream outputs: 0`.

## 2. Headline reproduction

### Subset corrected run (600-image sample, 593 clean rows) — REPRODUCED by the final notebook
| Quantity | Final notebook (run 3) | Phase 5+6 / corrected notebook | Match |
|---|---|---|---|
| LogReg test accuracy (n=89) | 0.7191 (64/89) | 0.7191 | yes |
| LogReg test macro-F1 | 0.7138 | 0.7138 | yes |
| LogReg CV mean (Pipeline, per-fold) | 0.6724, folds [0.6259, 0.6667, 0.7246] | 0.6772, folds [0.6187, 0.6884, 0.7246] | see note |
| CV spread | sample std 0.0496 (ddof=1); population std 0.0405 | sample std 0.0538 / population 0.0440 (pre-scaled CV) | see note |
| LogReg Wilson 95% CI (test) | (0.6182, 0.8019) | (0.6182, 0.8019) | yes |
| LogReg log-loss / Brier / ECE-5 | 0.8139 / 0.3897 / 0.0399 | 0.8139 / 0.3897 / 0.0399 | yes |
| Demo (final prediction cell) | 2/3 correct (ANT0009 ✓, ANT0133 ✗→LEAF BLIGHT, ANT0187 ✓) | 2/3 | yes |
| Per-class (subset): LEAF BLIGHT recall / F1 | 0.3333 / 0.3571; DIEBACK 1.0000 | same | yes |
| Learning curve endpoints | train [0.9939…0.8237], CV [0.3132…0.6724] | — | recorded |
| Lighting terciles (test re-cut) | dark 0.6333 (n=30) / normal 0.6897 (n=29) / bright 0.8333 (n=30); gap 0.2000 | gap 0.2000 | yes |

- CV note: the final notebook moves the scaler inside a `Pipeline` for CV (M2/S1
  requirement). Pipeline CV mean 0.6724 vs pre-scaled CV 0.6772 = −0.48 points, inside
  the quantified ≤0.72-point bound from Phase 5+6; per-fold scores changed for folds
  1–2 (0.6259/0.6667 vs 0.6187/0.6884) because each fold now scales from its own
  training folds only. Test numbers are unaffected (same fit, same split).
- The 90%+ gate: `90 percent accuracy reached by any of the five models on test: False`,
  best test accuracy 0.7191 (cell 25); gate restated in macro-F1 terms (cell 39):
  macro-F1 0.90 not reached on either scale. Only LogReg is kept as the final model.

### Full-data headline — STORED OUTPUT ONLY, never re-verified (disclosed everywhere)
- LogReg test 0.7654 (n=827, 633 correct), macro-F1 0.7413, train 0.7761,
  3-fold CV 0.7566 ± 0.0094 (population std), demo 0/3. Source: published github
  notebook's stored outputs. Full dataset (6,640 images / 16.959 GB) not on disk;
  not downloaded (user's small-files-only rule). Labelled as stored output in the
  notebook's summary cell (cell 33), in `REPORT-corrected.md` §0/§2/§7, and in
  `results_summary.csv` row 21 (`full_data_published_STORED_OUTPUT_NOT_REVERIFIED`).

## 3. MUST-FIX 12/12 — disposition (all DONE)

| # | Item | Evidence in the final deliverables |
|---|---|---|
| M1 | "first model" → "first classical" everywhere | REPORT §0 + 6 occurrences of "first classical"; the only remaining "first model" string is inside the §0 revision note itself, explaining the change. |
| M2 | Selection account rewritten; test-selection disclosed | REPORT §5.19 + abstract sentence "Model selection used the test set; no untouched holdout exists…"; notebook cell 25 disclosure print + cell 33 summary; val selection implemented (XGB selected by val macro-F1 0.6736) and nested CV redesign executed (S1). Winner's-curse numbers (+1.82 mean, p95 +8.99 corrected) stated in REPORT. |
| M3 | fig03/fig08 replaced with corrected versions | Final figures are re-rendered from the corrected features at 300 dpi with titles/n (not byte-identical to the 100 dpi `reexec_corr/` files — titles + dpi changed the bytes). Content verified: h_mean per class 0.329–0.365 (true hue), h_std ~0.19–0.21, no 4096 anywhere (`run/features.csv` check); fig03 H bars vary per class; fig08 complete diagonal, no NaN white cross (visually checked). Caption notes added in REPORT. |
| M4 | Full-data counts qualified as stored-output claims | REPORT §2/§4/§5/§6 carry the qualifier wherever the 1,133 / 26 / 5,507 counts appear; sample-scale equivalents (7 sets / 7 files / 0 cross-class) kept separate. |
| M5 | §10 item 1 fixed with measured corrected-subset deltas | REPORT carries the verbatim replacement: test 0.7303 → 0.7191, CV 0.6483 → 0.6772, macro-F1 0.7229 → 0.7138, lighting gap 0.1333 → 0.2000, per-fold 0.6187/0.6884/0.7246, demo still 2/3; "full-data effect unmeasured". |
| M6 | 5-model comparison subset-only; "LogReg wins" downgraded | Notebook cell 25 table + fig09 labelled "subset run only (test n=89)"; REPORT states the subset-only table, the missing full-data ranking, McNemar p-values (SVM 1.0000, XGB 0.3323, RF 0.3323, ET 0.2379; none significant incl. Bonferroni), and the 5-seed record (LogReg 2/5, SVM 3/5, higher mean 0.6921 vs 0.6809). Strongest wording used: "highest point estimate on the seed-42 test split". |
| M7 | LEAF–INSECT pair claim corrected | REPORT §7.2 + §2 name LEAF BLIGHT ↔ INSECT DAMAGE WEBBER (31 cross-errors: 19 + 12) vs ANTHRECNOSE ↔ LEAF BLIGHT (20); subset confusion counts tabulated (S8); notebook fig11 + cell 36 per-class table agree. |
| M8 | 16 overreaching sentences O-1–O-16 rewritten | REPORT rewritten per §4.3 wordings (O-4/O-5 via M6 §8.3 replacement; O-6 0.47%/0.2-pt/worst-case 3.14-pt bound; O-8 "consistent with — but does not prove"; O-9 robustness weakness; O-10 selection caveat on CV/test agreement; O-11 hardest-class correction; O-13 corrected-features wording; O-15 label-readiness caveat; O-16 "might move accuracy (all untested)"). |
| M9 | Licence + DOIs added | REPORT: CC BY-SA 4.0 with Pankaj Thakre attribution + share-alike (4 mentions); dataset DOI 10.34740/KAGGLE/DSV/14384560; Thakre & Chakole 2026 DOI 10.1007/s13042-026-03201-6; CBAM-LeafGAN cited with 2027 date + journal only, flagged incomplete (no volume/pages/DOI invented); library versions recorded (scikit-learn 1.9.1, NumPy 2.5.5, pandas 3.1.1, matplotlib 3.11.2, scipy 1.18.1, Pillow 13.0.0, XGBoost 3.4.1). |
| M10 | Macro-F1 leads; CIs; CV ± definition stated | Headline format macro-F1-first with Wilson CIs in REPORT (full-data 0.735–0.793; subset 0.618–0.802) and notebook (Wilson per model in cell 25); "± is the sample std (ddof=1)" stated in notebook cells 23/25/39 with population std alongside; per-fold CV scores printed; per-class CIs in REPORT §7.2; quality gate restated in macro-F1 terms. |
| M11 | Two results_summary.csv files labelled | `final/results_summary.csv` (21 rows) has a provenance column per row; the two project files are labelled in REPORT §12 (top-level = subset run 0.7303; github/ = full-data stored-output run 0.7654). Original project files untouched (see §7). |
| M12 | Lighting shortcut disclosed as a risk; test-only tercile re-cut | REPORT §7.4 + §7.5: brightness-only rule 0.2402, P(GALL\|dark) 2.27× prior, GALL over-predicted +17 full-data / +5 subset, tercile re-cut disclosure, luminance-drop arm result (no change — see §4 S5). |

## 4. SHOULD-FIX disposition

| # | Item | Status | Evidence |
|---|---|---|---|
| S1 | Nested group-aware CV + locked holdout × 3 seeds | DONE at sample scale | Notebook cell 32 (N8): 587 pHash groups, outer 80/20 group-aware split, max class-share drift 0.56 pts (limit 3), inner 3-fold group-aware CV, scaler in Pipeline, selection by inner-CV macro-F1. LogReg selected at all 3 seeds (inner-CV macro-F1 0.6622/0.6788/0.6821, mean 0.6744). Locked-holdout macro-F1 means (n=119/seed): LogReg 0.6579 ± 0.029 (range 0.6335–0.6900, acc mean 0.6695); SVM 0.6163 ± 0.0519; RF 0.5928 ± 0.0452; XGB 0.5878 ± 0.0652; ET 0.5967 ± 0.0416. `nested_holdout.csv` written. Nested estimate (0.6579) sits below the seed-42 test estimate (0.7138) — the selection optimism removed. |
| S2 | Full-data pHash audit + grouping precondition | PARTIAL — sample scale only; full-data BLOCKED | Notebook cell 31 (N7): 593 images, Hamming ≤ 4 transitive closure: 6 near-duplicate pairs, 3 cross-split, 6 groups > 1, largest group 2, 12 images in groups (2.02%). Full-data audit on 5,507 images BLOCKED (dataset not on disk; do not download). Full-data leakage floor stays uncomputable — disclosed as an unmeasurable residual risk (X2), never as zero. |
| S3 | Full-data 5-model run | NOT DONE — blocked on dataset access | Same block as S2. REPORT states it; the final notebook's 5-model table is subset-only. |
| S4 | Deep-learning comparator | NOT DONE — torch unavailable | Notebook cell 30 (N6): `torch available: False`, import error `ModuleNotFoundError`; EfficientNetB0/small-CNN comparator explicitly NOT DONE, stays open for Phase 22. Verified: `torch` is not installed anywhere on the machine. |
| S5 | Luminance ablation / brightness-normalisation arm | HALF DONE | Notebook cell 29 (N5): dropping all six luminance features changes NOTHING — test 0.7191 / macro-F1 0.7138 and dark-tercile 0.6333 identical with/without. The brightness gap (0.2000) lives in the images, not in those features. The per-image brightness-normalisation arm was NOT run (needs feature re-extraction) — stays future work. |
| S6 | Audit ablation folded into the final notebook | DONE (LogReg only) | Notebook cell 28 (N4): full_50 CV 0.6724/test 0.7191/F1 0.7138; colour-only_35 CV 0.6484/test 0.6404/F1 0.6312; texture-only_12 CV 0.4313/test 0.4607/F1 0.4271; no-hue_48 CV 0.6507/test 0.7079/F1 0.6997; no-colour-hist_38 CV 0.6532/test 0.7416/F1 0.7358 (test rises while CV falls — no feature dropped on this evidence). Per-model ablation NOT done (N7) — ordering is LogReg-only, stated as such. |
| S7 | Calibration in the final notebook | DONE | Notebook cell 25: log-loss / Brier / ECE-5 per model (LogReg 0.8139/0.3897/0.0399; RF 0.9439/0.4641/0.1609; XGB 0.8580/0.4348/0.1383; ET 0.9820/0.4819/0.1106; SVM none — probability=False). 5-bin ECE (n=89 cannot support 10 bins), stated in the cell. |
| S8 | Confusion-count tables + error-direction analysis | DONE | REPORT §7.2 (full-data counts from fig11 + subset corrected counts); notebook cell 36 per-class table + fig11. Most-confused pair corrected per M7. |
| S9 | Figures at 300 dpi, titles/n/captions | DONE (with one fix-and-rerun, see §5) | All 12 figures 300 dpi (verified from PNG headers: 299.9994), titles with figure numbers + n. fig11's clipped y-label found on visual check, fixed (left=0.26), notebook rebuilt and fully re-executed (run 3). |
| S10 | Full references + small disclosures (14 Minors) | DONE | REPORT carries the LAB table, library versions, corrected "23 EDA cells" → 12, edge_frac wording, §5.9/§12 corrections, pre-CV scaler caveat, population-vs-sample std note, and the reference list with verified DOIs. The 97% hybrid figure is never cited. |

## 5. Figures — visually checked

Checked by reading the rendered PNGs: fig01 (sample grid), fig02 (RGB means),
fig03 (HSV means — corrected, H bars vary 0.33–0.36), fig04 (brightness hist),
fig05 (green fraction), fig06 (LBP hist), fig07 (edge density), fig08 (correlation
heatmap — corrected, complete diagonal, no NaN cross), fig09 (five-model chart,
labelled "subset run only (test n=89)"), fig10 (learning curve, endpoints match
cell 35 print), fig11 (confusion matrix), fig12 (top-15 importances, all labels visible).
All 12 carry titles with figure numbers and n; all 12 are 300 dpi.

- **fig11 defect found and fixed:** run 2's fig11 clipped the y-label
  "INSECT DAMAGE WEBBER" to "SECT DAMAGE WEBBER" — the `left=0.14` margin in
  `build_final.py` was insufficient. Verified on a standalone render of the identical
  cell code that `left=0.26` fixes it; updated `build_final.py`, rebuilt the clean
  notebook, and fully re-executed (run 3). Delivered fig11 shows all six class labels
  in full plus the "true" y-label; the delivered PNG is byte-identical to the verified
  standalone test render (sha256 b2ce6640…).

## 6. Format verification (delivered notebook, programmatic)

- 40 cells, all code; 0 markdown cells.
- 0 comments (tokenize scan of every cell source).
- 0 docstrings (ast scan).
- Last cell is the final prediction cell: 3 test samples, predicted AND true label,
  CORRECT/WRONG verdict each, "demo correct: 2 of 3".
- Model names unambiguous and labelled (LogisticRegression (multinomial, balanced)
  as the kept model; five-model table names all five).
- Execution counts 1–40 sequential; 0 error outputs; 0 stderr outputs; 12 inline images.

## 7. Originals unchanged

- `working/62/post_run_md5_phase12.txt` (644 files, `find -print0 | sort -z | xargs -0
  md5sum` from inside the project folder — the `-print0` form is required because
  directory names contain spaces, e.g. "GALL MILDGE DAMAGE"; a first attempt with
  plain `xargs` broke on those names and was discarded, not used).
- `diff pre_run_md5.txt post_run_md5_phase12.txt`: **empty**.
- Independent check: `md5sum -c pre_run_md5.txt`: **644/644 OK**, 0 failures.
- Named `post_run_md5_phase12.txt` rather than overwriting Phase 3's
  `post_run_md5.txt` (which is Phase 3's own evidence).
- All runs executed in scratch dirs (`final/run/`); the project folder was only read
  (via the `data/` symlink). Nothing written to Kaggle/GitHub.

## 8. New finding (verified after the runs): row-order sensitivity of the tree fits

- The repeated-seeds cell's seed-42 tree rows differ from the same-configuration
  five-model cell by one test image each (RF 0.6517 vs 0.6629, XGB 0.6742 vs 0.6629,
  ET 0.6404 vs 0.6517) while LogReg/SVM reproduce exactly.
- Mechanism verified with a scratch script (`/tmp/rf_test.py` + a direct follow-up):
  the five-model cell fits on boolean-mask rows (ascending order); the repeated-seeds
  cell fits on `train_test_split`'s shuffled index order — same row set, different
  order. Reproducing both orders gives exactly the two observed numbers for all three
  tree models. The tree builders are sensitive to row order (tie-breaking on the
  quantised features); LogReg/SVM are order-invariant.
- The difference reproduces identically in runs 2 and 3, so it is deterministic
  row-order sensitivity, NOT run-to-run noise. An earlier draft sentence blaming
  parallel (`n_jobs=-1`) non-reproducibility was wrong and has been corrected in
  REPORT-corrected.md §7.3. The ranking-fragility conclusion stands (one image =
  1.1 test points), with the correct mechanism.

## 9. Residuals for Phase 22 (carry forward)

1. Full-data pHash audit + grouped split (S2) and full-data 5-model run (S3) — blocked
   on dataset access (16.959 GB not on disk; do not download).
2. Deep comparator (S4) — torch not installed; no deep model run on these splits.
3. Per-image brightness-normalisation arm (S5 second half) — needs feature re-extraction.
4. Per-model ablation (N7) — does the LogReg feature-group ordering hold for the SVM?
5. Agronomist review of the 26 cross-class duplicate sets + LEAF BLIGHT errors (N1).
6. Thakre & Chakole 2026 scores not retrieved (N2) — cite for method only, never an accuracy.
7. 97% hybrid figure unverified (N3) — never cite.
8. Per-class calibration breakdown (N4); hash-identical pair review INS0966/LEA0276, GAL0013/GAL0051 (N5).
9. The unmeasurable residuals X1–X6 (full-data headline never re-verifiable; full-data
   leakage floor uncomputable; label-error rate unbounded beyond the 26 sets; no leaf/
   tree/orchard IDs; single device/state, no external validation; test-selection bias
   in 0.7654/0.7413 disclosable but never removable) — all disclosed in REPORT-corrected.md.
10. Row-order sensitivity (§8): the repeated-seeds cell and the five-model cell fit
    tree models on differently-ordered rows; a future rebuild should fit both cells
    from one canonical row order so the seed-42 tree rows agree exactly.
