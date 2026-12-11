# Project 62 — Mango Leaf Disease Classification (MangoLeafDS2025)

**Delivery folder:** `~/workspace/master-research-audit/Project_62_Mango_Leaf_Disease/Alg/`
**Audit:** Master Research Audit, Project 62 (Scope A — Kaggle 58–65). Phases 1–12 + 22 complete; this folder is the Phases 13/14/15 delivery (final structure, quality control, packaging).
**Author:** Muhammad Zain Mushtaq
**Dataset:** MangoLeafDS2025 — Kaggle `pankajsthakre/mangoleafds2025` (6,640 iPhone field photos, 6 classes; clean set 5,507 after MD5 duplicate removal). Dataset DOI: 10.34740/KAGGLE/DSV/14384560.

## Headline results

**Subset run — reproduced locally by the final notebook (primary, verified).** 600-image sample, 593 clean rows:

- **LogisticRegression (multinomial, balanced), test accuracy 0.7191** (64 / 89), Wilson 95% CI [0.6182, 0.8019]
- **Macro-F1 0.7138**; log-loss 0.8139, Brier 0.3897, ECE-5 0.0399
- **Pipeline 3-fold CV 0.6724 ± 0.0496** (sample std; per-fold 0.6259 / 0.6667 / 0.7246)
- Demo (first three test images): 2 / 3 correct
- Validation redesign at sample scale (nested group-aware CV + locked holdout × 3 seeds): holdout macro-F1 mean LogReg **0.6579 ± 0.029** (range 0.6335–0.6900, holdout n=119/seed) — the selection optimism is removed; the nested estimate sits below the seed-42 test estimate (0.7138).

**Full-data run — published stored output, NEVER re-verified (labelled as such everywhere it appears):**

- **Test accuracy 0.7654** (633 / 827), **macro-F1 0.7413**, train 0.7761, 3-fold CV 0.7566 ± 0.0094, demo 0 / 3
- The full 6,640-image / 16.959 GB dataset is **not on disk** (only the 600-image sample); the 0.7654 rests on the published Kaggle run's stored outputs + the file listing. It is quoted as a stored output in the notebook (cell 33), the corrected report (§0/§2/§7) and the paper (Abstract and Limitations included) — never as a verified measurement.

**Qualifications (read before quoting any headline):** the 5-model comparison is subset-only (test n=89) and the ranking is noise — no pairwise difference is significant (McNemar, Bonferroni: none), LogReg wins 2/5 seeds while SVM wins 3/5 with the higher 5-seed mean (0.6921 vs 0.6809); model selection in the original study used the test set (no untouched holdout) — the winner's-curse correction is +1.82 accuracy points mean, p95 +8.99 (corrected features). LEAF BLIGHT is the hardest class (full-data recall 0.5495; subset 0.3333) and the most-confused pair is LEAF BLIGHT ↔ INSECT DAMAGE WEBBER (31 cross-errors), not ANTHRECNOSE ↔ LEAF BLIGHT. The label-noise worst-case floor on the full-data headline is **0.7340 accuracy / 0.6941 macro-F1** (all 26 cross-class MD5 survivors in test and counted correct, then flipped); the full-data near-duplicate leakage floor is **uncomputable** (no pHash audit on the 5,507 — blocked on dataset access) and is stated as an unmeasurable residual risk, never zero. A brightness-only rule scores 0.2402 and GALL is over-predicted (+17 full-data / +5 subset) — a lighting shortcut is available and the error pattern is consistent with it; dropping all six luminance features changes nothing, so the gap lives in the images, not those features. No deep-learning comparator was run (torch not installed — S4 not done); no agronomist reviewed the 26 cross-class sets or the LEAF BLIGHT errors. The 90% quality gate was **not** reached on either scale. This is a methodological / benchmarking contribution (a duplicate-audited classical baseline for this dataset), **not** a diagnostic or agronomic result — no label was ever verified against agronomic or pathological ground truth.

## Licence — READ BEFORE SUBMISSION

The dataset licence is **CC BY-SA 4.0** (verified by live Kaggle API metadata call, 8 Dec 2026; agrees with `data/download.log`). Attribution to Pankaj Thakre + share-alike. **The paper is NOT SUBMITTED** (stated in the front matter, reading note, licence note and footer of both paper outputs). Target venue: *Computers and Electronics in Agriculture* (Elsevier); fallback *Applied Sciences* (MDPI); stretch *Frontiers in Plant Science*.

## What is in this folder

| File | What it is |
|---|---|
| `62-final.ipynb` | **The EXECUTED final notebook** (2,301,014 B): 40 code cells, 0 markdown, 0 comments, 0 docstrings; exec 1–40 sequential, 0 errors, 0 stderr, 12 inline PNGs; delivered run 479.5 s (Phase 12, run 3). |
| `Project_Final_Report.docx` | Final research paper, DOCX (8,667,183 B): 14,321 words, 14 sections, 20 tables, 12 figures, 26 references. |
| `Project_Final_Report.pdf` | Same paper, PDF (8,316,332 B, 40 pages, A4). DOCX and PDF were built from one content model, so they cannot drift; Phase 22 cross-check PASS, 0 numeric mismatches; this phase's 42-number spot-check also 0 real mismatches (one DOI count delta is a pdftotext line-break artefact — see `Verification_Checklist.md` §1). |
| `REPORT-corrected.md` | The Phase 12 corrected report (61,707 B, 9,671 words) — the paper's source text. Byte-identical to `working/62/final/REPORT-corrected.md`; 0 placeholders. One known residual: §12 names the top-level subset results file `results_summary_subset.csv` — see "Filename residual" below. |
| `graphs/` | The 12 figures (fig01–fig12, PNG, 300 dpi), byte-identical to the Phase 12 verified figures. |
| `phase2_dataset_audit.md` | Phase 2 — dataset authenticity & quality audit (600-image sample verified exactly; full-data counts verified against the file listing; licence resolved to CC BY-SA 4.0; full dataset absent — the audit's central limitation). |
| `phase3_code_audit.md` | Phase 3 — notebook code audit (original re-execution PASS, 0 errors, subset headline reproduced exactly; corrected notebook; 1 Major / 8 Minor / 5 Info issues, incl. the h_mean/h_std hue defect C-01). |
| `phase4_novelty.md` | Phase 4 — research gap & novelty (2020–2026 literature, 42 sources; defensible novelty is dataset-specific + audit-methodological; 16 banned claims). |
| `phase5_6_model_validation.md` | Phases 5+6 — model & technology audit + training/validation verification (all five subset rows refit exactly, deltas 0.0000; 8-check tally 4 PASS / 1 qualified PASS / 2 PARTIAL / 1 FAIL — test used for selection). |
| `phase7_8_graphs_consistency.md` | Phases 7+8 — graph audit + report/notebook consistency audit (9/11 figures PASS in each set, fig03/fig08 FAIL on C-01, all 5 corrected figures PASS; Critical 2 / Major 5 / Minor 14). |
| `phase9_10_domain_robustness.md` | Phases 9+10 — domain review + statistical robustness (label-noise floor 0.7340; full-data confusion matrix recovered from fig11 disproving the LEAF→ANTHRECNOSE pair claim; 5-seed runs show SVM wins 3/5; winner's curse +1.82 mean / +8.99 p95; 16 overreaching sentences quoted verbatim). |
| `phase11_reviewer_simulation.md` | Phase 11 — three simulated reviewers (R1 Major revision; R2 Reject with invitation to resubmit after validation redesign; R3 Reject as diagnostic paper / Major revision as benchmarking-methods paper) + 35-item revision plan (MUST-FIX 12 · SHOULD-FIX 10 · NICE-TO-HAVE 7 · CANNOT-FIX 6). |
| `phase12_verification_log.md` | Phase 12 — verification log for the final notebook, figures and corrected report (MUST-FIX 12/12; S1 executed at sample scale; S2 partial; S3/S4 not done; fig11 clip fixed and re-executed; originals 644/644 md5 OK). |
| `Verification_Checklist.md` | Phase 14 — this delivery's quality-control record (per-deliverable PASS/FAIL with measured values). |
| `SHA256SUMS.txt` | SHA-256 checksums for every file in this folder except itself. Verify with `sha256sum -c SHA256SUMS.txt` from inside this folder. |

**Filename residual (Phase 22, resolved here — no file renamed):** `REPORT-corrected.md` §12 calls the top-level subset results file `results_summary_subset.csv`. That filename does **not** exist on disk. The actual on-disk files, confirmed in the live project folder `~/workspace/kaggle-original/62-mango-leaf-disease/` (and in the audit backup copy), are: top-level **`results_summary.csv`** — the 600-image subset run (train 0.8072 / CV 0.6483 ± 0.0323 / test **0.7303** / macro-F1 0.7229); and **`github/results_summary.csv`** — the full-data run (0.7761 / 0.7566 ± 0.0094 / **0.7654** / 0.7413). The wrong name came from Phase 11's suggested rewrite, which proposed renaming the file (e.g. `results_summary_subset.csv`); Phase 12 adopted the suggested sentence verbatim while the rename itself never happened. The numbers attached to the name in §12 are correct — only the filename is wrong — and the original project file was **not** renamed (originals are never modified). Use `results_summary.csv` (top-level) for the subset run and `github/results_summary.csv` for the full-data run.

**Deliverable filenames (Phase 22, decision recorded):** this folder ships `Project_Final_Report.docx` / `.pdf` — the same names as Projects 58/59/60. Project 61 used `Project_61_Final_Report.*`. The names were **kept as built** (they match the 58/59/60 delivery pattern); no rename was made.

**Not shipped:** the consolidated `working/62/final/results_summary.csv` (21 rows, all-model scores with a provenance column) is **not** in this folder — the 58/59/60 delivery pattern ships the paper + executed notebook + corrected report + phase audit docs + figures only, and this folder follows that pattern. The file remains in `working/62/final/`, unedited. No file was excluded for carrying a wrong number (see `Verification_Checklist.md` §4 — the sweep found none in the shipped set).

## How to reproduce

1. Original data and notebooks are under `~/workspace/kaggle-original/62-mango-leaf-disease/` (never modified; pre/post-run md5 of 644 files identical — see `phase12_verification_log.md` §7).
2. Open `62-final.ipynb` and run all cells in a clean kernel (Python 3.12.3, scikit-learn 1.9.1, XGBoost 3.4.1, pandas 3.1.1, numpy 2.5.5, matplotlib 3.11.2; ~8 min on the audit machine for the 600-image sample). The notebook reads the original `data/` tree read-only and writes only into its own run directory. The full-data run needs the 16.959 GB dataset, which is not on disk.
3. The paper is generated from `working/62/final/build_paper62.py` (python-docx + WeasyPrint 70.0) from `REPORT-corrected.md` + the Phase 12 log; the DOCX/PDF in this folder are the Phase 22 outputs, not re-rendered here.

## How to verify this delivery

```bash
cd ~/workspace/master-research-audit/Project_62_Mango_Leaf_Disease/Alg
sha256sum -c SHA256SUMS.txt   # every file must report OK
```

`Verification_Checklist.md` records the full QC: notebook cell/comment/docstring/execution counts, DOCX/PDF section and caption counts, key-number counts identical in DOCX and PDF, all 12 figures at 300 dpi and byte-identical to the Phase 12 verified figures, and md5 byte-identity of every copied file against its source.

## Status

Proposed Section 18 label: **VERIFIED WITH LIMITATIONS** (proposal only — the coordinator/parent confirms the final label). See `Verification_Checklist.md` §6 for the justification. Nothing in this folder has been submitted to, or modified on, Kaggle or GitHub.
