# Verification Checklist — Project 62: Mango Leaf Disease Classification (MangoLeafDS2025)

- **Project:** 62 — Mango Leaf Disease Classification (MangoLeafDS2025)
- **Phase:** 14 — Final Quality Control (Phases 13/14/15 worker, 8 December 2026)
- **Delivery folder:** `~/workspace/master-research-audit/Project_62_Mango_Leaf_Disease/Alg/`
- **Sources verified against:** `~/workspace/master-research-audit/working/62/final/` (executed final notebook, Phase 22 DOCX/PDF, REPORT-corrected.md, phase12_verification_log.md, figures) and `~/workspace/master-research-audit/working/62/` (phase audit docs, `pre_run_md5.txt`); live project folder `~/workspace/kaggle-original/62-mango-leaf-disease/` for the Phase 22 filename residual.
- **Method:** every check below was run programmatically against the Alg/ copies on 8 December 2026 (nbformat + Python `tokenize`/`ast` for the notebook; PIL for the PNGs; python-docx and `pdftotext`/`pdfinfo`/`pdfimages` for DOCX/PDF; md5/sha256 for byte-identity; `wc -w` for the report word count, matching the Phase 12 method). No check result below is asserted from memory.

## 1. Per-deliverable QC results

### Deliverable 1 — Final notebook: `62-final.ipynb` — PASS

| Check | Result |
|---|---|
| Opens (JSON parse) | PASS — parses cleanly |
| Cell count / types | PASS — **40 cells, all code; 0 markdown cells** |
| Comments (programmatic count) | PASS — **0 comment tokens** (Python `tokenize`, all 40 cells, incl. inline comments); **0 docstring-expression statements** (AST check); 0 source lines containing `#` |
| Execution counts | PASS — **1–40 sequential, 0 error outputs, 0 stderr outputs**. This is the **executed** copy (the 58/59/60 precedent). |
| Inline images | PASS — **12 inline PNG images** |
| Byte-identical to the Phase 12 final notebook | PASS — md5 `29cb51c6e07bb79ca193e853bb40c290`, identical to `working/62/final/62-final.ipynb`; size 2,301,014 bytes |
| Execution evidence | Phase 12 delivered run (run 3): nbclient, exit 0, runtime **479.5 s** (~8 min), kernel cwd `final/run/`; `execution_final.log` "EXECUTION COMPLETED, exit 0", "cells with error outputs: 0", "sequential 1..N: True", "inline image/png display_data outputs: 12", "stderr stream outputs: 0". Environment: Python 3.12.3, scikit-learn 1.9.1, XGBoost 3.4.1, pandas 3.1.1, numpy 2.5.5, matplotlib 3.11.2. See `phase12_verification_log.md` §1. |
| Re-execution in this phase | **NOT performed, by design** — the notebook already passed its full clean-kernel delivered run in Phase 12 (479.5 s, 0 errors). A re-execution is not required by the Phase 13/14/15 task and was not repeated here. The pre-exec copy (`62-final-clean.ipynb`, 70,893 B) and the archived run-2 executed notebook were deliberately **not** shipped. |
| Last cell | PASS — final prediction cell: 3 test samples, predicted AND true label, CORRECT/WRONG verdict each, "demo correct: 2 of 3" |

### Deliverable 2 — `Project_Final_Report.docx` — PASS

| Check | Result |
|---|---|
| Opens (python-docx) | PASS — 196 paragraphs, 20 tables, 12 inline shapes |
| Sections | PASS — **14/14** present: Title (para 0, "Mango Leaf Disease Classification with Handcrafted Colour-and-Texture Features and a Classical Baseline on the 6,640-Image MangoLeafDS2025 Collection"), Abstract, Keywords, 1. Introduction … 10. Conclusion and Future Work, References. (Only 13 carry Heading 1 style — the Title paragraph does not — so the check is by section name, not style count.) |
| Figures embedded | PASS — **12** inline shapes |
| Figure captions | PASS — **12/12** caption paragraphs ("Figure 1" … "Figure 12") |
| Table captions | PASS — **20/20** caption paragraphs ("Table 1" … "Table 20"); the 22 "Table N." regex hits include 2 in-text references, not captions |
| References | PASS — **26** reference entries ([1]–[26]; one further paragraph after them is the Appendix audit-trace note, not a reference) |
| Key numbers | PASS — counts in the DOCX (paragraphs + tables): 0.7654 ×25, 0.7413 ×11, 0.7191 ×15, 0.7138 ×14, 0.7566 ×8, 0.0094 ×5, 0.6724 ×8, 0.0496 ×5, 0.7303 ×5, 0.7229 ×1, 0.6483 ×2, 0.6772 ×1, 0.6182 ×1, 0.8139 ×2, 0.3897 ×2, 0.0399 ×2, 0.7340 ×7, 0.6941 ×4, 0.6579 ×8, 0.6335 ×2, 0.6900 ×2, 0.7761 ×2, 0.6259 ×4, 0.6667 ×4, 0.7246 ×5, 5,507 ×21, 6,640 ×13, 1,133 ×10, 827 ×20, 0.2402 ×1, 0.2000 ×5, 0.6333 ×2, 0.6897 ×2, 0.8333 ×2, 0.6622 ×1, 0.6788 ×1, 0.6821 ×1, 0.6736 ×3, dataset DOI ×3, Thakre DOI ×1 |
| Licence + status | PASS — "CC BY-SA 4.0" ×7; "NOT SUBMITTED" ×2 in body text ("Manuscript status: NOT SUBMITTED" + reading note) and in the running footer on every page; "never re-verified" ×6; "stored output" ×33; "first classical" ×9; "NOT DONE" ×2 (S3, S4) |
| Banned-claim sweep | PASS — "leakage-free" ×1, only in the negated sentence "This paper never claims 'leakage-free' for the full-data run."; unqualified "first model" ×0 (one negated instance: "it is not the first model on this dataset"); "97%" only inside "99.97%" (the ResNet+AlexNet fusion figure [16]) — the unverified 97% hybrid figure is never cited |
| Byte-identical to Phase 22 DOCX | PASS — md5 `c6bb729f5f7f8ac15d1257adfbae8008`; size 8,667,183 bytes |

**Note on word counts:** the Phase 22 audit-log record is 14,321 words (content model). This phase's python-docx count is 14,347 words (paragraphs + tables, Python `split()`) — the same 14,347 the Phase 22 cross-check record reports for the DOCX extraction; a counting-method artefact, not a content difference; the key-number counts above match the Phase 22 record exactly.

### Deliverable 3 — `Project_Final_Report.pdf` — PASS

| Check | Result |
|---|---|
| Pages | PASS — **40 pages** A4 (WeasyPrint 70.0; `pdfinfo` Page size 595.276 × 841.89 pts) |
| Embedded images | PASS — **12 unique embedded images** (`pdfimages -list`: 12 rows of type `image`; the 12 additional `smask` entries are the images' alpha masks, not figures; rendered at 450–655 ppi) |
| Sections | PASS — **14/14** present in the extracted text (title text, Abstract, Keywords, "1. Introduction" … "10. Conclusion", References) |
| Figure captions | PASS — **12/12** ("Figure N." matches, one each for 1–12) |
| Table captions | PASS — **20/20** captions; a 21st "Table 6." regex hit is an in-text reference ("Table 6's brightness bins use fullset terciles"), not a caption |
| Key numbers | PASS — 42 numbers spot-checked against the DOCX (see §1, deliverable 2 for the DOCX counts): 41 identical counts; the single delta is the dataset DOI (DOCX ×3, PDF ×2) — investigated and confirmed a **pdftotext line-break artefact, not content drift**: the §4.1 instance is split across lines in the PDF text ("10.34740/KAGGLE/DSV/" then "14384560."), and the DOI text is present in the PDF. This is the same artefact the Phase 22 cross-check record documents. **0 real numeric mismatches.** |
| DOCX↔PDF agreement | PASS — 42 numbers checked (all headline, CV, CI, calibration, ablation, nested-holdout, repeated-seed, lighting and count values + both DOIs); the two outputs were built from one content model in `build_paper62.py`, so they cannot drift apart |
| Licence + status | PASS — "CC BY-SA 4.0" ×7 in the extracted text; "NOT SUBMITTED" ×42 = title-page/reading-note instances + the running footer ("Project 62 — Mango Leaf Disease Classification … | NOT SUBMITTED") on all 40 pages |
| Byte-identical to Phase 22 PDF | PASS — md5 `c27bc0eefa5ee458cc3a153a4b21a749`; size 8,316,332 bytes |

**Note on word counts:** `pdftotext` on the PDF gives 14,874 words — higher than the DOCX count because the PDF extraction repeats the running header/footer on every page. Counting artefact only; key-number counts are identical in both outputs.

### Deliverable 4 — `graphs/` (12 PNGs) — PASS

| Figure | Size (bytes) | Dimensions (px) | dpi (PIL) | md5 vs `working/62/final/figures/` | Verdict |
|---|---|---|---|---|---|
| fig01_sample_images.png | 7,170,671 | 3600 × 2400 | 299.9994 | `2c744e852eb90639fd8778c115b8e739` identical | PASS |
| fig02_rgb_means.png | 148,837 | 2700 × 1500 | 299.9994 | `3cb05f70ca2f22e8fb7c0fc095ca3619` identical | PASS |
| fig03_hsv_means.png | 135,063 | 2700 × 1500 | 299.9994 | `528ac619616683cf297d2fbd0020ba80` identical | PASS — corrected (true hue, H bars vary 0.33–0.36) |
| fig04_brightness_hist.png | 114,321 | 2700 × 1500 | 299.9994 | `e95a8ffcfac8e48d7382258cd86e51fa` identical | PASS |
| fig05_green_fraction.png | 133,572 | 2700 × 1500 | 299.9994 | `b17cd49aee4a2877bc0bfd60b60db6dd` identical | PASS |
| fig06_lbp_hist.png | 277,781 | 2700 × 1500 | 299.9994 | `d456b6a46b70ea50cffdc2350dae2e19` identical | PASS |
| fig07_edge_density.png | 128,494 | 2700 × 1500 | 299.9994 | `b26784828e81bc0bacb22a90f66c7504` identical | PASS |
| fig08_correlation_heatmap.png | 331,709 | 3600 × 3000 | 299.9994 | `1a5bff5959ff49b9d45667e1f44dbeb2` identical | PASS — corrected (complete diagonal, no NaN white cross) |
| fig09_model_comparison.png | 78,697 | 2700 × 1500 | 299.9994 | `0e39b5545a71c4135ee0c4b2479e63c1` identical | PASS — labelled "subset run only (test n=89)" |
| fig10_learning_curve.png | 134,055 | 2700 × 1500 | 299.9994 | `f2bbc54786eaf991c5ac6520b24f6b6e` identical | PASS |
| fig11_confusion_matrix.png | 190,307 | 2400 × 2100 | 299.9994 | `f7c638ca7196be436a6a1a56b6410acc` identical | PASS — fig11 clip fixed in Phase 12 (left=0.26), all six class labels in full |
| fig12_feature_importance.png | 115,347 | 2700 × 1800 | 299.9994 | `ffe9523f056843187c6559380353401f` identical | PASS |

**Visual verification (Phase 12, carried over — the bytes in this folder are md5-identical to the Phase 12 verified figures, so the Phase 12 visual verification carries over to these copies):** all 12 visually checked in Phase 12 (§5 of the Phase 12 log); the one defect found (fig11 clipped y-label) was fixed and the notebook fully re-executed before delivery.

### Deliverable 5 — `phase2_dataset_audit.md` — PASS

Phase 2 record reproduced in full (27,336 B, byte-identical to `working/62/phase2_dataset_audit.md`, md5 `c345a2429e04bbfbee22daf8c85f360c`). Spot-check: 600-image sample verified exactly; per-class counts 886/1,084/635/1,950/1,136/949; total size 16,959,245,798 B; licence CC BY-SA 4.0; full dataset absent (P2-1 Major). PASS.

### Deliverable 6 — `phase3_code_audit.md` — PASS

Phase 3 record reproduced in full (28,117 B, byte-identical, md5 `de59ebff9e2710d26c4621b0b8461a4f`). Spot-check: original re-execution 31.7 s, 0 errors, subset headline 0.7303 reproduced exactly; corrected notebook 74.4 s, 0 errors, 0 warnings; Major C-01 (h_mean/h_std) + 8 Minor + 5 Info. PASS.

### Deliverable 7 — `phase4_novelty.md` — PASS

Phase 4 record reproduced in full (49,989 B, byte-identical, md5 `22b10953edf88db1299dd4650e1c266e`). Spot-check: 42 sources; dataset DOI 10.34740/KAGGLE/DSV/14384560; 97% hybrid figure NOT re-found (banned-claim #12); novelty verdicts A–J (E Strong, H Moderate); 16 banned claims. PASS.

### Deliverable 8 — `phase5_6_model_validation.md` — PASS

Phases 5+6 record reproduced in full (47,720 B, byte-identical, md5 `59129ddbc1814aa333dab254ffb97ffa`). Spot-check: all five subset rows refit with deltas 0.0000; McNemar vs next-best p = 0.146 original / 1.00 corrected; 8-check tally 4 PASS / 1 qualified PASS / 2 PARTIAL / 1 FAIL (test used for selection); seed-42 ranking does not survive a seed redraw (SVM wins 3/5 seeds). Note: this file's "ExtraTrees 0.3708" is the train–test gap (1.0000 − 0.6292) for Project 62 — a legitimate local value, NOT Project 60's wrong worst_case 0.3708. PASS.

### Deliverable 9 — `phase7_8_graphs_consistency.md` — PASS

Phases 7+8 record reproduced in full (43,393 B, byte-identical, md5 `857719aab38a769b8f284abf2e5aae36`). Spot-check: 9/11 figures PASS in each set, fig03/fig08 FAIL on C-01, all 5 corrected figures PASS; Critical 2 / Major 5 / Minor 14; P78-C2 (false "removed for scoring below 90%" selection account); P78-M5 (two `results_summary.csv` files — see §4). PASS.

### Deliverable 10 — `phase9_10_domain_robustness.md` — PASS

Phases 9+10 record reproduced in full (75,711 B, byte-identical, md5 `00ba276df88d2b641fa9064d8a123d8f`). Spot-check: label-noise floor 0.7340 / 0.6941; full-data confusion matrix recovered from fig11 (LEAF→INSECT 19, most-confused pair LEAF–INSECT 31 cross-errors); winner's curse +1.82 mean / +8.99 p95 corrected; 16 overreaching sentences quoted verbatim; new issues Critical 0 / Major 4 / Minor 4 / Info 2. PASS.

### Deliverable 11 — `phase11_reviewer_simulation.md` — PASS

Phase 11 record reproduced in full (91,974 B, byte-identical, md5 `ae3b338d16432ae2b1b50f262b137f73`). All three verdicts present: R1 Major revision; R2 Reject with invitation to resubmit after validation redesign; R3 Reject as diagnostic paper / Major revision as benchmarking-methods paper. Counts present: 12 MUST-FIX / 10 SHOULD-FIX / 7 NICE-TO-HAVE / 6 CANNOT-FIX. Target venue Computers and Electronics in Agriculture (Elsevier), verified via Fan et al. 2022 DOI 10.1016/j.compag.2022.106892. Simulation disclaimer present (does not guarantee acceptance). PASS.

### Deliverable 12 — `phase12_verification_log.md` — PASS

Phase 12 record reproduced in full (17,909 B, byte-identical to `working/62/phase12_verification_log.md`, md5 `ff2cb81339ae04424b5db1c3f9004a6b`). Spot-check: 479.5 s; 0.7191 / 0.7138; MUST-FIX 12/12; S1 DONE at sample scale, S2 PARTIAL, S3/S4 NOT DONE; nested holdout LogReg 0.6579 ± 0.029; fig11 clip fixed and re-executed; originals 644/644 md5 OK; row-order sensitivity finding (§8). PASS.

### Deliverable 13 — `REPORT-corrected.md` — PASS (with one documented residual, §4)

Delivery copy of the Phase 12 corrected report (61,707 B, md5 `e1d719f39c288b72c5e6a2a20d924f49`), byte-identical to `working/62/final/REPORT-corrected.md`. The `working/62/final/` source copy was **not** edited. Checks on the delivered copy: **9,671 words** (`wc -w`, the Phase 12 method — Python `split()` gives 9,824 because it splits on non-breaking spaces that `wc -w` does not; the 9,671 figure is the one used here); headline counts 0.7654 ×12, 0.7191 ×14, 0.7413 ×6; **0 placeholders** — grep for `RUNTIME` / `to be filled` / `PLACEHOLDER` / `TODO` / `XXX` / `95%%` / `0.3708` / `REDESIGN RESULTS` returns zero hits. **Residual (not a QC failure — see §4):** §12 names the top-level subset results file `results_summary_subset.csv`, a filename that does not exist on disk; the correct name is `results_summary.csv` (top-level, subset run 0.7303). The numbers attached to the name are correct; only the filename is wrong. PASS.

### Deliverable 14 — `Verification_Checklist.md` — PASS (this document)

Per-deliverable QC results recorded above with PASS/FAIL; 0-md/0-comments counts (§1, deliverable 1); the filename residual and the not-shipped file (§4); licence + NOT SUBMITTED status (§2); Section 18 status recommendation (§6).

### Deliverable 15 — `README.md` — PASS

Delivery index: what each file is, headline results with their qualifications (subset verified 0.7191 / 0.6724 ± 0.0496 / 0.7138; full-data stored output 0.7654 / 0.7566 ± 0.0094 / 0.7413 labelled as never re-verified), licence CC BY-SA 4.0 + paper NOT SUBMITTED, how to reproduce, how to verify checksums (`sha256sum -c SHA256SUMS.txt`), the filename residual with the correct on-disk names, the deliverable-filename decision, and the not-shipped file. Headline numbers in the README were checked against the notebook/paper (0.7191, 0.7138, 0.6724, 0.6579, 0.7654, 0.7413, 0.7566, 0.7340, 0.6941, 5,507, 6,640, 1,133, 479.5 s). PASS.

### Deliverable 16 — `SHA256SUMS.txt` — PASS

SHA-256 checksums computed after all files were final, covering every file in `Alg/` except `SHA256SUMS.txt` itself (a file cannot contain its own hash — standard practice, stated in the README). Verification: `cd Alg && sha256sum -c SHA256SUMS.txt` — **all files report OK** (see §5).

## 2. Licence status — CC BY-SA 4.0 (verified, not a placeholder)

- The dataset licence is **CC BY-SA 4.0** — verified by a live Kaggle API metadata call on 8 Dec 2026 (Phase 2) and agreeing with `data/download.log` ("License(s): CC-BY-SA-4.0"). Attribution to Pankaj Thakre + share-alike. No licence was invented.
- The paper carries the licence + "Manuscript status: NOT SUBMITTED" on its title page in both DOCX and PDF (verified in §1: "CC BY-SA 4.0" ×7 and "NOT SUBMITTED" ×2 in the DOCX body; the PDF's ×42 "NOT SUBMITTED" count is the title-page/reading-note instances plus the same notice in the running footer of all 40 pages).
- Authorship: the paper names the project owner (Muhammad Zain Mushtaq); affiliation and funding are left blank ("[to be supplied by the author]"), not invented.
- **The paper is NOT SUBMITTED.** Unlike Project 60, the licence is confirmed, so the licence is not the blocker here — the blockers are the unverified full-data headline and the missing full-data audits (see §6).

## 3. QC failures — NONE

**Nothing failed QC in this phase.** All 16 deliverables passed every check in §1. No file was re-done, no number was altered to pass a check, and no check was waived.

Known non-failures recorded for completeness (all previously disclosed, none blocking):

- The dataset-DOI count delta (DOCX ×3 vs PDF ×2) is a pdftotext line-break artefact — the DOI text is present in the PDF (§1, deliverable 3). Not a QC failure.
- The PDF's 21st "Table 6." regex hit is an in-text reference ("Table 6's brightness bins use fullset terciles"), not a caption; the 20 table captions are all present in both outputs. Not a QC failure.
- DOCX word count via python-docx (14,347) vs the Phase 22 record (14,321) and PDF `pdftotext` word count (14,874) — counting/extraction artefacts only (running header/footer repeated in the PDF extraction); key-number counts are identical in both outputs. Not a QC failure.
- REPORT word count via Python `split()` (9,824) vs `wc -w` (9,671) — non-breaking-space handling; the `wc -w` figure (9,671) is used. Not a QC failure.
- REPORT-corrected.md §12's `results_summary_subset.csv` filename (see §4) — a wrong filename attached to correct numbers, in a Phase 12 deliverable that this phase does not edit. Recorded in the README and here, not silently fixed. Not a QC failure of this delivery (the file is byte-identical to its verified Phase 12 source).
- S3 (full-data 5-model run) and S4 (deep comparator) were **not done** in Phase 12 — full dataset not on disk, torch not installed — and are disclosed as not run in REPORT §10 and the paper §8, not promised. Not a QC failure — scoped impossibilities, recorded in the Phase 12 log §4.
- **Full-data near-duplicate leakage is unmeasurable** from the data on disk (no pHash audit on the 5,507); the split is exact-MD5-duplicate-free only, with the label-noise worst case bounded at 0.7340 / 0.6941. Disclosed in the report/paper limitations. Not a QC failure.
- Seven references could **not** be fully verified by an independent Phase 22 lookup (dataset + Thakre DOIs, Dinkar, Gautam, Pawar & Deosarkar, Ghosh DOIs) and twelve are flagged incomplete inside the reference — flagged inside the references, no DOI invented. Not a QC failure.

## 4. Phase 22 residuals — resolved; excluded artifacts — none with a wrong number

### Residual 1 — `results_summary_subset.csv` filename (RESOLVED, no rename)

REPORT-corrected.md §12 calls the top-level subset results file `results_summary_subset.csv`. **That file does not exist.** Verified 8 Dec 2026 in the live project folder `~/workspace/kaggle-original/62-mango-leaf-disease/` and in the audit backup copy: a full-tree `find` for `results_summary_subset.csv` returns nothing. The actual on-disk files are:

- Top-level **`results_summary.csv`** (134 B) — the 600-image subset run: train 0.8072 / CV 0.6483 ± 0.0323 / test **0.7303** / macro-F1 0.7229.
- **`github/results_summary.csv`** (134 B) — the full-data run: 0.7761 / 0.7566 ± 0.0094 / **0.7654** / 0.7413.

The wrong name came from Phase 11's suggested rewrite (phase11_reviewer_simulation.md:341–342), which proposed renaming the file "(e.g. `results_summary_subset.csv`)"; Phase 12 adopted the suggested sentence verbatim while the rename itself never happened. The audit record (Phase 8 M5 / audit log) is correct; REPORT §12 is wrong on the filename only — the numbers attached to it are the true subset values. **Resolution:** the correct names are recorded here and in the README; the original project file was **not** renamed (originals are never modified) and REPORT-corrected.md was **not** edited (it is a Phase 12 deliverable, byte-identical to its source). A reader following §12 should read `results_summary.csv` (top-level) for the subset run.

### Residual 2 — deliverable filenames `Project_Final_Report.*` (DECISION: KEEP)

Project 61 used `Project_61_Final_Report.*`; Projects 58/59/60 and this project use `Project_Final_Report.*`. **Decision: keep the names as built.** They match the 58/59/60 delivery pattern, the Phase 22 build outputs, and the audit-log references; renaming would break the byte-identity chain to the Phase 22 outputs for no benefit. Recorded here and in the README.

### Excluded artifacts — none

The wrong-number exclusion sweep (the Project 60 `phase5_6_nearduplicates.json` rule) was run over every shipped file: grep for `0.3708` / `95%%` / `results_summary_subset.csv` across `Alg/` returns only (a) Project 62's own legitimate ExtraTrees train–test gap 0.3708 in `phase5_6_model_validation.md` (1.0000 − 0.6292 — a real local value, not Project 60's wrong worst_case), (b) the §12 filename residual above (wrong filename, correct numbers, documented not excluded), and (c) the Phase 7+8 / Phase 11 audit records quoting the rename suggestion (correct as historical records). The "97%" hits in the phase docs are all in banned-claim / never-cite context. **No shipped file carries a known-wrong number, so nothing was excluded.**

**Deliberately not shipped (pattern, not a wrong number):** the consolidated `working/62/final/results_summary.csv` (21 rows, all-model scores with a provenance column) is not in this folder — the 58/59/60 delivery pattern ships the paper + executed notebook + corrected report + phase audit docs + figures only. The file remains in `working/62/final/`, unedited, and is referenced in REPORT §12.

## 5. Checksums and ZIP verification

- `SHA256SUMS.txt` was computed after all files in `Alg/` were final (including this checklist and the README), covering every file in `Alg/` except itself. Re-verification with `sha256sum -c SHA256SUMS.txt` from inside `Alg/`: **all files OK**.
- ZIP (Phase 15): `~/workspace/master-research-audit/Project_62_Mango_Leaf_Disease.zip` contains the complete `Project_62_Mango_Leaf_Disease/` folder (extracts to `Project_62_Mango_Leaf_Disease/Alg/...`). The ZIP was built fresh (never appended), extracted to a temp dir and verified: all 16 deliverables + the 12 graphs present, unique entries, `testzip` OK, and `sha256sum -c SHA256SUMS.txt` re-verified **all OK** inside the extracted copy. ZIP size and SHA-256 are recorded in the audit log (they are not repeated here because this checklist is itself inside the ZIP and cannot contain the ZIP's hash of itself — the ZIP hash is in the delivery report and the audit log).
- Originals untouched: nothing under the originals tree was edited, overwritten, or deleted in Phases 13–15 (no notebook execution was performed in this phase, so no `results_summary.csv` side effect could occur). Re-verified after this phase's work: `md5sum -c working/62/pre_run_md5.txt` from inside the project folder — **644/644 OK, 0 FAILED**. Nothing was submitted to or modified on Kaggle or GitHub.

## 6. Section 18 status recommendation — VERIFIED WITH LIMITATIONS (PROPOSED)

**Proposed label: VERIFIED WITH LIMITATIONS** (from the allowed set: VERIFIED, VERIFIED WITH LIMITATIONS, NEEDS CORRECTION, NOT VERIFIED, BLOCKED). Proposed by the Phases 13/14/15 worker; the coordinator/parent confirms the final label.

**Justification.** The work itself is verified to the full extent the audit program can verify it:

- The final notebook (40 code cells, 0 markdown, 0 comments, 0 docstrings) executes clean from a clean kernel (Phase 12, 479.5 s, 0 errors) and the shipped executed copy is byte-identical to the Phase 12 final notebook.
- Every headline number that can be checked reproduces exactly (Phase 3 clean-kernel re-execution, 0 deltas on the original split; Phase 5+6 independent refits, 0.0000 deltas on all five subset rows; Phase 12 headline reproduction table, every row matched; Phase 22 DOCX↔PDF key-number cross-check, 0 mismatches; this phase's 42-number DOCX↔PDF spot-check, 0 real mismatches).
- All 12 MUST-FIX reviewer items were implemented; the validation redesign R2 conditioned its Reject on was executed at sample scale, not merely promised (nested group-aware CV + locked holdout × 3 seeds: LogReg holdout macro-F1 0.6579 ± 0.029).
- The figures are the corrected 300-dpi set, visually checked, byte-identical to the Phase 12 verified figures.

**Why not VERIFIED:** five limitations prevent an unqualified label, and marking VERIFIED just because the notebook executes would misrepresent them:

1. **Full-data headline never re-verified.** Test 0.7654 / macro-F1 0.7413 is a published stored output from a Kaggle run on data not on disk (6,640 images / 16.959 GB absent; only the 600-image sample is local). It is labelled as a stored output everywhere, but it is not a verified measurement.
2. **Full-data pHash audit + S3 blocked on dataset access.** The 5,507-image near-duplicate audit and the full-data 5-model run were not done; the full-data leakage floor is uncomputable, so no leakage floor exists for the headline.
3. **S4 deep comparator not done.** No torch on the machine; no deep model was run on these splits, so the classical-vs-deep gap is a cross-protocol comparison, not a head-to-head measurement.
4. **Full-data leakage floor uncomputable.** Follows from (2): the split is exact-MD5-duplicate-free only; the label-noise worst case is bounded (0.7340 / 0.6941) but near-duplicate leakage is an unmeasurable residual risk, never zero.
5. **No agronomist review of the 26 cross-class sets.** The 26 cross-class MD5 duplicate sets (and the LEAF BLIGHT test errors) were never reviewed by a domain expert, so the label-error rate is unbounded beyond those 26 sets and the paper is a benchmarking contribution, not a diagnostic one.

**Why not a lower label:** NEEDS CORRECTION would require an uncorrected defect in the deliverables — there is none (the §12 filename residual is a wrong filename attached to correct numbers in a Phase 12 deliverable, documented in the README and here, not a wrong result; the file is byte-identical to its verified source). NOT VERIFIED / BLOCKED would misrepresent a package whose numbers, code, figures, and paper all pass QC; the full-data items block *verification of the headline*, not verification of the work that was done. VERIFIED WITH LIMITATIONS is the honest label: the audit is complete, the numbers are verified to the extent the data on disk allows, and the limitations that remain are disclosed, not hidden.
