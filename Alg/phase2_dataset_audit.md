# Phase 2 — Dataset Authenticity & Quality Audit — Project 62: Mango Leaf Disease Classification

- **Date:** 8 Dec 2026 (audit run 8 Dec 2026 ~01:05–01:10 UTC; 06:05–06:10 PKT)
- **Auditor:** Phase 2+3 worker (parent coordinator 0eb536b7)
- **Project folder:** `~/workspace/kaggle-original/62-mango-leaf-disease/`
- **Dataset:** Kaggle `pankajsthakre/mangoleafds2025` — MangoLeafDS2025, Version 1, updated 2026-01-03
- **Method:** independent recomputation from disk with `~/workspace/master-research-audit/working/62/phase2_audit.py`
  (stdlib + PIL + pandas, run from the project folder; no download — the full dataset was NOT downloaded).
  Full numeric output: `working/62/phase2_audit_results.json`. Log: `working/62/phase2_audit.log`.
- **Verdict: PASS WITH QUALIFICATIONS.** Everything that can be checked from disk reproduces exactly:
  the 600-image sample is precisely the documented evenly-spaced selection; the Kaggle API file listing
  (`file_listing.csv`, 6,640 rows) reproduces every full-data count, size statistic and same-size-group count
  in REPORT.md exactly; all 600 sample images decode cleanly; the sample MD5 audit reproduces the notebook's
  7 duplicate sets exactly; the feature table's `h_mean` constant (4096.0) is confirmed on disk and by
  independent recomputation. Qualifications: (a) the full 6,640-image / 16.959 GB dataset is NOT on disk, so
  the headline full-data claims that depend on file bytes — the 934 MD5 duplicate sets, 1,133 removed files,
  26 cross-class sets, the 0-unreadable check, dimensions, and the full-data model scores — **cannot be
  verified locally** and rest entirely on the published Kaggle run's stored outputs plus the file listing;
  (b) the licence evidence conflicts between sources (see §6) — resolved here in favour of the live Kaggle API
  record (CC BY-SA 4.0), which contradicts SURVEY_NOTES.md and Phase 4's page-text finding; (c) the sample is
  balanced 100/class by construction and does not represent the full data's 3.07× imbalance.

## 0. THE FULL-DATASET LIMITATION — READ FIRST

**The full dataset (6,640 images / 16.959 GB) is NOT on disk.** Only `data/sample/` with 600 images
(1.540 GB) is present, plus `file_listing.csv` (the Kaggle API file listing: name + size + creationDate for
all 6,640 files) and the staged full-data notebook/REPORT. The full download was abandoned at build time
(`data/download.log`: ~0.5 MB/s single-stream, ~9 h ETA for 15.5 GB) and the user's small-files-only rule
forbids re-downloading it now (big datasets are link-only). **This audit therefore cannot verify any
full-data claim that requires reading file bytes.** What the file listing *can* verify (names, per-class
counts, file sizes, same-size groups) is verified exactly in §1. What it *cannot* verify is listed
explicitly in §1.3 and §9 (P2-1). No full-data result is inferred from the sample anywhere in this audit:
sample numbers are reported as sample numbers, and full-data numbers are reported only as "stated in the
published run, unverifiable locally" or "verified against the file listing" as the case may be. The
published full-data headline (LogReg test 0.7654, n=827) is therefore **not verified by this phase**; it is
checked for internal consistency only (Phase 3 §1, Phase 8 scope).

## 1. Reproduction summary

### 1.1 Verified exactly from disk (sample) or from the file listing (full data)

| Claim (REPORT.md / notebook stored outputs) | Independent recomputation | Match |
|---|---|---|
| Sample: 600 images, 100 per class, evenly spaced indices from the sorted full listing | Reconstructed the selection from `file_listing.csv` using `download_sample.py`'s exact rule (`step = len/100`, `idx = int(i*step)`): the expected 600-file set equals the on-disk set exactly (0 files in either direction missing) | ✅ exact |
| Sample per-class counts 100/100/100/100/100/100 | 600 files on disk: 100 per class | ✅ exact |
| Sample total size 1.54 GB | 1,539,591,062 B = 1.540 GB | ✅ exact |
| Full data: 6,640 files; per-class 886 / 1,084 / 635 / 1,950 / 1,136 / 949 | `file_listing.csv`: 6,640 rows; counts per class identical | ✅ exact |
| Full data: total size 16.959 GB | Sum of `file_listing.csv` sizes = 16,959,245,798 B = 16.9592 GB | ✅ exact |
| Full data: per-class mean file size 2.60 / 2.57 / 2.37 / 2.46 / 2.60 / 2.75 MB; min 1.18 / 1.31 / 0.06 / 0.05 / 0.50 / 0.73 MB; max 4.21 / 4.26 / 4.05 / 4.50 / 4.45 / 4.47 MB | Recomputed from the listing: identical in every cell (see §2) | ✅ exact |
| Full data: 936 same-size groups, 2,072 files inside them (REPORT §5.6 — first stage of the dedup) | Recomputed from the listing: 936 groups, 2,072 files | ✅ exact |
| Sample: 0 unreadable images | PIL `verify()` + `convert("RGB")` on all 600: 0 failures | ✅ exact |
| Sample: MD5 duplicates 7 sets / 7 files beyond first / 0 cross-class | Brute-force MD5 of all 600 files (not just same-size groups): 7 sets, 7 files, 0 cross-class — identical pairs to the notebook's stored output | ✅ exact |
| Sample: same-size groups 7, 14 files inside | Recomputed: 7 groups, 14 files; every same-size pair is an exact MD5 duplicate in the sample | ✅ exact |
| Sample: file sizes match the listing | 0 of 600 sample files differ in size from `file_listing.csv` | ✅ exact |
| Sample dimensions: mean 3148.49 × 3411.48, 16 distinct pairs, most common (2268, 4032): 277, (4032, 3024): 206, (4032, 2268): 60 | Recomputed: mean 3148.49 × 3411.49, 16 pairs, same top 3 in the same order | ✅ exact |
| `features.csv` 593 × 54, 0 NaN, labels 98/100/100/98/99/98 after dedup | Read from disk: (593, 54), 0 NaN, same label counts | ✅ exact |
| `features.csv` h_mean constant 4096.0 (disclosed defect) | `h_mean` nunique = 1 (all 4096.0); independent recomputation of `extract_features` on 3 images reproduces all 50 features exactly, h_mean 4096.0 in each | ✅ exact |
| Figures: 11 PNGs, fig09 absent | `figures/` and `github/figures/` each hold fig01–fig08, fig10–fig12; fig09 absent in both | ✅ exact |

### 1.2 Sample-vs-full-data differences that are expected, not errors

The sample is a balanced, evenly-spaced 100-per-class draw, so its statistics differ from the full-data
values in REPORT.md in the ways a 9% subsample should: sample RGB means differ by ≤1.2 points per class
(e.g. ANTHRECNOSE R 176.8 sample vs 176.0 full; HEALTHY G 181.1 vs 181.3); sample luminance mean 172.8 vs
173.6 full; sample green-fraction-below-0.2 count 314 of 593 vs 3,330 of 5,507 full; sample brightness
terciles 198/197/198 vs 1,836/1,835/1,836 full. None of these is a discrepancy — they are subsample
variation, and the REPORT never presents sample numbers as full-data numbers (see the two-results-files
discrepancy, §8).

### 1.3 NOT verifiable locally (full data absent — recorded, not assumed)

| Full-data claim | Why it cannot be verified here |
|---|---|
| 934 exact MD5 duplicate sets; 1,133 files removed; 26 sets spanning more than one class | Requires MD5 of all 6,640 files; only 600 are on disk. The listing verifies only the *first* dedup stage (936 same-size groups / 2,072 files, §1.1). 934 ≤ 936 and 1,133 ≤ 2,072 are arithmetically consistent (an MD5 set must sit inside a same-size group), but the MD5 stage itself is unverified. |
| 0 unreadable files (of 6,640) | Requires opening every file. Sample: 0 of 600. |
| Dimensions: mean 3146.51 × 3414.43; 90 distinct pairs; most common (2268, 4032): 2,942 | Requires image headers for all 6,640. Sample means (3148.49 × 3411.49) and top-3 pairs agree in shape, which is consistent but not a verification. |
| 5,507 ready files; split 3,854 / 826 / 827; all model scores (0.7654 etc.) | All downstream of the unverified dedup; rest on the Kaggle run's stored outputs. |
| 26 cross-class duplicate sets (label noise) | Requires the MD5 sets. The sample contains 0 cross-class sets — the sample neither confirms nor refutes the full-data claim (see §4). |

## 2. Source, organisation, and provenance

- **Source:** Kaggle dataset `pankajsthakre/mangoleafds2025`, Version 1, updated 2026-01-03T19:06:34Z
  (confirmed live via the Kaggle API `dataset_list` call, 8 Dec 2026: `ref` pankajsthakre/mangoleafds2025,
  `lastUpdated` 2026-01-03T19:06:34.997Z, `currentVersionNumber` 1, `creatorName` Pankaj Thakre,
  `title` MangoLeafDS2025, `downloadCount` 894, `voteCount` 0, `kernelCount` 1 — the one kernel is this
  project itself; `usabilityRating` 0.75). The API record's `totalBytes` is 16,626,493,255 (16.626 GB),
  which **disagrees with the sum of the API's own file listing (16.959 GB)** by ~333 MB — see P2-6. The
  listing sum is the per-file evidence and is used here; `totalBytes` is a metadata field that does not
  match it. (The download log's 15.5 GB is the compressed zip size, a third number — not a discrepancy.)
- **Organisation on disk:** `data/sample/<CLASS>/original_dataset/<CLASS>/` — the sample preserves the
  publisher's two-level nesting (`original_dataset` inside each class folder is an artefact of the
  per-file Kaggle API download into per-class destination folders; the real dataset layout is
  `original_dataset/<CLASS>/`). Folder names are the publisher's misspellings (ANTHRECNOSE, GALL MILDGE
  DAMAGE) — the loader uses the exact names. No metadata file, no per-image source manifest, no
  photographer/orchard IDs, no capture-date or GPS fields exist on disk or in the listing (only
  name/size/creationDate, and creationDate is the 2026-01-03 upload timestamp for every file, not a
  capture date).
- **Upstream provenance (per the Kaggle page, as verified in Phase 4):** iPhone 14 field photos, 3024×4032,
  from orchards across Maharashtra, India, natural field illumination. No per-image orchard, tree, or
  leaf identity is recorded — so no leaf-identity / patient-independence check is possible, and the
  random stratified split cannot be shown to be leaf-disjoint (Phase 4 verdict H).
- **Label quality:** labels are folder-derived only. No agronomist or pathologist validation is stated
  anywhere on disk or on the dataset page; no ground-truth source exists for this audit to check against.
  **Label correctness is unverified — recorded as a limitation, not assumed.** The only label-noise
  evidence is the (unverifiable-locally) 26 cross-class MD5 sets in the full data.
- **Authenticity signals (sample):** all 600 files decode as genuine JPEGs (PIL format JPEG for 69,
  **MPO for 531** — Multi-Picture Object, the iPhone JPEG container; mode RGB for all 600). No file is a
  renamed non-image, a zero-byte file, or a truncated/corrupt image (0 unreadable). Extensions are
  `.jpg` 174 / `.JPG` 424 / `.jpeg` 2. File sizes span 0.05–4.41 MB in the sample (full data 0.05–4.50 MB),
  consistent with real iPhone field photos at varying compression, not with a synthetic or re-encoded set.
  The smallest file (HEALTHY `HEA1853.jpg`, 46,610 B, 1440×1920 JPEG RGB) decodes cleanly — small because
  it is low-detail/high-compression, not because it is corrupt.

## 3. Class distribution and imbalance

| Class | Full data (listing) | Share | Sample | Sample share after dedup (`features.csv`) |
|---|---|---|---|---|
| ANTHRECNOSE | 886 | 13.34% | 100 | 98 |
| DIEBACK | 1,084 | 16.33% | 100 | 100 |
| GALL MILDGE DAMAGE | 635 | 9.56% | 100 | 100 |
| HEALTHY | 1,950 | 29.37% | 100 | 98 |
| INSECT DAMAGE WEBBER | 1,136 | 17.11% | 100 | 98 |
| LEAF BLIGHT | 949 | 14.29% | 100 | 99 |
| **Total** | **6,640** | — | **600** | **593** |

- Imbalance (full data): largest/smallest = 1,950 / 635 = **3.07×**; HEALTHY is 29.37% of the data, so the
  majority baseline is 0.2515 on the full test set (208/827) as REPORT states. The sample is **balanced by
  construction (100/class)** and therefore does not represent the full-data imbalance: the sample's
  majority baseline would be 1/6, and its per-class test supports are 14–15 images each, so one sample test
  image is ~7 points of per-class recall. Any sample metric must be read with that in mind — and the
  notebook's stored subset outputs are correctly never presented as full-data results in the staged files.
- After dedup the full clean set is 5,507 (per the published run, unverifiable locally); the sample clean
  set is 593. Dedup removed 7 sample files (1.2%) vs 1,133 full-data files (17.1%) — the sample's duplicate
  rate is far lower than the full data's, because the evenly-spaced 100-per-class draw samples only ~9% of
  each class and most duplicate sets are not fully sampled. **The sample cannot estimate the full-data
  duplicate rate** (see §4).

## 4. Duplicates and label conflicts

- **Sample (verified by brute-force MD5 of all 600 files):** 7 duplicate sets, all size 2, all within-class,
  7 files beyond the first copy, **0 cross-class sets**. The pairs are ANT0001/ANT0018, ANT0328/ANT0869,
  HEA0020/HEA0079, HEA0040/HEA0118, INS0364/INS0546, INS0455/INS0603, LEA0010/LEA0181. The notebook's
  same-size-group shortcut (cell 6) finds exactly the same 7 sets — verified: the shortcut cannot miss an
  exact duplicate (byte-identical files necessarily share a size), and the brute-force check confirms it
  missed nothing in the sample.
- **Full data (NOT verifiable locally):** 934 MD5 sets, 1,133 files beyond the first copy, 26 sets spanning
  more than one class (REPORT §5.6 / github notebook cell 6 stored output). Consistency checks that *can*
  be run: 934 ≤ 936 same-size groups ✓; 1,133 ≤ 2,072 files in same-size groups ✓; the largest possible
  number of MD5 sets is bounded by the same-size structure, and the claimed numbers sit inside those
  bounds. But the MD5 grouping itself, the 26 cross-class sets, and which member survives dedup in each
  set are all unverified. The 26 cross-class sets are the project's label-noise ceiling — and they are
  precisely the claim this audit most wants to verify and cannot.
- **Why the sample shows 0 cross-class sets while the full data claims 26:** the sample draws 100 of
  886–1,950 files per class. A cross-class duplicate set is only visible in the sample if *both* members
  (filed under different classes) happen to be drawn — with 26 such sets among 6,640 files, the expected
  number visible in a 600-file evenly-spaced draw is well under 1. The sample's 0 is therefore consistent
  with the full-data claim, not evidence against it — and equally not evidence for it.
- **Survivor rule (cell 6):** within each duplicate set the lexicographically-first path is kept
  (`sorted(v)[0]`), the rest dropped. For the 26 cross-class sets this silently decides which disease label
  survives, by filename order, with no quality, size, or source criterion — an undocumented, effectively
  arbitrary choice (same pattern as Project 61's C-04). Counts are unaffected; the label that survives in
  each conflicting pair is arbitrary. Recorded as P2-4 (Minor).
- **Near-duplicates were never checked** (no perceptual hash anywhere in the project). Same leaf
  photographed twice with different bytes, or the same image re-saved at different quality, would not be
  caught by MD5. This is Phase 4's open item 1 and the single most important methodological gap; it is
  unmeasurable from the 600-image sample in any way that generalises to the full data.

## 5. Corruption, outliers, missing values

- **Corruption:** 0 of 600 sample images unreadable (PIL `verify()` + `convert("RGB")`). Full data: 0 of
  6,640 unreadable *per the published run* — unverifiable locally. No zero-byte files in the sample
  (min 46,610 B); the listing shows no zero-byte files in the full data either (min 0.05 MB).
- **Outliers / suspicious files:** the smallest files are HEALTHY `HEA1853.jpg` (46,610 B, 1440×1920, decodes
  cleanly — see §2) and GALL MILDGE DAMAGE `GAL0020.jpeg` (105,994 B) / `GAL0013.jpeg` (114,213 B) — the
  only two `.jpeg` files in the sample, both GALL, both small. They decode cleanly and their features
  recompute exactly (verified in §7), so none was excluded and none needs to be; but no per-file inspection
  of the small files is recorded anywhere in the project. The largest sample file is LEAF BLIGHT
  `LEA0238.JPG` (4,408,635 B). No file is an outlier in dimensions: sample widths 720–4096, heights
  720–4096, 16 distinct pairs.
- **Missing values:** the dataset is images only; there are no tabular fields to be missing. The derived
  `features.csv` (593 × 54) has 0 NaN. The notebook's readiness check (cell 20) reports 0 missing values —
  reproduced in the re-execution (Phase 3 §1).
- **Dimensions:** sample mean 3148.49 × 3411.49 px (full-data claim 3146.51 × 3414.43 — close, as expected
  for a 9% systematic draw). Full-data dimension claims (90 distinct pairs, most common (2268, 4032):
  2,942) are unverifiable locally; the sample's top-3 pairs match the full-data top 3 in the same order,
  which is consistent with the draw being evenly spaced rather than random.

## 6. Licence and permitted use — CONFLICTING EVIDENCE, RESOLVED FROM THE API RECORD

Three sources disagree:

| Source | What it says |
|---|---|
| `data/download.log` (Kaggle CLI download, 5 Dec 2026) | `License(s): CC-BY-SA-4.0` |
| `SURVEY_NOTES.md` (build-time survey, 5 Dec 2026) | "No license listed on the API record." |
| Phase 4 (Kaggle dataset page text, fetched 8 Dec 2026) | No licence stated anywhere on the retrieved page text; banned-claim #13 ("any licence statement") |
| **Kaggle API metadata, live call 8 Dec 2026 (this audit)** | **`"licenseName": "CC BY-SA 4.0"`** (from `dataset_list(search='mangoleafds2025')`; same call also confirms ref, title MangoLeafDS2025, updated 2026-01-03T19:06:34.997Z, version 1, kernelCount 1) |

**Resolution:** the licence is **CC BY-SA 4.0**, per the live Kaggle API record — which agrees with the
download log and overrides SURVEY_NOTES.md's "no licence listed" (wrong: the API record does list one)
and Phase 4's page-text finding (the text fetch evidently omits the licence badge/sidebar, as it did for
Project 61's CC0 claim — the same fetch caveat applies). Phase 4's banned-claim #13 ("any licence
statement") is therefore **superseded for the licence itself**: the final paper may state "CC BY-SA 4.0
(Kaggle dataset metadata, verified 8 Dec 2026)". The consequences stand: CC BY-SA 4.0 requires attribution
to Pankaj Thakre and share-alike on redistribution — the project's no-attribution GitHub rule (the user's
200-notebooks rule) is in tension with the share-alike/attribution terms for any *redistribution* of the
data itself; the notebook/report as a research artefact does not redistribute the images, but the final
paper must still attribute the dataset (it already cites Thakre & Chakole / the dataset). Permitted use:
research/educational use; NOT a diagnostic tool (the model's own 0.7654 accuracy and the report's framing
already say this; no clinical claim is made anywhere on disk).

## 7. Feature table (derived data) — verified

- `features.csv` on disk is the **subset** table: 593 rows × 54 columns (50 features + file/path/label/
  size_bytes), 0 NaN, 0 duplicate feature rows (per the notebook's cell-20 check; re-verified from disk:
  0 duplicated rows on the 50 feature columns). Label counts 98/100/100/98/99/98 match the post-dedup
  sample exactly.
- **Independent recomputation:** `extract_features` (notebook cell 7, run standalone) reproduces all 50
  features **exactly** (to <1e-4) for 3 test images spanning the range — HEA1853.jpg (smallest file),
  ANT0001.jpg (duplicate-set member), GAL0020.jpeg (small `.jpeg`) — including `h_mean = 4096.0` and
  `h_std` 4739.1 / 5027.5 / 4476.8. The feature extractor is deterministic and the cached table is a
  faithful product of the code on disk, defects included.
- **The h_mean/h_std defect is confirmed on disk, not just in code:** `h_mean` has exactly 1 unique value
  (4096.0) across all 593 rows; `h_std` is the blue-channel histogram spread (varies per image). No hue
  statistic was ever measured. Full analysis in Phase 3 (issue C-01).

## 8. The two results files — discrepancy recorded (NOT fixed here)

| File | Content | Provenance |
|---|---|---|
| Top-level `results_summary.csv` (134 B) | LogReg train 0.8072, CV 0.6483 ± 0.0323, test **0.7303**, macro-F1 0.7229 | The local 600-image subset run (notebook's stored outputs; reproduced exactly by the Phase 3 re-execution) |
| `github/results_summary.csv` (134 B) | LogReg train 0.7761, CV 0.7566 ± 0.0094, test **0.7654**, macro-F1 0.7413 | The published Kaggle full-data run (github notebook's stored outputs) |
| `results_summary_all_models.csv` (414 B) | 5 models, all subset-run numbers (LogReg 0.7303; XGBoost 0.6517; SVM 0.6404; RandomForest 0.6404; ExtraTrees 0.6292) | The local 5-model subset run (`62-mango-leaf-disease-full-5models-executed.ipynb` stored outputs) |

Both files are internally consistent with their respective notebooks' stored outputs, and the staged
github/ CSV correctly carries the full-data row. The discrepancy is a **labelling** problem, not a numeric
one: nothing on disk marks the top-level file as the subset run (its filename is identical to the staged
one, and it sits at the project root where a reader would expect the headline). Phase 8 must reconcile
(rename/label the subset file); Phase 12 must ensure the final paper cites only the full-data row. **Only
the github/results_summary.csv numbers (0.7654 / 0.7413 / 0.7566 ± 0.0094) are reportable as headlines** —
and even those are unverifiable locally (see §0).

## 9. Sampling and bias

- **Sampling:** the local run uses a systematic (evenly-spaced) 100-per-class draw from the sorted full
  listing (seed 42 is stated in SURVEY_NOTES.md but the selection is deterministic spacing, not random
  sampling — `download_sample.py` uses no RNG). The draw is exactly reproducible and verified (§1.1). It is
  balanced by construction, which destroys the full-data class prior (HEALTHY 29.4% → 16.7%) — the subset
  run's metrics are therefore not even approximately comparable to full-data metrics, beyond direction.
  The full-data run itself uses no sampling (all 6,640 files, per its stored outputs).
- **Bias / coverage:** all photos are iPhone 14 field photos from orchards in Maharashtra, India (per the
  Kaggle page) — one device, one Indian state, natural field illumination. No orchard/region, cultivar,
  season, or capture-condition metadata exists, so no geographic or acquisition subgroup analysis is
  possible. Lighting is the one measured confound: GALL MILDGE DAMAGE is dark in 64.1% of its full-data
  images vs DIEBACK bright in 47.6% (REPORT §6) — brightness is strongly class-correlated, so a model can
  partly learn "dark ⇒ GALL" instead of disease. The sample reproduces the pattern (GALL dark share 0.600,
  DIEBACK bright share 0.540). No demographic metadata exists (not applicable to leaves); no
  skin-tone/fairness analogue applies. The MPO container (531/600 sample files) is a device artefact, not a
  content signal — but it does mean 88.5% of the sample came through the iPhone multi-picture pipeline, and
  any future re-encode must preserve the primary image.
- **fig09:** absent from both `figures/` and `github/figures/` (11 PNGs each). This is *correct*, not a gap
  in the audit sense: fig09 was the 5-model comparison chart in the work notebook (cell 28 of the
  36-cell notebook saves `figures/fig09_model_comparison.png`), and the final 31-cell notebook keeps one
  model only, so no fig09 is produced. The file is missing from disk because the work notebook's figure was
  never copied to the project folder — Phase 7/13 should either stage it or record that the final notebook
  has no model-comparison figure by design. Not counted as a dataset defect.

## 10. Findings register (Phase 2)

| # | Severity | Finding | Evidence |
|---|---|---|---|
| P2-1 | **Major** | **Full dataset not on disk — headline full-data claims unverifiable locally.** The 934 MD5 sets / 1,133 removed / 26 cross-class sets, 0-unreadable, dimensions, split counts and all model scores rest on the Kaggle run's stored outputs + the file listing only. The listing verifies counts, sizes and same-size groups exactly, but no byte-level full-data claim is verified. | §0, §1.3 |
| P2-2 | **Major** | **Licence evidence conflicted; resolved to CC BY-SA 4.0 from the live Kaggle API record.** SURVEY_NOTES.md ("no licence listed") is wrong; Phase 4's page-text "no licence" reflects the fetch omitting the licence badge. Phase 4 banned-claim #13 is superseded for the licence itself (see §6). The final paper must state CC BY-SA 4.0 with attribution + share-alike noted. | §6; live API call 8 Dec 2026 |
| P2-3 | **Minor** | Kaggle API `totalBytes` (16,626,493,255 = 16.626 GB) disagrees with the sum of the API's own file listing (16.959 GB) by ~333 MB. REPORT's 16.959 GB follows the per-file evidence; `totalBytes` is unexplained. | §2 |
| P2-4 | **Minor** | Dedup survivor is the lexicographically-first path (`sorted(v)[0]`) — for the 26 cross-class sets this silently decides which disease label survives, by filename order, undocumented. | §4; cell 6 code |
| P2-5 | **Minor** | 531/600 sample files are MPO (iPhone multi-picture) containers, not plain JPEG per PIL's format tag — undocumented in the project; harmless for PIL loading but a re-encode/cleaning step must preserve the primary image. | §2; `phase2_audit_results.json` |
| P2-6 | **Info** | All checkable counts reproduce exactly (see §1.1). No fabrication or arithmetic error found in any dataset count that can be checked from disk. | §1.1 |
| P2-7 | **Info** | Sample selection is exactly the documented evenly-spaced draw (600/600 files match the reconstruction from `file_listing.csv`). | §1.1 |
| P2-8 | **Info** | Two on-disk results files disagree by design (subset 0.7303 vs full-data 0.7654); the subset file is unlabelled. Phase 8 must reconcile; Phase 12 must cite only the full-data row. | §8 |
| P2-9 | **Info** | Near-duplicate (perceptual-hash) audit never done; random split cannot be shown leaf-disjoint. Phase 4 open item 1 stands; blocked on full-dataset access. | §4 |

## 11. Open items for later phases

1. Verify the full-data MD5 audit (934 sets / 1,133 files / 26 cross-class) — requires the full 6,640
   images; blocked on full-dataset access (link-only rule). Until then the numbers stay "stated in the
   published run, consistent with the listing's same-size bounds, unverified".
2. Near-duplicate pHash audit + grouped-split re-run (Phase 4 open item 1) — same blocker.
3. Resolve/label the 26 cross-class duplicate sets (expert review or drop disputed images) — same blocker.
4. Confirm the `totalBytes` vs listing-sum gap (P2-3) from Kaggle metadata if a live-browser read is done.
5. Label the top-level `results_summary.csv` as the subset run (Phase 8).
6. State CC BY-SA 4.0 (with attribution + share-alike) in the final paper; correct SURVEY_NOTES.md's
   "no licence listed" line (Phase 12/22).

---
*Phase 2 complete. All numbers above are recomputed from disk in this audit, or labelled as the Kaggle API
file listing / live API metadata where the full data is absent; stored notebook outputs were used only as
the comparison target, never as the source of a claimed number.*
