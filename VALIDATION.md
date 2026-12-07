# Execution record

Validated on 2026-10-06 using Python 3.12.14 on Linux.

## Full-source execution

The full database was built from all 1,746 locked raw assets (approximately
28.3 GB), with no synthetic data or omitted records:

| Source | Images |
| --- | ---: |
| EMPS | 465 |
| HRTEM | 407 |
| Co3O4 | 256 |
| Total | 1,128 |

The database contains 23,386 measured objects. These are EMPS particle
instances and HRTEM/Co3O4 connected components; the total is not a count of
individually resolved physical particles across all sources.

Completed checks:

- Full raw-asset checksums and expected source counts.
- SQLite integrity, foreign keys and paired-image references.
- Derived mask checksums, dimensions, binary values and foreground pixel totals.
- Group isolation and exact-image leakage between training, validation and test.
- Eight scientific and atomic-publication unit tests.
- Dependency consistency (`python -m pip check`).
- Visual inspection of generated dataset overview, mask overlays and pixel-size
  distributions.

The machine-readable report is
[`validation/native-validation.json`](validation/native-validation.json).

## Full rebuild / idempotency

The validated full database was completely rebuilt from the same locked raw
assets. Both builds contained 1,128 images and 23,386 objects with identical
sorted logical table contents. The rebuilt outputs then passed full verification.

Logical database fingerprint (SHA-256):

```text
cab870d82508ffcb3589248f91797cef2ab4e00fbb51bddf8413da16d310c5a3
```

See [`validation/native-idempotency.json`](validation/native-idempotency.json).
This comparison checks database contents, rather than SQLite file-layout bytes.
To repeat the two-build check after downloading the data, run `just idempotency`.

## Container entry point

The preparation environment cannot run Podman. A separate clean Ubuntu 24.04
GitHub Actions runner executes the exact default `just` command, followed by
`make test` inside the built container.

[Container execution log](https://github.com/billalgio103-glitch/Special-Topic/actions/runs/37539035191)

**Passed on 2026-10-06.** The clean runner downloaded all sources and completed
`just`, including database construction, full verification and all three figures.
All eight container tests also passed. The run took approximately 17 minutes;
download time varies with network conditions.

The container database contained the same 1,128 images and 23,386 objects, and
its logical fingerprint exactly matched the native builds above. The SQL summary
view's floating-point averages can differ in their final digit between SQLite
builds; the stored database rows and their fingerprint matched.

See [`validation/ci-validation.json`](validation/ci-validation.json) for the
report extracted from the workflow log and
[`validation/ci-run.json`](validation/ci-run.json) for the tested source commit
and workflow result. Subsequent documentation-only commits do not change the
tested ETL code.

## ETL Part II: safetensors export

`just pipeline` now continues after the DB to `data/inputs/{train,eval}.safetensors`.
`just check` reloads both files with `safetensors.torch.load_file` and
`TensorDataset`/`DataLoader`, re-checks them against the DB, and runs the unit tests.

### Full-source container run

[Workflow run #5](https://github.com/billalgio103-glitch/Special-Topic/actions/runs/39886805607)
on a clean Ubuntu 24.04 runner executed `just pipeline` and then `just check` for
commit `3fbec65`. **It passed on 2026-10-23** in about 17 minutes. All 13 container
tests passed.

The DB again contained 1,128 images and 23,386 objects. Its logical fingerprint,
`cab870d8...c5a3`, matches the Part I builds exactly, so the Part II changes did
not alter the database.

| File | Images | EMPS | HRTEM | Co3O4 | Groups | Size |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `train.safetensors` (DB train + validation) | 982 | 397 | 329 | 256 | 284 | 307 MB |
| `eval.safetensors` (DB test) | 146 | 68 | 78 | 0 | 50 | 46 MB |

No image or group appears in both files. Each train group belongs to exactly one
fold. The fold sizes are 420, 95, 144, 218 and 105 images. Fold 0 is large because
the 256 Co3O4 patches form one group, which cannot be split without leakage.

File SHA-256:

```text
train  f0c46d30c570e6b508bfb72c4251f2351d1c6f9b7878531e4149890267f88260
eval   efc1fb8d5644d5c5e70b4c05607a1e8a363aafabab097155d6dbdbfb01c4f203
```

See [`validation/ci-tensors-validation.json`](validation/ci-tensors-validation.json)
and [`validation/ci-part2-run.json`](validation/ci-part2-run.json).

An earlier attempt (run #4) was cancelled after 1 h 35 min. The NERSC HRTEM server
refused connections from the runner at the time. Run #5 used the same commit and
downloaded every asset.

### Development-subset checks

Local checks on a 40-image EMPS subset (Windows, Python 3.12, native venv, no
Podman) passed. The subset is the first 40 `emps` entries of `samples`, in
`sources.lock.json` order, applied to a throwaway copy of the repository:

```python
import json
m = json.load(open("sources.lock.json"))
S = [s for s in m["samples"] if s["dataset"] == "emps"][:40]
need = {s[k] for s in S for k in ("image_asset", "mask_asset")}
m["samples"] = S
m["assets"] = [a for a in m["assets"] if a["path"] in need]
m["sources"] = [dict(s, expected_samples=len(S)) for s in m["sources"] if s["id"] == "emps"]
json.dump(m, open("sources.lock.json", "w"))
```

A different 40-image selection gives a different train/eval count, because the
split follows whole groups. Results for this selection:

- export and `check_tensors.py`: 32 train images (31 groups, 5 folds), 8 eval
  images (6 groups), with no group or image shared between them;
- `check_idempotency.py`: identical DB fingerprint and identical SHA-256 for both
  tensor files across two rebuilds;
- 2 HRTEM DM3 images: export to 256 x 256 kept the foreground fraction (0.60%).

The two-build tensor comparison (`just idempotency`) has been run on this subset
only, not on the full data.

## Model & Report Part I: training and report

[Workflow run #8](https://github.com/billalgio103-glitch/Special-Topic/actions/runs/44169351848)
ran `just pipeline` and `just check` on commit `064a802` on a clean Ubuntu 24.04
runner. **It passed on 2026-11-17** in 28 minutes, about 10 of them training. All
19 container tests passed.

The pipeline produced the same DB fingerprint (`cab870d8...c5a3`) and the same
tensor files as the Part II run (`train` `f0c46d30...`, `eval` `efc1fb8d...`).
Training used 887 fit images, 95 validation images (fold 1) and 146 held-out test
images, for 6 epochs on CPU. Epoch 5 had the best validation AUC (0.861) and was kept.

| Held-out test | Pixel AUC | EMPS | HRTEM |
| --- | ---: | ---: | ---: |
| U-Net | 0.921 | 0.864 | 0.908 |
| Negative control (dummy) | 0.500 | 0.500 | 0.500 |
| Positive control (noisy truth, expected 0.921) | 0.921 | 0.922 | 0.921 |

U-Net Dice at threshold 0.5 was 0.686. There are no Co3O4 test images.

The uploaded `report` artifact held a three-page `report/report.pdf` with all four
figures, plus `results.json` and the figure PNGs. The PDF text and figures were
checked by hand after download.

See [`validation/ci-model-run.json`](validation/ci-model-run.json) and
[`validation/ci-model-results.json`](validation/ci-model-results.json), a copy of the
run's `data/model/results.json`.

The U-Net AUC equals the positive control's here. That control only checks the
metric code (σ = 0.5 noise on the true mask), so it is not a ceiling for the model.
The "retrain when the data changes" rule was checked on the development subset
(an unchanged rebuild left the tensor files untouched), not on the full data.

## Model & Report Part II: analysis, article-style report and slides

Part II adds `scripts/analyze.py` (confusion matrices, per-image predicted vs actual
coverage, per-image descriptors for a pairplot, UMAP of the U-Net bottleneck
features, SHAP attributions of per-image Dice), macro AUC and Dice for every model
in `results.json`, an article-style `report/report.typ`, and presentation slides
`report/slides.typ`. `just` now ends with both PDFs.

### Development check: all 465 EMPS images (no Podman)

The full-data sources HRTEM (NERSC) and Co3O4 (Zenodo) could not be reached from
the development machine, so the new stages were run on every EMPS image (Linux,
Python 3.13, native venv, PyPI `torch==2.14.1`, the other packages as locked).
The lock file was reduced to the 465 EMPS samples in a throwaway copy, as in the
subset recipe above. `make all` steps ran in order: download, DB, verification,
tensors, training (6 epochs, default settings), analysis, figures, report and
slides.

| Held-out EMPS test (68 images) | Pixel AUC | Macro AUC | Dice at 0.5 |
| --- | ---: | ---: | ---: |
| U-Net | 0.890 | 0.890 | 0.772 |
| Negative control (dummy) | 0.500 | 0.500 | 0.000 |
| Positive control (noisy truth, expected 0.921) | 0.922 | 0.922 | 0.786 |

Predicted and true foreground fraction per test image: R² 0.72, mean absolute
error 10.2% of the image area. Per-image Dice: median 0.831, mean 0.761. The SHAP
descriptor model had a grouped cross-validated R² of 0.09, so its attributions are
weak on this subset. The report (7 pages) and slides (15 pages) compiled and were
checked page by page as rendered images.

These numbers are EMPS-only and are not comparable to the three-source results
above. Training repeats exactly with the same settings (`tests/test_model.py`), but
a different `--threads` value changes floating-point summation order: a 2-thread
run of the same data gave a held-out AUC of 0.895 instead of 0.890.

All 25 unit tests passed, including the new `tests/test_analysis.py` (macro AUC,
confusion counts, predicted vs actual R², SHAP with two sources, and a repeatable
train → analyze run) and a test that published files are 0644.

### Full-data container run

[Workflow run #9](https://github.com/billalgio103-glitch/Special-Topic/actions/runs/47712886632)
ran `just pipeline` and `just check` on commit `e44d5b5` (pull request #1) on a
clean Ubuntu 24.04 runner. **It passed on 2026-12-06** in 41 minutes: 36 for the
pipeline, including both PDFs, and 3 for the checks. All 25 container tests passed.

The DB fingerprint (`cab870d8...c5a3`) and both tensor files (`train`
`f0c46d30...`, `eval` `efc1fb8d...`) matched the earlier runs. Training reproduced
the Part I run exactly: the same validation AUC at every epoch (best epoch 5,
0.861) and the same held-out pixel AUC, 0.920942847941587.

| Held-out test (146 images) | Pixel AUC | Macro AUC | EMPS AUC | HRTEM AUC | Dice at 0.5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| U-Net | 0.921 | 0.886 | 0.864 | 0.908 | 0.686 |
| Negative control (dummy) | 0.500 | 0.500 | 0.500 | 0.500 | 0.000 |
| Positive control (noisy truth, expected 0.921) | 0.921 | | 0.922 | 0.921 | |

The run log printed the pooled and macro AUCs. The per-source AUCs and the U-Net
Dice are those of `validation/ci-model-results.json`, whose predictions this run
reproduced exactly; their mean equals the logged macro AUC.

The macro AUC is 0.035 below the pooled AUC. Part of the pooled value comes from
ranking pixels of high-coverage EMPS images above those of low-coverage HRTEM
images, so the report gives both.

Analysis stage, from the run log:

| Quantity | Value |
| --- | ---: |
| Pooled pixel confusion at 0.5 (TP / FP / FN / TN) | 1,067,786 / 316,780 / 661,616 / 7,522,074 |
| Predicted vs true foreground fraction, R² (all / EMPS / HRTEM) | 0.66 / 0.43 / 0.65 |
| Mean absolute coverage error (all / EMPS / HRTEM) | 6.9% / 13.0% / 1.6% of image area |
| Per-image Dice, median / mean (146 images) | 0.595 / 0.540 |
| Silhouette of bottleneck features by source | 0.35 |
| SHAP descriptor model, grouped cross-validated R² | 0.17 |

The `report` artifact of the run holds `report.pdf` (1,184 KB), `slides.pdf`
(1,089 KB), `results.json`, `analysis.json` and the figures. It could not be
downloaded from the development machine (the artifact host is blocked there), so
the three-source PDFs were not inspected page by page. Their layout was checked on
a rendering with mock three-source values instead, and the next commit only moved
the confusion matrices to a full-width figure.

A second run on the follow-up commit (run #10) stopped in the download step: the
NERSC HRTEM mirror answered `HTTP 504 Gateway Time-out` for one file on all four
attempts (waits of 1, 2 and 4 s). `scripts/download.py` now makes six attempts with
waits of 5, 10, 20, 40 and 60 s and prints each retry, so a server outage of up to
about two minutes no longer stops `just`.

### Follow-up: folder name, slides and abstract wording

After pull request #1 was merged (`aa1a08d`), a second pass made three changes:

- The Python stages moved from `src/` to `scripts/`, the name in the assignment's
  chain (`Justfile -> ... -> ./scripts/*.py -> *.db -> ...`). All references were
  updated; the code did not change.
- With three sources, the UMAP slide's last line spilled onto a page of its own,
  the per-source AUC column wrapped, and three confusion matrices were too small
  beside the ROC curve. The slides now give each source its own AUC column and
  the confusion matrices their own slide (16 slides, none overflowing, checked on a
  rendering with three-source values).
- The abstract named the top SHAP feature as "the strongest driver of failure"
  even when the descriptor model explained little (full-data grouped CV R² 0.17).
  It now does so only when that R² exceeds 0.2, and otherwise reports the R².

A clean `make all` of this version on all 465 EMPS images passed and gave the same
held-out AUC as before (0.890), and all 25 unit tests passed.
