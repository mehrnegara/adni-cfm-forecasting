# Patient-Specific Probabilistic Forecasting of Alzheimer's Disease via Conditional Flow Matching

Code for the paper *Patient-Specific Probabilistic Forecasting of Alzheimer's
Disease via Conditional Flow Matching*, NeurIPS 2026 Workshop on World Models
for High-Stakes Health.

The model forecasts a participant's future disease state from their current
state, the elapsed time, and baseline covariates. The state has seven
variables: bilateral hippocampal volume, bilateral lateral-ventricle volume,
surface-area-weighted cortical thickness, MMSE, ADAS-Cog13 and CDR-SB, plus the
diagnosis (CU, MCI or AD dementia). A conditional flow-matching model learns the
distribution of one-step state changes. It is rolled out autoregressively over
each participant's actual follow-up dates, so every forecast is a set of
sampled trajectories rather than a single path. It is compared with a linear
mixed-effects model, a deterministic MLP and a heteroscedastic Gaussian MLP
trained on the same inputs and targets.

**No data are included.** The study uses data from the Alzheimer's Disease
Neuroimaging Initiative (ADNI). ADNI's data use agreement does not allow
redistribution, so you need your own ADNI access to run this code (see
[Data](#data)).

## Repository layout

```
adni_cfm/                     Python package
    cohort.py                 builds the ADNI cohort (baseline episodes, patient split,
                              training pairs, sparse rollout events)
    flow.py, flow_matching_model.py, deterministic_mlp.py,
    heteroscedastic_mlp.py, mixed_effects.py
                              the four models
    run_comparison.py         trains a model and rolls it out on validation or test
    select_architectures.py   ranks architectures on sparse validation rollouts
    evaluate.py, metrics.py, rollout_horizon_analysis.py
                              scoring, by horizon and overall
    paired_*_significance.py  paired patient-level tests
    apoe4_counterfactual_rollout.py
                              APOE-ε4 conditioning analysis
    plot_patient_*.py, export_*_panels.py
                              patient-level rollout figures
notebooks/
    1_build_cohort.ipynb      builds and audits the cohort
    2_train_and_evaluate.ipynb
                              trains, selects on validation, evaluates on test
figures/make_figures.py       horizon, feature-level and diagnosis figures
tests/                        unit tests (synthetic data)
data/                         put the ADNI tables here (see data/README.md)
outputs/                      created when you run the code; ignored by git
    cohort/                   cohort files
    experiments/              checkpoints, forecasts, metrics and figures
```

## Installation

The paper's results were produced with Python 3.9.19.

```bash
git clone <this repository>
cd adni-cfm-forecasting
python3.9 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` pins the versions used for the paper (PyTorch 2.5.1, NumPy
2.0.2, pandas 2.3.1, statsmodels 0.14.5 and others). Training runs on CPU; a
GPU is used automatically when PyTorch finds one. All commands below are run
from the repository root.

## Data

Request ADNI access at [adni.loni.usc.edu](https://adni.loni.usc.edu). Then
download the five study tables below from the LONI Image and Data Archive
(IDA) and place them under `data/` with these exact names.

| ADNI table (IDA name) | Path the pipeline reads |
|---|---|
| Key ADNI tables merged into one table (`ADNIMERGE`) | `data/KeyADNItablesMerged/ADNIMERGE_14Apr2026.csv` |
| Diagnostic Summary (`DXSUM`) | `data/DiagnosisSummary/DXSUM_14Apr2026.csv` |
| UCSF Cross-Sectional FreeSurfer (7.x) (`UCSFFSX7`) | `data/UCSF-Cross-SectionFreeSurfer/UCSFFSX7_14Apr2026.csv` |
| MAYO ADIR LAB MRI Quality (`MRIQC`) | `data/MRIQC_07May2026.csv` |
| UC Berkeley - Amyloid PET 6mm Res analysis (`UCBERKELEY_AMY_6MM`) | `data/UCBERKELEY_AMY_6MM_07May2026.csv` |

The dates in the file names are those of the paper's downloads. A newer
download will have a different date in its name; rename it, or symlink it, to
the path above. [`data/README.md`](data/README.md) lists the row counts and
SHA-256 hashes of the paper's files. The pipeline writes the same fields for
your files to `outputs/cohort/source_inventory.csv`, so you
can tell whether you are working from identical inputs. ADNI tables are updated
over time; different exports will give a different cohort and split, and
therefore numbers that differ from the paper.

## Reproducing the paper

The protocol is: choose checkpoints and architectures on validation only,
freeze them, then evaluate on the test set once. The training notebook enforces
this. Like the preprocessing pipeline, it stops with an error rather than
continue when an artifact is stale, missing, or was produced under different
settings.

### 1. Build the cohort

```bash
python -m adni_cfm.cohort
```

Or run `notebooks/1_build_cohort.ipynb`, which also shows cohort, timing and
exclusion audits. The output goes to `outputs/cohort/`. The defaults are the
paper's settings: split seed 142, a 60-day MRI–cognition window, a 365-day
amyloid-PET window, and PET QC pass only. The first run creates
`split_manifest.csv`. Later runs reuse it, and stop if the eligible roster has
changed (pass `--regenerate-split` to rebuild it on purpose). From the paper's
input files (matching hashes in [`data/README.md`](data/README.md)), a fresh run
reproduces the paper's cohort and split exactly: 1,251 participants, split
878 / 188 / 185 into train / validation / test.

### 2. Train and select architectures (validation)

Open `notebooks/2_train_and_evaluate.ipynb` and run it with the settings it ships with (`EVALUATION_SPLIT = 'validation'`,
`RUN_TRAINING = True`). This step:

1. trains the linear mixed-effects baseline and, for each neural family
   (deterministic MLP, Gaussian MLP, flow matching), three-hidden-layer networks
   of width 16, 32, 64 and 128. Each run has at most 40,000 updates, and its
   checkpoint is chosen with the model's own loss on aligned validation pairs;
2. reloads each checkpoint and rolls it out on the sparse validation events
   (200 samples per participant, seed 142);
3. ranks architectures within each family by the composite score
   `(6 × patient-macro nCRPS + Brier / 2) / 7`.

The paper's selections are `deterministic_mlp` (32×3), `hetero_mlp_w64_d3` and
`flow_matching_delta_w128_d3`. If your run selects different winners, the
notebook stops and asks you to update `SELECTED_*_MODEL` before going on.

Outputs go to `outputs/experiments/`; the selection table is
`sparse_validation_architecture_selection.csv`.

### 3. Evaluate the frozen models (test)

Set `EVALUATION_SPLIT = 'test'` and `RUN_TRAINING = False`, restart the kernel
and run the notebook again. Test mode only loads checkpoints; it never trains.
Each test forecast records `fit_called=false` and the checkpoint hashes in
`inference_provenance.json`. This run writes:

- `main_model_test_patient_macro_normalized_*` and
  `main_model_test_diagnosis_patient_macro_metrics.csv`: main results;
- `rollout_horizon_test_selected_models/`: results by rollout horizon
  (k = 1, 2, 3, 4+);
- `paired_significance_test_<flow>_vs_<baseline>/`: per-feature paired
  bootstrap and sign-flip tests.

### 4. Further analyses and figures

These commands read the test results from `outputs/experiments/` and write
their results there too. Each accepts `--help`, and `--exp-dir` to use another
experiment folder.

Aggregate paired tests on the patient-macro scores (continuous and diagnosis):

```bash
python -m adni_cfm.paired_macro_model_significance --split test \
    --model-a flow_matching_delta_w128_d3 \
    --model-bs hetero_mlp_w64_d3 deterministic_mlp linear_mixed_effects
python -m adni_cfm.paired_diagnosis_significance --split test
```

The bootstrap draws for all comparators share one random stream, so keep the
comparator order above to reproduce the paper's confidence intervals exactly.

Horizon, feature-level and diagnosis figures (written to
`outputs/experiments/figures/`):

```bash
python figures/make_figures.py
```

Patient rollout panels for chosen test participants (written to
`outputs/experiments/patient_panels/`):

```bash
python -m adni_cfm.plot_patient_panels --patient-ids <PTID> [<PTID> ...]
python -m adni_cfm.export_patient_panels
```

APOE-ε4 conditioning analysis. This draws new samples from the frozen flow
checkpoint at the allele counts each participant does not have; all other
inputs stay fixed:

```bash
python -m adni_cfm.apoe4_counterfactual_rollout
python -m adni_cfm.export_apoe4_panels --legend-allele-counts 0 2
```

The LaTeX tables in the paper were assembled by hand from the CSV files above.

## Tests

```bash
python -m unittest discover -s tests
```

The tests use synthetic data and do not need ADNI access.

## Reproducibility notes

- All random draws use seed 142, which `run_comparison.py` sets for Python,
  NumPy and PyTorch. Different hardware or PyTorch builds can still change
  results slightly, especially on GPU.
- Every run directory records its configuration (`run_config.json`), the
  train-only normalization statistics, and the SHA-256 hashes of its inputs and
  checkpoints, so you can check which data and weights a result came from.
- The paper does not report hardware or runtimes.

## Citation

```bibtex
@inproceedings{aminy2026cfm,
  title     = {Patient-Specific Probabilistic Forecasting of {Alzheimer's} Disease via Conditional Flow Matching},
  author    = {Aminy, Mehrnegar and Jahanshad, Neda and Duddalwar, Vinay and Oberai, Assad A.},
  booktitle = {NeurIPS 2026 Workshop on World Models for High-Stakes Health},
  year      = {2026}
}
```

## License

The code is released under the [MIT License](LICENSE).

## Acknowledgements

Data used in preparation of this work were obtained from the Alzheimer's
Disease Neuroimaging Initiative (ADNI) database
([adni.loni.usc.edu](https://adni.loni.usc.edu)). As such, the investigators
within the ADNI contributed to the design and implementation of ADNI and/or
provided data but did not participate in analysis or writing of this report. A
complete listing of ADNI investigators can be found at
<http://adni.loni.usc.edu/wp-content/uploads/how_to_apply/ADNI_Acknowledgement_List.pdf>.

Data collection and sharing for ADNI is funded by the National Institute on
Aging (National Institutes of Health Grant U19 AG024904). The grantee
organization is the Northern California Institute for Research and Education.
In the past, ADNI has also received funding from the National Institute of
Biomedical Imaging and Bioengineering, the Canadian Institutes of Health
Research, and private sector contributions through the Foundation for the
National Institutes of Health (FNIH) including generous contributions from the
following: AbbVie, Alzheimer's Association; Alzheimer's Drug Discovery
Foundation; Araclon Biotech; BioClinica, Inc.; Biogen; Bristol-Myers Squibb
Company; CereSpir, Inc.; Cogstate; Eisai Inc.; Elan Pharmaceuticals, Inc.; Eli
Lilly and Company; EuroImmun; F. Hoffmann-La Roche Ltd and its affiliated
company Genentech, Inc.; Fujirebio; GE Healthcare; IXICO Ltd.; Janssen
Alzheimer Immunotherapy Research & Development, LLC.; Johnson & Johnson
Pharmaceutical Research & Development LLC.; Lumosity; Lundbeck; Merck & Co.,
Inc.; Meso Scale Diagnostics, LLC.; NeuroRx Research; Neurotrack Technologies;
Novartis Pharmaceuticals Corporation; Pfizer Inc.; Piramal Imaging; Servier;
Takeda Pharmaceutical Company; and Transition Therapeutics.
