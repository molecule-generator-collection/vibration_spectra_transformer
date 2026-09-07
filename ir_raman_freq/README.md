# Frequency + IR + Raman model

This three-component variant stacks frequencies, IR intensities, and Raman
intensities as input. Run the following commands from the repository root.

```bash
pipenv run python ir_raman_freq/train.py --epochs 100 --batch-size 64
pipenv run python ir_raman_freq/evaluate.py --split test
pipenv run python ir_raman_freq/predict.py --input spectra.csv --top-k 5
```

Evaluation results are automatically saved to
`results/ir_raman_transformer/evaluation_<split>.json`.

Training results are saved to `results/ir_raman_transformer/` by default. The
inference CSV must contain the three columns `freq`, `IR`, and `Raman`.

The default initial learning rate is `1e-4`, and the default dropout rate is
`0.0`. To change them, specify `--initial-learning-rate` and `--dropout`.

Shared training, evaluation, and inference logic is located in `scripts/`. The
files in this directory are entry points that fix the inputs and output paths
for the three-component variant.

## Evaluate Heavy-Atom-Count Extrapolation on MMP1%

`prepare_mmp_evaluation.py` reads `MMP1%.zip` directly and creates evaluation
tensors for each heavy-atom count along with `analysis_manifest.csv`. When a
checkpoint is provided, the input spectrum length, SMILES length, and vocabulary
size are read from that checkpoint.

First, verify the data and execution environment using only 100 samples of size
10.

```bash
pipenv run python ir_raman_freq/prepare_mmp_evaluation.py \
  --input /absolute/path/to/MMP1%.zip \
  --checkpoint /absolute/path/to/best.pt \
  --output-dir data_diretory/mmp_evaluation_smoke \
  --min-heavy-size 10 \
  --max-heavy-size 10 \
  --max-samples-per-size 100

pipenv run python ir_raman_freq/evaluation.py \
  --checkpoint /absolute/path/to/best.pt \
  --data-dir data_diretory/mmp_evaluation_smoke \
  --output-dir results/ir_raman_transformer/mmp_evaluation_smoke \
  --device cuda:0 \
  --batch-size 64 \
  --save-predictions
```

To evaluate the complete dataset, run the following commands. The `truncate`
policy trims spectra that exceed the checkpoint's input length, retaining values
from the beginning up to that length. The manifest and evaluation results record
whether truncation occurred and the fraction truncated.

```bash
pipenv run python ir_raman_freq/prepare_mmp_evaluation.py \
  --input /absolute/path/to/MMP1%.zip \
  --checkpoint /absolute/path/to/best.pt \
  --output-dir data_diretory/mmp_evaluation_truncate \
  --min-heavy-size 10 \
  --max-heavy-size 70 \
  --overflow-policy truncate

pipenv run python ir_raman_freq/evaluation.py \
  --checkpoint /absolute/path/to/best.pt \
  --data-dir data_diretory/mmp_evaluation_truncate \
  --output-dir results/ir_raman_transformer/mmp_evaluation_truncate \
  --min-heavy-size 10 \
  --max-heavy-size 70 \
  --device cuda:0 \
  --batch-size 64 \
  --beam-size 5 \
  --save-predictions
```

For a strict comparison limited to molecules whose complete spectra fit within
the model input length, specify a separate output directory and prepare the data
with `--overflow-policy reject`.

```bash
pipenv run python ir_raman_freq/prepare_mmp_evaluation.py \
  --input /absolute/path/to/MMP1%.zip \
  --checkpoint /absolute/path/to/best.pt \
  --output-dir data_diretory/mmp_evaluation_strict \
  --min-heavy-size 10 \
  --max-heavy-size 70 \
  --overflow-policy reject
```

Evaluation loads one size directory at a time, so the complete evaluation
dataset is never held in memory at once. Results are saved as follows.

- `evaluation.json`: All overall and per-heavy-atom-count metrics
- `evaluation_by_heavy_size.csv`: Comparison table by heavy-atom count
- `evaluation_molecules.csv`: Per-molecule analysis data combining all sizes
- `predictions/sizeN.csv`: Candidates and metrics for each molecule, when
  `--save-predictions` is specified

The metrics are the exact-match rates for canonical SMILES at Top-1/3/5, valid-
SMILES rate, Top-1 Tanimoto similarity of Morgan fingerprints, molecular-formula
match rate, mean absolute error in heavy-atom count among valid Top-1
predictions, and spectrum-truncation rate. If GPU memory is insufficient, reduce
`--batch-size`.

### Analyze Functional-Group Recovery

The `evaluation_molecules.csv` created with `--save-predictions` can be passed
directly to the existing `analyze_molecular_performance.py` script.

```bash
pipenv run python scripts/analyze_molecular_performance.py \
  --input results/ir_raman_transformer/mmp_evaluation_truncate/evaluation_molecules.csv \
  --output-dir results/ir_raman_transformer/mmp_evaluation_truncate/molecular_analysis \
  --target top1_correct \
  --min-group-size 20
```

In addition to the effects of functional groups on ordinary exact-match rates,
the analysis outputs the following files.

- `functional_group_recovery.csv`: Top-1 precision, recall, and F1, plus Top-3/5
  recall, for each functional group
- `functional_group_recovery_by_heavy_size.csv`: The metrics above aggregated by
  heavy-atom count
- `functional_group_recovery.png`: Comparison of Top-1/3/5 recall by functional
  group
- `molecule_analysis.csv`: A table of all molecules with functional-group flags
  and counts added for the ground-truth and predicted molecules

Here, Top-3/5 recall is the fraction of ground-truth molecules containing a
functional group for which at least one of the top three or five candidates also
contains that group. This makes it possible to evaluate whether local structures
such as carbonyls or nitriles can be recovered from spectra even when the exact-
match rate for the complete structure is low. Each recall and precision value is
reported with a 95% Wilson confidence interval and the number of relevant
molecules. For rare functional groups, do not draw conclusions from
`presence_accuracy` alone, because negative examples may dominate; consider
precision, recall, and their confidence intervals together.
