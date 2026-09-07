# Frequency + IR model

This two-component variant uses only IR intensities and frequencies as input.
Training results are saved to `results/ir_freq_transformer/` by default, so they
do not overwrite results from the three-component or Raman variant.

```bash
pipenv run python ir_freq/train.py --epochs 100 --batch-size 64
pipenv run python ir_freq/evaluate.py --split test
pipenv run python ir_freq/predict.py --input spectra.csv --top-k 5
```

Evaluation results are automatically saved to
`results/ir_freq_transformer/evaluation_<split>.json`.

The inference CSV must contain the spectrum columns `freq` and `IR`.

The default initial learning rate is `1e-4`, and the default dropout rate is
`0.0`. To change them, specify `--initial-learning-rate` and `--dropout`.
