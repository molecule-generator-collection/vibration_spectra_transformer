# Frequency + Raman model

This two-component variant uses only Raman intensities and frequencies as input.
Training results are saved to `results/raman_freq_transformer/` by default, so
they do not overwrite results from the three-component or IR variant.

```bash
pipenv run python raman_freq/train.py --epochs 100 --batch-size 64
pipenv run python raman_freq/evaluate.py --split test
pipenv run python raman_freq/predict.py --input spectra.csv --top-k 5
```

Evaluation results are automatically saved to
`results/raman_freq_transformer/evaluation_<split>.json`.

The inference CSV must contain the spectrum columns `freq` and `Raman`.

The default initial learning rate is `1e-4`, and the default dropout rate is
`0.0`. To change them, specify `--initial-learning-rate` and `--dropout`.
