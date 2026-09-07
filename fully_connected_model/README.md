# Fully Connected Baseline

This is an independent baseline model that trains and evaluates on the same
processed data without modifying the Transformer implementation. Its encoder
and decoder consist only of Linear, LayerNorm, GELU, and Dropout layers; it does
not use attention, RNNs, or CNNs.

## Model

1. Set the padded portions of `freq`, `IR`, and `Raman` to zero, concatenate
   them, and flatten the result.
2. Use a fully connected encoder to transform the input into a fixed-length
   latent vector.
3. Use a fully connected decoder to transform the vector into features for each
   SMILES position.
4. Independently classify the token at each position with a shared Linear layer.

Because the model is non-autoregressive, it predicts all SMILES positions
simultaneously. As with the Transformer, the training loss is token-level cross
entropy that ignores padding.

## Training

Run commands from the repository root.

```bash
pipenv run python -m fully_connected_model.train --epochs 100 --batch-size 64
```

The default output directory is `results/fully_connected_baseline/`. The main
architecture parameters can be changed as follows.

```bash
pipenv run python -m fully_connected_model.train \
  --hidden-dimension 256 \
  --latent-dimension 128 \
  --encoder-layers 3 \
  --decoder-layers 3 \
  --dropout 0.1
```

### Initial Learning Rate

Set the initial learning rate with `--learning-rate`. Its default is `1e-4`.

```bash
pipenv run python -m fully_connected_model.train \
  --epochs 100 \
  --batch-size 64 \
  --learning-rate 5e-4
```

When comparing learning rates, use `--output-dir` to give each experiment a
separate output directory so that checkpoints and training histories do not get
mixed together.

```bash
pipenv run python -m fully_connected_model.train \
  --learning-rate 5e-4 \
  --output-dir results/fully_connected_baseline_lr5e-4
```

The specified learning rate is also recorded in `run_config.json` in the output
directory.

## Evaluation

```bash
pipenv run python -m fully_connected_model.evaluate --split test
```

This reports the same canonical Top-1/3/5 accuracy, valid-SMILES rate, and
cross-entropy loss as the Transformer variants. Probabilities at each position
are combined to produce Top-k sequences for the non-autoregressive model.
Results are automatically saved to
`results/fully_connected_baseline/evaluation_<split>.json`. Specify `--output`
to change the output path.

## Predict from a CSV File

```bash
pipenv run python -m fully_connected_model.predict \
  --input spectra.csv \
  --top-k 5 \
  --output results/fully_connected_predictions.csv
```

The input CSV format and preprocessing considerations are the same as those in
the Transformer `README.md`.
