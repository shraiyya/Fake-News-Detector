# News text classification

A supervised text-classification experiment using TF-IDF features and a passive-aggressive classifier.

## Project scope

The original README reports about 93% accuracy. That historical result has not been independently reproduced in this audit. Classification reflects dataset labels and does not verify factual truth.

## Repository guide

- [fake_news.ipynb](fake_news.ipynb)
- [fake_news.py](fake_news.py)
- [news.zip](news.zip)

## Technical design

The notebook loads data, prepares features, fits models, and inspects evaluation outputs. Processing runs in the notebook kernel.

## Technology

Python, pandas, NumPy, scikit-learn, matplotlib, seaborn.

## Setup and usage

The historical notebook expects /content/news.csv. Extract news.zip locally and update that path before running. The Python export mirrors the notebook.

Start with [fake_news.ipynb](fake_news.ipynb).

Use an isolated Python environment and Jupyter. Inspect imports, install the selected notebook dependencies, then run cells in order. A fully pinned historical environment is not supplied.

## Results and limitations

The original README reports about 93% accuracy. That historical result has not been independently reproduced in this audit. Classification reflects dataset labels and does not verify factual truth.

## Next improvements

- Record a reproducible environment and verification steps for the selected artifact.
- Keep historical results distinct from newly measured outcomes.

## Attribution and reuse

This repository preserves historical coursework or project material. Third-party datasets, course material, and libraries retain their original terms. No new project-wide license is asserted.

[Historical project notes](HISTORICAL_README.md) retain the earlier description and credits.

## Reproducible baseline

`train.py` adds a separate TF-IDF and linear hinge-loss baseline with a fixed stratified split. It avoids selecting hyperparameters on the test set.

```sh
python3 -m venv .venv
. .venv/bin/activate
pip install pandas scikit-learn
python train.py /path/to/news.csv
```

This baseline uses SGDClassifier rather than the historical passive-aggressive training loop. Its results must be reported separately from the old notebook.
