<p align="center"><img src="assets/banner.png" alt="Bishop 1.0, a pretrained model for tables, from LEC AI" width="100%"></p>

<p align="center">
<a href="https://creativecommons.org/licenses/by-nc/4.0/"><img src="https://img.shields.io/badge/licence-CC%20BY--NC%204.0-D23F18" alt="Licence: CC BY-NC 4.0"></a>
<img src="https://img.shields.io/badge/python-3.11%2B-111111" alt="Python 3.11 or newer">
<img src="https://img.shields.io/badge/tasks-classification%20%C2%B7%20regression-111111" alt="Tasks: classification and regression">
<a href="https://lecai.ai/benchmarks"><img src="https://img.shields.io/badge/benchmarks-lecai.ai-111111" alt="Benchmarks on lecai.ai"></a>
</p>

# Bishop 1.0

Bishop 1.0 is LEC AI's tabular foundation model for classification and regression. It was pretrained from scratch on synthetic data, in two stages. Give it rows with known answers and it predicts the answer for new rows: the labelled rows are read as context, so there is no training or tuning on your data.

[Model page](https://huggingface.co/lec-ai/bishop-1.0) · [Usage guide](USAGE.md) · [Licence](LICENSE)

## At a glance

| | |
|---|---|
| Tasks | Classification and regression |
| Classes | 2 to 10 directly. `BishopClassifier` handles more with output codes |
| Size | 261M parameters per task file, 1.04 GB each |
| Ensemble | 32 members, one fixed default configuration |
| Precision | float16 mixed precision |
| Needs | Linux, Python 3.11 or newer, an NVIDIA GPU |
| Licence | CC BY-NC 4.0, non commercial |

## Results

Our own runs of Bishop 1.0 at the release commit, with default settings. Places are against each board's published results in late December 2026. No board has listed Bishop 1.0 yet.

| Board | What was run | Place |
|---|---|---|
| TALENT | 300 tables, 15 seeds, 4,500 runs | 5th of 54 methods, mean rank 9.62 |
| TabArena Lite | 51 datasets | 5th of 123 models (7th of all 139 entries), Elo 2040 |
| ScoringBench | 98 datasets, 490 folds | 9th of 75 on CRPS, 2nd on density |

<p align="center"><img src="assets/talent.png" alt="TALENT: average rank of the ten highest placed methods with 95% intervals. Bishop 1.0 is 5th with 9.62." width="560"></p>

<p align="center">
<img src="assets/tabarena.png" alt="TabArena Lite: Elo of the ten highest placed entries with intervals. Bishop 1.0 is 7th with 2040." width="48%">
<img src="assets/scoringbench.png" alt="ScoringBench: Bishop 1.0's place among 75 entries on the accuracy and density scores, from 2nd on density to 11th on squared error." width="48%">
</p>

We also ran five open collections of public tables. They have no leaderboard, so these are scores and not places. The figures cover the normal sized tasks. Six large tables did not finish a run inside an hour.

| Collection | Result |
|---|---|
| OpenML CTR23 | 34 regression tasks: median R squared 0.9378, mean R squared 0.7729. |
| OpenML CC18 | 61 classification tasks: mean accuracy 0.9002, mean AUC 0.9391, mean log loss 0.2248. |
| TabZilla | 144 classification tasks: mean accuracy 0.8888, mean AUC 0.9317 (on 137 tasks), mean log loss 0.2774. |
| AMLB | 42 classification tasks: mean accuracy 0.8707, mean AUC 0.9258, mean log loss 0.3432; 23 regression tasks: median R squared 0.8184, mean R squared 0.6758. |
| Grinsztajn | 20 classification tasks: mean accuracy 0.8216, mean AUC 0.8835, mean log loss 0.3601; 34 regression tasks: median R squared 0.9092, mean R squared 0.7298. |

Method and every figure: [lecai.ai/benchmarks](https://lecai.ai/benchmarks).

## Model files

The weights are on the model page, not in this repository.

| File | Use |
|---|---|
| `Bishop-1_cls.safetensors` | Classification |
| `Bishop-1_reg.safetensors` | Regression |

## Quick start

Install the code. Access to the weights is by request, so sign in with `hf auth login` once you are approved.

```bash
pip install huggingface_hub "git+https://github.com/LEC-AI/bishop-1"
```

```python
from huggingface_hub import hf_hub_download
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.model_selection import train_test_split

from Bishop.estimators import BishopClassifier, BishopRegressor

# Classification
X, y = load_breast_cancer(return_X_y=True, as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)
weights = hf_hub_download("lec-ai/bishop-1.0", "Bishop-1_cls.safetensors")
classifier = BishopClassifier(model_path=weights, random_state=0).fit(X_train, y_train)
labels = classifier.predict(X_test)
probabilities = classifier.predict_proba(X_test)  # columns follow classifier.classes_

# Regression
X, y = load_diabetes(return_X_y=True, as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)
weights = hf_hub_download("lec-ai/bishop-1.0", "Bishop-1_reg.safetensors")
regressor = BishopRegressor(model_path=weights, random_state=0).fit(X_train, y_train)
values = regressor.predict(X_test)
```

Inputs are pandas data frames or NumPy arrays. Training and new rows need the same columns in the same order. Columns can hold numbers, categories, dates and missing values.

## Hardware

Memory grows with the number of rows and columns. We ran the model on 300 public tables with up to 97,922 training rows, 308 columns and 100 classes, on NVIDIA A100 GPUs with 40 GB. 97% of the runs peaked below 24 GB and the largest reached 35.4 GB.

## Intended use

- Predicting a category or a number from a table with numeric, categorical or date columns
- Research, evaluation and public benchmarks

## Not intended for

- Images, audio, video or long free text. Text columns are treated as categories
- Commercial use
- Being the only basis for decisions about people, such as credit, hiring or health

## Architecture

- A transformer with 24 blocks. Columns enter in pairs, and the target has its own tokens.
- Each block attends across rows, reading only the labelled rows, and then across columns. New rows do not read each other.
- Classification outputs up to 10 classes. Regression outputs a distribution over 5,000 bins, which is reduced to one value.
- 32 members see the table with different column orders, encodings and scaling, and their predictions are combined.

## Training

- **Training data:** synthetic tabular data only.
- **Pretraining:** two stages. First classification, regression and missing value imputation together, then classification and regression separately.

## Limits

- It predicts one target column at a time.
- Memory grows with the table, so very large tables may not fit on one GPU.
- Results can differ slightly between GPUs, library versions and batch sizes, because it runs in half precision.
- It was trained on synthetic tables, so its behaviour in a specific field or for a specific group of people is not known in advance. Check it on your own held out data first, and check that your labelled data is free of bias.

## Reproduce a TALENT score

```bash
pip install .
hf download lec-ai/bishop-1.0 Bishop-1_cls.safetensors Bishop-1_reg.safetensors --local-dir run/weights
export TALENT_DATA_DIR=/path/to/TALENT/data CUDA_VISIBLE_DEVICES=0
echo Moneyball > run/one.txt
python eval/talent300.py run/weights run/out.jsonl run/one.txt 0 --label full
```

Expected for `Moneyball`, seed 0, on an NVIDIA A100 40 GB: RMSE 18.901, R2 0.9576, MAE 15.066.
Expected for `Pima_Indians_Diabetes_Database`, seed 0: accuracy 0.7597, AUC 0.8702, F1 0.6337.

All 300 datasets and seeds: `python eval/talent300.py run/weights run/out.jsonl eval/talent300_datasets.txt 0-14 --label full`

**Protocol.** The model reads TALENT's official training partition as context and is scored on the fixed test partition. Default settings, with no hyperparameter or threshold tuning per table. No setting was chosen on TALENT's test partition: the settings were compared once on its validation partition, for 102 tables, and the defaults were kept. An earlier version of the code had been run on the test partition before that, and the choice of float16 over bfloat16 was first made on test rows of another benchmark. The paper lists every earlier run.

**Seeds.** The seed sets the estimator's random draws: the order of the labels, the column recipes of the 32 members and, above 10 classes, the code book that maps classes to 10 groups.

## Version

1.0, the first release.

## Licence and citation

Code and weights: [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The full text is in `LICENSE`.

```bibtex
@misc{chouhan2026bishop,
  title  = {Bishop 1.0: a pretrained in-context model for tables},
  author = {Chouhan, Avdhesh Singh and Perry, Jack},
  year   = {2026},
  url    = {https://huggingface.co/lec-ai/bishop-1.0}
}
```

Questions: bishop@lecai.ai
