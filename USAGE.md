# Bishop

Bishop predicts categories and continuous values from CSV files on a single NVIDIA GPU. The installed `bishop` command includes two small examples. Each uses 192 labeled training rows to predict 12 query rows. No training step is required.

## Install Bishop

Use a Python 3.11 or newer environment on Linux with a CUDA-enabled build of PyTorch and a compatible NVIDIA GPU. The tested runtime versions are listed in `requirements.txt`.

### Install from source

From the project root, the directory containing `pyproject.toml`, run the commands below. Pip builds and installs `lecai_bishop` version `1.0.0`. The Python import is `Bishop` and the command is `bishop`.

```bash
python -m pip install .
bishop predict --help
```

For an offline installation in an environment that already has the runtime dependencies and setuptools 77 or newer, use `python -m pip install --no-index --no-build-isolation --no-deps .`.

### Build a wheel for another environment

You can also build a wheel once and install it in a prepared environment. The first command writes the wheel to a directory outside the project. If you already have the wheel, skip the build step and use its local path in the install command.

```bash
python -m pip wheel --no-deps --wheel-dir ../bishop-wheels .
python -m pip install --no-index --no-deps --force-reinstall ../bishop-wheels/lecai_bishop-1.0.0-py3-none-any.whl
bishop predict --help
```

The reinstall flag replaces an earlier build with the same version number. Keep the environment active when running the examples.

## Prepare the weights

Use the file that matches your task. Bishop loads the shared network and the output decoder for the selected task. It checks that the task recorded in the file matches the requested task.

The installed package includes the CSV files in `Bishop/datasets/classification/` and `Bishop/datasets/regression/`, plus both task configurations. Supply the weights separately. Bishop reads local files and never downloads weights.

Run the examples from any working directory with the following layout. The full source archive already includes these files. If the weights are stored elsewhere, change `--model-path` to the corresponding file.

```text
weights/
  Bishop-1_cls.safetensors
  Bishop-1_reg.safetensors
```

If you have the supplied `weights.sha256` file, run `sha256sum -c weights.sha256` from the directory containing it. Each example needs only its own weight file. The installed command creates `outputs/` automatically and preserves the order of the query rows.

## Classification — predict delivery status

```bash
bishop predict --task-type classification --datasets \
  --model-path weights/Bishop-1_cls.safetensors --device 0 \
  --output-path outputs/classification.csv
```

The label is `status`. The five features are distance in kilometers, stop count, hour of day, weather and delivery service. The first two rows of the bundled classification query file are shown below.

```csv
distance_km,stops,hour,weather,service,status
9.6,5,20,clear,express,on_time
7.4,0,20,clear,express,on_time
```

The first two predictions in `outputs/classification.csv` are shown below. Each probability column names its class. The class with the highest probability appears in `prediction`.

```csv
prediction,probability_late,probability_on_time
on_time,7.2858136e-05,0.99992716
on_time,3.676903e-05,0.9999632
```

The example prints `Accuracy 1.0` on the verified setup. For the first delivery, the model assigns approximately 99.9927% probability to an on-time arrival.

## Regression — predict a fare

```bash
bishop predict --task-type regression --datasets \
  --model-path weights/Bishop-1_reg.safetensors --device 0 \
  --output-path outputs/regression.csv
```

The numeric target is `fare`. The inputs describe the distance, trip duration, passenger count, zone and time period. The first two rows of the bundled regression query file are shown below.

```csv
distance_km,duration_min,passengers,zone,period,fare
6.2,19,1,center,day,18.15
10.99,37,3,center,night,31.52
```

The file `outputs/regression.csv` contains one prediction per row in the same units as the training target.

```csv
prediction
18.14612168251019
31.72192173870328
```

The verified example prints `RMSE 0.20787064869452687`. The first predicted fare is about 18.15 against an observed 18.15. Both examples illustrate the file format. Their scores do not measure performance on real trips.

## Use your own data

1. Save UTF-8 CSVs with headers as `data/train.csv` and `data/query.csv`. A file named `test.csv` also works when `query.csv` is absent.
2. Include a target column in the training file. It defaults to the last column. Use `--target` for any other position. Use 2 to 10 distinct labels for classification or numeric values for regression.
3. Give the query file the same feature names. The program aligns them to the training order and preserves query row order. A query target is optional. When present, it is removed before inference and used only to calculate accuracy or root mean squared error.
4. Replace `--datasets` with `--data-dir data`. For example, the following command accepts a file with the five delivery features and no status labels.

```bash
bishop predict --task-type classification --data-dir data \
  --target status --model-path weights/Bishop-1_cls.safetensors \
  --device 0 --output-path outputs/my_deliveries.csv
```

## Run options

- Pick a GPU with `--device`. If omitted, the first visible GPU is used.
- Omit `--output-path` to preview five rows. Use a new filename on each run. Existing outputs are protected. Output directories are created automatically.
- Use a `.npy` filename to save raw outputs for exact comparisons. Classification gives an array of shape `(rows, classes)` in sorted label order. Regression gives an array of shape `(rows,)`.
- Append `--autobatch` to enable AutoBatch V2 for individual operations. It is off by default and independent of query splitting.
- CUDA mixed precision is on by default. Bishop inherits the current PyTorch autocast dtype at each forward pass. Use `--no-mix-precision` or `create_estimator(..., mix_precision=False)` to disable autocast.
- Each task uses 32 ensemble members from the packaged JSON configuration. Date detection and missing date estimates use training rows only. Both tasks use seed 0 and a temperature of 0.9. By default Bishop inherits the caller's TF32 settings and allows FlashAttention when the backend supports it. Use the same hardware, software, thread settings, weights and inputs for exact comparisons.
- Pass `--deterministic` or `deterministic=True` to request deterministic algorithms and disable TF32 and FlashAttention. The CLI also limits CPU threads in this mode.

### Select the SVD solver

The supplied classification recipe does not use SVD. Eleven of the 32 regression members use SVD. Bishop selects the solver automatically by default. Pass `--no-adaptive-svd` to use scikit-learn ARPACK for every SVD operation. The setting is independent of AutoBatch and CUDA mixed precision. In Python, pass the option to the estimator or change it between calls.

```python
from Bishop import create_estimator

model = create_estimator(
    "classification",
    model_path="weights/Bishop-1_cls.safetensors",
    adaptive_svd=True,
)
probabilities = model.infer(X_train, y_train, X_test, task_type="Classification")
model.adaptive_svd = False
```

Only members that already use SVD are affected. The requested rank stays unchanged. Adaptive mode uses ARPACK first when any of these conditions holds for the training matrix presented to SVD.

- More than 256 columns and rank at most 10
- Fewer than 500 rows and rank at most 15
- Fewer than 2,000 rows and rank at most 10

Other shapes start with cuML Jacobi using 15 iterations. A GPU failure triggers a retry with cuML full SVD, then ARPACK if it has not already been tried. If an initial ARPACK fit fails, Bishop tries Jacobi and then full SVD. Without a compatible cuML installation, adaptive mode warns and uses ARPACK. The ARPACK-only path skips the cuML import.

The fitted solver transforms both training and query rows. The solver can change numerical results even with the same seed. Use identical solver settings and environments for exact comparisons. To inspect solver choices, set the `Bishop.engine.basis` logger to INFO and enable an INFO handler.

### Choose the precision

Check the current dtype with `torch.get_autocast_dtype("cuda")`. To reproduce a run that used a specific dtype, use a PyTorch context around inference. For example, to reproduce a BF16 run with an existing classification estimator, use the following code.

```python
import torch

with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
    probabilities = model.infer(X_train, y_train, X_test, task_type="Classification")
```

The context restores the previous dtype on exit. Changing the dtype can change predictions even with the same seed.

## Configure the ensemble

Use `--inference-config-path path/to/recipe.json` to load your own settings. Start with a copy of `Bishop/config/classification.json` or `Bishop/config/regression.json`. Both files use version 1. The following small configuration illustrates the format. It uses two members, so its predictions differ from those of the packaged ensemble.

```json
{
  "version": 1,
  "profiles": {
    "scaled": {"scale": "power", "rank": 32}
  },
  "members": [
    {"profile": "scaled", "categories": "ordinal"},
    {"profile": "scaled", "order": "rotate", "dates": true}
  ]
}
```

- Define a transform once under `profiles`. The `scale` can be `identity`, `power`, `robust`, `kernel_uniform`, `kernel_normal`, `uniform_5`, `uniform_10`, `uniform_full`, `normal_5`, `normal_10` or `normal_full`. Use `include_categories` to transform categorical codes too, `keep_raw` to include the input columns, or `rank` to cap the number of additional SVD components. Both flags default to false. Omitting the rank skips SVD.
- Each entry in `members` selects a profile. The default category encoding is `permuted`. Other choices are `ordinal`, `frequent`, `indicators`, `numeric` and `none`. Column `order` defaults to `fixed` and can also be `rotate` or `shuffle`.
- Set `dates` or `signature` to true to enable date processing or a row fingerprint. Set `products` to a positive integer to limit generated feature interactions. All three steps are disabled when omitted.
- The order of members controls seed assignment and aggregation. Keep the original order to reproduce the packaged predictions. Previously exported configurations with fully expanded pipelines are also accepted.
