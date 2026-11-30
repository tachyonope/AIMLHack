# Member 1 prediction interface

**For educational assessment only.** The model estimates the competition dataset’s High Risk label. It is not a certified engineering safety system, and its probabilities are not certified engineering failure probabilities.

## Quick start

From the repository root, use Python 3.14 with the versions in [requirements.txt](requirements.txt). The saved bundle was built and tested with Python 3.14.7 and scikit-learn 1.9.1. Use the same scikit-learn version on the dashboard. The loader gives a version error if scikit-learn reports a mismatch. Inference works with the saved bundle and has no workbook or report dependency.

On macOS:

```bash
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

On Windows in PowerShell:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

With the environment ready, try Gear B:

```python
from gear_ml import load_model, predict_risk

model_bundle = load_model()
result = predict_risk(
    model_bundle=model_bundle,
    module_mm=2.5,
    teeth=24,
    face_width_mm=20.0,
    torque_Nm=150.0,
    rpm=2000,
    tensile_strength_MPa=500.0,
    operating_temp_C=90.0,
)
print(result)
```

For Gear B this returns:

```python
{
    "predicted_class": 1,
    "class_label": "High Risk",
    "high_risk_probability": 0.96,
    "threshold": 0.30,
}
```

## Function signatures and data

```python
load_model(path=DEFAULT_MODEL_PATH)
predict_risk(inputs=None, model_bundle=None, **gear_inputs)
```

- `load_model()` loads [models/member_1.joblib](models/member_1.joblib). Supply a string or `Path` to use a different location. Load only a trusted joblib file supplied by the project.
- `predict_risk()` accepts the seven named values shown above. If your form already collects those values into a dictionary, call `predict_risk(inputs, model_bundle)`. Pass either the dictionary or the individual values.
- The function validates the inputs, arranges them in model order, and calculates log stress ratio internally. It raises `ValueError` for missing, extra, or invalid inputs.

| Input name | Meaning | Unit |
| --- | --- | --- |
| `module_mm` | Gear module | mm |
| `teeth` | Number of teeth | Whole count |
| `face_width_mm` | Face width | mm |
| `torque_Nm` | Torque magnitude | N·m |
| `rpm` | Rotational speed | rev/min |
| `tensile_strength_MPa` | Ultimate tensile strength | MPa |
| `operating_temp_C` | Operating temperature | °C |

Use finite numeric values. Module, face width, torque magnitude, and tensile strength must be positive. The tooth count must be a whole number that gives a positive Lewis factor (at least 6). Speed must be nonnegative and temperature must be at or above −273.15 °C. Positive torque keeps the derived logarithm defined.

| Output field | Type | Meaning |
| --- | --- | --- |
| `predicted_class` | `int` | 0 for Safer, 1 for High Risk |
| `class_label` | `str` | Display label |
| `high_risk_probability` | `float` | Estimated probability of class 1, from 0 to 1 |
| `threshold` | `float` | The stored cutoff, 0.30 for this model |

A class-1 probability **greater than or equal to 0.30** returns High Risk.

## Handoff for Member 3

1. Keep [gear_ml.py](gear_ml.py) and `models/member_1.joblib` in their current relative locations. Load the bundle once and reuse it for each prediction.
2. Pass the seven form values in the units above. Display a validation error if `predict_risk()` raises `ValueError`.
3. Pass the same seven values to Member 2’s `calculate_physics(**inputs)`. Both interfaces use the same names and units. Apply the ML minimum temperature of −273.15 °C to the shared inputs. Member 2 accepts any finite Celsius temperature.
4. Show the returned ML class, estimated High Risk probability, and cutoff alongside the separate physics assessment. The dashboard can format the probability as a percentage and display `EDUCATIONAL_NOTICE` from `gear_ml.py`.
5. Use the returned class for the display. The shared feature function and saved threshold already implement the final evaluation’s prediction rule.

The artifact includes the fitted Random Forest, all estimator parameters, the ordered feature names, the cutoff, class labels, software versions, and the SHA-256 of the original training workbook. It contains the verified refit on all 480 original training rows using 100 trees and `random_state=42`. After reloading, the single-design interface matched all 120 recorded holdout classes and probabilities exactly. The [held-out metrics](reports/final_evaluation/test_metrics.csv) are separate from the [training-fold results](reports/threshold_comparison/threshold_comparison.csv).

## Tests and reproduction

The automated tests can run without the competition files. To regenerate the reports and model from a fresh checkout, place the unchanged workbooks at `data/raw/train.xlsx` and `data/raw/test.xlsx`. Run the phases below in order. The default training command repeats the original model comparison. The final evaluation and export both use the frozen configuration. Export checks against the local `reports/final_evaluation/test_predictions.csv`, which the final evaluation writes.

```bash
export MPL_IGNORE_SYSTEM_FONTS=1 MPLCONFIGDIR="$PWD/.matplotlib-cache"
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m scripts.eda
.venv/bin/python -m scripts.train_ml
.venv/bin/python -m scripts.train_ml --thresholds
.venv/bin/python -m scripts.train_ml --final-evaluation
.venv/bin/python -m scripts.train_ml --export
```

On Windows, run the same module commands with `.\.venv\Scripts\python.exe` in place of `.venv/bin/python`. The Bash `export` line is optional for running the scripts. In PowerShell, set `$env:MPL_IGNORE_SYSTEM_FONTS = '1'` and `$env:MPLCONFIGDIR = '.matplotlib-cache'` to use the same plot settings.

Keep the workbooks, competition PDF, virtual environments, caches, `reports/final_evaluation/test_predictions.csv`, and `reports/threshold_comparison/out_of_fold_probabilities.csv` local. The two row-level reports contain original labels in worksheet order. Commit the aggregate reports and plots alongside the source, documentation, requirements, tests, and verified model.

## Competition checks

### Gear A and Gear B hand calculations

Use the competition brief’s spur-gear equations. Convert torque from N·m to N·mm first. The Safety Index is allowable stress divided by effective bending stress. The physics rule gives Safer for a Safety Index of at least 1. The model uses the natural log of the reciprocal as its extra feature.

| Calculation | Gear A | Gear B |
| --- | ---: | ---: |
| Pitch diameter `module × teeth` | 4.0 × 36 = 144 mm | 2.5 × 24 = 60 mm |
| Tooth load `2 × torque_Nmm / diameter` | 2 × 60,000 / 144 = 833.33 N | 2 × 150,000 / 60 = 5,000.00 N |
| Lewis factor `0.154 − 0.912 / teeth` | 0.128667 | 0.116000 |
| Bending stress `tooth load / (width × module × Lewis factor)` | 53.97 MPa | 862.07 MPa |
| Speed factor `1 + 0.00005 × (rpm − 500)` | 1.035 | 1.075 |
| Temperature factor `1 + 0.0015 × max(temp − 40, 0)` | 1.015 | 1.075 |
| Effective stress `bending stress × speed factor × temperature factor` | 56.70 MPa | 996.23 MPa |
| Allowable stress `tensile strength / 2.5` | 700 / 2.5 = 280 MPa | 500 / 2.5 = 200 MPa |
| Safety Index `allowable / effective` | **4.9383** | **0.2008** |
| Physics classification | Safer | High Risk |
| Reloaded ML classification (estimated High Risk probability) | Safer (1%) | High Risk (96%) |

Gear A reproduces the brief’s check value of about 4.94. The physics and ML classifications agree for both cases.

### Training example where ML and physics disagree

Excel row **6** of `train.xlsx` has module 4.62 mm, 64 teeth, face width 17.3 mm, torque 188.7 N·m, speed 2,851 rev/min, tensile strength 364.3 MPa, and temperature 114 °C.

| Source | Result |
| --- | --- |
| Original label | **High Risk** (1) |
| Competition physics formula | **Safer** (Safety Index 1.0271) |
| ML out-of-fold prediction at 0.30 | **High Risk** (48% estimated probability, validation fold 4) |

The out-of-fold estimate came from a model fitted without this row. It agrees with the original label, while the physics index is slightly above its cutoff. The cause of the disagreement remains unverified. The original workbook labels were preserved. The row and fold can be checked in the local `reports/threshold_comparison/out_of_fold_probabilities.csv`.
