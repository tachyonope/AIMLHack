# Member 3: Streamlit Dashboard

## Responsibilities

Member 3 integrates Member 1's machine learning predictor and Member 2's physics calculator in a Streamlit application. The dashboard collects one gear design, presents both assessments separately, displays aggregate reports, and keeps the educational-use limitations visible. It does not train the model or change either engine's calculations.

## Dashboard architecture

- `app.py` is the Streamlit entry point. It reads committed aggregate report files from `reports/` using paths relative to the app file, so it can run from another working directory.
- `.streamlit/config.toml` sets the dark engineering theme. The app directs Matplotlib's cache to `.matplotlib-cache/`, which is ignored by Git.
- `gear_ml.py` and `physics/` remain independent of the dashboard. The dashboard calls their public interfaces and does not duplicate prediction or formula logic.
- `models/member_1.joblib` is loaded only when a valid design is submitted, then reused through Streamlit's resource cache.
- The dashboard reads summary CSV and JSON reports. It does not require the original Excel workbooks to make predictions or show the report sections.

## Sections

1. **Risk Assessment** — Choose Gear A, Gear B, or Custom input. Each preset fills all seven documented inputs; values remain editable. Analyse Gear runs the physics calculation first, then the ML predictor. The two results appear side by side, with an agreement or disagreement summary and expandable calculations. Changing a preset or input clears the previous result. Invalid input is shown as an error and does not produce an ML prediction.
2. **Model Performance** — Displays held-out test metrics and its confusion matrix separately from the model comparison and cutoff metrics calculated using training folds. It also shows the saved model's feature importances.
3. **Dataset Insights** — Shows training-label counts, aggregate input summaries, training correlations, and the workbook integrity summary from committed reports.
4. **Methodology** — Describes the simplified physics equations, model setup, shared input rules, dataset label disagreements, and the scope limits of both assessments.

The historical disagreement example in Member 1's README is an **out-of-fold training example**: its ML probability came from a model fitted without that training row. It is not represented as a prediction from the final deployed model. The dashboard reports aggregate disagreement counts and does not rerun that historical example through the saved model.

## Setup and launch

Use Python 3.14.7 and the exact package versions in `requirements.txt`, including scikit-learn 1.9.1, which matches the saved model. Keep the existing `.venv` local to the repository.

### Windows PowerShell

First confirm that `python --version` reports Python 3.14.7. If it does not, use the full path to the Python 3.14.7 executable in the first command.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

### macOS

Confirm that `python3.14 --version` reports Python 3.14.7.

```bash
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Streamlit prints a local URL to open in a browser. No dataset files need to be downloaded for dashboard inference or report viewing.

## Testing

Run all engine and dashboard integration tests from the repository root:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

On macOS:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

The dashboard tests cover the two exact presets, manual editing, result clearing after edits, invalid input rejection, expected Gear A and Gear B outputs, and rendering of all four sections. The tests use Streamlit's built-in testing API and the project's existing dependencies.

## Known limitations

- The physics calculator is a simplified spur-gear bending check. It excludes wear, pitting, detailed dynamic loads, and full AGMA/ISO corrections; it is not engineering certification or design approval.
- ML probabilities estimate the competition dataset's High Risk label. They are not certified engineering failure probabilities.
- The project specifications record disagreements between the supplied labels and the fixed physics rule: 26 of 480 training rows and 7 of 120 held-out test rows. Their cause is unknown; the dashboard does not change labels or formulas.
- Aggregate report pages rely on the committed CSV and JSON report files. If a report is missing or unreadable, that section shows an availability message. Predictions still use the saved model artifact and the entered inputs.
- Use the model-compatible Python and scikit-learn versions listed above. A missing or incompatible model artifact prevents ML results; the dashboard reports the loading error and does not present a partial assessment.
- Dashboard layout is responsive, but detailed visual review has been performed at desktop width; narrow screens may wrap tables and charts vertically.

All assessments are for educational use. Certified gear-safety decisions require a qualified engineering assessment.
