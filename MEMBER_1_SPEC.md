# Member 1 implementation specification

## Scope and status

The ML engine will predict the original `high_risk` label from seven gear inputs and return the probability of class 1. Class 0 means **Safer** and class 1 means **High Risk**. Member 3 will display the ML result alongside Member 2’s physics assessment.

Display this notice with the prediction in Streamlit and include it in the report. **For educational assessment only. Certified engineering safety decisions require a qualified engineering assessment.**

Environment preparation, [training-set EDA](MEMBER_1_EDA.md), model comparison, threshold selection, holdout evaluation, and verified export are complete. The frozen model is Random Forest with 100 trees, seed 42, all seven raw inputs plus log stress ratio, and a threshold of 0.30 inclusive. Use the [Member 1 README](MEMBER_1_README.md) for setup and dashboard integration. The separate two-page competition report is pending.

## Data and features

Use the supplied 480 training rows and 120 held-out test rows in `data/raw`. This is the approved 80/20 split. Preserve the original values and labels, including the cases where the physics rule disagrees with the label. Use the training workbook for all model development.

Compare exactly two feature sets.

| Feature set | Inputs |
| --- | --- |
| Raw | `module_mm`, `teeth`, `face_width_mm`, `torque_Nm`, `rpm`, `tensile_strength_MPa`, `operating_temp_C` |
| Raw + log stress ratio | The same seven inputs plus `log_stress_ratio`, the natural log of effective bending stress divided by allowable stress |

Calculate the ratio using the competition brief and the unit conversion checked in EDA. Convert torque from N·m to N·mm for the formula. Use the same feature function for training and prediction. The ratio is derived from the seven inputs and closely reflects the labelling rule described in the brief. Comparing the two feature sets will show how much it helps. Keep the physics class and label-disagreement flags outside the ML features.

Validate the expected columns, numeric and finite input values, and binary labels when loading the workbooks. At prediction time, validate the seven named inputs in workbook units. Require positive module, face width, tensile strength, a positive integer tooth count with a positive Lewis factor, nonnegative speed, and a temperature at or above absolute zero. Require positive torque magnitude for both ML configurations to give the dashboard one input contract and keep the log defined. Zero torque is physically possible and outside this ML interface’s supported training domain. The training data needs no imputation, clipping, or resampling.

## Model comparison and final evaluation

1. **Run four baseline configurations.** Compare Logistic Regression and Random Forest on both feature sets. Use `StandardScaler` followed by `LogisticRegression(max_iter=1000, random_state=42)` in a scikit-learn pipeline. Use `RandomForestClassifier(n_estimators=100, random_state=42)` directly on the features. Start with the other defaults, including no class weighting. Skip grid search. If a specific issue justifies a small parameter change, record the reason and assess it on the same training folds.
2. **Use identical stratified five-fold cross-validation.** Set `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` and use the same splits for all four comparisons. Scaling is fitted inside each training fold. Report the fold accuracies and mean accuracy at the default cutoff. Choose the configuration with the highest mean accuracy. If tied, prefer the raw features, then Logistic Regression.
3. **Choose one threshold on the training set.** Use `cross_val_predict` with `method="predict_proba"` for the chosen configuration to obtain out-of-fold High Risk probabilities. Each probability comes from a model fitted without that row. Report recall, precision, missed High Risk cases (false negatives), and false alarms (false positives) at **0.50, 0.40, 0.30, and 0.20**. Tally a case as High Risk when its class-1 probability equals or exceeds the cutoff. Choose the cutoff with the fewest missed High Risk cases, then the fewest false alarms, then the highest cutoff if the outcomes are tied. Explain the trade-off with the actual counts.
4. **Evaluate the locked configuration.** Fit it on all 480 training rows, save the model and selected cutoff, and evaluate the official test set once the choices are fixed. Report test accuracy, High Risk precision, recall and F1, and a confusion matrix with rows for actual classes and columns for predicted classes. Keep the held-out set out of feature selection, model selection, tuning, scaling, and threshold selection.

## Explainability and competition deliverables

- For Logistic Regression, show the magnitude and sign of the coefficients after standardisation. For Random Forest, show its built-in feature importance ranking. Explain that correlated features can share importance and that these rankings do not establish causation.
- Give one physical explanation each for torque and module. Higher torque increases tooth load. A larger module increases pitch diameter and reduces bending stress with the other inputs fixed.
- Use Gear A to verify the units and formula against the brief’s Safety Index of about 4.94. For Gear B, show the hand calculation and compare its physics class with the selected model’s class and High Risk probability. The brief gives 2.5 mm module, 24 teeth, 20 mm face width, 150 N·m, 2000 rpm, 500 MPa tensile strength, and 90 °C.
- Use training out-of-fold predictions at the selected threshold to find one example where ML and physics disagree. Show the original label, formula result, and model result. Discuss what each agrees with and leave the cause open if the evidence cannot distinguish a model error from an unusual label.
- Submit the ML code and a **two-page report** covering the model comparison, test metrics, threshold table, feature importance, Gear B, and the disagreement example.

## Minimal file structure and dashboard interface

| Path | Role | Status |
| --- | --- | --- |
| `scripts/eda.py`, `MEMBER_1_EDA.md`, `reports/eda/` | Reproducible EDA, report, tables, and figures | Complete |
| `gear_ml.py` | Shared input validation and feature calculation, plus model loading and prediction | Complete |
| `scripts/train_ml.py` | Workbook loading, four comparisons, threshold table, final evaluation, and artifact saving | Complete |
| `tests/test_gear_ml.py` | Small automated checks using Python’s built-in `unittest` | Complete |
| `models/member_1.joblib` | Fitted Random Forest, ordered features, and cutoff | Verified |

Use a plain module with simple functions, meaningful names, and short comments on unit conversion, fold boundaries, and threshold decisions. Keep the modelling logic in the two existing Python modules.

Member 3 will call `load_model(path)` once and pass the loaded bundle to `predict_risk(inputs, model_bundle)`. Pass the seven raw values as a dictionary. The function returns the integer class, class label, class-1 probability, and cutoff used. Read the class-1 probability using the fitted estimator’s class order and derive the returned class using the saved cutoff.

Cover the expected feature order and log calculation using Gear A, missing or invalid inputs, class-1 probability extraction, cutoff equality, and the return fields with small tests. Use a stub for the prediction contract so the unit tests can run independently of the workbooks and the trained model artifact.
