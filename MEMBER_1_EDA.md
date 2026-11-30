# Member 1 exploratory data analysis

## Scope and reproduction

The supplied `train.xlsx` is the official training set. All distributions, plots, correlations, and feature experiments below use its 480 rows and original `high_risk` labels. The 120-row `test.xlsx` is the final holdout and was checked for schema, validity, and duplicate inputs only. No ML models were fitted and no rows, values, or labels were changed.

The byte-for-byte copies live in `data/raw/train.xlsx`, `data/raw/test.xlsx`, and `data/reference/Gear_Safety_Classifier.pdf`. Git ignores the local competition files, the Python environment, and caches. The EDA was run with Python 3.14.7 and `openpyxl==3.1.5`. Use the [Member 1 setup instructions](MEMBER_1_README.md) for macOS and Windows.

Run from the repository root with the existing environment.

```bash
MPL_IGNORE_SYSTEM_FONTS=1 MPLCONFIGDIR="$PWD/.matplotlib-cache" .venv/bin/python scripts/eda.py
```

The Matplotlib settings use the bundled fonts and store the font cache locally. The script defaults to `data/raw` and `reports/eda`. Use `--data-dir` and `--output-dir` to change those paths. The checks and plots are deterministic. Use `random_state=42` for shuffled folds and other stochastic steps during model development.

## Schema and integrity

These are the exact column names and pandas dtypes. Ranges, means, sample standard deviations, and skewness are training-only. Values displayed here are rounded.

| Column | Unit | dtype | Min | Max | Mean | Std. dev. | Skewness |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `module_mm` | mm | float64 | 1.52 | 5.00 | 3.237 | 0.999 | −0.019 |
| `teeth` | count | int64 | 18 | 64 | 41.483 | 13.860 | −0.029 |
| `face_width_mm` | mm | float64 | 10.0 | 40.0 | 25.294 | 8.721 | +0.026 |
| `torque_Nm` | N·m | float64 | 10.1 | 249.7 | 130.643 | 68.982 | +0.031 |
| `rpm` | rev/min | int64 | 503 | 3000 | 1726.585 | 727.748 | +0.079 |
| `tensile_strength_MPa` | MPa | float64 | 352.1 | 899.7 | 633.117 | 157.208 | −0.076 |
| `operating_temp_C` | °C | float64 | 25.1 | 119.9 | 72.669 | 27.900 | −0.059 |
| `high_risk` | class | int64 | 0 | 1 | — | — | — |

- Both XLSX archives passed the integrity check and loaded from `Sheet1`. They have the expected row counts, matching column names and dtypes, and zero missing cells, infinite values, or invalid labels.
- There are zero exact duplicate rows, zero repeated seven-input designs within either workbook, and zero exact seven-input designs shared across workbooks. The checks found no repeated designs with conflicting labels. The available columns establish exact matches only. The workbooks carry no design family or batch ID to check grouping across splits.
- The domain checks found zero invalid inputs. The checks require positive module, face width, and tensile strength, a whole positive tooth count with a positive Lewis factor, nonnegative torque magnitude and speed, and temperature at or above absolute zero. These checks cover basic validity for the brief’s spur-gear approximation.
- Training contains **262 Safer designs (54.58%)** and **218 High Risk designs (45.42%)**. This is a mild imbalance. Each class has enough examples for stratified five-fold cross-validation.

## Training distributions and label relationships

The histograms show broad coverage across each observed input range. Raw skewness is small for all seven features, with absolute values below 0.08. This describes approximate symmetry and does not establish normality. The univariate IQR rule flags values below Q1 − 1.5 × IQR or above Q3 + 1.5 × IQR, where IQR = Q3 − Q1. There are **zero flagged values** across all seven raw training inputs using whole-training quartiles. The class box plots use separate quartiles per class. The IQR check covers individual inputs and cannot rule out unusual combinations of otherwise ordinary values.

| Input | Safer median | High Risk median | Pearson with label | Spearman with label |
| --- | ---: | ---: | ---: | ---: |
| `module_mm` | 3.820 | 2.505 | −0.465 | −0.464 |
| `teeth` | 47.0 | 34.0 | −0.319 | −0.319 |
| `face_width_mm` | 27.00 | 22.15 | −0.187 | −0.188 |
| `torque_Nm` | 90.55 | 174.25 | +0.418 | +0.419 |
| `rpm` | 1657.5 | 1707.0 | −0.034 | −0.032 |
| `tensile_strength_MPa` | 676.05 | 592.90 | −0.181 | −0.182 |
| `operating_temp_C` | 75.85 | 71.70 | −0.020 | −0.021 |

Module and torque show the strongest individual associations. Greater torque raises the tangential tooth load in the brief’s formula. A larger module increases pitch diameter and the section term in the bending calculation, lowering stress when other inputs are held fixed. Teeth, width, and material strength have weaker negative associations with High Risk. Speed and temperature have weak marginal associations. They can still affect effective stress when combined with other inputs, so keep both in the raw-input baseline.

Pearson measures linear association. Spearman measures association between ranks. Among the seven raw inputs, the largest absolute pairwise correlation is about 0.10 by either method, between teeth and temperature. Low pairwise correlation leaves room for interactions among the inputs.

## Log and physics feature investigation

The raw features are already close to symmetric. Logging them made every raw feature more skewed in absolute terms, especially torque (skewness +0.031 raw and −1.059 after logging). Spearman associations were unchanged because natural log preserves rank for positive inputs, and the change in Pearson correlation was at most 0.019 for any raw feature. There is little reason to log all inputs by default. A targeted log representation can still help a linear model express the brief’s products and quotients as sums and differences. The raw Celsius log was included as a diagnostic. The brief’s temperature factor is a better motivated feature because it uses the specified 40 °C reference point.

The EDA script calculated pitch diameter, Lewis factor, tangential load, bending stress, speed and temperature factors, effective and allowable stress, and their ratio using only the seven training inputs. The stress ratio is effective stress divided by allowable stress and is the reciprocal of the competition Safety Index on these loaded designs. The calculation converts torque from N·m to N·mm and uses the brief’s positive speed and temperature multipliers. High Risk from the formula corresponds to a stress ratio greater than 1.

| Candidate | Pearson with label | Spearman with label |
| --- | ---: | ---: |
| Pitch diameter | −0.518 | −0.538 |
| Tangential tooth load | +0.591 | +0.681 |
| Effective bending stress | +0.505 | +0.764 |
| Stress ratio | +0.500 | +0.807 |
| Log stress ratio | +0.743 | +0.807 |

Taking the log of the stress ratio moved its skewness from +4.629 to −0.149 and kept its rank association. The raw ratio’s class medians were 0.438 for Safer and 2.020 for High Risk. These training associations make log stress ratio the first engineered feature worth testing. Predictive benefit remains unverified until cross-validation.

The deterministic formula agrees with **454/480 labels (94.58%)**. It called eight labelled High Risk gears Safer and flagged 18 labelled Safer gears as High Risk. The ratios for the 26 disagreements range from 0.2511 to 6.4223, so some disagreements are well away from the formula’s cutoff. This count matches the training count previously reported by Member 2. The comparison here used an independent implementation of the brief, so agreement on the count does not establish that both implementations disagree on the same rows. The cause remains unresolved. The held-out workbook was excluded from formula analysis.

## Leakage checks and modelling recommendations

- Use an explicit feature list so `high_risk` enters only as the training target. The source columns show no obvious label-like extra field. Avoid using label-derived features such as a disagreement flag or signed label error.
- The stress ratio is available at prediction time from the dashboard inputs. It is also a strong proxy for the documented labelling rule. Compare raw inputs with and without it to show how much the ML result depends on the formula. Keep the formula’s binary class as a separate physics assessment, and avoid feeding several equivalent versions of the same ratio to one model.
- Begin with all seven raw inputs in their original units. There is no evidence from this EDA that the supplied training rows need imputation, outlier clipping, or class balancing. For scale-sensitive models, fit scaling inside each training fold. A tree baseline can use the original scales.
- Compare raw inputs, raw inputs plus log stress ratio, and optionally a smaller group of distinct physics features such as pitch diameter and tangential load on the same shuffled, stratified five folds using seed 42. Define how zero torque and invalid inputs will be handled before adopting any log feature in the prediction interface. All training ratios are positive.
- Tune the model and threshold using training data only. The brief prioritises missed High Risk gears and gives no numerical cost or minimum recall, so justify the threshold with missed cases and false alarms from training validation. Keep the official test set for the final evaluation after these decisions are fixed.

## Generated outputs

| Output | Contents |
| --- | --- |
| [EDA script](scripts/eda.py) | Regenerates all checks, tables, and plots |
| [Dataset integrity](reports/eda/dataset_integrity.json) | Schema, types, validity, duplicates, and exact split overlaps |
| [Feature summary](reports/eda/training_feature_summary.csv) | Training count, mean, sample standard deviation, range, quartiles, skewness, and IQR fences |
| [Class distribution](reports/eda/training_class_distribution.csv) and [features by class](reports/eda/training_features_by_class.csv) | Counts, percentages, and class-specific mean, median, and standard deviation |
| [Pearson matrix](reports/eda/training_correlations_pearson.csv) and [Spearman matrix](reports/eda/training_correlations_spearman.csv) | Full training correlations including the original target |
| [Feature candidates](reports/eda/training_feature_candidates.csv) and [formula comparison](reports/eda/training_formula_agreement.csv) | Training-only log and physics diagnostics |
| [Class chart](reports/eda/class_distribution.png), [histograms](reports/eda/feature_histograms.png), [box plots](reports/eda/feature_boxplots_by_class.png), and [heatmaps](reports/eda/correlation_heatmaps.png) | Training-only visualisations |
