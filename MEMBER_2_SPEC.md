# Member 2: Physics Engine Specification

## Status and scope

This document records the equations supplied for the Gear Safety Classifier and checked against the competition brief and the provided `train.xlsx` and `test.xlsx` files. The approved educational physics engine is implemented in `physics/`; its integration contract is documented in `MEMBER_2_README.md`.

The planned engine is an educational prototype implementing the specified simplified bending-stress check. It must not be described as a certified real-world gear safety assessment, design approval, or substitute for a qualified engineering review.

## Dataset verification

The two workbooks each contain a single sheet named `Sheet1` and the following columns:

| Dataset column | Meaning / physics input | Unit | Data type |
| --- | --- | --- | --- |
| `module_mm` | module, m | mm | float |
| `teeth` | tooth count, z | count | integer |
| `face_width_mm` | face width, b | mm | float |
| `torque_Nm` | torque, T | N·m | float |
| `rpm` | rotational speed | rpm | integer |
| `tensile_strength_MPa` | tensile strength, Sut | MPa | float |
| `operating_temp_C` | temperature, Temp | °C | float |
| `high_risk` | target class | 0/1 | integer |

`train.xlsx` has 480 rows; `test.xlsx` has 120 rows. Both have 8 columns, no missing cells in these columns, and target labels `0` and `1`. The label counts are train: 262 class 0 and 218 class 1; test: 66 class 0 and 54 class 1. The column mapping agrees with the seven inputs and target named in the request and brief. Dataset values are positive and within these observed ranges: module 1.52–5.00 mm; teeth 18–64; face width 10.0–40.0 mm; torque 10.1–249.7 N·m; RPM 503–3000; tensile strength 350.5–899.7 MPa; temperature 25.1–119.9 °C. These are observed data ranges, not asserted universal engineering limits.

## Verified model and units

Implement exactly the following specified calculations, in this order:

1. Pitch diameter: `d = m * z` (mm).
2. Tangential force: `Wt = 2 * T * 1000 / d` (N), converting torque from N·m to N·mm.
3. Lewis form factor: `Y = 0.154 - 0.912 / z` (dimensionless).
4. Nominal bending stress: `sigma_b = Wt / (b * m * Y)` (N/mm² = MPa).
5. Allowable stress: `sigma_allow = Sut / 2.5` (MPa).
6. Speed factor: `fs = 1 + 0.00005 * (RPM - 500)` (dimensionless).
7. Temperature factor: `ft = 1 + 0.0015 * max(Temp - 40, 0)` (dimensionless).
8. Effective stress: `sigma_eff = sigma_b * fs * ft` (MPa).
9. Safety index: `SI = sigma_allow / sigma_eff` (dimensionless).

Classification is fixed: `SI >= 1` gives class `0` (Safer); `SI < 1` gives class `1` (High Risk). This class is the physics assessment and must remain distinguishable in the interface from any separate ML prediction/probability.

## Assumptions from the brief

- Spur gear with a 20-degree full-depth tooth profile.
- Allowable stress uses the supplied assumed safety factor 2.5.
- Speed and temperature factors are simplified correction factors, not design-code factors.
- The check considers only the simplified tooth bending stress described above.
- Wear, pitting, detailed dynamic loads, and full AGMA/ISO corrections are excluded.
- Torque is entered in N·m and converted to N·mm in the force calculation.

No additional engineering model or correction is authorized by this specification.

## Discrepancies, gaps, domains, and limitations

- The brief's extracted formula table has damaged/misread symbols around the bending-stress numerator and effective-stress denominator. Its accompanying prose and the explicit equations supplied by the user resolve these as `sigma_b = Wt / (b*m*Y)`, `sigma_eff = sigma_b*fs*ft`, and `SI = sigma_allow/sigma_eff`. Gear A in the brief is also consistent with these equations (SI approximately 4.94).
- Column names use descriptive English identifiers rather than the symbols m, z, b, T, RPM, Sut, and Temp; the mapping above is direct and unambiguous. Units in the names or brief match the requested units.
- The workbook labels are not perfectly identical to the specified formula's classes. Recomputing the supplied equations over the datasets yields 26 label disagreements among 480 training rows and 7 among 120 test rows. The provided brief says labels are based on this simple check, but does not explain these disagreements. Do not silently relabel data or alter equations; retain this as a dataset/label consistency issue for the team to investigate.
- Domain guards are required before calculation. `m`, `z`, and `b` must be positive; `Y` must be positive (formula implies `z > 0.912/0.154`, so positive integer tooth counts of at least 6 satisfy it); `d` must be positive; torque and tensile strength must be positive; RPM must be finite and nonnegative; temperature must be finite. Inputs and intermediate results must be numeric and finite. Reject invalid values with understandable validation errors rather than returning misleading assessments.
- RPM below 500 makes `fs < 1`. Given the separate requirement `RPM >= 0`, the minimum factor is 0.975, so this factor stays positive throughout the permitted RPM domain. The implementation also checks that `fs > 0` as a defensive domain guard; it does not change the formula or clamp RPM.
- No material-specific limits, gear geometry bounds beyond formula-domain needs, uncertainty model, or engineering-code validity range is supplied. The dataset's observed ranges must not be presented as certified allowable input ranges.
- `sigma_eff` must be positive and finite to define SI. The given positive input constraints and positive factors ensure this when `fs > 0` and `Y > 0`.

## Dataset label discrepancy investigation

The following verification was performed using `train.xlsx` and `test.xlsx` without changing either file. Every calculation used the nine equations above, including the parentheses in `max(Temp - 40, 0)`, torque conversion by 1000, the `>= 1` Safer boundary, and the exact column mapping in the dataset table. The competition PDF's extracted equation table has damaged glyphs, but the surrounding text says torque is converted from N·m to N·mm, effective stress is bending stress multiplied by both factors, and safety index is allowable divided by effective stress. Gear A independently agrees with those interpretations.

### Gear A worked-example check

For m=4 mm, z=36, b=30 mm, T=60 N·m, RPM=1200, Sut=700 MPa, Temp=50 °C:

| Quantity | Recalculated value |
| --- | ---: |
| d | 144 mm |
| Wt | 833.3333 N |
| Y | 0.1286667 |
| sigma_b | 53.9724 MPa |
| fs | 1.035 |
| ft | 1.015 |
| sigma_eff | 56.6993 MPa |
| sigma_allow | 280 MPa |
| SI | 4.93833 |

This rounds to the PDF's SI 4.94 and class Safer (0). Thus the example verifies the specified formula interpretation and units.

### Mismatched rows

Row numbers below are zero-based pandas row indices (Excel row number is index + 2 because row 1 is the header). `Physics` uses 0=Safer, 1=High Risk; `dataset` is the original `high_risk` value. SI is rounded to six decimals here; calculation used full precision.

| File | Index | SI | Physics | Dataset |
| --- | ---: | ---: | ---| ---: |
| train.xlsx | 1 | 0.270409 | 1 High Risk | 0 |
| train.xlsx | 4 | 1.027065 | 0 Safer | 1 |
| train.xlsx | 23 | 0.919419 | 1 High Risk | 0 |
| train.xlsx | 51 | 3.584945 | 0 Safer | 1 |
| train.xlsx | 114 | 0.764777 | 1 High Risk | 0 |
| train.xlsx | 129 | 0.994158 | 1 High Risk | 0 |
| train.xlsx | 136 | 1.008433 | 0 Safer | 1 |
| train.xlsx | 137 | 1.227848 | 0 Safer | 1 |
| train.xlsx | 176 | 0.985887 | 1 High Risk | 0 |
| train.xlsx | 177 | 0.172758 | 1 High Risk | 0 |
| train.xlsx | 184 | 0.974336 | 1 High Risk | 0 |
| train.xlsx | 188 | 0.928781 | 1 High Risk | 0 |
| train.xlsx | 191 | 0.969628 | 1 High Risk | 0 |
| train.xlsx | 224 | 0.644240 | 1 High Risk | 0 |
| train.xlsx | 260 | 0.267352 | 1 High Risk | 0 |
| train.xlsx | 297 | 0.421255 | 1 High Risk | 0 |
| train.xlsx | 302 | 3.511868 | 0 Safer | 1 |
| train.xlsx | 337 | 0.944298 | 1 High Risk | 0 |
| train.xlsx | 348 | 0.155707 | 1 High Risk | 0 |
| train.xlsx | 370 | 0.497172 | 1 High Risk | 0 |
| train.xlsx | 373 | 1.192187 | 0 Safer | 1 |
| train.xlsx | 421 | 3.982987 | 0 Safer | 1 |
| train.xlsx | 431 | 1.007302 | 0 Safer | 1 |
| train.xlsx | 446 | 0.593727 | 1 High Risk | 0 |
| train.xlsx | 455 | 0.937830 | 1 High Risk | 0 |
| train.xlsx | 470 | 0.824043 | 1 High Risk | 0 |
| test.xlsx | 9 | 11.239131 | 0 Safer | 1 |
| test.xlsx | 54 | 0.990661 | 1 High Risk | 0 |
| test.xlsx | 62 | 0.426144 | 1 High Risk | 0 |
| test.xlsx | 66 | 0.315536 | 1 High Risk | 0 |
| test.xlsx | 69 | 3.028106 | 0 Safer | 1 |
| test.xlsx | 95 | 0.937332 | 1 High Risk | 0 |
| test.xlsx | 101 | 1.012325 | 0 Safer | 1 |

Training disagreements: 18 are physics High Risk / dataset Safer, and 8 are physics Safer / dataset High Risk. Test disagreements: 4 are physics High Risk / dataset Safer, and 3 are physics Safer / dataset High Risk. Combined: 22 and 11 respectively.

Boundary concentration, measured by absolute distance from SI=1: in training, 7/26 mismatches are within 0.05, 11/26 within 0.10, and 13/26 within 0.20. In testing, 2/7 are within 0.05, 3/7 within 0.10, and 3/7 within 0.20. Therefore some disagreements are near the boundary, but the set is distributed more widely: examples include SI 0.155707 and 3.982987 in training and 0.315536 and 11.239131 in testing. It is not accurate to describe all disagreements as rounding or borderline cases.

### Findings versus hypotheses

**Verified:** the workbook columns and units map to the seven named physics inputs; no values are missing; all labels are binary; Gear A recalculates to SI 4.93833 and Safer; direct application of the specified equations disagrees with 26 training and 7 test labels, in the directions counted above. The test data was only evaluated against the fixed equations; it was not used to tune them.

**Possible explanations, not verified:** some labels may have been generated with a different formula, parameter value, factor convention, or intermediate rounding; labels may have been altered or corrupted during dataset preparation; alternatively, the PDF text extraction may obscure a distinction that is visible in the source PDF. Broad disagreements are consistent with more than a tiny rounding effect, but this analysis cannot identify the cause. Do not change this model or relabel examples absent authoritative clarification from the dataset/problem authors.

## Planned input/output interface

The eventual physics function should accept the seven named inputs (`module_mm`, `teeth`, `face_width_mm`, `torque_Nm`, `rpm`, `tensile_strength_MPa`, `operating_temp_C`) as explicit named values (or one clearly documented record) and return a structured result containing:

- calculated `pitch_diameter_mm`, `tangential_force_N`, `lewis_form_factor`, `bending_stress_MPa`, `allowable_stress_MPa`, `speed_factor`, `temperature_factor`, `effective_stress_MPa`, and `safety_index`;
- physics class integer (`0` or `1`) and readable label (`Safer` or `High Risk`);
- validation errors for invalid inputs, with no partial safety classification.

Member 3 can display the calculations and physics assessment separately from Member 1's ML class and probability. Names should make units clear and all explanations should identify the output as a simplified educational calculation.

## Validation requirements

- Require all seven inputs; reject missing, non-numeric, NaN, and infinite values.
- Require positive `module_mm`, `teeth`, `face_width_mm`, `torque_Nm`, and `tensile_strength_MPa`; require `rpm >= 0` and `speed_factor > 0`.
- Require positive pitch diameter, Lewis form factor, effective stress, and finite intermediate/results.
- Compute the target boundary exactly as specified: equality at SI 1.0 is class 0.
- Validate by checking the brief's Gear A example: m=4.0 mm, z=36, b=30 mm, T=60 N·m, RPM=1200, Sut=700 MPa, Temp=50 °C; SI should be approximately 4.94 and class Safer.
- Preserve the dataset label disagreements for investigation; do not add a correction or override the specified rule.

## Implementation record

The approved Member 2 package is implemented in `physics/`, with formula functions, validation, single-gear calculation, and record/DataFrame batch helpers. `tests/test_physics.py` covers equations, Gear A, classification boundary, invalid values, and batch error behavior. `MEMBER_2_README.md` documents the Member 3 interface. The tests pass in the repository's `.venv`.

The implementation remains an educational simplified check and must not be presented as certification of real-world gear safety.
