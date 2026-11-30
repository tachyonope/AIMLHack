# Gear Safety Classifier — A Hybrid Physics-Based and Machine Learning Gear Risk Assessment System

## Member 2 physics engine

This package implements the approved equations in `MEMBER_2_SPEC.md`. It is an educational calculation and is not a certified real-world gear safety assessment, design approval, or substitute for engineering review.

## One gear: interface for Member 3

```python
from physics import calculate_physics

result = calculate_physics(
    module_mm=4.0,
    teeth=36,
    face_width_mm=30.0,
    torque_Nm=60.0,
    rpm=1200,
    tensile_strength_MPa=700.0,
    operating_temp_C=50.0,
)

print(result.safety_index)    # approximately 4.93833
print(result.physics_class)   # 0 = Safer; 1 = High Risk
print(result.class_label)     # "Safer"
dashboard_record = result.to_dict()  # plain dictionary with all values
```

The exact function signature is:

```python
calculate_physics(
    module_mm: float,
    teeth: int,
    face_width_mm: float,
    torque_Nm: float,
    rpm: float,
    tensile_strength_MPa: float,
    operating_temp_C: float,
) -> PhysicsResult
```

`PhysicsResult` includes input values, all intermediate quantities with units in field names, `safety_index`, integer `physics_class`, readable `class_label`, `warnings`, and `limitations`. Access properties directly or call `.to_dict()` for a dictionary. The physics result is separate from any ML prediction and probability.

Use these imports in Member 3's dashboard:

```python
from physics import calculate_physics, analyze_dataframe
from physics.validation import InputValidationError
```

`calculate_physics()` takes exactly these keyword inputs and types:

| Parameter | Type | Unit |
| --- | --- | --- |
| `module_mm` | `float` | mm |
| `teeth` | `int` | count |
| `face_width_mm` | `float` | mm |
| `torque_Nm` | `float` | N·m |
| `rpm` | `float` or `int` | rpm |
| `tensile_strength_MPa` | `float` | MPa |
| `operating_temp_C` | `float` | °C |

`.to_dict()` has these exact keys and value types (JSON-friendly built-in Python types):

| Key(s) | Type |
| --- | --- |
| `module_mm`, `face_width_mm`, `torque_Nm`, `rpm`, `tensile_strength_MPa`, `operating_temp_C` | `float` |
| `teeth`, `physics_class` | `int` |
| `pitch_diameter_mm`, `tangential_force_N`, `lewis_form_factor`, `bending_stress_MPa`, `allowable_stress_MPa`, `speed_factor`, `temperature_factor`, `effective_stress_MPa`, `safety_index` | `float` |
| `class_label` | `str` |
| `warnings`, `limitations` | `list[str]` |

For example, the dashboard can show `result.safety_index`, `result.class_label`, or pass the plain dictionary to `st.json(result.to_dict())`. To handle invalid values, wrap the call and show the message from `InputValidationError` in the UI; do not display a class when calculation fails.

Invalid values raise `InputValidationError` (a `ValueError` subclass) for individual analysis. Inputs must be finite; module, teeth, width, torque, and tensile strength must be positive; teeth must be whole; RPM must be nonnegative and produce a positive specified speed factor; and the Lewis form factor must be positive.

## Batch analysis

Analyze dictionaries using the exact workbook input column names:

```python
from physics import analyze_records

rows = [
    {
        "module_mm": 4.0,
        "teeth": 36,
        "face_width_mm": 30.0,
        "torque_Nm": 60.0,
        "rpm": 1200,
        "tensile_strength_MPa": 700.0,
        "operating_temp_C": 50.0,
    }
]
results = analyze_records(rows)  # list of dictionaries; invalid rows have `error`
```

If pandas is installed, a spreadsheet DataFrame can be analyzed without editing its inputs or labels:

```python
from physics import analyze_dataframe

with_physics = analyze_dataframe(input_dataframe)
```

This returns a copy with physics result columns appended. Existing `high_risk` labels, when present, are retained unchanged. Rows with invalid values have an `error` entry and no safety classification. The function does not read or write files itself.

## Final verification

The full suite was run with `\.venv\Scripts\python.exe -m unittest discover -s tests -v`: all 10 tests passed. Coverage includes each equation, Gear A, the SI=1 boundary and below-boundary class, invalid values, batch handling, and preservation of DataFrame input columns.

The read-only batch analysis was run on all supplied rows. `train.xlsx`: 480 rows, 0 calculation errors, 26 label disagreements (18 physics High Risk / dataset Safer; 8 physics Safer / dataset High Risk). `test.xlsx`: 120 rows, 0 calculation errors, 7 disagreements (4 physics High Risk / dataset Safer; 3 physics Safer / dataset High Risk). Source workbook values and labels were preserved. No values or equations were tuned.

## Model assumptions and limitations

- Spur gear with a 20-degree full-depth tooth profile.
- Assumed safety factor 2.5 and the specified simplified speed and temperature factors.
- Only the specified tooth bending check is represented. Wear, pitting, detailed dynamic loads, and full AGMA/ISO corrections are excluded.
- The supplied workbook labels have documented disagreements with direct application of these equations: 26 of 480 training rows and 7 of 120 test rows. The package does not tune equations or change labels to reduce these disagreements.
- Dataset value ranges are observations, not certified operating limits. No material-specific limits, uncertainty model, or design-code validity range was supplied.

No ML code or Streamlit integration is included in this package.
