"""Input validation for the simplified educational gear calculation."""

import math
from numbers import Real
from typing import Any


class InputValidationError(ValueError):
    """Raised when gear inputs cannot be used by the specified equations."""


INPUT_NAMES = (
    "module_mm",
    "teeth",
    "face_width_mm",
    "torque_Nm",
    "rpm",
    "tensile_strength_MPa",
    "operating_temp_C",
)


def validate_inputs(**values: Any) -> dict[str, float]:
    """Check required gear inputs and return them as finite floats.

    Tooth count must be a positive whole number. Other specified physical
    quantities must be positive, while RPM may be zero if its factor stays
    positive. Temperature may be any finite Celsius value under this model.
    """
    missing = [name for name in INPUT_NAMES if name not in values]
    if missing:
        raise InputValidationError(f"Missing required input(s): {', '.join(missing)}")

    cleaned: dict[str, float] = {}
    for name in INPUT_NAMES:
        value = values[name]
        if value is None or isinstance(value, bool) or not isinstance(value, Real):
            raise InputValidationError(f"{name} must be a numeric value; received {value!r}.")
        number = float(value)
        if not math.isfinite(number):
            raise InputValidationError(f"{name} must be finite; received {value!r}.")
        cleaned[name] = number

    if cleaned["module_mm"] <= 0:
        raise InputValidationError("module_mm must be greater than zero.")
    if cleaned["teeth"] <= 0 or not cleaned["teeth"].is_integer():
        raise InputValidationError("teeth must be a positive whole number.")
    if cleaned["face_width_mm"] <= 0:
        raise InputValidationError("face_width_mm must be greater than zero.")
    if cleaned["torque_Nm"] <= 0:
        raise InputValidationError("torque_Nm must be greater than zero.")
    if cleaned["tensile_strength_MPa"] <= 0:
        raise InputValidationError("tensile_strength_MPa must be greater than zero.")
    if cleaned["rpm"] < 0:
        raise InputValidationError("rpm must be zero or greater.")

    # The supplied Lewis expression is only valid for a positive form factor.
    teeth = cleaned["teeth"]
    if 0.154 - 0.912 / teeth <= 0:
        raise InputValidationError("teeth gives a non-positive Lewis form factor Y.")

    speed_factor = 1 + 0.00005 * (cleaned["rpm"] - 500)
    if not math.isfinite(speed_factor) or speed_factor <= 0:
        raise InputValidationError(
            "rpm gives a non-positive speed factor; the specified equation requires fs > 0."
        )
    return cleaned
