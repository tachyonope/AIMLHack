"""Orchestration and batch helpers for Member 2's physics analysis."""

from dataclasses import asdict, dataclass
import math
from typing import Any, Iterable, Mapping

from . import formulas
from .validation import INPUT_NAMES, InputValidationError, validate_inputs


EDUCATIONAL_WARNING = (
    "Educational model only; this simplified calculation does not certify real-world gear safety."
)
MODEL_LIMITATIONS = (
    "Simplified spur-gear bending check with assumed safety factor 2.5 and simplified speed/temperature factors. "
    "Wear, pitting, detailed dynamic loads, and full AGMA/ISO corrections are excluded. "
    "The source dataset has 26/480 training and 7/120 test labels that disagree with these fixed equations."
)


@dataclass(frozen=True)
class PhysicsResult:
    """Calculated values and assessment, with units embedded in field names."""

    module_mm: float
    teeth: int
    face_width_mm: float
    torque_Nm: float
    rpm: float
    tensile_strength_MPa: float
    operating_temp_C: float
    pitch_diameter_mm: float
    tangential_force_N: float
    lewis_form_factor: float
    bending_stress_MPa: float
    allowable_stress_MPa: float
    speed_factor: float
    temperature_factor: float
    effective_stress_MPa: float
    safety_index: float
    physics_class: int
    class_label: str
    warnings: tuple[str, ...]
    limitations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dictionary suitable for JSON/UI serialization."""
        result = asdict(self)
        result["warnings"] = list(self.warnings)
        result["limitations"] = list(self.limitations)
        return result


def calculate_physics(
    module_mm: float,
    teeth: int,
    face_width_mm: float,
    torque_Nm: float,
    rpm: float,
    tensile_strength_MPa: float,
    operating_temp_C: float,
) -> PhysicsResult:
    """Calculate the specified simplified bending check for one gear.

    Member 3 can call this using the seven keyword arguments matching the
    spreadsheet column names. The returned ``physics_class`` is 0=Safer and
    1=High Risk. It is independent of any ML result.
    """
    inputs = validate_inputs(
        module_mm=module_mm,
        teeth=teeth,
        face_width_mm=face_width_mm,
        torque_Nm=torque_Nm,
        rpm=rpm,
        tensile_strength_MPa=tensile_strength_MPa,
        operating_temp_C=operating_temp_C,
    )
    m = inputs["module_mm"]
    z = inputs["teeth"]
    b = inputs["face_width_mm"]
    torque = inputs["torque_Nm"]
    speed = inputs["rpm"]
    tensile = inputs["tensile_strength_MPa"]
    temp = inputs["operating_temp_C"]

    d = formulas.pitch_diameter(m, z)
    wt = formulas.tangential_force(torque, d)
    y = formulas.lewis_form_factor(z)
    bending = formulas.bending_stress_MPa(wt, b, m, y)
    allowable = formulas.allowable_stress_MPa(tensile)
    fs = formulas.speed_factor(speed)
    ft = formulas.temperature_factor(temp)
    effective = formulas.effective_stress_MPa(bending, fs, ft)
    if not math.isfinite(effective) or effective <= 0:
        raise InputValidationError("Inputs produce a non-positive or non-finite effective stress.")
    si = formulas.safety_index(allowable, effective)
    calculated = (d, wt, y, bending, allowable, fs, ft, effective, si)
    if not all(math.isfinite(value) for value in calculated):
        raise InputValidationError("Inputs produce a non-finite intermediate calculation.")

    # Equality belongs to Safer as stated in the approved specification.
    class_id = 0 if si >= 1 else 1
    return PhysicsResult(
        module_mm=m,
        teeth=int(z),
        face_width_mm=b,
        torque_Nm=torque,
        rpm=speed,
        tensile_strength_MPa=tensile,
        operating_temp_C=temp,
        pitch_diameter_mm=d,
        tangential_force_N=wt,
        lewis_form_factor=y,
        bending_stress_MPa=bending,
        allowable_stress_MPa=allowable,
        speed_factor=fs,
        temperature_factor=ft,
        effective_stress_MPa=effective,
        safety_index=si,
        physics_class=class_id,
        class_label="Safer" if class_id == 0 else "High Risk",
        warnings=(EDUCATIONAL_WARNING,),
        limitations=(MODEL_LIMITATIONS,),
    )


def analyze_records(records: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Analyze a sequence of mappings, returning one result/error per record.

    Each record must use the seven workbook column names. Invalid records do
    not stop the remaining batch; their result has ``error`` and ``row_number``.
    Extra fields such as the original target label are ignored and preserved
    only by the caller, so source data is never modified.
    """
    results: list[dict[str, Any]] = []
    for row_number, record in enumerate(records, start=1):
        try:
            result = calculate_physics(**{name: record.get(name) for name in INPUT_NAMES})
            results.append({"row_number": row_number, **result.to_dict()})
        except (InputValidationError, TypeError, OverflowError) as exc:
            results.append({"row_number": row_number, "error": str(exc)})
    return results


def analyze_dataframe(dataframe: Any) -> Any:
    """Return a new pandas DataFrame with physics outputs appended.

    Requires pandas only when called. Existing input columns and labels are
    copied unchanged. Invalid rows have an ``error`` value and null results.
    """
    import pandas as pd

    missing = [name for name in INPUT_NAMES if name not in dataframe.columns]
    if missing:
        raise InputValidationError(f"DataFrame is missing required column(s): {', '.join(missing)}")
    copied = dataframe.copy(deep=True)
    calculated_rows = analyze_records(copied.loc[:, list(INPUT_NAMES)].to_dict("records"))
    output = pd.DataFrame(calculated_rows, index=copied.index)
    # The result dictionaries include the inputs for record-level consumers,
    # but those already exist in this copied DataFrame. Drop them here to
    # avoid duplicate column names in dashboard and spreadsheet workflows.
    output = output.drop(columns=["row_number", *INPUT_NAMES])
    return pd.concat([copied, output], axis=1)
