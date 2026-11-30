"""Reusable equations for the project's specified simplified gear model."""

def pitch_diameter(module_mm: float, teeth: float) -> float:
    """Calculate pitch diameter d=m*z in millimetres."""
    return module_mm * teeth


def tangential_force(torque_Nm: float, pitch_diameter_mm: float) -> float:
    """Calculate Wt=2*T*1000/d in newtons; torque is supplied in N·m."""
    return 2 * torque_Nm * 1000 / pitch_diameter_mm


def lewis_form_factor(teeth: float) -> float:
    """Calculate the dimensionless Lewis form factor Y=0.154-0.912/z."""
    return 0.154 - 0.912 / teeth


def bending_stress_MPa(
    tangential_force_N: float, face_width_mm: float, module_mm: float, form_factor: float
) -> float:
    """Calculate sigma_b=Wt/(b*m*Y), with N/mm² expressed as MPa."""
    return tangential_force_N / (face_width_mm * module_mm * form_factor)


def allowable_stress_MPa(tensile_strength_MPa: float) -> float:
    """Calculate allowable stress as Sut/2.5 using the specified factor."""
    return tensile_strength_MPa / 2.5


def speed_factor(rpm: float) -> float:
    """Calculate the specified dimensionless speed factor."""
    return 1 + 0.00005 * (rpm - 500)


def temperature_factor(temperature_C: float) -> float:
    """Calculate the specified dimensionless temperature factor."""
    return 1 + 0.0015 * max(temperature_C - 40, 0)


def effective_stress_MPa(
    bending_stress: float, speed_correction: float, temperature_correction: float
) -> float:
    """Calculate sigma_eff=sigma_b*fs*ft in MPa."""
    return bending_stress * speed_correction * temperature_correction


def safety_index(allowable_stress: float, effective_stress: float) -> float:
    """Calculate dimensionless SI=sigma_allow/sigma_eff."""
    return allowable_stress / effective_stress
