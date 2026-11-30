"""Educational gear bending check, independent of machine learning and UI code."""

from .physics_engine import (
PhysicsResult,
analyze_dataframe,
analyze_records,
calculate_physics,
)

__all__ = ["PhysicsResult", "calculate_physics", "analyze_records", "analyze_dataframe"]
