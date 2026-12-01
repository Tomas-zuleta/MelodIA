"""Random Forest model factory for MelodIA baseline experiments."""

from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier


def build_random_forest(
    n_estimators: int = 300,
    random_state: int = 42,
    class_weight: str | None = "balanced",
) -> RandomForestClassifier:
    """Create the numeric-feature baseline; the CNN remains the production model."""
    if n_estimators < 1:
        raise ValueError("n_estimators must be at least 1.")

    return RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        class_weight=class_weight,
        n_jobs=-1,
    )
