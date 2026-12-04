"""Random Forest training and evaluation helpers."""

from typing import Any, Dict, List

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)


def train_model(
    x_train: Any, x_test: Any, y_train: Any, y_test: Any, target_names: List[str]
) -> Dict[str, Any]:
    """Train the project classifier and return its predictions and metrics."""
    classifier = RandomForestClassifier(n_estimators=100, random_state=42)
    classifier.fit(x_train, y_train)
    predictions = classifier.predict(x_test)

    return {
        "model": classifier,
        "predictions": predictions,
        "accuracy": accuracy_score(y_test, predictions),
        "classification_report": classification_report(
            y_test,
            predictions,
            target_names=target_names,
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(
            y_test, predictions, labels=np.arange(len(target_names))
        ),
    }
