"""Dataset loading and reproducible train/test preparation for the Iris project."""

from typing import List, Tuple

import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split


def load_iris_data() -> Tuple[pd.DataFrame, List[str], List[str]]:
    """Return the Iris dataset as a DataFrame and its feature/class names."""
    iris = load_iris(as_frame=True)
    feature_names = list(iris.feature_names)
    target_names = list(iris.target_names)

    frame = iris.data.copy()
    frame["target"] = iris.target
    frame["species"] = frame["target"].map(
        {index: name for index, name in enumerate(target_names)}
    )
    return frame, feature_names, target_names


def split_dataset(
    frame: pd.DataFrame, feature_names: List[str]
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Create an 80/20 stratified split using the requested random seed."""
    return train_test_split(
        frame[feature_names],
        frame["target"],
        test_size=0.2,
        random_state=42,
        stratify=frame["target"],
    )
