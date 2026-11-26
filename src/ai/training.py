"""Train and evaluate classifiers on scenario-grouped channel data."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.linear_model import LogisticRegression

from src.ai.dataset import FEATURE_COLUMNS, DatasetSplit, split_by_channel_profile


@dataclass(frozen=True)
class ModelEvaluation:
    name: str
    model: object
    metrics: dict[str, float]
    confusion: np.ndarray
    feature_importance: pd.DataFrame | None


@dataclass(frozen=True)
class ModelComparison:
    split: DatasetSplit
    evaluations: tuple[ModelEvaluation, ...]


@dataclass(frozen=True)
class ProbabilityCalibratedModel:
    estimator: object
    calibrator: LogisticRegression
    classes_: np.ndarray

    @property
    def feature_importances_(self) -> np.ndarray:
        return self.estimator.feature_importances_

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        raw_probabilities = self.estimator.predict_proba(features)
        classes = list(self.estimator.classes_)
        success_probability = raw_probabilities[:, classes.index(1)]
        clipped = np.clip(success_probability, 1e-6, 1.0 - 1e-6)
        logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
        return self.calibrator.predict_proba(logits)


def evaluate_channel_models(
    dataset: pd.DataFrame,
    seed: int = 2029,
    held_out_profiles: tuple[str, ...] | None = None,
) -> ModelComparison:
    """Compare RF and histogram gradient boosting on fully held-out profiles."""
    split = split_by_channel_profile(dataset, held_out_profiles)
    calibration_profile = split.train_profiles[-1]
    calibration_mask = split.train["profile_id"] == calibration_profile
    fit_data = split.train.loc[~calibration_mask]
    calibration_data = split.train.loc[calibration_mask]
    if fit_data.empty or calibration_data.empty:
        raise ValueError("need distinct fit and calibration channel profiles")
    train_x = fit_data.loc[:, FEATURE_COLUMNS]
    calibration_x = calibration_data.loc[:, FEATURE_COLUMNS]
    test_x = split.test.loc[:, FEATURE_COLUMNS]
    train_y = fit_data["packet_success"].astype(int)
    calibration_y = calibration_data["packet_success"].astype(int)
    test_y = split.test["packet_success"].astype(int)
    if (
        train_y.nunique() != 2
        or calibration_y.nunique() != 2
        or test_y.nunique() != 2
    ):
        raise ValueError("fit, calibration, and held-out labels must each contain both classes")

    estimators = (
        (
            "Random forest",
            RandomForestClassifier(
                n_estimators=180,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=seed,
                n_jobs=1,
            ),
        ),
        (
            "Histogram gradient boosting",
            HistGradientBoostingClassifier(
                max_iter=140,
                learning_rate=0.08,
                l2_regularization=1.0,
                random_state=seed,
            ),
        ),
    )
    evaluations = []
    for name, estimator in estimators:
        estimator.fit(train_x, train_y)
        calibration_raw = estimator.predict_proba(calibration_x)
        calibration_classes = list(estimator.classes_)
        calibration_success = calibration_raw[:, calibration_classes.index(1)]
        clipped = np.clip(calibration_success, 1e-6, 1.0 - 1e-6)
        calibration_logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
        calibrator = LogisticRegression(random_state=seed)
        calibrator.fit(calibration_logits, calibration_y)
        calibrated = ProbabilityCalibratedModel(
            estimator=estimator,
            calibrator=calibrator,
            classes_=np.asarray([0, 1]),
        )
        probabilities = calibrated.predict_proba(test_x)[:, 1]
        predictions = (probabilities >= 0.5).astype(int)
        importance = None
        if hasattr(estimator, "feature_importances_"):
            importance = (
                pd.DataFrame(
                    {
                        "feature": FEATURE_COLUMNS,
                        "importance": estimator.feature_importances_,
                    }
                )
                .sort_values("importance", ascending=False)
                .reset_index(drop=True)
            )
        evaluations.append(
            ModelEvaluation(
                name=name,
                model=calibrated,
                metrics={
                    "accuracy": float(accuracy_score(test_y, predictions)),
                    "precision": float(
                        precision_score(test_y, predictions, zero_division=0)
                    ),
                    "recall": float(recall_score(test_y, predictions, zero_division=0)),
                    "f1": float(f1_score(test_y, predictions, zero_division=0)),
                    "test_rows": float(len(test_y)),
                    "train_rows": float(len(train_y)),
                    "calibration_rows": float(len(calibration_y)),
                },
                confusion=confusion_matrix(test_y, predictions, labels=[0, 1]),
                feature_importance=importance,
            )
        )
    return ModelComparison(split=split, evaluations=tuple(evaluations))


def predict_success_probability(model: object, features: dict[str, float]) -> float:
    """Predict packet success from the model's declared, leakage-free features."""
    row = pd.DataFrame([{name: features[name] for name in FEATURE_COLUMNS}])
    probabilities = model.predict_proba(row)
    classes = list(model.classes_)
    if 1 not in classes:
        return 0.0
    return float(probabilities[0, classes.index(1)])
