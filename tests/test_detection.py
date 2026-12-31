"""
Machine Learning Detection Tests

Automated tests for model loading, authentication
classification, decision thresholds and prediction
reproducibility.

Project: AI-Powered Intrusion Detection
Author: Julho Cesar Moreira de Oliveira
Version: 1.0.0
"""

import numpy as np
import pandas as pd
import pytest

from src.detect_intrusion import (
    load_model,
    create_sample_events,
    detect_intrusions
)


# ==================================================
# 1. Test Configuration
# ==================================================

EXPECTED_FEATURES = [
    "login_hour",
    "login_attempts",
    "failed_logins",
    "unknown_ip",
    "unknown_device",
    "mfa_enabled",
    "failure_rate"
]

EXPECTED_OUTPUT_COLUMNS = [
    "failure_rate",
    "malicious_probability",
    "prediction",
    "classification",
    "security_alert"
]


# ==================================================
# 2. Reusable Test Fixtures
# ==================================================

@pytest.fixture(scope="module")
def model_package():
    """Load the trusted trained model once per module."""

    return load_model()


@pytest.fixture
def sample_events():
    """Create synthetic authentication events."""

    return create_sample_events()


@pytest.fixture
def detection_results(
    sample_events,
    model_package
):
    """Generate authentication detection results."""

    return detect_intrusions(
        sample_events,
        model_package
    )


# ==================================================
# 3. Model Configuration Tests
# ==================================================

# D01 - Model package loading

def test_model_package_loading(model_package):
    """Verify that the trained model package loads."""

    assert isinstance(model_package, dict)

    required_keys = {
        "model",
        "model_name",
        "model_version",
        "features",
        "threshold",
        "class_labels"
    }

    assert required_keys.issubset(
        model_package.keys()
    )


# D02 - Model name verification

def test_model_name(model_package):
    """Verify the selected model name."""

    assert model_package["model_name"] == (
        "Optimised Random Forest"
    )


# D03 - Model version verification

def test_model_version(model_package):
    """Verify the expected model version."""

    assert model_package["model_version"] == "1.0.0"


# D04 - Decision threshold verification

def test_decision_threshold(model_package):
    """Verify the optimised decision threshold."""

    assert float(
        model_package["threshold"]
    ) == pytest.approx(0.35)


# D05 - Model feature verification

def test_model_features(model_package):
    """Verify the expected predictive feature order."""

    assert model_package["features"] == EXPECTED_FEATURES


# D06 - Model class verification

def test_model_classes(model_package):
    """Verify that the classifier supports both classes."""

    model = model_package["model"]

    assert set(model.classes_) == {0, 1}


# ==================================================
# 4. Detection Engine Tests
# ==================================================

# D07 - Sample event generation

def test_sample_event_generation(sample_events):
    """Verify that synthetic events are generated."""

    assert isinstance(sample_events, pd.DataFrame)
    assert len(sample_events) == 3
    assert sample_events["event_id"].is_unique


# D08 - Detection output columns

def test_detection_output_columns(detection_results):
    """Verify that all detection columns are generated."""

    for column in EXPECTED_OUTPUT_COLUMNS:

        assert column in detection_results.columns


# D09 - Record count preservation

def test_record_count_preservation(
    sample_events,
    detection_results
):
    """Verify that detection preserves all input records."""

    assert len(detection_results) == len(sample_events)


# D10 - Original data preservation

def test_original_data_preservation(
    sample_events,
    model_package
):
    """Verify that inference does not modify input data."""

    original_data = sample_events.copy(deep=True)

    results = detect_intrusions(
        sample_events,
        model_package
    )

    pd.testing.assert_frame_equal(
        sample_events,
        original_data
    )

    pd.testing.assert_frame_equal(
        results[original_data.columns],
        original_data
    )


# D11 - Probability range validation

def test_probability_range(detection_results):
    """Verify that probability estimates are valid."""

    probabilities = detection_results[
        "malicious_probability"
    ]

    assert probabilities.between(0.0, 1.0).all()

    assert np.isfinite(
        probabilities.to_numpy()
    ).all()


# D12 - Binary prediction validation

def test_binary_predictions(detection_results):
    """Verify that predictions contain only zero or one."""

    assert detection_results[
        "prediction"
    ].isin([0, 1]).all()


# D13 - Classification consistency

def test_classification_consistency(
    detection_results
):
    """Verify consistency between predictions and labels."""

    expected_labels = np.where(
        detection_results["prediction"] == 1,
        "Malicious",
        "Normal"
    )

    np.testing.assert_array_equal(
        detection_results["classification"].to_numpy(),
        expected_labels
    )


# D14 - Security alert consistency

def test_security_alert_consistency(
    detection_results
):
    """Verify that suspicious predictions generate alerts."""

    expected_alerts = np.where(
        detection_results["prediction"] == 1,
        "ALERT",
        "NORMAL"
    )

    np.testing.assert_array_equal(
        detection_results["security_alert"].to_numpy(),
        expected_alerts
    )


# ==================================================
# 5. Real Model Classification Tests
# ==================================================

# D15 - Normal event detection

def test_normal_event_detection(detection_results):
    """Verify classification of the known normal example."""

    normal_event = detection_results.loc[
        detection_results["event_id"] == "AUTH-DEMO-001"
    ].iloc[0]

    assert normal_event["prediction"] == 0
    assert normal_event["classification"] == "Normal"
    assert normal_event["security_alert"] == "NORMAL"


# D16 - Suspicious event detection

def test_suspicious_event_detection(detection_results):
    """Verify classification of the suspicious example."""

    suspicious_event = detection_results.loc[
        detection_results["event_id"] == "AUTH-DEMO-002"
    ].iloc[0]

    assert suspicious_event["prediction"] == 1
    assert suspicious_event["classification"] == "Malicious"
    assert suspicious_event["security_alert"] == "ALERT"


# ==================================================
# 6. Controlled Threshold Testing
# ==================================================

class MockProbabilityModel:
    """Provide controlled probabilities for threshold tests."""

    classes_ = np.array([0, 1])

    def __init__(self, probability):

        self.probability = probability

    def predict_proba(self, features):

        probability = self.probability

        return np.tile(
            [1.0 - probability, probability],
            (len(features), 1)
        )


def create_mock_package(probability):
    """Create a controlled model package for unit tests."""

    return {
        "model": MockProbabilityModel(probability),
        "model_name": "Mock Probability Model",
        "model_version": "1.0.0",
        "features": EXPECTED_FEATURES,
        "threshold": 0.35,
        "class_labels": {
            0: "Normal",
            1: "Malicious"
        }
    }


# D17 - Probability below threshold

def test_probability_below_threshold(sample_events):
    """Verify that a probability below 0.35 is normal."""

    package = create_mock_package(0.3499)

    results = detect_intrusions(
        sample_events,
        package
    )

    assert (results["prediction"] == 0).all()

    assert (
        results["classification"] == "Normal"
    ).all()

    assert (
        results["security_alert"] == "NORMAL"
    ).all()


# D18 - Probability equal to threshold

def test_probability_equal_to_threshold(sample_events):
    """Verify that a probability of 0.35 triggers an alert."""

    package = create_mock_package(0.35)

    results = detect_intrusions(
        sample_events,
        package
    )

    assert (results["prediction"] == 1).all()

    assert (
        results["classification"] == "Malicious"
    ).all()

    assert (
        results["security_alert"] == "ALERT"
    ).all()


# D19 - Probability above threshold

def test_probability_above_threshold(sample_events):
    """Verify that a probability above 0.35 triggers an alert."""

    package = create_mock_package(0.3501)

    results = detect_intrusions(
        sample_events,
        package
    )

    assert (results["prediction"] == 1).all()

    assert (
        results["classification"] == "Malicious"
    ).all()

    assert (
        results["security_alert"] == "ALERT"
    ).all()


# ==================================================
# 7. Prediction Reproducibility
# ==================================================

# D20 - Prediction reproducibility

def test_prediction_reproducibility(
    sample_events,
    model_package
):
    """Verify consistent predictions for identical inputs."""

    first_results = detect_intrusions(
        sample_events,
        model_package
    )

    second_results = detect_intrusions(
        sample_events,
        model_package
    )

    np.testing.assert_allclose(
        first_results["malicious_probability"].to_numpy(),
        second_results["malicious_probability"].to_numpy(),
        rtol=0,
        atol=1e-12
    )

    np.testing.assert_array_equal(
        first_results["prediction"].to_numpy(),
        second_results["prediction"].to_numpy()
    )
