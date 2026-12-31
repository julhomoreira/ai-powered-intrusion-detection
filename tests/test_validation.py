
"""
Input Validation Tests

Automated tests for authentication data validation
and feature engineering.

Project: AI-Powered Intrusion Detection
Author: Julho Cesar Moreira de Oliveira
Version: 1.0.0
"""

import numpy as np
import pandas as pd
import pytest

from src.detect_intrusion import (
    validate_input,
    prepare_features
)


# Test configuration

MODEL_FEATURES = [
    "login_hour",
    "login_attempts",
    "failed_logins",
    "unknown_ip",
    "unknown_device",
    "mfa_enabled",
    "failure_rate"
]


# Reusable test fixture

@pytest.fixture
def valid_authentication_data():
    """Create a valid synthetic authentication record."""

    return pd.DataFrame({
        "login_hour": [14],
        "login_attempts": [10],
        "failed_logins": [2],
        "unknown_ip": [0],
        "unknown_device": [0],
        "mfa_enabled": [1]
    })


# T01 - Valid authentication record

def test_valid_authentication_record(
    valid_authentication_data
):
    """Verify that valid authentication data is accepted."""

    result = validate_input(valid_authentication_data)

    assert len(result) == 1
    assert result.shape == (1, 6)


# T02 - Empty dataset

def test_empty_dataset():
    """Verify that an empty dataset is rejected."""

    with pytest.raises(ValueError, match="empty"):
        validate_input(pd.DataFrame())


# T03 - Missing required column

def test_missing_required_column(
    valid_authentication_data
):
    """Verify that missing required columns are rejected."""

    data = valid_authentication_data.drop(
        columns=["login_hour"]
    )

    with pytest.raises(
        ValueError,
        match="Missing required columns"
    ):
        validate_input(data)


# T04 - Non-numeric value

def test_non_numeric_value(
    valid_authentication_data
):
    """Verify that non-numeric input is rejected."""

    data = valid_authentication_data.copy()
    data["login_hour"] = "invalid"

    with pytest.raises(ValueError):
        validate_input(data)


# T05 - Missing value

def test_missing_value(
    valid_authentication_data
):
    """Verify that missing values are rejected."""

    data = valid_authentication_data.copy()
    data["login_hour"] = np.nan

    with pytest.raises(
        ValueError,
        match="Missing values"
    ):
        validate_input(data)


# T06 - Infinite value

def test_infinite_value(
    valid_authentication_data
):
    """Verify that infinite values are rejected."""

    data = valid_authentication_data.copy()
    data["login_attempts"] = np.inf

    with pytest.raises(
        ValueError,
        match="Non-finite values"
    ):
        validate_input(data)


# T07 - Decimal input

def test_decimal_input(
    valid_authentication_data
):
    """Verify that non-integer values are rejected."""

    data = valid_authentication_data.copy()
    data["login_attempts"] = 10.5

    with pytest.raises(
        ValueError,
        match="must be integers"
    ):
        validate_input(data)


# T08 - Invalid login hour

def test_invalid_login_hour(
    valid_authentication_data
):
    """Verify that invalid authentication hours are rejected."""

    data = valid_authentication_data.copy()
    data["login_hour"] = 25

    with pytest.raises(
        ValueError,
        match="Login hour"
    ):
        validate_input(data)


# T09 - Zero login attempts

def test_zero_login_attempts(
    valid_authentication_data
):
    """Verify that zero login attempts are rejected."""

    data = valid_authentication_data.copy()
    data["login_attempts"] = 0

    with pytest.raises(
        ValueError,
        match="Login attempts must be positive"
    ):
        validate_input(data)


# T10 - Negative login attempts

def test_negative_login_attempts(
    valid_authentication_data
):
    """Verify that negative login attempts are rejected."""

    data = valid_authentication_data.copy()
    data["login_attempts"] = -5

    with pytest.raises(
        ValueError,
        match="Login attempts must be positive"
    ):
        validate_input(data)


# T11 - Negative failed logins

def test_negative_failed_logins(
    valid_authentication_data
):
    """Verify that negative failed logins are rejected."""

    data = valid_authentication_data.copy()
    data["failed_logins"] = -1

    with pytest.raises(
        ValueError,
        match="Failed logins cannot be negative"
    ):
        validate_input(data)


# T12 - Failed logins exceed attempts

def test_failed_logins_exceed_attempts(
    valid_authentication_data
):
    """Verify that failed logins cannot exceed total attempts."""

    data = valid_authentication_data.copy()
    data["failed_logins"] = 15

    with pytest.raises(
        ValueError,
        match="Failed logins cannot exceed"
    ):
        validate_input(data)


# T13 - Invalid IP indicator

def test_invalid_ip_indicator(
    valid_authentication_data
):
    """Verify that invalid IP indicators are rejected."""

    data = valid_authentication_data.copy()
    data["unknown_ip"] = 2

    with pytest.raises(
        ValueError,
        match="unknown_ip"
    ):
        validate_input(data)


# T14 - Invalid device indicator

def test_invalid_device_indicator(
    valid_authentication_data
):
    """Verify that invalid device indicators are rejected."""

    data = valid_authentication_data.copy()
    data["unknown_device"] = -1

    with pytest.raises(
        ValueError,
        match="unknown_device"
    ):
        validate_input(data)


# T15 - Invalid MFA indicator

def test_invalid_mfa_indicator(
    valid_authentication_data
):
    """Verify that invalid MFA indicators are rejected."""

    data = valid_authentication_data.copy()
    data["mfa_enabled"] = 3

    with pytest.raises(
        ValueError,
        match="mfa_enabled"
    ):
        validate_input(data)


# T16 - Failure rate calculation

def test_failure_rate_calculation(
    valid_authentication_data
):
    """Verify that the failed login rate is calculated correctly."""

    result = prepare_features(
        valid_authentication_data,
        MODEL_FEATURES
    )

    assert result["failure_rate"].iloc[0] == pytest.approx(
        0.2
    )


# T17 - Feature order preservation

def test_feature_order_preservation(
    valid_authentication_data
):
    """Verify that the original model feature order is preserved."""

    result = prepare_features(
        valid_authentication_data,
        MODEL_FEATURES
    )

    assert list(result.columns) == MODEL_FEATURES


# T18 - Missing model feature

def test_missing_model_feature(
    valid_authentication_data
):
    """Verify that unavailable model features are rejected."""

    invalid_features = MODEL_FEATURES + [
        "unavailable_feature"
    ]

    with pytest.raises(
        ValueError,
        match="Missing model features"
    ):
        prepare_features(
            valid_authentication_data,
            invalid_features
        )
