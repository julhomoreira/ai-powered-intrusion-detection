"""
Security Reporting Tests

Automated tests for security analysis summaries,
CSV and JSON reporting, alert prioritisation,
and CSV formula injection mitigation.

Project: AI-Powered Intrusion Detection
Author: Julho Cesar Moreira de Oliveira
Version: 1.0.0
"""

import json
from datetime import datetime, timedelta

import pandas as pd
import pytest

from src.detect_intrusion import (
    generate_summary,
    export_reports
)


# ==================================================
# 1. Reusable Test Fixtures
# ==================================================

@pytest.fixture
def model_package():
    """Create synthetic model metadata for reporting tests."""

    return {
        "model_name": "Optimised Random Forest",
        "model_version": "1.0.0",
        "threshold": 0.35
    }


@pytest.fixture
def detection_results():
    """Create controlled authentication analysis results."""

    return pd.DataFrame({
        "event_id": [
            "AUTH-TEST-001",
            "AUTH-TEST-002",
            "AUTH-TEST-003",
            "AUTH-TEST-004"
        ],
        "failure_rate": [
            0.10,
            0.75,
            0.20,
            0.95
        ],
        "malicious_probability": [
            0.05,
            0.80,
            0.15,
            0.98
        ],
        "prediction": [
            0, 1, 0, 1
        ],
        "classification": [
            "Normal",
            "Malicious",
            "Normal",
            "Malicious"
        ],
        "security_alert": [
            "NORMAL",
            "ALERT",
            "NORMAL",
            "ALERT"
        ]
    })


@pytest.fixture
def analysis_summary(
    detection_results,
    model_package
):
    """Generate a reusable security analysis summary."""

    return generate_summary(
        detection_results,
        model_package,
        "synthetic_test_data.csv"
    )


@pytest.fixture
def exported_reports(
    detection_results,
    analysis_summary,
    tmp_path
):
    """Export reports into an isolated temporary directory."""

    output_dir = tmp_path / "reports"

    return export_reports(
        detection_results,
        analysis_summary,
        output_dir
    )


# ==================================================
# 2. Analysis Summary Tests
# ==================================================

# R01 - Summary structure

def test_summary_structure(analysis_summary):
    """Verify that all required summary fields exist."""

    expected_keys = {
        "analysis_timestamp",
        "application_version",
        "model_name",
        "model_version",
        "decision_threshold",
        "input_source",
        "total_events",
        "normal_events",
        "suspicious_events",
        "alert_rate_percentage",
        "highest_malicious_probability",
        "disclaimer"
    }

    assert expected_keys.issubset(
        analysis_summary.keys()
    )


# R02 - Total event count

def test_total_event_count(analysis_summary):
    """Verify the total number of analysed events."""

    assert analysis_summary["total_events"] == 4


# R03 - Normal event count

def test_normal_event_count(analysis_summary):
    """Verify the number of normal authentication events."""

    assert analysis_summary["normal_events"] == 2


# R04 - Suspicious event count

def test_suspicious_event_count(analysis_summary):
    """Verify the number of suspicious authentication events."""

    assert analysis_summary["suspicious_events"] == 2


# R05 - Alert rate calculation

def test_alert_rate_calculation(analysis_summary):
    """Verify the calculated security alert percentage."""

    assert analysis_summary[
        "alert_rate_percentage"
    ] == pytest.approx(50.0)


# R06 - Highest malicious probability

def test_highest_malicious_probability(
    analysis_summary
):
    """Verify the highest malicious probability."""

    assert analysis_summary[
        "highest_malicious_probability"
    ] == pytest.approx(0.98)


# R07 - Model metadata preservation

def test_model_metadata_preservation(
    analysis_summary,
    model_package
):
    """Verify that model metadata is preserved."""

    assert analysis_summary["model_name"] == (
        model_package["model_name"]
    )

    assert analysis_summary["model_version"] == (
        model_package["model_version"]
    )

    assert analysis_summary[
        "decision_threshold"
    ] == pytest.approx(
        model_package["threshold"]
    )

    assert analysis_summary["input_source"] == (
        "synthetic_test_data.csv"
    )


# R08 - UTC timestamp validation

def test_utc_timestamp(analysis_summary):
    """Verify that timestamps are timezone-aware and UTC."""

    timestamp = datetime.fromisoformat(
        analysis_summary["analysis_timestamp"]
    )

    assert timestamp.tzinfo is not None

    assert timestamp.utcoffset() == timedelta(0)


# ==================================================
# 3. Report Generation Tests
# ==================================================

# R09 - Output directory creation

def test_output_directory_creation(
    exported_reports,
    tmp_path
):
    """Verify automatic creation of the report directory."""

    assert (tmp_path / "reports").is_dir()


# R10 - Detection report creation

def test_detection_report_creation(exported_reports):
    """Verify that the detection CSV report is created."""

    report_path = exported_reports["detection_report"]

    assert report_path.is_file()
    assert report_path.suffix == ".csv"
    assert report_path.stat().st_size > 0


# R11 - Security alerts creation

def test_security_alerts_creation(exported_reports):
    """Verify that the security alerts CSV is created."""

    report_path = exported_reports["security_alerts"]

    assert report_path.is_file()
    assert report_path.suffix == ".csv"
    assert report_path.stat().st_size > 0


# R12 - JSON summary creation

def test_json_summary_creation(exported_reports):
    """Verify that the JSON analysis summary is created."""

    report_path = exported_reports["analysis_summary"]

    assert report_path.is_file()
    assert report_path.suffix == ".json"
    assert report_path.stat().st_size > 0


# ==================================================
# 4. Report Content Validation
# ==================================================

# R13 - Detection report record count

def test_detection_report_record_count(
    exported_reports,
    detection_results
):
    """Verify that the detection report contains all events."""

    report = pd.read_csv(
        exported_reports["detection_report"]
    )

    assert len(report) == len(detection_results)

    assert report["event_id"].tolist() == (
        detection_results["event_id"].tolist()
    )


# R14 - Suspicious events filtering

def test_suspicious_events_filtering(
    exported_reports
):
    """Verify that the alerts report contains only alerts."""

    alerts = pd.read_csv(
        exported_reports["security_alerts"]
    )

    assert len(alerts) == 2

    assert (alerts["prediction"] == 1).all()

    assert (
        alerts["security_alert"] == "ALERT"
    ).all()

    assert set(alerts["event_id"]) == {
        "AUTH-TEST-002",
        "AUTH-TEST-004"
    }


# R15 - Security alerts sorting

def test_security_alerts_sorting(exported_reports):
    """Verify that higher-risk events appear first."""

    alerts = pd.read_csv(
        exported_reports["security_alerts"]
    )

    assert alerts[
        "malicious_probability"
    ].is_monotonic_decreasing

    assert alerts.iloc[0]["event_id"] == (
        "AUTH-TEST-004"
    )


# R16 - JSON content validation

def test_json_content_validation(
    exported_reports,
    analysis_summary
):
    """Verify that exported JSON preserves summary content."""

    report_path = exported_reports["analysis_summary"]

    with report_path.open(
        "r",
        encoding="utf-8"
    ) as file:

        exported_summary = json.load(file)

    assert exported_summary == analysis_summary


# R17 - Unique report filenames

def test_unique_report_filenames(
    detection_results,
    analysis_summary,
    tmp_path
):
    """Verify that repeated exports do not overwrite reports."""

    first_export = export_reports(
        detection_results,
        analysis_summary,
        tmp_path
    )

    second_export = export_reports(
        detection_results,
        analysis_summary,
        tmp_path
    )

    for report_type in first_export:

        assert first_export[report_type] != (
            second_export[report_type]
        )

        assert first_export[report_type].is_file()

        assert second_export[report_type].is_file()

    assert len(list(tmp_path.glob("*.csv"))) == 4
    assert len(list(tmp_path.glob("*.json"))) == 2


# ==================================================
# 5. Security and Edge Case Tests
# ==================================================

# R18 - CSV formula injection mitigation

def test_csv_formula_injection_mitigation(
    detection_results,
    analysis_summary,
    tmp_path
):
    """Verify that formula-like cell values are escaped."""

    data = detection_results.copy(deep=True)

    formula_like_values = [
        "=1+1",
        "+1+1",
        "-1+1",
        "@SUM(1,1)"
    ]

    data["event_id"] = formula_like_values

    reports = export_reports(
        data,
        analysis_summary,
        tmp_path
    )

    report = pd.read_csv(
        reports["detection_report"],
        dtype=str,
        keep_default_na=False
    )

    expected_values = [
        "'" + value
        for value in formula_like_values
    ]

    assert report["event_id"].tolist() == (
        expected_values
    )

    # Verify that the original input remains unchanged.

    assert data["event_id"].tolist() == (
        formula_like_values
    )


# R19 - Empty security alerts handling

def test_empty_security_alerts(
    detection_results,
    model_package,
    tmp_path
):
    """Verify reporting when no suspicious events exist."""

    normal_results = detection_results.loc[
        detection_results["prediction"] == 0
    ].copy()

    summary = generate_summary(
        normal_results,
        model_package,
        "normal_events.csv"
    )

    reports = export_reports(
        normal_results,
        summary,
        tmp_path
    )

    alerts = pd.read_csv(
        reports["security_alerts"]
    )

    assert summary["total_events"] == 2
    assert summary["normal_events"] == 2
    assert summary["suspicious_events"] == 0

    assert summary[
        "alert_rate_percentage"
    ] == pytest.approx(0.0)

    assert alerts.empty

    assert list(alerts.columns) == (
        list(normal_results.columns)
    )
