"""
AI-Powered Intrusion Detection Engine

A machine learning-based prototype for detecting
suspicious authentication activity.

Author: Julho Cesar Moreira de Oliveira
Version: 1.0.0

This application is intended for educational
and research purposes.
"""

import argparse
import hashlib
import hmac
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd


# ==================================================
# 1. Application Configuration
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "intrusion_detection_model.joblib"
)

CHECKSUM_PATH = (
    PROJECT_ROOT
    / "models"
    / "model_sha256.txt"
)

REPORT_PATH = PROJECT_ROOT / "reports"

APP_VERSION = "1.0.0"

REQUIRED_COLUMNS = [
    "login_hour",
    "login_attempts",
    "failed_logins",
    "unknown_ip",
    "unknown_device",
    "mfa_enabled"
]


# ==================================================
# 2. Logging Configuration
# ==================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)


# ==================================================
# 3. SHA-256 Checksum Calculation
# ==================================================

def calculate_sha256(file_path: Path) -> str:
    """Calculate the SHA-256 checksum of a file."""

    sha256_hash = hashlib.sha256()

    with file_path.open("rb") as file:

        for block in iter(
            lambda: file.read(65536),
            b""
        ):
            sha256_hash.update(block)

    return sha256_hash.hexdigest()


# ==================================================
# 4. Model Integrity Verification
# ==================================================

def verify_model_integrity(
    model_path: Path,
    checksum_path: Path
) -> bool:
    """Verify the model against its expected checksum."""

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    if not checksum_path.is_file():
        raise FileNotFoundError(
            f"Checksum file not found: {checksum_path}"
        )

    checksum_content = checksum_path.read_text(
        encoding="utf-8"
    ).split()

    if not checksum_content:
        raise ValueError("Checksum file is empty.")

    expected_hash = checksum_content[0].lower()

    if (
        len(expected_hash) != 64
        or any(
            char not in "0123456789abcdef"
            for char in expected_hash
        )
    ):
        raise ValueError("Invalid SHA-256 checksum.")

    actual_hash = calculate_sha256(model_path)

    if not hmac.compare_digest(
        expected_hash,
        actual_hash
    ):
        raise ValueError(
            "Model integrity verification failed."
        )

    logger.info(
        "Model integrity verification passed."
    )

    return True


# ==================================================
# 5. Model Loading
# ==================================================

def load_model() -> dict:
    """Verify and load the trusted model package."""

    verify_model_integrity(
        MODEL_PATH,
        CHECKSUM_PATH
    )

    # Only load trusted model artifacts.
    # A checksum alone does not establish authenticity.

    package = joblib.load(MODEL_PATH)

    required_keys = {
        "model",
        "model_name",
        "model_version",
        "features",
        "threshold",
        "class_labels"
    }

    if not isinstance(package, dict):
        raise ValueError("Invalid model package.")

    missing_keys = required_keys.difference(
        package.keys()
    )

    if missing_keys:
        raise ValueError(
            f"Missing model configuration: {missing_keys}"
        )

    model = package["model"]

    if not callable(
        getattr(model, "predict_proba", None)
    ):
        raise ValueError(
            "Model does not support probability prediction."
        )

    if list(model.feature_names_in_) != package["features"]:
        raise ValueError(
            "Model feature configuration mismatch."
        )

    if set(model.classes_) != {0, 1}:
        raise ValueError("Invalid model classes.")

    threshold = float(package["threshold"])

    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Invalid decision threshold.")

    logger.info(
        "Model loaded: %s",
        package["model_name"]
    )

    return package


# ==================================================
# 6. Authentication Input Validation
# ==================================================

def validate_input(data: pd.DataFrame) -> pd.DataFrame:
    """Validate authentication records before inference."""

    if not isinstance(data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if data.empty:
        raise ValueError("Authentication dataset is empty.")

    if data.columns.duplicated().any():
        raise ValueError("Duplicate column names detected.")

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    validated = data[REQUIRED_COLUMNS].copy()

    for column in REQUIRED_COLUMNS:

        validated[column] = pd.to_numeric(
            validated[column],
            errors="raise"
        )

    if validated.isna().any().any():
        raise ValueError("Missing values detected.")

    if not np.isfinite(
        validated.to_numpy(dtype=float)
    ).all():
        raise ValueError("Non-finite values detected.")

    if (validated % 1 != 0).any().any():
        raise ValueError("Input values must be integers.")

    if not validated["login_hour"].between(0, 23).all():
        raise ValueError(
            "Login hour must be between 0 and 23."
        )

    if (validated["login_attempts"] <= 0).any():
        raise ValueError(
            "Login attempts must be positive."
        )

    if (validated["failed_logins"] < 0).any():
        raise ValueError(
            "Failed logins cannot be negative."
        )

    if (
        validated["failed_logins"]
        > validated["login_attempts"]
    ).any():
        raise ValueError(
            "Failed logins cannot exceed total login attempts."
        )

    binary_columns = [
        "unknown_ip",
        "unknown_device",
        "mfa_enabled"
    ]

    for column in binary_columns:

        if not validated[column].isin([0, 1]).all():
            raise ValueError(
                f"{column} must contain only 0 or 1."
            )

    logger.info(
        "Input validation passed for %d records.",
        len(validated)
    )

    return validated


# ==================================================
# 7. Automated Feature Engineering
# ==================================================

def prepare_features(
    data: pd.DataFrame,
    features: list
) -> pd.DataFrame:
    """Validate and prepare authentication features."""

    prepared = validate_input(data)

    prepared["failure_rate"] = (
        prepared["failed_logins"]
        / prepared["login_attempts"]
    )

    missing_features = [
        feature
        for feature in features
        if feature not in prepared.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing model features: {missing_features}"
        )

    prepared = prepared[features]

    logger.info(
        "Feature engineering completed successfully."
    )

    return prepared


# ==================================================
# 8. Intrusion Classification
# ==================================================

def detect_intrusions(
    data: pd.DataFrame,
    package: dict
) -> pd.DataFrame:
    """Classify suspicious authentication activity."""

    model = package["model"]
    features = package["features"]
    threshold = float(package["threshold"])

    prepared = prepare_features(
        data,
        features
    )

    positive_index = list(
        model.classes_
    ).index(1)

    probabilities = model.predict_proba(
        prepared
    )[:, positive_index]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    results = data.copy()

    results["failure_rate"] = (
        prepared["failure_rate"].to_numpy()
    )

    results["malicious_probability"] = probabilities

    results["prediction"] = predictions

    results["classification"] = np.where(
        predictions == 1,
        "Malicious",
        "Normal"
    )

    results["security_alert"] = np.where(
        predictions == 1,
        "ALERT",
        "NORMAL"
    )

    logger.info(
        "Detection completed for %d records.",
        len(results)
    )

    return results


# ==================================================
# 9. Synthetic Authentication Test Events
# ==================================================

def create_sample_events() -> pd.DataFrame:
    """Create synthetic authentication events for testing."""

    return pd.DataFrame([
        {
            "event_id": "AUTH-DEMO-001",
            "login_hour": 10,
            "login_attempts": 5,
            "failed_logins": 1,
            "unknown_ip": 0,
            "unknown_device": 0,
            "mfa_enabled": 1
        },
        {
            "event_id": "AUTH-DEMO-002",
            "login_hour": 3,
            "login_attempts": 80,
            "failed_logins": 76,
            "unknown_ip": 1,
            "unknown_device": 1,
            "mfa_enabled": 0
        },
        {
            "event_id": "AUTH-DEMO-003",
            "login_hour": 22,
            "login_attempts": 15,
            "failed_logins": 8,
            "unknown_ip": 1,
            "unknown_device": 0,
            "mfa_enabled": 1
        }
    ])


# ==================================================
# 10. External CSV Loading
# ==================================================

def load_authentication_data(
    file_path: Path
) -> pd.DataFrame:
    """Load authentication records from a CSV file."""

    file_path = Path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError(
            f"Input file not found: {file_path}"
        )

    if file_path.suffix.lower() != ".csv":
        raise ValueError(
            "Only CSV files are supported."
        )

    data = pd.read_csv(
        file_path,
        encoding="utf-8-sig"
    )

    if data.empty:
        raise ValueError(
            "The input CSV contains no records."
        )

    logger.info(
        "Loaded %d authentication records.",
        len(data)
    )

    return data


# ==================================================
# 11. Detection Summary
# ==================================================

def generate_summary(
    results: pd.DataFrame,
    package: dict,
    source: str
) -> dict:
    """Generate a structured detection summary."""

    total_events = len(results)

    malicious_events = int(
        (results["prediction"] == 1).sum()
    )

    normal_events = int(
        (results["prediction"] == 0).sum()
    )

    alert_rate = (
        malicious_events / total_events * 100
        if total_events > 0
        else 0.0
    )

    return {
        "analysis_timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        "application_version": APP_VERSION,
        "model_name": package["model_name"],
        "model_version": package["model_version"],
        "decision_threshold": float(
            package["threshold"]
        ),
        "input_source": source,
        "total_events": total_events,
        "normal_events": normal_events,
        "suspicious_events": malicious_events,
        "alert_rate_percentage": round(
            alert_rate,
            2
        ),
        "highest_malicious_probability": round(
            float(
                results["malicious_probability"].max()
            ),
            4
        ),
        "disclaimer": (
            "Model predictions are indicators for "
            "investigation, not confirmed incidents."
        )
    }


# ==================================================
# 12. Security Report Export
# ==================================================

def export_reports(
    results: pd.DataFrame,
    summary: dict,
    output_dir: Path
) -> dict:
    """Export detection results and security alerts."""

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%d_%H%M%S")

    run_id = (
        f"{timestamp}_{uuid4().hex[:8]}"
    )

    detection_file = (
        output_dir
        / f"detection_report_{run_id}.csv"
    )

    alerts_file = (
        output_dir
        / f"security_alerts_{run_id}.csv"
    )

    summary_file = (
        output_dir
        / f"analysis_summary_{run_id}.json"
    )

    alerts = results[
        results["prediction"] == 1
    ].copy()

    alerts = alerts.sort_values(
        by="malicious_probability",
        ascending=False
    )

    # Mitigate spreadsheet formula injection in text fields.

    def safe_csv_value(value):

        if isinstance(value, str):

            if (
                value.lstrip().startswith(
                    ("=", "+", "-", "@")
                )
                or value.startswith(
                    ("\t", "\r", "\n")
                )
            ):
                return "'" + value

        return value

    safe_results = results.map(safe_csv_value)
    safe_alerts = alerts.map(safe_csv_value)

    safe_results.to_csv(
        detection_file,
        index=False,
        encoding="utf-8"
    )

    safe_alerts.to_csv(
        alerts_file,
        index=False,
        encoding="utf-8"
    )

    with summary_file.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False
        )

    logger.info(
        "Security reports exported successfully."
    )

    return {
        "detection_report": detection_file,
        "security_alerts": alerts_file,
        "analysis_summary": summary_file
    }


# ==================================================
# 13. Command Line Interface
# ==================================================

def parse_arguments() -> argparse.Namespace:
    """Configure command line arguments."""

    parser = argparse.ArgumentParser(
        description=(
            "AI-Powered Intrusion Detection Engine"
        )
    )

    parser.add_argument(
        "--input",
        type=Path,
        help="Path to an authentication CSV file."
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=REPORT_PATH,
        help="Directory for generated security reports."
    )

    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run the synthetic authentication demonstration."
    )

    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {APP_VERSION}"
    )

    args = parser.parse_args()

    if args.demo and args.input is not None:
        parser.error(
            "Use either --demo or --input, not both."
        )

    return args


# ==================================================
# 14. Console Output
# ==================================================

def display_results(
    results: pd.DataFrame,
    summary: dict
) -> None:
    """Display detection results and summary."""

    print("\nDETECTION RESULTS")
    print("=" * 60)

    display_columns = [
        "event_id",
        "failure_rate",
        "malicious_probability",
        "classification",
        "security_alert"
    ]

    available_columns = [
        column
        for column in display_columns
        if column in results.columns
    ]

    print(
        results[available_columns]
        .head(20)
        .to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}"
        )
    )

    if len(results) > 20:
        print(
            "\nShowing the first 20 records."
        )

    print("\nDETECTION SUMMARY")
    print("=" * 60)

    print(
        f"Total events analysed: "
        f"{summary['total_events']}"
    )

    print(
        f"Normal events: "
        f"{summary['normal_events']}"
    )

    print(
        f"Suspicious events: "
        f"{summary['suspicious_events']}"
    )

    print(
        f"Alert rate: "
        f"{summary['alert_rate_percentage']:.2f}%"
    )


# ==================================================
# 15. Main Application
# ==================================================

def main() -> int:
    """Execute the intrusion detection application."""

    args = parse_arguments()

    print("\nAI-POWERED INTRUSION DETECTION")
    print("=" * 60)

    try:

        package = load_model()

        print(f"Application version: {APP_VERSION}")
        print(f"Model: {package['model_name']}")
        print(f"Model version: {package['model_version']}")
        print(f"Threshold: {package['threshold']}")

        print("\nPredictive features:")

        for index, feature in enumerate(
            package["features"],
            start=1
        ):
            print(f"{index}. {feature}")

        if args.input is not None:

            data = load_authentication_data(
                args.input
            )

            source = args.input.name

        else:

            data = create_sample_events()

            source = "Synthetic demonstration"

        results = detect_intrusions(
            data,
            package
        )

        summary = generate_summary(
            results,
            package,
            source
        )

        display_results(
            results,
            summary
        )

        reports = export_reports(
            results,
            summary,
            args.output
        )

        print("\nGENERATED REPORTS")
        print("=" * 60)

        for report_name, report_file in reports.items():

            print(
                f"{report_name}: {report_file}"
            )

        print(
            "\nDetection completed successfully!"
        )

        return 0

    except Exception as error:

        logger.error(
            "Application execution failed: %s",
            error
        )

        return 1


if __name__ == "__main__":
    raise SystemExit(main())

