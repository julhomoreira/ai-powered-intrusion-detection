"""
Synthetic Authentication Dataset Generator

Project: AI-Powered Intrusion Detection
Author: Julho César Moreira de Oliveira

This script generates synthetic authentication events
for supervised machine learning experiments.
"""

from pathlib import Path

import numpy as np
import pandas as pd


# Project configuration

RANDOM_SEED = 42
NORMAL_RECORDS = 9000
MALICIOUS_RECORDS = 1000

rng = np.random.default_rng(RANDOM_SEED)


def generate_events(n_records, malicious=False):
    """Generate synthetic authentication events."""

    if malicious:
        attempts = rng.integers(1, 61, n_records)
        failure_rate = rng.beta(5, 2, n_records)
        unknown_ip = rng.binomial(1, 0.65, n_records)
        unknown_device = rng.binomial(1, 0.70, n_records)
        mfa = rng.binomial(1, 0.35, n_records)
        duration = rng.lognormal(4.5, 1.3, n_records)
        transferred = rng.lognormal(10, 2, n_records)
    else:
        attempts = rng.integers(1, 21, n_records)
        failure_rate = rng.beta(2, 8, n_records)
        unknown_ip = rng.binomial(1, 0.15, n_records)
        unknown_device = rng.binomial(1, 0.20, n_records)
        mfa = rng.binomial(1, 0.80, n_records)
        duration = rng.lognormal(6, 1.2, n_records)
        transferred = rng.lognormal(11, 1.8, n_records)

    failed_logins = rng.binomial(attempts, failure_rate)

    return pd.DataFrame({
        "login_hour": rng.integers(0, 24, n_records),
        "login_attempts": attempts,
        "failed_logins": failed_logins,
        "unknown_ip": unknown_ip,
        "unknown_device": unknown_device,
        "mfa_enabled": mfa,
        "session_duration": duration.astype(int),
        "bytes_transferred": transferred.astype(int),
        "label": int(malicious)
    })


def main():
    """Generate, validate and save the dataset."""

    normal_data = generate_events(NORMAL_RECORDS)

    malicious_data = generate_events(
        MALICIOUS_RECORDS,
        malicious=True
    )

    dataset = pd.concat(
        [normal_data, malicious_data],
        ignore_index=True
    )

    # Shuffle authentication events

    dataset = dataset.sample(
        frac=1,
        random_state=RANDOM_SEED
    ).reset_index(drop=True)

    # Generate unique event identifiers

    dataset.insert(
        0,
        "event_id",
        [f"AUTH-{i:06d}" for i in range(1, len(dataset) + 1)]
    )

    # Validate dataset integrity

    assert len(dataset) == 10000
    assert dataset["event_id"].is_unique
    assert dataset.isna().sum().sum() == 0
    assert (dataset["failed_logins"] <=
            dataset["login_attempts"]).all()

    # Define the output path

    project_root = Path(__file__).resolve().parents[1]

    output_path = (
        project_root / "data" / "raw"
        / "authentication_logs.csv"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Export dataset

    dataset.to_csv(output_path, index=False)

    # Display generation summary

    print("=" * 50)
    print("AUTHENTICATION DATASET GENERATOR")
    print("=" * 50)

    print(f"Total records: {len(dataset)}")
    print(f"Total columns: {len(dataset.columns)}")
    print(f"Missing values: {dataset.isna().sum().sum()}")
    print(f"Duplicate event IDs: "
          f"{dataset['event_id'].duplicated().sum()}")

    print("\nClass distribution:")
    print(dataset["label"].value_counts().sort_index())

    print("\nDataset saved to:")
    print(output_path)

    print("\nDataset generated successfully!")


if __name__ == "__main__":
    main()