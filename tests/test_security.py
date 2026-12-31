"""
Security and Model Integrity Tests

Automated tests for cryptographic hashing,
model integrity verification and secure loading.

Project: AI-Powered Intrusion Detection
Author: Julho Cesar Moreira de Oliveira
Version: 1.0.0
"""

import hashlib

import pytest

from src import detect_intrusion as engine

from src.detect_intrusion import (
    calculate_sha256,
    verify_model_integrity
)


# ==================================================
# 1. Reusable Security Test Fixture
# ==================================================

@pytest.fixture
def model_artifacts(tmp_path):
    """Create temporary model and checksum files."""

    model_path = tmp_path / "test_model.joblib"
    checksum_path = tmp_path / "model_sha256.txt"

    model_content = b"Synthetic model artifact for security testing."

    model_path.write_bytes(model_content)

    expected_hash = hashlib.sha256(
        model_content
    ).hexdigest()

    checksum_path.write_text(
        expected_hash,
        encoding="utf-8"
    )

    return model_path, checksum_path


# ==================================================
# 2. SHA-256 Calculation Tests
# ==================================================

# S01 - SHA-256 calculation

def test_sha256_calculation(tmp_path):
    """Verify SHA-256 against a known reference hash."""

    test_file = tmp_path / "reference.txt"

    test_file.write_bytes(b"abc")

    expected_hash = (
        "ba7816bf8f01cfea414140de5dae2223"
        "b00361a396177a9cb410ff61f20015ad"
    )

    actual_hash = calculate_sha256(test_file)

    assert actual_hash == expected_hash
    assert len(actual_hash) == 64


# S02 - Consistent checksum

def test_consistent_checksum(model_artifacts):
    """Verify that unchanged files produce identical hashes."""

    model_path, _ = model_artifacts

    first_hash = calculate_sha256(model_path)
    second_hash = calculate_sha256(model_path)

    assert first_hash == second_hash


# S03 - Modified file checksum

def test_modified_file_checksum(model_artifacts):
    """Verify that modifying a file changes its checksum."""

    model_path, _ = model_artifacts

    original_hash = calculate_sha256(model_path)

    model_path.write_bytes(
        b"Modified synthetic model content."
    )

    modified_hash = calculate_sha256(model_path)

    assert original_hash != modified_hash


# ==================================================
# 3. Model Integrity Verification Tests
# ==================================================

# S04 - Valid model integrity

def test_valid_model_integrity(model_artifacts):
    """Verify that an unchanged model passes verification."""

    model_path, checksum_path = model_artifacts

    result = verify_model_integrity(
        model_path,
        checksum_path
    )

    assert result is True


# S05 - Tampered model

def test_tampered_model(model_artifacts):
    """Verify that modified model artifacts are rejected."""

    model_path, checksum_path = model_artifacts

    model_path.write_bytes(
        b"Tampered synthetic model artifact."
    )

    with pytest.raises(
        ValueError,
        match="Model integrity verification failed"
    ):
        verify_model_integrity(
            model_path,
            checksum_path
        )


# S06 - Missing model file

def test_missing_model_file(model_artifacts):
    """Verify that missing model files are rejected."""

    model_path, checksum_path = model_artifacts

    model_path.unlink()

    with pytest.raises(
        FileNotFoundError,
        match="Model file not found"
    ):
        verify_model_integrity(
            model_path,
            checksum_path
        )


# S07 - Missing checksum file

def test_missing_checksum_file(model_artifacts):
    """Verify that missing checksum files are rejected."""

    model_path, checksum_path = model_artifacts

    checksum_path.unlink()

    with pytest.raises(
        FileNotFoundError,
        match="Checksum file not found"
    ):
        verify_model_integrity(
            model_path,
            checksum_path
        )


# S08 - Empty checksum file

def test_empty_checksum_file(model_artifacts):
    """Verify that empty checksum files are rejected."""

    model_path, checksum_path = model_artifacts

    checksum_path.write_text(
        "",
        encoding="utf-8"
    )

    with pytest.raises(
        ValueError,
        match="Checksum file is empty"
    ):
        verify_model_integrity(
            model_path,
            checksum_path
        )


# S09 - Invalid checksum length

def test_invalid_checksum_length(model_artifacts):
    """Verify that malformed checksum lengths are rejected."""

    model_path, checksum_path = model_artifacts

    checksum_path.write_text(
        "123456789",
        encoding="utf-8"
    )

    with pytest.raises(
        ValueError,
        match="Invalid SHA-256 checksum"
    ):
        verify_model_integrity(
            model_path,
            checksum_path
        )


# S10 - Invalid checksum characters

def test_invalid_checksum_characters(model_artifacts):
    """Verify that non-hexadecimal checksums are rejected."""

    model_path, checksum_path = model_artifacts

    checksum_path.write_text(
        "z" * 64,
        encoding="utf-8"
    )

    with pytest.raises(
        ValueError,
        match="Invalid SHA-256 checksum"
    ):
        verify_model_integrity(
            model_path,
            checksum_path
        )


# S11 - Uppercase checksum

def test_uppercase_checksum(model_artifacts):
    """Verify that uppercase hexadecimal checksums are accepted."""

    model_path, checksum_path = model_artifacts

    expected_hash = calculate_sha256(model_path)

    checksum_path.write_text(
        expected_hash.upper(),
        encoding="utf-8"
    )

    assert verify_model_integrity(
        model_path,
        checksum_path
    ) is True


# S12 - Checksum with filename

def test_checksum_with_filename(model_artifacts):
    """Verify support for standard checksum file formatting."""

    model_path, checksum_path = model_artifacts

    expected_hash = calculate_sha256(model_path)

    checksum_path.write_text(
        f"{expected_hash}  {model_path.name}\n",
        encoding="utf-8"
    )

    assert verify_model_integrity(
        model_path,
        checksum_path
    ) is True


# ==================================================
# 4. Secure Model Loading Tests
# ==================================================

# S13 - Prevent unsafe model loading

def test_prevent_loading_tampered_model(
    model_artifacts,
    monkeypatch
):
    """Verify that failed integrity checks prevent deserialization."""

    model_path, checksum_path = model_artifacts

    model_path.write_bytes(
        b"Tampered model content."
    )

    monkeypatch.setattr(
        engine,
        "MODEL_PATH",
        model_path
    )

    monkeypatch.setattr(
        engine,
        "CHECKSUM_PATH",
        checksum_path
    )

    def forbidden_model_loading(*args, **kwargs):
        pytest.fail(
            "Model loading must not occur after "
            "an integrity verification failure."
        )

    monkeypatch.setattr(
        engine.joblib,
        "load",
        forbidden_model_loading
    )

    with pytest.raises(
        ValueError,
        match="Model integrity verification failed"
    ):
        engine.load_model()
