
# AI-Powered Intrusion Detection

![Python](https://img.shields.io/badge/Python-3.14-blue)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Random%20Forest-orange)
![Cybersecurity](https://img.shields.io/badge/Cybersecurity-Intrusion%20Detection-red)
![Tests](https://img.shields.io/badge/Tests-70%20Passed-brightgreen)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)
![Dataset](https://img.shields.io/badge/Dataset-Synthetic-lightgrey)

## 1. Project Overview

AI-Powered Intrusion Detection is an educational cybersecurity
project that applies supervised machine learning to authentication
event analysis and suspicious activity detection.

The system analyses authentication behaviour, identifies potentially
malicious events, generates security alerts and produces structured
reports to support security investigations.

This project combines Artificial Intelligence, Machine Learning,
Cybersecurity, Digital Forensics, Data Engineering and Secure
Software Development.

It was developed as a practical portfolio project alongside my
postgraduate studies in Cybersecurity at Universidade Potiguar
(UNP), Brazil.

---

## 2. Security Problem

Organisations generate large volumes of authentication logs every
day. Manually analysing these records can be time-consuming and
inefficient.

Suspicious authentication behaviour may include:

- Excessive login attempts.
- Repeated authentication failures.
- Authentication from unknown IP addresses.
- Authentication from unknown devices.
- Unusual authentication hours.
- Authentication without multi-factor authentication.
- Potential brute-force and credential-based attacks.

This project explores how machine learning can support security
analysts by automatically identifying suspicious authentication
patterns and prioritising events for further investigation.

---

## 3. Project Objectives

- Generate a synthetic authentication dataset.
- Perform exploratory data analysis.
- Develop a reproducible data preprocessing pipeline.
- Train and compare machine learning classifiers.
- Optimise model hyperparameters and decision thresholds.
- Evaluate detection performance using multiple metrics.
- Implement a command-line intrusion detection application.
- Verify model integrity using SHA-256.
- Generate structured security alerts and reports.
- Implement automated software and security testing.
- Document the complete development lifecycle.

---

## 4. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Application development |
| Pandas | Data processing and analysis |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning |
| Jupyter Notebook | Experimentation and analysis |
| Joblib | Model persistence |
| Matplotlib | Data visualisation |
| SHA-256 | Model integrity verification |
| Pytest | Automated testing |
| CSV and JSON | Structured security reporting |
| Git and GitHub | Version control |
| Visual Studio Code | Development environment |

---

## 5. System Architecture

```mermaid
flowchart TD
    A[Authentication Logs] --> B[Input Validation]
    B --> C{Valid Input?}
    C -->|No| D[Reject Input]
    C -->|Yes| E[Feature Engineering]

    F[Saved Random Forest Model] --> G[SHA-256 Verification]
    G --> H{Integrity Valid?}
    H -->|No| I[Block Model Loading]
    H -->|Yes| J[Load Trusted Model]

    E --> K[Machine Learning Inference]
    J --> K

    K --> L[Malicious Probability]
    L --> M{Probability >= 0.35}

    M -->|Yes| N[Suspicious Event]
    M -->|No| O[Normal Event]

    N --> P[Security Reporting]
    O --> P

    P --> Q[Detection Report CSV]
    P --> R[Security Alerts CSV]
    P --> S[Analysis Summary JSON]
```

The application validates authentication data and verifies model
integrity before performing machine learning inference.

Suspicious events are prioritised according to their estimated
malicious probability.

---

## 6. Dataset

The dataset was generated specifically for this educational project.

It contains synthetic authentication events and does not include
real user credentials, personal information or production logs.

### Dataset Characteristics

| Metric | Value |
|---|---:|
| Total authentication events | 10,000 |
| Normal events | 9,000 |
| Malicious events | 1,000 |
| Original columns | 10 |
| Missing values | 0 |
| Duplicate event identifiers | 0 |

### Class Distribution

| Classification | Records | Percentage |
|---|---:|---:|
| Normal | 9,000 | 90% |
| Malicious | 1,000 | 10% |

The dataset includes class imbalance to demonstrate the importance
of evaluating detection performance beyond accuracy alone.

### Original Dataset Features

| Feature | Description |
|---|---|
| event_id | Unique authentication event identifier |
| login_hour | Authentication hour |
| login_attempts | Total authentication attempts |
| failed_logins | Number of failed authentication attempts |
| unknown_ip | Unknown IP address indicator |
| unknown_device | Unknown device indicator |
| mfa_enabled | Multi-factor authentication indicator |
| session_duration | Session duration |
| bytes_transferred | Amount of transferred data |
| label | Target classification |

### Dataset Visualisation

![Class Distribution](images/class_distribution.png)

*Figure 1 — Distribution of normal and malicious authentication events.*

![Correlation Heatmap](images/correlation_heatmap.png)

*Figure 2 — Correlation analysis of authentication dataset features.*

---

## 7. Data Preprocessing and Feature Engineering

The preprocessing stage prepares authentication records for
machine learning.

The following operations were performed:

- Missing value analysis.
- Duplicate event identifier verification.
- Feature selection.
- Removal of non-predictive identifiers.
- Removal of post-authentication features.
- Feature engineering.
- Stratified dataset splitting.
- Dataset overlap verification.

### Feature Engineering

A new feature named `failure_rate` was created:

Failure Rate = Failed Logins / Total Login Attempts

The features `session_duration` and `bytes_transferred` were
excluded because they may not be available at the time of an
authentication decision.

### Final Predictive Features

1. login_hour
2. login_attempts
3. failed_logins
4. unknown_ip
5. unknown_device
6. mfa_enabled
7. failure_rate

### Dataset Splitting

| Dataset | Records | Percentage |
|---|---:|---:|
| Training | 7,000 | 70% |
| Validation | 1,500 | 15% |
| Testing | 1,500 | 15% |

Stratified splitting preserved the original class distribution
across the three datasets.


### Dataset Partitioning

![Dataset Partition](images/dataset_partition.png)

*Figure 3 — Stratified training, validation and testing dataset partitioning.*
---

## 8. Machine Learning Development

The project evaluated the following supervised classification
approaches:

- Dummy Classifier.
- Decision Tree Classifier.
- Random Forest Classifier.

The Dummy Classifier was used as a baseline to demonstrate why
accuracy alone is insufficient for evaluating an imbalanced
cybersecurity dataset.

The Random Forest classifier was selected and optimised using
validation data.

### Final Model Configuration

| Parameter | Value |
|---|---|
| Model | Optimised Random Forest |
| Model version | 1.0.0 |
| Learning approach | Supervised Learning |
| Task | Binary Classification |
| Decision threshold | 0.35 |
| Predictive features | 7 |
| Normal class | 0 |
| Malicious class | 1 |

### Decision Threshold

The default classification threshold was adjusted to improve
suspicious event detection.

- Probability below 0.35: Normal.
- Probability equal to or above 0.35: Malicious prediction.

Model predictions represent indicators for investigation rather
than confirmed security incidents.


### Model Performance Comparison

![Model Comparison](images/model_performance_comparison.png)

*Figure 4 — Performance comparison of the evaluated machine learning classifiers.*

### Decision Threshold Optimisation

![Threshold Optimisation](images/threshold_optimisation.png)

*Figure 5 — Evaluation of classification performance across different decision thresholds.*

### Random Forest Feature Importance

![Feature Importance](images/random_forest_feature_importance.png)

*Figure 6 — Relative feature importance within the Random Forest classifier.*
---

## 9. Model Performance

### Final Test Set Results

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 98.07% |
| Precision | 92.91% |
| Recall | 87.33% |
| F1-Score | 90.03% |
| ROC-AUC | 98.55% |
| Average Precision | 95.93% |
| False Positive Rate | 0.74% |
| False Negative Rate | 12.67% |

### Confusion Matrix

| Actual / Predicted | Normal | Malicious |
|---|---:|---:|
| Normal | 1,340 | 10 |
| Malicious | 19 | 131 |

The final model correctly classified 131 out of 150 malicious
authentication events in the synthetic test dataset.

The remaining 19 malicious events were false negatives,
highlighting the importance of continuous monitoring and
additional security controls.

### Security Interpretation

- True Positives: 131 suspicious events correctly detected.
- True Negatives: 1,340 normal events correctly classified.
- False Positives: 10 normal events incorrectly flagged.
- False Negatives: 19 malicious events not detected.

The model demonstrates promising performance within the
synthetic dataset. These results should not be interpreted
as evidence of equivalent performance in production environments.


### Final Test Set Confusion Matrix

![Final Confusion Matrix](images/final_test_confusion_matrix.png)

*Figure 7 — Classification results on the synthetic holdout test dataset.*

### ROC Curve Analysis

![ROC Curves](images/roc_curves.png)

*Figure 8 — Receiver Operating Characteristic analysis of the evaluated classifiers.*

### Validation vs Test Performance

| Metric | Validation | Test | Difference (pp) |
|---|---:|---:|---:|
| Accuracy | 98.53% | 98.07% | -0.47 |
| Precision | 95.71% | 92.91% | -2.81 |
| Recall | 89.33% | 87.33% | -2.00 |
| F1-Score | 92.41% | 90.03% | -2.38 |

![Validation vs Test Performance](images/validation_vs_test_performance.png)

The results demonstrate relatively consistent performance
between the validation and internal synthetic test datasets.

However, external validation using real-world authentication
logs is required before considering production deployment.

---

## 10. Security Controls

The application incorporates several defensive programming
and cybersecurity controls.

### Model Integrity Verification

SHA-256 is used to calculate and verify the checksum of the
saved machine learning model.

If the integrity verification fails, the application blocks
model loading.

This mechanism helps detect unexpected modifications when the
reference checksum remains trustworthy.

### Trusted Model Loading

Model integrity verification is performed before Joblib
deserialization.

Only trusted model artifacts should be loaded. A matching
checksum alone does not establish model authenticity.

### Input Validation

The application validates:

- Required authentication features.
- Numeric data types.
- Missing and non-finite values.
- Integer-based authentication inputs.
- Authentication hour boundaries.
- Positive login attempt counts.
- Failed login attempt consistency.
- Binary security indicators.
- Expected machine learning feature order.

### CSV Formula Injection Mitigation

Formula-like string values are escaped before CSV export
to reduce the risk of spreadsheet formula interpretation.

This is a partial mitigation and does not guarantee protection
across all spreadsheet applications or input scenarios.

### Security Logging

The application records important operational events,
including model verification, input validation, detection
execution and report generation.

### Report Management

Generated reports use UTC timestamps and unique run identifiers
to reduce the risk of accidental file overwriting.

---

## 11. Project Structure

```text
ai-powered-intrusion-detection/
|
|-- data/
|   |-- raw/
|   |-- processed/
|   `-- samples/
|
|-- docs/
|-- images/
|
|-- models/
|   |-- intrusion_detection_model.joblib
|   |-- model_metadata.json
|   `-- model_sha256.txt
|
|-- notebooks/
|   |-- 01_data_exploration.ipynb
|   |-- 02_data_preprocessing.ipynb
|   `-- 03_model_training.ipynb
|
|-- src/
|   |-- generate_dataset.py
|   `-- detect_intrusion.py
|
|-- tests/
|   |-- test_validation.py
|   |-- test_security.py
|   |-- test_detection.py
|   `-- test_reporting.py
|
|-- .gitignore
|-- LICENSE
|-- pytest.ini
|-- requirements.txt
`-- README.md
```

The `reports/` directory is generated automatically during
application execution and is excluded from version control.

---

## 12. Installation

### Clone the Repository

```bash
git clone https://github.com/julhomoreira/ai-powered-intrusion-detection.git
cd ai-powered-intrusion-detection
```

### Create a Virtual Environment

```bash
python -m venv .venv
```

### Activate the Environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
source .venv/bin/activate
```

### Install Dependencies

```bash
python -m pip install -r requirements.txt
```

The project was developed and tested using Python 3.14.2
on Windows.

---

## 13. Application Usage

### Display Available Commands

```bash
python src/detect_intrusion.py --help
```

### Run Demonstration Mode

```bash
python src/detect_intrusion.py --demo
```

### Analyse Authentication Logs

```bash
python src/detect_intrusion.py --input data/samples/sample_authentication_logs.csv
```

### Specify a Custom Output Directory

```bash
python src/detect_intrusion.py --input data/samples/sample_authentication_logs.csv --output reports/custom
```

### Display Application Version

```bash
python src/detect_intrusion.py --version
```


### Application Execution

![Intrusion Detection Execution](images/intrusion_detection_execution.png)

*Figure 9 — Execution of the AI-powered intrusion detection application using synthetic authentication logs.*
---

## 14. Security Reporting

The application generates three structured security reports.

### Detection Report

Contains authentication records and their corresponding
machine learning predictions.

### Security Alerts Report

Contains suspicious authentication events only, sorted by
malicious probability in descending order.

### Analysis Summary

A JSON report containing:

- Analysis timestamp.
- Application version.
- Model name and version.
- Decision threshold.
- Input source.
- Total authentication events.
- Normal authentication events.
- Suspicious authentication events.
- Alert rate.
- Highest malicious probability.
- Investigation disclaimer.

### Sample Analysis Results

The demonstration CSV contains 10 synthetic authentication events.

| Metric | Result |
|---|---:|
| Total events | 10 |
| Normal predictions | 5 |
| Suspicious predictions | 5 |
| Alert rate | 50% |

The alert rate represents the proportion of flagged events,
not the accuracy of the model.

---

## 15. Automated Software Testing

The project includes 70 automated tests implemented using Pytest.

| Testing Module | Passed Tests |
|---|---:|
| Input Validation | 18 |
| Security and Model Integrity | 13 |
| Machine Learning Detection | 20 |
| Security Reporting | 19 |
| **Total** | **70** |

### Testing Results

- Passed: 70
- Failed: 0
- Test pass rate: 100%

### Testing Evidence

![Automated Testing Results](images/automated_testing_results.png)

### Run All Tests

```bash
python -m pytest -v
```

### Generate JUnit XML Results

```bash
python -m pytest -v --junitxml=docs/automated_test_results.xml
```

The automated testing suite covers functional behaviour,
input validation, cryptographic hashing, model integrity,
decision threshold boundaries and report generation.

A 100% test pass rate does not imply 100% code coverage
or the absence of security vulnerabilities.


### Testing Evidence

![Automated Testing Results](images/automated_testing_results.png)

*Figure 10 — Successful execution of all 70 automated software tests.*
---

## 16. Security Operations Centre Applications

This project demonstrates concepts relevant to Security
Operations Centre environments, including:

- Authentication log analysis.
- Suspicious behaviour identification.
- Security alert generation.
- Alert prioritisation.
- Machine learning-assisted detection.
- Security event reporting.
- Digital integrity verification.
- Defensive programming.
- Investigation support.

The application is intended as an educational prototype
rather than a replacement for production SIEM, IDS,
EDR or XDR platforms.

---

## 17. Project Limitations

- The model was trained using synthetic authentication data.
- The dataset does not represent all real-world attack patterns.
- Initial exploratory analysis was performed before dataset splitting.
- The test set is an internal synthetic holdout, not external validation.
- False positives and false negatives remain possible.
- Model probability estimates may not be calibrated.
- The application does not provide real-time network monitoring.
- The application does not perform automated incident containment.
- SHA-256 verification depends on a trusted reference checksum.
- CSV injection mitigation does not cover every possible scenario.
- Production scalability and adversarial robustness were not evaluated.
- Automated test coverage has not been measured.

The project should be considered an educational proof of concept.

---

## 18. Future Improvements

Potential improvements include:

- Evaluation using public cybersecurity datasets.
- Integration with real authentication logs.
- SIEM integration with Splunk or Elastic Security.
- Real-time authentication event processing.
- REST API development.
- Interactive security monitoring dashboard.
- Explainable Artificial Intelligence using SHAP.
- Model drift monitoring.
- Probability calibration.
- Adversarial machine learning evaluation.
- Digitally signed model artifacts.
- Docker containerisation.
- GitHub Actions CI/CD integration.
- Automated code coverage reporting.
- Expanded security and performance testing.

---

## 19. Learning Outcomes

This project provided practical experience in:

- Artificial Intelligence.
- Supervised Machine Learning.
- Cybersecurity Analytics.
- Intrusion Detection.
- Authentication Behaviour Analysis.
- Data Engineering.
- Feature Engineering.
- Model Evaluation and Optimisation.
- Digital Forensics and Data Integrity.
- Secure Software Development.
- Automated Software Testing.
- Security Reporting.
- Technical Documentation.
- Version Control.

---

## Technical Evidence

### Development Notebooks

- [Exploratory Data Analysis](notebooks/01_data_exploration.ipynb)
- [Data Preprocessing](notebooks/02_data_preprocessing.ipynb)
- [Machine Learning Development](notebooks/03_model_training.ipynb)

### Evaluation Reports

- [Final Test Results](docs/final_test_results.csv)
- [Model Comparison](docs/model_comparison.csv)
- [Threshold Analysis](docs/threshold_analysis.csv)
- [Validation vs Test Results](docs/validation_vs_test.csv)
- [Automated Test Results - JUnit XML](docs/automated_test_results.xml)

### Additional Evidence

- [Visual Evidence and Charts](images/)
- [Automated Testing Suite](tests/)
- [Model Artifacts and Metadata](models/)
- [Application Source Code](src/)

---


## 20. References

- Scikit-learn Documentation:
  https://scikit-learn.org/stable/

- Python Documentation:
  https://docs.python.org/3/

- Pandas Documentation:
  https://pandas.pydata.org/docs/

- Pytest Documentation:
  https://docs.pytest.org/

- NIST Secure Hash Standard:
  https://csrc.nist.gov/pubs/fips/180-4/upd1/final

- OWASP CSV Injection:
  https://owasp.org/www-community/attacks/CSV_Injection

- Joblib Documentation:
  https://joblib.readthedocs.io/

---

## 21. Author

**Julho Cesar Moreira de Oliveira**

Computing and IT | Cybersecurity | Artificial Intelligence

GitHub: https://github.com/julhomoreira

Developed as part of my practical learning journey in
Artificial Intelligence and Cybersecurity.

---

## 22. License

See the LICENSE file for licensing information.

---

**Disclaimer:** This project is intended for educational,
research and portfolio purposes. Machine learning predictions
should support human security investigations and should not
be treated as confirmed security incidents.
