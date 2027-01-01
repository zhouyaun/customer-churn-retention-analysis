"""Download the public IBM Telco Customer Churn sample data.

Source repository: https://github.com/IBM/telco-customer-churn-on-icp4d
Raw CSV: https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv
The source repository is published under the Apache License 2.0.
The same sample is also mirrored on Kaggle (BlastChar, "Telco Customer Churn"),
where the licence is stated as "Data files © Original Authors"; this project
therefore attributes IBM, links to the source, and does not redistribute the
raw CSV in git (see .gitignore). Confirm the applicable terms before any
redistribution or commercial reuse.

Usage (from the project root):
    python src/download_data.py
"""
from __future__ import annotations

import csv
import hashlib
import io
import urllib.request
from pathlib import Path

URL = (
    "https://raw.githubusercontent.com/IBM/"
    "telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
)
EXPECTED_COLUMNS = [
    "customerID", "gender", "SeniorCitizen", "Partner", "Dependents",
    "tenure", "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling",
    "PaymentMethod", "MonthlyCharges", "TotalCharges", "Churn",
]
EXPECTED_ROWS = 7043
# SHA-256 of the file as downloaded and verified for this project (2027-01-01).
EXPECTED_SHA256 = "16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "Telco-Customer-Churn.csv"


def download(dest: Path = RAW_PATH) -> Path:
    """Download, validate schema/row count, and write the raw CSV."""
    print(f"Downloading {URL}")
    with urllib.request.urlopen(URL, timeout=60) as resp:  # noqa: S310 (fixed public URL)
        payload = resp.read()

    text = payload.decode("utf-8")
    reader = csv.reader(io.StringIO(text))
    header = next(reader)
    if header != EXPECTED_COLUMNS:
        raise ValueError(f"Unexpected columns: {header}")
    n_rows = sum(1 for _ in reader)
    if n_rows != EXPECTED_ROWS:
        raise ValueError(f"Expected {EXPECTED_ROWS} data rows, got {n_rows}")

    digest = hashlib.sha256(payload).hexdigest()
    print(f"Rows: {n_rows}, columns: {len(header)}")
    print(f"SHA-256: {digest}")
    if digest != EXPECTED_SHA256:
        print("WARNING: checksum differs from the version used in this project; "
              "results may differ slightly.")

    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(payload)
    print(f"Saved to {dest} ({len(payload) / 1024:.0f} KB)")
    return dest


if __name__ == "__main__":
    download()
