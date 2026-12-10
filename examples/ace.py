"""Fit the ACE interaction using the published 2 × 2 covariance archive."""

import argparse
import hashlib
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

from genma import fit_re_mle
from genma.simulation import C_INT, load_covariance_bank

URL = (
    "https://raw.githubusercontent.com/shanelindsay/single-correlation-variance/"
    "7d3ad8e83033980650e38d91d7e41d3714de16e9/data/matrices.csv"
)
SHA256 = "dafdb90a4f9170d2ee5dbaffd180d63a1fd2b9a4741767a0a32ccb4dd50f4fb5"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, help="Local copy of the pinned matrices.csv")
    args = parser.parse_args()
    if args.csv:
        data = args.csv.read_bytes()
    else:
        with urlopen(URL, timeout=30) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Expected the pinned matrices.csv. See docs/data.md for the source.")

    archive = pd.read_csv(BytesIO(data))
    ace = archive.loc[
        (archive["source"] == "ACE") & (archive["outcome"] == "LiftOffLatency")
    ]
    if len(ace) != 18 or not ace["sample"].is_unique:
        raise ValueError("Expected one lift-off latency contrast per ACE laboratory.")

    # The bank normalises each matrix to unit RMS outcome SD. Keep the lab
    # summaries in the same order and check that no matrix was excluded.
    matrices = load_covariance_bank(BytesIO(ace.to_csv(index=False).encode()))
    if len(matrices) != len(ace):
        raise ValueError("At least one ACE covariance matrix could not be reconstructed.")
    cells = ["a1b1", "a1b2", "a2b1", "a2b2"]
    means = ace[[f"mean_{cell}" for cell in cells]].to_numpy()
    sds = ace[[f"sd_{cell}" for cell in cells]].to_numpy()
    contrast_ms = means @ C_INT
    rms_sd = np.sqrt(np.mean(sds**2, axis=1))
    khat = np.array([m["true_kappa_2x2"] for m in matrices])
    n = ace["n"].to_numpy()
    studies = pd.DataFrame({
        "design": "within_2x2",
        "n_eff": n,
        "df": n - 1,
        "t": contrast_ms * np.sqrt(n) / (khat * rms_sd),
        "khat": khat,
    })
    fit = fit_re_mle(studies)
    print(f"ACE laboratories: {len(studies)}")
    print(f"Mean interaction in outcome SDs: {fit['mu_hat']:.4f}")
    print(f"Estimated median error ratio: {fit['within_2x2_median_kappa']:.3f}")


if __name__ == "__main__":
    main()
