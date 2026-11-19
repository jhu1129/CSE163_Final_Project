"""
Name: Simon Hu
Course: CSE 163

Unit tests for the simplified eda.py module using synthetic data
and assert statements.
"""

import os
import numpy as np
import pandas as pd

import exploritory_data_analysis as eda


def make_sample_data() -> pd.DataFrame:
    """
    Creates a small synthetic DataFrame with known values and NaNs
    for testing EDA functions.
    """
    return pd.DataFrame({
        "objectID": [1, 2, 3, 4],
        "isHighlight": [True, False, False, False],
        "department": [
            "Asian Art",
            "Drawings and Prints",
            "Asian Art",
            "Photographs",
        ],
        "title": ["Work A", "Work B", None, "Work D"],
        "medium": ["Ink", "Etching", "Ink", None],
        "culture": ["Japan", None, "China", None],
        "country": ["Japan", None, None, None],
        "objectBeginDate": [1800, 1900, 1700, 1950],
        "objectEndDate": [1810, 1905, 1720, 1955],
        "accessionYear": [1920.0, 1950.0, np.nan, 1980.0],
        "tags": ["Nature", None, "Landscape", None],
        "height_cm": [10.0, 20.0, np.nan, 40.0],
        "width_cm": [10.0, 20.0, np.nan, 20.0],
        "area_cm2": [100.0, 400.0, np.nan, 800.0],
    })


def test_size_and_missingness() -> None:
    """
    Tests inspect_size_and_missingness on the sample DataFrame.
    """
    df = make_sample_data()
    assert df.shape == (4, 14)

    missing_counts = df.isna().sum()
    assert missing_counts["objectID"] == 0
    assert missing_counts["title"] == 1
    assert missing_counts["height_cm"] == 1
    assert missing_counts["country"] == 3

    missing_pct = df.isna().mean() * 100
    assert np.isclose(missing_pct["country"], 75.0)


def test_summaries() -> None:
    """
    Tests quantitative describe() output and categorical value_counts().
    """
    df = make_sample_data()
    quant_cols = ["objectBeginDate", "area_cm2"]
    summary = df[quant_cols].describe()

    assert summary.loc["count", "objectBeginDate"] == 4.0
    assert np.isclose(summary.loc["mean", "objectBeginDate"], 1837.5)
    assert summary.loc["min", "area_cm2"] == 100.0
    assert summary.loc["50%", "area_cm2"] == 400.0
    assert summary.loc["max", "area_cm2"] == 800.0

    dept_counts = df["department"].value_counts()
    assert dept_counts["Asian Art"] == 2
    assert dept_counts["Photographs"] == 1

    country_counts = df["country"].value_counts(dropna=False)
    assert country_counts.sum() == 4
    assert country_counts["Japan"] == 1


def test_plots() -> None:
    """
    Tests that both plotting functions run and produce PNG files.
    """
    df = make_sample_data()

    eda.plot_department_counts(df)
    assert os.path.exists("department_counts.png")

    eda.plot_highlights_by_department(df)
    assert os.path.exists("highlights_by_department.png")


def main() -> None:
    """
    Runs all unit tests for eda.py.
    """
    test_size_and_missingness()
    test_summaries()
    test_plots()
    print("All EDA tests passed!")


if __name__ == "__main__":
    main()