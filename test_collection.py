"""
Name: Simon Hu
Course: CSE 163

Unit tests for data_collection.py using sample artwork dictionaries
and assert statements. Does not make API calls or change the saved CSV.
"""

from typing import Any

import numpy as np
import pandas as pd

import data_collection as collection


def make_sample_data() -> list[dict[str, Any]]:
    """
    Creates sample artwork records with structured, raw, and missing sizes.
    """
    return [
        {
            "objectID": 1,
            "isHighlight": True,
            "department": "Asian Art",
            "title": "Landscape",
            "medium": "Ink",
            "country": "",
            "objectBeginDate": 1800,
            "objectEndDate": 1810,
            "accessionYear": "1920",
            "tags": [{"term": "Trees"}, {"term": "Flowers"}],
            "dimensionsParsed": [
                {"element": "Sheet", "dimensionType": "Height",
                 "dimension": 10.0},
                {"element": "Sheet", "dimensionType": "Width",
                 "dimension": 20.0},
            ],
        },
        {
            "objectID": 2,
            "isHighlight": False,
            "department": "Photographs",
            "title": "",
            "medium": None,
            "accessionYear": "unknown",
            "tags": None,
            "dimensions": "20 x 30 in. (50.8 x 76.2 cm)",
        },
        {
            "objectID": 3,
            "department": "Egyptian Art",
            "accessionYear": None,
            "tags": [],
            "dimensions": "Unknown",
        },
    ]


def test_parse_dimensions_cm() -> None:
    """
    Tests integer and decimal dimensions and strings without usable sizes.
    """
    height, width = collection.parse_dimensions_cm("Overall (10 x 20 cm)")
    assert np.isclose(height, 10.0)
    assert np.isclose(width, 20.0)

    height, width = collection.parse_dimensions_cm(
        "20 x 30 in. (50.8 x 76.2 cm)"
    )
    assert np.isclose(height, 50.8)
    assert np.isclose(width, 76.2)

    for dimensions in ["", "Unknown", "20 x 30 in."]:
        height, width = collection.parse_dimensions_cm(dimensions)
        assert np.isnan(height)
        assert np.isnan(width)


def test_parse_object_json() -> None:
    """
    Tests tag joining, numeric dates, dimension fallback, and area calculation.
    """
    records = make_sample_data()
    parsed = collection.parse_object_json(records[0])
    assert parsed["objectID"] == 1
    assert parsed["isHighlight"] is True
    assert parsed["department"] == "Asian Art"
    assert parsed["tags"] == "Trees, Flowers"
    assert np.isclose(parsed["accessionYear"], 1920.0)
    assert np.isclose(parsed["objectBeginDate"], 1800.0)
    assert np.isclose(parsed["objectEndDate"], 1810.0)
    assert np.isclose(parsed["height_cm"], 10.0)
    assert np.isclose(parsed["width_cm"], 20.0)
    assert np.isclose(parsed["area_cm2"], 200.0)

    raw = collection.parse_object_json(records[1])
    assert raw["isHighlight"] is False
    assert np.isclose(raw["height_cm"], 50.8)
    assert np.isclose(raw["width_cm"], 76.2)
    assert np.isclose(raw["area_cm2"], 3870.96)
    assert np.isnan(raw["accessionYear"])
    assert np.isnan(raw["tags"])

    missing = collection.parse_object_json(records[2])
    for column in [
        "tags", "accessionYear", "height_cm", "width_cm", "area_cm2"
    ]:
        assert np.isnan(missing[column])


def test_build_dataframe() -> None:
    """
    Tests DataFrame shape, column order, and cleaning of empty text fields.
    """
    data = collection.build_dataframe(make_sample_data())
    assert data.shape == (3, 14)
    assert data.columns.tolist() == list(collection.OUTPUT_COLUMNS)
    assert data["objectID"].tolist() == [1, 2, 3]
    assert data.loc[0, "title"] == "Landscape"
    assert pd.isna(data.loc[0, "country"])
    assert pd.isna(data.loc[1, "title"])
    assert pd.isna(data.loc[1, "medium"])
    assert data["area_cm2"].isna().sum() == 1


def test_sample_object_ids() -> None:
    """
    Tests sample size, valid IDs, uniqueness, and reproducibility.
    """
    object_ids = list(range(100))
    sample = collection.sample_object_ids(object_ids, sample_size=10, seed=42)
    repeated = collection.sample_object_ids(
        object_ids, sample_size=10, seed=42
    )
    assert len(sample) == 10
    assert len(set(sample)) == 10
    assert all(object_id in object_ids for object_id in sample)
    assert sample == repeated


def main() -> None:
    """
    Runs the data collection tests and prints success.
    """
    test_parse_dimensions_cm()
    test_parse_object_json()
    test_build_dataframe()
    test_sample_object_ids()
    print("All data collection tests passed!")


if __name__ == "__main__":
    main()
