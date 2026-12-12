"""
Name: Simon Hu
Course: CSE 163

Unit tests for department_classifier.py using synthetic artwork data
and assert statements. Does not change the saved test set or make API calls.
"""

import pandas as pd

import department_classifier as classifier


def make_sample_data() -> pd.DataFrame:
    """
    Creates artwork records with missing text and rows that should be removed.
    """
    return pd.DataFrame({
        "department": [
            "Drawings and Prints", "Photographs", "Asian Art",
            "Egyptian Art", "Greek and Roman Art", "Costume Institute",
        ],
        "title": ["Landscape", "Portrait", None, "", "  ", "Dress"],
        "medium": ["Etching", None, "Ink", None, " ", "Silk"],
        "tags": ["Trees", "People", None, "", None, "Fashion"],
    })


def test_prepare_data() -> None:
    """
    Tests text joining, missing values, department filtering, and blank rows.
    """
    data = make_sample_data()
    cleaned = classifier.prepare_data(data)

    assert cleaned.index.tolist() == [0, 1, 2]
    assert cleaned.loc[0, "combined_text"] == "Landscape Etching Trees"
    assert cleaned.loc[1, "combined_text"] == "Portrait  People"
    assert cleaned.loc[2, "combined_text"] == "Ink"
    assert cleaned.loc[1, "medium"] == ""
    assert cleaned.loc[2, "title"] == ""
    assert cleaned.loc[2, "tags"] == ""
    assert cleaned[list(classifier.TEXT_COLUMNS)].isna().sum().sum() == 0
    assert cleaned["department"].isin(classifier.DEPARTMENTS).all()
    assert "combined_text" not in data.columns
    assert pd.isna(data.loc[1, "medium"])


def test_make_model() -> None:
    """
    Tests that the pipeline fits text and predicts allowed department labels.
    """
    text = [
        "Landscape etching paper",
        "Portrait engraving paper",
        "Landscape gelatin silver photograph",
        "Portrait albumen photograph",
    ]
    labels = [
        "Drawings and Prints",
        "Drawings and Prints",
        "Photographs",
        "Photographs",
    ]
    model = classifier.make_model(1)
    model.fit(text, labels)
    predictions = model.predict(["Etching paper", "Silver photograph"])

    assert len(predictions) == 2
    assert all(prediction in labels for prediction in predictions)


def main() -> None:
    """
    Runs the department classifier tests and prints success.
    """
    test_prepare_data()
    test_make_model()
    print("All department classifier tests passed!")


if __name__ == "__main__":
    main()
