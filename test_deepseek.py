"""
Name: Simon Hu
Course: CSE 163

Single-call integration test for DeepSeek using synthetic artwork text
and assert statements. Uses the shared key in run_deepseek.py and
makes one live API request, which may incur a charge.
"""

import pandas as pd

import run_deepseek as deepseek


def make_sample_data() -> pd.DataFrame:
    """
    Returns one synthetic artwork with title, medium, and tags for testing.
    """
    return pd.DataFrame({
        "title": ["Landscape with Mountains"],
        "medium": ["Ink and color on silk"],
        "tags": ["Landscapes, Mountains"],
    })


def test_ask_deepseek() -> None:
    """
    Makes one API call and asserts that the answer is an allowed department.

    Checks the response format, not classification accuracy: a synthetic
    artwork has no verified Met department label. Prints the returned name.
    """
    data = make_sample_data().fillna("")
    artwork = data.iloc[0]
    artwork_text = (
        artwork["title"] + " " + artwork["medium"] + " " + artwork["tags"]
    ).strip()
    departments = list(deepseek.DEPARTMENTS)
    prediction = deepseek.ask_deepseek(artwork_text, departments)
    print(f"DeepSeek prediction: {prediction}")
    assert isinstance(prediction, str)
    assert prediction in departments, f"Invalid department: {prediction}"


def main() -> None:
    """
    Runs the single-call DeepSeek integration test and prints success.
    """
    test_ask_deepseek()
    print("All DeepSeek tests passed!")


if __name__ == "__main__":
    main()
