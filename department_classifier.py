"""
Name: Simon Hu
Course: CSE 163

Compares a majority baseline and a text classifier for Met departments.
Selects regularization using validation scores, evaluates both models on
test data, and saves a score plot and test predictions.
"""

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


DATA_PATH = "met_data.csv"
TEST_PATH = "department_test_set.csv"
C_VALUES = (0.01, 0.1, 1, 10, 100)
SCORES_PLOT_PATH = "department_regularization.png"
DEPARTMENTS = (
    "Drawings and Prints",
    "European Sculpture and Decorative Arts",
    "Asian Art",
    "Photographs",
    "Greek and Roman Art",
    "Egyptian Art",
)
TEXT_COLUMNS = ("title", "medium", "tags")


def prepare_data(data: pd.DataFrame) -> pd.DataFrame:
    """
    Keeps the six selected departments and fills missing text with empty
    strings. Returns a copy with title, medium, and tags joined into
    combined_text, removing rows where the joined text is blank.
    """
    selected = data[data["department"].isin(DEPARTMENTS)].copy()
    selected[list(TEXT_COLUMNS)] = (
        selected[list(TEXT_COLUMNS)].fillna("").astype(str)
    )
    selected["combined_text"] = (
        selected["title"] + " " + selected["medium"] + " " + selected["tags"]
    ).str.strip()
    return selected[selected["combined_text"].ne("")].copy()


def print_scores(
    model_name: str,
    actual: pd.Series,
    predicted: pd.Series,
) -> None:
    """
    Prints accuracy and macro-F1 with the given model name. Compares the
    actual and predicted department labels, which must be in the same order.
    """
    accuracy = accuracy_score(actual, predicted)
    macro_f1 = f1_score(actual, predicted, average="macro", zero_division=0)
    print(f"{model_name}: accuracy={accuracy:.4f}, macro-F1={macro_f1:.4f}")


def make_model(c_value: float) -> Pipeline:
    """
    Returns an untrained TF-IDF and logistic regression pipeline using the
    given C value. Smaller C values apply stronger regularization.
    """
    # TF-IDF weights words by frequency and how uncommon they are in training.
    return Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", LogisticRegression(C=c_value, max_iter=1000)),
    ])


def plot_scores(scores: pd.DataFrame) -> None:
    """
    Plots training and validation macro-F1 from the scores table against C.
    Uses a logarithmic C axis and saves the figure to SCORES_PLOT_PATH.
    """
    plt.figure(figsize=(8, 5))
    plt.plot(
        scores["C"], scores["training_macro_f1"], "o-", label="Training"
    )
    plt.plot(
        scores["C"], scores["validation_macro_f1"], "o-", label="Validation"
    )
    plt.xscale("log")
    plt.ylim(0, 1.05)
    plt.xlabel("C (smaller values mean stronger regularization)")
    plt.ylabel("Macro-F1")
    plt.title("Department Classification: Regularization Experiment")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(SCORES_PLOT_PATH, dpi=300, bbox_inches="tight")
    plt.clf()
    plt.close()


def split_data(
    selected: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Returns stratified training, validation, and test sets and prints sizes.
    Uses approximately 60%, 20%, and 20% of the selected rows, respectively.
    No random seed is set, so each call creates a new split.
    """
    remaining, test = train_test_split(
        selected, test_size=0.20, stratify=selected["department"]
    )
    train, validation = train_test_split(
        remaining, test_size=0.25, stratify=remaining["department"]
    )
    print(f"Training rows: {len(train)}")
    print(f"Validation rows: {len(validation)}")
    print(f"Final test rows: {len(test)}")

    return train, validation, test


def evaluate_validation_baseline(
    train: pd.DataFrame,
    validation: pd.DataFrame,
) -> None:
    """
    Fits the majority baseline on training rows and prints its validation
    accuracy and macro-F1.
    """
    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(train[["combined_text"]], train["department"])
    baseline_predictions = baseline.predict(validation[["combined_text"]])
    print_scores(
        "Majority baseline (validation)",
        validation["department"],
        pd.Series(baseline_predictions),
    )


def run_regularization_experiment(
    train: pd.DataFrame,
    validation: pd.DataFrame,
) -> float:
    """
    Trains each C setting on the same training rows and prints and plots
    training and validation macro-F1. Returns the C with the highest
    validation macro-F1, choosing the smaller C when scores tie.
    """
    results = []
    for c_value in C_VALUES:
        model = make_model(c_value)
        model.fit(train["combined_text"], train["department"])
        training_predictions = model.predict(train["combined_text"])
        validation_predictions = model.predict(validation["combined_text"])
        results.append({
            "C": c_value,
            "training_macro_f1": f1_score(
                train["department"], training_predictions,
                average="macro", zero_division=0,
            ),
            "validation_macro_f1": f1_score(
                validation["department"], validation_predictions,
                average="macro", zero_division=0,
            ),
        })
    scores = pd.DataFrame(results)
    print("\nRegularization experiment:")
    print(scores.to_string(index=False, float_format="%.4f"))
    plot_scores(scores)

    # Choose the highest validation score, then the smaller C if scores tie.
    ranked = scores.sort_values(
        ["validation_macro_f1", "C"], ascending=[False, True]
    )
    best_c = float(ranked.iloc[0]["C"])
    print(f"\nSelected C: {best_c:g}")
    print(f"\nSaved plot: {SCORES_PLOT_PATH}")
    return best_c


def evaluate_test_models(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    best_c: float,
) -> None:
    """
    Refits both models on combined training and validation rows, using the
    selected C for logistic regression. Prints test scores and saves the
    test artwork fields and logistic regression predictions to TEST_PATH.
    """
    combined = pd.concat([train, validation])
    model = make_model(best_c)
    model.fit(combined["combined_text"], combined["department"])
    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(combined[["combined_text"]], combined["department"])
    predictions = model.predict(test["combined_text"])
    test_columns = [
        "objectID", "title", "medium", "tags", "combined_text", "department"
    ]
    test_export = test[test_columns].copy()
    test_export["logistic_regression_prediction"] = predictions
    test_export.to_csv(TEST_PATH, index=False)
    print(f"Saved matching local predictions to {TEST_PATH}.")
    baseline_predictions = baseline.predict(test[["combined_text"]])
    print_scores(
        "Majority baseline (test)",
        test["department"],
        pd.Series(baseline_predictions),
    )
    print_scores(
        "Selected logistic regression (test)",
        test["department"],
        pd.Series(predictions),
    )


def main() -> None:
    """
    Loads the cleaned CSV, selects C, and evaluates the final classifiers.
    Running again replaces the saved test set and plot with a new split.
    """
    data = pd.read_csv(DATA_PATH)
    selected = prepare_data(data)
    before_cleaning = data["department"].isin(DEPARTMENTS).sum()
    print(f"Selected department rows: {before_cleaning}")
    print(f"Blank-text rows dropped: {before_cleaning - len(selected)}")

    train, validation, test = split_data(selected)
    evaluate_validation_baseline(train, validation)
    best_c = run_regularization_experiment(train, validation)
    evaluate_test_models(train, validation, test, best_c)


if __name__ == "__main__":
    main()
