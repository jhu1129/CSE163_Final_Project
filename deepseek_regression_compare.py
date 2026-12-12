"""
Name: Simon Hu
Course: CSE 163

Compares saved logistic regression and DeepSeek department predictions.
Prints overall scores and saves plots of scores and department recall.
Uses every CSV row without making API calls.
"""

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from department_classifier import DEPARTMENTS


CSV_PATH = "deepseek_predictions.csv"
MODEL_COLUMNS = (
    "logistic_regression_prediction",
    "deepseek_prediction",
)
MODEL_NAMES = ("Logistic regression", "DeepSeek")


def save_plot(filename: str) -> None:
    """
    Saves the current figure as a PNG at 300 DPI and closes it.
    """
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.clf()
    plt.close()


def compute_scores(data: pd.DataFrame) -> pd.DataFrame:
    """
    Returns accuracy and macro-F1 for both models using all rows.
    Invalid predictions count as wrong. Macro-F1 weights the six departments
    equally, regardless of how many artworks each department contains.
    """
    scores = []
    for column, name in zip(MODEL_COLUMNS, MODEL_NAMES):
        scores.append({
            "Model": name,
            "Accuracy": accuracy_score(data["true_department"], data[column]),
            "Macro-F1": f1_score(
                data["true_department"], data[column],
                labels=list(DEPARTMENTS), average="macro", zero_division=0,
            ),
        })
    return pd.DataFrame(scores).set_index("Model")


def plot_overall_scores(score_table: pd.DataFrame, count: int) -> None:
    """
    Plots accuracy and macro-F1 for both models with values above the bars.
    Includes the artwork count in the title and saves the score plot.
    """
    axis = score_table.plot.bar(figsize=(8, 5), rot=0)
    for bars in axis.containers:
        axis.bar_label(bars, fmt="%.3f", padding=3)
    axis.set_ylim(0, 1.12)
    axis.set_ylabel("Score (0 to 1)")
    axis.set_xlabel("")
    axis.set_title(f"Department Classification ({count} Artworks)")
    save_plot("model_accuracy_macro_f1.png")


def plot_department_recall(data: pd.DataFrame) -> None:
    """
    Plots each model's percentage of correct answers within each department.
    Shows department sample sizes and saves a horizontal bar chart.
    Departments without actual artworks have missing recall values.
    """
    recall_rows = []
    for department in DEPARTMENTS:
        subset = data[data["true_department"] == department]
        row = {"Department": department, "Count": len(subset)}
        for column, name in zip(MODEL_COLUMNS, MODEL_NAMES):
            row[name] = (
                (subset[column] == department).mean() * 100
                if len(subset) else float("nan")
            )
        recall_rows.append(row)
    recall_table = pd.DataFrame(recall_rows).set_index("Department")
    recall_plot = recall_table[list(MODEL_NAMES)].copy()
    recall_plot.index = [
        f"{department} (n={count})"
        for department, count in recall_table["Count"].items()
    ]
    axis = recall_plot.plot.barh(figsize=(12, 7))
    for bars in axis.containers:
        axis.bar_label(bars, fmt="%.1f", padding=3)
    axis.set_xlim(0, 115)
    axis.invert_yaxis()
    axis.set_xlabel("Recall (% of actual artworks classified correctly)")
    axis.set_ylabel("")
    axis.set_title("Recall by Curatorial Department")
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    save_plot("model_recall_by_department.png")


def compare_models(csv_path: str = CSV_PATH) -> None:
    """
    Loads saved predictions and checks that true departments are valid.
    Prints overall scores and saves the two comparison plots. Blank or
    unrecognized predictions are marked INVALID and count as incorrect.
    """
    data = pd.read_csv(csv_path, keep_default_na=False)
    if data.empty or not data["true_department"].isin(DEPARTMENTS).all():
        raise ValueError("Expected nonempty data with valid true departments.")
    for column in MODEL_COLUMNS:
        invalid = [
            prediction not in DEPARTMENTS for prediction in data[column]
        ]
        data.loc[invalid, column] = "INVALID"

    scores = compute_scores(data)
    print("Overall scores:")
    print(scores.to_string(float_format="%.4f"))
    plot_overall_scores(scores, len(data))
    plot_department_recall(data)
    print(
        "Saved two plots: model_accuracy_macro_f1.png and "
        "model_recall_by_department.png"
    )


def main() -> None:
    """
    Analyzes the saved CSV and creates the two comparison plots.
    """
    compare_models()


if __name__ == "__main__":
    main()
