"""
Name: Simon Hu
Course: CSE 163

Exploratory data analysis script for the Metropolitan Museum of Art
collection dataset. Computes dataset size, missingness summaries,
variable summaries, and saves visualizations for the EDA report.
"""

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sns.set_theme()


def inspect_size_and_missingness(data: pd.DataFrame) -> None:
    """
    Prints the number of rows and columns in the dataset and summarizes
    missing values across all columns.
    """
    num_rows, num_cols = data.shape
    print(f"Rows: {num_rows}, Columns: {num_cols}")
    missing_counts = data.isna().sum()
    missing_pct = data.isna().mean() * 100
    print("\nMissing data count per column:")
    print(missing_counts)
    print("\nMissing data percentage per column:")
    print(missing_pct.round(2))


def summarize_variables(
    data: pd.DataFrame,
    quant_cols: list[str],
    cat_cols: list[str],
) -> None:
    """
    Prints summary statistics for quantitative columns and value counts
    for categorical columns of interest.
    """
    print("\nQuantitative variables summary:")
    print(data[quant_cols].describe())

    for col in cat_cols:
        print(f"\nValue counts for {col}:")
        print(data[col].value_counts(dropna=False))


def plot_department_counts(data: pd.DataFrame) -> None:
    """
    Saves a bar plot of artwork counts across curatorial departments.
    """
    dept_order = data["department"].value_counts().index
    sns.catplot(
        data=data,
        y="department",
        kind="count",
        order=dept_order,
    )
    plt.title("Artwork Count by Curatorial Department")
    plt.xlabel("Number of Artworks")
    plt.ylabel("Department")
    plt.savefig("department_counts.png", bbox_inches="tight")
    plt.clf()


def plot_highlights_by_department(data: pd.DataFrame) -> None:
    """
    Saves a bar plot showing the number of highlighted artworks in each
    department.
    """
    highlights = data[data["isHighlight"]]
    dept_order = highlights["department"].value_counts().index

    sns.catplot(
        data=highlights,
        y="department",
        kind="count",
        order=dept_order,
    )
    plt.title("Highlighted Artworks by Department")
    plt.xlabel("Number of Highlighted Artworks")
    plt.ylabel("Department")
    plt.savefig("highlights_by_department.png", bbox_inches="tight")
    plt.clf()

def plot_missing_by_column(data: pd.DataFrame) -> None:
    """
    Saves a horizontal bar plot of missing data percentage by column.
    """
    missing_pct = (data.isna().mean() * 100).sort_values()
    sns.catplot(
        x=missing_pct.values,
        y=missing_pct.index,
        kind="bar",
    )
    plt.title("Missing Data by Column")
    plt.xlabel("Missing Data (%)")
    plt.ylabel("Column")
    plt.savefig("missing_by_column.png", bbox_inches="tight")
    plt.clf()

def main() -> None:
    """
    Loads the collected Met dataset and runs the EDA summaries and plots.
    """
    data = pd.read_csv("met_data.csv")

    quant_cols = [
        "objectBeginDate",
        "objectEndDate",
        "accessionYear",
        "height_cm",
        "width_cm",
        "area_cm2",
    ]
    cat_cols = ["isHighlight", "department", "culture", "country", "medium"]

    inspect_size_and_missingness(data)
    summarize_variables(data, quant_cols, cat_cols)
    plot_department_counts(data)
    plot_highlights_by_department(data)
    plot_missing_by_column(data)
    print("\nHighlighted artwork IDs:")
    print(data[data["isHighlight"]]["objectID"])


if __name__ == "__main__":
    main()