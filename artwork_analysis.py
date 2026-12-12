"""
Name: Simon Hu
Course: CSE 163

Analyze bounding-box area by accession decade and department, and export
highlighted artworks from the cleaned Met dataset. Areas describe height
times width, not surface area or volume. Only measured artworks contribute
to size summaries; each plotted group must have at least 10 observations.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


MIN_GROUP_SIZE = 10
FIRST_ACCESSION_YEAR = 1870


def plot_area_by_accession_decade(
    data: pd.DataFrame,
    filename: str = "area_by_accession_decade.png",
    title: str = "Median Artwork Size by Accession Decade",
) -> None:
    """
    Prints median area and count by eligible decade and saves a dot plot.

    Uses positive finite areas and integer accession years from 1870 onward.
    Labels each dot with its count.
    Saves to filename using the given title. Does not modify the input data.
    """
    measured = data.copy()
    measured["area_cm2"] = pd.to_numeric(
        measured["area_cm2"], errors="coerce"
    )
    years = pd.to_numeric(measured["accessionYear"], errors="coerce")
    valid_years = (
        (years >= FIRST_ACCESSION_YEAR) & (years % 1 == 0)
    )
    valid_areas = measured["area_cm2"].gt(0) & np.isfinite(
        measured["area_cm2"]
    )
    measured = measured[valid_years & valid_areas].copy()
    measured["decade"] = (years.loc[measured.index] // 10 * 10).astype(int)
    summary = measured.groupby("decade")["area_cm2"].agg(["median", "count"])
    summary = summary[summary["count"].ge(MIN_GROUP_SIZE)]
    print(f"\n{title} — bounding-box area (cm²):")
    print(summary.to_string(float_format="%.2f"))
    if summary.empty:
        print("No accession decades have at least 10 measured artworks.")
        return

    plt.figure(figsize=(11, 6))
    sns.scatterplot(x=summary.index, y=summary["median"], s=80)
    for decade, row in summary.iterrows():
        plt.annotate(
            f"n={int(row['count'])}", (decade, row["median"]),
            xytext=(0, 10), textcoords="offset points", ha="center",
        )
    plt.yscale("log")
    plt.margins(y=0.25)
    plt.xticks(summary.index, [f"{year}s" for year in summary.index],
               rotation=45)
    plt.title(title)
    plt.xlabel("Accession decade (at least 10 measured artworks)")
    plt.ylabel("Bounding-box area (cm²)")
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.clf()
    plt.close()


def plot_department_by_accession_decade(
    data: pd.DataFrame,
    department: str,
) -> None:
    """
    Plots median area by accession decade within the given department.

    Uses the same filtering, minimum counts, and log scale as the overall
    decade plot. Prints medians and counts and saves a department-named PNG.
    """
    selected = data[data["department"].eq(department)]
    department_name = department.lower().replace(" ", "_")
    plot_area_by_accession_decade(
        selected,
        filename=f"area_by_accession_decade_{department_name}.png",
        title=f"Median Size by Accession Decade: {department}",
    )


def plot_without_department_by_accession_decade(
    data: pd.DataFrame,
    department: str,
) -> None:
    """
    Plots median area by accession decade excluding the given department.

    Prints medians and counts and saves a PNG named for the excluded
    department, using the same filtering and log scale as the overall plot.
    """
    selected = data[data["department"] != department]
    department_name = department.lower().replace(" ", "_")
    plot_area_by_accession_decade(
        selected,
        filename=f"area_by_accession_decade_without_{department_name}.png",
        title=f"Median Size by Accession Decade: Excluding {department}",
    )


def export_highlighted_artworks(data: pd.DataFrame) -> None:
    """
    Prints the highlight count and title, department, and medium table.

    Saves those three columns to highlighted_artworks.csv using all
    highlighted records.
    """
    is_highlight = (
        data["isHighlight"].astype("string").str.strip().str.lower().eq("true")
    )
    highlights = data.loc[is_highlight, ["title", "department", "medium"]]
    print(f"\nHighlighted artworks: {len(highlights)}")
    #print(highlights.to_string(index=False))
    highlights.to_csv("highlighted_artworks.csv", index=False)
    print("Saved highlighted_artworks.csv")


def main() -> None:
    """Load the cleaned CSV and create size plots and the highlight table."""
    data = pd.read_csv("met_data.csv")
    sns.set_theme()
    plot_area_by_accession_decade(data)
    plot_department_by_accession_decade(data, "Drawings and Prints")
    plot_without_department_by_accession_decade(data, "Drawings and Prints")
    export_highlighted_artworks(data)


if __name__ == "__main__":
    main()
