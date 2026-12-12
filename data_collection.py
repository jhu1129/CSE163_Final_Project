"""
Name: Simon Hu
Course: CSE 163

Collects a reproducible sample from the Metropolitan Museum of Art API.
Cleans artwork records and saves them to a CSV file. Reuses an existing
CSV file to avoid downloading the same data on every run.
"""

import random
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests


OBJECTS_URL = (
    "https://collectionapi.metmuseum.org/public/collection/v1/objects"
)
OBJECT_URL_TEMPLATE = f"{OBJECTS_URL}/{{object_id}}"
DEFAULT_OUTPUT_PATH = Path("met_data.csv")
SAMPLE_SIZE = 1500
RANDOM_SEED = 42
MAX_ATTEMPTS = 4
REQUEST_TIMEOUT_SECONDS = 15.0
REQUEST_DELAY_SECONDS = 0.5
BACKOFF_SECONDS = 0.5
FIREWALL_BACKOFF_SECONDS = 30.0
FIREWALL_STATUS_CODE = 403
RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
SKIPPABLE_STATUS_CODES = frozenset({404})
DIMENSIONS_PATTERN = re.compile(
    r"\(\s*(\d+(?:\.\d+)?)\s*[xX×]\s*"
    r"(\d+(?:\.\d+)?)\s*cm\s*\)",
    re.IGNORECASE,
)
OUTPUT_COLUMNS = (
    "objectID",
    "isHighlight",
    "department",
    "title",
    "medium",
    "culture",
    "country",
    "objectBeginDate",
    "objectEndDate",
    "accessionYear",
    "tags",
    "height_cm",
    "width_cm",
    "area_cm2",
)


def parse_dimensions_cm(dim_str: str) -> tuple[float, float]:
    """
    Extracts the first height and width pair in centimeters from a raw
    dimensions string. Returns two NaN values if no matching pair is found.
    """
    if not isinstance(dim_str, str):
        return np.nan, np.nan

    match = DIMENSIONS_PATTERN.search(dim_str)
    if match is None:
        return np.nan, np.nan

    return float(match.group(1)), float(match.group(2))


def _coerce_numeric(value: Any) -> float:
    """
    Converts a scalar value to a float. Returns NaN for missing or invalid
    numeric values.
    """
    numeric_value = pd.to_numeric(value, errors="coerce")
    if pd.isna(numeric_value):
        return np.nan
    return float(numeric_value)


def _parse_structured_dimensions(
    dimensions: Any,
) -> tuple[float, float]:
    """
    Extracts height and width from dimensionsParsed for the same artwork
    component. Returns two NaN values if no complete pair is available.
    """
    if not isinstance(dimensions, list):
        return np.nan, np.nan

    measurements: dict[str, dict[str, float]] = {}
    for item in dimensions:
        if not isinstance(item, dict):
            continue
        dimension_type = str(item.get("dimensionType", "")).lower()
        if dimension_type not in {"height", "width"}:
            continue
        value = _coerce_numeric(item.get("dimension"))
        if np.isnan(value):
            continue
        element = str(item.get("element", ""))
        measurements.setdefault(element, {})[dimension_type] = value

    for element_values in measurements.values():
        if "height" in element_values and "width" in element_values:
            return element_values["height"], element_values["width"]
    return np.nan, np.nan


def _extract_tags(tags: Any) -> str | float:
    """
    Joins the terms in the artwork's tag list into a comma-separated string.
    Returns NaN if no tag terms are available.
    """
    if not isinstance(tags, list):
        return np.nan

    terms = [
        tag["term"]
        for tag in tags
        if isinstance(tag, dict)
        and isinstance(tag.get("term"), str)
        and tag["term"]
    ]
    if not terms:
        return np.nan
    return ", ".join(terms)


def parse_object_json(data: dict[str, Any]) -> dict[str, Any]:
    """
    Converts a valid artwork JSON response into one flat dictionary.
    Extracts descriptive fields, converts dates to numbers, joins tags,
    and calculates height, width, and bounding-box area in centimeters.
    """
    height_cm, width_cm = _parse_structured_dimensions(
        data.get("dimensionsParsed")
    )
    if np.isnan(height_cm) or np.isnan(width_cm):
        fallback_height, fallback_width = parse_dimensions_cm(
            data.get("dimensions", "")
        )
        if np.isnan(height_cm):
            height_cm = fallback_height
        if np.isnan(width_cm):
            width_cm = fallback_width

    area_cm2 = height_cm * width_cm
    return {
        "objectID": int(data["objectID"]),
        "isHighlight": bool(data.get("isHighlight", False)),
        "department": data.get("department", ""),
        "title": data.get("title", ""),
        "medium": data.get("medium", ""),
        "culture": data.get("culture", ""),
        "country": data.get("country", ""),
        "objectBeginDate": _coerce_numeric(data.get("objectBeginDate")),
        "objectEndDate": _coerce_numeric(data.get("objectEndDate")),
        "accessionYear": _coerce_numeric(data.get("accessionYear")),
        "tags": _extract_tags(data.get("tags")),
        "height_cm": height_cm,
        "width_cm": width_cm,
        "area_cm2": area_cm2,
    }


def _request_json(
    url: str,
    session: requests.Session,
) -> dict[str, Any] | None:
    """
    Requests a JSON dictionary from the given URL using the supplied session.
    Waits between retries for temporary errors and returns None if the
    response is unavailable, invalid, or still fails after all attempts.
    """
    for attempt in range(MAX_ATTEMPTS):
        time.sleep(REQUEST_DELAY_SECONDS)
        try:
            response = session.get(
                url,
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
        except requests.RequestException:
            if attempt + 1 < MAX_ATTEMPTS:
                time.sleep(BACKOFF_SECONDS * (2 ** attempt))
            continue

        if response.status_code == FIREWALL_STATUS_CODE:
            if attempt + 1 < MAX_ATTEMPTS:
                delay = FIREWALL_BACKOFF_SECONDS * (2 ** attempt)
                print(
                    "The Met API returned 403; waiting "
                    f"{delay:.0f} seconds before retrying."
                )
                time.sleep(delay)
            continue
        if response.status_code in SKIPPABLE_STATUS_CODES:
            return None
        if response.status_code in RETRYABLE_STATUS_CODES:
            if attempt + 1 < MAX_ATTEMPTS:
                time.sleep(BACKOFF_SECONDS * (2 ** attempt))
            continue
        if response.status_code != requests.codes.ok:
            return None

        try:
            payload = response.json()
        except ValueError:
            return None
        if isinstance(payload, dict):
            return payload
        return None
    return None


def fetch_all_object_ids(session: requests.Session) -> list[int]:
    """
    Uses the supplied session to fetch a list of valid integer object IDs.
    Raises RuntimeError if the listing is unavailable, invalid, or empty.
    """
    payload = _request_json(OBJECTS_URL, session)
    if payload is None:
        raise RuntimeError("Unable to download The Met object ID listing.")

    raw_ids = payload.get("objectIDs")
    if not isinstance(raw_ids, list):
        raise RuntimeError("The Met object ID response has an invalid format.")

    object_ids = [
        object_id
        for object_id in raw_ids
        if isinstance(object_id, int) and not isinstance(object_id, bool)
    ]
    if not object_ids:
        raise RuntimeError("The Met object ID response contains no IDs.")
    return object_ids


def sample_object_ids(
    object_ids: list[int],
    sample_size: int = SAMPLE_SIZE,
    seed: int = RANDOM_SEED,
) -> list[int]:
    """
    Returns sample_size object IDs without replacement using the given seed.
    Raises ValueError if the sample size is negative or exceeds the list size.
    """
    random.seed(seed)
    return random.sample(object_ids, sample_size)


def fetch_object_json(
    object_id: int,
    session: requests.Session,
) -> dict[str, Any] | None:
    """
    Downloads one artwork by its object ID using the supplied session.
    Returns its JSON dictionary, or None if the record is unavailable.
    """
    url = OBJECT_URL_TEMPLATE.format(object_id=object_id)
    return _request_json(url, session)


def download_sampled_objects(
    object_ids: list[int],
    session: requests.Session,
) -> list[dict[str, Any]]:
    """
    Downloads the sampled IDs one at a time using the supplied session.
    Prints progress and returns successful records in input order, leaving
    out unavailable records.
    """
    records: list[dict[str, Any]] = []
    total_count = len(object_ids)
    for processed_count, object_id in enumerate(object_ids, start=1):
        result = fetch_object_json(object_id, session)
        if result is not None:
            records.append(result)
        successful_count = len(records)
        skipped_count = processed_count - successful_count
        print(
            f"\rProcessed: {processed_count}/{total_count} | "
            f"Successful: {successful_count} | "
            f"Skipped: {skipped_count}",
            end="",
            flush=True,
        )
    print()
    return records


def build_dataframe(records: list[dict[str, Any]]) -> pd.DataFrame:
    """
    Converts valid artwork records into a DataFrame with a fixed column order.
    Replaces empty strings with NaN so missing values can be counted.
    """
    parsed_records = [parse_object_json(record) for record in records]
    data = pd.DataFrame.from_records(
        parsed_records,
        columns=OUTPUT_COLUMNS,
    )
    return data.mask(data.eq(""), np.nan)


def collect_met_data(
    output_path: Path = DEFAULT_OUTPUT_PATH,
    force: bool = False,
) -> pd.DataFrame:
    """
    Returns the artwork DataFrame from output_path if it already exists.
    Otherwise, downloads and cleans a sample and saves it to that path.
    Setting force to True downloads new data and replaces the existing CSV.
    """
    if output_path.exists() and not force:
        print(f"Using existing cache: {output_path}")
        return pd.read_csv(output_path)

    with requests.Session() as session:
        all_object_ids = fetch_all_object_ids(session)
        sampled_ids = sample_object_ids(all_object_ids)
        records = download_sampled_objects(sampled_ids, session)

    data = build_dataframe(records)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(output_path, index=False)
    skipped_count = len(sampled_ids) - len(records)
    print(
        f"Saved {len(data)} records to {output_path}; "
        f"skipped {skipped_count} unavailable records."
    )
    return data


def main() -> None:
    """
    Loads met_data.csv or collects the data if the file does not exist.
    """
    collect_met_data()


if __name__ == "__main__":
    main()
