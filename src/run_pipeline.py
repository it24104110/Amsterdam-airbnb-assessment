import argparse
import hashlib
import json
import logging
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def load_config(config_path):
    with open(config_path, "r", encoding="utf-8") as file:
        return json.load(file)


def retry(operation, attempts=3, delay_seconds=1):
    last_error = None
    for attempt in range(1, attempts + 1):
        try:
            return operation()
        except Exception as error:
            last_error = error
            logging.warning("Attempt %s/%s failed: %s", attempt, attempts, error)
            if attempt < attempts:
                time.sleep(delay_seconds)
    raise last_error


def project_path(root_dir, configured_path):
    path = Path(configured_path)
    if path.is_absolute():
        return path
    return root_dir / path


def input_signature(file_paths):
    signature_parts = []
    for dataset_name, file_path in sorted(file_paths.items()):
        stat = file_path.stat()
        signature_parts.append(f"{dataset_name}:{file_path.name}:{stat.st_size}:{stat.st_mtime_ns}")
    return hashlib.md5("|".join(signature_parts).encode("utf-8")).hexdigest()


def read_raw_datasets(raw_dir, expected_files):
    datasets = {}
    file_paths = {}
    for dataset_name, file_name in expected_files.items():
        file_path = raw_dir / file_name
        if not file_path.exists():
            raise FileNotFoundError(f"Missing required raw file: {file_path}")

        logging.info("Loading %s from %s", dataset_name, file_path)
        datasets[dataset_name] = retry(lambda path=file_path: pd.read_csv(path))
        file_paths[dataset_name] = file_path

    return datasets, file_paths


def clean_price_column(series):
    cleaned = (
        series.astype("string")
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    return pd.to_numeric(cleaned, errors="coerce")


def clean_percent_column(series):
    cleaned = series.astype("string").str.replace("%", "", regex=False).str.strip()
    return pd.to_numeric(cleaned, errors="coerce") / 100


def convert_tf_to_bool(series):
    return series.map({"t": True, "f": False, True: True, False: False})


def normalize_lower_text(series):
    return series.astype("string").str.strip().str.lower()


def normalize_upper_text(series):
    return series.astype("string").str.strip().str.upper()


def bool_to_int(series):
    return series.map({True: 1, False: 0, "True": 1, "False": 0, "t": 1, "f": 0})


def profile_files(datasets):
    rows = []
    for dataset_name, df in datasets.items():
        rows.append(
            {
                "dataset": dataset_name,
                "rows": len(df),
                "columns": df.shape[1],
                "duplicate_rows": int(df.duplicated().sum()),
                "total_missing_values": int(df.isna().sum().sum()),
                "missing_value_pct": round(df.isna().sum().sum() / df.size * 100, 2),
            }
        )
    return pd.DataFrame(rows)


def clean_datasets(datasets):
    listings = datasets["listings"].copy()
    calendar = datasets["calendar"].copy()
    reviews = datasets["reviews"].copy()
    neighbourhoods = datasets["neighbourhoods"].copy()

    for df, columns in [
        (listings, ["last_scraped", "calendar_last_scraped", "host_since", "first_review", "last_review"]),
        (calendar, ["date"]),
        (reviews, ["date"]),
    ]:
        for column in columns:
            if column in df.columns:
                df[f"{column}_parsed"] = pd.to_datetime(df[column], errors="coerce")

    for df, columns in [
        (listings, ["host_is_superhost", "host_has_profile_pic", "host_identity_verified", "has_availability"]),
        (calendar, ["available"]),
    ]:
        for column in columns:
            if column in df.columns:
                df[f"{column}_bool"] = convert_tf_to_bool(df[column])

    for df, columns in [
        (listings, ["price"]),
        (calendar, ["price", "adjusted_price"]),
    ]:
        for column in columns:
            if column in df.columns:
                df[f"{column}_clean"] = clean_price_column(df[column])
                df[f"{column}_missing_flag"] = df[f"{column}_clean"].isna()

    for column in ["host_response_rate", "host_acceptance_rate"]:
        if column in listings.columns:
            listings[f"{column}_clean"] = clean_percent_column(listings[column])

    for column in ["property_type", "room_type"]:
        if column in listings.columns:
            listings[f"{column}_clean"] = normalize_lower_text(listings[column])

    listings["neighbourhood_cleansed_clean"] = normalize_upper_text(listings["neighbourhood_cleansed"])
    neighbourhoods["neighbourhood_clean"] = normalize_upper_text(neighbourhoods["neighbourhood"])

    listings["latitude_clean"] = pd.to_numeric(listings["latitude"], errors="coerce").round(5)
    listings["longitude_clean"] = pd.to_numeric(listings["longitude"], errors="coerce").round(5)
    listings["has_reviews"] = listings["number_of_reviews"] > 0
    reviews["comments_clean"] = reviews["comments"].fillna("").astype("string").str.strip()
    reviews["comments_missing_flag"] = reviews["comments"].isna()

    return {
        "listings_clean": listings,
        "calendar_clean": calendar,
        "reviews_clean": reviews,
        "neighbourhoods_clean": neighbourhoods,
    }


def enrich_datasets(cleaned):
    listings = cleaned["listings_clean"].copy()
    calendar = cleaned["calendar_clean"].copy()
    reviews = cleaned["reviews_clean"].copy()

    calendar["available_bool"] = calendar["available_bool"].astype("boolean")
    calendar_agg = (
        calendar.groupby("listing_id")
        .agg(
            calendar_days=("date_parsed", "count"),
            available_days=("available_bool", "sum"),
            min_calendar_date=("date_parsed", "min"),
            max_calendar_date=("date_parsed", "max"),
            calendar_minimum_nights_median=("minimum_nights", "median"),
            calendar_maximum_nights_median=("maximum_nights", "median"),
            calendar_price_non_null_count=("price_clean", "count"),
        )
        .reset_index()
    )
    calendar_agg["unavailable_days"] = calendar_agg["calendar_days"] - calendar_agg["available_days"]
    calendar_agg["availability_rate"] = calendar_agg["available_days"] / calendar_agg["calendar_days"]
    calendar_agg["calendar_price_available_flag"] = calendar_agg["calendar_price_non_null_count"] > 0

    reviews["comment_length"] = reviews["comments_clean"].fillna("").astype(str).str.len()
    review_agg = (
        reviews.groupby("listing_id")
        .agg(
            review_count_from_reviews=("id", "count"),
            unique_reviewers=("reviewer_id", "nunique"),
            first_review_date_from_reviews=("date_parsed", "min"),
            last_review_date_from_reviews=("date_parsed", "max"),
            avg_comment_length=("comment_length", "mean"),
            missing_comment_count=("comments_missing_flag", "sum"),
        )
        .reset_index()
    )

    neighbourhood_agg = (
        listings.groupby("neighbourhood_cleansed_clean")
        .agg(
            neighbourhood_listing_count=("id", "count"),
            neighbourhood_avg_price=("price_clean", "mean"),
            neighbourhood_avg_rating=("review_scores_rating", "mean"),
            neighbourhood_avg_availability_365=("availability_365", "mean"),
            neighbourhood_avg_reviews=("number_of_reviews", "mean"),
            neighbourhood_entire_home_count=("room_type_clean", lambda s: (s == "entire home/apt").sum()),
        )
        .reset_index()
    )
    neighbourhood_agg["neighbourhood_entire_home_share"] = (
        neighbourhood_agg["neighbourhood_entire_home_count"] / neighbourhood_agg["neighbourhood_listing_count"]
    )

    listing_master = listings.merge(calendar_agg, left_on="id", right_on="listing_id", how="left")
    listing_master = listing_master.merge(
        review_agg,
        left_on="id",
        right_on="listing_id",
        how="left",
        suffixes=("", "_reviews"),
    )
    listing_master = listing_master.merge(neighbourhood_agg, on="neighbourhood_cleansed_clean", how="left")
    listing_master = listing_master.drop(columns=[c for c in ["listing_id", "listing_id_reviews"] if c in listing_master.columns])
    listing_master = listing_master.copy()

    listing_master["host_portfolio_type"] = listing_master["calculated_host_listings_count"].apply(
        lambda value: "single-listing host" if value == 1 else "multi-listing host"
    )
    if {"host_since_parsed", "last_scraped_parsed"}.issubset(listing_master.columns):
        listing_master["host_tenure_months"] = (
            (listing_master["last_scraped_parsed"] - listing_master["host_since_parsed"]).dt.days / 30.44
        ).round()
    else:
        listing_master["host_tenure_months"] = pd.NA
    listing_master["review_activity_days"] = (
        listing_master["last_review_date_from_reviews"] - listing_master["first_review_date_from_reviews"]
    ).dt.days
    listing_master["review_frequency_per_month"] = (
        listing_master["review_count_from_reviews"] / (listing_master["review_activity_days"] / 30.44)
    )
    listing_master.loc[
        listing_master["review_activity_days"].isna() | (listing_master["review_activity_days"] <= 0),
        "review_frequency_per_month",
    ] = pd.NA
    listing_master["price_analysis_available_flag"] = listing_master["price_clean"].notna()
    listing_master["revenue_analysis_available_flag"] = listing_master["calendar_price_available_flag"]

    return {
        "calendar_listing_agg": calendar_agg,
        "review_listing_agg": review_agg,
        "neighbourhood_agg": neighbourhood_agg,
        "listing_master": listing_master,
    }


def build_sqlite_model(processed_dir, database_name, listing_master, calendar_clean, reviews_clean):
    database_path = processed_dir / database_name
    if database_path.exists():
        database_path.unlink()

    dim_host = (
        listing_master[
            [
                "host_id",
                "host_name",
                "host_location",
                "host_is_superhost_bool",
                "host_identity_verified_bool",
                "calculated_host_listings_count",
                "host_portfolio_type",
                "host_tenure_months",
            ]
        ]
        .sort_values("host_id")
        .drop_duplicates(subset=["host_id"])
        .copy()
    )
    dim_host["host_is_superhost"] = bool_to_int(dim_host["host_is_superhost_bool"])
    dim_host["host_identity_verified"] = bool_to_int(dim_host["host_identity_verified_bool"])
    dim_host = dim_host.drop(columns=["host_is_superhost_bool", "host_identity_verified_bool"])

    dim_neighbourhood = (
        listing_master[["neighbourhood_cleansed_clean"]]
        .drop_duplicates()
        .sort_values("neighbourhood_cleansed_clean")
        .reset_index(drop=True)
    )
    dim_neighbourhood["neighbourhood_id"] = dim_neighbourhood.index + 1
    dim_neighbourhood = dim_neighbourhood.rename(columns={"neighbourhood_cleansed_clean": "neighbourhood_name"})
    dim_neighbourhood = dim_neighbourhood[["neighbourhood_id", "neighbourhood_name"]]

    dim_room_type = (
        listing_master[["room_type_clean"]].drop_duplicates().sort_values("room_type_clean").reset_index(drop=True)
    )
    dim_room_type["room_type_id"] = dim_room_type.index + 1
    dim_room_type = dim_room_type.rename(columns={"room_type_clean": "room_type"})
    dim_room_type = dim_room_type[["room_type_id", "room_type"]]

    dim_listing = listing_master.merge(
        dim_neighbourhood,
        left_on="neighbourhood_cleansed_clean",
        right_on="neighbourhood_name",
        how="left",
    ).merge(dim_room_type, left_on="room_type_clean", right_on="room_type", how="left")
    dim_listing = dim_listing[
        [
            "id",
            "name",
            "host_id",
            "neighbourhood_id",
            "room_type_id",
            "property_type_clean",
            "accommodates",
            "bathrooms",
            "bedrooms",
            "beds",
            "latitude_clean",
            "longitude_clean",
        ]
    ].rename(
        columns={
            "id": "listing_id",
            "name": "listing_name",
            "property_type_clean": "property_type",
            "latitude_clean": "latitude",
            "longitude_clean": "longitude",
        }
    )

    fact_listing_snapshot = listing_master[
        [
            "id",
            "price_clean",
            "availability_365",
            "number_of_reviews",
            "review_scores_rating",
            "reviews_per_month",
            "calendar_days",
            "available_days",
            "unavailable_days",
            "availability_rate",
            "review_count_from_reviews",
            "unique_reviewers",
            "review_activity_days",
            "review_frequency_per_month",
            "price_analysis_available_flag",
            "revenue_analysis_available_flag",
        ]
    ].rename(columns={"id": "listing_id"}).copy()
    fact_listing_snapshot["price_analysis_available"] = bool_to_int(fact_listing_snapshot["price_analysis_available_flag"])
    fact_listing_snapshot["revenue_analysis_available"] = bool_to_int(fact_listing_snapshot["revenue_analysis_available_flag"])
    fact_listing_snapshot = fact_listing_snapshot.drop(
        columns=["price_analysis_available_flag", "revenue_analysis_available_flag"]
    )

    fact_calendar_availability = calendar_clean[
        ["listing_id", "date_parsed", "available_bool", "minimum_nights", "maximum_nights"]
    ].rename(columns={"date_parsed": "calendar_date", "available_bool": "available"}).copy()
    fact_calendar_availability["calendar_date"] = pd.to_datetime(
        fact_calendar_availability["calendar_date"], errors="coerce"
    ).dt.strftime("%Y-%m-%d")
    fact_calendar_availability["available"] = bool_to_int(fact_calendar_availability["available"])

    reviews_clean["comment_length"] = reviews_clean["comments_clean"].fillna("").astype(str).str.len()
    fact_review = reviews_clean[
        ["id", "listing_id", "date_parsed", "reviewer_id", "comment_length", "comments_missing_flag"]
    ].rename(
        columns={
            "id": "review_id",
            "date_parsed": "review_date",
            "comments_missing_flag": "comment_missing",
        }
    ).copy()
    fact_review["review_date"] = pd.to_datetime(fact_review["review_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    fact_review["comment_missing"] = bool_to_int(fact_review["comment_missing"])

    conn = sqlite3.connect(database_path)
    conn.execute("PRAGMA foreign_keys = ON;")
    for table_name, table_df in {
        "dim_host": dim_host,
        "dim_neighbourhood": dim_neighbourhood,
        "dim_room_type": dim_room_type,
        "dim_listing": dim_listing,
        "fact_listing_snapshot": fact_listing_snapshot,
        "fact_calendar_availability": fact_calendar_availability,
        "fact_review": fact_review,
    }.items():
        table_df.to_sql(table_name, conn, if_exists="replace", index=False)

    row_counts = []
    for table_name in [
        "dim_host",
        "dim_neighbourhood",
        "dim_room_type",
        "dim_listing",
        "fact_listing_snapshot",
        "fact_calendar_availability",
        "fact_review",
    ]:
        row_count = pd.read_sql_query(f"SELECT COUNT(*) AS row_count FROM {table_name}", conn)["row_count"].iloc[0]
        row_counts.append({"table": table_name, "row_count": row_count})
    conn.close()

    return database_path, pd.DataFrame(row_counts)


def build_lineage_report(config, processed_dir):
    rows = [
        {
            "output": "listings_clean.csv",
            "source": "raw listings.csv",
            "transformation": "price/date/boolean/text/geographic standardization and missing flags",
        },
        {
            "output": "calendar_clean.csv",
            "source": "raw calendar.csv",
            "transformation": "date parsing, t/f availability conversion, price standardization flags",
        },
        {
            "output": "reviews_clean.csv",
            "source": "raw reviews.csv",
            "transformation": "date parsing, safe review comment text, comment missing flag",
        },
        {
            "output": "listing_master.csv",
            "source": "listings_clean + calendar aggregate + review aggregate + neighbourhood aggregate",
            "transformation": "left joins by listing_id and neighbourhood, derived availability/review/host fields",
        },
        {
            "output": config["database_name"],
            "source": "listing_master.csv, calendar_clean.csv, reviews_clean.csv",
            "transformation": "SQLite star schema with dimension and fact tables",
        },
    ]
    return pd.DataFrame(rows)


def build_incremental_strategy_report():
    rows = [
        {
            "dataset": "listings",
            "incremental_key": "listing_id + scrape_date",
            "strategy": "Store each scrape as a new snapshot instead of overwriting old listing state.",
        },
        {
            "dataset": "calendar",
            "incremental_key": "listing_id + date",
            "strategy": "Upsert changed listing-date rows and keep latest availability values.",
        },
        {
            "dataset": "reviews",
            "incremental_key": "review_id",
            "strategy": "Append only new reviews because review ids should be stable and unique.",
        },
        {
            "dataset": "metadata",
            "incremental_key": "pipeline_run_id",
            "strategy": "Track run timestamp, input signature, row counts, output paths, and status.",
        },
    ]
    return pd.DataFrame(rows)


def run_pipeline(config_path, force=False):
    setup_logging()
    root_dir = Path(__file__).resolve().parents[1]
    config = load_config(config_path)

    raw_dir = project_path(root_dir, config["raw_dir"])
    processed_dir = project_path(root_dir, config["processed_dir"])
    reports_dir = project_path(root_dir, config["reports_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    run_started_at = datetime.now(timezone.utc).isoformat()
    pipeline_run_id = run_started_at.replace(":", "").replace("+", "_")
    logging.info("Starting pipeline run %s for %s", pipeline_run_id, config["city_name"])

    status = "success"
    error_message = ""
    metadata_rows = []

    try:
        raw_datasets, file_paths = read_raw_datasets(raw_dir, config["expected_files"])
        signature = input_signature(file_paths)
        file_profile = profile_files(raw_datasets)
        file_profile.to_csv(reports_dir / "3_5_pipeline_file_profile.csv", index=False)

        cleaned = clean_datasets(raw_datasets)
        enriched = enrich_datasets(cleaned)

        outputs = {}
        for output_name, df in {**cleaned, **enriched}.items():
            output_path = processed_dir / f"{output_name}.csv"
            df.to_csv(output_path, index=False)
            outputs[output_name] = output_path
            logging.info("Saved %s with %s rows", output_path, len(df))

        database_path, database_row_counts = build_sqlite_model(
            processed_dir,
            config["database_name"],
            enriched["listing_master"],
            cleaned["calendar_clean"],
            cleaned["reviews_clean"],
        )
        database_row_counts.to_csv(reports_dir / "3_5_pipeline_database_row_counts.csv", index=False)

        lineage_report = build_lineage_report(config, processed_dir)
        lineage_report.to_csv(reports_dir / "3_5_data_lineage.csv", index=False)

        incremental_strategy = build_incremental_strategy_report()
        incremental_strategy.to_csv(reports_dir / "3_5_incremental_strategy.csv", index=False)

        for dataset_name, df in raw_datasets.items():
            metadata_rows.append(
                {
                    "pipeline_run_id": pipeline_run_id,
                    "city_name": config["city_name"],
                    "dataset": dataset_name,
                    "stage": "raw_ingestion",
                    "row_count": len(df),
                    "column_count": df.shape[1],
                    "output_path": str(file_paths[dataset_name]),
                    "input_signature": signature,
                    "force_run": force,
                    "status": status,
                    "error_message": error_message,
                    "processed_at_utc": run_started_at,
                }
            )

        for output_name, output_path in outputs.items():
            df = cleaned.get(output_name)
            if df is None:
                df = enriched.get(output_name)
            metadata_rows.append(
                {
                    "pipeline_run_id": pipeline_run_id,
                    "city_name": config["city_name"],
                    "dataset": output_name,
                    "stage": "processed_output",
                    "row_count": len(df),
                    "column_count": df.shape[1],
                    "output_path": str(output_path),
                    "input_signature": signature,
                    "force_run": force,
                    "status": status,
                    "error_message": error_message,
                    "processed_at_utc": run_started_at,
                }
            )

        metadata_rows.append(
            {
                "pipeline_run_id": pipeline_run_id,
                "city_name": config["city_name"],
                "dataset": "sqlite_model",
                "stage": "database_output",
                "row_count": int(database_row_counts["row_count"].sum()),
                "column_count": None,
                "output_path": str(database_path),
                "input_signature": signature,
                "force_run": force,
                "status": status,
                "error_message": error_message,
                "processed_at_utc": run_started_at,
            }
        )

    except Exception as error:
        status = "failed"
        error_message = str(error)
        logging.exception("Pipeline failed")
        metadata_rows.append(
            {
                "pipeline_run_id": pipeline_run_id,
                "city_name": config.get("city_name", "unknown"),
                "dataset": "pipeline",
                "stage": "pipeline_run",
                "row_count": None,
                "column_count": None,
                "output_path": "",
                "input_signature": "",
                "force_run": force,
                "status": status,
                "error_message": error_message,
                "processed_at_utc": run_started_at,
            }
        )
        raise
    finally:
        metadata = pd.DataFrame(metadata_rows)
        metadata.to_csv(reports_dir / "3_5_pipeline_metadata.csv", index=False)
        logging.info("Saved pipeline metadata")

    logging.info("Pipeline completed successfully")


def main():
    parser = argparse.ArgumentParser(description="Run local Inside Airbnb data pipeline.")
    parser.add_argument("--config", default="config/pipeline_config.json", help="Path to pipeline config JSON.")
    parser.add_argument("--force", action="store_true", help="Force a full local pipeline run.")
    args = parser.parse_args()
    run_pipeline(args.config, force=args.force)


if __name__ == "__main__":
    main()
