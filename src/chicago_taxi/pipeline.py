"""Run the Chicago taxi ETL and model evaluation in Spark."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from datetime import date
from pathlib import Path
from time import perf_counter
from urllib.parse import unquote, urlsplit

from pyspark.sql import DataFrame, SparkSession, functions

from chicago_taxi.etl import MONTH, RunStorage, build_dataset, cached
from chicago_taxi.modeling import train_and_evaluate

LOGGER = logging.getLogger(__name__)
MONTHS_IN_YEAR = 12


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Directory or URI with monthly CSV files")
    parser.add_argument("--output", required=True, help="New directory or URI for run artifacts")
    parser.add_argument(
        "--start", required=True, type=date.fromisoformat, help="Inclusive first day of a month"
    )
    parser.add_argument(
        "--end", required=True, type=date.fromisoformat, help="Exclusive first day of a month"
    )
    parser.add_argument("--master", help="Optional Spark master, for example local[4]")
    args = parser.parse_args()
    try:
        _split_windows(args.start, args.end)
    except ValueError as error:
        parser.error(str(error))
    return args


def _split_windows(start: date, end: date) -> dict:
    val_start, test_start = _months_before(end, 2), _months_before(end, 1)
    if start.day != 1 or end.day != 1 or start >= val_start:
        raise ValueError(
            "The window must cover at least three complete calendar months, using first-of-month boundaries."
        )
    return {
        "train": (start, val_start),
        "validation": (val_start, test_start),
        "test": (test_start, end),
    }


def _months_before(day: date, months: int) -> date:
    month_number = day.year * MONTHS_IN_YEAR + day.month - 1 - months
    year, month = divmod(month_number, MONTHS_IN_YEAR)
    return date(year, month + 1, 1)


def _session(args: argparse.Namespace) -> SparkSession:
    session = SparkSession.builder.appName("Chicago taxi trip duration")
    if args.master:
        session = session.master(args.master)
    if args.master and args.master.startswith("local"):
        os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
        os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
        session = session.config("spark.sql.shuffle.partitions", 24).config(
            "spark.driver.memory", "6g"
        )
    output_uri = urlsplit(args.output)
    if output_uri.scheme in ("", "file"):
        output = Path(
            unquote(output_uri.path) if output_uri.scheme == "file" else args.output
        ).resolve()
        event_dir = output / "spark-events"
        event_dir.mkdir(parents=True, exist_ok=True)
        session = session.config("spark.eventLog.enabled", "true").config(
            "spark.eventLog.dir", event_dir.as_uri()
        )
    return session.config("spark.sql.session.timeZone", "UTC").getOrCreate()


def _run(args: argparse.Namespace, spark: SparkSession) -> None:
    storage = RunStorage(spark, args.output)
    storage.check_output()
    windows = _split_windows(args.start, args.end)
    start = perf_counter()
    clean, dataset_metrics = _prepare_dataset(args, spark, storage, windows)

    LOGGER.info("Fitting Spark ML and checking saved predictions")
    modeling_start = perf_counter()
    spark.sparkContext.setJobGroup("model", "Fit and evaluate duration regression")
    scores = _train_from_partitions(clean, windows, storage.path("model"))
    modeling_seconds = perf_counter() - modeling_start

    model_timings = scores.pop("model_timings")
    dataset_timings = dataset_metrics.pop("timings_seconds")
    metrics = {
        **dataset_metrics,
        "spark": {"version": spark.version, "master": spark.sparkContext.master},
        "timings_seconds": {
            **dataset_timings,
            "modeling": modeling_seconds,
            "selection": model_timings["selection"],
            "fit": model_timings["selected_fit"],
            "total": perf_counter() - start,
        },
        **scores,
    }
    storage.write_json("metrics.json", metrics)
    LOGGER.info("Metrics written to %s", storage.path("metrics.json"))


def _prepare_dataset(
    args: argparse.Namespace,
    spark: SparkSession,
    storage: RunStorage,
    windows: dict,
) -> tuple[DataFrame, dict]:
    """Publish the clean table and record its lineage and chronological coverage."""
    LOGGER.info("Reading CSV and publishing Parquet")
    etl_start = perf_counter()
    spark.sparkContext.setJobGroup("etl", "Validate trip records and write Parquet by month")
    source_stats = build_dataset(spark, args.input, args.start, args.end, storage)
    etl_seconds = perf_counter() - etl_start

    LOGGER.info("Checking trip counts for the training and evaluation windows")
    checks_start = perf_counter()
    spark.sparkContext.setJobGroup("data_checks", "Verify that every required month has trips")
    clean = spark.read.parquet(storage.path("processed"))
    counts = _month_counts(clean, args.start, args.end)
    clean_count = sum(counts.values())
    source_stats["duplicate_rows"] = (
        source_stats["rows"] - source_stats["invalid"]["excluded"] - clean_count
    )
    return clean, {
        "input": source_stats,
        "processed": {
            "rows": clean_count,
            "partitions": len(counts),
            "parquet_bytes": storage.directory_bytes("processed"),
        },
        "split": _split_metrics(windows, counts),
        "timings_seconds": {"etl": etl_seconds, "data_checks": perf_counter() - checks_start},
    }


def _train_from_partitions(clean: DataFrame, windows: dict, model_path: str) -> dict:
    with (
        cached(_select_months(clean, *windows["train"])) as train,
        cached(_select_months(clean, *windows["validation"])) as validation,
        cached(_select_months(clean, *windows["test"])) as test,
    ):
        return train_and_evaluate(train, validation, test, model_path)


def _month_counts(trips: DataFrame, start: date, end: date) -> dict[str, int]:
    counts = {row[MONTH]: row["count"] for row in trips.groupBy(MONTH).count().collect()}
    missing = []
    month = start
    while month < end:
        if month.strftime("%Y-%m") not in counts:
            missing.append(month.strftime("%Y-%m"))
        month = _months_before(month, -1)
    if missing:
        months = ", ".join(missing)
        raise ValueError(f"No usable trips in these required months: {months}.")
    return counts


def _split_metrics(windows: dict, counts: dict[str, int]) -> dict:
    metrics = {}
    for name, (start, end) in windows.items():
        rows = sum(
            count
            for month, count in counts.items()
            if start.isoformat()[:7] <= month < end.isoformat()[:7]
        )
        metrics[name] = {"start": start.isoformat(), "end": end.isoformat(), "rows": rows}
    return metrics


def _select_months(trips: DataFrame, start: date, end: date) -> DataFrame:
    # Filter on the Parquet partition column to skip other periods during each evaluation.
    return trips.where(
        (functions.col(MONTH) >= start.isoformat()[:7])
        & (functions.col(MONTH) < end.isoformat()[:7])
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = _arguments()
    with _session(args) as spark:
        _run(args, spark)


if __name__ == "__main__":
    main()
