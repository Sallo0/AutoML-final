"""Read trip records, measure source quality, and publish partitioned Parquet."""

from __future__ import annotations

import json
from contextlib import closing, contextmanager
from datetime import date

from pyspark.sql import DataFrame, SparkSession, functions, types

TRIP_ID = "trip_id"
START_TIME = "trip_start_timestamp"
PICKUP_AREA = "pickup_community_area"
DROPOFF_AREA = "dropoff_community_area"
TRIP_SECONDS = "trip_seconds"
ACTUAL_MINUTES = "actual_minutes"
MONTH = "month"
ROW_COUNT = "rows"
EXCLUDED = "excluded"
EXCLUSION_REASONS = ("invalid_id", "invalid_time", "outside_window", "invalid_duration")

TRIP_SCHEMA = types.StructType(
    [
        types.StructField(TRIP_ID, types.StringType()),
        types.StructField(START_TIME, types.TimestampNTZType()),
        types.StructField(PICKUP_AREA, types.IntegerType()),
        types.StructField(DROPOFF_AREA, types.IntegerType()),
        types.StructField(TRIP_SECONDS, types.DoubleType()),
    ]
)
UNKNOWN_AREA = 0
LAST_AREA = 77


class RunStorage:
    """Use the same Hadoop filesystem configuration for Spark and run metadata."""

    def __init__(self, spark: SparkSession, output: str):
        context = spark.sparkContext
        self._path_type = context._jvm.org.apache.hadoop.fs.Path
        self._conf = context._jsc.hadoopConfiguration()
        self._root = self._path_type(output)
        self._fs = self._root.getFileSystem(self._conf)

    def path(self, name: str) -> str:
        return self._path_type(self._root, name).toString()

    def check_output(self) -> None:
        for name in (
            "metrics.json",
            "processed",
            "model",
            "etl-plan.txt",
        ):
            path = self._path_type(self.path(name))
            if self._fs.exists(path):
                raise ValueError(
                    f"Output already contains {name}. --output must point to a new directory."
                )
        self._fs.mkdirs(self._root)

    def input_bytes(self, files: list[str]) -> int:
        size = 0
        for name in files:
            path = self._path_type(name)
            filesystem = path.getFileSystem(self._conf)
            size += filesystem.getFileStatus(path).getLen()
        return size

    def directory_bytes(self, name: str) -> int:
        path = self._path_type(self.path(name))
        return self._fs.getContentSummary(path).getLength()

    def write_text(self, name: str, text: str) -> None:
        path = self._path_type(self.path(name))
        with closing(self._fs.create(path, False)) as stream:
            stream.write(bytearray(text.encode("utf-8")))

    def write_json(self, name: str, document: dict) -> None:
        serialized = json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False)
        self.write_text(name, f"{serialized}\n")


@contextmanager
def cached(frame: DataFrame):
    cached_frame = frame.persist()
    try:
        yield cached_frame
    finally:
        cached_frame.unpersist()


def build_dataset(
    spark: SparkSession, source: str, start: date, end: date, storage: RunStorage
) -> dict:
    """Publish clean records and return measurements of the source and parsing rules."""
    trips = (
        spark.read.schema(TRIP_SCHEMA)
        .option("header", True)
        .option("enforceSchema", False)
        .option("timestampNTZFormat", "yyyy-MM-dd'T'HH:mm:ss[.SSS]")
        .csv(f"{source.rstrip('/')}/*.csv")
    )
    files = trips.inputFiles()
    with cached(_classify(trips, start, end)) as classified:
        counts = (
            classified.agg(
                functions.count(functions.lit(1)).alias(ROW_COUNT),
                *[
                    functions.count(functions.when(functions.col(flag), 1)).alias(flag)
                    for flag in (
                        *EXCLUSION_REASONS,
                        "unknown_area",
                        "unknown_dropoff_area",
                        EXCLUDED,
                    )
                ],
            )
            .first()
            .asDict()
        )
        if counts[ROW_COUNT] == counts[EXCLUDED]:
            raise ValueError("No valid trip records were found inside the requested date window.")
        # Co-locate each month to avoid one Parquet file per upstream partition per month.
        clean = _unique_trips(classified).repartition(MONTH)
        plan = spark.sparkContext._jvm.PythonSQLUtils.explainString(
            clean._jdf.queryExecution(), "formatted"
        )
        storage.write_text("etl-plan.txt", f"{plan}\n")
        clean.write.option("compression", "snappy").partitionBy(MONTH).parquet(
            storage.path("processed")
        )

    return {
        ROW_COUNT: counts.pop(ROW_COUNT),
        "csv_bytes": storage.input_bytes(files),
        "files": len(files),
        "invalid": counts,
    }


def _classify(trips: DataFrame, start: date, end: date) -> DataFrame:
    area = functions.col(PICKUP_AREA)
    dropoff = functions.col(DROPOFF_AREA)
    seconds = functions.col(TRIP_SECONDS)
    day = functions.to_date(START_TIME)
    trip_id = functions.col(TRIP_ID)
    outside_window = (day < functions.lit(start)) | (day >= functions.lit(end))
    known_area = functions.coalesce(area.between(1, LAST_AREA), functions.lit(False))
    known_dropoff = functions.coalesce(dropoff.between(1, LAST_AREA), functions.lit(False))
    invalid_duration = seconds.isNull() | functions.isnan(seconds)
    invalid_duration = invalid_duration | (seconds <= 0) | (seconds == float("inf"))
    invalid_flags = [functions.col(name) for name in EXCLUSION_REASONS]
    month = functions.date_format(START_TIME, "yyyy-MM")
    return (
        trips.withColumn(MONTH, month)
        .withColumn(TRIP_ID, functions.trim(TRIP_ID))
        .withColumn("invalid_id", trip_id.isNull() | (trip_id == ""))
        .withColumn("invalid_time", day.isNull())
        .withColumn("outside_window", functions.coalesce(outside_window, functions.lit(False)))
        .withColumn("invalid_duration", invalid_duration)
        .withColumn("unknown_area", ~known_area)
        .withColumn("unknown_dropoff_area", ~known_dropoff)
        .withColumn(EXCLUDED, functions.greatest(*invalid_flags))
    )


def _unique_trips(classified: DataFrame) -> DataFrame:
    valid = classified.where(~functions.col(EXCLUDED)).select(
        TRIP_ID,
        START_TIME,
        MONTH,
        functions.when(functions.col("unknown_area"), functions.lit(UNKNOWN_AREA))
        .otherwise(functions.col(PICKUP_AREA))
        .alias(PICKUP_AREA),
        functions.when(functions.col("unknown_dropoff_area"), functions.lit(UNKNOWN_AREA))
        .otherwise(functions.col(DROPOFF_AREA))
        .alias(DROPOFF_AREA),
        (functions.col(TRIP_SECONDS) / 60).alias(ACTUAL_MINUTES),
    )
    # Keep one record per source ID. The fixed ordering makes conflicting copies reproducible.
    fields = [START_TIME, PICKUP_AREA, DROPOFF_AREA, ACTUAL_MINUTES, MONTH]
    return (
        valid.groupBy(TRIP_ID)
        .agg(functions.min(functions.struct(*fields)).alias("trip"))
        .select(TRIP_ID, "trip.*")
    )
