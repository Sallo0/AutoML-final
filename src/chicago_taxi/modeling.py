"""Fit and evaluate the median baseline and the Spark ML duration model."""

from __future__ import annotations

from math import isclose
from time import perf_counter

from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import OneHotEncoder, SQLTransformer, StringIndexer, VectorAssembler
from pyspark.ml.regression import LinearRegression, LinearRegressionModel
from pyspark.sql import DataFrame, functions

from chicago_taxi.etl import (
    ACTUAL_MINUTES,
    DROPOFF_AREA,
    LAST_AREA,
    PICKUP_AREA,
    START_TIME,
    TRIP_ID,
    UNKNOWN_AREA,
    cached,
)

FEATURES = "features"
RAW_PREDICTION = "raw_prediction"
PREDICTION = "prediction_minutes"
VAL_MAE = "val_mae_minutes"

REGULARIZATION_VALUES = (0.001, 0.01)
HUBER_EPSILON = 1.35
SOLVER_TOLERANCE = 1e-4
PREDICTION_TOLERANCE_MINUTES = 1e-9


def train_and_evaluate(
    train: DataFrame, validation: DataFrame, test: DataFrame, model_path: str
) -> dict:
    median_minutes = train.agg(functions.percentile_approx(ACTUAL_MINUTES, 0.5)).first()[0]
    evaluator = RegressionEvaluator(
        labelCol=ACTUAL_MINUTES,
        predictionCol=PREDICTION,
        metricName="mae",
    )
    baseline = {
        "median_minutes": median_minutes,
        VAL_MAE: evaluator.evaluate(
            validation.withColumn(PREDICTION, functions.lit(median_minutes))
        ),
        "test_mae_minutes": evaluator.evaluate(
            test.withColumn(PREDICTION, functions.lit(median_minutes))
        ),
    }

    trained, candidates, selection_seconds = _select_model(train, validation, evaluator)
    best = min(candidates, key=lambda score: score[VAL_MAE])
    test_mae = evaluator.evaluate(trained.transform(test))
    trained.write().save(model_path)
    examples = _check_reloaded_model(trained, model_path, test)
    return {
        "baseline": baseline,
        "model": {
            "name": "Huber regression on trip minutes with pickup, dropoff and time interactions",
            "reg_param": best["reg_param"],
            "epsilon": HUBER_EPSILON,
            VAL_MAE: best[VAL_MAE],
            "test_mae_minutes": test_mae,
            "candidates": candidates,
            "reloaded": True,
        },
        "examples": examples,
        "model_timings": {"selected_fit": best["fit_seconds"], "selection": selection_seconds},
    }


def _select_model(train: DataFrame, validation: DataFrame, evaluator: RegressionEvaluator) -> tuple:
    start = perf_counter()
    feature_model = _feature_pipeline().fit(train)
    inverse = SQLTransformer(
        statement=(f"SELECT *, GREATEST(0D, {RAW_PREDICTION}) AS {PREDICTION} FROM __THIS__")
    )
    labeled_features = feature_model.transform(train).select(FEATURES, ACTUAL_MINUTES)
    validation_features = feature_model.transform(validation).select(FEATURES, ACTUAL_MINUTES)
    with (
        cached(labeled_features) as training_features,
        cached(validation_features) as validation_features,
    ):
        training_features.count()
        validation_features.count()
        fitted = [
            _fit_candidate(training_features, validation_features, inverse, evaluator, reg_param)
            for reg_param in REGULARIZATION_VALUES
        ]
    best_model, _ = min(fitted, key=lambda candidate: candidate[1][VAL_MAE])
    model = PipelineModel([*feature_model.stages, best_model, inverse])
    return model, [score for _, score in fitted], perf_counter() - start


def _fit_candidate(
    train: DataFrame,
    validation: DataFrame,
    inverse: SQLTransformer,
    evaluator: RegressionEvaluator,
    reg_param: float,
) -> tuple[LinearRegressionModel, dict]:
    fit_started = perf_counter()
    regression = LinearRegression(
        featuresCol=FEATURES,
        labelCol=ACTUAL_MINUTES,
        predictionCol=RAW_PREDICTION,
        regParam=reg_param,
        solver="l-bfgs",
        loss="huber",
        epsilon=HUBER_EPSILON,
        maxIter=100,
        tol=SOLVER_TOLERANCE,
    ).fit(train)
    fit_seconds = perf_counter() - fit_started
    predictions = inverse.transform(regression.transform(validation))
    return regression, {
        "reg_param": reg_param,
        VAL_MAE: evaluator.evaluate(predictions),
        "fit_seconds": fit_seconds,
    }


def _feature_pipeline() -> Pipeline:
    # Calendar features use the recorded Chicago wall clock.
    calendar = SQLTransformer(
        statement=f"""
        SELECT *,
            CONCAT(area_name, '|', hour_name) AS area_hour,
            CONCAT(area_name, '|', day_name) AS area_day,
            CONCAT(day_name, '|', hour_name) AS day_hour,
            CONCAT(area_name, '|', day_name, '|', hour_name) AS area_day_hour,
            CONCAT(dropoff_name, '|', hour_name) AS dropoff_hour,
            CONCAT(dropoff_name, '|', day_name) AS dropoff_day,
            CONCAT(area_name, '|', dropoff_name) AS area_dropoff
        FROM (
            SELECT *,
                CAST(CASE WHEN pickup_community_area BETWEEN 1 AND {LAST_AREA}
                    THEN pickup_community_area ELSE {UNKNOWN_AREA} END AS STRING) AS area_name,
                CAST(CASE WHEN dropoff_community_area BETWEEN 1 AND {LAST_AREA}
                    THEN dropoff_community_area ELSE {UNKNOWN_AREA} END AS STRING) AS dropoff_name,
                CAST(DAYOFWEEK(trip_start_timestamp) AS STRING) AS day_name,
                CAST(HOUR(trip_start_timestamp) AS STRING) AS hour_name
            FROM __THIS__
        )
    """
    )
    categories = [
        "area_name",
        "dropoff_name",
        "day_name",
        "hour_name",
        "area_hour",
        "area_day",
        "day_hour",
        "area_day_hour",
        "dropoff_hour",
        "dropoff_day",
        "area_dropoff",
    ]
    indexed = [f"{name}_index" for name in categories]
    vectors = [f"{name}_vector" for name in categories]
    indexing = StringIndexer(
        inputCols=categories,
        outputCols=indexed,
        stringOrderType="alphabetAsc",
        handleInvalid="keep",
    )
    encoding = OneHotEncoder(
        inputCols=indexed, outputCols=vectors, dropLast=False, handleInvalid="keep"
    )
    assembler = VectorAssembler(inputCols=vectors, outputCol=FEATURES)
    return Pipeline(stages=[calendar, indexing, encoding, assembler])


def _check_reloaded_model(original: PipelineModel, model_path: str, test: DataFrame) -> list:
    columns = [TRIP_ID, START_TIME, PICKUP_AREA, DROPOFF_AREA]
    sample = test.select(*columns, ACTUAL_MINUTES).orderBy(TRIP_ID).limit(5)
    inference_input = sample.select(*columns)
    reloaded = PipelineModel.load(model_path)
    expected = original.transform(inference_input).select(TRIP_ID, PREDICTION)
    observed = reloaded.transform(inference_input).select(TRIP_ID, PREDICTION)
    comparison = expected.join(observed.withColumnRenamed(PREDICTION, "reloaded_minutes"), TRIP_ID)
    delta = functions.col(PREDICTION) - functions.col("reloaded_minutes")
    difference = comparison.agg(functions.max(functions.abs(delta))).first()[0]
    if difference is None or not isclose(difference, 0, abs_tol=PREDICTION_TOLERANCE_MINUTES):
        raise ValueError("The reloaded model did not reproduce the original predictions.")
    rows = (
        sample.join(observed, TRIP_ID)
        .orderBy(TRIP_ID)
        .select(
            functions.col(START_TIME).cast("string").alias(START_TIME),
            PICKUP_AREA,
            DROPOFF_AREA,
            ACTUAL_MINUTES,
            PREDICTION,
        )
        .collect()
    )
    return [row.asDict() for row in rows]
