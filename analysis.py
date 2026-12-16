from time import perf_counter

from pyspark.ml.classification import (
    DecisionTreeClassifier, LogisticRegression, RandomForestClassifier,
)
from pyspark.ml.evaluation import MulticlassClassificationEvaluator, RegressionEvaluator
from pyspark.ml.feature import CountVectorizer, VectorAssembler
from pyspark.ml.regression import (
    DecisionTreeRegressor, LinearRegression, RandomForestRegressor,
)
from pyspark.sql import functions as F


def prepare_data(movies):
    data = (
        movies.filter((F.col("runtimeMinutes") > 0) & (F.size("genres") > 0))
        .withColumn("highRating", (F.col("averageRating") >= 7).cast("double"))
        .withColumn("bucket", F.pmod(F.xxhash64("tconst"), F.lit(5)))
    )
    train = data.filter("bucket != 0")
    test = data.filter("bucket = 0")
    # Learn the genre vocabulary only from training titles.
    encoder = CountVectorizer(inputCol="genres", outputCol="genreVec", binary=True).fit(train)
    assembler = VectorAssembler(
        inputCols=["startYear", "runtimeMinutes", "genreVec"], outputCol="features"
    )
    return [
        assembler.transform(encoder.transform(part))
        .select("features", "averageRating", "highRating").cache()
        for part in (train, test)
    ]


def compare_models(train, test, models, label, evaluators):
    results = {}
    for estimator in models:
        start = perf_counter()
        model = estimator.setLabelCol(label).fit(train)
        elapsed = perf_counter() - start
        name = type(estimator).__name__
        print(f"{name} | fit {elapsed:.2f} s")
        results[name] = {}
        for split, frame in (("train", train), ("test", test)):
            predictions = model.transform(frame).select(label, "prediction").cache()
            try:
                scores = {key: ev.evaluate(predictions) for key, ev in evaluators.items()}
                results[name][split] = scores
                print(split, *(f"{key}={value:.4f}" for key, value in scores.items()))
            finally:
                predictions.unpersist()
    for metric in evaluators:
        choose = min if metric == "rmse" else max
        best = choose(results, key=lambda name: results[name]["test"][metric])
        print(f"Найкраща модель за {metric} на тесті — {best}")
    metric = "rmse" if label == "averageRating" else "f1"
    for name, scores in results.items():
        gap = scores["train"][metric] - scores["test"][metric]
        deterioration = -gap if metric == "rmse" else gap
        print(f"{name} | погіршення {metric} на тесті відносно навчання {deterioration:+.4f}")


def analyze(movies):
    train, test = prepare_data(movies)
    try:
        for split, frame in (("train", train), ("test", test)):
            counts = frame.groupBy("highRating").count().collect()
            print(split, {int(row.highRating): row["count"] for row in counts})
            if len(counts) != 2:
                raise ValueError(f"Вибірка {split} має містити обидва класи")

        compare_models(train, test, [
            LinearRegression(regParam=0.01),
            DecisionTreeRegressor(maxDepth=5, seed=42),
            RandomForestRegressor(numTrees=50, maxDepth=7, seed=42),
        ], "averageRating", {
            name: RegressionEvaluator(labelCol="averageRating", metricName=name)
            for name in ("rmse", "r2")
        })
        # Precision, recall and F1 refer to the positive class (rating >= 7).
        compare_models(train, test, [
            LogisticRegression(regParam=0.01, maxIter=50),
            DecisionTreeClassifier(maxDepth=5, seed=42),
            RandomForestClassifier(numTrees=50, maxDepth=7, seed=42),
        ], "highRating", {
            name: MulticlassClassificationEvaluator(
                labelCol="highRating", metricName=metric, metricLabel=1.0
            )
            for name, metric in [
                ("accuracy", "accuracy"), ("precision", "precisionByLabel"),
                ("recall", "recallByLabel"), ("f1", "fMeasureByLabel"),
            ]
        })
    finally:
        train.unpersist()
        test.unpersist()
