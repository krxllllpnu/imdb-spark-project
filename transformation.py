from pyspark.sql import Window, functions as F
from pyspark.sql.types import NumericType


def describe_tables(tables):
    for name, frame in tables.items():
        print(name)
        frame.printSchema()
        metrics = [F.count("*").alias("rows")]
        for field in frame.schema:
            col = field.name
            metrics.append(F.count(col).alias(col))
            if isinstance(field.dataType, NumericType):
                metrics.extend([
                    F.min(col).alias(col + "_min"),
                    F.percentile_approx(col, 0.5).alias(col + "_median"),
                    F.avg(col).alias(col + "_mean"),
                    F.stddev(col).alias(col + "_std"),
                    F.max(col).alias(col + "_max"),
                ])
        stats = frame.agg(*metrics).first()
        print(f"{name} | {stats.rows} рядків | {len(frame.columns)} стовпців")
        for field in frame.schema:
            col = field.name
            print(f"{col} | пропуски {stats.rows - stats[col]}", end="")
            if isinstance(field.dataType, NumericType):
                for metric in ("min", "median", "mean", "std", "max"):
                    print(f" | {metric} {stats[col + '_' + metric]}", end="")
            print()


def select_movies(tables):
    # Єдина вибірка для порівняння завершених років і достатньо відомих фільмів.
    return (
        tables["title.basics"]
        .filter((F.col("titleType") == "movie") & F.col("startYear").between(2010, 2025))
        .join(F.broadcast(tables["title.ratings"].filter(F.col("numVotes") >= 10000)), "tconst")
        .select("tconst", "primaryTitle", "startYear", "genres", "runtimeMinutes",
                "averageRating", "numVotes")
    )


def business_questions(tables, movies):
    by_genre = movies.withColumn("genre", F.explode("genres"))
    try:
        yield "1. Які 10 фільмів тривалістю до 90 хвилин мають найвищий рейтинг?", (
            movies.filter(F.col("runtimeMinutes").between(1, 90))
            .orderBy(F.desc("averageRating"), F.desc("numVotes"), "tconst")
            .select("primaryTitle", "startYear", "runtimeMinutes", "averageRating", "numVotes")
            .limit(10)
        )
        yield "2. У яких жанрах найвищий середній рейтинг серед жанрів зі 100+ фільмами?", (
            by_genre.groupBy("genre")
            .agg(F.count("*").alias("films"), F.avg("averageRating").alias("rating"))
            .filter(F.col("films") >= 100)
            .orderBy(F.desc("rating"), "genre")
            .select("genre", "films", F.round("rating", 3).alias("rating"))
            .limit(10)
        )
        yield "3. Як змінювалася медіанна тривалість фільмів за роками?", (
            movies.filter(F.col("runtimeMinutes") > 0)
            .groupBy("startYear")
            .agg(F.median("runtimeMinutes").alias("medianMinutes"), F.count("*").alias("films"))
            .orderBy("startYear")
        )
        year = Window.partitionBy("startYear").orderBy(
            F.desc("averageRating"), F.desc("numVotes"), "tconst"
        )
        yield "4. Який фільм мав найвищий рейтинг у кожному році?", (
            movies.withColumn("place", F.row_number().over(year))
            .filter(F.col("place") == 1)
            .select("startYear", "primaryTitle", "averageRating", "numVotes")
            .orderBy("startYear")
        )
        genre = Window.partitionBy("genre").orderBy(F.desc("numVotes"), "tconst")
        yield "5. Які два фільми зібрали найбільше голосів у кожному жанрі?", (
            by_genre.withColumn("place", F.row_number().over(genre))
            .filter(F.col("place") <= 2)
            .select("genre", "place", "primaryTitle", "startYear", "numVotes")
            .orderBy("genre", "place")
        )
        directors = (
            tables["title.crew"].join(F.broadcast(movies.select("tconst")), "tconst")
            .select("tconst", F.explode("directors").alias("nconst"))
            .groupBy("nconst").agg(F.countDistinct("tconst").alias("films"))
            .orderBy(F.desc("films"), "nconst").limit(10)
        )
        yield "6. Які 10 режисерів зняли найбільше фільмів у вибірці?", (
            tables["name.basics"].join(directors, "nconst", "right")
            .select("nconst", "primaryName", "films")
            .orderBy(F.desc("films"), "nconst")
        )
    finally:
        movies.unpersist()
