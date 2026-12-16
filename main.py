import csv
import sys
from pathlib import Path

from pyspark.sql import SparkSession

from extraction import read_imdb
from analysis import analyze
from transformation import describe_tables, business_questions, select_movies


RESULT_FILES = (
    "01_short_movies.csv",
    "02_genre_ratings.csv",
    "03_runtime_by_year.csv",
    "04_best_by_year.csv",
    "05_most_voted_by_genre.csv",
    "06_directors.csv",
)


def write_answers(questions, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    for filename, (question, answer) in zip(RESULT_FILES, questions, strict=True):
        path = output / filename
        print(question)
        # Each ranked or grouped answer is small enough for one local CSV.
        with path.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(answer.columns)
            for row in answer.collect():
                writer.writerow(row)
                print(*row, sep=" | ")
        print(path)


def main() -> None:
    directory = Path(sys.argv[1] if len(sys.argv) > 1 else "/data").resolve()
    output = Path(sys.argv[2] if len(sys.argv) > 2 else "results").resolve()
    spark = (
        SparkSession.builder.appName("imdb-spark-project")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "16")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    try:
        tables = read_imdb(spark, directory)
        movies = select_movies(tables).cache()
        analyze(movies)
        describe_tables(tables)
        write_answers(business_questions(tables, movies), output)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
