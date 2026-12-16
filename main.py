from pathlib import Path
import sys

from pyspark.sql import SparkSession

from extraction import read_imdb
from transformation import describe_tables, business_questions


def main() -> None:
    directory = Path(sys.argv[1] if len(sys.argv) > 1 else "/data").resolve()
    spark = (
        SparkSession.builder.appName("imdb-spark-project")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "16")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    try:
        tables = read_imdb(spark, directory)
        describe_tables(tables)
        for question, answer in business_questions(tables):
            print(question)
            answer.show(100, truncate=False)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
