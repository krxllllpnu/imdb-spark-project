from pathlib import Path
import sys

from pyspark.sql import SparkSession

from extraction import read_imdb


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
        for name, frame in tables.items():
            print(name)
            frame.printSchema()
            frame.show(3, truncate=40)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
