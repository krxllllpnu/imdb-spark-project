from pathlib import Path

from pyspark.sql import DataFrame, SparkSession, functions as F


SCHEMAS = {
    "title.basics": """
        tconst STRING, titleType STRING, primaryTitle STRING, originalTitle STRING,
        isAdult INT, startYear INT, endYear INT, runtimeMinutes INT, genres STRING
    """,
    "title.ratings": "tconst STRING, averageRating DOUBLE, numVotes BIGINT",
    "title.crew": "tconst STRING, directors STRING, writers STRING",
    "name.basics": """
        nconst STRING, primaryName STRING, birthYear INT, deathYear INT,
        primaryProfession STRING, knownForTitles STRING
    """,
}
LIST_FIELDS = {"genres", "directors", "writers", "primaryProfession", "knownForTitles"}


def read_imdb(spark: SparkSession, directory: Path) -> dict[str, DataFrame]:
    tables = {}
    for name, schema in SCHEMAS.items():
        frame = spark.read.csv(
            (directory / f"{name}.tsv").as_uri(),
            schema=schema, header=True, enforceSchema=False, sep="\t",
            quote="", nullValue=r"\N", mode="FAILFAST",
        )
        for column in frame.columns:
            if column in LIST_FIELDS:
                frame = frame.withColumn(column, F.split(column, ","))
        if not frame.take(1):
            raise ValueError(f"Порожня таблиця {name}")
        tables[name] = frame
    return tables
