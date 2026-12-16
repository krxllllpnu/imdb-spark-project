FROM spark:3.5.9-python3

USER root
RUN python3 -m pip install --no-cache-dir numpy==1.26.4
RUN mkdir -p /app/results && chown spark:spark /app/results
USER spark

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    PYSPARK_PYTHON=python3 \
    SPARK_LOCAL_IP=127.0.0.1

COPY --chown=spark:spark main.py extraction.py transformation.py analysis.py /app/

ENTRYPOINT ["/opt/spark/bin/spark-submit", "--master", "local[2]", "/app/main.py"]
