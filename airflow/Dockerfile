FROM apache/airflow:3.4.0-python3.12

USER root
# lightGBM needs the OpenMP runtime
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /usr/local/bin/uv
ENV UV_PYTHON_DOWNLOADS=never UV_NO_CACHE=1

# Separate venv, so the ML dependencies cannot conflict with airflow's
WORKDIR /opt/fraud
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY README.md ./
COPY src ./src
# Editable install keeps RAW_DATA_PATH in data.py pointing at /opt/fraud/data
RUN uv sync --frozen --no-dev

USER airflow
WORKDIR /opt/airflow