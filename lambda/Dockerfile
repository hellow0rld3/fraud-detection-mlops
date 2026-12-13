FROM public.ecr.aws/lambda/python:3.12

# LightGBM needs the OpenMP runtime
RUN dnf install -y libgomp && dnf clean all

COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /usr/local/bin/uv
ENV UV_PYTHON_DOWNLOADS=never UV_NO_CACHE=1

WORKDIR /build
COPY pyproject.toml uv.lock ./
RUN uv export --frozen --no-dev --no-emit-project -o requirements.txt \
    && uv pip install --python python3.12 --target "${LAMBDA_TASK_ROOT}" -r requirements.txt
COPY README.md ./
COPY src ./src
RUN uv pip install --python python3.12 --target "${LAMBDA_TASK_ROOT}" --no-deps .

WORKDIR ${LAMBDA_TASK_ROOT}
CMD ["fraud_detection.lambda_function.lambda_handler"]
