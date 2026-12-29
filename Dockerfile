FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml ./
COPY doctrace ./doctrace
COPY corpus ./corpus
COPY benchmarks ./benchmarks

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir . uvicorn

EXPOSE 8000

CMD ["uvicorn", "doctrace.api:demo_app", "--host", "0.0.0.0", "--port", "8000"]
