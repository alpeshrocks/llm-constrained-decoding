FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends g++ make \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml uv.lock* README.md LICENSE Makefile ./
COPY cpp ./cpp
COPY src ./src

RUN make build-cpp && pip install --no-cache-dir .

CMD ["llm-constrained", "demo"]
