FROM python:3.15-slim AS builder
WORKDIR /build
COPY pyproject.toml ./
COPY src ./src
RUN pip wheel --no-deps --wheel-dir /wheels .

FROM python:3.15-slim
LABEL org.opencontainers.image.source="https://github.com/siva9800/titanic-survival-predictor" \
      org.opencontainers.image.description="Titanic survival prediction API"
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY --from=builder /wheels /wheels
COPY web/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir /wheels/*.whl -r /tmp/requirements.txt \
    && rm -rf /wheels /tmp/requirements.txt \
    && useradd --create-home --uid 10001 appuser
COPY web/ ./web/
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=15s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)" || exit 1
CMD ["uvicorn", "web.app:app", "--host", "0.0.0.0", "--port", "8000"]
