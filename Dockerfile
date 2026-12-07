FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --locked --no-dev
ENV PATH="/app/.venv/bin:$PATH" MODEL_DIR=/app/models
# o modelo treinado (models/) é copiado na imagem: artefato imutável e versionado
COPY models ./models
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "avaliacoes_nlp.api:app", "--host", "0.0.0.0", "--port", "8000"]
