FROM python:3.13-slim

WORKDIR /app
RUN useradd --create-home app && chown app /app
USER app
ENV PATH=/home/app/.local/bin:$PATH PYTHONUNBUFFERED=1

COPY --chown=app pyproject.toml README.md ./
COPY --chown=app src ./src
RUN pip install --user --no-cache-dir -e .

COPY --chown=app corpus ./corpus
COPY --chown=app evals ./evals
# Bake the model weights and the index into the image, so containers start ready and offline.
RUN hybrid-rag index && python -c "from hybrid_rag.config import get_settings as s; \
from hybrid_rag.encoders import CrossEncoderReranker as C; C(s())"

EXPOSE 8000
HEALTHCHECK --start-period=30s CMD python -c \
  "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/healthz', timeout=3)"
CMD ["hybrid-rag", "serve", "--host", "0.0.0.0"]
