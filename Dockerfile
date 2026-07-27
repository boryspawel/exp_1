FROM python:3.12-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/workspace/src \
    PYTHONPYCACHEPREFIX=/tmp/pycache

WORKDIR /workspace

RUN groupadd --gid 10001 app \
    && useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin app

COPY --chown=10001:10001 pyproject.toml README.md ./
COPY --chown=10001:10001 src/ ./src/
COPY --chown=10001:10001 tests/ ./tests/

RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.5.1

USER 10001:10001

CMD ["python", "-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py"]
