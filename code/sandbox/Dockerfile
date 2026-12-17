FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN useradd --uid 65532 --no-create-home --shell /usr/sbin/nologin sandbox
WORKDIR /opt/harness
COPY evaluate.py worker.py /opt/harness/
USER 65532:65532
ENTRYPOINT ["python", "/opt/harness/evaluate.py"]
