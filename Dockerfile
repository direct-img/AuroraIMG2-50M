FROM python:3.14.9-slim@sha256:35caba83af2fe6da9a5d922f9b0156f21d1246a48278c58a08bd253303ba42e8
COPY --from=ghcr.io/astral-sh/uv:0.9.30@sha256:538e0b39736e7feae937a65983e49d2ab75e1559d35041f9878b7b7e51de91e4 /uv /usr/local/bin/uv
WORKDIR /app
COPY requirements.txt .
# Bytecode is compiled here and never written at run time (PYTHONDONTWRITEBYTECODE). The image ships without it, and the
# app user can't save any, so every health check recompiled its imports and each refused write stayed in the kernel's
# cache: about 32 KB a check, 90 MB a day, counted against the container's memory limit
RUN uv pip install --system --no-cache -r requirements.txt && python -m compileall -q /usr/local/lib/python3.14
COPY model model
COPY app.py .
RUN useradd --system --uid 10001 app
USER app
# One malloc arena per request thread left the idle container at 85-130 MB after the models were dropped; with two it is ~45.
# onnxruntime's official builds report to Microsoft (mobile.events.data.microsoft.com) unless ORT_DISABLE_TELEMETRY is set
ENV PORT=8080 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MALLOC_ARENA_MAX=2 ORT_DISABLE_TELEMETRY=1
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health', timeout=4)"
CMD ["python", "app.py"]
