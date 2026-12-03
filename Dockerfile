# Fitted: FastAPI backend + static frontend + OpenSCAD (WebAssembly, run with Node).
FROM node:22-bookworm-slim AS node

FROM python:3.12-slim-bookworm
COPY --from=node /usr/local/bin/node /usr/local/bin/node
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 libgomp1 fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces runs the container as user 1000
RUN useradd -m -u 1000 app
WORKDIR /home/app/fitted

COPY backend/requirements.txt backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt

COPY --chown=app:app backend/scad/package.json backend/scad/package-lock.json backend/scad/
COPY --from=node /usr/local/lib/node_modules/npm /usr/local/lib/node_modules/npm
RUN cd backend/scad && node /usr/local/lib/node_modules/npm/bin/npm-cli.js ci --omit=dev --no-audit --no-fund

COPY --chown=app:app backend/app backend/app
COPY --chown=app:app backend/scad/run.mjs backend/scad/run.mjs
COPY --chown=app:app backend/scad/paraglider backend/scad/paraglider
COPY --chown=app:app backend/samples backend/samples
COPY --chown=app:app frontend frontend

USER app
ENV FITTED_DATA_DIR=/tmp/fitted PORT=7860 PYTHONUNBUFFERED=1
EXPOSE 7860
CMD ["sh", "-c", "cd backend && uvicorn app.main:app --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips='*'"]
