FROM node:22-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY web ./
RUN npm run build

FROM python:3.13-slim
WORKDIR /app
COPY pyproject.toml ./
COPY documind ./documind
RUN pip install --no-cache-dir -e .
COPY --from=web /web/dist ./web/dist
# The volume takes over this folder's owner, so the app can write to it without being root.
RUN useradd --system app && mkdir /data && chown app /data
USER app
ENV DB_PATH=/data/documind.db
EXPOSE 8030
CMD ["uvicorn", "--factory", "documind.api:create_app", "--host", "0.0.0.0", "--port", "8030"]
