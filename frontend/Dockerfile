FROM node:22.24.0-bookworm-slim AS build
WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
COPY evaluation/datasets/ /app/evaluation/datasets/
COPY evaluation/results/ /app/evaluation/results/
RUN npm run build

FROM caddy:2.10-alpine
COPY --from=build /app/frontend/dist /srv
COPY deploy/Caddyfile /etc/caddy/Caddyfile
