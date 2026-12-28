# Multi-stage Dockerfile for Nebron recommendation-service microservice

# Stage 1: Build TypeScript source
FROM node:20-slim AS builder

WORKDIR /app

# Copy dependency manifests and vendored contracts
COPY package*.json tsconfig.json ./
COPY vendor/ ./vendor/

# Install dependencies
RUN npm install

# Copy source code and compile
COPY src/ ./src/
RUN npm run build

# Stage 2: Production runner
FROM node:20-slim AS runner

WORKDIR /app

RUN apt-get update \
  && apt-get install -y --no-install-recommends wget ca-certificates ffmpeg \
  && rm -rf /var/lib/apt/lists/* \
  && groupadd -g 1001 appgroup \
  && useradd -u 1001 -g appgroup -m -s /bin/sh appuser \
  && mkdir -p /tmp/xenova-cache \
  && chown -R 1001:1001 /tmp/xenova-cache

ENV NODE_ENV=production
ENV PORT=4006
ENV XENOVA_CACHE_DIR=/tmp/xenova-cache

COPY package*.json ./
COPY vendor/ ./vendor/
RUN npm install --omit=dev && npm cache clean --force

COPY --from=builder --chown=1001:1001 /app/dist ./dist

USER 1001

EXPOSE 4006

HEALTHCHECK --interval=15s --timeout=3s --start-period=15s --retries=3 \
  CMD wget --no-verbose --tries=1 --spider http://127.0.0.1:4006/health || exit 1

CMD ["node", "dist/index.js"]
