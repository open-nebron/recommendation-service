# recommendation-service

ML-based recommendation microservice for Nebron (port 4006).

## Architecture & Embeddings

- **Primary embeddings**: OpenAI (`text-embedding-3-small`, 1536 dimensions) when `OPENAI_API_KEY` is configured.
- **Fallback embeddings**: Local HuggingFace transformer (`@xenova/transformers`, `Xenova/all-MiniLM-L6-v2`, 384 dimensions) when `OPENAI_API_KEY` is unset or when OpenAI requests fail.
- **Note on switching providers**: Existing vectors in `content_embeddings` record `embeddingDim` (`1536` vs `384`) and `embeddingProvider` (`openai` vs `xenova`). Because cosine similarity across different vector dimensions is invalid, filter comparisons by `embeddingDim` or run a full embedding rebuild when switching providers mid-deployment.
- **Graceful Degradation**: If `core-backend` is unreachable during personalized feed calculation, `/recommendations/feed` returns `503 recommendations_unavailable` so `web-frontend` transparently falls back to `core-backend`'s chronological `GET /feed`. `recommendation-service` only calls `core-backend` (never `chat-service`, `voice-service`, or `spaces-service`).

## Authentication Model

- User endpoints (`/recommendations/feed`, `/recommendations/users`, `/recommendations/similar-content`) verify RS256 JWTs issued by `auth-service`.
- Admin endpoints (`/admin/config`, `/admin/cache/invalidate`, `/admin/jobs/run`, `/admin/stats`, `/admin/recommendations/preview`) are gated by `INTERNAL_TOKEN` only; admin consoles must invoke them from a trusted server-side backend/proxy (e.g., Next.js Route Handler verifying `isAdmin` via `core-backend`), never directly from browser clients.

## Endpoints

- `GET /recommendations/feed` — Personalized blended feed (40% following, 30% embedding similarity, 20% trending, 10% discovery) with cold-start fallback & B2 private-account enforcement.
- `GET /recommendations/users` — Suggested creators (friends-of-friends, similar interests, popular).
- `GET /recommendations/similar-content` — Cosine-similar posts or reels respecting B2 privacy.
- `GET /admin/config`, `PATCH /admin/config` — Runtime tuning parameters in Redis (`config:override`).
- `POST /admin/cache/invalidate` — Pattern-based Redis cache clearing via `SCAN`.
- `POST /admin/jobs/run` — Trigger `embeddings`, `affinity`, or `similarity` batch job immediately.
- `GET /admin/stats` — Embeddings, interaction, affinity, similarity, and cache hit rate telemetry.
- `GET /health` — Service health, dependency checks (`mongo`, `redis`, `jwks`, `coreApi`), and active embeddings provider (`openai | xenova | degraded`).
- `GET /docs` — Interactive OpenAPI 3.1 documentation.

## Known Limitations (MVP)

- **Batch job latency**: Affinity recomputes every 6h and user similarity every 12h. Immediate interactions invalidate Redis caches (`feed:{userId}:*`, `similar:*`) to alter pool ordering on the next request, but underlying user affinity embeddings update on batch cycles or manual admin trigger.
- **Cold-start threshold**: Users with `< 5` interactions in the last 30 days receive trending public content until enough interactions accumulate.
- **Embedding dimensionality mismatch**: Switching between OpenAI (`1536` dims) and Xenova (`384` dims) mid-deployment produces incompatible vectors; comparisons filter by matching `embeddingDim`, so a full rebuild is required for unified coverage.
- **Cache stampede**: Clearing all feed caches under heavy load can recompute concurrent misses without per-user singleflight (`SET NX`) locking.
- **Post-query privacy candidate filtering**: Candidate pools fetch oversized batches from `core-backend` / local vectors and filter B2 private non-followed and blocked authors in application memory.
- **Diversity & Scale**: Blend scoring does not enforce MMR diversity constraints, uses static interaction weights, collects positive signals only, and computes pairwise similarity in O(n^2) over sampled candidates (without HNSW/Qdrant ANN indexing).

## Manual Verification Notes

- End-to-end personalization transitions (fresh user cold-start → 5 likes → affinity job run → personalized reason badges, plus privacy regression after follow approval) are verified manually or via targeted integration scripts alongside Playwright UI smoke tests.
