# recommendation-service

ML-based recommendation microservice for Nebron (port 4006).

## Architecture & Embeddings

- **Primary embeddings**: OpenAI (`text-embedding-3-small`, 1536 dimensions) when `OPENAI_API_KEY` is configured.
- **Fallback embeddings**: Local HuggingFace transformer (`@xenova/transformers`, `Xenova/all-MiniLM-L6-v2`, 384 dimensions) when `OPENAI_API_KEY` is unset or when OpenAI requests fail.
- **Note on switching providers**: Existing vectors in `content_embeddings` record `embeddingDim` (`1536` vs `384`) and `embeddingProvider` (`openai` vs `xenova`). Because cosine similarity across different vector dimensions is invalid, filter comparisons by `embeddingDim` or run a full embedding rebuild when switching providers mid-deployment.

## Endpoints

- `GET /health` — Service health, dependency checks (`mongo`, `redis`, `jwks`, `coreApi`), and active embeddings provider (`openai | xenova | degraded`).
- `GET /docs` — Interactive OpenAPI 3.1 documentation.
