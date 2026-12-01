import { describe, it, expect, beforeAll, afterAll } from 'vitest';
import crypto from 'node:crypto';
import type { FastifyInstance } from 'fastify';
import type { Db } from 'mongodb';
import { connectMongo, closeMongo } from '../src/plugins/mongo.js';
import { getRedisClient, closeRedis } from '../src/plugins/redis.js';
import { jwksService } from '../src/plugins/jwt.js';
import { buildApp } from '../src/app.js';

describe('Health Endpoint (B3-1)', () => {
  let db: Db;
  let dbName: string;
  let mongoUrl: string;
  let app: FastifyInstance;

  beforeAll(async () => {
    await closeMongo();
    dbName = `test_rec_health_${crypto.randomUUID().replace(/-/g, '')}`;
    mongoUrl = `mongodb://localhost:27017/${dbName}`;
    const conn = await connectMongo(mongoUrl);
    db = conn.db;
    const redis = getRedisClient();
    await redis.ping();
    jwksService.setLocalJwks({ keys: [{ kty: 'RSA', kid: 'k1', n: 'abc', e: 'AQAB' }] });
  });

  afterAll(async () => {
    if (app) await app.close();
    try {
      const conn = await connectMongo(mongoUrl);
      await conn.db.dropDatabase();
    } catch {
      // already dropped
    }
    await closeMongo();
    await closeRedis();
  });

  it('reports active embeddings provider and model accurately', async () => {
    app = await buildApp({
      healthDeps: {
        checkCoreApi: async () => true,
        getEmbeddingsStatus: () => ({
          provider: 'openai',
          model: 'text-embedding-3-small',
        }),
      },
    });

    const res = await app.inject({ method: 'GET', url: '/health' });
    expect(res.statusCode).toBe(200);
    const body = res.json();
    expect(body).toEqual({
      status: 'ok',
      mongo: 'ok',
      redis: 'ok',
      jwks: 'ok',
      coreApi: 'ok',
      embeddingsProvider: 'openai',
      embeddingsModel: 'text-embedding-3-small',
      version: '1.0.0',
    });
    await app.close();
  });

  it('reports coreApi degraded with HTTP 200 when core-backend is unreachable', async () => {
    app = await buildApp({
      healthDeps: {
        checkCoreApi: async () => false,
        getEmbeddingsStatus: () => ({
          provider: 'xenova',
          model: 'Xenova/all-MiniLM-L6-v2',
        }),
      },
    });

    const res = await app.inject({ method: 'GET', url: '/health' });
    expect(res.statusCode).toBe(200);
    const body = res.json();
    expect(body.status).toBe('degraded');
    expect(body.coreApi).toBe('degraded');
    expect(body.embeddingsProvider).toBe('xenova');
    await app.close();
  });

  it('returns 503 when mongo is down', async () => {
    await db.dropDatabase();
    await closeMongo();

    app = await buildApp({
      healthDeps: {
        checkCoreApi: async () => true,
        getEmbeddingsStatus: () => ({
          provider: 'xenova',
          model: 'Xenova/all-MiniLM-L6-v2',
        }),
      },
    });

    const res = await app.inject({ method: 'GET', url: '/health' });
    expect(res.statusCode).toBe(503);
    const body = res.json();
    expect(body.status).toBe('degraded');
    expect(body.mongo).toBe('down');
    await app.close();

    // Reconnect so afterAll teardown succeeds cleanly
    const conn = await connectMongo(mongoUrl);
    db = conn.db;
  });
});
