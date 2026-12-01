import { describe, it, expect, beforeAll, afterAll, beforeEach } from 'vitest';
import crypto from 'node:crypto';
import type { Db, MongoClient } from 'mongodb';
import { Redis } from 'ioredis';
import {
  connectMongo,
  closeMongo,
  getContentMetadataCollection,
  getUserInteractionsCollection,
} from '../src/plugins/mongo.js';
import { env } from '../src/config/env.js';
import { handleRecommendationEvent } from '../src/modules/consumer/event-consumer.js';

describe('Interaction Ingestion Event Consumer (B3-1)', () => {
  let client: MongoClient;
  let db: Db;
  let dbName: string;
  let redis: Redis;

  beforeAll(async () => {
    await closeMongo();
    dbName = `test_rec_events_${crypto.randomUUID().replace(/-/g, '')}`;
    const conn = await connectMongo(`mongodb://localhost:27017/${dbName}`);
    client = conn.client;
    db = conn.db;
    redis = new Redis(env.REDIS_URL);
  });

  afterAll(async () => {
    await redis.quit();
    await db.dropDatabase();
    await closeMongo();
  });

  beforeEach(async () => {
    await getUserInteractionsCollection(db).deleteMany({});
    await getContentMetadataCollection(db).deleteMany({});
  });

  it('creates interaction row with weight 1.0 on core.post.liked', async () => {
    await handleRecommendationEvent(
      'core.post.liked',
      { postId: 'post_1', authorId: 'author_1', userId: 'user_1', at: new Date().toISOString() },
      { db, redis }
    );

    const row = await getUserInteractionsCollection(db).findOne({
      userId: 'user_1',
      contentType: 'post',
      contentId: 'post_1',
      interactionType: 'like',
    });
    expect(row).toBeTruthy();
    expect(row?.weight).toBe(1.0);
  });

  it('removes matching interaction row on core.post.unliked', async () => {
    await handleRecommendationEvent(
      'core.post.liked',
      { postId: 'post_2', authorId: 'author_1', userId: 'user_1', at: new Date().toISOString() },
      { db, redis }
    );
    await handleRecommendationEvent(
      'core.post.unliked',
      { postId: 'post_2', authorId: 'author_1', userId: 'user_1', at: new Date().toISOString() },
      { db, redis }
    );

    const row = await getUserInteractionsCollection(db).findOne({
      userId: 'user_1',
      contentType: 'post',
      contentId: 'post_2',
      interactionType: 'like',
    });
    expect(row).toBeNull();
  });

  it('treats duplicate like events idempotently (single row)', async () => {
    const payload = {
      postId: 'post_dup',
      authorId: 'author_1',
      userId: 'user_dup',
      at: new Date().toISOString(),
    };

    await handleRecommendationEvent('core.post.liked', payload, { db, redis });
    await handleRecommendationEvent('core.post.liked', payload, { db, redis });

    const count = await getUserInteractionsCollection(db).countDocuments({
      userId: 'user_dup',
      contentType: 'post',
      contentId: 'post_dup',
      interactionType: 'like',
    });
    expect(count).toBe(1);
  });

  it('stores weight 2.0 on core.content.shared', async () => {
    await handleRecommendationEvent(
      'core.content.shared',
      {
        contentType: 'reel',
        contentId: 'reel_share_1',
        byUserId: 'user_share',
        at: new Date().toISOString(),
      },
      { db, redis }
    );

    const row = await getUserInteractionsCollection(db).findOne({
      userId: 'user_share',
      contentType: 'reel',
      contentId: 'reel_share_1',
      interactionType: 'share',
    });
    expect(row).toBeTruthy();
    expect(row?.weight).toBe(2.0);
  });

  it('invalidates feed and similar Redis cache keys on interaction', async () => {
    const feedKey = 'feed:user_cache_1:first';
    const similarKey = 'similar:post:post_cache_1:user_cache_1';
    const unrelatedKey = 'feed:other_user:first';

    await redis.set(feedKey, 'cached-feed', 'EX', 60);
    await redis.set(similarKey, 'cached-similar', 'EX', 60);
    await redis.set(unrelatedKey, 'keep-me', 'EX', 60);

    await handleRecommendationEvent(
      'core.post.saved',
      { postId: 'post_cache_1', userId: 'user_cache_1', at: new Date().toISOString() },
      { db, redis }
    );

    expect(await redis.get(feedKey)).toBeNull();
    expect(await redis.get(similarKey)).toBeNull();
    expect(await redis.get(unrelatedKey)).toBe('keep-me');
    await redis.del(unrelatedKey);
  });
});
