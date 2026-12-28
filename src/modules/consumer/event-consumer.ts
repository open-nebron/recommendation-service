import os from 'node:os';
import type { Db } from 'mongodb';
import { Redis } from 'ioredis';
import { env } from '../../config/env.js';
import {
  getContentEmbeddingsCollection,
  getContentMetadataCollection,
  getDb,
  getUserInteractionsCollection,
  type InteractionType,
  type RecContentType,
} from '../../plugins/mongo.js';
import { deleteKeysByPattern, getRedisClient } from '../../plugins/redis.js';
import { updateStreamingAffinity } from '../affinity/streaming.js';
import { batchComputeEmbeddings, constructSourceText } from '../embeddings/index.js';
import { tagReelMedia } from '../embeddings/media-tagger.js';

export interface ParsedStreamEvent {
  id: string;
  type: string;
  data: Record<string, any>;
}

const INTERACTION_WEIGHTS: Record<InteractionType, number> = {
  like: 1.0,
  save: 1.5,
  share: 2.0,
  comment: 1.0,
  view_long: 0.5,
};

function extractHashtags(text: string | null | undefined, explicitTags?: unknown): string[] {
  const set = new Set<string>();
  if (Array.isArray(explicitTags)) {
    for (const tag of explicitTags) {
      if (typeof tag === 'string' && tag.trim()) {
        set.add(tag.trim().replace(/^#/, '').toLowerCase());
      }
    }
  }
  if (typeof text === 'string' && text.length > 0) {
    const matches = text.match(/#[a-zA-Z0-9_]{1,50}/g);
    if (matches) {
      for (const m of matches) {
        set.add(m.slice(1).toLowerCase());
      }
    }
  }
  return Array.from(set);
}

async function recordInteraction(
  params: {
    userId: string;
    contentType: RecContentType;
    contentId: string;
    interactionType: InteractionType;
    at?: Date;
    authorId?: string;
    hashtags?: string[];
  },
  db: Db,
  redis?: Redis
): Promise<void> {
  const weight = INTERACTION_WEIGHTS[params.interactionType];
  const at = params.at ?? new Date();

  await getUserInteractionsCollection(db).updateOne(
    {
      interactionType: params.interactionType,
      userId: params.userId,
      contentType: params.contentType,
      contentId: params.contentId,
    },
    {
      $set: {
        weight,
        at,
      },
    },
    { upsert: true }
  );

  if (params.authorId) {
    await getContentMetadataCollection(db).updateOne(
      { contentType: params.contentType, contentId: params.contentId },
      {
        $setOnInsert: {
          contentType: params.contentType,
          contentId: params.contentId,
          authorId: params.authorId,
          hashtags: [],
          createdAt: at,
          updatedAt: at,
        },
      },
      { upsert: true }
    );
  }

  if (redis) {
    await Promise.all([
      updateStreamingAffinity(
        {
          userId: params.userId,
          contentType: params.contentType,
          contentId: params.contentId,
          interactionType: params.interactionType,
          deltaWeight: weight,
          authorId: params.authorId,
          hashtags: params.hashtags,
        },
        db,
        redis
      ),
      invalidateCachesForInteraction(redis, params.userId, params.contentType, params.contentId),
    ]);
  }
}

async function removeInteraction(
  params: {
    userId: string;
    contentType: RecContentType;
    contentId: string;
    interactionType: InteractionType;
  },
  db: Db,
  redis?: Redis
): Promise<void> {
  const existing = await getUserInteractionsCollection(db).findOneAndDelete({
    interactionType: params.interactionType,
    userId: params.userId,
    contentType: params.contentType,
    contentId: params.contentId,
  });

  if (redis) {
    const tasks: Promise<unknown>[] = [
      invalidateCachesForInteraction(redis, params.userId, params.contentType, params.contentId),
    ];
    if (existing && existing.weight > 0) {
      tasks.push(
        updateStreamingAffinity(
          {
            userId: params.userId,
            contentType: params.contentType,
            contentId: params.contentId,
            interactionType: params.interactionType,
            deltaWeight: -existing.weight,
          },
          db,
          redis
        )
      );
    }
    await Promise.all(tasks);
  }
}

export async function invalidateCachesForInteraction(
  redis: Redis,
  userId: string,
  contentType: RecContentType,
  contentId: string
): Promise<void> {
  await Promise.all([
    deleteKeysByPattern(redis, `feed:${userId}:*`),
    deleteKeysByPattern(redis, `users:${userId}*`),
    deleteKeysByPattern(redis, `similar:${contentType}:${contentId}:*`),
  ]);
}

function toDate(value: unknown): Date {
  if (value instanceof Date && !Number.isNaN(value.getTime())) return value;
  if (typeof value === 'string' || typeof value === 'number') {
    const parsed = new Date(value);
    if (!Number.isNaN(parsed.getTime())) return parsed;
  }
  return new Date();
}

export async function handleRecommendationEvent(
  eventType: string,
  rawData: unknown,
  deps: { db?: Db; redis?: Redis } = {}
): Promise<boolean> {
  const db = deps.db ?? getDb();
  const redis = deps.redis;
  const data = (rawData && typeof rawData === 'object' ? rawData : {}) as Record<string, any>;

  switch (eventType) {
    case 'core.post.liked': {
      if (!data.postId || !data.userId) return true;
      await recordInteraction(
        {
          userId: String(data.userId),
          contentType: 'post',
          contentId: String(data.postId),
          interactionType: 'like',
          at: toDate(data.at),
          authorId: typeof data.authorId === 'string' ? data.authorId : undefined,
        },
        db,
        redis
      );
      return true;
    }

    case 'core.post.unliked': {
      if (!data.postId || !data.userId) return true;
      await removeInteraction(
        {
          userId: String(data.userId),
          contentType: 'post',
          contentId: String(data.postId),
          interactionType: 'like',
        },
        db,
        redis
      );
      return true;
    }

    case 'core.post.saved': {
      if (!data.postId || !data.userId) return true;
      await recordInteraction(
        {
          userId: String(data.userId),
          contentType: 'post',
          contentId: String(data.postId),
          interactionType: 'save',
          at: toDate(data.at),
        },
        db,
        redis
      );
      return true;
    }

    case 'core.post.unsaved': {
      if (!data.postId || !data.userId) return true;
      await removeInteraction(
        {
          userId: String(data.userId),
          contentType: 'post',
          contentId: String(data.postId),
          interactionType: 'save',
        },
        db,
        redis
      );
      return true;
    }

    case 'core.content.shared': {
      const userId = data.byUserId || data.userId;
      if (!userId || !data.contentId) return true;
      if (data.contentType !== 'post' && data.contentType !== 'reel') {
        return true;
      }
      await recordInteraction(
        {
          userId: String(userId),
          contentType: data.contentType,
          contentId: String(data.contentId),
          interactionType: 'share',
          at: toDate(data.at),
        },
        db,
        redis
      );
      return true;
    }

    case 'core.reel.liked': {
      if (!data.reelId || !data.userId) return true;
      await recordInteraction(
        {
          userId: String(data.userId),
          contentType: 'reel',
          contentId: String(data.reelId),
          interactionType: 'like',
          at: toDate(data.at),
          authorId: typeof data.authorId === 'string' ? data.authorId : undefined,
        },
        db,
        redis
      );
      return true;
    }

    case 'core.reel.unliked': {
      if (!data.reelId || !data.userId) return true;
      await removeInteraction(
        {
          userId: String(data.userId),
          contentType: 'reel',
          contentId: String(data.reelId),
          interactionType: 'like',
        },
        db,
        redis
      );
      return true;
    }

    case 'core.reel.saved': {
      if (!data.reelId || !data.userId) return true;
      await recordInteraction(
        {
          userId: String(data.userId),
          contentType: 'reel',
          contentId: String(data.reelId),
          interactionType: 'save',
          at: toDate(data.at),
        },
        db,
        redis
      );
      return true;
    }

    case 'core.reel.unsaved': {
      if (!data.reelId || !data.userId) return true;
      await removeInteraction(
        {
          userId: String(data.userId),
          contentType: 'reel',
          contentId: String(data.reelId),
          interactionType: 'save',
        },
        db,
        redis
      );
      return true;
    }

    case 'core.comment.created': {
      const userId = data.commentAuthorId || data.userId;
      const isReel = data.targetType === 'reel' || (!!data.reelId && !data.postId);
      const contentType: RecContentType = isReel ? 'reel' : 'post';
      const contentId = isReel ? data.reelId || data.postId : data.postId;
      if (!userId || !contentId) return true;
      await recordInteraction(
        {
          userId: String(userId),
          contentType,
          contentId: String(contentId),
          interactionType: 'comment',
          at: toDate(data.at),
          authorId: typeof data.postAuthorId === 'string' ? data.postAuthorId : undefined,
        },
        db,
        redis
      );
      return true;
    }

    case 'core.content.viewed_long': {
      // TODO: core.content.viewed_long is not yet emitted by core-backend; handle gracefully when emitted
      if (!data.userId || !data.contentId) return true;
      if (data.contentType !== 'post' && data.contentType !== 'reel') return true;
      await recordInteraction(
        {
          userId: String(data.userId),
          contentType: data.contentType,
          contentId: String(data.contentId),
          interactionType: 'view_long',
          at: toDate(data.at),
        },
        db,
        redis
      );
      return true;
    }

    case 'core.post.created': {
      if (!data.postId) return true;
      const body = typeof data.body === 'string' ? data.body : '';
      const title = typeof data.title === 'string' ? data.title : null;
      const caption = typeof data.caption === 'string' ? data.caption : null;
      const hashtags = extractHashtags(`${title ?? ''} ${caption ?? ''} ${body}`, data.hashtags);
      const createdAt = toDate(data.createdAt ?? data.at);

      await getContentMetadataCollection(db).updateOne(
        { contentType: 'post', contentId: String(data.postId) },
        {
          $set: {
            authorId: String(data.authorId ?? ''),
            title,
            caption,
            body,
            hashtags,
            createdAt,
            updatedAt: new Date(),
          },
        },
        { upsert: true }
      );
      return true;
    }

    case 'core.reel.created': {
      if (!data.reelId) return true;
      const reelId = String(data.reelId);
      const caption = typeof data.caption === 'string' ? data.caption : '';
      const hashtags = extractHashtags(caption, data.hashtags);
      const videoUrl = typeof data.videoUrl === 'string' && data.videoUrl.trim() ? data.videoUrl.trim() : null;
      const createdAt = toDate(data.createdAt ?? data.at);

      await getContentMetadataCollection(db).updateOne(
        { contentType: 'reel', contentId: reelId },
        {
          $set: {
            authorId: String(data.authorId ?? ''),
            caption,
            hashtags,
            ...(videoUrl ? { videoUrl } : {}),
            createdAt,
            updatedAt: new Date(),
          },
        },
        { upsert: true }
      );

      // Fire-and-forget local Whisper + frame tagging so newly uploaded reels get rich embeddings
      if (videoUrl) {
        void (async () => {
          const tagged = await tagReelMedia({
            videoUrl,
            durationHintSec: typeof data.duration === 'number' ? data.duration : undefined,
            caption,
          });
          if (!tagged) return;
          const now = new Date();
          await getContentMetadataCollection(db).updateOne(
            { contentType: 'reel', contentId: reelId },
            {
              $set: {
                transcript: tagged.transcript,
                mediaTags: tagged.mediaTags,
                mediaProfile: tagged.mediaProfile,
                updatedAt: now,
              },
            }
          );
          const sourceText = constructSourceText({
            contentType: 'reel',
            caption,
            hashtags,
            transcript: tagged.transcript,
            mediaTags: tagged.mediaTags,
          });
          const [emb] = await batchComputeEmbeddings([sourceText], { db });
          if (emb && emb.dim > 0) {
            await getContentEmbeddingsCollection(db).updateOne(
              { contentType: 'reel', contentId: reelId },
              {
                $set: {
                  embedding: emb.embedding,
                  embeddingDim: emb.dim,
                  embeddingProvider: emb.provider,
                  hash: emb.hash,
                  updatedAt: now,
                },
              },
              { upsert: true }
            );
          }
        })().catch((err) => {
          console.warn('[Consumer] Auto media tagging failed for reel', reelId, err?.message || err);
        });
      }
      return true;
    }

    case 'core.rec.feedback': {
      if (data.userId && redis) {
        const uid = String(data.userId);
        await Promise.all([
          deleteKeysByPattern(redis, `feed:${uid}:*`),
          deleteKeysByPattern(redis, `users:${uid}*`),
        ]);
      }
      return true;
    }

    default:
      return true;
  }
}

export interface StreamConsumerOptions {
  redisUrl?: string;
  streamName?: string;
  groupName?: string;
  consumerName?: string;
  dlqStream?: string;
  maxRetries?: number;
  blockTimeoutMs?: number;
}

export class RecommendationEventConsumer {
  private redis: Redis | null = null;
  private isRunning = false;
  private loopPromise: Promise<void> | null = null;
  private readonly redisUrl: string;
  private readonly streamName: string;
  private readonly groupName: string;
  private readonly consumerName: string;
  private readonly dlqStream: string;
  private readonly maxRetries: number;
  private readonly blockTimeoutMs: number;
  private readonly retryCounts = new Map<string, number>();

  constructor(options: StreamConsumerOptions = {}) {
    this.redisUrl = options.redisUrl ?? env.REDIS_URL;
    this.streamName = options.streamName ?? env.EVENTS_STREAM;
    this.groupName = options.groupName ?? env.CONSUMER_GROUP;
    this.consumerName = options.consumerName ?? os.hostname();
    this.dlqStream = options.dlqStream ?? `${this.streamName}.rec.dlq`;
    this.maxRetries = options.maxRetries ?? 3;
    this.blockTimeoutMs = options.blockTimeoutMs ?? 2000;
  }

  public async start(): Promise<void> {
    if (this.isRunning) return;

    this.redis = new Redis(this.redisUrl, {
      maxRetriesPerRequest: null,
      lazyConnect: false,
    });

    this.isRunning = true;
    await this.initConsumerGroup();
    this.loopPromise = this.consumeLoop();
  }

  public async stop(): Promise<void> {
    this.isRunning = false;
    if (this.loopPromise) {
      await this.loopPromise;
      this.loopPromise = null;
    }
    if (this.redis) {
      await this.redis.quit();
      this.redis = null;
    }
  }

  private async initConsumerGroup(): Promise<void> {
    if (!this.redis) return;
    try {
      await this.redis.xgroup('CREATE', this.streamName, this.groupName, '$', 'MKSTREAM');
    } catch (err: any) {
      if (!err?.message?.includes('BUSYGROUP')) {
        console.error('[RecEventConsumer] Failed to create consumer group:', err?.message);
      }
    }
  }

  public parseMessage(messageId: string, rawFields: string[]): ParsedStreamEvent {
    const fields: Record<string, string> = {};
    for (let i = 0; i < rawFields.length; i += 2) {
      fields[rawFields[i]] = rawFields[i + 1];
    }

    const rawPayload = fields.payload || fields.event;
    if (rawPayload) {
      try {
        const parsed = JSON.parse(rawPayload);
        return {
          id: messageId,
          type: parsed.type || fields.type || 'unknown',
          data: parsed.data || parsed,
        };
      } catch {
        // fall through
      }
    }

    if (fields.type) {
      let data: any = fields.data;
      if (typeof data === 'string') {
        try {
          data = JSON.parse(data);
        } catch {
          // keep string
        }
      }
      if (!data) {
        const { type: _t, ...rest } = fields;
        data = rest;
      }
      return { id: messageId, type: fields.type, data };
    }

    return { id: messageId, type: 'unknown', data: fields };
  }

  private async consumeLoop(): Promise<void> {
    while (this.isRunning && this.redis) {
      try {
        const response = (await (this.redis as any).xreadgroup(
          'GROUP',
          this.groupName,
          this.consumerName,
          'BLOCK',
          this.blockTimeoutMs,
          'COUNT',
          20,
          'STREAMS',
          this.streamName,
          '>'
        )) as [string, [string, string[]][]][] | null;

        if (!response || response.length === 0) continue;

        const cacheRedis = getRedisClient();
        for (const [, messages] of response) {
          for (const [messageId, rawFields] of messages) {
            const event = this.parseMessage(messageId, rawFields);
            try {
              await handleRecommendationEvent(event.type, event.data, {
                db: getDb(),
                redis: cacheRedis,
              });
              await this.redis.xack(this.streamName, this.groupName, messageId);
              this.retryCounts.delete(messageId);
            } catch (err: any) {
              const retries = (this.retryCounts.get(messageId) ?? 0) + 1;
              this.retryCounts.set(messageId, retries);
              if (retries >= this.maxRetries) {
                await this.redis.xadd(
                  this.dlqStream,
                  '*',
                  'type',
                  event.type,
                  'payload',
                  JSON.stringify(event.data),
                  'error',
                  String(err?.message ?? 'unknown')
                );
                await this.redis.xack(this.streamName, this.groupName, messageId);
                this.retryCounts.delete(messageId);
              }
            }
          }
        }
      } catch (err: any) {
        if (!this.isRunning) break;
        console.error('[RecEventConsumer] Loop error:', err?.message);
        await new Promise((resolve) => setTimeout(resolve, 1000));
      }
    }
  }
}

export const recommendationEventConsumer = new RecommendationEventConsumer();
