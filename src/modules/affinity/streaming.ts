import type { Db } from 'mongodb';
import type { Redis } from 'ioredis';
import {
  getContentEmbeddingsCollection,
  getContentMetadataCollection,
  type InteractionType,
  type RecContentType,
} from '../../plugins/mongo.js';

export const STREAMING_AFFINITY_TTL_SECONDS = 7 * 24 * 60 * 60; // 7 days
export const SESSION_AFFINITY_TTL_SECONDS = 30 * 60; // 30 minutes
export const MAX_STREAMING_EMBEDDINGS = 200;

export function affinityStreamKey(userId: string): string {
  return `aff:stream:${userId}`;
}

export function affinityWindowKey(userId: string): string {
  return `affinity:window:${userId}`;
}

export function affinityEmbeddingsKey(userId: string): string {
  return `aff:embeddings:${userId}`;
}

export function sessionAffinityKey(userId: string): string {
  return `session:aff:${userId}`;
}

export function sessionActiveKey(userId: string): string {
  return `session:active:${userId}`;
}

export interface SessionAffinityState {
  hasActiveSession: boolean;
  sessionAuthors: Map<string, number>;
  maxSessionAuthorWeight: number;
  sessionHashtags: Map<string, number>;
  maxSessionHashtagWeight: number;
}

const SESSION_ELIGIBLE_EVENTS = new Set<InteractionType>([
  'like',
  'comment',
  'save',
  'view_long',
]);

/**
 * Updates Redis streaming affinity hashes (`aff:stream:{userId}`), bounded embeddings
 * list (`aff:embeddings:{userId}`), and 30-min session affinity (`session:aff:{userId}`).
 */
export async function updateStreamingAffinity(
  params: {
    userId: string;
    contentType: RecContentType;
    contentId: string;
    interactionType: InteractionType;
    deltaWeight: number;
    authorId?: string;
    hashtags?: string[];
  },
  db: Db,
  redis: Redis | null | undefined
): Promise<void> {
  if (!redis || !params.userId || params.deltaWeight === 0) {
    return;
  }

  let authorId = params.authorId;
  let hashtags = (params.hashtags ?? []).map((h) => h.replace(/^#/, '').toLowerCase()).filter(Boolean);

  const [metaDoc, embDoc] = await Promise.all([
    !authorId || hashtags.length === 0
      ? getContentMetadataCollection(db)
          .findOne({ contentType: params.contentType, contentId: params.contentId })
          .catch(() => null)
      : Promise.resolve(null),
    params.deltaWeight > 0
      ? getContentEmbeddingsCollection(db)
          .findOne({ contentType: params.contentType, contentId: params.contentId })
          .catch(() => null)
      : Promise.resolve(null),
  ]);

  if (metaDoc) {
    if (!authorId && metaDoc.authorId) authorId = metaDoc.authorId;
    if (hashtags.length === 0 && Array.isArray(metaDoc.hashtags)) {
      hashtags = metaDoc.hashtags.map((h) => h.replace(/^#/, '').toLowerCase()).filter(Boolean);
    }
  }

  const streamKey = affinityStreamKey(params.userId);
  const windowKey = affinityWindowKey(params.userId);
  const embKey = affinityEmbeddingsKey(params.userId);

  const pipeline = redis.pipeline();
  pipeline.hincrbyfloat(streamKey, `affinity:type:${params.contentType}`, params.deltaWeight);

  if (authorId) {
    pipeline.hincrbyfloat(streamKey, `affinity:author:${authorId}`, params.deltaWeight);
  }
  for (const tag of hashtags) {
    pipeline.hincrbyfloat(streamKey, `affinity:hashtag:${tag}`, params.deltaWeight);
  }

  pipeline.expire(streamKey, STREAMING_AFFINITY_TTL_SECONDS);
  pipeline.setex(windowKey, STREAMING_AFFINITY_TTL_SECONDS, '1');

  if (
    params.deltaWeight > 0 &&
    embDoc &&
    embDoc.embeddingDim > 0 &&
    Array.isArray(embDoc.embedding) &&
    embDoc.embedding.length === embDoc.embeddingDim
  ) {
    pipeline.lpush(
      embKey,
      JSON.stringify({
        weight: params.deltaWeight,
        dim: embDoc.embeddingDim,
        embedding: embDoc.embedding,
      })
    );
    pipeline.ltrim(embKey, 0, MAX_STREAMING_EMBEDDINGS - 1);
    pipeline.expire(embKey, STREAMING_AFFINITY_TTL_SECONDS);
  }

  // Session-based short-term interest (30-min rolling window)
  if (params.deltaWeight > 0 && SESSION_ELIGIBLE_EVENTS.has(params.interactionType)) {
    const sessKey = sessionAffinityKey(params.userId);
    const activeKey = sessionActiveKey(params.userId);
    if (authorId) {
      pipeline.hincrby(sessKey, `session:author:${authorId}`, 1);
    }
    for (const tag of hashtags) {
      pipeline.hincrby(sessKey, `session:hashtag:${tag}`, 1);
    }
    pipeline.expire(sessKey, SESSION_AFFINITY_TTL_SECONDS);
    pipeline.setex(activeKey, SESSION_AFFINITY_TTL_SECONDS, '1');
  }

  await pipeline.exec().catch(() => {});
}

/**
 * Reads active 30-min session affinity from Redis if `session:active:{userId}` exists.
 */
export async function loadSessionAffinity(
  redis: Redis | null | undefined,
  userId: string
): Promise<SessionAffinityState> {
  const empty: SessionAffinityState = {
    hasActiveSession: false,
    sessionAuthors: new Map(),
    maxSessionAuthorWeight: 0,
    sessionHashtags: new Map(),
    maxSessionHashtagWeight: 0,
  };

  if (!redis || !userId) return empty;

  try {
    const isActive = await redis.exists(sessionActiveKey(userId));
    if (!isActive) return empty;

    const hash = await redis.hgetall(sessionAffinityKey(userId));
    const sessionAuthors = new Map<string, number>();
    const sessionHashtags = new Map<string, number>();
    let maxSessionAuthorWeight = 0;
    let maxSessionHashtagWeight = 0;

    for (const [field, rawVal] of Object.entries(hash)) {
      const val = Number(rawVal);
      if (!Number.isFinite(val) || val <= 0) continue;

      if (field.startsWith('session:author:')) {
        const authorId = field.slice('session:author:'.length);
        if (authorId) {
          sessionAuthors.set(authorId, val);
          if (val > maxSessionAuthorWeight) maxSessionAuthorWeight = val;
        }
      } else if (field.startsWith('session:hashtag:')) {
        const tag = field.slice('session:hashtag:'.length).toLowerCase();
        if (tag) {
          sessionHashtags.set(tag, val);
          if (val > maxSessionHashtagWeight) maxSessionHashtagWeight = val;
        }
      }
    }

    return {
      hasActiveSession: true,
      sessionAuthors,
      maxSessionAuthorWeight,
      sessionHashtags,
      maxSessionHashtagWeight,
    };
  } catch {
    return empty;
  }
}
