import { MongoClient, ObjectId, type Collection, type Db } from 'mongodb';
import { env } from '../config/env.js';

export type RecContentType = 'post' | 'reel';
export type InteractionType = 'like' | 'save' | 'share' | 'comment' | 'view_long';
export type EmbeddingProvider = 'openai' | 'xenova' | 'none';

export interface ContentEmbeddingDocument {
  contentType: RecContentType;
  contentId: string;
  embedding: number[];
  embeddingDim: number;
  embeddingProvider: EmbeddingProvider;
  hash: string;
  updatedAt: Date;
}

export interface UserInteractionDocument {
  userId: string;
  contentType: RecContentType;
  contentId: string;
  interactionType: InteractionType;
  weight: number;
  at: Date;
}

export interface UserContentAffinityDocument {
  userId: string;
  topContentTypes: { post: number; reel: number };
  topHashtags: Array<{ tag: string; weight: number }>;
  topAuthors: Array<{ authorId: string; weight: number }>;
  embedding: number[];
  embeddingDim: number;
  updatedAt: Date;
}

export interface UserSimilarityDocument {
  userId: string;
  neighbors: Array<{ userId: string; similarity: number }>;
  updatedAt: Date;
}

export interface RecommendationCacheLogDocument {
  userId: string;
  endpoint: string;
  cacheKey: string;
  servedAt: Date;
}

export type NegativeSignalTargetType = 'content' | 'author' | 'topic';
export type NegativeSignalReason =
  | 'not_interested'
  | 'show_fewer_like_this'
  | 'mute_author'
  | 'report';

export interface NegativeSignalDocument {
  _id?: unknown;
  userId: string;
  targetType: NegativeSignalTargetType;
  targetId: string;
  reason: NegativeSignalReason;
  at: Date;
}

export type ExperimentStatus = 'draft' | 'running' | 'stopped';

export interface ExperimentVariant {
  key: string;
  weight: number;
  config: Record<string, unknown>;
}

export interface ExperimentDocument {
  _id?: ObjectId;
  key: string;
  name: string;
  description: string;
  variants: ExperimentVariant[];
  status: ExperimentStatus;
  startedAt: Date | null;
  stoppedAt: Date | null;
  createdAt: Date;
}

export interface ExperimentExposureDocument {
  _id?: ObjectId;
  experimentKey: string;
  variantKey: string;
  userId: string;
  contentType: RecContentType;
  contentId: string;
  at: Date;
}

export interface ExperimentMetricsDocument {
  _id?: ObjectId;
  experimentKey: string;
  variantKey: string;
  date: string;
  exposures: number;
  engagements: {
    like: number;
    comment: number;
    share: number;
    save: number;
    viewLong: number;
  };
  uniqueEngaged: number;
  ctr: number;
}

export interface ReelMediaProfile {
  durationSec: number;
  hasAudio: boolean;
  audioRms: number;
  brightness: number;
  saturation: number;
  motionScore: number;
  dominantTone: 'warm' | 'cool' | 'neutral';
  taggedAt: Date;
  tagVersion: string;
}

export interface ContentMetadataDocument {
  contentType: RecContentType;
  contentId: string;
  authorId: string;
  title?: string | null;
  caption?: string | null;
  body?: string | null;
  videoUrl?: string | null;
  transcript?: string | null;
  mediaTags?: string[];
  mediaProfile?: ReelMediaProfile | null;
  hashtags: string[];
  createdAt: Date;
  updatedAt: Date;
}

let client: MongoClient | null = null;
let db: Db | null = null;

export async function connectMongo(
  url: string = env.MONGO_URL
): Promise<{ client: MongoClient; db: Db }> {
  if (client && db) {
    return { client, db };
  }

  client = new MongoClient(url, {
    maxPoolSize: 20,
    minPoolSize: 2,
    serverSelectionTimeoutMS: 5000,
    connectTimeoutMS: 5000,
  });

  await client.connect();
  db = client.db();

  await ensureIndexes(db);
  return { client, db };
}

export async function ensureIndexes(database: Db): Promise<void> {
  const contentEmbeddings = database.collection<ContentEmbeddingDocument>('content_embeddings');
  await contentEmbeddings.createIndex(
    { contentType: 1, contentId: 1 },
    { unique: true, name: 'idx_content_embeddings_type_id_unique' }
  );
  await contentEmbeddings.createIndex(
    { hash: 1 },
    { name: 'idx_content_embeddings_hash' }
  );

  const userInteractions = database.collection<UserInteractionDocument>('user_interactions');
  await userInteractions.createIndex(
    { userId: 1, at: -1 },
    { name: 'idx_user_interactions_user_at' }
  );
  await userInteractions.createIndex(
    { contentType: 1, contentId: 1, at: -1 },
    { name: 'idx_user_interactions_content_at' }
  );
  await userInteractions.createIndex(
    { interactionType: 1, userId: 1, contentType: 1, contentId: 1 },
    { unique: true, name: 'idx_user_interactions_unique_key' }
  );
  await userInteractions.createIndex(
    { at: 1 },
    { expireAfterSeconds: 180 * 24 * 60 * 60, name: 'idx_user_interactions_at_ttl_180d' }
  );

  const userAffinity = database.collection<UserContentAffinityDocument>('user_content_affinity');
  await userAffinity.createIndex(
    { userId: 1 },
    { unique: true, name: 'idx_user_content_affinity_userId_unique' }
  );

  const userSimilarity = database.collection<UserSimilarityDocument>('user_similarity');
  await userSimilarity.createIndex(
    { userId: 1 },
    { unique: true, name: 'idx_user_similarity_userId_unique' }
  );

  const cacheLog = database.collection<RecommendationCacheLogDocument>('recommendation_cache_log');
  await cacheLog.createIndex(
    { servedAt: 1 },
    { expireAfterSeconds: 7 * 24 * 60 * 60, name: 'idx_recommendation_cache_log_ttl_7d' }
  );

  const contentMetadata = database.collection<ContentMetadataDocument>('content_metadata');
  await contentMetadata.createIndex(
    { contentType: 1, contentId: 1 },
    { unique: true, name: 'idx_content_metadata_type_id_unique' }
  );
  await contentMetadata.createIndex(
    { createdAt: -1 },
    { name: 'idx_content_metadata_createdAt' }
  );

  const negativeSignals = database.collection<NegativeSignalDocument>('negative_signals');
  await negativeSignals.createIndex(
    { userId: 1, targetType: 1, targetId: 1 },
    { unique: true, name: 'idx_negative_signals_user_target_unique' }
  );
  await negativeSignals.createIndex(
    { userId: 1, at: -1 },
    { name: 'idx_negative_signals_user_at' }
  );
  await negativeSignals.createIndex(
    { targetType: 1, targetId: 1, reason: 1 },
    { name: 'idx_negative_signals_target_reason' }
  );
  await negativeSignals.createIndex(
    { at: 1 },
    { expireAfterSeconds: 180 * 24 * 60 * 60, name: 'idx_negative_signals_ttl_180d' }
  );

  const experiments = database.collection<ExperimentDocument>('experiments');
  await experiments.createIndex(
    { key: 1 },
    { unique: true, name: 'idx_experiments_key_unique' }
  );

  const experimentExposures =
    database.collection<ExperimentExposureDocument>('experiment_exposures');
  await experimentExposures.createIndex(
    { experimentKey: 1, variantKey: 1, userId: 1, at: -1 },
    { name: 'idx_experiment_exposures_exp_var_user_at' }
  );
  await experimentExposures.createIndex(
    { userId: 1, at: -1 },
    { name: 'idx_experiment_exposures_user_at' }
  );
  await experimentExposures.createIndex(
    { at: 1 },
    { expireAfterSeconds: 90 * 24 * 60 * 60, name: 'idx_experiment_exposures_ttl_90d' }
  );

  const experimentMetrics =
    database.collection<ExperimentMetricsDocument>('experiment_metrics');
  await experimentMetrics.createIndex(
    { experimentKey: 1, variantKey: 1, date: 1 },
    { unique: true, name: 'idx_experiment_metrics_unique' }
  );
}

export function getDb(): Db {
  if (!db) {
    throw new Error('MongoDB is not connected. Call connectMongo() first.');
  }
  return db;
}

export function getContentEmbeddingsCollection(database: Db = getDb()): Collection<ContentEmbeddingDocument> {
  return database.collection<ContentEmbeddingDocument>('content_embeddings');
}

export function getUserInteractionsCollection(database: Db = getDb()): Collection<UserInteractionDocument> {
  return database.collection<UserInteractionDocument>('user_interactions');
}

export function getUserContentAffinityCollection(database: Db = getDb()): Collection<UserContentAffinityDocument> {
  return database.collection<UserContentAffinityDocument>('user_content_affinity');
}

export function getUserSimilarityCollection(database: Db = getDb()): Collection<UserSimilarityDocument> {
  return database.collection<UserSimilarityDocument>('user_similarity');
}

export function getRecommendationCacheLogCollection(database: Db = getDb()): Collection<RecommendationCacheLogDocument> {
  return database.collection<RecommendationCacheLogDocument>('recommendation_cache_log');
}

export function getContentMetadataCollection(database: Db = getDb()): Collection<ContentMetadataDocument> {
  return database.collection<ContentMetadataDocument>('content_metadata');
}

export function getNegativeSignalsCollection(database: Db = getDb()): Collection<NegativeSignalDocument> {
  return database.collection<NegativeSignalDocument>('negative_signals');
}

export function getExperimentsCollection(database: Db = getDb()): Collection<ExperimentDocument> {
  return database.collection<ExperimentDocument>('experiments');
}

export function getExperimentExposuresCollection(
  database: Db = getDb()
): Collection<ExperimentExposureDocument> {
  return database.collection<ExperimentExposureDocument>('experiment_exposures');
}

export function getExperimentMetricsCollection(
  database: Db = getDb()
): Collection<ExperimentMetricsDocument> {
  return database.collection<ExperimentMetricsDocument>('experiment_metrics');
}

export async function isMongoHealthy(): Promise<boolean> {
  if (!db) return false;
  try {
    const res = await db.command({ ping: 1 });
    return res.ok === 1;
  } catch {
    return false;
  }
}

export async function closeMongo(): Promise<void> {
  if (client) {
    await client.close();
    client = null;
    db = null;
  }
}
