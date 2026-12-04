import { env } from '../../config/env.js';
import { AppError } from '../../utils/errors.js';

export class RecommendationsUnavailableError extends AppError {
  constructor(message: string = 'Personalized feed temporarily unavailable') {
    super(503, 'recommendations_unavailable', message);
  }
}

export interface CoreAuthor {
  userId: string;
  username: string;
  name: string | null;
  avatarUrl: string | null;
  verified: boolean;
  isPrivate: boolean;
}

export interface CorePostItem {
  postId: string;
  id: string;
  authorId: string;
  body: string;
  imageUrl?: string | null;
  blurhash?: string | null;
  mentions?: string[];
  hashtags: string[];
  likeCount: number;
  commentCount: number;
  saveCount: number;
  shareCount: number;
  activeReportCount?: number;
  uniqueCommenterCount?: number;
  sensitive?: boolean;
  negativeSignalsCount?: number;
  likedByViewer?: boolean;
  savedByViewer?: boolean;
  createdAt: string;
  isPrivate: boolean;
  author: CoreAuthor;
}

export interface CoreReelItem {
  reelId: string;
  id: string;
  authorId: string;
  caption?: string | null;
  videoUrl: string;
  thumbnailUrl?: string | null;
  blurhash?: string | null;
  duration?: number;
  hashtags: string[];
  likeCount: number;
  commentCount: number;
  saveCount: number;
  shareCount: number;
  viewCount: number;
  activeReportCount?: number;
  uniqueCommenterCount?: number;
  sensitive?: boolean;
  negativeSignalsCount?: number;
  likedByMe?: boolean;
  savedByViewer?: boolean;
  createdAt: string;
  isPrivate: boolean;
  author: CoreAuthor;
}

export interface CoreUserItem {
  userId: string;
  username: string;
  name: string | null;
  avatarUrl: string | null;
  verified: boolean;
  isPrivate: boolean;
  followerCount: number;
  gainedFollowers?: number;
}

export interface CoreBackendClient {
  getFollowingIds(userId: string, limit?: number): Promise<string[]>;
  getBlockedIds(userId: string, limit?: number): Promise<string[]>;
  getContentBatch(
    postIds: string[],
    reelIds: string[],
    viewerId?: string
  ): Promise<{ posts: CorePostItem[]; reels: CoreReelItem[] }>;
  getUsersBatch(userIds: string[]): Promise<{ users: CoreUserItem[] }>;
  getTrending(
    limit?: number,
    excludeAuthorIds?: string[],
    viewerId?: string
  ): Promise<{ posts: CorePostItem[]; reels: CoreReelItem[] }>;
  getRecentImpressions(
    userId: string,
    sinceDays?: number
  ): Promise<{ postIds: string[]; reelIds: string[] }>;
  getContentByAuthors(
    authorIds: string[],
    sinceDays?: number,
    limit?: number,
    viewerId?: string
  ): Promise<{ posts: CorePostItem[]; reels: CoreReelItem[] }>;
  getPublicDiscovery(
    excludeAuthorIds: string[],
    limit?: number,
    viewerId?: string
  ): Promise<{ posts: CorePostItem[]; reels: CoreReelItem[] }>;
  getRecentlyGainedFollowers(
    sinceDays?: number,
    excludeUserIds?: string[],
    limit?: number
  ): Promise<{ users: CoreUserItem[] }>;
}

export class HttpCoreBackendClient implements CoreBackendClient {
  private readonly baseUrl: string;
  private readonly internalToken: string;
  private readonly timeoutMs: number;

  constructor(
    baseUrl: string = env.CORE_URL,
    internalToken: string = env.INTERNAL_TOKEN,
    timeoutMs: number = 5000
  ) {
    this.baseUrl = baseUrl.replace(/\/+$/, '');
    this.internalToken = internalToken;
    this.timeoutMs = timeoutMs;
  }

  private async postJson<T>(path: string, body: unknown): Promise<T> {
    let res: Response;
    try {
      res = await fetch(`${this.baseUrl}${path}`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'x-internal-token': this.internalToken,
        },
        body: JSON.stringify(body),
        signal: AbortSignal.timeout(this.timeoutMs),
      });
    } catch (err: any) {
      throw new RecommendationsUnavailableError(
        `Unable to reach core-backend at ${path}: ${err?.message || 'network error'}`
      );
    }

    if (!res.ok) {
      throw new RecommendationsUnavailableError(
        `core-backend ${path} returned HTTP ${res.status}`
      );
    }

    return (await res.json()) as T;
  }

  async getFollowingIds(userId: string, limit: number = 1000): Promise<string[]> {
    const data = await this.postJson<{ followingIds: string[] }>('/internal/users/following-ids', {
      userId,
      limit,
    });
    return data.followingIds ?? [];
  }

  async getBlockedIds(userId: string, limit: number = 500): Promise<string[]> {
    const data = await this.postJson<{ blockedIds: string[] }>('/internal/users/blocked-ids', {
      userId,
      limit,
    });
    return data.blockedIds ?? [];
  }

  async getContentBatch(
    postIds: string[],
    reelIds: string[],
    viewerId?: string
  ): Promise<{ posts: CorePostItem[]; reels: CoreReelItem[] }> {
    if (postIds.length === 0 && reelIds.length === 0) {
      return { posts: [], reels: [] };
    }
    return this.postJson('/internal/content/batch', { postIds, reelIds, viewerId });
  }

  async getUsersBatch(userIds: string[]): Promise<{ users: CoreUserItem[] }> {
    if (userIds.length === 0) return { users: [] };
    return this.postJson('/internal/users/batch', { userIds });
  }

  async getTrending(
    limit: number = 50,
    excludeAuthorIds: string[] = [],
    viewerId?: string
  ): Promise<{ posts: CorePostItem[]; reels: CoreReelItem[] }> {
    return this.postJson('/internal/trending', { limit, excludeAuthorIds, viewerId });
  }

  async getRecentImpressions(
    userId: string,
    sinceDays: number = 7
  ): Promise<{ postIds: string[]; reelIds: string[] }> {
    return this.postJson('/internal/analytics/recent-impressions', { userId, sinceDays });
  }

  async getContentByAuthors(
    authorIds: string[],
    sinceDays: number = 14,
    limit: number = 100,
    viewerId?: string
  ): Promise<{ posts: CorePostItem[]; reels: CoreReelItem[] }> {
    if (authorIds.length === 0) return { posts: [], reels: [] };
    return this.postJson('/internal/content/by-authors', {
      authorIds,
      sinceDays,
      limit,
      viewerId,
    });
  }

  async getPublicDiscovery(
    excludeAuthorIds: string[],
    limit: number = 50,
    viewerId?: string
  ): Promise<{ posts: CorePostItem[]; reels: CoreReelItem[] }> {
    return this.postJson('/internal/content/discovery', {
      excludeAuthorIds,
      limit,
      viewerId,
    });
  }

  async getRecentlyGainedFollowers(
    sinceDays: number = 7,
    excludeUserIds: string[] = [],
    limit: number = 50
  ): Promise<{ users: CoreUserItem[] }> {
    return this.postJson('/internal/users/recently-gained-followers', {
      sinceDays,
      excludeUserIds,
      limit,
    });
  }
}

export const defaultCoreClient = new HttpCoreBackendClient();
