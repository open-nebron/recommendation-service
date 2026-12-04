import type { FastifyRequest, FastifyReply } from 'fastify';
import {
  createLocalJWKSet,
  jwtVerify,
  errors as joseErrors,
  type JSONWebKeySet,
  type JWTVerifyGetKey,
} from 'jose';
import { env } from '../config/env.js';
import { InvalidInternalTokenError, UnauthorizedError } from '../utils/errors.js';

export interface AuthUser {
  userId: string;
  email?: string;
  sessionId?: string;
  role?: string;
  isAdmin?: boolean;
}

declare module 'fastify' {
  interface FastifyRequest {
    user?: AuthUser;
  }
}

export class JwksService {
  private jwksUrl: string;
  private cachedJwks: JSONWebKeySet | null = null;
  private localKeySet: JWTVerifyGetKey | null = null;
  private lastFetchedAt: Date | null = null;
  private refreshTimer: NodeJS.Timeout | null = null;
  private lastError: string | null = null;
  private inFlightFetch: Promise<void> | null = null;
  private refreshIntervalMs = 10 * 60 * 1000;

  constructor(jwksUrl: string = env.AUTH_JWKS_URL) {
    this.jwksUrl = jwksUrl;
  }

  public async init(): Promise<void> {
    await this.fetchJwks();
    this.startBackgroundRefresh();
  }

  public async fetchJwks(): Promise<void> {
    if (this.inFlightFetch) {
      return this.inFlightFetch;
    }
    this.inFlightFetch = this._doFetchJwks();
    try {
      await this.inFlightFetch;
    } finally {
      this.inFlightFetch = null;
    }
  }

  private async _doFetchJwks(): Promise<void> {
    try {
      const response = await fetch(this.jwksUrl, {
        headers: { Accept: 'application/json' },
      });

      if (!response.ok) {
        throw new Error(`HTTP ${response.status} ${response.statusText}`);
      }

      const jwks = (await response.json()) as JSONWebKeySet;
      if (!jwks.keys || !Array.isArray(jwks.keys)) {
        throw new Error("Invalid JWKS structure: 'keys' array missing");
      }

      this.cachedJwks = jwks;
      this.localKeySet = createLocalJWKSet(jwks);
      this.lastFetchedAt = new Date();
      this.lastError = null;
    } catch (err: any) {
      this.lastError = err?.message || 'Unknown error fetching JWKS';
      console.warn(`[JWKS] Unable to fetch JWKS from ${this.jwksUrl}: ${this.lastError}`);
    }
  }

  public startBackgroundRefresh(): void {
    if (this.refreshTimer) return;
    this.refreshTimer = setInterval(() => {
      this.fetchJwks().catch(() => {});
    }, this.refreshIntervalMs);
    this.refreshTimer.unref();
  }

  public stopBackgroundRefresh(): void {
    if (this.refreshTimer) {
      clearInterval(this.refreshTimer);
      this.refreshTimer = null;
    }
  }

  public getKeySet(): JWTVerifyGetKey {
    if (!this.localKeySet) {
      throw new Error('JWKS cache is empty or uninitialized');
    }
    return this.localKeySet;
  }

  public setLocalJwks(jwks: JSONWebKeySet): void {
    this.cachedJwks = jwks;
    this.localKeySet = createLocalJWKSet(jwks);
    this.lastFetchedAt = new Date();
    this.lastError = null;
  }

  public isHealthy(): boolean {
    return this.localKeySet !== null && this.cachedJwks !== null && this.cachedJwks.keys.length > 0;
  }
}

export const jwksService = new JwksService();

export async function verifyAccessToken(token: string): Promise<AuthUser> {
  if (!token) {
    throw new UnauthorizedError('Missing authentication token');
  }

  const audiences = Array.from(new Set([env.JWT_AUDIENCE, 'recommendation', 'core']));
  const issuers = Array.from(new Set([env.JWT_ISSUER, 'nebron-auth']));

  const verifyWithSet = async () => {
    const keySet = jwksService.getKeySet();
    return jwtVerify(token, keySet, {
      issuer: issuers,
      audience: audiences,
      algorithms: ['RS256'],
    });
  };

  try {
    let result;
    try {
      result = await verifyWithSet();
    } catch (err: any) {
      if (
        err instanceof joseErrors.JWKSNoMatchingKey ||
        err?.code === 'ERR_JWKS_NO_MATCHING_KEY' ||
        err?.message === 'JWKS cache is empty or uninitialized'
      ) {
        await jwksService.fetchJwks();
        result = await verifyWithSet();
      } else {
        throw err;
      }
    }

    const { payload } = result;
    const userId = (payload.sub || (payload as any).userId) as string | undefined;
    if (!userId) {
      throw new UnauthorizedError('Token is missing user identifier (sub)');
    }

    const rawRole = typeof (payload as any).role === 'string' ? (payload as any).role : undefined;
    const isAdmin =
      typeof (payload as any).isAdmin === 'boolean'
        ? (payload as any).isAdmin
        : rawRole === 'admin';

    return {
      userId,
      email: typeof payload.email === 'string' ? payload.email : undefined,
      sessionId: typeof (payload as any).sid === 'string'
        ? ((payload as any).sid as string)
        : typeof (payload as any).sessionId === 'string'
          ? ((payload as any).sessionId as string)
          : undefined,
      role: rawRole,
      isAdmin,
    };
  } catch (err: any) {
    if (err instanceof UnauthorizedError) {
      throw err;
    }
    throw new UnauthorizedError(err?.message || 'Invalid authentication token');
  }
}

export async function authenticateJwt(request: FastifyRequest, _reply: FastifyReply): Promise<void> {
  const authHeader = request.headers.authorization;
  if (!authHeader || !authHeader.startsWith('Bearer ')) {
    throw new UnauthorizedError('Missing or invalid Authorization header');
  }
  const token = authHeader.slice('Bearer '.length).trim();
  request.user = await verifyAccessToken(token);
}

export function assertInternalToken(request: FastifyRequest): void {
  const token =
    (request.headers['x-internal-token'] as string | undefined) ||
    (request.headers.authorization?.startsWith('Bearer ')
      ? request.headers.authorization.slice('Bearer '.length).trim()
      : undefined);

  if (!token || token !== env.INTERNAL_TOKEN) {
    throw new InvalidInternalTokenError();
  }
}
