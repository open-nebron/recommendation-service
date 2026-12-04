import {
  generateKeyPair,
  exportJWK,
  SignJWT,
  type KeyLike,
  type JWK,
  type JSONWebKeySet,
} from 'jose';

export interface TestAuthKeys {
  privateKey: KeyLike;
  publicKey: KeyLike;
  publicJwk: JWK;
  jwks: JSONWebKeySet;
}

let cachedKeys: TestAuthKeys | null = null;

export async function getOrCreateTestAuthKeys(): Promise<TestAuthKeys> {
  if (cachedKeys) return cachedKeys;

  const { publicKey, privateKey } = await generateKeyPair('RS256', {
    extractable: true,
  });

  const jwk = await exportJWK(publicKey);
  jwk.kid = 'rec-test-key-1';
  jwk.alg = 'RS256';
  jwk.use = 'sig';

  cachedKeys = {
    privateKey,
    publicKey,
    publicJwk: jwk,
    jwks: { keys: [jwk] },
  };
  return cachedKeys;
}

export async function createMockAccessToken(
  userId: string,
  options?: { isAdmin?: boolean; role?: string }
): Promise<string> {
  const keys = await getOrCreateTestAuthKeys();
  const payload: Record<string, unknown> = {
    userId,
    email: `${userId}@nebron.io`,
    sessionId: 'sess_test',
  };
  if (options?.role) payload.role = options.role;
  if (typeof options?.isAdmin === 'boolean') payload.isAdmin = options.isAdmin;

  return new SignJWT(payload)
    .setProtectedHeader({ alg: 'RS256', kid: keys.publicJwk.kid })
    .setSubject(userId)
    .setIssuer('nebron-auth')
    .setAudience(['recommendation', 'core'])
    .setIssuedAt()
    .setExpirationTime('1h')
    .sign(keys.privateKey);
}
