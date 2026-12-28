import dotenv from 'dotenv';
import { z } from 'zod';

dotenv.config();

const optionalNonEmptyString = z.preprocess(
  (v) => (typeof v === 'string' && v.trim() === '' ? undefined : v),
  z.string().optional()
);

const envSchema = z
  .object({
    PORT: z.coerce.number().int().positive().default(4006),
    NODE_ENV: z.enum(['development', 'production', 'test']).default('development'),
    LOG_LEVEL: z.enum(['fatal', 'error', 'warn', 'info', 'debug', 'trace', 'silent']).default('info'),
    MONGO_URL: z.string().min(1).default('mongodb://localhost:27017/nebron_recs'),
    REDIS_URL: z.string().min(1).default('redis://localhost:6379'),
    AUTH_JWKS_URL: z.string().url().default('http://localhost:4001/.well-known/jwks.json'),
    JWT_ISSUER: z.string().min(1).default('nebron-auth'),
    JWT_AUDIENCE: z.string().min(1).default('recommendation'),
    INTERNAL_TOKEN: z.string().min(1).default('dev-internal-token-change-me'),
    CORE_URL: z.string().url().default('http://localhost:4002'),
    EVENTS_STREAM: z.string().min(1).default('nebron.events'),
    CONSUMER_GROUP: z.string().min(1).default('recommendation-service'),
    ALLOWED_ORIGINS: z.string().default('http://localhost:3000,http://localhost:8081'),
    OPENAI_API_KEY: optionalNonEmptyString,
    EMBEDDINGS_MODEL: z.string().min(1).default('text-embedding-3-small'),
    XENOVA_MODEL: z.string().min(1).default('Xenova/all-MiniLM-L6-v2'),
    MEDIA_TAGGING_ENABLED: z
      .preprocess((v) => v !== 'false' && v !== false && v !== '0', z.boolean())
      .default(true),
    WHISPER_ENABLED: z
      .preprocess((v) => v !== 'false' && v !== false && v !== '0', z.boolean())
      .default(true),
    WHISPER_MODEL: z.string().min(1).default('Xenova/whisper-tiny'),
    MEDIA_MAX_BYTES: z.coerce.number().int().positive().default(40 * 1024 * 1024),
    MEDIA_MAX_DURATION_SEC: z.coerce.number().int().positive().default(30),
    CACHE_TTL_SECONDS: z.coerce.number().int().positive().default(600),
    COLD_START_THRESHOLD: z.coerce.number().int().min(1).default(5),
  })
  .refine(
    (data) => {
      if (data.NODE_ENV === 'production') {
        return !!data.INTERNAL_TOKEN && data.INTERNAL_TOKEN !== 'dev-internal-token-change-me';
      }
      return true;
    },
    {
      message: 'INTERNAL_TOKEN must be explicitly configured in production',
    }
  );

export type EnvConfig = z.infer<typeof envSchema>;

export function parseEnv(raw: NodeJS.ProcessEnv = process.env): EnvConfig {
  const result = envSchema.safeParse(raw);
  if (!result.success) {
    console.error(
      '[Config] Invalid environment variables:',
      JSON.stringify(result.error.format(), null, 2)
    );
    throw new Error('Invalid recommendation-service environment variables');
  }
  return result.data;
}

export const env: EnvConfig = parseEnv();

export function getAllowedOrigins(): string[] {
  return env.ALLOWED_ORIGINS.split(',')
    .map((origin) => origin.trim())
    .filter(Boolean);
}
