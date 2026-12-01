import type { FastifyServerOptions } from 'fastify';
import { env } from '../config/env.js';

export function buildLoggerOptions(): FastifyServerOptions['logger'] {
  const isDev = env.NODE_ENV === 'development';
  return {
    level: env.LOG_LEVEL,
    transport: isDev
      ? {
          target: 'pino-pretty',
          options: {
            colorize: true,
            translateTime: 'SYS:standard',
            ignore: 'pid,hostname',
          },
        }
      : undefined,
  };
}
