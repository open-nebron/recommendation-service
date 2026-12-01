import type { FastifyError, FastifyReply, FastifyRequest } from 'fastify';
import { ZodError } from 'zod';

export class AppError extends Error {
  public readonly statusCode: number;
  public readonly code: string;

  constructor(statusCode: number, code: string, message: string) {
    super(message);
    this.name = 'AppError';
    this.statusCode = statusCode;
    this.code = code;
    Object.setPrototypeOf(this, new.target.prototype);
  }
}

export class UnauthorizedError extends AppError {
  constructor(message: string = 'Invalid or missing authentication token') {
    super(401, 'invalid_token', message);
  }
}

export class ForbiddenError extends AppError {
  constructor(message: string = 'Forbidden', code: string = 'forbidden') {
    super(403, code, message);
  }
}

export class BadRequestError extends AppError {
  constructor(message: string = 'Bad request', code: string = 'bad_request') {
    super(400, code, message);
  }
}

export class NotFoundError extends AppError {
  constructor(message: string = 'Resource not found', code: string = 'not_found') {
    super(404, code, message);
  }
}

export class ServiceUnavailableError extends AppError {
  constructor(message: string = 'Service temporarily unavailable', code: string = 'service_unavailable') {
    super(503, code, message);
  }
}

export class InvalidInternalTokenError extends AppError {
  constructor(message: string = 'Invalid or missing internal token') {
    super(401, 'invalid_internal_token', message);
  }
}

export function fastifyErrorHandler(
  error: FastifyError | AppError | ZodError | Error,
  request: FastifyRequest,
  reply: FastifyReply
): void {
  if (error instanceof AppError) {
    reply.status(error.statusCode).send({
      error: {
        code: error.code,
        message: error.message,
      },
    });
    return;
  }

  if (error instanceof ZodError) {
    reply.status(400).send({
      error: {
        code: 'validation_error',
        message: 'Validation failed',
        details: error.issues,
      },
    });
    return;
  }

  const fastifyErr = error as FastifyError;
  if (fastifyErr.validation) {
    reply.status(400).send({
      error: {
        code: 'validation_error',
        message: fastifyErr.message || 'Validation failed',
      },
    });
    return;
  }

  if (typeof fastifyErr.statusCode === 'number' && fastifyErr.statusCode < 500) {
    reply.status(fastifyErr.statusCode).send({
      error: {
        code: fastifyErr.code || 'request_error',
        message: fastifyErr.message,
      },
    });
    return;
  }

  request.log.error(error);
  reply.status(500).send({
    error: {
      code: 'internal_error',
      message: 'An unexpected internal error occurred',
    },
  });
}
