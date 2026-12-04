import type { Redis } from 'ioredis';
import type { RecContentType } from '../../plugins/mongo.js';

export const REC_EXPOSURES_STREAM = 'rec:exposures';
const MAX_EXPOSURES_STREAM_LEN = '100000';

export interface ExposureItemEntry {
  contentType: RecContentType;
  contentId: string;
  score: number;
  position: number;
}

export interface ExposureLogPayload {
  userId: string;
  items: ExposureItemEntry[];
  variant: string;
  experimentKey?: string;
  variantKey?: string;
  at: string;
}

/**
 * Logs returned feed items to the `rec:exposures` Redis stream for A/B metric collection.
 */
export async function logExposure(
  redis: Redis | null | undefined,
  userId: string,
  items: Array<{ contentType: RecContentType; contentId: string; score: number }>,
  variant: string = 'v2',
  now: Date = new Date(),
  experimentMeta?: { experimentKey?: string; variantKey?: string }
): Promise<string | null> {
  if (!redis || items.length === 0) {
    return null;
  }

  const mappedItems: ExposureItemEntry[] = items.map((item, idx) => ({
    contentType: item.contentType,
    contentId: item.contentId,
    score: item.score,
    position: idx,
  }));

  const at = now.toISOString();
  const payload: ExposureLogPayload = {
    userId,
    items: mappedItems,
    variant,
    ...(experimentMeta?.experimentKey ? { experimentKey: experimentMeta.experimentKey } : {}),
    ...(experimentMeta?.variantKey ? { variantKey: experimentMeta.variantKey } : {}),
    at,
  };

  try {
    return await redis.xadd(
      REC_EXPOSURES_STREAM,
      'MAXLEN',
      '~',
      MAX_EXPOSURES_STREAM_LEN,
      '*',
      'userId',
      userId,
      'variant',
      variant,
      'at',
      at,
      'payload',
      JSON.stringify(payload)
    );
  } catch {
    return null;
  }
}
