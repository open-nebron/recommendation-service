import crypto from 'node:crypto';
import type { ExperimentDocument, ExperimentVariant } from '../../plugins/mongo.js';

/**
 * Computes a deterministic bucket in [0, 99] from sha256(experiment.key + ':' + userId).
 */
export function computeExperimentBucket(experimentKey: string, userId: string): number {
  const hash = crypto.createHash('sha256').update(`${experimentKey}:${userId}`).digest('hex');
  return parseInt(hash.slice(0, 8), 16) % 100;
}

/**
 * Deterministically assigns a variant key for (userId, experiment).
 * Stopped or draft experiments always route users back to control (or the first variant).
 */
export function assignVariant(
  userId: string,
  experiment: Pick<ExperimentDocument, 'key' | 'variants' | 'status'>
): string {
  const variants = experiment.variants ?? [];
  if (variants.length === 0) return 'control';

  if (experiment.status !== 'running') {
    const control = variants.find((v) => v.key === 'control');
    return control ? control.key : variants[0].key;
  }

  let bucket = computeExperimentBucket(experiment.key, userId);
  for (const variant of variants) {
    if (bucket < variant.weight) {
      return variant.key;
    }
    bucket -= variant.weight;
  }
  return variants[variants.length - 1].key;
}

export function resolveVariantObject(
  userId: string,
  experiment: Pick<ExperimentDocument, 'key' | 'variants' | 'status'>
): ExperimentVariant | null {
  if (!experiment.variants || experiment.variants.length === 0) return null;
  const key = assignVariant(userId, experiment);
  return experiment.variants.find((v) => v.key === key) ?? experiment.variants[0];
}
