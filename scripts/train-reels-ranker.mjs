/**
 * Offline Reels Ranker Trainer (Logistic Regression via Gradient Descent).
 *
 * Trains weights for P(complete_or_rewatch | reel features) from MongoDB `reel_watch_events`
 * and optionally promotes the learned weights to Redis (`rec:reels:weights`) with zero downtime.
 *
 * Usage:
 *   node scripts/train-reels-ranker.mjs              # dry-run report
 *   node scripts/train-reels-ranker.mjs --promote    # promote learned weights to Redis
 */
import { MongoClient } from 'mongodb';
import Redis from 'ioredis';

const MONGO_URL = process.env.MONGO_URL || process.env.MONGO_RECS_URL;
const REDIS_URL = process.env.REDIS_URL || 'redis://redis:6379';
const PROMOTE = process.argv.includes('--promote');

if (!MONGO_URL) {
  console.error('Missing MONGO_URL / MONGO_RECS_URL');
  process.exit(1);
}

function sigmoid(x) {
  if (x >= 0) return 1 / (1 + Math.exp(-x));
  const e = Math.exp(x);
  return e / (1 + e);
}

function clamp(v, min, max) {
  return Math.max(min, Math.min(max, v));
}

async function main() {
  const client = new MongoClient(MONGO_URL);
  await client.connect();
  const db = client.db();

  const events = await db.collection('reel_watch_events').find({}).toArray();
  const stats = await db.collection('reel_ml_stats').find({}).toArray();
  const statMap = new Map(stats.map((s) => [s.reelId, s]));

  console.log(`[ReelsRanker] Loaded ${events.length} watch events across ${stats.length} reels.`);

  if (events.length < 50) {
    console.log(
      `[ReelsRanker] Only ${events.length} watch events (< 50 minimum for stable training). Keeping Bayesian heuristic-v1 weights.`
    );
    await client.close();
    return;
  }

  // Feature vector: [completion, rewatch, skipPenalty, durationNorm]
  const samples = events.map((ev) => {
    const s = statMap.get(ev.reelId);
    const imps = Math.max(1, s?.impressions ?? 1);
    const completion = clamp((s?.avgCompletionRate ?? 0.5), 0, 1);
    const rewatch = clamp((s?.rewatches ?? 0) / imps, 0, 1);
    const skipPenalty = clamp((s?.fastSkips ?? 0) / imps, 0, 1);
    const durationNorm = clamp((ev.durationSec ?? 15) / 60, 0, 1);
    const label = ev.isComplete || ev.isRewatch ? 1 : 0;
    return { x: [completion, rewatch, -skipPenalty, 1 - durationNorm], y: label };
  });

  // Train simple L2-regularized logistic regression
  const w = [0.28, 0.14, 0.18, 0.08];
  let b = 0;
  const lr = 0.1;
  const l2 = 0.01;
  const epochs = 250;

  for (let ep = 0; ep < epochs; ep += 1) {
    const gradW = [0, 0, 0, 0];
    let gradB = 0;
    for (const s of samples) {
      const z = b + w[0] * s.x[0] + w[1] * s.x[1] + w[2] * s.x[2] + w[3] * s.x[3];
      const err = sigmoid(z) - s.y;
      for (let i = 0; i < 4; i += 1) gradW[i] += err * s.x[i];
      gradB += err;
    }
    const n = samples.length;
    for (let i = 0; i < 4; i += 1) {
      w[i] -= lr * (gradW[i] / n + l2 * w[i]);
    }
    b -= lr * (gradB / n);
  }

  let correct = 0;
  for (const s of samples) {
    const p = sigmoid(b + w[0] * s.x[0] + w[1] * s.x[1] + w[2] * s.x[2] + w[3] * s.x[3]);
    if ((p >= 0.5 ? 1 : 0) === s.y) correct += 1;
  }

  const acc = (correct / samples.length) * 100;
  const promotedWeights = {
    version: `learned-${new Date().toISOString().slice(0, 10)}`,
    completion: Number(clamp(Math.abs(w[0]), 0.12, 0.45).toFixed(4)),
    rewatch: Number(clamp(Math.abs(w[1]), 0.05, 0.30).toFixed(4)),
    skipPenalty: Number(clamp(Math.abs(w[2]), 0.08, 0.35).toFixed(4)),
    velocity: 0.16,
    affinity: 0.18,
    similarity: 0.12,
    recency: Number(clamp(Math.abs(w[3]), 0.04, 0.20).toFixed(4)),
    exploration: 0.04,
    accuracyPct: Number(acc.toFixed(2)),
    samples: samples.length,
  };

  console.log('[ReelsRanker] Trained weights:', JSON.stringify(promotedWeights, null, 2));

  if (PROMOTE) {
    const redis = new Redis(REDIS_URL);
    await redis.set('rec:reels:weights', JSON.stringify(promotedWeights));
    await redis.quit();
    console.log('[ReelsRanker] Promoted weights to Redis key rec:reels:weights');
  } else {
    console.log('[ReelsRanker] Dry run complete. Re-run with --promote to activate.');
  }

  await client.close();
}

main().catch((err) => {
  console.error('[ReelsRanker] Failed:', err);
  process.exit(1);
});
