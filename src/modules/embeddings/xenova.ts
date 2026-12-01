import { env } from '../../config/env.js';

export type XenovaExtractor = (
  text: string,
  options?: { pooling?: string; normalize?: boolean }
) => Promise<{ data: Float32Array | number[] }>;

let cachedExtractor: XenovaExtractor | null = null;
let cachedModelName: string | null = null;
let loadingPromise: Promise<XenovaExtractor> | null = null;
let xenovaDegraded = false;
let testExtractorOverride: XenovaExtractor | null = null;

export function setXenovaExtractorForTest(extractor: XenovaExtractor | null): void {
  testExtractorOverride = extractor;
  if (!extractor) {
    xenovaDegraded = false;
  }
}

export function resetXenovaPipeline(): void {
  cachedExtractor = null;
  cachedModelName = null;
  loadingPromise = null;
  xenovaDegraded = false;
}

export function isXenovaDegraded(): boolean {
  return xenovaDegraded;
}

async function getExtractor(model: string = env.XENOVA_MODEL): Promise<XenovaExtractor> {
  if (testExtractorOverride) {
    return testExtractorOverride;
  }

  if (cachedExtractor && cachedModelName === model) {
    return cachedExtractor;
  }

  if (loadingPromise && cachedModelName === model) {
    return loadingPromise;
  }

  cachedModelName = model;
  loadingPromise = (async () => {
    try {
      console.warn(
        `[Embeddings/Xenova] Loading model '${model}' — first call downloads model (~90MB); subsequent calls use in-memory pipeline.`
      );
      const transformers = await import('@xenova/transformers');
      if (transformers.env) {
        transformers.env.cacheDir =
          process.env.XENOVA_CACHE_DIR || transformers.env.cacheDir || '/tmp/xenova-cache';
      }
      const extractor = (await transformers.pipeline('feature-extraction', model)) as unknown as XenovaExtractor;
      cachedExtractor = extractor;
      xenovaDegraded = false;
      return extractor;
    } catch (err) {
      xenovaDegraded = true;
      cachedModelName = null;
      throw err;
    } finally {
      loadingPromise = null;
    }
  })();

  return loadingPromise;
}

export async function computeXenovaEmbeddings(
  texts: string[],
  model: string = env.XENOVA_MODEL
): Promise<number[][]> {
  if (texts.length === 0) return [];

  const extractor = await getExtractor(model);
  const vectors: number[][] = [];
  for (const text of texts) {
    const output = await extractor(text, { pooling: 'mean', normalize: true });
    vectors.push(Array.from(output.data));
  }
  return vectors;
}
