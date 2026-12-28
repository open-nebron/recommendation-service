import { execFile } from 'node:child_process';
import fs from 'node:fs/promises';
import net from 'node:net';
import os from 'node:os';
import path from 'node:path';
import { promisify } from 'node:util';
import { env } from '../../config/env.js';
import type { ReelMediaProfile } from '../../plugins/mongo.js';

const execFileAsync = promisify(execFile);

export const MEDIA_TAG_VERSION = 'whisper-frame-v1';

export interface MediaTagResult {
  transcript: string;
  mediaTags: string[];
  mediaProfile: ReelMediaProfile;
}

type WhisperPipeline = (
  audio: Float32Array,
  options?: { task?: string; chunk_length_s?: number; stride_length_s?: number; language?: string }
) => Promise<{ text?: string }>;

let cachedWhisper: WhisperPipeline | null = null;
let loadingWhisper: Promise<WhisperPipeline | null> | null = null;
let whisperUnavailable = false;
let ffmpegChecked: boolean | null = null;

function isSafeMediaUrl(rawUrl: string): boolean {
  try {
    const parsed = new URL(rawUrl);
    if (parsed.protocol !== 'https:' && parsed.protocol !== 'http:') return false;
    const host = parsed.hostname.toLowerCase();
    if (
      host === 'localhost' ||
      host === 'metadata.google.internal' ||
      host.endsWith('.local')
    ) {
      return false;
    }
    const ipVersion = net.isIP(host);
    if (ipVersion === 4) {
      const parts = host.split('.').map(Number);
      if (
        parts[0] === 10 ||
        parts[0] === 127 ||
        parts[0] === 0 ||
        (parts[0] === 169 && parts[1] === 254) ||
        (parts[0] === 172 && parts[1] >= 16 && parts[1] <= 31) ||
        (parts[0] === 192 && parts[1] === 168)
      ) {
        return false;
      }
    } else if (ipVersion === 6) {
      if (host === '::1' || host.startsWith('fe80:') || host.startsWith('fc') || host.startsWith('fd')) {
        return false;
      }
    }
    return true;
  } catch {
    return false;
  }
}

export async function isFfmpegAvailable(): Promise<boolean> {
  if (ffmpegChecked !== null) return ffmpegChecked;
  try {
    await execFileAsync('ffmpeg', ['-version'], { timeout: 5000 });
    ffmpegChecked = true;
  } catch {
    ffmpegChecked = false;
  }
  return ffmpegChecked;
}

async function getWhisperPipeline(): Promise<WhisperPipeline | null> {
  if (!env.WHISPER_ENABLED || whisperUnavailable) return null;
  if (cachedWhisper) return cachedWhisper;
  if (loadingWhisper) return loadingWhisper;

  loadingWhisper = (async () => {
    try {
      console.warn(
        `[MediaTagger/Whisper] Loading '${env.WHISPER_MODEL}' (quantized ONNX) for reel transcription...`
      );
      const transformers = await import('@xenova/transformers');
      if (transformers.env) {
        transformers.env.cacheDir =
          process.env.XENOVA_CACHE_DIR || transformers.env.cacheDir || '/tmp/xenova-cache';
      }
      const pipe = (await transformers.pipeline(
        'automatic-speech-recognition',
        env.WHISPER_MODEL,
        { quantized: true }
      )) as unknown as WhisperPipeline;
      cachedWhisper = pipe;
      return pipe;
    } catch (err: any) {
      console.warn('[MediaTagger/Whisper] Failed to load Whisper pipeline:', err?.message || err);
      whisperUnavailable = true;
      return null;
    } finally {
      loadingWhisper = null;
    }
  })();

  return loadingWhisper;
}

export function cleanWhisperTranscript(raw: string | undefined): string {
  if (!raw) return '';
  const cleaned = raw
    .replace(/\[(?:BLANK_AUDIO|MUSIC|APPLAUSE|LAUGHTER|SILENCE|INAUDIBLE|SOUND)\]/gi, ' ')
    .replace(/\((?:music|applause|laughter|silence|singing|inaudible|background music)\)/gi, ' ')
    .replace(/♪+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();

  if (cleaned.length < 3) return '';
  // Reject degenerate whisper repetition loops (e.g., "you you you you you")
  const words = cleaned.toLowerCase().split(/\s+/);
  if (words.length >= 6) {
    const uniq = new Set(words);
    if (uniq.size <= Math.max(1, Math.floor(words.length * 0.25))) {
      return '';
    }
  }
  return cleaned.slice(0, 600);
}

async function downloadVideoToTemp(videoUrl: string, destPath: string): Promise<number> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 25_000);
  try {
    const res = await fetch(videoUrl, { signal: controller.signal });
    if (!res.ok || !res.body) {
      throw new Error(`HTTP ${res.status} downloading media`);
    }
    const contentLength = Number(res.headers.get('content-length') || 0);
    if (contentLength > env.MEDIA_MAX_BYTES) {
      throw new Error(`Media exceeds max size (${contentLength} > ${env.MEDIA_MAX_BYTES})`);
    }
    const chunks: Buffer[] = [];
    let total = 0;
    const reader = res.body.getReader();
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      total += value.byteLength;
      if (total > env.MEDIA_MAX_BYTES) {
        await reader.cancel();
        throw new Error(`Media stream exceeded max size (${env.MEDIA_MAX_BYTES})`);
      }
      chunks.push(Buffer.from(value));
    }
    await fs.writeFile(destPath, Buffer.concat(chunks));
    return total;
  } finally {
    clearTimeout(timer);
  }
}

async function probeDurationSec(filePath: string, fallbackSec: number = 15): Promise<number> {
  try {
    const { stdout } = await execFileAsync(
      'ffprobe',
      [
        '-v',
        'error',
        '-show_entries',
        'format=duration',
        '-of',
        'default=noprint_wrappers=1:nokey=1',
        filePath,
      ],
      { timeout: 10_000 }
    );
    const val = Number.parseFloat(stdout.trim());
    if (Number.isFinite(val) && val > 0.5 && val <= 600) {
      return Number(val.toFixed(1));
    }
  } catch {
    // ignore
  }
  return Math.max(1, Number(fallbackSec) || 15);
}

async function extractAudioPcm16k(
  filePath: string,
  maxDurationSec: number
): Promise<{ samples: Float32Array; rms: number; hasAudio: boolean }> {
  try {
    const { stdout } = await execFileAsync(
      'ffmpeg',
      [
        '-v',
        'error',
        '-i',
        filePath,
        '-t',
        String(maxDurationSec),
        '-vn',
        '-ac',
        '1',
        '-ar',
        '16000',
        '-f',
        'f32le',
        'pipe:1',
      ],
      {
        timeout: 20_000,
        encoding: 'buffer',
        maxBuffer: 16 * 1024 * 1024,
      }
    );
    const buf = stdout as unknown as Buffer;
    if (!buf || buf.length < 1600) {
      return { samples: new Float32Array(0), rms: 0, hasAudio: false };
    }
    const count = Math.floor(buf.length / 4);
    const samples = new Float32Array(count);
    let sumSq = 0;
    for (let i = 0; i < count; i += 1) {
      const s = buf.readFloatLE(i * 4);
      samples[i] = s;
      sumSq += s * s;
    }
    const rms = Math.sqrt(sumSq / count);
    return { samples, rms: Number(rms.toFixed(4)), hasAudio: rms > 0.002 };
  } catch {
    return { samples: new Float32Array(0), rms: 0, hasAudio: false };
  }
}

interface FrameStats {
  brightness: number;
  saturation: number;
  motionScore: number;
  dominantTone: 'warm' | 'cool' | 'neutral';
}

export async function analyzeVideoFrames(
  filePath: string,
  durationSec: number
): Promise<FrameStats> {
  const size = 64;
  const frameBytes = size * size * 3;
  const timestamps = [
    Math.max(0.1, durationSec * 0.15),
    Math.max(0.2, durationSec * 0.5),
    Math.max(0.3, Math.min(durationSec - 0.1, durationSec * 0.85)),
  ];

  const frames: Buffer[] = [];
  for (const ts of timestamps) {
    try {
      const { stdout } = await execFileAsync(
        'ffmpeg',
        [
          '-v',
          'error',
          '-ss',
          ts.toFixed(2),
          '-i',
          filePath,
          '-frames:v',
          '1',
          '-vf',
          `scale=${size}:${size}`,
          '-f',
          'rawvideo',
          '-pix_fmt',
          'rgb24',
          'pipe:1',
        ],
        {
          timeout: 10_000,
          encoding: 'buffer',
          maxBuffer: 512 * 1024,
        }
      );
      const buf = stdout as unknown as Buffer;
      if (buf && buf.length >= frameBytes) {
        frames.push(buf.subarray(0, frameBytes));
      }
    } catch {
      // skip frame
    }
  }

  if (frames.length === 0) {
    return { brightness: 0.5, saturation: 0.3, motionScore: 0.3, dominantTone: 'neutral' };
  }

  let lumSum = 0;
  let satSum = 0;
  let rSum = 0;
  let bSum = 0;
  const pixelCount = size * size * frames.length;

  for (const f of frames) {
    for (let i = 0; i < frameBytes; i += 3) {
      const r = f[i] / 255;
      const g = f[i + 1] / 255;
      const b = f[i + 2] / 255;
      const maxC = Math.max(r, g, b);
      const minC = Math.min(r, g, b);
      lumSum += 0.2126 * r + 0.7152 * g + 0.0722 * b;
      satSum += maxC > 0 ? (maxC - minC) / maxC : 0;
      rSum += r;
      bSum += b;
    }
  }

  let motionSum = 0;
  let pairs = 0;
  for (let fi = 1; fi < frames.length; fi += 1) {
    const prev = frames[fi - 1];
    const curr = frames[fi];
    let diff = 0;
    for (let i = 0; i < frameBytes; i += 3) {
      diff +=
        (Math.abs(curr[i] - prev[i]) +
          Math.abs(curr[i + 1] - prev[i + 1]) +
          Math.abs(curr[i + 2] - prev[i + 2])) /
        (3 * 255);
    }
    motionSum += diff / (size * size);
    pairs += 1;
  }

  const brightness = Number((lumSum / pixelCount).toFixed(3));
  const saturation = Number((satSum / pixelCount).toFixed(3));
  const motionScore = pairs > 0 ? Number(Math.min(1, (motionSum / pairs) * 2.2).toFixed(3)) : 0.3;
  const rAvg = rSum / pixelCount;
  const bAvg = bSum / pixelCount;
  const dominantTone: FrameStats['dominantTone'] =
    rAvg - bAvg > 0.08 ? 'warm' : bAvg - rAvg > 0.08 ? 'cool' : 'neutral';

  return { brightness, saturation, motionScore, dominantTone };
}

export function buildMediaTags(profile: {
  durationSec: number;
  hasAudio: boolean;
  audioRms: number;
  brightness: number;
  saturation: number;
  motionScore: number;
  dominantTone: 'warm' | 'cool' | 'neutral';
  transcript: string;
}): string[] {
  const tags: string[] = [];

  // Duration bucket
  if (profile.durationSec <= 10) tags.push('short quick clip');
  else if (profile.durationSec <= 25) tags.push('standard reel');
  else tags.push('longer story reel');

  // Audio profile
  if (!profile.hasAudio) tags.push('silent visual video');
  else if (profile.audioRms >= 0.14) tags.push('energetic loud audio');
  else if (profile.audioRms >= 0.045) tags.push('clear voice or music');
  else tags.push('calm quiet audio');

  if (profile.transcript.length > 0) {
    tags.push('spoken words');
  }

  // Visual lighting & mood
  if (profile.brightness < 0.28) tags.push('dark moody lighting');
  else if (profile.brightness > 0.65) tags.push('bright sunlit lighting');
  else tags.push('balanced lighting');

  if (profile.saturation >= 0.45) tags.push('vibrant colorful');
  else if (profile.saturation <= 0.2) tags.push('minimal muted colors');

  if (profile.dominantTone === 'warm') tags.push('warm tones');
  else if (profile.dominantTone === 'cool') tags.push('cool tones');

  // Motion pace
  if (profile.motionScore >= 0.48) tags.push('fast paced dynamic motion');
  else if (profile.motionScore >= 0.22) tags.push('moderate movement');
  else tags.push('static steady camera');

  return tags;
}

/**
 * Downloads a reel MP4 briefly, extracts audio + key-frame visual signals via ffmpeg,
 * transcribes speech locally with quantized Whisper-tiny (multilingual), and deletes temp files.
 */
export async function tagReelMedia(params: {
  videoUrl: string;
  durationHintSec?: number;
}): Promise<MediaTagResult | null> {
  if (!env.MEDIA_TAGGING_ENABLED) return null;
  if (!params.videoUrl || !isSafeMediaUrl(params.videoUrl)) return null;

  const hasFfmpeg = await isFfmpegAvailable();
  if (!hasFfmpeg) {
    console.warn('[MediaTagger] ffmpeg not found; skipping media tagging.');
    return null;
  }

  const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'nebron-media-'));
  const videoPath = path.join(tmpDir, 'reel.mp4');
  try {
    await downloadVideoToTemp(params.videoUrl, videoPath);
    const durationSec = await probeDurationSec(videoPath, params.durationHintSec ?? 15);
    const analyzeSec = Math.min(durationSec, env.MEDIA_MAX_DURATION_SEC);

    const [audio, frames] = await Promise.all([
      extractAudioPcm16k(videoPath, analyzeSec),
      analyzeVideoFrames(videoPath, durationSec),
    ]);

    let transcript = '';
    if (audio.hasAudio && audio.rms > 0.008 && audio.samples.length > 8000) {
      const whisper = await getWhisperPipeline();
      if (whisper) {
        try {
          const out = await whisper(audio.samples, {
            task: 'transcribe',
            chunk_length_s: 30,
            stride_length_s: 5,
          });
          transcript = cleanWhisperTranscript(out?.text);
        } catch (err: any) {
          console.warn('[MediaTagger/Whisper] Transcription error:', err?.message || err);
        }
      }
    }

    const mediaTags = buildMediaTags({
      durationSec,
      hasAudio: audio.hasAudio,
      audioRms: audio.rms,
      brightness: frames.brightness,
      saturation: frames.saturation,
      motionScore: frames.motionScore,
      dominantTone: frames.dominantTone,
      transcript,
    });

    const mediaProfile: ReelMediaProfile = {
      durationSec,
      hasAudio: audio.hasAudio,
      audioRms: audio.rms,
      brightness: frames.brightness,
      saturation: frames.saturation,
      motionScore: frames.motionScore,
      dominantTone: frames.dominantTone,
      taggedAt: new Date(),
      tagVersion: MEDIA_TAG_VERSION,
    };

    return { transcript, mediaTags, mediaProfile };
  } catch (err: any) {
    console.warn('[MediaTagger] Failed to tag reel media:', err?.message || err);
    return null;
  } finally {
    await fs.rm(tmpDir, { recursive: true, force: true }).catch(() => {});
  }
}
