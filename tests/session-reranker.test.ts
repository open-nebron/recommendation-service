import { describe, expect, it } from 'vitest';
import {
  buildSessionRerankContext,
  computeSessionBoostForReel,
  type SessionReelEvent,
} from '../src/modules/recommendations/session-reranker.js';
import {
  buildMediaTags,
  cleanWhisperTranscript,
  shouldTranscribeAudio,
} from '../src/modules/embeddings/media-tagger.js';
import { constructSourceText } from '../src/modules/embeddings/index.js';

describe('Session sequence reranker (2–3 swipe adaptation)', () => {
  const vecBooks = [1, 0, 0, 0];
  const vecBooks2 = [0.95, 0.31, 0, 0];
  const vecMusic = [0, 0, 1, 0];
  const vecMusic2 = [0, 0, 0.96, 0.28];

  it('returns zero boost when session sequence is empty', () => {
    const ctx = buildSessionRerankContext([], new Map());
    const score = computeSessionBoostForReel(ctx, {
      reelId: 'r1',
      authorId: 'a1',
      tags: ['books'],
      embedding: vecBooks,
    });
    expect(score.sessionBoost).toBe(0);
    expect(score.semanticMomentum).toBe(0);
  });

  it('pivots up similar reels and pushes down fast-skipped vibe within 2 swipes', () => {
    const events: SessionReelEvent[] = [
      {
        reelId: 'book-1',
        authorId: 'author-book',
        hashtags: ['books'],
        eventType: 'rewatch',
        completionRate: 1.0,
        durationSec: 25,
        isComplete: true,
        isRewatch: true,
        isFastSkip: false,
        at: Date.now(),
      },
      {
        reelId: 'music-1',
        authorId: 'author-music',
        hashtags: ['song'],
        eventType: 'skip_fast',
        completionRate: 0.08,
        durationSec: 12,
        isComplete: false,
        isRewatch: false,
        isFastSkip: true,
        at: Date.now() - 5000,
      },
    ];

    const embMap = new Map<string, number[]>([
      ['book-1', vecBooks],
      ['music-1', vecMusic],
      ['book-2', vecBooks2],
      ['music-2', vecMusic2],
    ]);

    const ctx = buildSessionRerankContext(events, embMap);
    const bookNext = computeSessionBoostForReel(ctx, {
      reelId: 'book-2',
      authorId: 'other-author',
      tags: ['books'],
      durationSec: 24,
      embedding: vecBooks2,
    });
    const musicNext = computeSessionBoostForReel(ctx, {
      reelId: 'music-2',
      authorId: 'author-music',
      tags: ['song'],
      durationSec: 12,
      embedding: vecMusic2,
    });

    expect(bookNext.sessionBoost).toBeGreaterThan(0.2);
    expect(bookNext.semanticMomentum).toBeGreaterThan(0.2);
    expect(musicNext.sessionBoost).toBeLessThan(-0.2);
    expect(musicNext.authorMomentum).toBeLessThan(0);
  });

  it('applies strong repeat fatigue to a reel just seen in this session', () => {
    const events: SessionReelEvent[] = [
      {
        reelId: 'r-just-seen',
        authorId: 'a1',
        hashtags: [],
        eventType: 'watch',
        completionRate: 0.6,
        durationSec: 15,
        isComplete: false,
        isRewatch: false,
        isFastSkip: false,
        at: Date.now(),
      },
    ];
    const ctx = buildSessionRerankContext(events, new Map([['r-just-seen', vecBooks]]));
    const repeated = computeSessionBoostForReel(ctx, {
      reelId: 'r-just-seen',
      authorId: 'a1',
      tags: [],
      embedding: vecBooks,
    });
    expect(repeated.repeatPenalty).toBeGreaterThanOrEqual(0.25);
  });
});

describe('Media tagger helpers', () => {
  it('cleans Whisper filler markers, unrelated scripts, music gibberish, and hallucination loops', () => {
    expect(cleanWhisperTranscript('[BLANK_AUDIO] (music) ♪')).toBe('');
    expect(cleanWhisperTranscript('[너지 끝]')).toBe('');
    expect(cleanWhisperTranscript('안녕하세요 반갑습니다')).toBe('');
    expect(
      cleanWhisperTranscript('Vish kadee bha jia jiteyya nahariyya', {
        audioRms: 0.18,
        silenceRatio: 0.09,
        durationSec: 12.1,
        caption: 'Damm This Songg!!!',
      })
    ).toBe('');
    expect(cleanWhisperTranscript('Thank you for watching.')).toBe('');
    expect(cleanWhisperTranscript('you you you you you you you you')).toBe('');
    expect(cleanWhisperTranscript('go home go home go home')).toBe('');
    expect(cleanWhisperTranscript(' [Music] Top 3 books you should never read ')).toBe(
      'Top 3 books you should never read'
    );
    expect(cleanWhisperTranscript('Aaj hum baat karenge teen books ke baare mein')).toBe(
      'Aaj hum baat karenge teen books ke baare mein'
    );
  });

  it('skips wall-to-wall loud music tracks before invoking Whisper', () => {
    expect(
      shouldTranscribeAudio({ hasAudio: true, rms: 0.19, silenceRatio: 0.02, sampleCount: 160000 })
    ).toBe(false);
    expect(
      shouldTranscribeAudio({ hasAudio: true, rms: 0.09, silenceRatio: 0.24, sampleCount: 160000 })
    ).toBe(true);
  });

  it('builds readable audio/visual/motion tags and folds them into embedding text', () => {
    const tags = buildMediaTags({
      durationSec: 8,
      hasAudio: true,
      audioRms: 0.19,
      brightness: 0.22,
      saturation: 0.55,
      motionScore: 0.62,
      dominantTone: 'warm',
      transcript: 'hello world',
    });
    expect(tags).toContain('short quick clip');
    expect(tags).toContain('energetic loud audio');
    expect(tags).toContain('spoken words');
    expect(tags).toContain('dark moody lighting');
    expect(tags).toContain('fast paced dynamic motion');

    const text = constructSourceText({
      contentType: 'reel',
      caption: '',
      transcript: 'Top 3 books you should never read',
      mediaTags: tags,
    });
    expect(text).toContain('Top 3 books');
    expect(text).toContain('energetic loud audio');
  });
});
