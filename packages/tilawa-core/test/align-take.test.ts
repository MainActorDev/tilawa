/**
 * Khatamin fork (S13): `session.alignTake()`, the take's word spans after `end()`.
 * - off until called: the events are the same with and without it;
 * - only after the end, never after dispose;
 * - spans follow the tracked reading order, a re-reading after a backward move is a new occurrence (synthetic
 *   posteriors, exact frames);
 * - on the real lite model (when cached) and a real recitation, every word of the passage gets a span in order.
 */
import { existsSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { loadReferenceIndex, SessionEndedError } from "../src/index.js";
import type { EngineEvent, ReferenceAssetV6, WordRef } from "../src/index.js";
import { PosteriorFrames } from "../src/engine/index.js";
import { alignV6Take } from "../src/runtime/v6-session.js";
import type { V6TimelineNode } from "../src/runtime/v6-session.js";
import { createTilawa, readWav } from "../src/node.js";
import { asset, tinyTilawa, wav } from "./helpers.js";

const index = loadReferenceIndex(asset<ReferenceAssetV6>("ref-v6-45.json"));
const wiOf = (s: number, a: number, w: number) => index.words.findIndex((x) => x.surah === s && x.ayah === a && x.word === w);

describe("alignTake (Khatamin fork, S13)", () => {
  it("is off until called: the same events with and without it, and it can be called again", async () => {
    const tilawa = await tinyTilawa();
    const clip = await wav();
    const run = async (align: boolean) => {
      const s = tilawa.startMemorization({ surah: 1, fromAyah: 1, toAyah: 7 }, { confirm: { after: "next-word" } });
      const seen: EngineEvent[] = [];
      s.subscribe((e) => seen.push(e));
      for (let a = 0; a < clip.samples.length; a += 1600) await s.pushAudio(clip.samples.subarray(a, a + 1600), clip.sampleRate);
      await s.end();
      const before = JSON.stringify(seen);
      const spans = align ? s.alignTake() : [];
      if (align) expect(s.alignTake()).toEqual(spans);
      expect(JSON.stringify(seen)).toBe(before);
      return { events: JSON.stringify(seen), mistakes: JSON.stringify(s.mistakes()) };
    };
    expect(await run(true)).toEqual(await run(false));
    await tilawa.dispose();
  });

  it("answers only after the end and before dispose", async () => {
    const tilawa = await tinyTilawa();
    const clip = await wav();
    const s = tilawa.startFreeRecitation();
    await s.pushAudio(clip.samples.subarray(0, 16000), clip.sampleRate);
    expect(() => s.alignTake()).toThrow(SessionEndedError);
    const ending = s.end();
    expect(() => s.alignTake()).toThrow(SessionEndedError);
    await ending;
    expect(Array.isArray(s.alignTake())).toBe(true);
    s.dispose();
    expect(() => s.alignTake()).toThrow(SessionEndedError);
    await tilawa.dispose();
  });

  it("follows the tracked reading order; a re-reading after a backward move is a new occurrence", () => {
    // 1:2:1..4, then back to 1:2:3..4 (a repeat), then 1:3:1..2. Each phoneme 3 frames of its token, one blank between.
    const order: WordRef[] = [
      { surah: 1, ayah: 2, word: 1 },
      { surah: 1, ayah: 2, word: 2 },
      { surah: 1, ayah: 2, word: 3 },
      { surah: 1, ayah: 2, word: 4 },
      { surah: 1, ayah: 2, word: 3 },
      { surah: 1, ayah: 2, word: 4 },
      { surah: 1, ayah: 3, word: 1 },
      { surah: 1, ayah: 3, word: 2 },
    ];
    const tokenToId = new Map<string, number>();
    for (const r of order) {
      const w = index.words[wiOf(r.surah, r.ayah, r.word)];
      for (let p = w.start; p < w.end; p++) if (!tokenToId.has(index.phonemes[p])) tokenToId.set(index.phonemes[p], tokenToId.size + 1);
    }
    const ids: number[] = [];
    const probs: number[] = [];
    const row = (id: number) => {
      ids.push(id, id === 0 ? 1 : 0);
      probs.push(0.98, 0.02);
    };
    for (let f = 0; f < 10; f++) row(0); // lead-in silence
    const truth: { wi: number; frame: number; endFrame: number }[] = [];
    const raw: V6TimelineNode[] = [];
    for (const r of order) {
      const wi = wiOf(r.surah, r.ayah, r.word);
      const w = index.words[wi];
      const frame = ids.length / 2;
      for (let p = w.start; p < w.end; p++) {
        for (let k = 0; k < 3; k++) row(tokenToId.get(index.phonemes[p])!);
        row(0);
      }
      const endFrame = ids.length / 2;
      for (let f = 0; f < 4; f++) row(0); // a pause between words
      truth.push({ wi, frame, endFrame });
      // The tracker locks a little after the word starts, as live (t10 in 10 ms units, 40 ms frames).
      const t10 = (frame + 3) * 4;
      raw.push({ wi, t10, start10: Math.max(0, t10 - 60), end10: t10 + 10, ref: r, aligned: false });
    }
    for (let f = 0; f < 10; f++) row(0);
    const pf = new PosteriorFrames(tokenToId.size);
    pf.append({ k: 2, startFrame: 0, nFrames: ids.length / 2, ids, probs });

    const spans = alignV6Take(pf, raw, index, tokenToId, { shift10ms: 0 });
    expect(spans.map((s) => `${s.word.ayah}:${s.word.word}#${s.occurrence}`)).toEqual([
      "2:1#0",
      "2:2#0",
      "2:3#0",
      "2:4#0",
      "2:3#1",
      "2:4#1",
      "3:1#0",
      "3:2#0",
    ]);
    spans.forEach((s, i) => {
      expect(Math.abs(s.startMs - truth[i].frame * 40)).toBeLessThanOrEqual(40);
      expect(s.endMs).toBeGreaterThan(s.startMs);
      if (i > 0) expect(s.startMs).toBeGreaterThan(spans[i - 1].startMs);
    });
    // Read-only: the tracked timeline is unchanged.
    expect(raw.every((n) => !n.aligned)).toBe(true);
    expect(alignV6Take(null, raw, index, tokenToId)).toEqual([]);
    expect(alignV6Take(pf, [], index, tokenToId)).toEqual([]);
  });

  // The real v6 lite model, when cached here (TILAWA_CACHE_DIR, default ~/.cache/tilawa); a real recitation:
  // TILAWA_ALIGN_WAV (16 kHz mono, Al-Fatihah) or the package's own test clip. Skipped without the model.
  const cacheDir = process.env.TILAWA_CACHE_DIR ?? join(homedir(), ".cache", "tilawa");
  const haveModel = existsSync(join(cacheDir, "tilawa-v6-lite-int8@2", "model.onnx"));
  it.skipIf(!haveModel)("on the lite model, gives every word of Al-Fatihah a span, in order", async () => {
    const tilawa = await createTilawa({ telemetry: false, cacheDir });
    const file = process.env.TILAWA_ALIGN_WAV;
    const clip = file ? await readWav(file) : await wav();
    const s = tilawa.startMemorization({ surah: 1, fromAyah: 1, toAyah: 7 }, { confirm: { after: "next-word" } });
    const positions: number[] = [];
    s.subscribe((e) => e.type === "position" && e.state === "locked" && e.expected && positions.push(e.timeMs));
    for (let a = 0; a < clip.samples.length; a += clip.sampleRate / 10)
      await s.pushAudio(clip.samples.subarray(a, a + clip.sampleRate / 10), clip.sampleRate);
    await s.end();
    const spans = s.alignTake();
    expect(spans.length).toBeGreaterThan(0);
    for (let i = 1; i < spans.length; i++) expect(spans[i].startMs).toBeGreaterThanOrEqual(spans[i - 1].startMs);
    for (const sp of spans) expect(sp.endMs).toBeGreaterThan(sp.startMs);
    if (file) {
      const words = index.words.filter((w) => w.surah === 1 && w.end > w.start).length;
      expect(spans.map((x) => x.occurrence).every((o) => o === 0)).toBe(true);
      expect(spans.length).toBe(words);
    }
    s.dispose();
    await tilawa.dispose();
  }, 60_000);
});
