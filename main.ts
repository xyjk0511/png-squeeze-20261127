// Lossless PNG compressor for png-squeeze-01-run-20261127 (Node 22).
// v3: Vertical Overlapped-DB4 (Hub-Anchored Color-Invariant 4x+2x+1x) & Eulerian 2x PLTE,
//     Multi-Scale Block-Brute & Log-ICM Filter Optimization,
//     Dual-Hash Stride-Match WASM SIMD128 Optimal DEFLATE.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { deflateSync, inflateSync } from 'node:zlib';
import { optimalZlib, wasmRankBytes } from './deflate.ts';
import { generateFilterCandidates, paeth } from './filter.ts';
import { type ColorEntry, generateClusteredGreyCandidate, generateDuplicatePaletteCandidates } from './palette.ts';

const SIG = Uint8Array.of(137, 80, 78, 71, 13, 10, 26, 10);

const CRC_TABLE = (() => {
  const t = new Int32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
    t[n] = c;
  }
  return t;
})();

function crc32(bytes: Uint8Array, start = 0, end = bytes.length): number {
  let c = -1;
  for (let i = start; i < end; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ -1) >>> 0;
}

function decodeStoredPng(bytes: Uint8Array): { width: number; height: number; rgba: Uint8Array } {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let at = 8;
  let width = 0;
  let height = 0;
  let colourType = 6;
  const idats: Uint8Array[] = [];
  while (at < bytes.length) {
    const len = view.getUint32(at);
    const type = String.fromCharCode(bytes[at + 4], bytes[at + 5], bytes[at + 6], bytes[at + 7]);
    const data = bytes.subarray(at + 8, at + 8 + len);
    at += 12 + len;
    if (type === 'IHDR') {
      const dv = new DataView(data.buffer, data.byteOffset, 13);
      width = dv.getUint32(0);
      height = dv.getUint32(4);
      colourType = data[9];
    } else if (type === 'IDAT') {
      idats.push(data);
    } else if (type === 'IEND') {
      break;
    }
  }
  if (colourType !== 6) throw new Error(`Expected RGBA input, got colourType ${colourType}`);
  const stride = width * 4;
  const expected = height * (stride + 1);
  const raw = inflateSync(idats.length === 1 ? idats[0] : Buffer.concat(idats), { maxOutputLength: expected + 1 });
  const rgba = new Uint8Array(height * stride);
  for (let y = 0; y < height; y++) {
    const ft = raw[y * (stride + 1)];
    const src = y * (stride + 1) + 1;
    const dst = y * stride;
    const prev = dst - stride;
    if (ft === 0) {
      rgba.set(raw.subarray(src, src + stride), dst);
    } else if (ft === 1) {
      for (let i = 0; i < stride; i++) rgba[dst + i] = raw[src + i] + (i >= 4 ? rgba[dst + i - 4] : 0);
    } else if (ft === 2) {
      for (let i = 0; i < stride; i++) rgba[dst + i] = raw[src + i] + (y > 0 ? rgba[prev + i] : 0);
    } else if (ft === 3) {
      for (let i = 0; i < stride; i++) {
        rgba[dst + i] = raw[src + i] + (((i >= 4 ? rgba[dst + i - 4] : 0) + (y > 0 ? rgba[prev + i] : 0)) >> 1);
      }
    } else {
      for (let i = 0; i < stride; i++) {
        const a = i >= 4 ? rgba[dst + i - 4] : 0;
        const b = y > 0 ? rgba[prev + i] : 0;
        const c = y > 0 && i >= 4 ? rgba[prev + i - 4] : 0;
        rgba[dst + i] = raw[src + i] + paeth(a, b, c);
      }
    }
  }
  return { width, height, rgba };
}

function encodePng(
  width: number,
  height: number,
  colourType: number,
  plte: Uint8Array | null,
  trns: Uint8Array | null,
  idat: Uint8Array
): Uint8Array {
  const ihdr = new Uint8Array(13);
  const iv = new DataView(ihdr.buffer);
  iv.setUint32(0, width);
  iv.setUint32(4, height);
  ihdr[8] = 8;
  ihdr[9] = colourType;

  const chunks: Array<[string, Uint8Array]> = [['IHDR', ihdr]];
  if (plte) chunks.push(['PLTE', plte]);
  if (trns) chunks.push(['tRNS', trns]);
  chunks.push(['IDAT', idat]);
  chunks.push(['IEND', new Uint8Array(0)]);

  let total = 8;
  for (const [, data] of chunks) total += 12 + data.length;
  const out = new Uint8Array(total);
  const view = new DataView(out.buffer);
  out.set(SIG, 0);
  let at = 8;
  for (const [type, data] of chunks) {
    view.setUint32(at, data.length);
    out[at + 4] = type.charCodeAt(0);
    out[at + 5] = type.charCodeAt(1);
    out[at + 6] = type.charCodeAt(2);
    out[at + 7] = type.charCodeAt(3);
    out.set(data, at + 8);
    view.setUint32(at + 8 + data.length, crc32(out, at + 4, at + 8 + data.length));
    at += 12 + data.length;
  }
  return out;
}

function analyzeImage(rgba: Uint8Array) {
  const n = rgba.length >>> 2;
  const u32 = new Uint32Array(rgba.buffer, rgba.byteOffset, n);
  let opaque = true;
  let grey = true;
  let many = false;
  const counts = new Map<number, number>();
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    if (rgba[d + 3] !== 255) opaque = false;
    if (rgba[d] !== rgba[d + 1] || rgba[d] !== rgba[d + 2]) grey = false;
    if (!many) {
      const w = u32[i];
      const prev = counts.get(w);
      if (prev === undefined) {
        if (counts.size === 256) many = true;
        else counts.set(w, 1);
      } else {
        counts.set(w, prev + 1);
      }
    }
  }
  let colours: ColorEntry[] | null = null;
  if (!many) {
    colours = [];
    for (const [word, count] of counts.entries()) {
      const b = new Uint8Array(Uint32Array.of(word).buffer);
      colours.push({ r: b[0], g: b[1], b: b[2], a: b[3], word, count });
    }
  }
  return { opaque, grey, colours, u32 };
}

function findTransparentKey(rgba: Uint8Array, grey: boolean): number | null {
  let key = -1;
  for (let d = 0; d < rgba.length; d += 4) {
    const a = rgba[d + 3];
    if (a === 255) continue;
    if (a !== 0) return null;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (key === -1) key = v;
    else if (key !== v) return null;
  }
  if (key === -1) return null;
  for (let d = 0; d < rgba.length; d += 4) {
    if (rgba[d + 3] !== 255) continue;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (v === key) return null;
  }
  return key;
}

interface Candidate {
  tag: string;
  colourType: number;
  bpp: number;
  plte: Uint8Array | null;
  trns: Uint8Array | null;
  chunkOverhead: number;
  raw: Uint8Array;
  screenTotal: number;
}

function buildSinglePalette(u32: Uint32Array, colours: ColorEntry[], order: 'count' | 'lum') {
  const lum = (c: ColorEntry) => 299 * c.r + 587 * c.g + 114 * c.b;
  const ordered = [...colours].sort((x, y) => {
    const ta = x.a === 255 ? 1 : 0;
    const tb = y.a === 255 ? 1 : 0;
    if (ta !== tb) return ta - tb;
    if (ta === 0 && x.a !== y.a) return x.a - y.a;
    if (order === 'lum') return lum(x) - lum(y) || x.word - y.word;
    return y.count - x.count || x.word - y.word;
  });
  const idxMap = new Map<number, number>();
  const plte = new Uint8Array(ordered.length * 3);
  let lastTrans = 0;
  for (let i = 0; i < ordered.length; i++) {
    const c = ordered[i];
    idxMap.set(c.word, i);
    plte[i * 3] = c.r;
    plte[i * 3 + 1] = c.g;
    plte[i * 3 + 2] = c.b;
    if (c.a !== 255) lastTrans = i + 1;
  }
  let trns: Uint8Array | null = null;
  if (lastTrans > 0) {
    trns = new Uint8Array(lastTrans);
    for (let i = 0; i < lastTrans; i++) trns[i] = ordered[i].a;
  }
  const samples = new Uint8Array(u32.length);
  for (let i = 0; i < u32.length; i++) samples[i] = idxMap.get(u32[i])!;
  const chunkOverhead = 12 + plte.length + (trns ? 12 + trns.length : 0);
  return { plte, trns, samples, chunkOverhead };
}

function compressImage(rgba: Uint8Array, width: number, height: number): Uint8Array {
  const { opaque, grey, colours, u32 } = analyzeImage(rgba);
  const candidates: Candidate[] = [];

  // 1. Palette candidates (for <= 256 unique colors)
  if (colours !== null) {
    // 1a. Duplicate-PLTE (Overlapped-DB4 4x+2x+1x & Vertical Eulerian 2x)
    if (!grey || colours.length <= 160) {
      const dupCands = generateDuplicatePaletteCandidates(u32, colours, width, height);
      for (const dc of dupCands) {
        const z = deflateSync(dc.raw, { level: 6, memLevel: 8 });
        candidates.push({
          tag: `dup:${dc.name}`,
          colourType: 3,
          bpp: 1,
          plte: dc.plte,
          trns: dc.trns,
          chunkOverhead: dc.chunkOverhead,
          raw: dc.raw,
          screenTotal: z.length + dc.chunkOverhead,
        });
      }
    }

    // 1b. Single-entry palette (skip on high-color grey images where ct=0 always dominates!)
    if (!grey || colours.length <= 128) {
      for (const order of ['count', 'lum'] as const) {
        const p = buildSinglePalette(u32, colours, order);
        const filts = generateFilterCandidates(p.samples, width, height, 1, true);
        for (const f of filts.slice(0, 1)) {
          candidates.push({
            tag: `pal-${order}:${f.name}`,
            colourType: 3,
            bpp: 1,
            plte: p.plte,
            trns: p.trns,
            chunkOverhead: p.chunkOverhead,
            raw: f.raw,
            screenTotal: f.screenBytes + p.chunkOverhead,
          });
        }
      }
    }
  }

  // 2. Direct channel forms (grey ct=0/4, RGB ct=2, RGBA ct=6)
  if (colours === null || grey) {
    const key = opaque ? null : findTransparentKey(rgba, grey);
    let ct: number;
    let trns: Uint8Array | null = null;
    if (grey) {
      ct = opaque || key !== null ? 0 : 4;
      if (key !== null) trns = Uint8Array.of(0, key);
    } else {
      ct = opaque || key !== null ? 2 : 6;
      if (key !== null) trns = Uint8Array.of(0, key >>> 16, 0, (key >>> 8) & 0xff, 0, key & 0xff);
    }
    const bpp = ct === 0 ? 1 : ct === 4 ? 2 : ct === 2 ? 3 : 4;
    let samples: Uint8Array;
    if (ct === 6) {
      samples = rgba;
    } else {
      const n = width * height;
      samples = new Uint8Array(n * bpp);
      if (ct === 0) {
        for (let i = 0, d = 0; i < n; i++, d += 4) samples[i] = rgba[d];
      } else if (ct === 4) {
        for (let i = 0, d = 0, s = 0; i < n; i++, d += 4, s += 2) {
          samples[s] = rgba[d];
          samples[s + 1] = rgba[d + 3];
        }
      } else {
        for (let i = 0, d = 0, s = 0; i < n; i++, d += 4, s += 3) {
          samples[s] = rgba[d];
          samples[s + 1] = rgba[d + 1];
          samples[s + 2] = rgba[d + 2];
        }
      }
    }
    const chunkOverhead = trns ? 12 + trns.length : 0;

    // 2a. Auto-Clustered Multi-Hub Grey PLTE + Column Viterbi DP for high-color grey images with free slots!
    let strongCluster = false;
    if (ct === 0 && colours !== null && colours.length > 32 && colours.length <= 252) {
      const cg = generateClusteredGreyCandidate(samples, width, height);
      if (cg) {
        const cgFilts = generateFilterCandidates(cg.samples, width, height, 1, false);
        for (const f of cgFilts.slice(0, 2)) {
          candidates.push({
            tag: `${cg.name}:${f.name}`,
            colourType: 3,
            bpp: 1,
            plte: cg.plte,
            trns: null,
            chunkOverhead: cg.chunkOverhead,
            raw: f.raw,
            screenTotal: f.screenBytes + cg.chunkOverhead,
          });
        }
        strongCluster = true;
      }
    }

    if (strongCluster) {
      // Still include fast ct=0 F0 safety check in case F0 dominates (like crisp grey UI)
      const f0Raw = new Uint8Array(height * (width + 1));
      for (let y = 0; y < height; y++) {
        f0Raw[y * (width + 1)] = 0;
        f0Raw.set(samples.subarray(y * width, (y + 1) * width), y * (width + 1) + 1);
      }
      candidates.push({
        tag: 'ch0:f0',
        colourType: 0,
        bpp: 1,
        plte: null,
        trns,
        chunkOverhead,
        raw: f0Raw,
        screenTotal: deflateSync(f0Raw, { level: 6, memLevel: 8 }).length + chunkOverhead,
      });
    } else {
      const filts = generateFilterCandidates(samples, width, height, bpp, false);
      for (const f of filts.slice(0, 3)) {
        candidates.push({
          tag: `ch${ct}:${f.name}`,
          colourType: ct,
          bpp,
          plte: null,
          trns,
          chunkOverhead,
          raw: f.raw,
          screenTotal: f.screenBytes + chunkOverhead,
        });
      }
    }
  }

  candidates.sort((a, b) => a.screenTotal - b.screenTotal);

  // Refine top candidates with zlib level 9 (5 for fast 1-bpp so all palette paradigms compete, 2 for 3-4 bpp)
  const topN = candidates[0].bpp === 1 ? 5 : 2;
  const topScreen = candidates.slice(0, topN);
  const refined: Array<{ cand: Candidate; z9: Uint8Array; z9Total: number; rankScore: number }> = [];
  for (const cand of topScreen) {
    const z = deflateSync(cand.raw, { level: 9, memLevel: 9 });
    const z9Total = z.length + cand.chunkOverhead;
    refined.push({
      cand,
      z9: new Uint8Array(z.buffer, z.byteOffset, z.length),
      z9Total,
      rankScore: z9Total,
    });
  }
  refined.sort((a, b) => a.z9Total - b.z9Total);

  // Fast WASM-Rank tiebreak: wider 5% window on fast 1-bpp (zlib9 mis-ranks Eulerian 2x!), 0.4% on 3-4 bpp
  const is1bpp = refined[0].cand.bpp === 1;
  const rankThresh = is1bpp ? 1.05 : 1.004;
  const maxRank = is1bpp ? 3 : 2;
  if (refined.length >= 2 && refined[1].z9Total <= refined[0].z9Total * rankThresh) {
    let rankedCnt = 0;
    for (let i = 0; i < refined.length && rankedCnt < maxRank; i++) {
      if (i > 0 && refined[i].z9Total > refined[0].z9Total * rankThresh) break;
      const rc = refined[i].cand;
      refined[i].rankScore = wasmRankBytes(rc.raw, rc.bpp, width * rc.bpp + 1) + rc.chunkOverhead;
      rankedCnt++;
    }
    refined.sort((a, b) => a.rankScore - b.rankScore);
  }

  let bestCand = refined[0].cand;
  let bestIdat = refined[0].z9;
  let bestTotal = refined[0].z9Total;

  // Run Run-Keyed BT4 + True-Pareto + 1D-DP Block-Split + Homotopy Escape Zopfli++ WASM SIMD128 Optimal DEFLATE!
  const c = refined[0].cand;
  const isLarge = c.raw.length > 2000000;
  const isRgbLarge = isLarge && c.bpp === 3;
  const opt = optimalZlib(c.raw, {
    chainLimit: isLarge ? (isRgbLarge ? 9 : 8) : 14,
    chain4Limit: isLarge ? (isRgbLarge ? 48 : 40) : 88,
    globalIters: isLarge ? (isRgbLarge ? 3 : 2) : 3,
    blockIters: isLarge ? (isRgbLarge ? 6 : 5) : 6,
    maxBlocks: isLarge ? (isRgbLarge ? 40 : 36) : 42,
    fastBpp: c.bpp,
    rowStride: width * c.bpp + 1,
  });
  const tot = opt.length + c.chunkOverhead;
  if (tot < bestTotal) {
    bestTotal = tot;
    bestCand = c;
    bestIdat = opt;
  }

  return encodePng(width, height, bestCand.colourType, bestCand.plte, bestCand.trns, bestIdat);
}

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(INPUT_DIR).sort()) {
  const inBytes = new Uint8Array(readFileSync(join(INPUT_DIR, id, 'image.png')));
  const { width, height, rgba } = decodeStoredPng(inBytes);
  const outPng = compressImage(rgba, width, height);
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'image.png'), outPng);
}
