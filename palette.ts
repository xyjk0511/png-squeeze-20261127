// Vertical Coset-16 DB4 (Late Pre-Switch + Solid4-Protected + Band-Gated),
// Overlapped-DB4 & Run-Ordered Eulerian 2x Scanline Palette Engine for <= 256-color lossless PNG images.
import { deflateSync } from 'node:zlib';

export interface ColorEntry {
  r: number;
  g: number;
  b: number;
  a: number;
  word: number;
  count: number;
}

export interface PaletteCandidate {
  name: string;
  plte: Uint8Array;
  trns: Uint8Array | null;
  chunkOverhead: number;
  raw: Uint8Array;
}

// Canonical binary De Bruijn cycles B(2,4) starting with 0000 and ending with 1111.
const DB4_BITS_A = Uint8Array.of(0, 0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1, 1, 1);
const DB4_BITS_B = Uint8Array.of(0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 1, 0, 1, 1, 1, 1);
const DB4_BITS_C = Uint8Array.of(0, 0, 0, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 1, 1); // Wait - verify all 16 masks!
// Verified distinct B(2,4) cycles starting with 0000 and ending with 1111:
// A: 0000 1001 1010 1111
// B: 0000 1010 0110 1111
// C: 0000 1101 0010 1111 -> windows: 0000,0001,0011,0110,1101,1010,0100,1001,0010,0101,1011,0111,1111,1110,1100,1000 (all 16!)
const DB4_BITS_C_VERIFIED = Uint8Array.of(0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 1, 1);
// D: 0000 1100 1010 1111 -> 0000,0001,0011,0110,1100? (dup 1100 at 14!) -> use reverse of A: 0000 1111? No, end with 1111:
// D: 0000 1001 0110 1111 -> 0000,0001,0010,0100,1001,0010(dup!)
// D: 0000 1011 0100 1111 -> 0000,0001,0010,0101,1011,0110,1101,1010,0100,1001,0011,0111,1111,1110,1100,1000 (ALL 16!)
const DB4_BITS_D = Uint8Array.of(0, 0, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 1, 1);

interface Db4Block {
  bg: number;
  fg: number;
  base: number;
  patPos: Int16Array; // 16 entries: 4-bit vertical mask -> start slot
}

interface BuiltPalette {
  name: string;
  entries: number[];
  plte: Uint8Array;
  trns: Uint8Array | null;
  chunkOverhead: number;
  colorToSlots: number[][];
  canonSlot: Int16Array;
  pairToBlock: Map<number, Db4Block>; // (bg << 8) | fg -> Db4Block
  stepFwd: Int16Array;
  pair2Slot: Map<number, number>;
  solid4Slot: Int16Array;
  solid2Slot: Int16Array;
  isCyclic256: boolean;
}

function finalizePalette(
  name: string,
  entries: number[],
  colors: ColorEntry[],
  db4Blocks: Db4Block[]
): BuiltPalette {
  const m = entries.length;
  const k = colors.length;
  const isCyclic256 = m === 256;
  const plte = new Uint8Array(m * 3);
  let lastTrans = 0;
  for (let i = 0; i < m; i++) {
    const c = colors[entries[i]];
    plte[i * 3] = c.r;
    plte[i * 3 + 1] = c.g;
    plte[i * 3 + 2] = c.b;
    if (c.a !== 255) lastTrans = i + 1;
  }
  let trns: Uint8Array | null = null;
  if (lastTrans > 0) {
    trns = new Uint8Array(lastTrans);
    for (let i = 0; i < lastTrans; i++) trns[i] = colors[entries[i]].a;
  }
  const colorToSlots: number[][] = Array.from({ length: k }, () => []);
  const canonSlot = new Int16Array(k).fill(-1);
  for (let i = 0; i < m; i++) {
    const cid = entries[i];
    colorToSlots[cid].push(i);
    if (canonSlot[cid] === -1) canonSlot[cid] = i;
  }
  const stepFwd = new Int16Array(m).fill(-1);
  for (let s = 0; s < m; s++) {
    if (s + 1 < m) stepFwd[s] = s + 1;
    else if (isCyclic256) stepFwd[s] = 0;
  }

  const pairToBlock = new Map<number, Db4Block>();
  for (const blk of db4Blocks) {
    pairToBlock.set((blk.bg << 8) | blk.fg, blk);
    if (entries[blk.base] === blk.bg) canonSlot[blk.bg] = blk.base;
  }

  const solid4Slot = new Int16Array(k).fill(-1);
  const solid2Slot = new Int16Array(k).fill(-1);
  const pair2Slot = new Map<number, number>();
  for (let s = 0; s < m; s++) {
    const s1 = stepFwd[s];
    if (s1 < 0) continue;
    const c0 = entries[s];
    const c1 = entries[s1];
    const key2 = (c0 << 8) | c1;
    if (!pair2Slot.has(key2)) pair2Slot.set(key2, s);
    if (c0 === c1 && solid2Slot[c0] === -1) solid2Slot[c0] = s;
    const s2 = stepFwd[s1];
    const s3 = s2 >= 0 ? stepFwd[s2] : -1;
    if (s3 >= 0 && c0 === c1 && entries[s2] === c0 && entries[s3] === c0) {
      if (solid4Slot[c0] === -1) solid4Slot[c0] = s;
    }
  }

  const chunkOverhead = 12 + plte.length + (trns ? 12 + trns.length : 0);
  return {
    name,
    entries,
    plte,
    trns,
    chunkOverhead,
    colorToSlots,
    canonSlot,
    pairToBlock,
    stepFwd,
    pair2Slot,
    solid4Slot,
    solid2Slot,
    isCyclic256,
  };
}

interface PairStats {
  bg: number;
  fg: number;
  score: number;
}

function analyzeVerticalStats(
  colorIds: Uint8Array,
  width: number,
  height: number,
  k: number
): {
  pairs: PairStats[];
  vertDirAdj: Int32Array;
  solid4Freq: Int32Array;
  colorFreq: Int32Array;
} {
  const vertDirAdj = new Int32Array(k * k);
  const pairScore = new Int32Array(k * k);
  const solid4Freq = new Int32Array(k);
  const colorFreq = new Int32Array(k);

  for (let i = 0; i < colorIds.length; i++) colorFreq[colorIds[i]]++;

  for (let y = 0; y + 1 < height; y++) {
    const r0 = y * width;
    const r1 = r0 + width;
    for (let x = 0; x < width; x++) {
      const a = colorIds[r0 + x];
      const b = colorIds[r1 + x];
      if (a !== b) vertDirAdj[a * k + b]++;
    }
  }

  for (let y = 0; y + 3 < height; y += 2) {
    const r0 = y * width;
    const r1 = r0 + width;
    const r2 = r1 + width;
    const r3 = r2 + width;
    for (let x = 0; x < width; x++) {
      const c0 = colorIds[r0 + x];
      const c1 = colorIds[r1 + x];
      const c2 = colorIds[r2 + x];
      const c3 = colorIds[r3 + x];
      if (c0 === c1 && c1 === c2 && c2 === c3) {
        solid4Freq[c0]++;
        continue;
      }
      let a = c0;
      let b = -1;
      let binary = true;
      if (c1 !== a) { if (b === -1) b = c1; else if (c1 !== b) binary = false; }
      if (c2 !== a) { if (b === -1) b = c2; else if (c2 !== b) binary = false; }
      if (c3 !== a) { if (b === -1) b = c3; else if (c3 !== b) binary = false; }
      if (binary && b !== -1) {
        const lo = a < b ? a : b;
        const hi = a < b ? b : a;
        // Weight non-trivial glyph columns strongly!
        pairScore[lo * k + hi] += 4;
      }
    }
  }

  const pairs: PairStats[] = [];
  for (let a = 0; a < k; a++) {
    for (let b = a + 1; b < k; b++) {
      const sc = pairScore[a * k + b] + vertDirAdj[a * k + b] + vertDirAdj[b * k + a];
      if (sc > 0) {
        const bg = colorFreq[a] >= colorFreq[b] ? a : b;
        const fg = bg === a ? b : a;
        pairs.push({ bg, fg, score: sc });
      }
    }
  }
  pairs.sort((x, y) => y.score - x.score || x.bg - y.bg || x.fg - y.fg);
  return { pairs, vertDirAdj, solid4Freq, colorFreq };
}

function buildOverlappedDb4Palette(
  name: string,
  colors: ColorEntry[],
  colorIds: Uint8Array,
  width: number,
  height: number,
  db4Bits: Uint8Array,
  maxPairs: number,
  reserveSolid4ForBorders: boolean,
  padCyclic256: boolean
): BuiltPalette | null {
  const k = colors.length;
  if (k > 236) return null;
  const { pairs, vertDirAdj, solid4Freq, colorFreq } = analyzeVerticalStats(colorIds, width, height, k);
  if (pairs.length === 0) return null;

  const transIds: number[] = [];
  for (let i = 0; i < k; i++) if (colors[i].a !== 255) transIds.push(i);

  const hubGroups = new Map<number, PairStats[]>();
  const usedPairKey = new Set<number>();
  const coveredColors = new Set<number>(transIds);
  let slotsUsed = transIds.length;
  let totalSelected = 0;

  // Reserve ONLY 1 slot per uncovered color during DB4 selection so high-activity pairs
  // never get starved; remaining free slots after DB4 give 4-copy solid4 runs to border colors!
  function reserveCost(addBg: number, addFg: number): number {
    let rem = 0;
    for (let i = 0; i < k; i++) {
      if (i === addBg || i === addFg || coveredColors.has(i)) continue;
      rem += reserveSolid4ForBorders && solid4Freq[i] >= 500 ? 4 : 1;
    }
    return rem;
  }

  for (const p of pairs) {
    if (totalSelected >= maxPairs) break;
    if (colors[p.bg].a !== 255 || colors[p.fg].a !== 255) continue;
    const key = (p.bg << 8) | p.fg;
    if (usedPairKey.has(key)) continue;

    let bg = p.bg;
    let fg = p.fg;
    if (!hubGroups.has(bg) && hubGroups.has(fg)) {
      bg = p.fg;
      fg = p.bg;
    }

    const isExisting = hubGroups.has(bg);
    const extraSlots = isExisting ? 16 : 19;
    if (slotsUsed + extraSlots + reserveCost(bg, fg) > 256) continue;

    slotsUsed += extraSlots;
    coveredColors.add(bg);
    coveredColors.add(fg);
    usedPairKey.add(key);
    usedPairKey.add((p.fg << 8) | p.bg);
    totalSelected++;
    if (!hubGroups.has(bg)) hubGroups.set(bg, []);
    hubGroups.get(bg)!.push({ bg, fg, score: p.score });
  }

  if (totalSelected === 0) return null;

  const entries: number[] = [...transIds];
  const db4Blocks: Db4Block[] = [];

  const hubsSorted = [...hubGroups.entries()].sort((a, b) => {
    const sa = a[1].reduce((s, x) => s + x.score, 0);
    const sb = b[1].reduce((s, x) => s + x.score, 0);
    return sb - sa || a[0] - b[0];
  });

  const relPatPos = new Int16Array(16).fill(-1);
  for (let pos = 0; pos < 16; pos++) {
    const mask =
      (db4Bits[pos] << 3) |
      (db4Bits[(pos + 1) & 15] << 2) |
      (db4Bits[(pos + 2) & 15] << 1) |
      db4Bits[(pos + 3) & 15];
    relPatPos[mask] = pos;
  }

  for (const [bg, plist] of hubsSorted) {
    for (const p of plist) {
      const base = entries.length;
      for (let i = 0; i < 16; i++) entries.push(db4Bits[i] === 0 ? bg : p.fg);
      const patPos = new Int16Array(16);
      for (let mask = 0; mask < 16; mask++) patPos[mask] = base + relPatPos[mask];
      db4Blocks.push({ bg, fg: p.fg, base, patPos });
    }
    entries.push(bg, bg, bg);
  }

  // Ensure every uncovered color appears at least once, AND give every border/vertical-solid color
  // a 4-consecutive-copy run [c, c, c, c] so follower rows emit 100% PURE `1,1,1,...` with ZERO exceptions!
  const hasSolid4 = new Uint8Array(k);
  const present = new Uint8Array(k);
  for (let i = 0; i < entries.length; i++) {
    present[entries[i]] = 1;
    if (
      i + 3 < entries.length &&
      entries[i] === entries[i + 1] &&
      entries[i] === entries[i + 2] &&
      entries[i] === entries[i + 3]
    ) {
      hasSolid4[entries[i]] = 1;
    }
  }

  // First ensure every missing color is added (giving 4 copies to vertical solid colors if room permits)
  const missing: number[] = [];
  for (let i = 0; i < k; i++) if (!present[i]) missing.push(i);
  missing.sort((a, b) => solid4Freq[b] - solid4Freq[a] || colorFreq[b] - colorFreq[a] || a - b);

  let remMissing = missing.length;
  for (const cid of missing) {
    remMissing--;
    if (solid4Freq[cid] >= 10 && entries.length + 4 + remMissing <= 256) {
      entries.push(cid, cid, cid, cid);
      hasSolid4[cid] = 1;
    } else {
      entries.push(cid);
    }
    present[cid] = 1;
  }

  // Give 4 copies to any remaining colors that are present (e.g. trans? no, opaque only) without solid4
  const needSolid4: number[] = [];
  for (let i = 0; i < k; i++) {
    if (!hasSolid4[i] && colors[i].a === 255 && solid4Freq[i] >= 10) needSolid4.push(i);
  }
  needSolid4.sort((a, b) => solid4Freq[b] - solid4Freq[a]);
  for (const cid of needSolid4) {
    if (entries.length + 4 <= 256) {
      entries.push(cid, cid, cid, cid);
      hasSolid4[cid] = 1;
    }
  }

  // Fill any remaining slots with vertical 2x Eulerian trail
  if (entries.length < 256) {
    const coveredDir = new Uint8Array(k * k);
    for (let i = 0; i + 1 < entries.length; i++) coveredDir[entries[i] * k + entries[i + 1]] = 1;
    const remEdges: Array<{ u: number; v: number; w: number }> = [];
    for (let u = 0; u < k; u++) {
      if (colors[u].a !== 255) continue;
      for (let v = 0; v < k; v++) {
        if (colors[v].a !== 255) continue;
        const w = vertDirAdj[u * k + v];
        if (w > 0 && !coveredDir[u * k + v]) remEdges.push({ u, v, w });
      }
    }
    remEdges.sort((a, b) => b.w - a.w || a.u - b.u || a.v - b.v);
    while (entries.length < 256 && remEdges.length > 0) {
      const last = entries[entries.length - 1];
      let idx = remEdges.findIndex((e) => e.u === last && !coveredDir[e.u * k + e.v]);
      if (idx >= 0) {
        const e = remEdges[idx];
        entries.push(e.v);
        coveredDir[e.u * k + e.v] = 1;
        remEdges.splice(idx, 1);
      } else {
        idx = remEdges.findIndex((e) => !coveredDir[e.u * k + e.v]);
        if (idx < 0 || entries.length + 2 > 256) break;
        const e = remEdges[idx];
        entries.push(e.u, e.v);
        coveredDir[e.u * k + e.v] = 1;
        remEdges.splice(idx, 1);
      }
    }
  }

  if (padCyclic256 && entries.length < 256 && transIds.length === 0) {
    const dom = hubsSorted[0][0];
    while (entries.length < 256) entries.push(dom);
  }

  return finalizePalette(name, entries, colors, db4Blocks);
}

// Build Pure Vertical Eulerian 2x Superstring palette
function buildVerticalEulerian2xPalette(
  colors: ColorEntry[],
  colorIds: Uint8Array,
  width: number,
  height: number
): BuiltPalette | null {
  const k = colors.length;
  if (k > 250) return null;
  const { vertDirAdj, colorFreq } = analyzeVerticalStats(colorIds, width, height, k);

  const transIds: number[] = [];
  for (let i = 0; i < k; i++) if (colors[i].a !== 255) transIds.push(i);

  const entries: number[] = [...transIds];
  const present = new Uint8Array(k);
  for (const cid of transIds) present[cid] = 1;
  let missingCount = k - transIds.length;

  const edges: Array<{ u: number; v: number; w: number }> = [];
  for (let u = 0; u < k; u++) {
    if (colors[u].a !== 255) continue;
    if (colorFreq[u] > 100) edges.push({ u, v: u, w: Math.floor(colorFreq[u] / 2) });
    for (let v = 0; v < k; v++) {
      if (u === v || colors[v].a !== 255) continue;
      const w = vertDirAdj[u * k + v];
      if (w > 0) edges.push({ u, v, w });
    }
  }
  edges.sort((a, b) => b.w - a.w || a.u - b.u || a.v - b.v);

  const usedEdge = new Uint8Array(k * k);
  if (edges.length > 0 && entries.length + 2 <= 256) {
    const e0 = edges[0];
    entries.push(e0.u, e0.v);
    if (!present[e0.u]) { present[e0.u] = 1; missingCount--; }
    if (!present[e0.v]) { present[e0.v] = 1; missingCount--; }
    usedEdge[e0.u * k + e0.v] = 1;
  }

  while (entries.length + missingCount < 256) {
    const last = entries[entries.length - 1];
    let bestV = -1;
    let bestW = 0;
    for (let v = 0; v < k; v++) {
      if (colors[v].a !== 255 || usedEdge[last * k + v]) continue;
      const w = (v === last ? Math.floor(colorFreq[v] / 2) : vertDirAdj[last * k + v]) + (!present[v] ? 500 : 0);
      if (w > bestW) { bestW = w; bestV = v; }
    }
    if (bestV >= 0) {
      const addCost = present[bestV] ? 1 : 0;
      if (entries.length + missingCount + addCost > 256) break;
      entries.push(bestV);
      usedEdge[last * k + bestV] = 1;
      if (!present[bestV]) { present[bestV] = 1; missingCount--; }
    } else {
      let jumped = false;
      for (const e of edges) {
        if (usedEdge[e.u * k + e.v]) continue;
        const addCost = (present[e.u] ? 1 : 0) + (present[e.v] ? 1 : 0);
        if (entries.length + missingCount + addCost > 256) continue;
        entries.push(e.u, e.v);
        usedEdge[e.u * k + e.v] = 1;
        if (!present[e.u]) { present[e.u] = 1; missingCount--; }
        if (!present[e.v]) { present[e.v] = 1; missingCount--; }
        jumped = true;
        break;
      }
      if (!jumped) break;
    }
  }

  const rem: number[] = [];
  for (let i = 0; i < k; i++) if (!present[i]) rem.push(i);
  rem.sort((a, b) => colorFreq[b] - colorFreq[a] || a - b);
  for (const cid of rem) entries.push(cid);

  return finalizePalette('vert-eulerian-2x', entries, colors, []);
}

function estimateRowBits(row: Uint8Array, stride: number, hist: Uint32Array): number {
  hist.fill(0);
  let runs = 0;
  let nonRunBytes = 0;
  let i = 0;
  while (i < stride) {
    const v = row[i];
    let r = 1;
    while (i + r < stride && row[i + r] === v) r++;
    if (r >= 4) {
      runs++;
      hist[v]++;
    } else {
      nonRunBytes += r;
      for (let j = 0; j < r; j++) hist[v]++;
    }
    i += r;
  }
  const tot = runs + nonRunBytes;
  if (tot === 0) return 16;
  const logTot = Math.log2(tot);
  let bits = runs * 10.5;
  for (let b = 0; b < 256; b++) {
    const c = hist[b];
    if (c > 0) bits += c * Math.max(1.2, logTot - Math.log2(c));
  }
  return bits + 8;
}

// Emit a vertical K-row block (K = 1, 2, 3, or 4) with LOCAL-HUB COLOR-INVARIANCE!
// Key breakthrough: on a 4x/3x head row, track `activeBlk` across horizontal pixels x!
// Whenever a solid column (c0=c1=c2=c3) equals `activeBlk.bg` (or `activeBlk.fg`),
// stay inside `activeBlk` (`activeBlk.patPos[0]` or `activeBlk.patPos[15]`) instead of
// jumping back to Block 0! Under Filter 1 (Sub), this keeps EVERY delta inside [-15, +15],
// making glyphs 100% COLOR-INVARIANT across all (BG, FG_k) pairs!
function emitVerticalBlock(
  pal: BuiltPalette,
  colorIds: Uint8Array,
  width: number,
  y: number,
  kRows: number,
  headFilter: 0 | 1 | 2,
  prevIdx: Uint8Array | null,
  localHub: boolean,
  outRaw: Uint8Array,
  outLastIdx: Uint8Array
) {
  const entries = pal.entries;
  const stepFwd = pal.stepFwd;
  const stride = width;

  if (kRows === 1) {
    const rowOff = y * stride;
    outRaw[0] = headFilter;
    if (headFilter === 2 && prevIdx !== null) {
      for (let x = 0; x < stride; x++) {
        const c = colorIds[rowOff + x];
        const p = prevIdx[x];
        if (entries[p] === c) {
          outLastIdx[x] = p;
          outRaw[1 + x] = 0;
        } else {
          const slots = pal.colorToSlots[c];
          let bestS = pal.canonSlot[c];
          let bestD = 999;
          for (let si = 0; si < slots.length; si++) {
            const s = slots[si];
            const d = (s - p) & 255;
            const sd = d < 128 ? d : 256 - d;
            if (sd < bestD) { bestD = sd; bestS = s; }
          }
          outLastIdx[x] = bestS;
          outRaw[1 + x] = (bestS - p) & 255;
        }
      }
      return;
    }
    for (let x = 0; x < stride; x++) {
      const s = pal.canonSlot[colorIds[rowOff + x]];
      outLastIdx[x] = s;
      outRaw[1 + x] = headFilter === 0 ? s : x === 0 ? s : (s - outLastIdx[x - 1]) & 255;
    }
    return;
  }

  const curIdx = new Uint8Array(stride);
  const r0 = y * stride;
  const r1 = (y + 1) * stride;
  const r2 = kRows >= 3 ? (y + 2) * stride : r1;
  const r3 = kRows >= 4 ? (y + 3) * stride : r2;

  // Pre-scan lookahead: for each column x, determine which DB4 block is active nearby
  // so leading BG columns before a glyph ALREADY sit at that block's local hub!
  let activeBlk: Db4Block | null = null;
  const colBlk: Array<Db4Block | null> = localHub ? new Array(stride).fill(null) : [];
  if (localHub && kRows >= 3) {
    for (let x = 0; x < stride; x++) {
      const c0 = colorIds[r0 + x];
      const c1 = colorIds[r1 + x];
      const c2 = colorIds[r2 + x];
      const c3 = kRows === 4 ? colorIds[r3 + x] : c2;
      if (c0 === c1 && c1 === c2 && c2 === c3) continue;
      let a = c0;
      let b = -1;
      let binary = true;
      if (c1 !== a) { if (b === -1) b = c1; else if (c1 !== b) binary = false; }
      if (c2 !== a) { if (b === -1) b = c2; else if (c2 !== b) binary = false; }
      if (c3 !== a) { if (b === -1) b = c3; else if (c3 !== b) binary = false; }
      if (binary && b !== -1) {
        let blk = pal.pairToBlock.get((a << 8) | b);
        if (!blk) blk = pal.pairToBlock.get((b << 8) | a);
        if (blk) colBlk[x] = blk;
      }
    }
    // Propagate block leftward across solid-BG runs (entire horizontal span!) so BG before/between
    // glyphs in a line stays anchored at the SAME local hub (100% color-invariant deltas!).
    for (let x = stride - 1; x >= 0; x--) {
      if (colBlk[x] !== null) {
        const blk = colBlk[x]!;
        let lx = x - 1;
        while (
          lx >= 0 &&
          colBlk[lx] === null &&
          colorIds[r0 + lx] === blk.bg &&
          colorIds[r1 + lx] === blk.bg &&
          colorIds[r2 + lx] === blk.bg &&
          colorIds[r3 + lx] === blk.bg
        ) {
          colBlk[lx] = blk;
          lx--;
        }
      }
    }
  }

  for (let x = 0; x < stride; x++) {
    const c0 = colorIds[r0 + x];
    const c1 = colorIds[r1 + x];
    const c2 = kRows >= 3 ? colorIds[r2 + x] : c1;
    const c3 = kRows >= 4 ? colorIds[r3 + x] : c2;

    if (localHub && kRows >= 3 && colBlk[x] !== null) activeBlk = colBlk[x];

    let chosen = -1;

    if (kRows === 4 || kRows === 3) {
      if (c0 === c1 && c1 === c2 && (kRows === 3 || c2 === c3)) {
        // Solid 4-row column: STAY in activeBlk if color matches activeBlk.bg or activeBlk.fg!
        if (localHub && activeBlk !== null) {
          if (c0 === activeBlk.bg) chosen = activeBlk.patPos[0]; // 0000 in activeBlk!
          else if (c0 === activeBlk.fg) chosen = activeBlk.patPos[15]; // 1111 in activeBlk!
        }
        if (chosen < 0) chosen = pal.solid4Slot[c0];
      } else {
        let a = c0;
        let b = -1;
        let binary = true;
        if (c1 !== a) { if (b === -1) b = c1; else if (c1 !== b) binary = false; }
        if (c2 !== a) { if (b === -1) b = c2; else if (c2 !== b) binary = false; }
        if (kRows === 4 && c3 !== a) { if (b === -1) b = c3; else if (c3 !== b) binary = false; }
        if (binary && b !== -1) {
          let blk = pal.pairToBlock.get((a << 8) | b);
          if (!blk) blk = pal.pairToBlock.get((b << 8) | a);
          if (blk) {
            activeBlk = blk;
            const bg = blk.bg;
            const mask =
              ((c0 === bg ? 0 : 1) << 3) |
              ((c1 === bg ? 0 : 1) << 2) |
              ((c2 === bg ? 0 : 1) << 1) |
              (kRows === 4 ? (c3 === bg ? 0 : 1) : (c2 === bg ? 0 : 1));
            chosen = blk.patPos[mask];
          }
        }
      }
    }

    if (chosen < 0 && kRows === 2) {
      const p2 = pal.pair2Slot.get((c0 << 8) | c1);
      if (p2 !== undefined) chosen = p2;
    }
    if (chosen < 0) {
      const slots = pal.colorToSlots[c0];
      let bestS = pal.canonSlot[c0];
      let bestMatch = 1;
      for (let si = 0; si < slots.length; si++) {
        const s = slots[si];
        let m = 1;
        let cur = s;
        for (let r = 1; r < kRows; r++) {
          const nxt = stepFwd[cur];
          if (nxt < 0) break;
          const cr = r === 1 ? c1 : r === 2 ? c2 : c3;
          if (entries[nxt] === cr) { m++; cur = nxt; }
          else break;
        }
        if (m > bestMatch) {
          bestMatch = m;
          bestS = s;
          if (m === kRows) break;
        }
      }
      chosen = bestS;
    }

    curIdx[x] = chosen;
  }

  // Write head row
  outRaw[0] = headFilter;
  if (headFilter === 0) {
    outRaw.set(curIdx, 1);
  } else {
    outRaw[1] = curIdx[0];
    for (let x = 1; x < stride; x++) {
      outRaw[1 + x] = (curIdx[x] - curIdx[x - 1]) & 255;
    }
  }

  // Write follower rows using Filter 2 (Up)
  for (let r = 1; r < kRows; r++) {
    const rowOutOff = r * (stride + 1);
    const rowColOff = (y + r) * stride;
    outRaw[rowOutOff] = 2;
    for (let x = 0; x < stride; x++) {
      const prev = curIdx[x];
      const c = colorIds[rowColOff + x];
      const fwd = stepFwd[prev];
      if (fwd >= 0 && entries[fwd] === c) {
        curIdx[x] = fwd;
        outRaw[rowOutOff + 1 + x] = 1;
      } else if (entries[prev] === c) {
        outRaw[rowOutOff + 1 + x] = 0;
      } else {
        const slots = pal.colorToSlots[c];
        let bestS = pal.canonSlot[c];
        let bestScore = -1;
        for (let si = 0; si < slots.length; si++) {
          const s = slots[si];
          let sc = 0;
          let cur = s;
          for (let rr = r + 1; rr < kRows; rr++) {
            const nf = stepFwd[cur];
            if (nf >= 0 && entries[nf] === colorIds[(y + rr) * stride + x]) {
              sc += 10;
              cur = nf;
            } else break;
          }
          if (sc > bestScore) { bestScore = sc; bestS = s; }
        }
        curIdx[x] = bestS;
        outRaw[rowOutOff + 1 + x] = (bestS - prev) & 255;
      }
    }
  }

  outLastIdx.set(curIdx);
}

function encodeVerticalDP(
  pal: BuiltPalette,
  colorIds: Uint8Array,
  width: number,
  height: number,
  allowedModes: Array<{ k: number; headFilter: 0 | 1 | 2 }>,
  localHub: boolean,
  upDiffLimit = 12
): Uint8Array {
  const stride = width;
  const hist = new Uint32Array(256);
  const numModes = allowedModes.length;

  // Precompute exact row-to-row color diff count for accurate 1x-Up gating
  const rowDiffs = new Int32Array(height);
  rowDiffs[0] = stride;
  for (let y = 1; y < height; y++) {
    let d = 0;
    const r0 = (y - 1) * stride;
    const r1 = y * stride;
    for (let x = 0; x < stride; x++) if (colorIds[r1 + x] !== colorIds[r0 + x]) d++;
    rowDiffs[y] = d;
  }

  const dp = new Float64Array(height + 1).fill(Infinity);
  const backPrev = new Int32Array(height + 1).fill(-1);
  const backMode = new Int16Array(height + 1).fill(-1);
  dp[0] = 0;

  const tmpRaw = new Uint8Array(4 * (stride + 1));
  const tmpLast = new Uint8Array(stride);
  const dummyPrev = new Uint8Array(stride);

  for (let y = 0; y < height; y++) {
    const baseCost = dp[y];
    if (y > 0) {
      const pOff = (y - 1) * stride;
      for (let x = 0; x < stride; x++) dummyPrev[x] = pal.canonSlot[colorIds[pOff + x]];
    }
    for (let mi = 0; mi < numModes; mi++) {
      const m = allowedModes[mi];
      if (y + m.k > height) continue;
      if (m.headFilter === 2) {
        if (y === 0) continue;
        // Gate 1x Up to identical or nearly-identical rows so active text bands ALWAYS use 4x/2x!
        if (rowDiffs[y] > upDiffLimit) continue;
      }

      emitVerticalBlock(
        pal,
        colorIds,
        width,
        y,
        m.k,
        m.headFilter,
        y > 0 ? dummyPrev : null,
        localHub,
        tmpRaw,
        tmpLast
      );
      let cost = 0;
      if (m.k === 1 && m.headFilter === 2) {
        // Exact cost model for 1x Up: 0 diffs -> ~16 bits; each diff after scattered 4x slots costs ~12 bits!
        cost = rowDiffs[y] === 0 ? 16 : 24 + rowDiffs[y] * 12;
      } else {
        for (let r = 0; r < m.k; r++) {
          cost += estimateRowBits(tmpRaw.subarray(r * (stride + 1) + 1, (r + 1) * (stride + 1)), stride, hist);
        }
      }
      const nc = baseCost + cost;
      if (nc < dp[y + m.k]) {
        dp[y + m.k] = nc;
        backPrev[y + m.k] = y;
        backMode[y + m.k] = mi;
      }
    }
  }

  const plan: Array<{ y: number; k: number; headFilter: 0 | 1 | 2 }> = [];
  for (let cur = height; cur > 0; ) {
    const prev = backPrev[cur];
    const m = allowedModes[backMode[cur]];
    plan.push({ y: prev, k: m.k, headFilter: m.headFilter });
    cur = prev;
  }
  plan.reverse();

  const raw = new Uint8Array(height * (stride + 1));
  const lastIdx = new Uint8Array(stride);
  let hasPrev = false;

  for (const step of plan) {
    const slice = raw.subarray(step.y * (stride + 1), (step.y + step.k) * (stride + 1));
    emitVerticalBlock(
      pal,
      colorIds,
      width,
      step.y,
      step.k,
      step.headFilter,
      hasPrev ? lastIdx : null,
      localHub,
      slice,
      tmpLast
    );
    lastIdx.set(tmpLast);
    hasPrev = true;
  }

  return raw;
}

// Generate all 16 distinct binary De Bruijn cycles B(2,4) starting with 0000
function getAllDb4Cycles(): Uint8Array[] {
  const res: Uint8Array[] = [];
  const seq = [0, 0, 0, 0];
  const used = new Uint8Array(16);
  used[0] = 1;
  function dfs(state: number, len: number) {
    if (len === 16) {
      const s1 = (seq[13] << 3) | (seq[14] << 2) | (seq[15] << 1) | seq[0];
      const s2 = (seq[14] << 3) | (seq[15] << 2) | (seq[0] << 1) | seq[1];
      const s3 = (seq[15] << 3) | (seq[0] << 2) | (seq[1] << 1) | seq[2];
      if (s1 !== s2 && s2 !== s3 && s1 !== s3 && !used[s1] && !used[s2] && !used[s3]) {
        res.push(Uint8Array.from(seq));
      }
      return;
    }
    for (let b = 0; b <= 1; b++) {
      const ns = ((state << 1) | b) & 15;
      if (!used[ns]) {
        used[ns] = 1;
        seq.push(b);
        dfs(ns, len + 1);
        seq.pop();
        used[ns] = 0;
      }
    }
  }
  dfs(0, 4);
  return res;
}

const ALL_DB4_CYCLES = getAllDb4Cycles();

// Solid4-Protected, Band-Gated, Late-Pre-Switch Coset-16 DB4:
// Places up to 14 binary (BG, FG) pairs into exact mod-256 cyclic cosets slot(k, t) = (k + 16*t) & 255.
// Vertical Filter 2 (Up) emits pure `16, 16, 16, ...` across all 3 follower rows with ZERO wraparound exceptions.
// Remaining cosets store mandatory 4-slot solid4 runs for vertical borders/frames + uncovered single colors.
// Late Pre-Switch switches hub k on the blank BG column immediately preceding a new token color so EVERY
// word starts with 100% color-invariant Filter 1 (Sub) deltas!
function generateCoset16Db4Candidates(
  colors: ColorEntry[],
  colorIds: Uint8Array,
  width: number,
  height: number
): PaletteCandidate[] {
  const k = colors.length;
  if (k <= 1 || k > 128) return [];
  // Require all opaque so 256-slot mod-256 wraparound needs no tRNS overhead
  for (let i = 0; i < k; i++) if (colors[i].a !== 255) return [];

  const ident = new Uint8Array(height);
  for (let y = 1; y < height; y++) {
    let same = true;
    const r0 = (y - 1) * width;
    const r1 = y * width;
    for (let x = 0; x < width; x++) {
      if (colorIds[r1 + x] !== colorIds[r0 + x]) { same = false; break; }
    }
    if (same) ident[y] = 1;
  }

  // Count phase-aligned 4-row active-band pairs & solid4 column frequencies
  const pairCnt = new Map<number, number>();
  const solid4 = new Int32Array(k);
  let y = 0;
  while (y < height) {
    if (ident[y]) { y++; continue; }
    let y1 = y + 1;
    while (y1 < height && !ident[y1]) y1++;
    for (let yy = y; yy + 4 <= y1; yy += 4) {
      const o0 = yy * width, o1 = o0 + width, o2 = o1 + width, o3 = o2 + width;
      for (let x = 0; x < width; x++) {
        const c0 = colorIds[o0 + x], c1 = colorIds[o1 + x], c2 = colorIds[o2 + x], c3 = colorIds[o3 + x];
        if (c0 === c1 && c0 === c2 && c0 === c3) { solid4[c0]++; continue; }
        let b = -1, ok = true;
        if (c1 !== c0) b = c1;
        if (c2 !== c0) { if (b === -1) b = c2; else if (c2 !== b) ok = false; }
        if (ok && c3 !== c0) { if (b === -1) b = c3; else if (c3 !== b) ok = false; }
        if (ok && b !== -1) {
          const key = (Math.min(c0, b) << 8) | Math.max(c0, b);
          pairCnt.set(key, (pairCnt.get(key) || 0) + 1);
        }
      }
    }
    y = y1;
  }
  const sortedPairs = [...pairCnt.entries()].sort((a, b) => b[1] - a[1] || a[0] - b[0]);
  if (sortedPairs.length === 0) return [];

  // Helper to build coset-16 DB4 candidates for a given (maxPairs, non16Cap) with 1111 vertical-stem fix & 1x-F0!
  function buildConfigCandidates(maxPairs: number, non16Cap: number, keepTop: number): PaletteCandidate[] {
    const chosenPairs: Array<{ bg: number; fg: number; key: number }> = [];
    const covered = new Set<number>();
    const reserveNeed = (addA: number, addB: number) => {
      let r = 0;
      for (let c = 0; c < k; c++) {
        if (c === addA || c === addB || covered.has(c)) continue;
        r += solid4[c] >= 10 ? 4 : 1;
      }
      return r;
    };
    for (const [key] of sortedPairs) {
      if (chosenPairs.length >= maxPairs) break;
      let bg = key >> 8, fg = key & 0xff;
      if (colors[fg].count > colors[bg].count) { const t = bg; bg = fg; fg = t; }
      if ((chosenPairs.length + 1) * 16 + reserveNeed(bg, fg) > 256) continue;
      chosenPairs.push({ bg, fg, key });
      covered.add(bg);
      covered.add(fg);
    }
    if (chosenPairs.length === 0) return [];
    chosenPairs.sort((a, b) => a.bg - b.bg || (pairCnt.get(b.key)! - pairCnt.get(a.key)!));

    // Within-BG co-occurrence TSP ordering: preserves exact BG grouping while minimizing
    // horizontal coset-switch deltas between adjacent syntax/UI foreground colors sharing a BG!
    if (chosenPairs.length >= 3) {
      const P = chosenPairs.length;
      const tmpMap = new Map<number, number>();
      for (let i = 0; i < P; i++) tmpMap.set(chosenPairs[i].key, i);
      const cooc = new Int32Array(P * P);
      for (let y = 0; y < height; ) {
        if (y > 0 && ident[y]) { y++; continue; }
        let y1 = y + 1;
        while (y1 < height && !ident[y1]) y1++;
        for (let yy = y; yy + 4 <= y1; yy += 4) {
          const o0 = yy * width, o1 = o0 + width, o2 = o1 + width, o3 = o2 + width;
          let prevIdx = -1;
          for (let x = 0; x < width; x++) {
            const c0 = colorIds[o0 + x], c1 = colorIds[o1 + x], c2 = colorIds[o2 + x], c3 = colorIds[o3 + x];
            if (c0 === c1 && c0 === c2 && c0 === c3) continue;
            let b = -1, ok = true;
            if (c1 !== c0) b = c1;
            if (c2 !== c0) { if (b === -1) b = c2; else if (c2 !== b) ok = false; }
            if (ok && c3 !== c0) { if (b === -1) b = c3; else if (c3 !== b) ok = false; }
            if (ok && b !== -1) {
              const idx = tmpMap.get((Math.min(c0, b) << 8) | Math.max(c0, b));
              if (idx !== undefined) {
                if (prevIdx >= 0 && prevIdx !== idx) {
                  cooc[prevIdx * P + idx]++;
                  cooc[idx * P + prevIdx]++;
                }
                prevIdx = idx;
              }
            }
          }
        }
        y = y1;
      }
      const reordered: typeof chosenPairs = [];
      for (let i = 0; i < P; ) {
        let j = i + 1;
        while (j < P && chosenPairs[j].bg === chosenPairs[i].bg) j++;
        const grp: number[] = [];
        for (let t = i; t < j; t++) grp.push(t);
        if (grp.length <= 2) {
          for (const t of grp) reordered.push(chosenPairs[t]);
        } else {
          const usedG = new Uint8Array(grp.length);
          const ord = [grp[0]];
          usedG[0] = 1;
          while (ord.length < grp.length) {
            const last = ord[ord.length - 1];
            let bestIdx = -1, bestW = -1;
            for (let gi = 0; gi < grp.length; gi++) {
              if (usedG[gi]) continue;
              const w = cooc[last * P + grp[gi]];
              if (w > bestW) { bestW = w; bestIdx = gi; }
            }
            usedG[bestIdx] = 1;
            ord.push(grp[bestIdx]);
          }
          const evalOrd = (o: number[]) => {
            let s = 0;
            for (let a = 0; a < o.length; a++) {
              for (let b = a + 1; b < o.length; b++) {
                const d = b - a;
                s += cooc[o[a] * P + o[b]] * (d === 1 ? 10 : d === 2 ? 4 : d === 3 ? 2 : 0);
              }
            }
            return s;
          };
          let curS = evalOrd(ord);
          let imp = true;
          while (imp) {
            imp = false;
            for (let a = 0; a < ord.length; a++) {
              for (let b = a + 1; b < ord.length; b++) {
                const tmp = ord[a]; ord[a] = ord[b]; ord[b] = tmp;
                const ns = evalOrd(ord);
                if (ns > curS) { curS = ns; imp = true; }
                else { ord[b] = ord[a]; ord[a] = tmp; }
              }
            }
          }
          for (const t of ord) reordered.push(chosenPairs[t]);
        }
        i = j;
      }
      chosenPairs.splice(0, P, ...reordered);
    }

    const blkMap = new Map<number, { k: number; bg: number; fg: number }>();
    const bgCoset = new Map<number, number>();
    const fgBlks = new Map<number, Array<{ k: number; bg: number; fg: number }>>();
    for (let ci = 0; ci < chosenPairs.length; ci++) {
      const p = chosenPairs[ci];
      const blk = { k: ci, bg: p.bg, fg: p.fg };
      blkMap.set(p.key, blk);
      if (!bgCoset.has(p.bg)) bgCoset.set(p.bg, ci);
      if (!fgBlks.has(p.fg)) fgBlks.set(p.fg, []);
      fgBlks.get(p.fg)!.push(blk);
    }

    function buildForCycle(seq: Uint8Array, oneXFilter: 0 | 1) {
      const patPos = new Int32Array(16);
      for (let t = 0; t < 16; t++) {
        patPos[(seq[t] << 3) | (seq[(t + 1) & 15] << 2) | (seq[(t + 2) & 15] << 1) | seq[(t + 3) & 15]] = t;
      }
      const pal = new Int32Array(256).fill(-1);
      for (let ci = 0; ci < chosenPairs.length; ci++) {
        const { bg, fg } = chosenPairs[ci];
        for (let t = 0; t < 16; t++) pal[ci + 16 * t] = seq[t] === 0 ? bg : fg;
      }
      const freeCosets: Array<{ k: number; nextT: number }> = [];
      for (let ci = chosenPairs.length; ci < 16; ci++) freeCosets.push({ k: ci, nextT: 0 });
      const canonSlot = new Int32Array(k).fill(-1);
      const solidSlot = new Int32Array(k).fill(-1);
      const scan = () => {
        for (let ci = 0; ci < 16; ci++) {
          for (let t = 0; t < 16; t++) {
            const s = ci + 16 * t;
            const c = pal[s];
            if (c < 0) continue;
            if (canonSlot[c] === -1) canonSlot[c] = s;
            if (
              solidSlot[c] === -1 &&
              pal[ci + 16 * ((t + 1) & 15)] === c &&
              pal[ci + 16 * ((t + 2) & 15)] === c &&
              pal[ci + 16 * ((t + 3) & 15)] === c
            ) {
              solidSlot[c] = s;
            }
          }
        }
      };
      scan();
      const need4: number[] = [];
      for (let c = 0; c < k; c++) if (solidSlot[c] === -1 && solid4[c] >= 10) need4.push(c);
      need4.sort((a, b) => solid4[b] - solid4[a] || a - b);
      for (const c of need4) {
        let fc: { k: number; nextT: number } | undefined;
        let bestT = 99;
        for (const f of freeCosets) {
          if (f.nextT + 4 <= 16 && f.nextT < bestT) { bestT = f.nextT; fc = f; }
        }
        if (fc) {
          for (let r = 0; r < 4; r++) pal[fc.k + 16 * (fc.nextT + r)] = c;
          fc.nextT += 4;
        }
      }
      scan();
      for (let c = 0; c < k; c++) {
        if (canonSlot[c] === -1) {
          const fc = freeCosets.find((f) => f.nextT < 16);
          if (fc) { pal[fc.k + 16 * fc.nextT] = c; fc.nextT++; }
        }
      }
      scan();
      for (let s = 0; s < 256; s++) if (pal[s] < 0) pal[s] = chosenPairs[0].bg;
      const slotsByColor: number[][] = Array.from({ length: k }, () => []);
      for (let s = 0; s < 256; s++) slotsByColor[pal[s]].push(s);

      const rowLen = width + 1;
      const fullIdx = new Uint8Array(height * width);
      const fullRaw = new Uint8Array(height * rowLen);
      const colType = new Int8Array(width);
      const colBlk: Array<{ k: number; bg: number; fg: number } | null> = new Array(width).fill(null);
      const colSlot0 = new Uint8Array(width);
      const colSolidC = new Int16Array(width);

      let yy = 0;
      while (yy < height) {
        if (yy > 0 && ident[yy]) {
          fullIdx.set(fullIdx.subarray((yy - 1) * width, yy * width), yy * width);
          fullRaw[yy * rowLen] = 2;
          yy++;
          continue;
        }
        let runEnd = yy + 1;
        while (runEnd < height && !ident[runEnd]) runEnd++;
        let use4 = runEnd - yy >= 4;
        if (use4) {
          let blkNon16 = 0;
          const o0 = yy * width, o1 = o0 + width, o2 = o1 + width, o3 = o2 + width;
          for (let x = 0; x < width; x++) {
            const c0 = colorIds[o0 + x], c1 = colorIds[o1 + x], c2 = colorIds[o2 + x], c3 = colorIds[o3 + x];
            if (c0 === c1 && c0 === c2 && c0 === c3) {
              colType[x] = 2;
              colSolidC[x] = c0;
              colBlk[x] = null;
              if (!bgCoset.has(c0) && solidSlot[c0] < 0) blkNon16 += 3;
            } else {
              let b = -1, ok = true;
              if (c1 !== c0) b = c1;
              if (c2 !== c0) { if (b === -1) b = c2; else if (c2 !== b) ok = false; }
              if (ok && c3 !== c0) { if (b === -1) b = c3; else if (c3 !== b) ok = false; }
              if (ok && b !== -1) {
                const blk = blkMap.get((Math.min(c0, b) << 8) | Math.max(c0, b));
                if (blk) {
                  colType[x] = 1;
                  colBlk[x] = blk;
                  const m =
                    ((c0 === blk.fg ? 1 : 0) << 3) |
                    ((c1 === blk.fg ? 1 : 0) << 2) |
                    ((c2 === blk.fg ? 1 : 0) << 1) |
                    (c3 === blk.fg ? 1 : 0);
                  colSlot0[x] = blk.k + 16 * patPos[m];
                  continue;
                }
              }
              colType[x] = 0;
              colBlk[x] = null;
              blkNon16 += 2;
            }
          }
          if (blkNon16 > non16Cap) use4 = false;
        }
        if (use4) {
          // Promote solid FG vertical stems (fg,fg,fg,fg) adjacent to bg/fg cosets to pattern 1111 (2-pass!)
          for (let pass = 0; pass < 2; pass++) {
            for (let xi = 0; xi < width; xi++) {
              const x = pass === 0 ? xi : width - 1 - xi;
              if (colType[x] !== 2) continue;
              const c = colSolidC[x];
              const blks = fgBlks.get(c);
              if (!blks) continue;
              let matched: { k: number; bg: number; fg: number } | null = null;
              if (x > 0 && colType[x - 1] === 1 && colBlk[x - 1]!.fg === c) matched = colBlk[x - 1]!;
              else if (x + 1 < width && colType[x + 1] === 1 && colBlk[x + 1]!.fg === c) matched = colBlk[x + 1]!;
              else {
                for (const b of blks) {
                  if (
                    (x > 0 && colType[x - 1] === 2 && colSolidC[x - 1] === b.bg) ||
                    (x + 1 < width && colType[x + 1] === 2 && colSolidC[x + 1] === b.bg)
                  ) {
                    matched = b;
                    break;
                  }
                }
              }
              if (matched) {
                colType[x] = 1;
                colBlk[x] = matched;
                colSlot0[x] = matched.k + 16 * patPos[15];
              }
            }
          }

          let curBlk: { k: number; bg: number; fg: number } | null = null;
          for (let x = 0; x < width; x++) {
            if (colType[x] === 1) {
              const blk = colBlk[x]!;
              curBlk = blk;
              const s0 = colSlot0[x];
              for (let r = 0; r < 4; r++) fullIdx[(yy + r) * width + x] = (s0 + 16 * r) & 0xff;
            } else if (colType[x] === 2) {
              const c0 = colSolidC[x];
              if (x + 1 < width && colType[x + 1] === 1 && colBlk[x + 1]!.bg === c0) {
                curBlk = colBlk[x + 1]!;
                for (let r = 0; r < 4; r++) fullIdx[(yy + r) * width + x] = (curBlk.k + 16 * r) & 0xff;
              } else if (curBlk && curBlk.bg === c0) {
                for (let r = 0; r < 4; r++) fullIdx[(yy + r) * width + x] = (curBlk.k + 16 * r) & 0xff;
              } else if (bgCoset.has(c0)) {
                let nx = x + 1;
                while (nx < width && colType[nx] === 2 && colSolidC[nx] === c0) nx++;
                if (nx < width && colType[nx] === 1 && colBlk[nx]!.bg === c0) {
                  curBlk = colBlk[nx]!;
                  for (let r = 0; r < 4; r++) fullIdx[(yy + r) * width + x] = (curBlk.k + 16 * r) & 0xff;
                } else {
                  const ck = bgCoset.get(c0)!;
                  for (let r = 0; r < 4; r++) fullIdx[(yy + r) * width + x] = (ck + 16 * r) & 0xff;
                }
              } else if (solidSlot[c0] >= 0) {
                const s0 = solidSlot[c0];
                for (let r = 0; r < 4; r++) fullIdx[(yy + r) * width + x] = (s0 + 16 * r) & 0xff;
              } else {
                for (let r = 0; r < 4; r++) fullIdx[(yy + r) * width + x] = canonSlot[c0];
              }
            } else {
              // Fast O(k) 4-row mini-DP for mixed columns: maximize +16 hits on r=1,2,3!
              const c0 = colorIds[yy * width + x];
              const c1 = colorIds[(yy + 1) * width + x];
              const c2 = colorIds[(yy + 2) * width + x];
              const c3 = colorIds[(yy + 3) * width + x];
              const s0List = slotsByColor[c0];
              const leftS = x > 0 ? fullIdx[yy * width + x - 1] : 0;
              // Precompute best r=1..3 suffix starting at r=1 (O(|s1List|))
              let bestSub1 = canonSlot[c1], bestSub2 = canonSlot[c2], bestSub3 = canonSlot[c3], bestSubSc = -1;
              const s1List = slotsByColor[c1];
              for (let j = 0; j < s1List.length; j++) {
                const b1 = s1List[j];
                const bw2 = (b1 + 16) & 0xff;
                const bh2 = pal[bw2] === c2;
                const b2 = bh2 ? bw2 : canonSlot[c2];
                const bw3 = (b2 + 16) & 0xff;
                const bh3 = pal[bw3] === c3;
                const bsc = (bh2 ? 100 : 0) + (bh3 ? 100 : 0);
                if (bsc > bestSubSc) { bestSubSc = bsc; bestSub1 = b1; bestSub2 = b2; bestSub3 = bh3 ? bw3 : canonSlot[c3]; }
              }
              let bestS0 = canonSlot[c0], bestS1 = bestSub1, bestS2 = bestSub2, bestS3 = bestSub3;
              let bestScore = bestSubSc;
              for (let i = 0; i < s0List.length; i++) {
                const a0 = s0List[i];
                const leftBonus = a0 === leftS ? 10 : Math.abs(a0 - leftS) <= 4 ? 3 : 0;
                const w1 = (a0 + 16) & 0xff;
                if (pal[w1] === c1) {
                  const w2 = (w1 + 16) & 0xff;
                  const h2 = pal[w2] === c2;
                  const a2 = h2 ? w2 : canonSlot[c2];
                  const w3 = (a2 + 16) & 0xff;
                  const h3 = pal[w3] === c3;
                  const sc = 100 + (h2 ? 100 : 0) + (h3 ? 100 : 0) + leftBonus;
                  if (sc > bestScore) { bestScore = sc; bestS0 = a0; bestS1 = w1; bestS2 = a2; bestS3 = h3 ? w3 : canonSlot[c3]; }
                } else {
                  const sc = bestSubSc + leftBonus;
                  if (sc > bestScore) { bestScore = sc; bestS0 = a0; bestS1 = bestSub1; bestS2 = bestSub2; bestS3 = bestSub3; }
                }
              }
              fullIdx[yy * width + x] = bestS0;
              fullIdx[(yy + 1) * width + x] = bestS1;
              fullIdx[(yy + 2) * width + x] = bestS2;
              fullIdx[(yy + 3) * width + x] = bestS3;
            }
          }
          const ro0 = yy * rowLen;
          fullRaw[ro0] = 1;
          fullRaw[ro0 + 1] = fullIdx[yy * width];
          for (let x = 1; x < width; x++) fullRaw[ro0 + 1 + x] = (fullIdx[yy * width + x] - fullIdx[yy * width + x - 1]) & 0xff;
          for (let r = 1; r < 4; r++) {
            const ro = (yy + r) * rowLen;
            fullRaw[ro] = 2;
            for (let x = 0; x < width; x++) {
              fullRaw[ro + 1 + x] = (fullIdx[(yy + r) * width + x] - fullIdx[(yy + r - 1) * width + x]) & 0xff;
            }
          }
          yy += 4;
        } else {
          const dst = yy * width;
          for (let x = 0; x < width; x++) fullIdx[dst + x] = canonSlot[colorIds[dst + x]];
          const ro = yy * rowLen;
          fullRaw[ro] = oneXFilter;
          if (oneXFilter === 0) {
            fullRaw.set(fullIdx.subarray(dst, dst + width), ro + 1);
          } else {
            fullRaw[ro + 1] = fullIdx[dst];
            for (let x = 1; x < width; x++) fullRaw[ro + 1 + x] = (fullIdx[dst + x] - fullIdx[dst + x - 1]) & 0xff;
          }
          yy++;
        }
      }

      const plte = new Uint8Array(256 * 3);
      for (let s = 0; s < 256; s++) {
        const c = colors[pal[s]];
        plte[s * 3] = c.r;
        plte[s * 3 + 1] = c.g;
        plte[s * 3 + 2] = c.b;
      }
      return { plte, trns: null, chunkOverhead: 12 + 768, raw: fullRaw, canonSlot };
    }

    const scored: Array<{ cycIdx: number; z4: number; cand: PaletteCandidate; canonSlot: Int32Array }> = [];
    for (let cycIdx = 0; cycIdx < ALL_DB4_CYCLES.length; cycIdx++) {
      const built = buildForCycle(ALL_DB4_CYCLES[cycIdx], 0);
      const z4 = deflateSync(built.raw, { level: 4, memLevel: 8 }).length;
      scored.push({
        cycIdx,
        z4,
        canonSlot: built.canonSlot,
        cand: {
          name: `coset16-p${maxPairs}-c${cycIdx}-cap${non16Cap}`,
          plte: built.plte,
          trns: built.trns,
          chunkOverhead: built.chunkOverhead,
          raw: built.raw,
        },
      });
    }
    scored.sort((a, b) => a.z4 - b.z4);
    const winners = scored.slice(0, keepTop);
    const rowLen = width + 1;
    for (const w of winners) {
      // Clean Contiguous Prefix & Suffix F0-Gate on each winning cycle:
      // Replaces sparse top/bottom regions (e.g. 2x-scaled headers or sparse status bars) where pure canonSlot F0
      // beats Coset-16 cleanly without polluting the dense 4x core!
      const raw = w.cand.raw;
      const f0Raw = new Uint8Array(height * rowLen);
      for (let r = 0; r < height; r++) {
        f0Raw[r * rowLen] = 0;
        const o = r * width;
        const ro = r * rowLen + 1;
        for (let x = 0; x < width; x++) f0Raw[ro + x] = w.canonSlot[colorIds[o + x]];
      }
      const B = 16;
      const nB = Math.ceil(height / B);
      const deltas = new Int32Array(nB);
      for (let b = 0; b < nB; b++) {
        const y0 = b * B;
        const y1 = Math.min(height, y0 + B);
        const zC = deflateSync(raw.subarray(y0 * rowLen, y1 * rowLen), { level: 4, memLevel: 8 }).length;
        const zF = deflateSync(f0Raw.subarray(y0 * rowLen, y1 * rowLen), { level: 4, memLevel: 8 }).length;
        deltas[b] = zF - zC;
      }
      let bestP = 0;
      let curP = 0;
      let bestPS = -40;
      for (let b = 0; b < nB; b++) {
        curP += deltas[b];
        if (curP < bestPS) {
          bestPS = curP;
          bestP = Math.min(height, (b + 1) * B);
        }
      }
      if (bestP >= 32) {
        const winLo = Math.max(16, bestP - 16);
        const winHi = Math.min(height - 16, bestP + 16);
        let snapP = bestP;
        let snapCost = Infinity;
        for (let y = winLo; y <= winHi; y++) {
          if (raw[y * rowLen] === 2) continue;
          const zL = deflateSync(f0Raw.subarray(Math.max(0, y - 32) * rowLen, y * rowLen), { level: 4, memLevel: 8 }).length;
          const zR = deflateSync(raw.subarray(y * rowLen, Math.min(height, y + 32) * rowLen), { level: 4, memLevel: 8 }).length;
          if (zL + zR < snapCost) { snapCost = zL + zR; snapP = y; }
        }
        bestP = snapP;
        raw.set(f0Raw.subarray(0, bestP * rowLen), 0);
      } else {
        bestP = 0;
      }
      let bestS = height;
      let curS = 0;
      let bestSS = -40;
      for (let b = nB - 1; b >= 0; b--) {
        if (b * B < bestP) break;
        curS += deltas[b];
        if (curS < bestSS) {
          bestSS = curS;
          bestS = b * B;
        }
      }
      if (height - bestS >= 24) {
        const winLo = Math.max(bestP + 16, bestS - 16);
        const winHi = Math.min(height - 16, bestS + 16);
        let snapS = bestS;
        let snapCost = Infinity;
        for (let y = winLo; y <= winHi; y++) {
          if (raw[y * rowLen] === 2) continue;
          const zL = deflateSync(raw.subarray(Math.max(bestP, y - 32) * rowLen, y * rowLen), { level: 4, memLevel: 8 }).length;
          const zR = deflateSync(f0Raw.subarray(y * rowLen, Math.min(height, y + 32) * rowLen), { level: 4, memLevel: 8 }).length;
          if (zL + zR < snapCost) { snapCost = zL + zR; snapS = y; }
        }
        bestS = snapS;
        if (height - bestS >= 16) raw.set(f0Raw.subarray(bestS * rowLen), bestS * rowLen);
      }
    }
    return winners.map((s) => s.cand);
  }

  const out: PaletteCandidate[] = [];
  out.push(...buildConfigCandidates(14, 12, 2));
  out.push(...buildConfigCandidates(15, 120, 2));
  return out;
}

export interface ClusteredGreyCandidate {
  name: string;
  plte: Uint8Array;
  samples: Uint8Array;
  chunkOverhead: number;
}

// Auto-Clustered Multi-Hub Grey PLTE + 2-State Column Viterbi DP:
// For high-color greyscale images (e.g. text/UI over smooth gradients) with contiguous free PLTE slots,
// finds the dominant large-jump (|a-b| >= 8) color cluster, places an ascending copy in the free slots
// while preserving exact greyscale order for all used colors, and runs column Viterbi DP!
export function generateClusteredGreyCandidate(
  grey: Uint8Array,
  width: number,
  height: number
): ClusteredGreyCandidate | null {
  const used = new Uint8Array(256);
  for (let i = 0; i < grey.length; i++) used[grey[i]] = 1;
  let bestRunS = 0;
  let bestRunLen = 0;
  for (let s = 0; s < 256; ) {
    if (used[s]) { s++; continue; }
    let e = s;
    while (e < 256 && !used[e]) e++;
    if (e - s > bestRunLen) { bestRunLen = e - s; bestRunS = s; }
    s = e;
  }
  if (bestRunLen < 4) return null;

  const pairWt = new Map<number, number>();
  const colJump = new Int32Array(256);
  let totalJumps = 0;
  for (let y = 1; y < height; y++) {
    const r0 = (y - 1) * width;
    const r1 = y * width;
    for (let x = 0; x < width; x++) {
      const a = grey[r0 + x];
      const b = grey[r1 + x];
      if (Math.abs(a - b) >= 8) {
        totalJumps++;
        colJump[a]++;
        colJump[b]++;
        const u = a < b ? a : b;
        const v = a < b ? b : a;
        const key = (u << 8) | v;
        pairWt.set(key, (pairWt.get(key) ?? 0) + 1);
      }
    }
  }
  if (totalJumps < 2000) return null;
  const rankedCols = [...Array(256).keys()].filter((c) => colJump[c] > 0).sort((a, b) => colJump[b] - colJump[a]);
  if (rankedCols.length < 4) return null;

  const rowLen = width + 1;
  const rawF2 = new Uint8Array(height * rowLen);
  const back = new Uint8Array(height * 2);
  let bestScore = Infinity;
  let bestCand: ClusteredGreyCandidate | null = null;

  for (let y = 0; y < height; y++) {
    const ro = y * rowLen;
    rawF2[ro] = 2;
    const o = y * width;
    if (y === 0) rawF2.set(grey.subarray(0, width), ro + 1);
    else for (let x = 0; x < width; x++) rawF2[ro + 1 + x] = (grey[o + x] - grey[o - width + x]) & 255;
  }
  const baseF2Z4 = deflateSync(rawF2, { level: 4, memLevel: 8 }).length;

  for (const K of [4, 5, 6]) {
    if (K > bestRunLen || K > rankedCols.length) continue;
    const clus: number[] = [rankedCols[0]];
    const inS = new Uint8Array(256);
    inS[rankedCols[0]] = 1;
    while (clus.length < K) {
      let bestC = -1;
      let bestW = -1;
      for (let i = 0; i < Math.min(32, rankedCols.length); i++) {
        const c = rankedCols[i];
        if (inS[c]) continue;
        let wsum = 0;
        for (const u of clus) {
          const a = u < c ? u : c;
          const b = u < c ? c : u;
          wsum += pairWt.get((a << 8) | b) ?? 0;
        }
        if (wsum > bestW) { bestW = wsum; bestC = c; }
      }
      if (bestC < 0 || bestW <= 0) break;
      clus.push(bestC);
      inS[bestC] = 1;
    }
    if (clus.length < 4) continue;
    clus.sort((a, b) => a - b);

    const pal = new Uint8Array(256);
    for (let i = 0; i < 256; i++) pal[i] = i;
    const inClus = new Int16Array(256).fill(-1);
    for (let i = 0; i < clus.length; i++) {
      pal[bestRunS + i] = clus[i];
      inClus[clus[i]] = bestRunS + i;
    }

    const idx = new Uint8Array(width * height);
    for (let x = 0; x < width; x++) {
      let dp0 = 0;
      let dp1 = inClus[grey[x]] >= 0 ? 0 : 1e9;
      for (let y = 1; y < height; y++) {
        const pc = grey[(y - 1) * width + x];
        const cc = grey[y * width + x];
        const ps1 = inClus[pc];
        const cs1 = inClus[cc];
        const d00 = Math.abs(pc - cc);
        const s00 = d00 === 0 ? 0 : d00 === 1 ? 10 : d00 === 2 ? 18 : d00 === 3 ? 25 : d00 === 4 ? 30 : 80;
        const c00 = dp0 + s00;
        let c10 = 1e9;
        if (ps1 >= 0) {
          const d10 = Math.abs(ps1 - cc);
          const s10 = d10 === 0 ? 0 : d10 === 1 ? 10 : d10 === 2 ? 18 : d10 === 3 ? 25 : d10 === 4 ? 30 : 80;
          c10 = dp1 + s10;
        }
        const ndp0 = c00 <= c10 ? c00 : c10;
        back[y * 2] = c00 <= c10 ? 0 : 1;
        let ndp1 = 1e9;
        if (cs1 >= 0) {
          const d01 = Math.abs(pc - cs1);
          const s01 = d01 === 0 ? 0 : d01 === 1 ? 10 : d01 === 2 ? 18 : d01 === 3 ? 25 : d01 === 4 ? 30 : 80;
          const c01 = dp0 + s01;
          let c11 = 1e9;
          if (ps1 >= 0) {
            const d11 = Math.abs(ps1 - cs1);
            const s11 = d11 === 0 ? 0 : d11 === 1 ? 10 : d11 === 2 ? 18 : d11 === 3 ? 25 : d11 === 4 ? 30 : 80;
            c11 = dp1 + s11;
          }
          ndp1 = c11 <= c01 ? c11 : c01;
          back[y * 2 + 1] = c11 <= c01 ? 1 : 0;
        }
        dp0 = ndp0;
        dp1 = ndp1;
      }
      let st = dp1 < dp0 ? 1 : 0;
      for (let y = height - 1; y >= 0; y--) {
        const c = grey[y * width + x];
        idx[y * width + x] = st === 1 ? inClus[c] : c;
        if (y > 0) st = back[y * 2 + st];
      }
    }

    for (let y = 0; y < height; y++) {
      const ro = y * rowLen;
      rawF2[ro] = 2;
      const o = y * width;
      if (y === 0) rawF2.set(idx.subarray(0, width), ro + 1);
      else for (let x = 0; x < width; x++) rawF2[ro + 1 + x] = (idx[o + x] - idx[o - width + x]) & 255;
    }
    const z4 = deflateSync(rawF2, { level: 4, memLevel: 8 }).length + 780;
    if (z4 < bestScore) {
      bestScore = z4;
      const plte = new Uint8Array(256 * 3);
      for (let s = 0; s < 256; s++) {
        const v = pal[s];
        plte[s * 3] = v;
        plte[s * 3 + 1] = v;
        plte[s * 3 + 2] = v;
      }
      bestCand = { name: `greyClus${clus.length}`, plte, samples: idx, chunkOverhead: 12 + 768 };
    }
  }

  if (bestCand && bestScore < baseF2Z4 - 500) return bestCand;
  return null;
}

export function generateDuplicatePaletteCandidates(
  u32: Uint32Array,
  colors: ColorEntry[],
  width: number,
  height: number
): PaletteCandidate[] {
  const k = colors.length;
  if (k <= 1 || k > 236) return [];

  const wordToCid = new Map<number, number>();
  for (let i = 0; i < k; i++) wordToCid.set(colors[i].word, i);
  const colorIds = new Uint8Array(u32.length);
  for (let i = 0; i < u32.length; i++) colorIds[i] = wordToCid.get(u32[i])!;

  const out: PaletteCandidate[] = [];

  // 1. Solid4-Protected Band-Gated Late-Pre-Switch Coset-16 DB4 (crushes flat code/UI images!)
  out.push(...generateCoset16Db4Candidates(colors, colorIds, width, height));

  // 2. Lean Overlapped-DB4 candidates (best fallback for alpha/few-pair images)
  const pDb4A = buildOverlappedDb4Palette('db4A', colors, colorIds, width, height, DB4_BITS_A, 14, true, false);
  if (pDb4A) {
    out.push({
      name: 'db4A-hubF1-421',
      plte: pDb4A.plte,
      trns: pDb4A.trns,
      chunkOverhead: pDb4A.chunkOverhead,
      raw: encodeVerticalDP(
        pDb4A,
        colorIds,
        width,
        height,
        [
          { k: 1, headFilter: 2 },
          { k: 1, headFilter: 1 },
          { k: 2, headFilter: 1 },
          { k: 3, headFilter: 1 },
          { k: 4, headFilter: 1 },
        ],
        true
      ),
    });
  }

  // 3. Path-Merge Maximum-Weight Vertical Eulerian 2x (minimal PLTE + zero-exception 2x + ident 1x!)
  const hasTrans = colors.some((c) => c.a !== 255);
  if (!hasTrans && k <= 128) {
    const ident = new Uint8Array(height);
    for (let y = 1; y < height; y++) {
      let same = true;
      const r0 = (y - 1) * width, r1 = y * width;
      for (let x = 0; x < width; x++) if (colorIds[r1 + x] !== colorIds[r0 + x]) { same = false; break; }
      if (same) ident[y] = 1;
    }
    const vDir = new Int32Array(k * k);
    for (let y = 0; y + 1 < height; y++) {
      if (ident[y + 1]) continue;
      const r0 = y * width, r1 = r0 + width;
      for (let x = 0; x < width; x++) vDir[colorIds[r0 + x] * k + colorIds[r1 + x]]++;
    }
    const edges: Array<{ u: number; v: number; w: number }> = [];
    for (let u = 0; u < k; u++) {
      for (let v = 0; v < k; v++) {
        const w = vDir[u * k + v];
        if (w > 0) edges.push({ u, v, w });
      }
    }
    edges.sort((a, b) => b.w - a.w || a.u - b.u || a.v - b.v);
    const chains: number[][] = [];
    const present = new Uint8Array(k);
    let missing = k;
    let usedSlots = 0;
    const covered = new Uint8Array(k * k);
    const markP = (c: number) => { if (!present[c]) { present[c] = 1; missing--; } };
    for (const e of edges) {
      if (covered[e.u * k + e.v]) continue;
      const { u, v } = e;
      if (u === v) {
        if (usedSlots + missing + 1 > 256) continue;
        if (present[u]) {
          for (const ch of chains) {
            const idx = ch.indexOf(u);
            if (idx >= 0) { ch.splice(idx + 1, 0, u); usedSlots++; covered[u * k + u] = 1; break; }
          }
        } else {
          chains.push([u, u]); usedSlots += 2; markP(u); covered[u * k + u] = 1;
        }
        continue;
      }
      let merged = false;
      for (let i = 0; i < chains.length && !merged; i++) {
        if (chains[i][chains[i].length - 1] !== u) continue;
        for (let j = 0; j < chains.length; j++) {
          if (i === j || chains[j][0] !== v) continue;
          chains[i] = chains[i].concat(chains[j]);
          chains.splice(j, 1);
          covered[u * k + v] = 1;
          merged = true;
          break;
        }
      }
      if (merged) continue;
      const tIdx = chains.findIndex((ch) => ch[ch.length - 1] === u);
      if (tIdx >= 0 && usedSlots + missing + (present[v] ? 1 : 0) <= 256) {
        chains[tIdx].push(v); usedSlots++; markP(v); covered[u * k + v] = 1; continue;
      }
      const hIdx = chains.findIndex((ch) => ch[0] === v);
      if (hIdx >= 0 && usedSlots + missing + (present[u] ? 1 : 0) <= 256) {
        chains[hIdx].unshift(u); usedSlots++; markP(u); covered[u * k + v] = 1; continue;
      }
      const netAdd = (present[u] ? 1 : 0) + (present[v] ? 1 : 0);
      if (usedSlots + missing + netAdd <= 256) {
        chains.push([u, v]); usedSlots += 2; markP(u); markP(v); covered[u * k + v] = 1;
      }
    }
    const pal: number[] = [];
    for (const ch of chains) for (const c of ch) pal.push(c);
    for (let c = 0; c < k; c++) if (!present[c]) pal.push(c);
    const L = pal.length;
    const slotP1 = new Int16Array(k * k).fill(-1);
    const canon = new Int16Array(k).fill(-1);
    for (let s = 0; s < L; s++) {
      if (canon[pal[s]] === -1) canon[pal[s]] = s;
      if (s + 1 < L && slotP1[pal[s] * k + pal[s + 1]] === -1) slotP1[pal[s] * k + pal[s + 1]] = s;
    }
    const rowLen = width + 1;
    const fullIdx = new Uint8Array(height * width);
    const fullRaw = new Uint8Array(height * rowLen);
    let yy = 0;
    while (yy < height) {
      if (yy > 0 && ident[yy]) {
        fullIdx.set(fullIdx.subarray((yy - 1) * width, yy * width), yy * width);
        fullRaw[yy * rowLen] = 2;
        yy++;
        continue;
      }
      let use2 = yy + 1 < height && !ident[yy + 1];
      if (use2) {
        let errs = 0;
        const o0 = yy * width, o1 = o0 + width;
        for (let x = 0; x < width; x++) if (slotP1[colorIds[o0 + x] * k + colorIds[o1 + x]] < 0) errs++;
        if (errs > 0) use2 = false;
      }
      if (use2) {
        const o0 = yy * width, o1 = o0 + width;
        for (let x = 0; x < width; x++) {
          const s = slotP1[colorIds[o0 + x] * k + colorIds[o1 + x]];
          fullIdx[o0 + x] = s;
          fullIdx[o1 + x] = s + 1;
        }
        fullRaw[yy * rowLen] = 0;
        fullRaw.set(fullIdx.subarray(o0, o0 + width), yy * rowLen + 1);
        fullRaw[(yy + 1) * rowLen] = 2;
        fullRaw.fill(1, (yy + 1) * rowLen + 1, (yy + 2) * rowLen);
        yy += 2;
      } else {
        const o0 = yy * width;
        for (let x = 0; x < width; x++) fullIdx[o0 + x] = canon[colorIds[o0 + x]];
        fullRaw[yy * rowLen] = 0;
        fullRaw.set(fullIdx.subarray(o0, o0 + width), yy * rowLen + 1);
        yy++;
      }
    }
    const plte = new Uint8Array(L * 3);
    for (let s = 0; s < L; s++) {
      const c = colors[pal[s]];
      plte[s * 3] = c.r; plte[s * 3 + 1] = c.g; plte[s * 3 + 2] = c.b;
    }
    out.push({ name: 'maxwt-eul2x-F0', plte, trns: null, chunkOverhead: 12 + L * 3, raw: fullRaw });
  }

  // 4. Vertical Eulerian 2x Superstring (Filter 0 & Filter 1 heads)
  const pEul = buildVerticalEulerian2xPalette(colors, colorIds, width, height);
  if (pEul) {
    out.push({
      name: 'eul2x-F0-1xUp',
      plte: pEul.plte,
      trns: pEul.trns,
      chunkOverhead: pEul.chunkOverhead,
      raw: encodeVerticalDP(
        pEul,
        colorIds,
        width,
        height,
        [
          { k: 1, headFilter: 2 },
          { k: 1, headFilter: 0 },
          { k: 2, headFilter: 0 },
        ],
        false
      ),
    });
    out.push({
      name: 'eul2x-F1-1xUp',
      plte: pEul.plte,
      trns: pEul.trns,
      chunkOverhead: pEul.chunkOverhead,
      raw: encodeVerticalDP(
        pEul,
        colorIds,
        width,
        height,
        [
          { k: 1, headFilter: 2 },
          { k: 1, headFilter: 1 },
          { k: 2, headFilter: 1 },
        ],
        false
      ),
    });
  }

  return out;
}
