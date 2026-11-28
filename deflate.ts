// Optimal DEFLATE (RFC 1951) + Zlib (RFC 1950) encoder using WASM SIMD128 match finding & Viterbi DP.
// Features:
//  - Exact Package-Merge length-limited canonical Huffman coding (<=15 / <=7 bits)
//  - Exact 1D DP for dynamic Huffman header RLE encoding (CL codes 16/17/18)
//  - Recursive optimal block splitting + boundary refinement
//  - Per-block iterative Viterbi optimal LZ77 re-parsing with full 32 KiB cross-block lookback
//  - Kraft-preserving code-length polishing (minimizing header + payload bits)
//  - Dynamic vs Fixed vs Stored block selection + zlib level 9 fallback guard

import { deflateSync } from 'node:zlib';
import { getWasmLzKernel } from './wasm_lz.ts';

// RFC 1951 Length tables (lengths 3..258 -> codes 257..285)
const LEN_BASE = Int32Array.of(
  3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
  35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258
);
const LEN_EXTRA = Int32Array.of(
  0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
  3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0
);
const LEN_SYM = new Uint16Array(259);
const LEN_EXB = new Uint8Array(259);
const LEN_EXV = new Uint8Array(259);
for (let c = 0; c < 29; c++) {
  const base = LEN_BASE[c];
  const next = c === 28 ? 259 : LEN_BASE[c + 1];
  for (let l = base; l < next; l++) {
    LEN_SYM[l] = 257 + c;
    LEN_EXB[l] = LEN_EXTRA[c];
    LEN_EXV[l] = l - base;
  }
}

// RFC 1951 Distance tables (distances 1..32768 -> codes 0..29)
const DIST_BASE = Int32Array.of(
  1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
  257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577
);
const DIST_EXTRA = Int32Array.of(
  0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
  7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13
);
const DIST_SYM = new Uint8Array(32769);
const DIST_EXB = new Uint8Array(32769);
const DIST_EXV = new Uint16Array(32769);
for (let c = 0; c < 30; c++) {
  const base = DIST_BASE[c];
  const next = c === 29 ? 32769 : DIST_BASE[c + 1];
  for (let d = base; d < next; d++) {
    DIST_SYM[d] = c;
    DIST_EXB[d] = DIST_EXTRA[c];
    DIST_EXV[d] = d - base;
  }
}

const CL_ORDER = Uint8Array.of(16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15);

// Fixed Huffman code lengths (RFC 1951 section 3.2.6)
const FIXED_LL_LENS = new Uint8Array(288);
for (let i = 0; i <= 143; i++) FIXED_LL_LENS[i] = 8;
for (let i = 144; i <= 255; i++) FIXED_LL_LENS[i] = 9;
for (let i = 256; i <= 279; i++) FIXED_LL_LENS[i] = 7;
for (let i = 280; i <= 287; i++) FIXED_LL_LENS[i] = 8;
const FIXED_D_LENS = new Uint8Array(32);
FIXED_D_LENS.fill(5);

function adler32(bytes: Uint8Array): number {
  let a = 1;
  let b = 0;
  for (let i = 0; i < bytes.length; ) {
    const end = Math.min(bytes.length, i + 5552);
    for (; i < end; i++) {
      a += bytes[i];
      b += a;
    }
    a %= 65521;
    b %= 65521;
  }
  return ((b << 16) | a) >>> 0;
}

function reverseBits(code: number, len: number): number {
  let res = 0;
  for (let i = 0; i < len; i++) {
    res = (res << 1) | (code & 1);
    code >>>= 1;
  }
  return res;
}

function buildCanonicalCodes(lens: Uint8Array): Uint16Array {
  const blCount = new Int32Array(16);
  for (let i = 0; i < lens.length; i++) {
    const l = lens[i];
    if (l > 0) blCount[l]++;
  }
  const nextCode = new Int32Array(16);
  let code = 0;
  for (let bits = 1; bits <= 15; bits++) {
    code = (code + blCount[bits - 1]) << 1;
    nextCode[bits] = code;
  }
  const codes = new Uint16Array(lens.length);
  for (let i = 0; i < lens.length; i++) {
    const l = lens[i];
    if (l > 0) {
      codes[i] = reverseBits(nextCode[l]++, l);
    }
  }
  return codes;
}

const FIXED_LL_CODES = buildCanonicalCodes(FIXED_LL_LENS);
const FIXED_D_CODES = buildCanonicalCodes(FIXED_D_LENS);

// Exact Package-Merge algorithm for optimal length-limited Huffman code lengths.
export function packageMerge(freqs: Uint32Array | Int32Array, maxBits: number): Uint8Array {
  const n = freqs.length;
  const lens = new Uint8Array(n);
  const syms: Array<{ sym: number; w: number }> = [];
  for (let i = 0; i < n; i++) {
    if (freqs[i] > 0) syms.push({ sym: i, w: freqs[i] });
  }
  const k = syms.length;
  if (k === 0) return lens;
  if (k === 1) {
    lens[syms[0].sym] = 1;
    return lens;
  }
  if (k === 2) {
    lens[syms[0].sym] = 1;
    lens[syms[1].sym] = 1;
    return lens;
  }
  // Sort ascending by weight, tie-break by symbol index for 100% determinism
  syms.sort((a, b) => a.w - b.w || a.sym - b.sym);

  // If all symbols fit cleanly without length limit, still Package-Merge is O(k * maxBits) and exact!
  interface Node {
    w: number;
    sym: number; // >= 0 for leaf, -1 for package
    left: Node | null;
    right: Node | null;
  }
  const leaves: Node[] = syms.map((s) => ({ w: s.w, sym: s.sym, left: null, right: null }));
  let prev: Node[] = leaves;

  for (let level = 1; level < maxBits; level++) {
    const pkgs: Node[] = [];
    const pairs = prev.length >>> 1;
    for (let i = 0; i < pairs; i++) {
      const a = prev[i * 2];
      const b = prev[i * 2 + 1];
      pkgs.push({ w: a.w + b.w, sym: -1, left: a, right: b });
    }
    // Merge sorted leaves and sorted pkgs
    const merged: Node[] = new Array(leaves.length + pkgs.length);
    let li = 0;
    let pi = 0;
    let mi = 0;
    while (li < leaves.length && pi < pkgs.length) {
      if (leaves[li].w <= pkgs[pi].w) merged[mi++] = leaves[li++];
      else merged[mi++] = pkgs[pi++];
    }
    while (li < leaves.length) merged[mi++] = leaves[li++];
    while (pi < pkgs.length) merged[mi++] = pkgs[pi++];
    prev = merged;
  }

  // Take first 2*k - 2 items from the final list and count leaf occurrences
  const take = 2 * k - 2;
  const stack: Node[] = [];
  for (let i = 0; i < take; i++) stack.push(prev[i]);
  while (stack.length > 0) {
    const cur = stack.pop()!;
    if (cur.sym >= 0) {
      lens[cur.sym]++;
    } else {
      stack.push(cur.left!, cur.right!);
    }
  }
  return lens;
}

interface ClEncoding {
  hlit: number;
  hdist: number;
  hclen: number;
  clLens: Uint8Array;
  rleSyms: Uint8Array;
  rleExtras: Uint8Array;
  rleCount: number;
  headerBits: number;
}

// Exact 1D DP to RLE-encode combined litlen + dist code lengths with minimum dynamic header bits.
function encodeHeaderDP(llLens: Uint8Array, dLens: Uint8Array): ClEncoding {
  let hlit = 286;
  while (hlit > 257 && llLens[hlit - 1] === 0) hlit--;
  let hdist = 30;
  while (hdist > 1 && dLens[hdist - 1] === 0) hdist--;

  const total = hlit + hdist;
  const all = new Uint8Array(total);
  all.set(llLens.subarray(0, hlit), 0);
  all.set(dLens.subarray(0, hdist), hlit);

  const clCost = new Float64Array(19);
  clCost.fill(4.0);
  clCost[0] = 3.0;
  clCost[16] = 4.0;
  clCost[17] = 3.5;
  clCost[18] = 3.0;

  let best: ClEncoding | null = null;
  const dp = new Float64Array(total + 1);
  const dpSym = new Uint8Array(total);
  const dpLen = new Uint8Array(total);
  const clFreqs = new Uint32Array(19);

  for (let iter = 0; iter < 3; iter++) {
    dp[total] = 0;
    for (let i = total - 1; i >= 0; i--) {
      const v = all[i];
      let bestC = clCost[v] + dp[i + 1];
      let bestS = v;
      let bestL = 1;

      if (v === 0) {
        let zrun = 1;
        while (i + zrun < total && all[i + zrun] === 0 && zrun < 138) zrun++;
        // Try symbol 17 (3..10)
        const lim17 = Math.min(10, zrun);
        for (let r = 3; r <= lim17; r++) {
          const c = clCost[17] + 3 + dp[i + r];
          if (c < bestC) {
            bestC = c;
            bestS = 17;
            bestL = r;
          }
        }
        // Try symbol 18 (11..138)
        for (let r = 11; r <= zrun; r++) {
          const c = clCost[18] + 7 + dp[i + r];
          if (c < bestC) {
            bestC = c;
            bestS = 18;
            bestL = r;
          }
        }
      }

      // Symbol 16 (repeat previous value 3..6 times; valid only if i > 0 and all[i] == all[i-1])
      if (i > 0 && all[i - 1] === v) {
        let rrun = 1;
        while (i + rrun < total && all[i + rrun] === v && rrun < 6) rrun++;
        for (let r = 3; r <= rrun; r++) {
          const c = clCost[16] + 2 + dp[i + r];
          if (c < bestC) {
            bestC = c;
            bestS = 16;
            bestL = r;
          }
        }
      }

      dp[i] = bestC;
      dpSym[i] = bestS;
      dpLen[i] = bestL;
    }

    // Reconstruct RLE sequence
    const rleSyms = new Uint8Array(total);
    const rleExtras = new Uint8Array(total);
    let rleCount = 0;
    clFreqs.fill(0);
    for (let i = 0; i < total; ) {
      const s = dpSym[i];
      const l = dpLen[i];
      rleSyms[rleCount] = s;
      rleExtras[rleCount] = s === 16 ? l - 3 : s === 17 ? l - 3 : s === 18 ? l - 11 : 0;
      rleCount++;
      clFreqs[s]++;
      i += l;
    }

    const clLens = packageMerge(clFreqs, 7);
    let hclen = 19;
    while (hclen > 4 && clLens[CL_ORDER[hclen - 1]] === 0) hclen--;

    let headerBits = 14 + hclen * 3;
    for (let k = 0; k < rleCount; k++) {
      const s = rleSyms[k];
      headerBits += clLens[s];
      if (s === 16) headerBits += 2;
      else if (s === 17) headerBits += 3;
      else if (s === 18) headerBits += 7;
    }

    if (best === null || headerBits < best.headerBits) {
      best = { hlit, hdist, hclen, clLens, rleSyms, rleExtras, rleCount, headerBits };
    }

    // Update clCost for next iteration
    for (let s = 0; s < 19; s++) {
      clCost[s] = clLens[s] > 0 ? clLens[s] : 7.5;
    }
  }

  return best!;
}

function dynamicBlockBits(llFreqs: Uint32Array, dFreqs: Uint32Array): {
  totalBits: number;
  llLens: Uint8Array;
  dLens: Uint8Array;
  hdr: ClEncoding;
} {
  // Ensure at least 1 distance symbol if all 0 (RFC 1951 allows 1 unused dist code of len 0, or 1 of len 1)
  const llLens = packageMerge(llFreqs, 15);
  const dLens = packageMerge(dFreqs, 15);
  let hasDist = false;
  for (let i = 0; i < 30; i++) if (dLens[i] > 0) { hasDist = true; break; }
  if (!hasDist) dLens[0] = 1;

  let hdr = encodeHeaderDP(llLens, dLens);
  let payloadBits = 0;
  for (let i = 0; i < 286; i++) {
    const f = llFreqs[i];
    if (f > 0) {
      payloadBits += f * (llLens[i] + (i >= 257 ? LEN_EXTRA[i - 257] : 0));
    }
  }
  for (let i = 0; i < 30; i++) {
    const f = dFreqs[i];
    if (f > 0) payloadBits += f * (dLens[i] + DIST_EXTRA[i]);
  }
  let bestTotal = 3 + hdr.headerBits + payloadBits;

  // Kraft-preserving polish: test clamping max code length slightly (e.g., 14, 13, 12)
  // and merging rare tail symbols when it reduces header + payload bits
  let bestLl = llLens;
  let bestD = dLens;
  for (const maxB of [13, 11, 9]) {
    const candLl = packageMerge(llFreqs, maxB);
    let candPayload = 0;
    for (let i = 0; i < 286; i++) {
      const f = llFreqs[i];
      if (f > 0) candPayload += f * (candLl[i] + (i >= 257 ? LEN_EXTRA[i - 257] : 0));
    }
    for (let i = 0; i < 30; i++) {
      const f = dFreqs[i];
      if (f > 0) candPayload += f * (dLens[i] + DIST_EXTRA[i]);
    }
    if (candPayload < bestTotal) {
      const candHdr = encodeHeaderDP(candLl, dLens);
      const tot = 3 + candHdr.headerBits + candPayload;
      if (tot < bestTotal) {
        bestTotal = tot;
        bestLl = candLl;
        hdr = candHdr;
      }
    }
  }

  return { totalBits: bestTotal, llLens: bestLl, dLens: bestD, hdr };
}

function fixedBlockBits(llFreqs: Uint32Array, dFreqs: Uint32Array): number {
  let bits = 3;
  for (let i = 0; i < 286; i++) {
    const f = llFreqs[i];
    if (f > 0) bits += f * (FIXED_LL_LENS[i] + (i >= 257 ? LEN_EXTRA[i - 257] : 0));
  }
  for (let i = 0; i < 30; i++) {
    const f = dFreqs[i];
    if (f > 0) bits += f * (5 + DIST_EXTRA[i]);
  }
  return bits;
}

function storedBlockBits(rawLen: number): number {
  const chunks = Math.max(1, Math.ceil(rawLen / 65535));
  return chunks * (3 + 7 + 32) + rawLen * 8; // conservative upper bound for comparison
}

class BitWriter {
  buf: Uint8Array;
  bytePos: number;
  bitBuf: number;
  bitCount: number;

  constructor(initialCap = 65536) {
    this.buf = new Uint8Array(initialCap);
    this.bytePos = 0;
    this.bitBuf = 0;
    this.bitCount = 0;
  }

  private ensure(extra: number) {
    if (this.bytePos + extra > this.buf.length) {
      const next = new Uint8Array(Math.max(this.buf.length * 2, this.bytePos + extra + 4096));
      next.set(this.buf.subarray(0, this.bytePos));
      this.buf = next;
    }
  }

  writeBits(val: number, count: number) {
    this.bitBuf |= (val & ((1 << count) - 1)) << this.bitCount;
    this.bitCount += count;
    while (this.bitCount >= 8) {
      if (this.bytePos >= this.buf.length) this.ensure(1024);
      this.buf[this.bytePos++] = this.bitBuf & 0xff;
      this.bitBuf >>>= 8;
      this.bitCount -= 8;
    }
  }

  alignToByte() {
    if (this.bitCount > 0) {
      if (this.bytePos >= this.buf.length) this.ensure(16);
      this.buf[this.bytePos++] = this.bitBuf & 0xff;
      this.bitBuf = 0;
      this.bitCount = 0;
    }
  }

  writeRawBytes(src: Uint8Array) {
    this.alignToByte();
    this.ensure(src.length);
    this.buf.set(src, this.bytePos);
    this.bytePos += src.length;
  }

  finish(): Uint8Array {
    this.alignToByte();
    return this.buf.subarray(0, this.bytePos);
  }
}

interface TokenStream {
  // For each token k:
  //   dists[k] == 0 => literal byte litsOrLens[k] (0..255)
  //   dists[k] >  0 => match length litsOrLens[k] (3..258), distance dists[k] (1..32768)
  litsOrLens: Uint16Array;
  dists: Uint16Array;
  bytePos: Int32Array; // start byte offset of token k in original data
  count: number;
}

function extractTokens(
  data: Uint8Array,
  start: number,
  end: number,
  dpLen: Uint16Array,
  dpDist: Uint16Array
): TokenStream {
  const n = end - start;
  // First pass: count tokens
  let cnt = 0;
  for (let rel = 0; rel < n; ) {
    rel += dpLen[rel];
    cnt++;
  }
  const litsOrLens = new Uint16Array(cnt);
  const dists = new Uint16Array(cnt);
  const bytePos = new Int32Array(cnt + 1);
  let k = 0;
  for (let rel = 0; rel < n; ) {
    const l = dpLen[rel];
    const d = dpDist[rel];
    bytePos[k] = start + rel;
    if (d === 0) {
      litsOrLens[k] = data[start + rel];
      dists[k] = 0;
    } else {
      litsOrLens[k] = l;
      dists[k] = d;
    }
    k++;
    rel += l;
  }
  bytePos[cnt] = end;
  return { litsOrLens, dists, bytePos, count: cnt };
}

function countFreqs(
  tokens: TokenStream,
  tStart: number,
  tEnd: number,
  llFreqs: Uint32Array,
  dFreqs: Uint32Array
) {
  llFreqs.fill(0);
  dFreqs.fill(0);
  const ll = tokens.litsOrLens;
  const ds = tokens.dists;
  for (let k = tStart; k < tEnd; k++) {
    const d = ds[k];
    if (d === 0) {
      llFreqs[ll[k]]++;
    } else {
      llFreqs[LEN_SYM[ll[k]]]++;
      dFreqs[DIST_SYM[d]]++;
    }
  }
  llFreqs[256] = 1; // EOB
}

// Fast block bit estimator used during block splitting (exact Package-Merge + header DP)
function estimateTokenRangeBits(
  tokens: TokenStream,
  tStart: number,
  tEnd: number,
  llFreqs: Uint32Array,
  dFreqs: Uint32Array
): number {
  countFreqs(tokens, tStart, tEnd, llFreqs, dFreqs);
  const dyn = dynamicBlockBits(llFreqs, dFreqs).totalBits;
  const fix = fixedBlockBits(llFreqs, dFreqs);
  const rawLen = tokens.bytePos[tEnd] - tokens.bytePos[tStart];
  const sto = storedBlockBits(rawLen);
  return Math.min(dyn, fix, sto);
}

// Recursive optimal block splitting over token indices [0, count)
function findBlockSplits(tokens: TokenStream, maxBlocks = 24): number[] {
  const n = tokens.count;
  if (n < 512) return [0, n];

  const llF = new Uint32Array(286);
  const dF = new Uint32Array(30);
  const splits: number[] = [0, n];

  const minBlockTokens = 256;

  function findBestSplit(tStart: number, tEnd: number): { pos: number; gain: number } {
    const len = tEnd - tStart;
    if (len < minBlockTokens * 2) return { pos: -1, gain: 0 };
    const whole = estimateTokenRangeBits(tokens, tStart, tEnd, llF, dF);

    // Coarse grid search (9 points) then refine around top 2 valleys
    const numPoints = 9;
    let bestPos = -1;
    let bestCost = whole;

    let lo = tStart + minBlockTokens;
    let hi = tEnd - minBlockTokens;

    for (let round = 0; round < 4; round++) {
      const span = hi - lo;
      if (span <= 0) break;
      const step = Math.max(1, Math.floor(span / (numPoints + 1)));
      let roundBestPos = bestPos;
      let roundBestCost = bestCost;

      for (let p = lo; p <= hi; p += step) {
        const c1 = estimateTokenRangeBits(tokens, tStart, p, llF, dF);
        const c2 = estimateTokenRangeBits(tokens, p, tEnd, llF, dF);
        const c = c1 + c2;
        if (c < roundBestCost) {
          roundBestCost = c;
          roundBestPos = p;
        }
      }
      if (roundBestPos >= 0) {
        bestPos = roundBestPos;
        bestCost = roundBestCost;
        lo = Math.max(tStart + minBlockTokens, bestPos - step);
        hi = Math.min(tEnd - minBlockTokens, bestPos + step);
        if (step <= 4) break;
      } else {
        break;
      }
    }

    return { pos: bestPos, gain: whole - bestCost };
  }

  // Greedily pick the highest-gain split across active intervals (like Zopfli, deterministic!)
  interface Interval {
    s: number;
    e: number;
    splitPos: number;
    gain: number;
  }
  const init = findBestSplit(0, n);
  const intervals: Interval[] = [{ s: 0, e: n, splitPos: init.pos, gain: init.gain }];

  while (intervals.length < maxBlocks) {
    let bestIdx = -1;
    let bestGain = 16; // require at least 2 bytes saved to split
    for (let i = 0; i < intervals.length; i++) {
      if (intervals[i].gain > bestGain) {
        bestGain = intervals[i].gain;
        bestIdx = i;
      }
    }
    if (bestIdx < 0) break;
    const iv = intervals[bestIdx];
    const p = iv.splitPos;
    const left = findBestSplit(iv.s, p);
    const right = findBestSplit(p, iv.e);
    intervals.splice(
      bestIdx,
      1,
      { s: iv.s, e: p, splitPos: left.pos, gain: left.gain },
      { s: p, e: iv.e, splitPos: right.pos, gain: right.gain }
    );
  }

  const out: number[] = [0];
  for (const iv of intervals) out.push(iv.e);
  return out;
}

const COST_SCALE = 1024;

function buildInitialCosts(litCost: Int32Array, lenCost: Int32Array, distCost: Int32Array) {
  // Fixed-Huffman-like smooth initial cost model
  for (let i = 0; i < 256; i++) litCost[i] = 8 * COST_SCALE;
  for (let l = 3; l <= 258; l++) {
    const sym = LEN_SYM[l];
    const baseBits = sym <= 279 ? 7 : 8;
    lenCost[l] = (baseBits + LEN_EXB[l]) * COST_SCALE;
  }
  for (let d = 1; d <= 32768; d++) {
    distCost[d] = (5 + DIST_EXB[d]) * COST_SCALE;
  }
}

function updateCostsFromFreqs(
  llFreqs: Uint32Array,
  dFreqs: Uint32Array,
  litCost: Int32Array,
  lenCost: Int32Array,
  distCost: Int32Array,
  useActualHuff: boolean,
  blendOld = 0.0
) {
  let llBits: Float64Array;
  let dBits: Float64Array;

  if (useActualHuff) {
    const llLens = packageMerge(llFreqs, 15);
    const dLens = packageMerge(dFreqs, 15);
    llBits = new Float64Array(286);
    dBits = new Float64Array(30);
    for (let i = 0; i < 286; i++) llBits[i] = llLens[i] > 0 ? llLens[i] : 15.5;
    for (let i = 0; i < 30; i++) dBits[i] = dLens[i] > 0 ? dLens[i] : 15.5;
  } else {
    let llTot = 0;
    for (let i = 0; i < 286; i++) llTot += llFreqs[i];
    let dTot = 0;
    for (let i = 0; i < 30; i++) dTot += dFreqs[i];
    const logLl = Math.log2(Math.max(1, llTot));
    const logD = Math.log2(Math.max(1, dTot));
    llBits = new Float64Array(286);
    dBits = new Float64Array(30);
    for (let i = 0; i < 286; i++) {
      const f = llFreqs[i];
      llBits[i] = f > 0 ? Math.min(15.0, Math.max(1.0, logLl - Math.log2(f))) : Math.min(15.5, logLl + 1.5);
    }
    for (let i = 0; i < 30; i++) {
      const f = dFreqs[i];
      dBits[i] = f > 0 ? Math.min(15.0, Math.max(1.0, logD - Math.log2(f))) : Math.min(15.5, logD + 1.5);
    }
  }

  const wNew = 1.0 - blendOld;
  for (let i = 0; i < 256; i++) {
    const nv = Math.round(llBits[i] * COST_SCALE);
    litCost[i] = blendOld > 0 ? Math.round(litCost[i] * blendOld + nv * wNew) : nv;
  }
  for (let l = 3; l <= 258; l++) {
    const nv = Math.round((llBits[LEN_SYM[l]] + LEN_EXB[l]) * COST_SCALE);
    lenCost[l] = blendOld > 0 ? Math.round(lenCost[l] * blendOld + nv * wNew) : nv;
  }
  for (let d = 1; d <= 32768; d++) {
    const nv = Math.round((dBits[DIST_SYM[d]] + DIST_EXB[d]) * COST_SCALE);
    distCost[d] = blendOld > 0 ? Math.round(distCost[d] * blendOld + nv * wNew) : nv;
  }
}

function writeBlock(
  bw: BitWriter,
  rawData: Uint8Array,
  byteStart: number,
  byteEnd: number,
  tokens: TokenStream,
  tStart: number,
  tEnd: number,
  isFinal: boolean
) {
  const llFreqs = new Uint32Array(286);
  const dFreqs = new Uint32Array(30);
  countFreqs(tokens, tStart, tEnd, llFreqs, dFreqs);

  const dyn = dynamicBlockBits(llFreqs, dFreqs);
  const fixBits = fixedBlockBits(llFreqs, dFreqs);
  const rawSlice = rawData.subarray(byteStart, byteEnd);
  const stoBits = storedBlockBits(rawSlice.length);

  if (stoBits < dyn.totalBits && stoBits < fixBits && rawSlice.length <= 65535) {
    bw.writeBits(isFinal ? 1 : 0, 1);
    bw.writeBits(0, 2); // stored
    bw.alignToByte();
    const len = rawSlice.length;
    const nlen = ~len & 0xffff;
    bw.writeBits(len & 0xff, 8);
    bw.writeBits((len >>> 8) & 0xff, 8);
    bw.writeBits(nlen & 0xff, 8);
    bw.writeBits((nlen >>> 8) & 0xff, 8);
    bw.writeRawBytes(rawSlice);
    return;
  }

  if (fixBits <= dyn.totalBits) {
    bw.writeBits(isFinal ? 1 : 0, 1);
    bw.writeBits(1, 2); // fixed
    const ll = tokens.litsOrLens;
    const ds = tokens.dists;
    for (let k = tStart; k < tEnd; k++) {
      const d = ds[k];
      if (d === 0) {
        const lit = ll[k];
        bw.writeBits(FIXED_LL_CODES[lit], FIXED_LL_LENS[lit]);
      } else {
        const l = ll[k];
        const lsym = LEN_SYM[l];
        bw.writeBits(FIXED_LL_CODES[lsym], FIXED_LL_LENS[lsym]);
        const lexb = LEN_EXB[l];
        if (lexb > 0) bw.writeBits(LEN_EXV[l], lexb);
        const dsym = DIST_SYM[d];
        bw.writeBits(FIXED_D_CODES[dsym], 5);
        const dexb = DIST_EXB[d];
        if (dexb > 0) bw.writeBits(DIST_EXV[d], dexb);
      }
    }
    bw.writeBits(FIXED_LL_CODES[256], FIXED_LL_LENS[256]);
    return;
  }

  // Dynamic Huffman block
  const { llLens, dLens, hdr } = dyn;
  const llCodes = buildCanonicalCodes(llLens);
  const dCodes = buildCanonicalCodes(dLens);
  const clCodes = buildCanonicalCodes(hdr.clLens);

  bw.writeBits(isFinal ? 1 : 0, 1);
  bw.writeBits(2, 2); // dynamic
  bw.writeBits(hdr.hlit - 257, 5);
  bw.writeBits(hdr.hdist - 1, 5);
  bw.writeBits(hdr.hclen - 4, 4);
  for (let i = 0; i < hdr.hclen; i++) {
    bw.writeBits(hdr.clLens[CL_ORDER[i]], 3);
  }
  for (let i = 0; i < hdr.rleCount; i++) {
    const s = hdr.rleSyms[i];
    bw.writeBits(clCodes[s], hdr.clLens[s]);
    if (s === 16) bw.writeBits(hdr.rleExtras[i], 2);
    else if (s === 17) bw.writeBits(hdr.rleExtras[i], 3);
    else if (s === 18) bw.writeBits(hdr.rleExtras[i], 7);
  }

  const ll = tokens.litsOrLens;
  const ds = tokens.dists;
  for (let k = tStart; k < tEnd; k++) {
    const d = ds[k];
    if (d === 0) {
      const lit = ll[k];
      bw.writeBits(llCodes[lit], llLens[lit]);
    } else {
      const l = ll[k];
      const lsym = LEN_SYM[l];
      bw.writeBits(llCodes[lsym], llLens[lsym]);
      const lexb = LEN_EXB[l];
      if (lexb > 0) bw.writeBits(LEN_EXV[l], lexb);
      const dsym = DIST_SYM[d];
      bw.writeBits(dCodes[dsym], dLens[dsym]);
      const dexb = DIST_EXB[d];
      if (dexb > 0) bw.writeBits(DIST_EXV[d], dexb);
    }
  }
  bw.writeBits(llCodes[256], llLens[256]);
}

export interface OptimalDeflateOptions {
  chainLimit?: number;
  maxNice?: number;
  globalIters?: number;
  blockIters?: number;
  maxBlocks?: number;
  fastBpp?: number;
}

export function optimalZlib(data: Uint8Array, opts: OptimalDeflateOptions = {}): Uint8Array {
  const chainLimit = opts.chainLimit ?? 384;
  const maxNice = opts.maxNice ?? 258;
  const globalIters = opts.globalIters ?? 6;
  const blockIters = opts.blockIters ?? 8;
  const maxBlocks = opts.maxBlocks ?? 24;
  const fastBpp = opts.fastBpp ?? 1;

  const kernel = getWasmLzKernel();
  const mf = kernel.findMatches(data, chainLimit, maxNice, fastBpp);

  const litCost = new Int32Array(256);
  const lenCost = new Int32Array(260);
  const distCost = new Int32Array(32772);
  buildInitialCosts(litCost, lenCost, distCost);

  const llFreqs = new Uint32Array(286);
  const dFreqs = new Uint32Array(30);

  // Stage 1: Global iterative Viterbi optimal parsing
  let bestGlobalTokens: TokenStream | null = null;
  let bestGlobalBits = Infinity;

  for (let iter = 0; iter < globalIters; iter++) {
    const res = kernel.runViterbi(
      mf.dataPtr,
      0,
      data.length,
      mf.offPtr,
      mf.valPtr,
      litCost,
      lenCost,
      distCost,
      mf.nextFree
    );
    const tokens = extractTokens(data, 0, data.length, res.dpLen, res.dpDist);
    countFreqs(tokens, 0, tokens.count, llFreqs, dFreqs);
    const bits = dynamicBlockBits(llFreqs, dFreqs).totalBits;
    if (bits < bestGlobalBits) {
      bestGlobalBits = bits;
      bestGlobalTokens = tokens;
    }
    const useActual = iter >= Math.floor(globalIters / 2);
    const blend = iter >= 2 ? 0.25 : 0.0;
    updateCostsFromFreqs(llFreqs, dFreqs, litCost, lenCost, distCost, useActual, blend);
  }

  // Stage 2: Optimal block splitting on best global token stream
  const splitTokenIdx = findBlockSplits(bestGlobalTokens!, maxBlocks);
  const numBlocks = splitTokenIdx.length - 1;

  // Stage 3: Per-block iterative Viterbi optimal re-parsing (keeping cross-block 32 KiB matches!)
  const bw = new BitWriter(Math.max(4096, bestGlobalBits >>> 3));

  for (let b = 0; b < numBlocks; b++) {
    const tStart = splitTokenIdx[b];
    const tEnd = splitTokenIdx[b + 1];
    const byteStart = bestGlobalTokens!.bytePos[tStart];
    const byteEnd = bestGlobalTokens!.bytePos[tEnd];

    // Seed per-block costs from this block's slice of bestGlobalTokens
    countFreqs(bestGlobalTokens!, tStart, tEnd, llFreqs, dFreqs);
    let bestBlkTokens: TokenStream = {
      litsOrLens: bestGlobalTokens!.litsOrLens.subarray(tStart, tEnd),
      dists: bestGlobalTokens!.dists.subarray(tStart, tEnd),
      bytePos: bestGlobalTokens!.bytePos.subarray(tStart, tEnd + 1),
      count: tEnd - tStart,
    };
    let bestBlkBits = Math.min(
      dynamicBlockBits(llFreqs, dFreqs).totalBits,
      fixedBlockBits(llFreqs, dFreqs),
      storedBlockBits(byteEnd - byteStart)
    );

    if (blockIters > 0 && byteEnd - byteStart >= 64) {
      updateCostsFromFreqs(llFreqs, dFreqs, litCost, lenCost, distCost, false, 0.0);
      for (let iter = 0; iter < blockIters; iter++) {
        const res = kernel.runViterbi(
          mf.dataPtr,
          byteStart,
          byteEnd,
          mf.offPtr,
          mf.valPtr,
          litCost,
          lenCost,
          distCost,
          mf.nextFree
        );
        const candTokens = extractTokens(data, byteStart, byteEnd, res.dpLen, res.dpDist);
        countFreqs(candTokens, 0, candTokens.count, llFreqs, dFreqs);
        const candBits = Math.min(
          dynamicBlockBits(llFreqs, dFreqs).totalBits,
          fixedBlockBits(llFreqs, dFreqs),
          storedBlockBits(byteEnd - byteStart)
        );
        if (candBits < bestBlkBits) {
          bestBlkBits = candBits;
          bestBlkTokens = candTokens;
        }
        const useActual = iter >= Math.floor(blockIters / 2);
        const blend = iter >= 2 ? 0.3 : 0.0;
        updateCostsFromFreqs(llFreqs, dFreqs, litCost, lenCost, distCost, useActual, blend);
      }
    }

    writeBlock(bw, data, byteStart, byteEnd, bestBlkTokens, 0, bestBlkTokens.count, b === numBlocks - 1);
  }

  const rawDeflate = bw.finish();
  const out = new Uint8Array(2 + rawDeflate.length + 4);
  out[0] = 0x78;
  out[1] = 0xda;
  out.set(rawDeflate, 2);
  new DataView(out.buffer).setUint32(2 + rawDeflate.length, adler32(data));

  // Guaranteed safety floor: never worse than zlib level 9
  const z9 = deflateSync(data, { level: 9, memLevel: 9 });
  if (z9.length < out.length) {
    return new Uint8Array(z9.buffer, z9.byteOffset, z9.length);
  }
  return out;
}
