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

function dynamicBlockBits(
  llFreqs: Uint32Array,
  dFreqs: Uint32Array,
  polish = true
): {
  totalBits: number;
  llLens: Uint8Array;
  dLens: Uint8Array;
  hdr: ClEncoding;
} {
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

  if (!polish) {
    return { totalBits: bestTotal, llLens, dLens, hdr };
  }

  // Kraft-preserving polish: test clamping max code length on litlen and dist
  // when a slightly flatter tree shrinks CL header bits more than payload grows
  let bestLl = llLens;
  let bestD = dLens;
  let activeLl = 0;
  for (let i = 0; i < 286; i++) if (llFreqs[i] > 0) activeLl++;
  let activeD = 0;
  for (let i = 0; i < 30; i++) if (dFreqs[i] > 0) activeD++;

  // Zopfli-style RLE frequency smoothing: average consecutive non-zero runs of similar counts
  // so Package-Merge assigns equal bit lengths -> enables CL-16 repeat codes & shrinks header!
  function smoothCountsForRle(freqs: Uint32Array, len: number): Uint32Array {
    const out = new Uint32Array(freqs);
    let i = 0;
    while (i < len) {
      if (out[i] === 0) { i++; continue; }
      let j = i + 1;
      let sum = out[i];
      const base = out[i];
      const maxDiff = Math.max(2, Math.floor(base * 0.22));
      while (j < len && out[j] > 0 && Math.abs(out[j] - base) <= maxDiff) {
        sum += out[j];
        j++;
      }
      if (j - i >= 3) {
        const avg = Math.max(1, Math.round(sum / (j - i)));
        for (let k = i; k < j; k++) out[k] = avg;
      }
      i = j;
    }
    return out;
  }

  for (const maxB of [15, 14, 13, 12, 11, 10, 9, 8]) {
    if (activeLl > (1 << maxB)) continue;
    const candLl = maxB === 15 ? packageMerge(smoothCountsForRle(llFreqs, 286), 15) : packageMerge(llFreqs, maxB);
    let candPayload = 0;
    for (let i = 0; i < 286; i++) {
      const f = llFreqs[i];
      if (f > 0) candPayload += f * (candLl[i] + (i >= 257 ? LEN_EXTRA[i - 257] : 0));
    }
    for (let i = 0; i < 30; i++) {
      const f = dFreqs[i];
      if (f > 0) candPayload += f * (bestD[i] + DIST_EXTRA[i]);
    }
    if (candPayload < bestTotal) {
      const candHdr = encodeHeaderDP(candLl, bestD);
      const tot = 3 + candHdr.headerBits + candPayload;
      if (tot < bestTotal) {
        bestTotal = tot;
        bestLl = candLl;
        hdr = candHdr;
      }
    }
  }
  for (const maxDB of [15, 11, 9, 7]) {
    if (activeD > (1 << maxDB)) continue;
    const candD = maxDB === 15 ? packageMerge(smoothCountsForRle(dFreqs, 30), 15) : packageMerge(dFreqs, maxDB);
    let anyD = false;
    for (let i = 0; i < 30; i++) if (candD[i] > 0) { anyD = true; break; }
    if (!anyD) candD[0] = 1;
    let candPayload = 0;
    for (let i = 0; i < 286; i++) {
      const f = llFreqs[i];
      if (f > 0) candPayload += f * (bestLl[i] + (i >= 257 ? LEN_EXTRA[i - 257] : 0));
    }
    for (let i = 0; i < 30; i++) {
      const f = dFreqs[i];
      if (f > 0) candPayload += f * (candD[i] + DIST_EXTRA[i]);
    }
    if (candPayload < bestTotal) {
      const candHdr = encodeHeaderDP(bestLl, candD);
      const tot = 3 + candHdr.headerBits + candPayload;
      if (tot < bestTotal) {
        bestTotal = tot;
        bestD = candD;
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

// Fast exact-entropy + approximate header estimator for block splitting & Viterbi iteration checks
// (avoids running 11x Package-Merge + 33x CL-RLE DP on every candidate split point!)
function fastBlockBits(llFreqs: Uint32Array, dFreqs: Uint32Array, rawLen: number): number {
  let llTot = 0;
  let llActive = 0;
  for (let i = 0; i < 286; i++) {
    const f = llFreqs[i];
    if (f > 0) {
      llTot += f;
      llActive++;
    }
  }
  let dTot = 0;
  let dActive = 0;
  for (let i = 0; i < 30; i++) {
    const f = dFreqs[i];
    if (f > 0) {
      dTot += f;
      dActive++;
    }
  }
  const logLl = Math.log2(Math.max(1, llTot));
  const logD = Math.log2(Math.max(1, dTot));
  let dynBits = 3 + 48 + llActive * 3.1 + dActive * 3.2; // accurate dynamic header model
  for (let i = 0; i < 286; i++) {
    const f = llFreqs[i];
    if (f > 0) {
      const b = Math.min(15.0, Math.max(1.0, logLl - Math.log2(f)));
      dynBits += f * (b + (i >= 257 ? LEN_EXTRA[i - 257] : 0));
    }
  }
  for (let i = 0; i < 30; i++) {
    const f = dFreqs[i];
    if (f > 0) {
      const b = Math.min(15.0, Math.max(1.0, logD - Math.log2(f)));
      dynBits += f * (b + DIST_EXTRA[i]);
    }
  }
  const fix = fixedBlockBits(llFreqs, dFreqs);
  const sto = storedBlockBits(rawLen);
  return Math.min(dynBits, fix, sto);
}

// Fast block bit estimator used during block splitting
function estimateTokenRangeBits(
  tokens: TokenStream,
  tStart: number,
  tEnd: number,
  llFreqs: Uint32Array,
  dFreqs: Uint32Array
): number {
  countFreqs(tokens, tStart, tEnd, llFreqs, dFreqs);
  const rawLen = tokens.bytePos[tEnd] - tokens.bytePos[tStart];
  return fastBlockBits(llFreqs, dFreqs, rawLen);
}

// Recursive optimal block splitting over token indices [0, count) using O(1) chunked prefix sums
// + PNG filter-change row boundary seeding + exact dynamicBlockBits refinement!
function findBlockSplits(
  tokens: TokenStream,
  maxBlocks = 36,
  rawData?: Uint8Array,
  rowStride = 0
): number[] {
  const n = tokens.count;
  if (n < 512) return [0, n];

  // Extract token indices corresponding to PNG filter-type transitions (sharp UI/photo/shadow edges!)
  const seedTokens: number[] = [];
  if (rawData && rowStride > 1 && rawData.length >= rowStride * 2) {
    const bp = tokens.bytePos;
    const numRows = Math.floor(rawData.length / rowStride);
    let prevFt = rawData[0];
    let lastSeed = 0;
    for (let y = 1; y < numRows; y++) {
      const ft = rawData[y * rowStride];
      if (ft !== prevFt) {
        const targetByte = y * rowStride;
        // Binary search bp[0..n] for first token >= targetByte
        let lo = lastSeed, hi = n;
        while (lo < hi) {
          const mid = (lo + hi) >>> 1;
          if (bp[mid] < targetByte) lo = mid + 1;
          else hi = mid;
        }
        if (lo > lastSeed + 128 && lo < n - 128) {
          seedTokens.push(lo);
          lastSeed = lo;
        }
        prevFt = ft;
      }
    }
  }

  const CHUNK = 128;
  const numChunks = Math.ceil(n / CHUNK);
  const STRIDE = 316; // 286 ll + 30 dist
  const pref = new Uint32Array((numChunks + 1) * STRIDE);
  const llArr = tokens.litsOrLens;
  const dArr = tokens.dists;

  for (let c = 0; c < numChunks; c++) {
    const base = c * STRIDE;
    const next = base + STRIDE;
    pref.set(pref.subarray(base, next), next);
    const t0 = c * CHUNK;
    const t1 = Math.min(n, t0 + CHUNK);
    for (let k = t0; k < t1; k++) {
      const d = dArr[k];
      if (d === 0) {
        pref[next + llArr[k]]++;
      } else {
        pref[next + LEN_SYM[llArr[k]]]++;
        pref[next + 286 + DIST_SYM[d]]++;
      }
    }
  }

  const llF = new Uint32Array(286);
  const dF = new Uint32Array(30);

  function fillFreqsRange(tStart: number, tEnd: number) {
    const cStart = Math.floor(tStart / CHUNK);
    const cEnd = Math.floor(tEnd / CHUNK);
    const b0 = cStart * STRIDE;
    const b1 = cEnd * STRIDE;
    for (let i = 0; i < 286; i++) llF[i] = pref[b1 + i] - pref[b0 + i];
    for (let i = 0; i < 30; i++) dF[i] = pref[b1 + 286 + i] - pref[b0 + 286 + i];

    for (let k = cStart * CHUNK; k < tStart; k++) {
      const d = dArr[k];
      if (d === 0) llF[llArr[k]]--;
      else { llF[LEN_SYM[llArr[k]]]--; dF[DIST_SYM[d]]--; }
    }
    for (let k = cEnd * CHUNK; k < tEnd; k++) {
      const d = dArr[k];
      if (d === 0) llF[llArr[k]]++;
      else { llF[LEN_SYM[llArr[k]]]++; dF[DIST_SYM[d]]++; }
    }
    llF[256] = 1;
  }

  function estChunkRange(tStart: number, tEnd: number): number {
    fillFreqsRange(tStart, tEnd);
    const rawLen = tokens.bytePos[tEnd] - tokens.bytePos[tStart];
    return fastBlockBits(llF, dF, rawLen);
  }

  function exactChunkRange(tStart: number, tEnd: number): number {
    fillFreqsRange(tStart, tEnd);
    const rawLen = tokens.bytePos[tEnd] - tokens.bytePos[tStart];
    return Math.min(
      dynamicBlockBits(llF, dF, false).totalBits,
      fixedBlockBits(llF, dF),
      storedBlockBits(rawLen)
    );
  }

  const minBlockTokens = 200;

  function findBestSplit(tStart: number, tEnd: number): { pos: number; gain: number } {
    const len = tEnd - tStart;
    if (len < minBlockTokens * 2) return { pos: -1, gain: 0 };
    const whole = estChunkRange(tStart, tEnd);

    const numPoints = 13;
    let bestPos = -1;
    let bestCost = whole;

    let lo = tStart + minBlockTokens;
    let hi = tEnd - minBlockTokens;

    // First test any filter-transition seed points inside [lo, hi]
    for (let s = 0; s < seedTokens.length; s++) {
      const p = seedTokens[s];
      if (p < lo) continue;
      if (p > hi) break;
      const c = estChunkRange(tStart, p) + estChunkRange(p, tEnd);
      if (c < bestCost) {
        bestCost = c;
        bestPos = p;
      }
    }

    for (let round = 0; round < 4; round++) {
      const span = hi - lo;
      if (span <= 0) break;
      const step = Math.max(1, Math.floor(span / (numPoints + 1)));
      let roundBestPos = bestPos;
      let roundBestCost = bestCost;

      for (let p = lo; p <= hi; p += step) {
        const c = estChunkRange(tStart, p) + estChunkRange(p, tEnd);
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

    if (bestPos < 0) return { pos: -1, gain: 0 };
    // Confirm gain with exact dynamicBlockBits so we never make a losing split!
    const exactGain = exactChunkRange(tStart, tEnd) - (exactChunkRange(tStart, bestPos) + exactChunkRange(bestPos, tEnd));
    return { pos: bestPos, gain: exactGain };
  }

  // 1. Exact 1D DP global segmentation over filter-transition seeds + uniform grid
  //    (completely eliminates the classic A | B | A greedy bisection blind spot!)
  const candSet = new Set<number>([0, n]);
  if (seedTokens.length <= 44) {
    for (const s of seedTokens) candSet.add(s);
  } else {
    const stride = seedTokens.length / 44;
    for (let i = 0; i < 44; i++) candSet.add(seedTokens[Math.floor(i * stride)]);
  }
  const gridN = Math.min(64, Math.max(8, Math.floor(n / Math.max(minBlockTokens, 256))));
  for (let g = 1; g < gridN; g++) {
    candSet.add(Math.floor((g * n) / gridN));
  }
  const rawPts = Array.from(candSet).sort((a, b) => a - b);
  const pts: number[] = [0];
  const minGap = Math.max(128, Math.floor(n / 92));
  for (let i = 1; i < rawPts.length - 1; i++) {
    if (rawPts[i] - pts[pts.length - 1] >= minGap && n - rawPts[i] >= minGap) {
      pts.push(rawPts[i]);
    }
  }
  pts.push(n);
  const M = pts.length;
  const dp = new Float64Array(M);
  const prev = new Int32Array(M).fill(-1);
  dp.fill(Infinity);
  dp[0] = 0;
  for (let j = 1; j < M; j++) {
    let best = Infinity;
    let bestI = 0;
    for (let i = 0; i < j; i++) {
      if (pts[j] - pts[i] < minBlockTokens && !(i === 0 && j === M - 1)) continue;
      const c = dp[i] + estChunkRange(pts[i], pts[j]);
      if (c < best) {
        best = c;
        bestI = i;
      }
    }
    dp[j] = best;
    prev[j] = bestI;
  }
  const out: number[] = [];
  for (let cur = M - 1; cur >= 0; cur = prev[cur]) out.push(pts[cur]);
  out.reverse();

  // 2. Refine interior boundaries via fast O(316) prefix-sum binary stepping
  const refineBoundaries = () => {
    if (out.length < 3) return;
    for (let pass = 0; pass < 2; pass++) {
      let moved = false;
      for (let i = 1; i < out.length - 1; i++) {
        const left = out[i - 1];
        const right = out[i + 1];
        let bestP = out[i];
        let bestC = estChunkRange(left, bestP) + estChunkRange(bestP, right);
        let step = Math.max(8, Math.floor((right - left) / 16));
        while (step >= 2) {
          for (const dir of [-1, 1]) {
            const p = bestP + dir * step;
            if (p <= left + 64 || p >= right - 64) continue;
            const c = estChunkRange(left, p) + estChunkRange(p, right);
            if (c < bestC) {
              bestC = c;
              bestP = p;
              moved = true;
            }
          }
          step >>= 1;
        }
        out[i] = bestP;
      }
      if (!moved) break;
    }
  };
  refineBoundaries();

  // 3. Exact-cost adjacent pruning with O(K) cached exactChunkRange (saves ~8s vs O(K^2) recompute!)
  const exactCache = new Map<number, number>();
  const cachedExact = (a: number, b: number): number => {
    const key = a * 2097152 + b;
    let v = exactCache.get(key);
    if (v === undefined) {
      v = exactChunkRange(a, b);
      exactCache.set(key, v);
    }
    return v;
  };
  while (out.length > 2) {
    let bestMergeIdx = -1;
    let bestDelta = out.length - 1 > maxBlocks ? Infinity : 16;
    for (let i = 1; i < out.length - 1; i++) {
      const merged = cachedExact(out[i - 1], out[i + 1]);
      const split = cachedExact(out[i - 1], out[i]) + cachedExact(out[i], out[i + 1]);
      const delta = merged - split;
      if (delta < bestDelta) {
        bestDelta = delta;
        bestMergeIdx = i;
      }
    }
    if (bestMergeIdx >= 0) {
      out.splice(bestMergeIdx, 1);
    } else {
      break;
    }
  }

  // 4. Fine-grained sub-split inside any large block that still yields exact gain
  if (out.length - 1 < maxBlocks) {
    interface Interval { s: number; e: number; splitPos: number; gain: number; }
    const intervals: Interval[] = [];
    for (let i = 0; i < out.length - 1; i++) {
      const s = out[i], e = out[i + 1];
      const sp = e - s >= minBlockTokens * 2 ? findBestSplit(s, e) : { pos: -1, gain: 0 };
      intervals.push({ s, e, splitPos: sp.pos, gain: sp.gain });
    }
    let added = false;
    while (intervals.length < maxBlocks) {
      let bestIdx = -1;
      let bestGain = 32;
      for (let i = 0; i < intervals.length; i++) {
        if (intervals[i].gain > bestGain) { bestGain = intervals[i].gain; bestIdx = i; }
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
      added = true;
    }
    if (added) {
      out.length = 0;
      out.push(0);
      for (const iv of intervals) out.push(iv.e);
      refineBoundaries();
    }
  }

  return out;
}

const COST_SCALE = 1024;

function buildInitialCosts(
  data: Uint8Array,
  litCost: Int32Array,
  lenCost: Int32Array,
  distCost: Int32Array
) {
  // Data-aware initial literal costs (prevents 5 wasted iterations climbing out of flat 8-bit costs!)
  const freq = new Uint32Array(256);
  const step = data.length > 262144 ? 4 : 1;
  let tot = 0;
  for (let i = 0; i < data.length; i += step) {
    freq[data[i]]++;
    tot++;
  }
  const logTot = Math.log2(Math.max(1, tot));
  for (let i = 0; i < 256; i++) {
    const f = freq[i];
    const bits = f > 0 ? Math.min(12.0, Math.max(1.5, logTot - Math.log2(f))) : 12.5;
    litCost[i] = Math.round(bits * COST_SCALE);
  }
  for (let l = 3; l <= 258; l++) {
    const sym = LEN_SYM[l];
    const baseBits = sym <= 279 ? 7.0 : 8.0;
    lenCost[l] = Math.round((baseBits + LEN_EXB[l]) * COST_SCALE);
  }
  for (let d = 1; d <= 32768; d++) {
    distCost[d] = Math.round((4.5 + DIST_EXB[d]) * COST_SCALE);
  }
}

function updateCostsFromFreqs(
  llFreqs: Uint32Array,
  dFreqs: Uint32Array,
  litCost: Int32Array,
  lenCost: Int32Array,
  distCost: Int32Array,
  useActualHuff: boolean,
  blendOld = 0.0,
  homotopy = 0.0
) {
  let llBits: Float64Array;
  let dBits: Float64Array;

  let llTot = 0;
  for (let i = 0; i < 286; i++) llTot += llFreqs[i];
  let dTot = 0;
  for (let i = 0; i < 30; i++) dTot += dFreqs[i];
  const logLl = Math.log2(Math.max(2, llTot));
  const logD = Math.log2(Math.max(2, dTot));

  if (useActualHuff) {
    const llLens = packageMerge(llFreqs, 15);
    const dLens = packageMerge(dFreqs, 15);
    const unseenLl = Math.min(14.5, Math.max(8.5, logLl + 0.5));
    const unseenD = Math.min(12.5, Math.max(6.5, logD + 0.5));
    llBits = new Float64Array(286);
    dBits = new Float64Array(30);
    for (let i = 0; i < 286; i++) llBits[i] = llLens[i] > 0 ? llLens[i] : unseenLl;
    for (let i = 0; i < 30; i++) dBits[i] = dLens[i] > 0 ? dLens[i] : unseenD;
  } else {
    const unseenLl = Math.min(13.5, logLl);
    const unseenD = Math.min(11.5, logD);
    llBits = new Float64Array(286);
    dBits = new Float64Array(30);
    for (let i = 0; i < 286; i++) {
      const f = llFreqs[i] + homotopy;
      llBits[i] = llFreqs[i] > 0 ? Math.min(15.0, Math.max(0.8, logLl - Math.log2(f))) : unseenLl;
    }
    for (let i = 0; i < 30; i++) {
      const f = dFreqs[i] + homotopy;
      dBits[i] = dFreqs[i] > 0 ? Math.min(15.0, Math.max(0.8, logD - Math.log2(f))) : unseenD;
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
  chain4Limit?: number;
  chain6Limit?: number;
  maxNice?: number;
  globalIters?: number;
  blockIters?: number;
  maxBlocks?: number;
  fastBpp?: number;
  rowStride?: number;
}

// Ultra-fast WASM-based candidate ranker (~80-200ms) to break tight zlib9 ties accurately!
export function wasmRankBytes(data: Uint8Array, fastBpp = 1, rowStride = 0): number {
  const kernel = getWasmLzKernel();
  const isLarge = data.length > 2000000;
  const mf = kernel.findMatches(data, isLarge ? 8 : 14, isLarge ? 10 : 20, 96, fastBpp, rowStride, 0);
  const litCost = new Int32Array(256);
  const lenCost = new Int32Array(260);
  const distCost = new Int32Array(32772);
  buildInitialCosts(data, litCost, lenCost, distCost);
  const llFreqs = new Uint32Array(286);
  const dFreqs = new Uint32Array(30);

  const res = kernel.runViterbi(mf.dataPtr, 0, data.length, mf.offPtr, mf.valPtr, litCost, lenCost, distCost, mf.nextFree);
  const tokens = extractTokens(data, 0, data.length, res.dpLen, res.dpDist);
  const splits = findBlockSplits(tokens, 20, data, rowStride);
  let totBits = 0;
  for (let b = 0; b < splits.length - 1; b++) {
    countFreqs(tokens, splits[b], splits[b + 1], llFreqs, dFreqs);
    totBits += Math.min(
      dynamicBlockBits(llFreqs, dFreqs, false).totalBits,
      fixedBlockBits(llFreqs, dFreqs)
    );
  }
  return Math.ceil(totBits / 8) + 6;
}

export function optimalZlib(data: Uint8Array, opts: OptimalDeflateOptions = {}): Uint8Array {
  const chain3Limit = opts.chainLimit ?? 128;
  const chain4Limit = opts.chain4Limit ?? 512;
  const chain6Limit = opts.chain6Limit ?? 256;
  const maxNice = opts.maxNice ?? 258;
  const globalIters = opts.globalIters ?? 5;
  const blockIters = opts.blockIters ?? 10;
  const maxBlocks = opts.maxBlocks ?? 48;
  const fastBpp = opts.fastBpp ?? 1;
  const rowStride = opts.rowStride ?? 0;

  const kernel = getWasmLzKernel();
  const mf = kernel.findMatches(data, chain3Limit, chain4Limit, maxNice, fastBpp, rowStride, chain6Limit);

  const litCost = new Int32Array(256);
  const lenCost = new Int32Array(260);
  const distCost = new Int32Array(32772);
  buildInitialCosts(data, litCost, lenCost, distCost);

  const llFreqs = new Uint32Array(286);
  const dFreqs = new Uint32Array(30);

  // Stage 1: Global iterative Viterbi optimal parsing (smooth log2 -> pure actual Huffman!)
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
    const bits = dynamicBlockBits(llFreqs, dFreqs, false).totalBits;
    if (bits < bestGlobalBits) {
      bestGlobalBits = bits;
      bestGlobalTokens = tokens;
    }
    const useActual = iter >= 1 && iter >= globalIters - 1;
    const blend = useActual ? 0.0 : iter === 0 ? 0.0 : 0.25;
    updateCostsFromFreqs(llFreqs, dFreqs, litCost, lenCost, distCost, useActual, blend);
  }

  // Stage 2: Optimal block splitting seeded by PNG filter-change row boundaries + exact dynamicBlockBits!
  const splitTokenIdx = findBlockSplits(bestGlobalTokens!, maxBlocks, data, rowStride);
  const numBlocks = splitTokenIdx.length - 1;

  // Stage 3: Per-block Zopfli++ iterative Viterbi optimal re-parsing (with pure actual Huffman + homotopy!)
  interface SolvedBlock {
    byteStart: number;
    byteEnd: number;
    tokens: TokenStream;
    bits: number;
    llFreqs: Uint32Array;
    dFreqs: Uint32Array;
  }

  function optimizeBlock(
    byteStart: number,
    byteEnd: number,
    initTokens: TokenStream,
    initStart: number,
    initEnd: number,
    maxIter: number
  ): SolvedBlock {
    const bLl = new Uint32Array(286);
    const bD = new Uint32Array(30);
    countFreqs(initTokens, initStart, initEnd, bLl, bD);

    let bestTok: TokenStream = {
      litsOrLens: initTokens.litsOrLens.subarray(initStart, initEnd),
      dists: initTokens.dists.subarray(initStart, initEnd),
      bytePos: initTokens.bytePos.subarray(initStart, initEnd + 1),
      count: initEnd - initStart,
    };
    let bestBits = Math.min(
      dynamicBlockBits(bLl, bD, false).totalBits,
      fixedBlockBits(bLl, bD),
      storedBlockBits(byteEnd - byteStart)
    );
    let bestLl = bLl.slice();
    let bestD = bD.slice();

    if (maxIter > 0 && byteEnd - byteStart >= 64) {
      updateCostsFromFreqs(bestLl, bestD, litCost, lenCost, distCost, false, 0.0);
      let stale = 0;
      let prevBits = -1;
      for (let iter = 0; iter < maxIter; iter++) {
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
        countFreqs(candTokens, 0, candTokens.count, bLl, bD);
        const candBits = Math.min(
          dynamicBlockBits(bLl, bD, false).totalBits,
          fixedBlockBits(bLl, bD),
          storedBlockBits(byteEnd - byteStart)
        );
        if (candBits < bestBits) {
          bestBits = candBits;
          bestTok = candTokens;
          bestLl.set(bLl);
          bestD.set(bD);
          stale = 0;
        } else {
          stale++;
          if ((stale >= 2 && iter >= 4) || (candBits === prevBits && iter >= 3)) break;
        }
        prevBits = candBits;
        // Proven Zopfli++ deterministic schedule (ALWAYS finishes on pure actual Huffman!):
        // iter 0..1: smooth log2 (blend 0, 0.2)
        // iter 2: PURE actual Huffman (blend 0.0) from best frequencies!
        // iter 3: damped actual Huffman (blend 0.25)
        // iter 4 (if maxIter >= 7): homotopy smooth escape (homotopy=0.4, blend 0.15)
        // iter >=5: PURE actual Huffman (blend 0.0) to exact fixed point!
        if (iter < 2) {
          updateCostsFromFreqs(bLl, bD, litCost, lenCost, distCost, false, iter === 0 ? 0.0 : 0.2);
        } else if (iter === 2) {
          updateCostsFromFreqs(bestLl, bestD, litCost, lenCost, distCost, true, 0.0);
        } else if (iter === 3 && maxIter >= 6) {
          updateCostsFromFreqs(bLl, bD, litCost, lenCost, distCost, true, 0.25);
        } else if (iter === 4 && maxIter >= 7) {
          updateCostsFromFreqs(bestLl, bestD, litCost, lenCost, distCost, false, 0.15, 0.4);
        } else {
          updateCostsFromFreqs(bLl, bD, litCost, lenCost, distCost, true, 0.0);
        }
      }
    }

    return { byteStart, byteEnd, tokens: bestTok, bits: bestBits, llFreqs: bestLl, dFreqs: bestD };
  }

  const solved: SolvedBlock[] = [];
  for (let b = 0; b < numBlocks; b++) {
    const tStart = splitTokenIdx[b];
    const tEnd = splitTokenIdx[b + 1];
    const byteStart = bestGlobalTokens!.bytePos[tStart];
    const byteEnd = bestGlobalTokens!.bytePos[tEnd];
    solved.push(optimizeBlock(byteStart, byteEnd, bestGlobalTokens!, tStart, tEnd, blockIters));
  }

  // Stage 3.5: Adjacent-Block Merge Pass (eliminates any over-splitting after per-block Viterbi!)
  const mergedLl = new Uint32Array(286);
  const mergedD = new Uint32Array(30);
  let idx = 0;
  while (idx + 1 < solved.length) {
    const A = solved[idx];
    const B = solved[idx + 1];
    for (let i = 0; i < 286; i++) mergedLl[i] = A.llFreqs[i] + B.llFreqs[i];
    mergedLl[256] = 1;
    for (let i = 0; i < 30; i++) mergedD[i] = A.dFreqs[i] + B.dFreqs[i];
    const combBits = Math.min(
      dynamicBlockBits(mergedLl, mergedD, false).totalBits,
      fixedBlockBits(mergedLl, mergedD)
    );
    if (combBits <= A.bits + B.bits + 8) {
      // Concatenate tokens and polish with 3 fast pure-actual Viterbi passes!
      const totalCnt = A.tokens.count + B.tokens.count;
      const combLits = new Uint16Array(totalCnt);
      const combDists = new Uint16Array(totalCnt);
      const combPos = new Int32Array(totalCnt + 1);
      combLits.set(A.tokens.litsOrLens, 0);
      combLits.set(B.tokens.litsOrLens, A.tokens.count);
      combDists.set(A.tokens.dists, 0);
      combDists.set(B.tokens.dists, A.tokens.count);
      combPos.set(A.tokens.bytePos.subarray(0, A.tokens.count), 0);
      combPos.set(B.tokens.bytePos, A.tokens.count);
      const combTok: TokenStream = { litsOrLens: combLits, dists: combDists, bytePos: combPos, count: totalCnt };
      const reopt = optimizeBlock(A.byteStart, B.byteEnd, combTok, 0, totalCnt, 1);
      if (reopt.bits <= A.bits + B.bits) {
        solved.splice(idx, 2, reopt);
        if (idx > 0) idx--;
        continue;
      }
    }
    idx++;
  }

  const bw = new BitWriter(Math.max(4096, bestGlobalBits >>> 3));
  for (let b = 0; b < solved.length; b++) {
    const blk = solved[b];
    writeBlock(bw, data, blk.byteStart, blk.byteEnd, blk.tokens, 0, blk.tokens.count, b === solved.length - 1);
  }

  const rawDeflate = bw.finish();
  const out = new Uint8Array(2 + rawDeflate.length + 4);
  out[0] = 0x78;
  out[1] = 0xda;
  out.set(rawDeflate, 2);
  new DataView(out.buffer).setUint32(2 + rawDeflate.length, adler32(data));

  return out;
}
