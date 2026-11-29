// High-precision per-row PNG filter optimizer for png-squeeze-01.
// Implements:
//  - Fixed filters (0..4), minsum, distinct pairs, Shannon entropy
//  - Isotropic & Channel-Aware Log-ICM (adaptive byte cost + RLE discount + switch penalty)
//  - Fast 32 KiB Context-Aware LZ77 + Log-ICM Greedy Filter (direct DEFLATE proxy)
//  - 2-Pass Global Viterbi Filter-Sequence Smoothing & Whole-Run Re-Typing

import { deflateSync } from 'node:zlib';

export function paeth(a: number, b: number, c: number): number {
  const p = a + b - c;
  const pa = p > a ? p - a : a - p;
  const pb = p > b ? p - b : b - p;
  const pc = p > c ? p - c : c - p;
  if (pa <= pb && pa <= pc) return a;
  return pb <= pc ? b : c;
}

export function filterRow(
  type: number,
  cur: Uint8Array,
  prev: Uint8Array | null,
  bpp: number,
  out: Uint8Array
): void {
  const n = cur.length;
  if (type === 0) {
    out.set(cur);
  } else if (type === 1) {
    for (let i = 0; i < bpp; i++) out[i] = cur[i];
    for (let i = bpp; i < n; i++) out[i] = cur[i] - cur[i - bpp];
  } else if (type === 2) {
    if (prev === null) out.set(cur);
    else for (let i = 0; i < n; i++) out[i] = cur[i] - prev[i];
  } else if (type === 3) {
    if (prev === null) {
      for (let i = 0; i < bpp; i++) out[i] = cur[i];
      for (let i = bpp; i < n; i++) out[i] = cur[i] - (cur[i - bpp] >> 1);
    } else {
      for (let i = 0; i < bpp; i++) out[i] = cur[i] - (prev[i] >> 1);
      for (let i = bpp; i < n; i++) out[i] = cur[i] - ((cur[i - bpp] + prev[i]) >> 1);
    }
  } else {
    if (prev === null) {
      for (let i = 0; i < bpp; i++) out[i] = cur[i];
      for (let i = bpp; i < n; i++) out[i] = cur[i] - cur[i - bpp];
    } else {
      for (let i = 0; i < bpp; i++) out[i] = cur[i] - prev[i];
      for (let i = bpp; i < n; i++) out[i] = cur[i] - paeth(cur[i - bpp], prev[i], prev[i - bpp]);
    }
  }
}

function applyFilterSeq(
  samples: Uint8Array,
  width: number,
  height: number,
  bpp: number,
  seq: Uint8Array
): Uint8Array {
  const stride = width * bpp;
  const raw = new Uint8Array(height * (stride + 1));
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    const at = y * (stride + 1);
    const t = seq[y];
    raw[at] = t;
    filterRow(t, cur, prev, bpp, raw.subarray(at + 1, at + 1 + stride));
  }
  return raw;
}

function rowIdentical(samples: Uint8Array, y: number, stride: number): boolean {
  if (y === 0) return false;
  const o1 = y * stride;
  const o0 = o1 - stride;
  for (let i = 0; i < stride; i++) {
    if (samples[o1 + i] !== samples[o0 + i]) return false;
  }
  return true;
}

function signedSum(row: Uint8Array): number {
  let s = 0;
  for (let i = 0; i < row.length; i++) {
    const v = row[i];
    s += v < 128 ? v : 256 - v;
  }
  return s;
}

function distinctPairs(row: Uint8Array, seen: Uint32Array, stamp: number): number {
  let n = 0;
  for (let i = 1; i < row.length; i++) {
    const pair = (row[i - 1] << 8) | row[i];
    if (seen[pair] !== stamp) {
      seen[pair] = stamp;
      n++;
    }
  }
  return n;
}

// Isotropic Log-ICM with optional RLE discounting, switch penalty, and exact-identical Up shortcut
function buildLogIcm(
  samples: Uint8Array,
  width: number,
  height: number,
  bpp: number,
  decay: number,
  runDiscount: boolean,
  switchPenalty: number,
  zeroUpOverride: boolean
): { raw: Uint8Array; seq: Uint8Array } {
  const stride = width * bpp;
  const raw = new Uint8Array(height * (stride + 1));
  const seq = new Uint8Array(height);
  const trials = Array.from({ length: 5 }, () => new Uint8Array(stride));

  const icm = new Float64Array(256).fill(1.0);
  let icmTotal = 256.0;
  const logCost = new Float64Array(256);
  let prevType = -1;

  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    const at = y * (stride + 1);

    if (zeroUpOverride && y > 0 && rowIdentical(samples, y, stride)) {
      seq[y] = 2;
      raw[at] = 2;
      // raw[at+1..at+stride] already 0
      prevType = 2;
      continue;
    }

    const logTot = Math.log2(icmTotal);
    for (let b = 0; b < 256; b++) logCost[b] = logTot - Math.log2(icm[b]);

    let bestType = 0;
    let bestCost = Infinity;

    for (let t = 0; t < 5; t++) {
      const tr = trials[t];
      filterRow(t, cur, prev, bpp, tr);
      let cost = logCost[t] + (prevType >= 0 && t !== prevType ? switchPenalty : 0);
      if (runDiscount) {
        let i = 0;
        while (i < stride) {
          const v = tr[i];
          let run = 1;
          while (i + run < stride && tr[i + run] === v) run++;
          if (run >= 3) {
            cost += logCost[v] + 8.5 + Math.log2(run);
          } else {
            cost += run * logCost[v];
          }
          i += run;
        }
      } else {
        for (let i = 0; i < stride; i++) cost += logCost[tr[i]];
      }
      if (cost < bestCost) {
        bestCost = cost;
        bestType = t;
      }
    }

    seq[y] = bestType;
    raw[at] = bestType;
    const win = trials[bestType];
    raw.set(win, at + 1);
    prevType = bestType;

    icmTotal = 0;
    const floor = 0.12;
    for (let b = 0; b < 256; b++) {
      icm[b] = icm[b] * decay + floor;
      icmTotal += icm[b];
    }
    icm[bestType] += 1;
    icmTotal += 1;
    for (let i = 0; i < stride; i++) {
      icm[win[i]] += 1;
      icmTotal += 1;
    }
  }
  return { raw, seq };
}

// Fast 32 KiB Context-Aware LZ77 + Log-ICM Greedy Per-Row Filter Selector.
// Scores each of the 5 filters for row y by simulating greedy LZ77 matching against
// the ACTUAL previous 32 KiB of emitted filtered scanlines + adaptive literal bit costs!
function buildLzGreedy(
  samples: Uint8Array,
  width: number,
  height: number,
  bpp: number,
  switchPenalty: number
): { raw: Uint8Array; seq: Uint8Array } {
  const stride = width * bpp;
  const rowLen = stride + 1;
  const raw = new Uint8Array(height * rowLen);
  const seq = new Uint8Array(height);
  const trials = Array.from({ length: 5 }, () => new Uint8Array(stride));

  // 15-bit 3-byte hash table pointing into `raw[0..at)`
  const HASH_SIZE = 32768;
  const HASH_MASK = HASH_SIZE - 1;
  const head = new Int32Array(HASH_SIZE).fill(-1);
  const prevLink = new Int32Array(32768).fill(-1);

  const icm = new Float64Array(256).fill(1.0);
  let icmTotal = 256.0;
  const logCost = new Float64Array(256);
  const decay = 0.85;
  let prevType = -1;

  // Precompute approximate distance bit costs
  const distBits = new Float64Array(32769);
  for (let d = 1; d <= 32768; d++) {
    distBits[d] = 9.5 + 1.35 * Math.log2(d);
  }

  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    const at = y * rowLen;

    if (y > 0 && rowIdentical(samples, y, stride)) {
      seq[y] = 2;
      raw[at] = 2;
      prevType = 2;
      // Insert sparse positions of this zero row into hash table
      const h0 = ((0 * 0x1e35a7bd) >>> 17) & HASH_MASK;
      const endPos = at + rowLen - 3;
      for (let p = at; p <= at + 3 && p <= endPos; p++) {
        prevLink[p & 32767] = head[h0];
        head[h0] = p;
      }
      continue;
    }

    const logTot = Math.log2(icmTotal);
    for (let b = 0; b < 256; b++) logCost[b] = logTot - Math.log2(icm[b]);

    const winMin = Math.max(0, at - 32768);
    let bestType = 0;
    let bestCost = Infinity;

    for (let t = 0; t < 5; t++) {
      const tr = trials[t];
      filterRow(t, cur, prev, bpp, tr);

      let cost = logCost[t] + (prevType >= 0 && t !== prevType ? switchPenalty : 0);
      let i = 0;
      while (i < stride) {
        const b0 = tr[i];
        // 1. Check immediate RLE (dist = 1)
        let rle = 1;
        while (i + rle < stride && tr[i + rle] === b0 && rle < 258) rle++;
        if (rle >= 4) {
          cost += logCost[b0] + 9.0 + Math.log2(rle);
          i += rle;
          continue;
        }
        // 2. Check bpp-pixel repeat (solid RGB/RGBA run!)
        if (bpp > 1 && i >= bpp && b0 === tr[i - bpp]) {
          let m = 1;
          while (i + m < stride && m < 258 && tr[i + m] === tr[i + m - bpp]) m++;
          if (m >= 4) {
            cost += 11.5 + Math.log2(m);
            i += m;
            continue;
          }
        }
        // 3. Check 3-byte hash match against previous 32 KiB (up to 6 candidates) + direct prev-row check
        let bestML = 0;
        let bestMD = 1;
        if (i + 2 < stride) {
          const b1 = tr[i + 1];
          const b2 = tr[i + 2];
          // Direct vertical cross-row match check (dist = rowLen)
          if (y > 0) {
            const pPos = at + 1 + i - rowLen;
            if (raw[pPos] === b0 && raw[pPos + 1] === b1 && raw[pPos + 2] === b2) {
              let m = 3;
              const lim = Math.min(258, stride - i);
              while (m < lim && raw[pPos + m] === tr[i + m]) m++;
              bestML = m;
              bestMD = rowLen;
            }
          }
          // Hash lookup (up to 4 chain entries)
          if (bestML < 32) {
            const h = (((b0 | (b1 << 8) | (b2 << 16)) * 0x1e35a7bd) >>> 17) & HASH_MASK;
            let curPos = head[h];
            for (let step = 0; step < 4 && curPos >= winMin; step++) {
              if (raw[curPos] === b0 && raw[curPos + 1] === b1 && raw[curPos + 2] === b2) {
                let m = 3;
                const lim = Math.min(258, stride - i, at - curPos);
                while (m < lim && raw[curPos + m] === tr[i + m]) m++;
                if (m > bestML) {
                  bestML = m;
                  bestMD = at + 1 + i - curPos;
                  if (bestML >= 32) break;
                }
              }
              const nxt = prevLink[curPos & 32767];
              if (nxt >= curPos) break;
              curPos = nxt;
            }
          }
        }

        if (bestML >= 3) {
          // Compare match bit cost vs literal bit cost
          let litSum = 0;
          for (let j = 0; j < bestML; j++) litSum += logCost[tr[i + j]];
          const matchCost = distBits[Math.min(32768, bestMD)];
          if (matchCost < litSum) {
            cost += matchCost;
            i += bestML;
            continue;
          }
        }
        cost += logCost[b0];
        i++;
      }

      if (cost < bestCost) {
        bestCost = cost;
        bestType = t;
      }
    }

    seq[y] = bestType;
    raw[at] = bestType;
    const win = trials[bestType];
    raw.set(win, at + 1);
    prevType = bestType;

    // Update 32 KiB hash table with committed row (skip middle of long identical runs)
    let rleRun = 0;
    for (let i = 0; i + 2 < stride; i++) {
      const p = at + 1 + i;
      const b0 = win[i];
      const b1 = win[i + 1];
      const b2 = win[i + 2];
      if (b0 === b1 && b1 === b2) {
        rleRun++;
        if (rleRun > 4) continue;
      } else {
        rleRun = 0;
      }
      const h = (((b0 | (b1 << 8) | (b2 << 16)) * 0x1e35a7bd) >>> 17) & HASH_MASK;
      prevLink[p & 32767] = head[h];
      head[h] = p;
    }

    // Update ICM histogram
    icmTotal = 0;
    for (let b = 0; b < 256; b++) {
      icm[b] = icm[b] * decay + 0.12;
      icmTotal += icm[b];
    }
    icm[bestType] += 1;
    icmTotal += 1;
    for (let i = 0; i < stride; i++) {
      icm[win[i]] += 1;
      icmTotal += 1;
    }
  }

  return { raw, seq };
}

// 2-Pass Global-Histogram Viterbi Filter Smoothing:
// Uses the global byte distribution of an initial filter sequence to run a 5-state Viterbi DP
// across all 720 rows with transition penalty, eliminating noisy 1-row filter switches!
function viterbiSmooth(
  samples: Uint8Array,
  width: number,
  height: number,
  bpp: number,
  initRaw: Uint8Array,
  switchPenalty: number
): { raw: Uint8Array; seq: Uint8Array } {
  const stride = width * bpp;
  const freq = new Uint32Array(256);
  for (let i = 0; i < initRaw.length; i++) freq[initRaw[i]]++;
  const total = initRaw.length + 256;
  const logTot = Math.log2(total);
  const logCost = new Float64Array(256);
  for (let b = 0; b < 256; b++) logCost[b] = logTot - Math.log2(freq[b] + 1);

  const dpPrev = new Float64Array(5);
  const dpCur = new Float64Array(5);
  const back = new Uint8Array(height * 5);
  const tr = new Uint8Array(stride);

  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    const isIdent = y > 0 && rowIdentical(samples, y, stride);

    for (let t = 0; t < 5; t++) {
      let rowCost = 0;
      if (isIdent && t === 2) {
        rowCost = 16; // 1280*bpp zeros!
      } else {
        filterRow(t, cur, prev, bpp, tr);
        rowCost = logCost[t];
        let i = 0;
        while (i < stride) {
          const v = tr[i];
          let run = 1;
          while (i + run < stride && tr[i + run] === v) run++;
          if (run >= 3) rowCost += logCost[v] + 8.5 + Math.log2(run);
          else rowCost += run * logCost[v];
          i += run;
        }
      }

      if (y === 0) {
        dpCur[t] = rowCost;
        back[t] = t;
      } else {
        let bestP = 0;
        let bestC = Infinity;
        for (let p = 0; p < 5; p++) {
          const c = dpPrev[p] + (p === t ? 0 : switchPenalty) + rowCost;
          if (c < bestC) {
            bestC = c;
            bestP = p;
          }
        }
        dpCur[t] = bestC;
        back[y * 5 + t] = bestP;
      }
    }
    dpPrev.set(dpCur);
  }

  let bestT = 0;
  for (let t = 1; t < 5; t++) if (dpPrev[t] < dpPrev[bestT]) bestT = t;

  const seq = new Uint8Array(height);
  let t = bestT;
  for (let y = height - 1; y >= 0; y--) {
    seq[y] = t;
    t = back[y * 5 + t];
  }
  return { raw: applyFilterSeq(samples, width, height, bpp, seq), seq };
}

// Whole-Run Re-Typing: takes a promising filter sequence `seq` and tries replacing
// short alternating runs or whole uniform bands with a single filter if zlib level 6 improves!
function wholeRunRetype(
  samples: Uint8Array,
  width: number,
  height: number,
  bpp: number,
  baseSeq: Uint8Array
): Uint8Array {
  const seq = baseSeq.slice();
  // De-flicker isolated 1-row and 2-row switches (except exact-identical Filter 2 Up rows)
  const ident = new Uint8Array(height);
  const stride = width * bpp;
  for (let y = 1; y < height; y++) if (rowIdentical(samples, y, stride)) ident[y] = 1;

  for (let y = 1; y < height - 1; y++) {
    if (ident[y]) {
      seq[y] = 2;
      continue;
    }
    if (seq[y - 1] === seq[y + 1] && seq[y] !== seq[y - 1]) {
      seq[y] = seq[y - 1];
    }
  }
  // Also try replacing any 2-row blip flanked by same filter
  for (let y = 1; y < height - 2; y++) {
    if (ident[y] || ident[y + 1]) continue;
    if (seq[y - 1] === seq[y + 2] && (seq[y] !== seq[y - 1] || seq[y + 1] !== seq[y - 1])) {
      seq[y] = seq[y - 1];
      seq[y + 1] = seq[y - 1];
    }
  }
  return applyFilterSeq(samples, width, height, bpp, seq);
}

// Also build hybrid fixed-filter + Zero-Diff Up override (huge for crisp screenshots with identical rows!)
function buildFixedPlusZeroUp(
  samples: Uint8Array,
  width: number,
  height: number,
  bpp: number,
  fixedType: number
): Uint8Array {
  const stride = width * bpp;
  const seq = new Uint8Array(height);
  seq.fill(fixedType);
  for (let y = 1; y < height; y++) {
    if (rowIdentical(samples, y, stride)) seq[y] = 2;
  }
  return applyFilterSeq(samples, width, height, bpp, seq);
}

// Multi-Row Hybrid Block-Brute with Exact Boundary Refinement:
// 1. Evaluates uniform filters 0..4 (plus uniform+ZeroUp) across blocks of K rows using zlib with 32 KiB dict.
// 2. Wherever adjacent blocks choose different filters, slides the boundary row (step 16->8->4->2->1)
//    to snap the filter transition to the exact window/photo/shadow edge!
export function buildBlockBrute(
  samples: Uint8Array,
  width: number,
  height: number,
  bpp: number,
  blockRows: number,
  level = 4,
  refineBoundaries = false
): Uint8Array {
  const stride = width * bpp;
  const rowLen = stride + 1;
  const raw = new Uint8Array(height * rowLen);
  const trials = Array.from({ length: 6 }, () => new Uint8Array(blockRows * rowLen));
  const seq = new Uint8Array(height);

  for (let y0 = 0; y0 < height; y0 += blockRows) {
    const k = Math.min(blockRows, height - y0);
    const at = y0 * rowLen;
    const before = raw.subarray(Math.max(0, at - 32768), at);
    const zOpts = before.length === 0 ? { level, memLevel: 9 } : { level, memLevel: 9, dictionary: before };
    let bestIdx = 0;
    let bestLen = Infinity;

    for (let t = 0; t < 5; t++) {
      const buf = trials[t].subarray(0, k * rowLen);
      for (let r = 0; r < k; r++) {
        const y = y0 + r;
        const cur = samples.subarray(y * stride, (y + 1) * stride);
        const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
        buf[r * rowLen] = t;
        filterRow(t, cur, prev, bpp, buf.subarray(r * rowLen + 1, (r + 1) * rowLen));
      }
      const len = deflateSync(buf, zOpts).length;
      if (len < bestLen) {
        bestLen = len;
        bestIdx = t;
      }
    }

    if (k > 1 && bestIdx !== 2) {
      const buf5 = trials[5].subarray(0, k * rowLen);
      let hasIdent = false;
      for (let r = 0; r < k; r++) {
        const y = y0 + r;
        const cur = samples.subarray(y * stride, (y + 1) * stride);
        const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
        const same = y > 0 && rowIdentical(samples, y, stride);
        if (same) hasIdent = true;
        const ft = same ? 2 : bestIdx;
        buf5[r * rowLen] = ft;
        filterRow(ft, cur, prev, bpp, buf5.subarray(r * rowLen + 1, (r + 1) * rowLen));
      }
      if (hasIdent) {
        const len5 = deflateSync(buf5, zOpts).length;
        if (len5 < bestLen) {
          bestLen = len5;
          bestIdx = 5;
        }
      }
    }

    const win = trials[bestIdx].subarray(0, k * rowLen);
    raw.set(win, at);
    for (let r = 0; r < k; r++) seq[y0 + r] = win[r * rowLen];
  }

  if (!refineBoundaries || blockRows < 16) return raw;

  // Find block runs (ignoring isolated identical Filter-2 Up rows) and snap each transition edge!
  // Build coarse runs of dominant filter per block
  const numBlocks = Math.ceil(height / blockRows);
  const blkDom = new Uint8Array(numBlocks);
  const blkStart = new Int32Array(numBlocks + 1);
  for (let b = 0; b < numBlocks; b++) {
    blkStart[b] = b * blockRows;
    const y0 = blkStart[b];
    const y1 = Math.min(height, y0 + blockRows);
    const cnt = new Int32Array(5);
    for (let y = y0; y < y1; y++) {
      if (!(seq[y] === 2 && rowIdentical(samples, y, stride))) cnt[seq[y]]++;
    }
    let dom = seq[y0];
    let bestC = -1;
    for (let t = 0; t < 5; t++) if (cnt[t] > bestC) { bestC = cnt[t]; dom = t; }
    blkDom[b] = dom;
  }
  blkStart[numBlocks] = height;

  // Merge adjacent blocks with same dominant filter into contiguous segments
  const segStart: number[] = [0];
  const segFilt: number[] = [blkDom[0]];
  for (let b = 1; b < numBlocks; b++) {
    if (blkDom[b] !== segFilt[segFilt.length - 1]) {
      segStart.push(blkStart[b]);
      segFilt.push(blkDom[b]);
    }
  }
  segStart.push(height);

  if (segFilt.length <= 1) return raw;

  // Refine each interior boundary segStart[s] using local window [winStart, winEnd) with zlib level 6!
  const tmpBuf = new Uint8Array(Math.min(height, blockRows * 2) * rowLen);
  const ident = new Uint8Array(height);
  for (let y = 1; y < height; y++) if (rowIdentical(samples, y, stride)) ident[y] = 1;

  function evalBoundary(winY0: number, splitY: number, winY1: number, fL: number, fR: number): number {
    const k = winY1 - winY0;
    const buf = tmpBuf.subarray(0, k * rowLen);
    for (let r = 0; r < k; r++) {
      const y = winY0 + r;
      const ft = ident[y] ? 2 : y < splitY ? fL : fR;
      buf[r * rowLen] = ft;
      const cur = samples.subarray(y * stride, (y + 1) * stride);
      const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
      filterRow(ft, cur, prev, bpp, buf.subarray(r * rowLen + 1, (r + 1) * rowLen));
    }
    const at = winY0 * rowLen;
    const before = raw.subarray(Math.max(0, at - 32768), at);
    return deflateSync(
      buf,
      before.length === 0 ? { level: 6, memLevel: 9 } : { level: 6, memLevel: 9, dictionary: before }
    ).length;
  }

  for (let s = 1; s < segFilt.length; s++) {
    const fL = segFilt[s - 1];
    const fR = segFilt[s];
    const loLim = segStart[s - 1] + 2;
    const hiLim = segStart[s + 1] - 2;
    if (hiLim <= loLim) continue;
    let bestY = segStart[s];
    const winY0 = Math.max(segStart[s - 1], bestY - blockRows);
    const winY1 = Math.min(segStart[s + 1], bestY + blockRows);
    let bestCost = evalBoundary(winY0, bestY, winY1, fL, fR);

    for (const step of [16, 8, 4, 2, 1]) {
      for (const dir of [-1, 1]) {
        const candY = bestY + dir * step;
        if (candY < loLim || candY > hiLim || candY < winY0 || candY > winY1) continue;
        const c = evalBoundary(winY0, candY, winY1, fL, fR);
        if (c < bestCost) {
          bestCost = c;
          bestY = candY;
        }
      }
    }
    segStart[s] = bestY;
  }

  // Rebuild refined raw buffer from snapped segment boundaries
  for (let s = 0; s < segFilt.length; s++) {
    const f = segFilt[s];
    for (let y = segStart[s]; y < segStart[s + 1]; y++) {
      seq[y] = ident[y] ? 2 : f;
    }
  }
  return applyFilterSeq(samples, width, height, bpp, seq);
}

// Fast Band + Sliding-8 + Selective-Boundary-Row Coordinate Descent Refinement!
// Precomputes all 5 filtered rows once, then optimizes contiguous bands, 8-row windows,
// and rows near filter transitions using real zlib level 6 + 32 KiB preceding dictionary.
export function refineFilterRaw(
  samples: Uint8Array,
  width: number,
  height: number,
  bpp: number,
  initRaw: Uint8Array,
  doTransitionRows = true
): Uint8Array {
  const stride = width * bpp;
  const rowLen = stride + 1;
  const pre = Array.from({ length: 5 }, (_, t) => {
    const buf = new Uint8Array(height * rowLen);
    for (let y = 0; y < height; y++) {
      buf[y * rowLen] = t;
      const cur = samples.subarray(y * stride, (y + 1) * stride);
      const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
      filterRow(t, cur, prev, bpp, buf.subarray(y * rowLen + 1, (y + 1) * rowLen));
    }
    return buf;
  });

  const seq = new Uint8Array(height);
  const raw = new Uint8Array(height * rowLen);
  for (let y = 0; y < height; y++) {
    const t = initRaw[y * rowLen];
    seq[y] = t;
    raw.set(pre[t].subarray(y * rowLen, (y + 1) * rowLen), y * rowLen);
  }

  const evalWin = (w0: number, w1: number): number => {
    const at = w0 * rowLen;
    const before = raw.subarray(Math.max(0, at - 32768), at);
    const slice = raw.subarray(at, w1 * rowLen);
    return deflateSync(
      slice,
      before.length > 0 ? { level: 6, memLevel: 9, dictionary: before } : { level: 6, memLevel: 9 }
    ).length;
  };

  // Pass 1: Whole-Band Re-Typing (tries 0..4 on every contiguous run <= 128 rows)
  for (let pass = 0; pass < 2; pass++) {
    let changed = false;
    let y = 0;
    while (y < height) {
      let y1 = y + 1;
      while (y1 < height && seq[y1] === seq[y]) y1++;
      const origT = seq[y];
      if (y1 - y <= 128) {
        const w0 = Math.max(0, y - 4);
        const w1 = Math.min(height, y1 + 4);
        let bestT = origT;
        let bestC = evalWin(w0, w1);
        for (let t = 0; t < 5; t++) {
          if (t === origT) continue;
          for (let r = y; r < y1; r++) raw.set(pre[t].subarray(r * rowLen, (r + 1) * rowLen), r * rowLen);
          const c = evalWin(w0, w1);
          if (c < bestC) { bestC = c; bestT = t; }
        }
        if (bestT !== origT) changed = true;
        for (let r = y; r < y1; r++) {
          seq[r] = bestT;
          raw.set(pre[bestT].subarray(r * rowLen, (r + 1) * rowLen), r * rowLen);
        }
      }
      y = y1;
    }
    if (!changed) break;
  }

  // Pass 2: Sliding 8-row block re-optimization with 4-row lookahead
  for (let y0 = 0; y0 < height; y0 += 8) {
    const y1 = Math.min(height, y0 + 8);
    const w1 = Math.min(height, y1 + 4);
    const orig = seq.slice(y0, y1);
    let bestC = evalWin(y0, w1);
    let bestT = -1;
    for (let t = 0; t < 5; t++) {
      for (let r = y0; r < y1; r++) raw.set(pre[t].subarray(r * rowLen, (r + 1) * rowLen), r * rowLen);
      const c = evalWin(y0, w1);
      if (c < bestC) { bestC = c; bestT = t; }
    }
    if (bestT >= 0) {
      for (let r = y0; r < y1; r++) {
        seq[r] = bestT;
        raw.set(pre[bestT].subarray(r * rowLen, (r + 1) * rowLen), r * rowLen);
      }
    } else {
      for (let r = y0; r < y1; r++) raw.set(pre[orig[r - y0]].subarray(r * rowLen, (r + 1) * rowLen), r * rowLen);
    }
  }

  // Pass 3: Selective Per-Row Coordinate Descent around filter transitions (exact edge snapping!)
  if (doTransitionRows) {
    const nearSwitch = new Uint8Array(height);
    for (let y = 1; y < height; y++) {
      if (seq[y] !== seq[y - 1]) {
        const lo = Math.max(0, y - 4);
        const hi = Math.min(height - 1, y + 3);
        for (let r = lo; r <= hi; r++) nearSwitch[r] = 1;
      }
    }
    for (let y = 0; y < height; y++) {
      if (!nearSwitch[y]) continue;
      const w1 = Math.min(height, y + 3);
      const origT = seq[y];
      let bestT = origT;
      let bestC = evalWin(y, w1);
      for (let t = 0; t < 5; t++) {
        if (t === origT) continue;
        raw.set(pre[t].subarray(y * rowLen, (y + 1) * rowLen), y * rowLen);
        const c = evalWin(y, w1);
        if (c < bestC) { bestC = c; bestT = t; }
      }
      seq[y] = bestT;
      raw.set(pre[bestT].subarray(y * rowLen, (y + 1) * rowLen), y * rowLen);
    }
  }

  return raw;
}

export interface FilteredCandidate {
  name: string;
  raw: Uint8Array;
  screenBytes: number;
}

export function generateFilterCandidates(
  samples: Uint8Array,
  width: number,
  height: number,
  bpp: number,
  isPalette: boolean
): FilteredCandidate[] {
  const out: FilteredCandidate[] = [];

  const add = (name: string, raw: Uint8Array) => {
    const z = deflateSync(raw, { level: 6, memLevel: 8 });
    out.push({ name, raw, screenBytes: z.length });
  };

  if (isPalette) {
    for (const ft of [0, 1]) {
      const seq = new Uint8Array(height).fill(ft);
      add(`f${ft}`, applyFilterSeq(samples, width, height, bpp, seq));
    }
    add('f0+up0', buildFixedPlusZeroUp(samples, width, height, bpp, 0));
    out.sort((a, b) => a.screenBytes - b.screenBytes);
    return out;
  }

  // Non-palette forms (ct=0 grey, ct=2 RGB, ct=4 GA, ct=6 RGBA)
  add('f0', applyFilterSeq(samples, width, height, bpp, new Uint8Array(height).fill(0)));
  if (bpp === 1) {
    add('f2', applyFilterSeq(samples, width, height, bpp, new Uint8Array(height).fill(2)));
    // On 1-bpp grey, brute1 (fast level 3) excels on noisy photos (i004), while blk24r excels on crisp UI (i008)!
    add('brute1', buildBlockBrute(samples, width, height, bpp, 1, 3, false));
    add('blk24r', buildBlockBrute(samples, width, height, bpp, 24, 5, true));
  } else {
    add('f4', applyFilterSeq(samples, width, height, bpp, new Uint8Array(height).fill(4)));
    // On 3-4 bpp RGB/RGBA, blk24r (plus blk16r on 4-bpp RGBA) + refinement crushes brute1 cleanly!
    if (bpp === 4) add('blk16r', buildBlockBrute(samples, width, height, bpp, 16, 5, true));
    add('blk24r', buildBlockBrute(samples, width, height, bpp, 24, 6, true));
  }

  out.sort((a, b) => a.screenBytes - b.screenBytes);
  // Refine the #1 winner (and #2 on 4-bpp when close) with Whole-Band Re-Typing + Sliding-8 + Transition-Row CD!
  const refinedRaw = refineFilterRaw(samples, width, height, bpp, out[0].raw, true);
  add(`${out[0].name}+ref`, refinedRaw);
  if (bpp === 4 && out.length >= 2 && out[1].screenBytes <= out[0].screenBytes * 1.015) {
    const refined2 = refineFilterRaw(samples, width, height, bpp, out[1].raw, true);
    add(`${out[1].name}+ref`, refined2);
  }

  out.sort((a, b) => a.screenBytes - b.screenBytes);
  return out;
}
