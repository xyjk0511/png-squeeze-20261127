// Lossless PNG compressor for png-squeeze-01-run-20261127 (Node 22).
// v1: Exact color-type & tRNS reduction, co-occurrence palette ordering,
// multi-heuristic & Log-ICM per-row filter selection, multi-strategy zlib.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { constants as zc, deflateSync, inflateSync } from 'node:zlib';
import { optimalZlib } from './deflate.ts';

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

function paeth(a: number, b: number, c: number): number {
  const p = a + b - c;
  const pa = p > a ? p - a : a - p;
  const pb = p > b ? p - b : b - p;
  const pc = p > c ? p - c : c - p;
  if (pa <= pb && pa <= pc) return a;
  return pb <= pc ? b : c;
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

interface ColorInfo {
  r: number;
  g: number;
  b: number;
  a: number;
  word: number;
  count: number;
}

interface Form {
  colourType: number;
  bpp: number;
  samples: Uint8Array;
  plte: Uint8Array | null;
  trns: Uint8Array | null;
  chunkOverhead: number;
  isPalette: boolean;
}

function analyzeImage(rgba: Uint8Array) {
  const n = rgba.length >>> 2;
  const u32 = new Uint32Array(rgba.buffer, rgba.byteOffset, n);
  let opaque = true;
  let grey = true;
  let many = false;
  const counts = new Map<number, number>();
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    const a = rgba[d + 3];
    if (a !== 255) opaque = false;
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
  let colours: ColorInfo[] | null = null;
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

function buildPaletteForm(u32: Uint32Array, ordered: ColorInfo[]): Form {
  const index = new Map<number, number>();
  const plte = new Uint8Array(ordered.length * 3);
  let lastTrans = 0;
  for (let i = 0; i < ordered.length; i++) {
    const c = ordered[i];
    index.set(c.word, i);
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
  for (let i = 0; i < u32.length; i++) samples[i] = index.get(u32[i])!;
  const chunkOverhead = 12 + plte.length + (trns ? 12 + trns.length : 0);
  return { colourType: 3, bpp: 1, samples, plte, trns, chunkOverhead, isPalette: true };
}

function orderPalette(
  colours: ColorInfo[],
  u32: Uint32Array,
  width: number,
  height: number,
  mode: 'count' | 'lum' | 'cooccur'
): ColorInfo[] {
  const trans = colours.filter((c) => c.a !== 255).sort((x, y) => x.a - y.a || y.count - x.count || x.word - y.word);
  const opaq = colours.filter((c) => c.a === 255);
  const lum = (c: ColorInfo) => 299 * c.r + 587 * c.g + 114 * c.b;

  if (mode === 'count') {
    opaq.sort((x, y) => y.count - x.count || x.word - y.word);
    return [...trans, ...opaq];
  }
  if (mode === 'lum') {
    opaq.sort((x, y) => lum(x) - lum(y) || x.word - y.word);
    return [...trans, ...opaq];
  }
  // Greedy spatial co-occurrence chain over opaque colors (and full colors if small)
  const k = opaq.length;
  if (k <= 2) return [...trans, ...opaq];
  const idMap = new Map<number, number>();
  for (let i = 0; i < k; i++) idMap.set(opaq[i].word, i);
  const adj = new Float64Array(k * k);
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const a = idMap.get(u32[row + x]);
      if (a === undefined) continue;
      if (x + 1 < width) {
        const b = idMap.get(u32[row + x + 1]);
        if (b !== undefined && a !== b) {
          adj[a * k + b] += 1;
          adj[b * k + a] += 1;
        }
      }
      if (y + 1 < height) {
        const b = idMap.get(u32[row + width + x]);
        if (b !== undefined && a !== b) {
          adj[a * k + b] += 0.5;
          adj[b * k + a] += 0.5;
        }
      }
    }
  }
  const used = new Uint8Array(k);
  // Start with highest count color
  let cur = 0;
  for (let i = 1; i < k; i++) if (opaq[i].count > opaq[cur].count) cur = i;
  const order: ColorInfo[] = [opaq[cur]];
  used[cur] = 1;
  for (let step = 1; step < k; step++) {
    let best = -1;
    let bestScore = -1;
    for (let j = 0; j < k; j++) {
      if (used[j]) continue;
      const w = adj[cur * k + j];
      if (w > bestScore || (w === bestScore && (best < 0 || opaq[j].count > opaq[best].count))) {
        bestScore = w;
        best = j;
      }
    }
    used[best] = 1;
    order.push(opaq[best]);
    cur = best;
  }
  return [...trans, ...order];
}

function buildForms(rgba: Uint8Array, width: number, height: number): Form[] {
  const { opaque, grey, colours, u32 } = analyzeImage(rgba);
  const forms: Form[] = [];
  if (colours !== null) {
    forms.push(buildPaletteForm(u32, orderPalette(colours, u32, width, height, 'count')));
    forms.push(buildPaletteForm(u32, orderPalette(colours, u32, width, height, 'lum')));
    forms.push(buildPaletteForm(u32, orderPalette(colours, u32, width, height, 'cooccur')));
  }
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
    forms.push({
      colourType: ct,
      bpp,
      samples,
      plte: null,
      trns,
      chunkOverhead: trns ? 12 + trns.length : 0,
      isPalette: false,
    });
  }
  return forms;
}

function filterRow(type: number, cur: Uint8Array, prev: Uint8Array | null, bpp: number, out: Uint8Array): void {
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

function rowEntropy(row: Uint8Array, freq: Uint32Array): number {
  freq.fill(0);
  const n = row.length;
  for (let i = 0; i < n; i++) freq[row[i]]++;
  let cost = 0;
  for (let b = 0; b < 256; b++) {
    const c = freq[b];
    if (c > 0) cost -= c * Math.log2(c / n);
  }
  return cost;
}

function buildFiltered(
  samples: Uint8Array,
  width: number,
  height: number,
  bpp: number,
  strategy: number | 'minsum' | 'pairs' | 'entropy' | 'icm' | 'icm_run'
): Uint8Array {
  const stride = width * bpp;
  const raw = new Uint8Array(height * (stride + 1));
  if (typeof strategy === 'number') {
    for (let y = 0; y < height; y++) {
      const cur = samples.subarray(y * stride, (y + 1) * stride);
      const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
      const at = y * (stride + 1);
      raw[at] = strategy;
      filterRow(strategy, cur, prev, bpp, raw.subarray(at + 1, at + 1 + stride));
    }
    return raw;
  }

  const trials = Array.from({ length: 5 }, () => new Uint8Array(stride));
  const seen = new Uint32Array(65536);
  const freq = new Uint32Array(256);
  let stamp = 0;

  // Incremental Context Model (Log-ICM) state
  const icm = new Float64Array(256);
  icm.fill(1.0);
  let icmTotal = 256.0;
  const decay = 0.85;
  const logCost = new Float64Array(256);

  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    const at = y * (stride + 1);

    if (strategy === 'icm' || strategy === 'icm_run') {
      const logTot = Math.log2(icmTotal);
      for (let b = 0; b < 256; b++) logCost[b] = logTot - Math.log2(icm[b]);
    }

    let bestType = 0;
    let bestCost = Infinity;
    for (let t = 0; t < 5; t++) {
      const tr = trials[t];
      filterRow(t, cur, prev, bpp, tr);
      let cost = 0;
      if (strategy === 'minsum') {
        cost = signedSum(tr);
      } else if (strategy === 'pairs') {
        cost = distinctPairs(tr, seen, ++stamp);
      } else if (strategy === 'entropy') {
        cost = rowEntropy(tr, freq);
      } else if (strategy === 'icm') {
        cost = logCost[t];
        for (let i = 0; i < stride; i++) cost += logCost[tr[i]];
      } else {
        // icm_run: rewards runs of >= 3 identical bytes (RLE / LZ77 dist=1)
        cost = logCost[t];
        let i = 0;
        while (i < stride) {
          const v = tr[i];
          let run = 1;
          while (i + run < stride && tr[i + run] === v) run++;
          if (run >= 3) {
            cost += logCost[v] + 9.0 + Math.log2(run);
          } else {
            cost += run * logCost[v];
          }
          i += run;
        }
      }
      if (cost < bestCost) {
        bestCost = cost;
        bestType = t;
      }
    }

    raw[at] = bestType;
    const win = trials[bestType];
    raw.set(win, at + 1);

    if (strategy === 'icm' || strategy === 'icm_run') {
      icmTotal = 0;
      for (let b = 0; b < 256; b++) {
        icm[b] = icm[b] * decay + 0.15;
        icmTotal += icm[b];
      }
      icm[bestType] += 1;
      icmTotal += 1;
      for (let i = 0; i < stride; i++) {
        icm[win[i]] += 1;
        icmTotal += 1;
      }
    }
  }
  return raw;
}

function compressImage(rgba: Uint8Array, width: number, height: number): Uint8Array {
  const forms = buildForms(rgba, width, height);
  const candidates: Array<{ form: Form; raw: Uint8Array; scoreBytes: number; idat: Uint8Array }> = [];

  for (const form of forms) {
    const strategies: Array<number | 'minsum' | 'pairs' | 'entropy' | 'icm' | 'icm_run'> = form.isPalette
      ? [0, 1, 2, 'minsum', 'icm_run']
      : [0, 1, 2, 3, 4, 'minsum', 'pairs', 'entropy', 'icm', 'icm_run'];
    for (const st of strategies) {
      const raw = buildFiltered(form.samples, width, height, form.bpp, st);
      const z = deflateSync(raw, { level: 5, memLevel: 8 });
      const scoreBytes = z.length + form.chunkOverhead;
      candidates.push({ form, raw, scoreBytes, idat: new Uint8Array(z.buffer, z.byteOffset, z.length) });
    }
  }

  candidates.sort((a, b) => a.scoreBytes - b.scoreBytes);
  const topK = candidates.slice(0, 3);

  let bestForm = topK[0].form;
  let bestRaw = topK[0].raw;
  let bestIdat = topK[0].idat;
  let bestTotal = topK[0].scoreBytes;

  for (const cand of topK) {
    const z = deflateSync(cand.raw, { level: 9, memLevel: 9, strategy: zc.Z_DEFAULT_STRATEGY });
    const total = z.length + cand.form.chunkOverhead;
    if (total < bestTotal) {
      bestTotal = total;
      bestForm = cand.form;
      bestRaw = cand.raw;
      bestIdat = new Uint8Array(z.buffer, z.byteOffset, z.length);
    }
  }

  // Test optimalZlib on winner, plus runner-up for 1-bpp (palette/grey) where screening rank can flip
  const optCands: Array<{ form: Form; raw: Uint8Array }> = [{ form: bestForm, raw: bestRaw }];
  if (bestForm.bpp === 1) {
    for (const cand of topK) {
      if (cand.raw !== bestRaw) {
        optCands.push({ form: cand.form, raw: cand.raw });
        break;
      }
    }
  }

  for (const oc of optCands) {
    const opt = optimalZlib(oc.raw, {
      chainLimit: 192,
      globalIters: 4,
      blockIters: 5,
      maxBlocks: 20,
      fastBpp: oc.form.bpp,
    });
    const optTotal = opt.length + oc.form.chunkOverhead;
    if (optTotal < bestTotal) {
      bestTotal = optTotal;
      bestForm = oc.form;
      bestIdat = opt;
    }
  }

  return encodePng(width, height, bestForm.colourType, bestForm.plte, bestForm.trns, bestIdat);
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
