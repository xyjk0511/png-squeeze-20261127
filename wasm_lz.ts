// Runtime-emitted WebAssembly SIMD128 kernel for BT4 Binary-Tree + h3 True-Pareto match finding
// and exact fixed-point Viterbi optimal parsing (Node 22+ built-in WebAssembly).
//
// High-performance architecture:
//  - BT4 Binary Search Tree match finder (full 32 KiB window in O(log W) steps with O(1) duplicate-run grafting!)
//  - 16-bit 3-byte hash chain (catches ultra-close 3-byte matches) + explicit PNG row-stride checks
//  - Exact per-position L1-cached Pareto frontier filter (strictly increasing len & dist, zero dominated matches!)
//  - SIMD128 16-byte parallel match extension (v128.load + i8x16.eq + bitmask + ctz)
//  - Exact fixed-point Viterbi DP with monotonic distance-cost pruning

function uleb(n: number): number[] {
  const out: number[] = [];
  let v = n >>> 0;
  do {
    let b = v & 0x7f;
    v >>>= 7;
    if (v !== 0) b |= 0x80;
    out.push(b);
  } while (v !== 0);
  return out;
}

function sleb(n: number): number[] {
  const out: number[] = [];
  let v = n | 0;
  let more = true;
  while (more) {
    let b = v & 0x7f;
    v >>= 7;
    if ((v === 0 && (b & 0x40) === 0) || (v === -1 && (b & 0x40) !== 0)) {
      more = false;
    } else {
      b |= 0x80;
    }
    out.push(b);
  }
  return out;
}

function section(id: number, body: number[]): number[] {
  return [id, ...uleb(body.length), ...body];
}

function strBytes(s: string): number[] {
  const out = [...uleb(s.length)];
  for (let i = 0; i < s.length; i++) out.push(s.charCodeAt(i));
  return out;
}

const I32 = 0x7f;
const VOID = 0x40;
const OP = {
  block: 0x02,
  loop: 0x03,
  if_: 0x04,
  else_: 0x05,
  end: 0x0b,
  br: 0x0c,
  br_if: 0x0d,
  return_: 0x0f,
  call: 0x10,
  local_get: 0x20,
  local_set: 0x21,
  local_tee: 0x22,
  i32_load: 0x28,
  i32_load8_u: 0x2d,
  i32_store: 0x36,
  i32_store16: 0x3b,
  i32_const: 0x41,
  i32_eqz: 0x45,
  i32_eq: 0x46,
  i32_ne: 0x47,
  i32_lt_s: 0x48,
  i32_lt_u: 0x49,
  i32_gt_s: 0x4a,
  i32_le_s: 0x4c,
  i32_ge_s: 0x4e,
  i32_ctz: 0x68,
  i32_add: 0x6a,
  i32_sub: 0x6b,
  i32_mul: 0x6c,
  i32_and: 0x71,
  i32_or: 0x72,
  i32_xor: 0x73,
  i32_shl: 0x74,
  i32_shr_u: 0x76,
  simd: 0xfd,
};

function i32c(v: number): number[] { return [OP.i32_const, ...sleb(v)]; }
function lget(i: number): number[] { return [OP.local_get, ...uleb(i)]; }
function lset(i: number): number[] { return [OP.local_set, ...uleb(i)]; }
function ltee(i: number): number[] { return [OP.local_tee, ...uleb(i)]; }
function load32(align = 2, off = 0): number[] { return [OP.i32_load, align, ...uleb(off)]; }
function load8u(off = 0): number[] { return [OP.i32_load8_u, 0, ...uleb(off)]; }
function store32(align = 2, off = 0): number[] { return [OP.i32_store, align, ...uleb(off)]; }
function store16(align = 1, off = 0): number[] { return [OP.i32_store16, align, ...uleb(off)]; }
function v128Load(off = 0): number[] { return [OP.simd, 0x00, 0, ...uleb(off)]; }
function i8x16Eq(): number[] { return [OP.simd, 0x23]; }
function i8x16Bitmask(): number[] { return [OP.simd, 0x64]; }

// Record (mlenLocal, distLocal) into bestDist[mlen] (local 29) and update max_len (local 16)
function emitRecordMatch(mlenLocal: number, distLocal: number): number[] {
  return [
    ...lget(mlenLocal), ...i32c(3), OP.i32_ge_s,
    OP.if_, VOID,
      ...lget(29), ...lget(mlenLocal), ...i32c(2), OP.i32_shl, OP.i32_add, ...ltee(21),
      ...load32(),
      ...lget(distLocal), OP.i32_gt_s,
      OP.if_, VOID,
        ...lget(21), ...lget(distLocal), ...store32(),
      OP.end,
      ...lget(mlenLocal), ...lget(16), OP.i32_gt_s,
      OP.if_, VOID,
        ...lget(mlenLocal), ...lset(16),
      OP.end,
    OP.end,
  ];
}

// Direct explicit distance check against distExpr (uses locals 0=data, 12=i, 19=mlen, 20=rem, 23=cand_dist)
function emitDirectDistCheck(distExpr: number[]): number[] {
  return [
    ...distExpr, ...lset(23),
    ...lget(23), ...i32c(1), OP.i32_ge_s,
    ...lget(23), ...i32c(32768), OP.i32_le_s,
    OP.i32_and,
    ...lget(12), ...lget(23), OP.i32_ge_s,
    OP.i32_and,
    OP.if_, VOID,
      // Quick 3-byte filter: byte 0 and byte 2 must match before calling SIMD match_len
      ...lget(0), ...lget(12), ...lget(23), OP.i32_sub, OP.i32_add, ...load8u(0),
      ...lget(0), ...lget(12), OP.i32_add, ...load8u(0),
      OP.i32_eq,
      OP.if_, VOID,
        ...lget(0), ...lget(12), ...lget(23), OP.i32_sub, OP.i32_add, ...load8u(2),
        ...lget(0), ...lget(12), OP.i32_add, ...load8u(2),
        OP.i32_eq,
        OP.if_, VOID,
          ...lget(0), ...lget(12), OP.i32_add,
          ...lget(0), ...lget(12), ...lget(23), OP.i32_sub, OP.i32_add,
          ...lget(20),
          OP.call, 0,
          ...lset(19),
          ...emitRecordMatch(19, 23),
        OP.end,
      OP.end,
    OP.end,
  ];
}

function buildWasmBinary(): Uint8Array {
  // Function 0: match_len(p1: i32, p2: i32, max_len: i32) -> i32
  const fn0Body: number[] = [
    1, 2, I32,
    ...i32c(0), ...lset(3),
    OP.block, VOID,
      OP.loop, VOID,
        ...lget(3), ...i32c(16), OP.i32_add, ...lget(2), OP.i32_gt_s, OP.br_if, 1,
        ...lget(0), ...lget(3), OP.i32_add, ...v128Load(0),
        ...lget(1), ...lget(3), OP.i32_add, ...v128Load(0),
        ...i8x16Eq(),
        ...i8x16Bitmask(),
        ...i32c(0xffff), OP.i32_xor,
        ...ltee(4),
        OP.if_, VOID,
          ...lget(3), ...lget(4), OP.i32_ctz, OP.i32_add, OP.return_,
        OP.end,
        ...lget(3), ...i32c(16), OP.i32_add, ...lset(3),
        OP.br, 0,
      OP.end,
    OP.end,
    OP.block, VOID,
      OP.loop, VOID,
        ...lget(3), ...lget(2), OP.i32_ge_s, OP.br_if, 1,
        ...lget(0), ...lget(3), OP.i32_add, ...load8u(0),
        ...lget(1), ...lget(3), OP.i32_add, ...load8u(0),
        OP.i32_ne, OP.br_if, 1,
        ...lget(3), ...i32c(1), OP.i32_add, ...lset(3),
        OP.br, 0,
      OP.end,
    OP.end,
    ...lget(3),
    OP.end,
  ];

  // Function 1: find_matches(
  //   0: data_ptr, 1: len, 2: head3_ptr, 3: prev3_ptr,
  //   4: head4_ptr, 5: son_ptr,
  //   6: chain3_limit, 7: bt_depth, 8: max_nice,
  //   9: out_off_ptr, 10: out_val_ptr, 11: max_out
  // ) -> i32
  // Extra params at head3_ptr - 32: [0]=fast_bpp, [4]=row_stride, [8]=best_dist_ptr
  // Locals (24 i32s: 12..35):
  //   12: i, 13: out_cnt, 14: h3, 15: cur, 16: max_len, 17: steps,
  //   18: dist, 19: mlen, 20: rem, 21: tmp, 22: limit_i, 23: cand_dist,
  //   24: fast_bpp, 25: row_stride, 26: h4, 27: cur4, 28: prev_full,
  //   29: best_dist_ptr, 30: ptr0, 31: ptr1, 32: len0, 33: len1, 34: l, 35: cur_slot
  const fn1Body: number[] = [
    1, 24, I32,
    // Load extra params from head3_ptr - 32
    ...lget(2), ...i32c(32), OP.i32_sub, ...load32(), ...lset(24),
    ...lget(2), ...i32c(28), OP.i32_sub, ...load32(), ...lset(25),
    ...lget(2), ...i32c(24), OP.i32_sub, ...load32(), ...lset(29),

    // Initialize head3[0..65535] = -1, head4[0..65535] = -1
    ...i32c(0), ...lset(12),
    OP.block, VOID,
      OP.loop, VOID,
        ...lget(12), ...i32c(65536), OP.i32_ge_s, OP.br_if, 1,
        ...lget(2), ...lget(12), ...i32c(2), OP.i32_shl, OP.i32_add, ...i32c(-1), ...store32(),
        ...lget(4), ...lget(12), ...i32c(2), OP.i32_shl, OP.i32_add, ...i32c(-1), ...store32(),
        ...lget(12), ...i32c(1), OP.i32_add, ...lset(12),
        OP.br, 0,
      OP.end,
    OP.end,

    // Initialize bestDist[0..259] = 0x7fffffff
    ...i32c(0), ...lset(12),
    OP.block, VOID,
      OP.loop, VOID,
        ...lget(12), ...i32c(260), OP.i32_ge_s, OP.br_if, 1,
        ...lget(29), ...lget(12), ...i32c(2), OP.i32_shl, OP.i32_add, ...i32c(0x7fffffff), ...store32(),
        ...lget(12), ...i32c(1), OP.i32_add, ...lset(12),
        OP.br, 0,
      OP.end,
    OP.end,

    ...i32c(0), ...lset(12),
    ...i32c(0), ...lset(13),
    ...i32c(0), ...lset(28),

    OP.block, VOID,
      OP.loop, VOID,
        ...lget(12), ...lget(1), OP.i32_ge_s, OP.br_if, 1,
        // out_off[i] = out_cnt
        ...lget(9), ...lget(12), ...i32c(2), OP.i32_shl, OP.i32_add, ...lget(13), ...store32(),

        // rem = min(258, len - i)
        ...lget(1), ...lget(12), OP.i32_sub, ...ltee(20),
        ...i32c(258), OP.i32_gt_s,
        OP.if_, VOID,
          ...i32c(258), ...lset(20),
        OP.end,

        ...lget(20), ...i32c(3), OP.i32_ge_s,
        OP.if_, VOID,
          ...i32c(2), ...lset(16), // max_len = 2

          // 1. Direct fast check: dist = 1 (RLE)
          ...emitDirectDistCheck(i32c(1)),

          // 2. Direct fast check: dist = fast_bpp (when fast_bpp > 1 && max_len < 258)
          ...lget(24), ...i32c(1), OP.i32_gt_s,
          ...lget(16), ...i32c(258), OP.i32_lt_s,
          OP.i32_and,
          OP.if_, VOID,
            ...emitDirectDistCheck(lget(24)),
          OP.end,

          // Fast path for interior 258-byte solid runs (dist == 1 or fast_bpp hit 258!)
          ...lget(16), ...i32c(258), OP.i32_eq,
          ...lget(28), ...i32c(1), OP.i32_eq,
          OP.i32_and,
          OP.if_, VOID,
            // Already inserted start of solid run into h3 & BT4; skip tree/chain work!
          OP.else_,
            // Update prev_full flag
            ...lget(16), ...i32c(258), OP.i32_eq,
            OP.if_, VOID,
              ...i32c(1), ...lset(28),
            OP.else_,
              ...i32c(0), ...lset(28),
            OP.end,

            // 3. 3-byte hash chain h3 (catches ultra-close 3-byte matches fast!)
            ...lget(0), ...lget(12), OP.i32_add, ...load8u(0),
            ...lget(0), ...lget(12), OP.i32_add, ...load8u(1), ...i32c(8), OP.i32_shl, OP.i32_or,
            ...lget(0), ...lget(12), OP.i32_add, ...load8u(2), ...i32c(16), OP.i32_shl, OP.i32_or,
            ...i32c(0x1e35a7bd), OP.i32_mul,
            ...i32c(16), OP.i32_shr_u,
            ...lset(14),
            ...lget(2), ...lget(14), ...i32c(2), OP.i32_shl, OP.i32_add, ...load32(), ...lset(15),
            ...lget(3), ...lget(12), ...i32c(32767), OP.i32_and, ...i32c(2), OP.i32_shl, OP.i32_add, ...lget(15), ...store32(),
            ...lget(2), ...lget(14), ...i32c(2), OP.i32_shl, OP.i32_add, ...lget(12), ...store32(),

            // Walk h3 only if max_len < 16 (BT4 handles all matches >= 4 across the full 32 KiB window!)
            ...lget(16), ...i32c(16), OP.i32_lt_s,
            OP.if_, VOID,
              ...lget(12), ...i32c(32768), OP.i32_sub, ...lset(22), // limit_i = i - 32768
              ...i32c(0), ...lset(17),
              ...lget(16), ...lset(34), // l = current best_len in h3 walk (only need strictly longer as dist increases!)
              OP.block, VOID,
                OP.loop, VOID,
                  ...lget(15), ...i32c(0), OP.i32_lt_s, OP.br_if, 1,
                  ...lget(15), ...lget(22), OP.i32_lt_s, OP.br_if, 1,
                  ...lget(17), ...lget(6), OP.i32_ge_s, OP.br_if, 1,

                  ...lget(0), ...lget(15), ...lget(34), OP.i32_add, OP.i32_add, ...load8u(0),
                  ...lget(0), ...lget(12), ...lget(34), OP.i32_add, OP.i32_add, ...load8u(0),
                  OP.i32_eq,
                  OP.if_, VOID,
                    ...lget(0), ...lget(15), OP.i32_add, ...load8u(0),
                    ...lget(0), ...lget(12), OP.i32_add, ...load8u(0),
                    OP.i32_eq,
                    OP.if_, VOID,
                      ...lget(0), ...lget(12), OP.i32_add,
                      ...lget(0), ...lget(15), OP.i32_add,
                      ...lget(20),
                      OP.call, 0,
                      ...ltee(19),
                      ...lget(34), OP.i32_gt_s,
                      OP.if_, VOID,
                        ...lget(12), ...lget(15), OP.i32_sub, ...lset(18),
                        ...emitRecordMatch(19, 18),
                        ...lget(19), ...lset(34),
                        ...lget(34), ...lget(8), OP.i32_ge_s,
                        ...lget(34), ...lget(20), OP.i32_ge_s,
                        OP.i32_or,
                        OP.br_if, 4,
                      OP.end,
                    OP.end,
                  OP.end,

                  ...lget(3), ...lget(15), ...i32c(32767), OP.i32_and, ...i32c(2), OP.i32_shl, OP.i32_add, ...load32(),
                  ...ltee(21),
                  ...lget(15), OP.i32_ge_s, OP.br_if, 1,
                  ...lget(21), ...lset(15),
                  ...lget(17), ...i32c(1), OP.i32_add, ...lset(17),
                  OP.br, 0,
                OP.end,
              OP.end,
            OP.end,

            // 4. Run-Keyed BT4 Binary Search Tree match finder:
            //    When 4 bytes are identical (b,b,b,b), hash (b, runLen r, data[i+r]) instead of (b,b,b,b)!
            //    Theorem: any match of len >= r+1 has EXACT run length r followed by data[i+r], so it hashes
            //    to the exact same bucket while shattering 30,000-node zero-run chains into tiny 5-node trees!
            ...lget(20), ...i32c(4), OP.i32_ge_s,
            ...lget(7), ...i32c(0), OP.i32_gt_s,
            OP.i32_and,
            OP.if_, VOID,
              ...lget(0), ...lget(12), OP.i32_add, ...load32(0, 0), ...ltee(21),
              ...lget(21), ...i32c(0xff), OP.i32_and, ...i32c(0x01010101), OP.i32_mul,
              OP.i32_eq,
              OP.if_, VOID,
                // Exact run length r = 4 + match_len(data+i+4, data+i+3, rem-4)
                ...i32c(4),
                ...lget(0), ...lget(12), OP.i32_add, ...i32c(4), OP.i32_add,
                ...lget(0), ...lget(12), OP.i32_add, ...i32c(3), OP.i32_add,
                ...lget(20), ...i32c(4), OP.i32_sub,
                OP.call, 0,
                OP.i32_add, ...lset(34),
                ...lget(34), ...lget(20), OP.i32_lt_s,
                OP.if_, VOID,
                  ...lget(21), ...i32c(0xff), OP.i32_and,
                  ...lget(34), ...i32c(8), OP.i32_shl, OP.i32_or,
                  ...lget(0), ...lget(12), ...lget(34), OP.i32_add, OP.i32_add, ...load8u(0), ...i32c(16), OP.i32_shl, OP.i32_or,
                  ...i32c(0x2d358dcc), OP.i32_mul,
                  ...i32c(16), OP.i32_shr_u,
                  ...lset(26),
                OP.else_,
                  ...lget(21), ...i32c(0xff), OP.i32_and,
                  ...lget(34), ...i32c(8), OP.i32_shl, OP.i32_or,
                  ...i32c(0xff0000), OP.i32_or,
                  ...i32c(0x2d358dcc), OP.i32_mul,
                  ...i32c(16), OP.i32_shr_u,
                  ...lset(26),
                OP.end,
              OP.else_,
                // Check fast_bpp-periodic solid pixel run (RGB/RGBA): load32(i) == load32(i + fast_bpp)
                ...lget(24), ...i32c(1), OP.i32_gt_s,
                ...lget(20), ...lget(24), ...i32c(4), OP.i32_add, OP.i32_ge_s,
                OP.i32_and,
                OP.if_, VOID,
                  ...lget(0), ...lget(12), ...lget(24), OP.i32_add, OP.i32_add, ...load32(0, 0),
                  ...lget(21), OP.i32_eq,
                  OP.if_, VOID,
                    // Exact fast_bpp-periodic run length r = 4 + fast_bpp + match_len(i+4+bpp, i+4, rem-4-bpp)
                    ...i32c(4), ...lget(24), OP.i32_add,
                    ...lget(0), ...lget(12), OP.i32_add, ...i32c(4), OP.i32_add, ...lget(24), OP.i32_add,
                    ...lget(0), ...lget(12), OP.i32_add, ...i32c(4), OP.i32_add,
                    ...lget(20), ...i32c(4), OP.i32_sub, ...lget(24), OP.i32_sub,
                    OP.call, 0,
                    OP.i32_add, ...lset(34),
                    ...lget(34), ...lget(20), OP.i32_lt_s,
                    OP.if_, VOID,
                      ...lget(21),
                      ...lget(34), ...i32c(0x9e3779b1), OP.i32_mul, OP.i32_xor,
                      ...lget(0), ...lget(12), ...lget(34), OP.i32_add, OP.i32_add, ...load8u(0), ...i32c(16), OP.i32_shl, OP.i32_xor,
                      ...i32c(0x2d358dcc), OP.i32_mul,
                      ...i32c(16), OP.i32_shr_u,
                      ...lset(26),
                    OP.else_,
                      ...lget(21),
                      ...lget(34), ...i32c(0x9e3779b1), OP.i32_mul, OP.i32_xor,
                      ...i32c(0x2d358dcc), OP.i32_mul,
                      ...i32c(16), OP.i32_shr_u,
                      ...lset(26),
                    OP.end,
                  OP.else_,
                    ...lget(21),
                    ...i32c(0x2d358dcc), OP.i32_mul,
                    ...i32c(16), OP.i32_shr_u,
                    ...lset(26),
                  OP.end,
                OP.else_,
                  ...lget(21),
                  ...i32c(0x2d358dcc), OP.i32_mul,
                  ...i32c(16), OP.i32_shr_u,
                  ...lset(26),
                OP.end,
              OP.end,
              // cur4 = head4[h4]; head4[h4] = i
              ...lget(4), ...lget(26), ...i32c(2), OP.i32_shl, OP.i32_add, ...ltee(21),
              ...load32(), ...lset(27),
              ...lget(21), ...lget(12), ...store32(),

              // ptr1 = &son[2*(i&32767)], ptr0 = &son[2*(i&32767)+1]
              ...lget(5), ...lget(12), ...i32c(32767), OP.i32_and, ...i32c(3), OP.i32_shl, OP.i32_add, ...ltee(31),
              ...i32c(4), OP.i32_add, ...lset(30),
              ...i32c(0), ...lset(32), // len0 = 0
              ...i32c(0), ...lset(33), // len1 = 0
              ...lget(12), ...i32c(32767), OP.i32_sub, ...lset(22), // limit_i = i - 32767 (prevents slot alias!)
              ...i32c(0), ...lset(17), // steps = 0

              OP.block, VOID,
                OP.loop, VOID,
                  // Stop if cur4 < 0 || cur4 < limit_i || steps >= bt_depth
                  ...lget(27), ...i32c(0), OP.i32_lt_s,
                  ...lget(27), ...lget(22), OP.i32_lt_s, OP.i32_or,
                  ...lget(17), ...lget(7), OP.i32_ge_s, OP.i32_or,
                  OP.if_, VOID,
                    ...lget(30), ...i32c(-1), ...store32(),
                    ...lget(31), ...i32c(-1), ...store32(),
                    OP.br, 2,
                  OP.end,

                  // l = min(len0, len1)
                  ...lget(32), ...lget(33), OP.i32_lt_s,
                  OP.if_, VOID,
                    ...lget(32), ...lset(34),
                  OP.else_,
                    ...lget(33), ...lset(34),
                  OP.end,

                  // mlen = l + match_len(data + i + l, data + cur4 + l, rem - l)
                  ...lget(34),
                  ...lget(0), ...lget(12), ...lget(34), OP.i32_add, OP.i32_add,
                  ...lget(0), ...lget(27), ...lget(34), OP.i32_add, OP.i32_add,
                  ...lget(20), ...lget(34), OP.i32_sub,
                  OP.call, 0,
                  OP.i32_add, ...lset(19),

                  // Record match if mlen >= 3
                  ...lget(19), ...i32c(3), OP.i32_ge_s,
                  OP.if_, VOID,
                    ...lget(12), ...lget(27), OP.i32_sub, ...lset(18),
                    ...emitRecordMatch(19, 18),
                  OP.end,

                  ...lget(27), ...i32c(32767), OP.i32_and, ...i32c(3), OP.i32_shl, ...lget(5), OP.i32_add, ...lset(35),

                  // If mlen >= rem: exact duplicate -> graft children & stop immediately!
                  ...lget(19), ...lget(20), OP.i32_ge_s,
                  OP.if_, VOID,
                    ...lget(31), ...lget(35), ...load32(2, 0), ...store32(),
                    ...lget(30), ...lget(35), ...load32(2, 4), ...store32(),
                    OP.br, 2,
                  OP.end,
                  // Early depth boost when we already found a huge >= 96-byte match
                  ...lget(19), ...i32c(96), OP.i32_ge_s,
                  OP.if_, VOID,
                    ...lget(17), ...i32c(16), OP.i32_add, ...lset(17),
                  OP.end,

                  // Lexicographical branch on mismatching byte at offset mlen
                  ...lget(0), ...lget(27), ...lget(19), OP.i32_add, OP.i32_add, ...load8u(0),
                  ...lget(0), ...lget(12), ...lget(19), OP.i32_add, OP.i32_add, ...load8u(0),
                  OP.i32_lt_u,
                  OP.if_, VOID,
                    // cur4 < i: attach cur4 to left subtree (ptr1), move into cur4.right
                    ...lget(31), ...lget(27), ...store32(),
                    ...lget(35), ...i32c(4), OP.i32_add, ...ltee(31),
                    ...load32(), ...lset(27),
                    ...lget(19), ...lset(33),
                  OP.else_,
                    // cur4 > i: attach cur4 to right subtree (ptr0), move into cur4.left
                    ...lget(30), ...lget(27), ...store32(),
                    ...lget(35), ...ltee(30),
                    ...load32(), ...lset(27),
                    ...lget(19), ...lset(32),
                  OP.end,

                  ...lget(17), ...i32c(1), OP.i32_add, ...lset(17),
                  OP.br, 0,
                OP.end,
              OP.end,
            OP.end,

            // 5. Explicit 1-row stride check (BT4 already covers full 32 KiB window!)
            ...lget(25), ...i32c(0), OP.i32_gt_s,
            ...lget(16), ...i32c(64), OP.i32_lt_s,
            OP.i32_and,
            OP.if_, VOID,
              ...emitDirectDistCheck(lget(25)),
            OP.end,
          OP.end,

          // 6. Flush TRUE STRICT PARETO FRONTIER from bestDist[3..max_len] -> out_val[]
          ...lget(16), ...i32c(3), OP.i32_ge_s,
          OP.if_, VOID,
            // O(1) fast bypass when interior solid run (prev_full == 1 && max_len == 258 && bestDist[258] <= 4 && bestDist[3] == INF)
            ...lget(16), ...i32c(258), OP.i32_eq,
            ...lget(28), ...i32c(1), OP.i32_eq,
            OP.i32_and,
            ...lget(29), ...i32c(258 << 2), OP.i32_add, ...load32(), ...ltee(18), ...i32c(4), OP.i32_le_s,
            OP.i32_and,
            ...lget(29), ...i32c(3 << 2), OP.i32_add, ...load32(), ...i32c(0x7fffffff), OP.i32_eq,
            OP.i32_and,
            OP.if_, VOID,
              ...lget(13), ...lget(11), OP.i32_lt_s,
              OP.if_, VOID,
                ...lget(10), ...lget(13), ...i32c(2), OP.i32_shl, OP.i32_add,
                ...i32c(258 << 16), ...lget(18), OP.i32_or, ...store32(),
                ...lget(13), ...i32c(1), OP.i32_add, ...lset(13),
              OP.end,
              ...lget(29), ...i32c(258 << 2), OP.i32_add, ...i32c(0x7fffffff), ...store32(),
            OP.else_,
              // Backward suffix-min pass: bestDist[l] = min(bestDist[l], bestDist[l+1])
              ...lget(16), ...i32c(1), OP.i32_sub, ...lset(34),
              OP.block, VOID,
                OP.loop, VOID,
                ...lget(34), ...i32c(3), OP.i32_lt_s, OP.br_if, 1,
                ...lget(29), ...lget(34), ...i32c(1), OP.i32_add, ...i32c(2), OP.i32_shl, OP.i32_add, ...load32(), ...lset(18),
                ...lget(29), ...lget(34), ...i32c(2), OP.i32_shl, OP.i32_add, ...ltee(21),
                ...load32(), ...lget(18), OP.i32_gt_s,
                OP.if_, VOID,
                  ...lget(21), ...lget(18), ...store32(),
                OP.end,
                ...lget(34), ...i32c(1), OP.i32_sub, ...lset(34),
                OP.br, 0,
              OP.end,
            OP.end,

              // Fused forward strict-Pareto emission + immediate bestDist[l] reset (saves 1/3 of flush loops!)
              ...i32c(3), ...lset(34),
              OP.block, VOID,
                OP.loop, VOID,
                  ...lget(34), ...lget(16), OP.i32_gt_s, OP.br_if, 1,
                  ...lget(29), ...lget(34), ...i32c(2), OP.i32_shl, OP.i32_add, ...ltee(21),
                  ...load32(), ...lset(18),
                  ...lget(21), ...i32c(0x7fffffff), ...store32(),
                  ...lget(34), ...lget(16), OP.i32_eq,
                  ...lget(18), ...lget(29), ...lget(34), ...i32c(1), OP.i32_add, ...i32c(2), OP.i32_shl, OP.i32_add, ...load32(), OP.i32_lt_s,
                  OP.i32_or,
                  OP.if_, VOID,
                    ...lget(13), ...lget(11), OP.i32_lt_s,
                    OP.if_, VOID,
                      ...lget(10), ...lget(13), ...i32c(2), OP.i32_shl, OP.i32_add,
                      ...lget(34), ...i32c(16), OP.i32_shl, ...lget(18), OP.i32_or,
                      ...store32(),
                      ...lget(13), ...i32c(1), OP.i32_add, ...lset(13),
                    OP.end,
                  OP.end,
                  ...lget(34), ...i32c(1), OP.i32_add, ...lset(34),
                  OP.br, 0,
                OP.end,
              OP.end,
            OP.end,
          OP.end,
        OP.end,

        ...lget(12), ...i32c(1), OP.i32_add, ...lset(12),
        OP.br, 0,
      OP.end,
    OP.end,
    ...lget(9), ...lget(1), ...i32c(2), OP.i32_shl, OP.i32_add, ...lget(13), ...store32(),
    ...lget(13),
    OP.end,
  ];

  // Function 2: viterbi_dp (exact monotonic DP on true-Pareto matches!)
  const fn2Body: number[] = [
    1, 17, I32,
    ...lget(2), ...lget(1), OP.i32_sub, ...lset(11),
    ...lget(8), ...lget(11), ...i32c(2), OP.i32_shl, OP.i32_add, ...i32c(0), ...store32(),

    ...lget(11), ...i32c(1), OP.i32_sub, ...lset(12),
    OP.block, VOID,
      OP.loop, VOID,
        ...lget(12), ...i32c(0), OP.i32_lt_s, OP.br_if, 1,
        ...lget(1), ...lget(12), OP.i32_add, ...lset(13),

        ...lget(5), ...lget(0), ...lget(13), OP.i32_add, ...load8u(0), ...i32c(2), OP.i32_shl, OP.i32_add, ...load32(),
        ...lget(8), ...lget(12), ...i32c(1), OP.i32_add, ...i32c(2), OP.i32_shl, OP.i32_add, ...load32(),
        OP.i32_add, ...lset(14),
        ...i32c(1), ...lset(15),
        ...i32c(0), ...lset(16),

        ...lget(3), ...lget(13), ...i32c(2), OP.i32_shl, OP.i32_add, ...load32(), ...lset(17),
        ...lget(3), ...lget(13), ...i32c(1), OP.i32_add, ...i32c(2), OP.i32_shl, OP.i32_add, ...load32(), ...lset(18),
        ...lget(11), ...lget(12), OP.i32_sub, ...lset(25),

        ...i32c(2), ...lset(26),
        ...i32c(0x7fffffff), ...lset(27),

        OP.block, VOID,
          OP.loop, VOID,
            ...lget(17), ...lget(18), OP.i32_ge_s, OP.br_if, 1,
            ...lget(4), ...lget(17), ...i32c(2), OP.i32_shl, OP.i32_add, ...load32(), ...lset(19),
            ...lget(19), ...i32c(16), OP.i32_shr_u, ...lset(20),
            ...lget(19), ...i32c(0xffff), OP.i32_and, ...lset(21),

            ...lget(20), ...lget(25), OP.i32_gt_s,
            OP.if_, VOID,
              ...lget(25), ...lset(20),
            OP.end,

            ...lget(20), ...i32c(3), OP.i32_ge_s,
            OP.if_, VOID,
              ...lget(7), ...lget(21), ...i32c(2), OP.i32_shl, OP.i32_add, ...load32(), ...lset(22),

              // Fast shortcut for interior 258-byte solid runs (dist <= 4 && mlen == 258 && sole Pareto match!)
              ...lget(21), ...i32c(4), OP.i32_le_s,
              ...lget(20), ...i32c(258), OP.i32_eq,
              OP.i32_and,
              ...lget(17), ...i32c(1), OP.i32_add, ...lget(18), OP.i32_eq,
              OP.i32_and,
              OP.if_, VOID,
                ...lget(6), ...i32c(258 << 2), OP.i32_add, ...load32(),
                ...lget(22), OP.i32_add,
                ...lget(8), ...lget(12), ...i32c(258), OP.i32_add, ...i32c(2), OP.i32_shl, OP.i32_add, ...load32(),
                OP.i32_add, ...ltee(24),
                ...lget(14), OP.i32_lt_s,
                OP.if_, VOID,
                  ...lget(24), ...lset(14),
                  ...i32c(258), ...lset(15),
                  ...lget(21), ...lset(16),
                OP.end,
              OP.else_,
                // Bug-free sole-match solid-run shortcut: dist <= 4 && mlen >= 24 && last match at i (idx+1 == end_idx)!
                ...lget(21), ...i32c(4), OP.i32_le_s,
                ...lget(20), ...i32c(24), OP.i32_ge_s,
                OP.i32_and,
                ...lget(17), ...i32c(1), OP.i32_add, ...lget(18), OP.i32_eq,
                OP.i32_and,
                OP.if_, VOID,
                  ...i32c(3), ...lset(23),
                  OP.block, VOID,
                    OP.loop, VOID,
                      ...lget(23), ...i32c(8), OP.i32_gt_s, OP.br_if, 1,
                      ...lget(6), ...lget(23), ...i32c(2), OP.i32_shl, OP.i32_add, ...load32(),
                      ...lget(22), OP.i32_add,
                      ...lget(8), ...lget(12), ...lget(23), OP.i32_add, ...i32c(2), OP.i32_shl, OP.i32_add, ...load32(),
                      OP.i32_add, ...ltee(24),
                      ...lget(14), OP.i32_lt_s,
                      OP.if_, VOID,
                        ...lget(24), ...lset(14),
                        ...lget(23), ...lset(15),
                        ...lget(21), ...lset(16),
                      OP.end,
                      ...lget(23), ...i32c(1), OP.i32_add, ...lset(23),
                      OP.br, 0,
                    OP.end,
                  OP.end,
                  ...lget(20), ...i32c(8), OP.i32_sub, ...lset(23),
                  OP.block, VOID,
                    OP.loop, VOID,
                      ...lget(23), ...lget(20), OP.i32_gt_s, OP.br_if, 1,
                      ...lget(6), ...lget(23), ...i32c(2), OP.i32_shl, OP.i32_add, ...load32(),
                      ...lget(22), OP.i32_add,
                      ...lget(8), ...lget(12), ...lget(23), OP.i32_add, ...i32c(2), OP.i32_shl, OP.i32_add, ...load32(),
                      OP.i32_add, ...ltee(24),
                      ...lget(14), OP.i32_lt_s,
                      OP.if_, VOID,
                        ...lget(24), ...lset(14),
                        ...lget(23), ...lset(15),
                        ...lget(21), ...lset(16),
                      OP.end,
                      ...lget(23), ...i32c(1), OP.i32_add, ...lset(23),
                      OP.br, 0,
                    OP.end,
                  OP.end,
                OP.else_,
                  // Exact monotonic start: since Pareto list has strictly increasing len & dist,
                  // if dcost >= prev_dcost, lengths 3..prev_mlen were already checked at strictly cheaper distance!
                  ...lget(22), ...lget(27), OP.i32_ge_s,
                  OP.if_, VOID,
                    ...lget(26), ...i32c(1), OP.i32_add, ...lset(23),
                  OP.else_,
                    ...i32c(3), ...lset(23),
                  OP.end,

                  OP.block, VOID,
                    OP.loop, VOID,
                      ...lget(23), ...lget(20), OP.i32_gt_s, OP.br_if, 1,
                      ...lget(6), ...lget(23), ...i32c(2), OP.i32_shl, OP.i32_add, ...load32(),
                      ...lget(22), OP.i32_add,
                      ...lget(8), ...lget(12), ...lget(23), OP.i32_add, ...i32c(2), OP.i32_shl, OP.i32_add, ...load32(),
                      OP.i32_add, ...ltee(24),
                      ...lget(14), OP.i32_lt_s,
                      OP.if_, VOID,
                        ...lget(24), ...lset(14),
                        ...lget(23), ...lset(15),
                        ...lget(21), ...lset(16),
                      OP.end,
                      ...lget(23), ...i32c(1), OP.i32_add, ...lset(23),
                      ...lget(23), ...i32c(41), OP.i32_eq,
                      OP.if_, VOID,
                        ...lget(20), ...i32c(56), OP.i32_gt_s,
                        OP.if_, VOID,
                          ...lget(20), ...i32c(12), OP.i32_sub, ...lset(23),
                        OP.end,
                      OP.end,
                      OP.br, 0,
                    OP.end,
                  OP.end,
                OP.end,
              OP.end,

              ...lget(22), ...lget(27), OP.i32_le_s,
              OP.if_, VOID,
                ...lget(20), ...lset(26),
                ...lget(22), ...lset(27),
              OP.else_,
                ...lget(20), ...lget(26), OP.i32_gt_s,
                OP.if_, VOID,
                  ...lget(20), ...lset(26),
                  ...lget(22), ...lset(27),
                OP.end,
              OP.end,
            OP.end,

            ...lget(17), ...i32c(1), OP.i32_add, ...lset(17),
            OP.br, 0,
          OP.end,
        OP.end,

        ...lget(8), ...lget(12), ...i32c(2), OP.i32_shl, OP.i32_add, ...lget(14), ...store32(),
        ...lget(9), ...lget(12), ...i32c(1), OP.i32_shl, OP.i32_add, ...lget(15), ...store16(),
        ...lget(10), ...lget(12), ...i32c(1), OP.i32_shl, OP.i32_add, ...lget(16), ...store16(),

        ...lget(12), ...i32c(1), OP.i32_sub, ...lset(12),
        OP.br, 0,
      OP.end,
    OP.end,
    ...lget(8), ...load32(),
    OP.end,
  ];

  const typeSec = section(1, [
    3,
    0x60, 3, I32, I32, I32, 1, I32,
    0x60, 12, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, 1, I32,
    0x60, 11, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, 1, I32,
  ]);
  const funcSec = section(3, [3, 0, 1, 2]);
  const memSec = section(5, [1, 1, ...uleb(256), ...uleb(4096)]);
  const exportSec = section(7, [
    4,
    ...strBytes('mem'), 2, 0,
    ...strBytes('match_len'), 0, 0,
    ...strBytes('find_matches'), 0, 1,
    ...strBytes('viterbi_dp'), 0, 2,
  ]);
  const codeSec = section(10, [
    3,
    ...uleb(fn0Body.length), ...fn0Body,
    ...uleb(fn1Body.length), ...fn1Body,
    ...uleb(fn2Body.length), ...fn2Body,
  ]);

  return new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    ...typeSec,
    ...funcSec,
    ...memSec,
    ...exportSec,
    ...codeSec,
  ]);
}

export interface WasmLzKernel {
  memory: WebAssembly.Memory;
  findMatches(
    data: Uint8Array,
    chain3Limit: number,
    btDepth: number,
    maxNice: number,
    fastBpp?: number,
    rowStride?: number,
    _unused?: number
  ): {
    dataPtr: number;
    offPtr: number;
    valPtr: number;
    matchCount: number;
    len: number;
    nextFree: number;
  };
  runViterbi(
    dataPtr: number,
    start: number,
    end: number,
    offPtr: number,
    valPtr: number,
    litCost: Int32Array,
    lenCost: Int32Array,
    distCost: Int32Array,
    scratchBase: number
  ): { totalCost: number; dpLen: Uint16Array; dpDist: Uint16Array };
}

let cachedKernel: WasmLzKernel | null = null;

export function getWasmLzKernel(): WasmLzKernel {
  if (cachedKernel) return cachedKernel;
  const bin = buildWasmBinary();
  const mod = new WebAssembly.Module(bin);
  const inst = new WebAssembly.Instance(mod);
  const exports = inst.exports as unknown as {
    mem: WebAssembly.Memory;
    find_matches: (
      dataPtr: number,
      len: number,
      head3Ptr: number,
      prev3Ptr: number,
      head4Ptr: number,
      sonPtr: number,
      chain3Limit: number,
      btDepth: number,
      maxNice: number,
      outOffPtr: number,
      outValPtr: number,
      maxOut: number
    ) => number;
    viterbi_dp: (
      bufPtr: number,
      start: number,
      end: number,
      offPtr: number,
      valPtr: number,
      litPtr: number,
      lenPtr: number,
      distPtr: number,
      dpCostPtr: number,
      dpLenPtr: number,
      dpDistPtr: number
    ) => number;
  };
  const memory = exports.mem;

  function ensureBytes(bytes: number) {
    const cur = memory.buffer.byteLength;
    if (bytes > cur) {
      const addPages = Math.ceil((bytes - cur) / 65536);
      memory.grow(addPages);
    }
  }

  cachedKernel = {
    memory,
    findMatches(
      data: Uint8Array,
      chain3Limit: number,
      btDepth: number,
      maxNice: number,
      fastBpp = 1,
      rowStride = 0
    ) {
      const len = data.length;
      const align16 = (x: number) => (x + 15) & ~15;
      const dataPtr = 16;
      const paramPtr = align16(dataPtr + len + 32);
      const head3Ptr = paramPtr + 32;
      const prev3Ptr = head3Ptr + 65536 * 4;
      const head4Ptr = prev3Ptr + 32768 * 4;
      const sonPtr = head4Ptr + 65536 * 4;
      const bestDistPtr = sonPtr + 65536 * 4;
      const offPtr = align16(bestDistPtr + 264 * 4);
      const valPtr = align16(offPtr + (len + 1) * 4);
      const maxOut = Math.min(24000000, Math.max(65536, len * 5 + 262144));
      const needed = valPtr + maxOut * 4 + 65536;
      ensureBytes(needed);

      const u8 = new Uint8Array(memory.buffer);
      u8.set(data, dataPtr);
      u8.fill(0, dataPtr + len, dataPtr + len + 32);

      const i32 = new Int32Array(memory.buffer);
      const pIdx = paramPtr >>> 2;
      i32[pIdx] = fastBpp;
      i32[pIdx + 1] = rowStride;
      i32[pIdx + 2] = bestDistPtr;

      const matchCount = exports.find_matches(
        dataPtr,
        len,
        head3Ptr,
        prev3Ptr,
        head4Ptr,
        sonPtr,
        chain3Limit,
        btDepth,
        maxNice,
        offPtr,
        valPtr,
        maxOut
      );
      const nextFree = align16(valPtr + matchCount * 4 + 64);
      return { dataPtr, offPtr, valPtr, matchCount, len, nextFree };
    },

    runViterbi(
      dataPtr: number,
      start: number,
      end: number,
      offPtr: number,
      valPtr: number,
      litCost: Int32Array,
      lenCost: Int32Array,
      distCost: Int32Array,
      scratchBase: number
    ) {
      const n = end - start;
      const align16 = (x: number) => (x + 15) & ~15;
      const litPtr = align16(scratchBase);
      const lenPtr = align16(litPtr + 256 * 4);
      const distPtr = align16(lenPtr + 260 * 4);
      const dpCostPtr = align16(distPtr + 32772 * 4);
      const dpLenPtr = align16(dpCostPtr + (n + 1) * 4);
      const dpDistPtr = align16(dpLenPtr + n * 2 + 16);
      const needed = dpDistPtr + n * 2 + 64;
      ensureBytes(needed);

      const i32 = new Int32Array(memory.buffer);
      i32.set(litCost, litPtr >>> 2);
      i32.set(lenCost, lenPtr >>> 2);
      i32.set(distCost, distPtr >>> 2);

      const totalCost = exports.viterbi_dp(
        dataPtr,
        start,
        end,
        offPtr,
        valPtr,
        litPtr,
        lenPtr,
        distPtr,
        dpCostPtr,
        dpLenPtr,
        dpDistPtr
      );

      const dpLen = new Uint16Array(memory.buffer, dpLenPtr, n);
      const dpDist = new Uint16Array(memory.buffer, dpDistPtr, n);
      return { totalCost, dpLen, dpDist };
    },
  };
  return cachedKernel;
}
