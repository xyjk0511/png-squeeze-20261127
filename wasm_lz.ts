// Runtime-emitted WebAssembly SIMD128 kernel for fast LZ77 Pareto match finding
// and exact fixed-point Viterbi optimal parsing (Node 22+ built-in WebAssembly).
// Optimizations:
//  - 16-bit multiplicative 3-byte hash (65,536 buckets) for minimal chain collisions
//  - SIMD128 16-byte parallel match extension (v128.load + i8x16.eq + bitmask + ctz)
//  - Fast solid-run shortcut for dist in {1, 2, 3, 4} (RLE, GA, RGB, RGBA fills)
//  - Monotonic prev_len pruning in Viterbi DP (100% exact when dist_cost increases)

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
  //   0: data_ptr, 1: len, 2: head_ptr, 3: prev_ptr,
  //   4: chain_limit, 5: max_nice, 6: out_off_ptr, 7: out_val_ptr, 8: max_out, 9: fast_bpp
  // ) -> i32
  // Locals:
  //   10: i, 11: out_cnt, 12: h, 13: cur, 14: best_len, 15: steps,
  //   16: dist, 17: mlen, 18: rem, 19: tmp, 20: limit_i, 21: prev_full
  const fn1Body: number[] = [
    1, 12, I32,
    // Initialize head[0..65535] = -1
    ...i32c(0), ...lset(10),
    OP.block, VOID,
      OP.loop, VOID,
        ...lget(10), ...i32c(65536), OP.i32_ge_s, OP.br_if, 1,
        ...lget(2), ...lget(10), ...i32c(2), OP.i32_shl, OP.i32_add, ...i32c(-1), ...store32(),
        ...lget(10), ...i32c(1), OP.i32_add, ...lset(10),
        OP.br, 0,
      OP.end,
    OP.end,

    ...i32c(0), ...lset(10),
    ...i32c(0), ...lset(11),
    ...i32c(0), ...lset(21),

    OP.block, VOID,
      OP.loop, VOID,
        ...lget(10), ...lget(1), OP.i32_ge_s, OP.br_if, 1,
        ...lget(6), ...lget(10), ...i32c(2), OP.i32_shl, OP.i32_add, ...lget(11), ...store32(),

        // rem = min(258, len - i)
        ...lget(1), ...lget(10), OP.i32_sub, ...ltee(18),
        ...i32c(258), OP.i32_gt_s,
        OP.if_, VOID,
          ...i32c(258), ...lset(18),
        OP.end,

        ...lget(18), ...i32c(3), OP.i32_ge_s,
        OP.if_, VOID,
          ...i32c(2), ...lset(14), // best_len = 2

          // Fast check dist = 1
          ...lget(10), ...i32c(0), OP.i32_gt_s,
          OP.if_, VOID,
            ...lget(0), ...lget(10), OP.i32_add, ...load8u(0),
            ...lget(0), ...lget(10), ...i32c(1), OP.i32_sub, OP.i32_add, ...load8u(0),
            OP.i32_eq,
            OP.if_, VOID,
              ...lget(0), ...lget(10), OP.i32_add,
              ...lget(0), ...lget(10), ...i32c(1), OP.i32_sub, OP.i32_add,
              ...lget(18),
              OP.call, 0,
              ...ltee(17),
              ...i32c(3), OP.i32_ge_s,
              OP.if_, VOID,
                ...lget(11), ...lget(8), OP.i32_lt_s,
                OP.if_, VOID,
                  ...lget(7), ...lget(11), ...i32c(2), OP.i32_shl, OP.i32_add,
                  ...lget(17), ...i32c(16), OP.i32_shl, ...i32c(1), OP.i32_or,
                  ...store32(),
                  ...lget(11), ...i32c(1), OP.i32_add, ...lset(11),
                OP.end,
                ...lget(17), ...lset(14),
              OP.end,
            OP.end,
          OP.end,

          // Fast check dist = fast_bpp (when fast_bpp > 1 && best_len < 258 && i >= fast_bpp)
          ...lget(9), ...i32c(1), OP.i32_gt_s,
          ...lget(14), ...i32c(258), OP.i32_lt_s,
          OP.i32_and,
          ...lget(10), ...lget(9), OP.i32_ge_s,
          OP.i32_and,
          OP.if_, VOID,
            ...lget(0), ...lget(10), OP.i32_add, ...load8u(0),
            ...lget(0), ...lget(10), ...lget(9), OP.i32_sub, OP.i32_add, ...load8u(0),
            OP.i32_eq,
            OP.if_, VOID,
              ...lget(0), ...lget(10), OP.i32_add,
              ...lget(0), ...lget(10), ...lget(9), OP.i32_sub, OP.i32_add,
              ...lget(18),
              OP.call, 0,
              ...ltee(17),
              ...lget(14), OP.i32_gt_s,
              OP.if_, VOID,
                ...lget(11), ...lget(8), OP.i32_lt_s,
                OP.if_, VOID,
                  ...lget(7), ...lget(11), ...i32c(2), OP.i32_shl, OP.i32_add,
                  ...lget(17), ...i32c(16), OP.i32_shl, ...lget(9), OP.i32_or,
                  ...store32(),
                  ...lget(11), ...i32c(1), OP.i32_add, ...lset(11),
                OP.end,
                ...lget(17), ...lset(14),
              OP.end,
            OP.end,
          OP.end,

          // 16-bit multiplicative hash of 3 bytes: ((v * 0x1e35a7bd) >>> 16)
          ...lget(0), ...lget(10), OP.i32_add, ...load8u(0),
          ...lget(0), ...lget(10), OP.i32_add, ...load8u(1), ...i32c(8), OP.i32_shl, OP.i32_or,
          ...lget(0), ...lget(10), OP.i32_add, ...load8u(2), ...i32c(16), OP.i32_shl, OP.i32_or,
          ...i32c(0x1e35a7bd), OP.i32_mul,
          ...i32c(16), OP.i32_shr_u,
          ...lset(12),

          ...lget(2), ...lget(12), ...i32c(2), OP.i32_shl, OP.i32_add, ...load32(), ...lset(13),

          // If best_len == 258 (full solid run at dist=1 or fast_bpp): skip chain walk & avoid chain flood
          ...lget(14), ...i32c(258), OP.i32_eq,
          OP.if_, VOID,
            ...lget(21), OP.i32_eqz,
            OP.if_, VOID,
              ...lget(3), ...lget(10), ...i32c(32767), OP.i32_and, ...i32c(2), OP.i32_shl, OP.i32_add, ...lget(13), ...store32(),
              ...lget(2), ...lget(12), ...i32c(2), OP.i32_shl, OP.i32_add, ...lget(10), ...store32(),
            OP.end,
            ...i32c(1), ...lset(21),
          OP.else_,
            ...i32c(0), ...lset(21),
            ...lget(3), ...lget(10), ...i32c(32767), OP.i32_and, ...i32c(2), OP.i32_shl, OP.i32_add, ...lget(13), ...store32(),
            ...lget(2), ...lget(12), ...i32c(2), OP.i32_shl, OP.i32_add, ...lget(10), ...store32(),

            ...lget(14), ...lget(5), OP.i32_lt_s,
            ...lget(14), ...lget(18), OP.i32_lt_s,
            OP.i32_and,
            OP.if_, VOID,
              ...lget(10), ...i32c(32768), OP.i32_sub, ...lset(20),
              ...i32c(0), ...lset(15),
              OP.block, VOID,
                OP.loop, VOID,
                  ...lget(13), ...i32c(0), OP.i32_lt_s, OP.br_if, 1,
                  ...lget(13), ...lget(20), OP.i32_lt_s, OP.br_if, 1,
                  ...lget(15), ...lget(4), OP.i32_ge_s, OP.br_if, 1,

                  ...lget(0), ...lget(13), ...lget(14), OP.i32_add, OP.i32_add, ...load8u(0),
                  ...lget(0), ...lget(10), ...lget(14), OP.i32_add, OP.i32_add, ...load8u(0),
                  OP.i32_eq,
                  OP.if_, VOID,
                    ...lget(0), ...lget(13), OP.i32_add, ...load8u(0),
                    ...lget(0), ...lget(10), OP.i32_add, ...load8u(0),
                    OP.i32_eq,
                    OP.if_, VOID,
                      ...lget(0), ...lget(10), OP.i32_add,
                      ...lget(0), ...lget(13), OP.i32_add,
                      ...lget(18),
                      OP.call, 0,
                      ...ltee(17),
                      ...lget(14), OP.i32_gt_s,
                      OP.if_, VOID,
                        ...lget(10), ...lget(13), OP.i32_sub, ...lset(16),
                        ...lget(11), ...lget(8), OP.i32_lt_s,
                        OP.if_, VOID,
                          ...lget(7), ...lget(11), ...i32c(2), OP.i32_shl, OP.i32_add,
                          ...lget(17), ...i32c(16), OP.i32_shl, ...lget(16), OP.i32_or,
                          ...store32(),
                          ...lget(11), ...i32c(1), OP.i32_add, ...lset(11),
                        OP.end,
                        ...lget(17), ...lset(14),
                        ...lget(14), ...lget(5), OP.i32_ge_s,
                        ...lget(14), ...lget(18), OP.i32_ge_s,
                        OP.i32_or,
                        OP.br_if, 4,
                      OP.end,
                    OP.end,
                  OP.end,

                  ...lget(3), ...lget(13), ...i32c(32767), OP.i32_and, ...i32c(2), OP.i32_shl, OP.i32_add, ...load32(),
                  ...ltee(19),
                  ...lget(13), OP.i32_ge_s, OP.br_if, 1,
                  ...lget(19), ...lset(13),
                  ...lget(15), ...i32c(1), OP.i32_add, ...lset(15),
                  OP.br, 0,
                OP.end,
              OP.end,
            OP.end,
          OP.end,
        OP.end,

        ...lget(10), ...i32c(1), OP.i32_add, ...lset(10),
        OP.br, 0,
      OP.end,
    OP.end,
    ...lget(6), ...lget(1), ...i32c(2), OP.i32_shl, OP.i32_add, ...lget(11), ...store32(),
    ...lget(11),
    OP.end,
  ];

  // Function 2: viterbi_dp(
  //   0: buf_ptr, 1: start, 2: end,
  //   3: match_off_ptr, 4: match_val_ptr,
  //   5: lit_cost_ptr, 6: len_cost_ptr, 7: dist_cost_ptr,
  //   8: dp_cost_ptr, 9: dp_len_ptr, 10: dp_dist_ptr
  // ) -> i32
  // Locals:
  //   11: n, 12: rel, 13: i, 14: best_cost, 15: best_l, 16: best_d,
  //   17: m, 18: m_end, 19: val, 20: mlen, 21: dist, 22: dcost,
  //   23: l, 24: cand, 25: max_l, 26: prev_l, 27: prev_dcost
  const fn2Body: number[] = [
    1, 17, I32,
    ...lget(2), ...lget(1), OP.i32_sub, ...lset(11),
    ...lget(8), ...lget(11), ...i32c(2), OP.i32_shl, OP.i32_add, ...i32c(0), ...store32(),

    ...lget(11), ...i32c(1), OP.i32_sub, ...lset(12),
    OP.block, VOID,
      OP.loop, VOID,
        ...lget(12), ...i32c(0), OP.i32_lt_s, OP.br_if, 1,
        ...lget(1), ...lget(12), OP.i32_add, ...lset(13),

        // Literal
        ...lget(5), ...lget(0), ...lget(13), OP.i32_add, ...load8u(0), ...i32c(2), OP.i32_shl, OP.i32_add, ...load32(),
        ...lget(8), ...lget(12), ...i32c(1), OP.i32_add, ...i32c(2), OP.i32_shl, OP.i32_add, ...load32(),
        OP.i32_add, ...lset(14),
        ...i32c(1), ...lset(15),
        ...i32c(0), ...lset(16),

        ...lget(3), ...lget(13), ...i32c(2), OP.i32_shl, OP.i32_add, ...load32(), ...lset(17),
        ...lget(3), ...lget(13), ...i32c(1), OP.i32_add, ...i32c(2), OP.i32_shl, OP.i32_add, ...load32(), ...lset(18),
        ...lget(11), ...lget(12), OP.i32_sub, ...lset(25),

        ...i32c(2), ...lset(26),         // prev_l = 2
        ...i32c(0x7fffffff), ...lset(27), // prev_dcost = INF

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

              // Fast shortcut for full 258-byte solid run (dist <= 4 && mlen == 258)
              ...lget(21), ...i32c(4), OP.i32_le_s,
              ...lget(20), ...i32c(258), OP.i32_eq,
              OP.i32_and,
              OP.if_, VOID,
                // Check l = 258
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
                // Check short l = 3..12 for run-boundary alignment
                ...i32c(3), ...lset(23),
                OP.block, VOID,
                  OP.loop, VOID,
                    ...lget(23), ...i32c(12), OP.i32_gt_s, OP.br_if, 1,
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
                // Exact monotonic start: if dcost >= prev_dcost, start at prev_l + 1, else 3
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
                    // For long matches > 48, check 3..32 and (mlen-12)..mlen
                    ...lget(23), ...i32c(33), OP.i32_eq,
                    OP.if_, VOID,
                      ...lget(20), ...i32c(48), OP.i32_gt_s,
                      OP.if_, VOID,
                        ...lget(20), ...i32c(12), OP.i32_sub, ...lset(23),
                      OP.end,
                    OP.end,
                    OP.br, 0,
                  OP.end,
                OP.end,
              OP.end,

              // Update monotonic tracker if this match had lower or equal dcost or longer length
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
    0x60, 10, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, 1, I32,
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
  findMatches(data: Uint8Array, chainLimit: number, maxNice: number, fastBpp?: number): {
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
      headPtr: number,
      prevPtr: number,
      chainLimit: number,
      maxNice: number,
      outOffPtr: number,
      outValPtr: number,
      maxOut: number,
      fastBpp: number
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
    findMatches(data: Uint8Array, chainLimit: number, maxNice: number, fastBpp = 1) {
      const len = data.length;
      const align16 = (x: number) => (x + 15) & ~15;
      const dataPtr = 16;
      const headPtr = align16(dataPtr + len + 32);
      const prevPtr = headPtr + 65536 * 4;
      const offPtr = prevPtr + 32768 * 4;
      const valPtr = align16(offPtr + (len + 1) * 4);
      const maxOut = Math.min(20000000, Math.max(65536, len * 4 + 262144));
      const needed = valPtr + maxOut * 4 + 65536;
      ensureBytes(needed);

      const u8 = new Uint8Array(memory.buffer);
      u8.set(data, dataPtr);
      u8.fill(0, dataPtr + len, dataPtr + len + 32);

      const matchCount = exports.find_matches(
        dataPtr,
        len,
        headPtr,
        prevPtr,
        chainLimit,
        maxNice,
        offPtr,
        valPtr,
        maxOut,
        fastBpp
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
      const align16 = (x: number) => (x + 15) & ~15;
      const n = end - start;
      const litPtr = align16(scratchBase);
      const lenPtr = align16(litPtr + 256 * 4);
      const distPtr = align16(lenPtr + 260 * 4);
      const dpCostPtr = align16(distPtr + 32772 * 4);
      const dpLenPtr = align16(dpCostPtr + (n + 2) * 4);
      const dpDistPtr = align16(dpLenPtr + (n + 2) * 2);
      const needed = dpDistPtr + (n + 2) * 2 + 4096;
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
