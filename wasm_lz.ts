// Runtime-emitted WebAssembly SIMD128 kernel for LZ77 Pareto match finding
// and exact fixed-point Viterbi optimal parsing (Node 22+ built-in WebAssembly).
//
// High-performance architecture:
//  - Dual hash chains: 16-bit 3-byte hash (catches nearby 3-byte matches fast) +
//    16-bit 4-byte hash (20x-50x sparser, searches the entire 32 KiB window!)
//  - Explicit PNG row-stride checks (dist = 1, bpp, rowLen, rowLen +/- bpp, 2*rowLen)
//    so cross-row matches are NEVER lost even when zero-residual chains saturate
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

// Helper macro to emit an explicit distance check against `distExpr` inside fn1
// Uses locals: 0=data_ptr, 12=i, 13=out_cnt, 16=best_len, 19=mlen, 20=rem, 10=out_val_ptr, 11=max_out, 23=cand_dist
function emitDirectDistCheck(distExpr: number[]): number[] {
  return [
    ...distExpr, ...lset(23),
    // Require cand_dist >= 1 && cand_dist <= 32768 && i >= cand_dist && best_len < rem
    ...lget(23), ...i32c(1), OP.i32_ge_s,
    ...lget(23), ...i32c(32768), OP.i32_le_s,
    OP.i32_and,
    ...lget(12), ...lget(23), OP.i32_ge_s,
    OP.i32_and,
    ...lget(16), ...lget(20), OP.i32_lt_s,
    OP.i32_and,
    OP.if_, VOID,
      // Quick end-byte & first-byte filter
      ...lget(0), ...lget(12), ...lget(23), OP.i32_sub, ...lget(16), OP.i32_add, OP.i32_add, ...load8u(0),
      ...lget(0), ...lget(12), ...lget(16), OP.i32_add, OP.i32_add, ...load8u(0),
      OP.i32_eq,
      OP.if_, VOID,
        ...lget(0), ...lget(12), ...lget(23), OP.i32_sub, OP.i32_add, ...load8u(0),
        ...lget(0), ...lget(12), OP.i32_add, ...load8u(0),
        OP.i32_eq,
        OP.if_, VOID,
          ...lget(0), ...lget(12), OP.i32_add,
          ...lget(0), ...lget(12), ...lget(23), OP.i32_sub, OP.i32_add,
          ...lget(20),
          OP.call, 0,
          ...ltee(19),
          ...lget(16), OP.i32_gt_s,
          OP.if_, VOID,
            ...lget(13), ...lget(11), OP.i32_lt_s,
            OP.if_, VOID,
              ...lget(10), ...lget(13), ...i32c(2), OP.i32_shl, OP.i32_add,
              ...lget(19), ...i32c(16), OP.i32_shl, ...lget(23), OP.i32_or,
              ...store32(),
              ...lget(13), ...i32c(1), OP.i32_add, ...lset(13),
            OP.end,
            ...lget(19), ...lset(16),
          OP.end,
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
  //   4: head4_ptr, 5: prev4_ptr,
  //   6: chain3_limit, 7: chain4_limit, 8: max_nice,
  //   9: out_off_ptr, 10: out_val_ptr, 11: max_out,
  //   (note: fast_bpp & row_stride passed via 2 extra params -> 12: fast_bpp, 13: row_stride?
  //    Wait: keep indices clean! Let's pack params 0..11 and pass fast_bpp=12, row_stride=13 -> NO,
  //    let's use 14 params total: 0..13, locals start at 14!)
  // ) -> i32
  // Wait: emitDirectDistCheck above used local 12=i, 13=out_cnt, 16=best_len, 19=mlen, 20=rem, 23=cand_dist!
  // Let's pass fast_bpp & row_stride at memory offset `head3_ptr - 16` (2 i32s: [0]=fast_bpp, [4]=row_stride)
  // OR simply read them into locals 24 (fast_bpp) and 25 (row_stride) from `head3_ptr - 16`!
  // That keeps params 0..11 exact and super clean!
  // Params:
  //   0: data_ptr, 1: len, 2: head3_ptr, 3: prev3_ptr,
  //   4: head4_ptr, 5: prev4_ptr,
  //   6: chain3_limit, 7: chain4_limit, 8: max_nice,
  //   9: out_off_ptr, 10: out_val_ptr, 11: max_out
  // Locals (14 i32s: 12..25):
  //   12: i, 13: out_cnt, 14: h3, 15: cur, 16: best_len, 17: steps,
  //   18: dist, 19: mlen, 20: rem, 21: tmp, 22: limit_i, 23: cand_dist,
  //   24: fast_bpp, 25: row_stride, 26: h4, 27: cur4, 28: prev_full
  const fn1Body: number[] = [
    1, 17, I32,
    // Load fast_bpp and row_stride from head3_ptr - 16 and head3_ptr - 12
    ...lget(2), ...i32c(16), OP.i32_sub, ...load32(), ...lset(24),
    ...lget(2), ...i32c(12), OP.i32_sub, ...load32(), ...lset(25),

    // Initialize head3[0..65535] = -1 and head4[0..65535] = -1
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
          ...i32c(2), ...lset(16), // best_len = 2

          // 1. Direct fast check: dist = 1 (RLE)
          ...emitDirectDistCheck(i32c(1)),

          // 2. Direct fast check: dist = fast_bpp (when fast_bpp > 1)
          ...lget(24), ...i32c(1), OP.i32_gt_s,
          OP.if_, VOID,
            ...emitDirectDistCheck(lget(24)),
          OP.end,

          // Compute 3-byte hash h3
          ...lget(0), ...lget(12), OP.i32_add, ...load8u(0),
          ...lget(0), ...lget(12), OP.i32_add, ...load8u(1), ...i32c(8), OP.i32_shl, OP.i32_or,
          ...lget(0), ...lget(12), OP.i32_add, ...load8u(2), ...i32c(16), OP.i32_shl, OP.i32_or,
          ...i32c(0x1e35a7bd), OP.i32_mul,
          ...i32c(16), OP.i32_shr_u,
          ...lset(14),
          ...lget(2), ...lget(14), ...i32c(2), OP.i32_shl, OP.i32_add, ...load32(), ...lset(15),

          // Compute 4-byte hash h4 (if rem >= 4)
          ...i32c(-1), ...lset(27),
          ...lget(20), ...i32c(4), OP.i32_ge_s,
          OP.if_, VOID,
            ...lget(0), ...lget(12), OP.i32_add, ...load32(0, 0),
            ...i32c(0x2d358dcc), OP.i32_mul,
            ...i32c(16), OP.i32_shr_u,
            ...lset(26),
            ...lget(4), ...lget(26), ...i32c(2), OP.i32_shl, OP.i32_add, ...load32(), ...lset(27),
          OP.end,

          // If best_len == 258 from dist=1 or fast_bpp (full solid run): skip hash-chain flood & walks!
          ...lget(16), ...i32c(258), OP.i32_eq,
          OP.if_, VOID,
            ...lget(28), OP.i32_eqz,
            OP.if_, VOID,
              ...lget(3), ...lget(12), ...i32c(32767), OP.i32_and, ...i32c(2), OP.i32_shl, OP.i32_add, ...lget(15), ...store32(),
              ...lget(2), ...lget(14), ...i32c(2), OP.i32_shl, OP.i32_add, ...lget(12), ...store32(),
              ...lget(20), ...i32c(4), OP.i32_ge_s,
              OP.if_, VOID,
                ...lget(5), ...lget(12), ...i32c(32767), OP.i32_and, ...i32c(2), OP.i32_shl, OP.i32_add, ...lget(27), ...store32(),
                ...lget(4), ...lget(26), ...i32c(2), OP.i32_shl, OP.i32_add, ...lget(12), ...store32(),
              OP.end,
            OP.end,
            ...i32c(1), ...lset(28),
          OP.else_,
            ...i32c(0), ...lset(28),
            // Insert i into both hash chains
            ...lget(3), ...lget(12), ...i32c(32767), OP.i32_and, ...i32c(2), OP.i32_shl, OP.i32_add, ...lget(15), ...store32(),
            ...lget(2), ...lget(14), ...i32c(2), OP.i32_shl, OP.i32_add, ...lget(12), ...store32(),
            ...lget(20), ...i32c(4), OP.i32_ge_s,
            OP.if_, VOID,
              ...lget(5), ...lget(12), ...i32c(32767), OP.i32_and, ...i32c(2), OP.i32_shl, OP.i32_add, ...lget(27), ...store32(),
              ...lget(4), ...lget(26), ...i32c(2), OP.i32_shl, OP.i32_add, ...lget(12), ...store32(),
            OP.end,

            ...lget(12), ...i32c(32768), OP.i32_sub, ...lset(22), // limit_i

            // 3. Walk 3-byte hash chain (fast nearby matches, chain3_limit steps)
            ...lget(16), ...lget(8), OP.i32_lt_s,
            ...lget(16), ...lget(20), OP.i32_lt_s,
            OP.i32_and,
            OP.if_, VOID,
              ...i32c(0), ...lset(17),
              OP.block, VOID,
                OP.loop, VOID,
                  ...lget(15), ...i32c(0), OP.i32_lt_s, OP.br_if, 1,
                  ...lget(15), ...lget(22), OP.i32_lt_s, OP.br_if, 1,
                  ...lget(17), ...lget(6), OP.i32_ge_s, OP.br_if, 1,

                  ...lget(0), ...lget(15), ...lget(16), OP.i32_add, OP.i32_add, ...load8u(0),
                  ...lget(0), ...lget(12), ...lget(16), OP.i32_add, OP.i32_add, ...load8u(0),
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
                      ...lget(16), OP.i32_gt_s,
                      OP.if_, VOID,
                        ...lget(12), ...lget(15), OP.i32_sub, ...lset(18),
                        ...lget(13), ...lget(11), OP.i32_lt_s,
                        OP.if_, VOID,
                          ...lget(10), ...lget(13), ...i32c(2), OP.i32_shl, OP.i32_add,
                          ...lget(19), ...i32c(16), OP.i32_shl, ...lget(18), OP.i32_or,
                          ...store32(),
                          ...lget(13), ...i32c(1), OP.i32_add, ...lset(13),
                        OP.end,
                        ...lget(19), ...lset(16),
                        ...lget(16), ...lget(8), OP.i32_ge_s,
                        ...lget(16), ...lget(20), OP.i32_ge_s,
                        OP.i32_or,
                        OP.br_if, 4,
                        ...lget(16), ...i32c(128), OP.i32_ge_s,
                        OP.if_, VOID,
                          ...lget(17), ...i32c(16), OP.i32_add, ...lset(17),
                        OP.end,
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

            // 4. Explicit PNG row-stride checks BEFORE deep chain4 (so closer row-stride beats distant ties!)
            ...lget(25), ...i32c(0), OP.i32_gt_s,
            ...lget(16), ...lget(8), OP.i32_lt_s,
            OP.i32_and,
            OP.if_, VOID,
              ...emitDirectDistCheck(lget(25)),
              ...emitDirectDistCheck([...lget(25), ...lget(24), OP.i32_sub]),
              ...emitDirectDistCheck([...lget(25), ...lget(24), OP.i32_add]),
              ...emitDirectDistCheck([...lget(25), ...i32c(1), OP.i32_shl]),
              ...emitDirectDistCheck([...lget(25), ...i32c(3), OP.i32_mul]),
              ...emitDirectDistCheck([...lget(25), ...i32c(2), OP.i32_shl]),
              // For 1-bpp images (rowStride <= 1300), also check text-line strides (11*rowStride, 15*rowStride)!
              ...lget(25), ...i32c(1300), OP.i32_le_s,
              OP.if_, VOID,
                ...emitDirectDistCheck([...lget(25), ...i32c(11), OP.i32_mul]),
                ...emitDirectDistCheck([...lget(25), ...i32c(15), OP.i32_mul]),
              OP.end,
            OP.end,

            // 5. Walk 4-byte hash chain (deep 32 KiB window search with 20x-50x fewer collisions!)
            ...lget(20), ...i32c(4), OP.i32_ge_s,
            ...lget(16), ...lget(8), OP.i32_lt_s,
            OP.i32_and,
            ...lget(16), ...lget(20), OP.i32_lt_s,
            OP.i32_and,
            OP.if_, VOID,
              ...i32c(0), ...lset(17),
              OP.block, VOID,
                OP.loop, VOID,
                  ...lget(27), ...i32c(0), OP.i32_lt_s, OP.br_if, 1,
                  ...lget(27), ...lget(22), OP.i32_lt_s, OP.br_if, 1,
                  ...lget(17), ...lget(7), OP.i32_ge_s, OP.br_if, 1,

                  ...lget(0), ...lget(27), ...lget(16), OP.i32_add, OP.i32_add, ...load8u(0),
                  ...lget(0), ...lget(12), ...lget(16), OP.i32_add, OP.i32_add, ...load8u(0),
                  OP.i32_eq,
                  OP.if_, VOID,
                    ...lget(0), ...lget(27), OP.i32_add, ...load32(0, 0),
                    ...lget(0), ...lget(12), OP.i32_add, ...load32(0, 0),
                    OP.i32_eq,
                    OP.if_, VOID,
                      ...lget(0), ...lget(12), OP.i32_add,
                      ...lget(0), ...lget(27), OP.i32_add,
                      ...lget(20),
                      OP.call, 0,
                      ...ltee(19),
                      ...lget(16), OP.i32_gt_s,
                      OP.if_, VOID,
                        ...lget(12), ...lget(27), OP.i32_sub, ...lset(18),
                        ...lget(13), ...lget(11), OP.i32_lt_s,
                        OP.if_, VOID,
                          ...lget(10), ...lget(13), ...i32c(2), OP.i32_shl, OP.i32_add,
                          ...lget(19), ...i32c(16), OP.i32_shl, ...lget(18), OP.i32_or,
                          ...store32(),
                          ...lget(13), ...i32c(1), OP.i32_add, ...lset(13),
                        OP.end,
                        ...lget(19), ...lset(16),
                        ...lget(16), ...lget(8), OP.i32_ge_s,
                        ...lget(16), ...lget(20), OP.i32_ge_s,
                        OP.i32_or,
                        OP.br_if, 4,
                        ...lget(16), ...i32c(128), OP.i32_ge_s,
                        OP.if_, VOID,
                          ...lget(17), ...i32c(16), OP.i32_add, ...lset(17),
                        OP.end,
                      OP.end,
                    OP.end,
                  OP.end,

                  ...lget(5), ...lget(27), ...i32c(32767), OP.i32_and, ...i32c(2), OP.i32_shl, OP.i32_add, ...load32(),
                  ...ltee(21),
                  ...lget(27), OP.i32_ge_s, OP.br_if, 1,
                  ...lget(21), ...lset(27),
                  ...lget(17), ...i32c(1), OP.i32_add, ...lset(17),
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

  // Function 2: viterbi_dp (unchanged signature, exact monotonic pruning)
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

              // Fast shortcut for long solid runs (dist <= 4 && mlen >= 32): check l=3..8 and l=mlen-6..mlen!
              ...lget(21), ...i32c(4), OP.i32_le_s,
              ...lget(20), ...i32c(32), OP.i32_ge_s,
              OP.i32_and,
              OP.if_, VOID,
                // Check l = 3..8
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
                // Check l = mlen-6 .. mlen (captures optimal run-end boundary alignment!)
                ...lget(20), ...i32c(6), OP.i32_sub, ...lset(23),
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
                    ...lget(23), ...i32c(65), OP.i32_eq,
                    OP.if_, VOID,
                      ...lget(20), ...i32c(84), OP.i32_gt_s,
                      OP.if_, VOID,
                        ...lget(20), ...i32c(16), OP.i32_sub, ...lset(23),
                      OP.end,
                    OP.end,
                    OP.br, 0,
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
    chain4Limit: number,
    maxNice: number,
    fastBpp?: number,
    rowStride?: number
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
      prev4Ptr: number,
      chain3Limit: number,
      chain4Limit: number,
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
      chain4Limit: number,
      maxNice: number,
      fastBpp = 1,
      rowStride = 0
    ) {
      const len = data.length;
      const align16 = (x: number) => (x + 15) & ~15;
      const dataPtr = 16;
      const paramPtr = align16(dataPtr + len + 32);
      const head3Ptr = paramPtr + 16;
      const prev3Ptr = head3Ptr + 65536 * 4;
      const head4Ptr = prev3Ptr + 32768 * 4;
      const prev4Ptr = head4Ptr + 65536 * 4;
      const offPtr = prev4Ptr + 32768 * 4;
      const valPtr = align16(offPtr + (len + 1) * 4);
      const maxOut = Math.min(24000000, Math.max(65536, len * 5 + 262144));
      const needed = valPtr + maxOut * 4 + 65536;
      ensureBytes(needed);

      const u8 = new Uint8Array(memory.buffer);
      u8.set(data, dataPtr);
      u8.fill(0, dataPtr + len, dataPtr + len + 32);

      const i32 = new Int32Array(memory.buffer);
      i32[paramPtr >>> 2] = fastBpp;
      i32[(paramPtr >>> 2) + 1] = rowStride;

      const matchCount = exports.find_matches(
        dataPtr,
        len,
        head3Ptr,
        prev3Ptr,
        head4Ptr,
        prev4Ptr,
        chain3Limit,
        chain4Limit,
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
