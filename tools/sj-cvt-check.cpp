// sj-cvt-check.cpp - S16.819 (D325). Proof, on this PC, that the rewritten *_trans4_ns repack/restore kernels
// (ggml-opencl cvt.cl) move exactly the same bytes as the previous ones.
//
// Why: Adreno A6x/A7x compilers miscompile the previous kernels (a private vector read through a uchar*, plus
// ushort8/uint loads from 2-byte-aligned addresses inside packed blocks), so ggml switched the MoE kernels off
// on those GPUs and the phone could not compute the model's experts. The new kernels touch global memory byte
// by byte. This PC has no OpenCL device, so both versions are compiled here as C++ from their OpenCL source
// text (old.inc / new.inc, cut out of cvt.cl by sj-cvt-check.py) behind a few shims, run over every work item
// on random blocks, and compared byte for byte: convert(old) == convert(new), restore(old) == restore(new),
// restore(convert(x)) == x.
//
// Build: cl /nologo /std:c++17 /O2 /EHsc /utf-8 sj-cvt-check.cpp   (old.inc and new.inc next to it)
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstddef>
#include <random>
#include <vector>
#include <string>

typedef uint8_t  uchar;
typedef uint16_t ushort;
typedef uint32_t uint;
typedef uint16_t half;

#define kernel static
#define global
#define __global
#pragma warning(disable: 4068 4244 4267 4146)

static thread_local size_t g_gid[3];
static inline size_t get_global_id(int d) { return g_gid[d]; }
static inline uchar convert_uchar(int x) { return (uchar)x; }

struct uint4 { uint x, y, z, w; };
struct ushort8 {
    ushort s[8];
    ushort8() = default;
    ushort8(int v) { for (int i = 0; i < 8; ++i) s[i] = (ushort)v; }
};
static inline uint4   as_uint4(ushort8 v)  { uint4 r; std::memcpy(&r, &v, 16); return r; }
static inline ushort8 as_ushort8(uint4 v)  { ushort8 r; std::memcpy(&r, &v, 16); return r; }
static_assert(sizeof(uint4) == 16 && sizeof(ushort8) == 16, "vector shims");

#define QK4_0 32
#define QK4_1 32
#define QK5_0 32
#define QK5_1 32
#define QK_K 256
#define K_SCALE_SIZE (3 * QK_K / 64)
#define QK_MXFP4 32

struct block_q4_0  { half d; uchar qs[QK4_0 / 2]; };
struct block_q4_1  { half d; half m; uchar qs[QK4_1 / 2]; };
struct block_q5_0  { half d; uchar qh[4]; uchar qs[QK5_0 / 2]; };
struct block_q5_1  { half d; half m; uchar qh[4]; uchar qs[QK5_1 / 2]; };
struct block_q4_K  { half d; half dm; uchar s[K_SCALE_SIZE]; uchar q[QK_K / 2]; };
struct block_q5_K  { half d; half dm; uchar s[K_SCALE_SIZE]; uchar qh[QK_K / 8]; uchar qs[QK_K / 2]; };
struct block_q6_K  { uchar ql[QK_K / 2]; uchar qh[QK_K / 4]; int8_t scales[QK_K / 16]; half d; };
struct block_mxfp4 { uchar e; uchar qs[QK_MXFP4 / 2]; };
static_assert(sizeof(block_q4_0) == 18 && sizeof(block_q4_1) == 20 && sizeof(block_q5_0) == 22 &&
              sizeof(block_q5_1) == 24 && sizeof(block_q4_K) == 144 && sizeof(block_q5_K) == 176 &&
              sizeof(block_q6_K) == 210 && sizeof(block_mxfp4) == 17, "block layouts as in ggml");

namespace oldk {
#include "old.inc"
}
namespace newk {
#include "new.inc"
}

// ★Sovereign 0003 (21.10): the phone's compiler (Adreno 750, E031.45) widens a byte as SIGNED - live, the q5_0 round
// trip of the S16.819 kernels came back wrong first at byte 7 of 22 (low-nibble bytes right, high-nibble ones wrong).
// The same kernels are built once more here with a signed uchar (every byte value, cast constant and byte argument
// then widens with its sign): the 0003 kernels must move exactly the same bytes as with an unsigned one, and the
// S16.819 kernels (s819.inc, when given) must show the phone's pattern - proof that the cause is understood.
namespace sgn {
typedef int8_t uchar;
static inline uchar convert_uchar(int x) { return (uchar)x; }
struct block_q4_0  { half d; uchar qs[QK4_0 / 2]; };
struct block_q4_1  { half d; half m; uchar qs[QK4_1 / 2]; };
struct block_q5_0  { half d; uchar qh[4]; uchar qs[QK5_0 / 2]; };
struct block_q5_1  { half d; half m; uchar qh[4]; uchar qs[QK5_1 / 2]; };
struct block_q4_K  { half d; half dm; uchar s[K_SCALE_SIZE]; uchar q[QK_K / 2]; };
struct block_q5_K  { half d; half dm; uchar s[K_SCALE_SIZE]; uchar qh[QK_K / 8]; uchar qs[QK_K / 2]; };
struct block_q6_K  { uchar ql[QK_K / 2]; uchar qh[QK_K / 4]; int8_t scales[QK_K / 16]; half d; };
struct block_mxfp4 { uchar e; uchar qs[QK_MXFP4 / 2]; };
namespace k0003 {
#include "new.inc"
}
}

#ifdef SJ_HAVE_S819
// ★Sovereign 0003: a model of the phone's compiler as the live round trip showed it - a byte loads and widens
// correctly (d and qh came back whole), but (byte & mask) >> n is done on the 8-bit value with an ARITHMETIC shift.
// The S16.819 q5_0 kernels built on such a byte must reproduce the phone: d, qh and the low-nibble bytes whole,
// the high-nibble (odd) qs bytes broken.
namespace ash {
struct ab {
    uint8_t v;
    ab() = default;
    constexpr ab(int x) : v((uint8_t) x) {}
    constexpr ab(uint x) : v((uint8_t) x) {}
    operator uint() const { return v; }
};
static inline ab  operator&(ab a, ab b)  { return ab(int(a.v & b.v)); }
static inline ab  operator|(ab a, ab b)  { return ab(int(a.v | b.v)); }
static inline ab  operator>>(ab a, int n) { return ab(int(int8_t(a.v) >> n)); }   // the narrowed, arithmetic shift
static inline int operator<<(ab a, int n) { return int(a.v) << n; }
static inline int operator|(ab a, int b) { return int(a.v) | b; }
static inline int operator|(int a, ab b) { return a | int(b.v); }
typedef ab uchar;
struct block_q5_0 { half d; uchar qh[4]; uchar qs[QK5_0 / 2]; };
static_assert(sizeof(block_q5_0) == 22, "q5_0 block as in ggml");
#include "s819_q5_0.inc"
}
#endif

static std::mt19937 rng(20261015);
template <class T> static void fill_random(std::vector<T> & v) {
    uchar * p = (uchar *)v.data();
    for (size_t i = 0; i < v.size() * sizeof(T); ++i) p[i] = (uchar)(rng() & 0xFF);
}
template <class T> static std::vector<T> filled(size_t n, uchar pattern) {
    std::vector<T> v(n);
    std::memset(v.data(), pattern, n * sizeof(T));
    return v;
}
template <class T> static bool same(const std::vector<T> & a, const std::vector<T> & b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

// every work item of a {ceil(M/64)*64, K/qk, E} launch, like the host code does
template <class F> static void launch(uint M, uint nblk, uint E, F f) {
    const size_t gx = ((M + 63) / 64) * 64;
    for (size_t z = 0; z < E; ++z)
        for (size_t y = 0; y < nblk; ++y)
            for (size_t x = 0; x < gx; ++x) { g_gid[0] = x; g_gid[1] = y; g_gid[2] = z; f(); }
}

static int failures = 0;
static void report(const char * what, bool ok) {
    std::printf("  %-44s %s\n", what, ok ? "OK" : "DIFFERS");
    if (!ok) ++failures;
}

// 16-byte-quant types with qh/m/e variations, described by lambdas
template <class Blk, class ConvOld, class ConvNew, class RestOld, class RestNew, class Arrays>
static void check(const char * name, uint qk, uint M, uint K, uint E, ConvOld co, ConvNew cn, RestOld ro, RestNew rn, Arrays mk) {
    const uint nblk = K / qk;
    std::vector<Blk> src(size_t(E) * M * nblk);
    fill_random(src);
    auto a_old = mk(nblk, M, E, 0xCD), a_new = mk(nblk, M, E, 0xCD);
    launch(M, nblk, E, [&] { co(src.data(), a_old, K, M); });
    launch(M, nblk, E, [&] { cn(src.data(), a_new, K, M); });
    std::printf("%s  (K=%u M=%u E=%u)\n", name, K, M, E);
    report("convert: new == old (every output array)", a_old == a_new);

    // restore from random repacked arrays: old == new
    auto r_in = mk(nblk, M, E, 0x00);
    r_in.randomize();
    std::vector<Blk> d_old = filled<Blk>(src.size(), 0xAB), d_new = filled<Blk>(src.size(), 0xAB);
    launch(M, nblk, E, [&] { ro(r_in, d_old.data(), K, M); });
    launch(M, nblk, E, [&] { rn(r_in, d_new.data(), K, M); });
    report("restore: new == old (random repacked input)", same(d_old, d_new));

    // round trip through the new kernels gives back the original blocks
    std::vector<Blk> back = filled<Blk>(src.size(), 0xAB);
    launch(M, nblk, E, [&] { rn(a_new, back.data(), K, M); });
    report("restore(convert(x)) == x (new)", same(back, src));
}

// ★Sovereign 0003: the 0003 kernels built with a signed byte move the same bytes as with an unsigned one
template <class Blk, class SBlk, class ConvU, class ConvS, class RestU, class RestS, class Arrays>
static void check_signed(const char * name, uint qk, uint M, uint K, uint E, ConvU cu, ConvS cs, RestU ru, RestS rs, Arrays mk) {
    const uint nblk = K / qk;
    std::vector<Blk> src(size_t(E) * M * nblk);
    fill_random(src);
    auto a_u = mk(nblk, M, E, 0xCD), a_s = mk(nblk, M, E, 0xCD);
    launch(M, nblk, E, [&] { cu(src.data(), a_u, K, M); });
    launch(M, nblk, E, [&] { cs(reinterpret_cast<SBlk *>(src.data()), a_s, K, M); });
    std::printf("%s, signed byte  (K=%u M=%u E=%u)\n", name, K, M, E);
    report("convert: signed == unsigned (0003)", a_u == a_s);
    auto r_in = mk(nblk, M, E, 0x00);
    r_in.randomize();
    std::vector<Blk> d_u = filled<Blk>(src.size(), 0xAB), d_s = filled<Blk>(src.size(), 0xAB);
    launch(M, nblk, E, [&] { ru(r_in, d_u.data(), K, M); });
    launch(M, nblk, E, [&] { rs(r_in, reinterpret_cast<SBlk *>(d_s.data()), K, M); });
    report("restore: signed == unsigned (0003)", same(d_u, d_s));
    std::vector<Blk> back = filled<Blk>(src.size(), 0xAB);
    launch(M, nblk, E, [&] { rs(a_s, reinterpret_cast<SBlk *>(back.data()), K, M); });
    report("restore(convert(x)) == x (0003, signed byte)", same(back, src));
}

#define ARR(T, field, n) std::vector<T> field = filled<T>(n, pat);
struct A_q4_0 { std::vector<uint> q; std::vector<half> d;
    bool operator==(const A_q4_0 & o) const { return same(q, o.q) && same(d, o.d); }
    void randomize() { fill_random(q); fill_random(d); } };
struct A_q4_1 { std::vector<uint> q; std::vector<half> d, m;
    bool operator==(const A_q4_1 & o) const { return same(q, o.q) && same(d, o.d) && same(m, o.m); }
    void randomize() { fill_random(q); fill_random(d); fill_random(m); } };
struct A_q5_0 { std::vector<uint> qs, qh; std::vector<half> d;
    bool operator==(const A_q5_0 & o) const { return same(qs, o.qs) && same(qh, o.qh) && same(d, o.d); }
    void randomize() { fill_random(qs); fill_random(qh); fill_random(d); } };
struct A_q5_1 { std::vector<uint> qs, qh; std::vector<half> d, m;
    bool operator==(const A_q5_1 & o) const { return same(qs, o.qs) && same(qh, o.qh) && same(d, o.d) && same(m, o.m); }
    void randomize() { fill_random(qs); fill_random(qh); fill_random(d); fill_random(m); } };
struct A_q4_k { std::vector<uint> q; std::vector<half> d, dm; std::vector<uchar> s;
    bool operator==(const A_q4_k & o) const { return same(q, o.q) && same(d, o.d) && same(dm, o.dm) && same(s, o.s); }
    void randomize() { fill_random(q); fill_random(d); fill_random(dm); fill_random(s); } };
struct A_q5_k { std::vector<uint> qs, qh; std::vector<half> d, dm; std::vector<uchar> s;
    bool operator==(const A_q5_k & o) const { return same(qs, o.qs) && same(qh, o.qh) && same(d, o.d) && same(dm, o.dm) && same(s, o.s); }
    void randomize() { fill_random(qs); fill_random(qh); fill_random(d); fill_random(dm); fill_random(s); } };
struct A_q6_k { std::vector<uint> ql, qh; std::vector<half> d; std::vector<char> s;
    bool operator==(const A_q6_k & o) const { return same(ql, o.ql) && same(qh, o.qh) && same(d, o.d) && same(s, o.s); }
    void randomize() { fill_random(ql); fill_random(qh); fill_random(d); fill_random(s); } };
struct A_mxfp4 { std::vector<uint> q; std::vector<uchar> e;
    bool operator==(const A_mxfp4 & o) const { return same(q, o.q) && same(e, o.e); }
    void randomize() { fill_random(q); fill_random(e); } };

int main() {
    const uchar m0F = 0x0F, mF0 = 0xF0;
    // shapes: rows not a multiple of 64 (the guard), several experts, several K blocks
    const uint M = 70, E = 3;
    for (uint K : {64u, 160u}) {
        check<block_q4_0>("q4_0", QK4_0, M, K, E,
            [](block_q4_0 * s, A_q4_0 & a, uint K, uint M) { oldk::kernel_convert_block_q4_0_trans4_ns(s, a.q.data(), a.d.data(), K, M); },
            [](block_q4_0 * s, A_q4_0 & a, uint K, uint M) { newk::kernel_convert_block_q4_0_trans4_ns(s, a.q.data(), a.d.data(), K, M); },
            [](A_q4_0 & a, block_q4_0 * d, uint K, uint M) { oldk::kernel_restore_block_q4_0_trans4_ns(a.q.data(), a.d.data(), d, K, M); },
            [](A_q4_0 & a, block_q4_0 * d, uint K, uint M) { newk::kernel_restore_block_q4_0_trans4_ns(a.q.data(), a.d.data(), d, K, M); },
            [](uint nb, uint M, uint E, uchar pat) { A_q4_0 a; a.q = filled<uint>(size_t(E)*nb*M*4, pat); a.d = filled<half>(size_t(E)*nb*M, pat); return a; });
        check<block_q4_1>("q4_1", QK4_1, M, K, E,
            [](block_q4_1 * s, A_q4_1 & a, uint K, uint M) { oldk::kernel_convert_block_q4_1_trans4_ns(s, a.q.data(), a.d.data(), a.m.data(), K, M); },
            [](block_q4_1 * s, A_q4_1 & a, uint K, uint M) { newk::kernel_convert_block_q4_1_trans4_ns(s, a.q.data(), a.d.data(), a.m.data(), K, M); },
            [](A_q4_1 & a, block_q4_1 * d, uint K, uint M) { oldk::kernel_restore_block_q4_1_trans4_ns(a.q.data(), a.d.data(), a.m.data(), d, K, M); },
            [](A_q4_1 & a, block_q4_1 * d, uint K, uint M) { newk::kernel_restore_block_q4_1_trans4_ns(a.q.data(), a.d.data(), a.m.data(), d, K, M); },
            [](uint nb, uint M, uint E, uchar pat) { A_q4_1 a; a.q = filled<uint>(size_t(E)*nb*M*4, pat); a.d = filled<half>(size_t(E)*nb*M, pat); a.m = filled<half>(size_t(E)*nb*M, pat); return a; });
        check<block_q5_0>("q5_0", QK5_0, M, K, E,
            [](block_q5_0 * s, A_q5_0 & a, uint K, uint M) { oldk::kernel_convert_block_q5_0_trans4_ns(s, a.qs.data(), a.qh.data(), a.d.data(), K, M); },
            [](block_q5_0 * s, A_q5_0 & a, uint K, uint M) { newk::kernel_convert_block_q5_0_trans4_ns(s, a.qs.data(), a.qh.data(), a.d.data(), K, M); },
            [](A_q5_0 & a, block_q5_0 * d, uint K, uint M) { oldk::kernel_restore_block_q5_0_trans4_ns(a.qs.data(), a.qh.data(), a.d.data(), d, K, M); },
            [](A_q5_0 & a, block_q5_0 * d, uint K, uint M) { newk::kernel_restore_block_q5_0_trans4_ns(a.qs.data(), a.qh.data(), a.d.data(), d, K, M); },
            [](uint nb, uint M, uint E, uchar pat) { A_q5_0 a; a.qs = filled<uint>(size_t(E)*nb*M*4, pat); a.qh = filled<uint>(size_t(E)*nb*M, pat); a.d = filled<half>(size_t(E)*nb*M, pat); return a; });
        check<block_q5_1>("q5_1", QK5_1, M, K, E,
            [](block_q5_1 * s, A_q5_1 & a, uint K, uint M) { oldk::kernel_convert_block_q5_1_trans4_ns(s, a.qs.data(), a.qh.data(), a.d.data(), a.m.data(), K, M); },
            [](block_q5_1 * s, A_q5_1 & a, uint K, uint M) { newk::kernel_convert_block_q5_1_trans4_ns(s, a.qs.data(), a.qh.data(), a.d.data(), a.m.data(), K, M); },
            [](A_q5_1 & a, block_q5_1 * d, uint K, uint M) { oldk::kernel_restore_block_q5_1_trans4_ns(a.qs.data(), a.qh.data(), a.d.data(), a.m.data(), d, K, M); },
            [](A_q5_1 & a, block_q5_1 * d, uint K, uint M) { newk::kernel_restore_block_q5_1_trans4_ns(a.qs.data(), a.qh.data(), a.d.data(), a.m.data(), d, K, M); },
            [](uint nb, uint M, uint E, uchar pat) { A_q5_1 a; a.qs = filled<uint>(size_t(E)*nb*M*4, pat); a.qh = filled<uint>(size_t(E)*nb*M, pat); a.d = filled<half>(size_t(E)*nb*M, pat); a.m = filled<half>(size_t(E)*nb*M, pat); return a; });
        check<block_mxfp4>("mxfp4", QK_MXFP4, M, K, E,
            [](block_mxfp4 * s, A_mxfp4 & a, uint K, uint M) { oldk::kernel_convert_block_mxfp4_trans4_ns(s, a.q.data(), a.e.data(), K, M); },
            [](block_mxfp4 * s, A_mxfp4 & a, uint K, uint M) { newk::kernel_convert_block_mxfp4_trans4_ns(s, a.q.data(), a.e.data(), K, M); },
            [](A_mxfp4 & a, block_mxfp4 * d, uint K, uint M) { oldk::kernel_restore_block_mxfp4_trans4_ns(a.q.data(), a.e.data(), d, K, M); },
            [](A_mxfp4 & a, block_mxfp4 * d, uint K, uint M) { newk::kernel_restore_block_mxfp4_trans4_ns(a.q.data(), a.e.data(), d, K, M); },
            [](uint nb, uint M, uint E, uchar pat) { A_mxfp4 a; a.q = filled<uint>(size_t(E)*nb*M*4, pat); a.e = filled<uchar>(size_t(E)*nb*M, pat); return a; });
    }
    for (uint K : {256u, 768u}) {
        check<block_q4_K>("q4_K", QK_K, M, K, E,
            [=](block_q4_K * s, A_q4_k & a, uint K, uint M) { oldk::kernel_convert_block_q4_k_trans4_ns(s, a.q.data(), a.d.data(), a.dm.data(), a.s.data(), K, M, m0F, mF0); },
            [=](block_q4_K * s, A_q4_k & a, uint K, uint M) { newk::kernel_convert_block_q4_k_trans4_ns(s, a.q.data(), a.d.data(), a.dm.data(), a.s.data(), K, M, m0F, mF0); },
            [=](A_q4_k & a, block_q4_K * d, uint K, uint M) { oldk::kernel_restore_block_q4_k_trans4_ns(a.q.data(), a.d.data(), a.dm.data(), a.s.data(), d, K, M, m0F, mF0); },
            [=](A_q4_k & a, block_q4_K * d, uint K, uint M) { newk::kernel_restore_block_q4_k_trans4_ns(a.q.data(), a.d.data(), a.dm.data(), a.s.data(), d, K, M, m0F, mF0); },
            [](uint nb, uint M, uint E, uchar pat) { A_q4_k a; a.q = filled<uint>(size_t(E)*nb*M*32, pat); a.d = filled<half>(size_t(E)*nb*M, pat); a.dm = filled<half>(size_t(E)*nb*M, pat); a.s = filled<uchar>(size_t(E)*nb*M*K_SCALE_SIZE, pat); return a; });
        check<block_q5_K>("q5_K", QK_K, M, K, E,
            [=](block_q5_K * s, A_q5_k & a, uint K, uint M) { oldk::kernel_convert_block_q5_k_trans4_ns(s, a.qs.data(), a.qh.data(), a.d.data(), a.dm.data(), a.s.data(), K, M, m0F, mF0); },
            [=](block_q5_K * s, A_q5_k & a, uint K, uint M) { newk::kernel_convert_block_q5_k_trans4_ns(s, a.qs.data(), a.qh.data(), a.d.data(), a.dm.data(), a.s.data(), K, M, m0F, mF0); },
            [=](A_q5_k & a, block_q5_K * d, uint K, uint M) { oldk::kernel_restore_block_q5_k_trans4_ns(a.qs.data(), a.qh.data(), a.d.data(), a.dm.data(), a.s.data(), d, K, M, m0F, mF0); },
            [=](A_q5_k & a, block_q5_K * d, uint K, uint M) { newk::kernel_restore_block_q5_k_trans4_ns(a.qs.data(), a.qh.data(), a.d.data(), a.dm.data(), a.s.data(), d, K, M, m0F, mF0); },
            [](uint nb, uint M, uint E, uchar pat) { A_q5_k a; a.qs = filled<uint>(size_t(E)*nb*M*32, pat); a.qh = filled<uint>(size_t(E)*nb*M*8, pat); a.d = filled<half>(size_t(E)*nb*M, pat); a.dm = filled<half>(size_t(E)*nb*M, pat); a.s = filled<uchar>(size_t(E)*nb*M*K_SCALE_SIZE, pat); return a; });
        check<block_q6_K>("q6_K", QK_K, M, K, E,
            [=](block_q6_K * s, A_q6_k & a, uint K, uint M) { oldk::kernel_convert_block_q6_k_trans4_ns(s, a.ql.data(), a.qh.data(), a.d.data(), a.s.data(), K, M, m0F, mF0); },
            [=](block_q6_K * s, A_q6_k & a, uint K, uint M) { newk::kernel_convert_block_q6_k_trans4_ns(s, a.ql.data(), a.qh.data(), a.d.data(), a.s.data(), K, M, m0F, mF0); },
            [=](A_q6_k & a, block_q6_K * d, uint K, uint M) { oldk::kernel_restore_block_q6_k_trans4_ns(a.ql.data(), a.qh.data(), a.d.data(), a.s.data(), d, K, M, m0F, mF0); },
            [=](A_q6_k & a, block_q6_K * d, uint K, uint M) { newk::kernel_restore_block_q6_k_trans4_ns(a.ql.data(), a.qh.data(), a.d.data(), a.s.data(), d, K, M, m0F, mF0); },
            [](uint nb, uint M, uint E, uchar pat) { A_q6_k a; a.ql = filled<uint>(size_t(E)*nb*M*32, pat); a.qh = filled<uint>(size_t(E)*nb*M*16, pat); a.d = filled<half>(size_t(E)*nb*M, pat); a.s = filled<char>(size_t(E)*nb*M*16, pat); return a; });
    }
    // ★Sovereign 0003: the same kernels with a signed byte (the phone's compiler) - every type, same bytes
    auto su = [](std::vector<uchar> & v) { return reinterpret_cast<sgn::uchar *>(v.data()); };
    for (uint K : {64u, 160u, 704u}) {
        check_signed<block_q4_0, sgn::block_q4_0>("q4_0", QK4_0, M, K, E,
            [](block_q4_0 * s, A_q4_0 & a, uint K, uint M) { newk::kernel_convert_block_q4_0_trans4_ns(s, a.q.data(), a.d.data(), K, M); },
            [](sgn::block_q4_0 * s, A_q4_0 & a, uint K, uint M) { sgn::k0003::kernel_convert_block_q4_0_trans4_ns(s, a.q.data(), a.d.data(), K, M); },
            [](A_q4_0 & a, block_q4_0 * d, uint K, uint M) { newk::kernel_restore_block_q4_0_trans4_ns(a.q.data(), a.d.data(), d, K, M); },
            [](A_q4_0 & a, sgn::block_q4_0 * d, uint K, uint M) { sgn::k0003::kernel_restore_block_q4_0_trans4_ns(a.q.data(), a.d.data(), d, K, M); },
            [](uint nb, uint M, uint E, uchar pat) { A_q4_0 a; a.q = filled<uint>(size_t(E)*nb*M*4, pat); a.d = filled<half>(size_t(E)*nb*M, pat); return a; });
        check_signed<block_q4_1, sgn::block_q4_1>("q4_1", QK4_1, M, K, E,
            [](block_q4_1 * s, A_q4_1 & a, uint K, uint M) { newk::kernel_convert_block_q4_1_trans4_ns(s, a.q.data(), a.d.data(), a.m.data(), K, M); },
            [](sgn::block_q4_1 * s, A_q4_1 & a, uint K, uint M) { sgn::k0003::kernel_convert_block_q4_1_trans4_ns(s, a.q.data(), a.d.data(), a.m.data(), K, M); },
            [](A_q4_1 & a, block_q4_1 * d, uint K, uint M) { newk::kernel_restore_block_q4_1_trans4_ns(a.q.data(), a.d.data(), a.m.data(), d, K, M); },
            [](A_q4_1 & a, sgn::block_q4_1 * d, uint K, uint M) { sgn::k0003::kernel_restore_block_q4_1_trans4_ns(a.q.data(), a.d.data(), a.m.data(), d, K, M); },
            [](uint nb, uint M, uint E, uchar pat) { A_q4_1 a; a.q = filled<uint>(size_t(E)*nb*M*4, pat); a.d = filled<half>(size_t(E)*nb*M, pat); a.m = filled<half>(size_t(E)*nb*M, pat); return a; });
        check_signed<block_q5_0, sgn::block_q5_0>("q5_0", QK5_0, M, K, E,
            [](block_q5_0 * s, A_q5_0 & a, uint K, uint M) { newk::kernel_convert_block_q5_0_trans4_ns(s, a.qs.data(), a.qh.data(), a.d.data(), K, M); },
            [](sgn::block_q5_0 * s, A_q5_0 & a, uint K, uint M) { sgn::k0003::kernel_convert_block_q5_0_trans4_ns(s, a.qs.data(), a.qh.data(), a.d.data(), K, M); },
            [](A_q5_0 & a, block_q5_0 * d, uint K, uint M) { newk::kernel_restore_block_q5_0_trans4_ns(a.qs.data(), a.qh.data(), a.d.data(), d, K, M); },
            [](A_q5_0 & a, sgn::block_q5_0 * d, uint K, uint M) { sgn::k0003::kernel_restore_block_q5_0_trans4_ns(a.qs.data(), a.qh.data(), a.d.data(), d, K, M); },
            [](uint nb, uint M, uint E, uchar pat) { A_q5_0 a; a.qs = filled<uint>(size_t(E)*nb*M*4, pat); a.qh = filled<uint>(size_t(E)*nb*M, pat); a.d = filled<half>(size_t(E)*nb*M, pat); return a; });
        check_signed<block_q5_1, sgn::block_q5_1>("q5_1", QK5_1, M, K, E,
            [](block_q5_1 * s, A_q5_1 & a, uint K, uint M) { newk::kernel_convert_block_q5_1_trans4_ns(s, a.qs.data(), a.qh.data(), a.d.data(), a.m.data(), K, M); },
            [](sgn::block_q5_1 * s, A_q5_1 & a, uint K, uint M) { sgn::k0003::kernel_convert_block_q5_1_trans4_ns(s, a.qs.data(), a.qh.data(), a.d.data(), a.m.data(), K, M); },
            [](A_q5_1 & a, block_q5_1 * d, uint K, uint M) { newk::kernel_restore_block_q5_1_trans4_ns(a.qs.data(), a.qh.data(), a.d.data(), a.m.data(), d, K, M); },
            [](A_q5_1 & a, sgn::block_q5_1 * d, uint K, uint M) { sgn::k0003::kernel_restore_block_q5_1_trans4_ns(a.qs.data(), a.qh.data(), a.d.data(), a.m.data(), d, K, M); },
            [](uint nb, uint M, uint E, uchar pat) { A_q5_1 a; a.qs = filled<uint>(size_t(E)*nb*M*4, pat); a.qh = filled<uint>(size_t(E)*nb*M, pat); a.d = filled<half>(size_t(E)*nb*M, pat); a.m = filled<half>(size_t(E)*nb*M, pat); return a; });
        check_signed<block_mxfp4, sgn::block_mxfp4>("mxfp4", QK_MXFP4, M, K, E,
            [](block_mxfp4 * s, A_mxfp4 & a, uint K, uint M) { newk::kernel_convert_block_mxfp4_trans4_ns(s, a.q.data(), a.e.data(), K, M); },
            [su](sgn::block_mxfp4 * s, A_mxfp4 & a, uint K, uint M) { sgn::k0003::kernel_convert_block_mxfp4_trans4_ns(s, a.q.data(), su(a.e), K, M); },
            [](A_mxfp4 & a, block_mxfp4 * d, uint K, uint M) { newk::kernel_restore_block_mxfp4_trans4_ns(a.q.data(), a.e.data(), d, K, M); },
            [su](A_mxfp4 & a, sgn::block_mxfp4 * d, uint K, uint M) { sgn::k0003::kernel_restore_block_mxfp4_trans4_ns(a.q.data(), su(a.e), d, K, M); },
            [](uint nb, uint M, uint E, uchar pat) { A_mxfp4 a; a.q = filled<uint>(size_t(E)*nb*M*4, pat); a.e = filled<uchar>(size_t(E)*nb*M, pat); return a; });
    }
    for (uint K : {256u, 768u, 2816u}) {
        check_signed<block_q4_K, sgn::block_q4_K>("q4_K", QK_K, M, K, E,
            [=](block_q4_K * s, A_q4_k & a, uint K, uint M) { newk::kernel_convert_block_q4_k_trans4_ns(s, a.q.data(), a.d.data(), a.dm.data(), a.s.data(), K, M, m0F, mF0); },
            [=](sgn::block_q4_K * s, A_q4_k & a, uint K, uint M) { sgn::k0003::kernel_convert_block_q4_k_trans4_ns(s, a.q.data(), a.d.data(), a.dm.data(), su(a.s), K, M, m0F, mF0); },
            [=](A_q4_k & a, block_q4_K * d, uint K, uint M) { newk::kernel_restore_block_q4_k_trans4_ns(a.q.data(), a.d.data(), a.dm.data(), a.s.data(), d, K, M, m0F, mF0); },
            [=](A_q4_k & a, sgn::block_q4_K * d, uint K, uint M) { sgn::k0003::kernel_restore_block_q4_k_trans4_ns(a.q.data(), a.d.data(), a.dm.data(), su(a.s), d, K, M, m0F, mF0); },
            [](uint nb, uint M, uint E, uchar pat) { A_q4_k a; a.q = filled<uint>(size_t(E)*nb*M*32, pat); a.d = filled<half>(size_t(E)*nb*M, pat); a.dm = filled<half>(size_t(E)*nb*M, pat); a.s = filled<uchar>(size_t(E)*nb*M*K_SCALE_SIZE, pat); return a; });
        check_signed<block_q5_K, sgn::block_q5_K>("q5_K", QK_K, M, K, E,
            [=](block_q5_K * s, A_q5_k & a, uint K, uint M) { newk::kernel_convert_block_q5_k_trans4_ns(s, a.qs.data(), a.qh.data(), a.d.data(), a.dm.data(), a.s.data(), K, M, m0F, mF0); },
            [=](sgn::block_q5_K * s, A_q5_k & a, uint K, uint M) { sgn::k0003::kernel_convert_block_q5_k_trans4_ns(s, a.qs.data(), a.qh.data(), a.d.data(), a.dm.data(), su(a.s), K, M, m0F, mF0); },
            [=](A_q5_k & a, block_q5_K * d, uint K, uint M) { newk::kernel_restore_block_q5_k_trans4_ns(a.qs.data(), a.qh.data(), a.d.data(), a.dm.data(), a.s.data(), d, K, M, m0F, mF0); },
            [=](A_q5_k & a, sgn::block_q5_K * d, uint K, uint M) { sgn::k0003::kernel_restore_block_q5_k_trans4_ns(a.qs.data(), a.qh.data(), a.d.data(), a.dm.data(), su(a.s), d, K, M, m0F, mF0); },
            [](uint nb, uint M, uint E, uchar pat) { A_q5_k a; a.qs = filled<uint>(size_t(E)*nb*M*32, pat); a.qh = filled<uint>(size_t(E)*nb*M*8, pat); a.d = filled<half>(size_t(E)*nb*M, pat); a.dm = filled<half>(size_t(E)*nb*M, pat); a.s = filled<uchar>(size_t(E)*nb*M*K_SCALE_SIZE, pat); return a; });
        check_signed<block_q6_K, sgn::block_q6_K>("q6_K", QK_K, M, K, E,
            [=](block_q6_K * s, A_q6_k & a, uint K, uint M) { newk::kernel_convert_block_q6_k_trans4_ns(s, a.ql.data(), a.qh.data(), a.d.data(), a.s.data(), K, M, m0F, mF0); },
            [=](sgn::block_q6_K * s, A_q6_k & a, uint K, uint M) { sgn::k0003::kernel_convert_block_q6_k_trans4_ns(s, a.ql.data(), a.qh.data(), a.d.data(), a.s.data(), K, M, m0F, mF0); },
            [=](A_q6_k & a, block_q6_K * d, uint K, uint M) { newk::kernel_restore_block_q6_k_trans4_ns(a.ql.data(), a.qh.data(), a.d.data(), a.s.data(), d, K, M, m0F, mF0); },
            [=](A_q6_k & a, sgn::block_q6_K * d, uint K, uint M) { sgn::k0003::kernel_restore_block_q6_k_trans4_ns(a.ql.data(), a.qh.data(), a.d.data(), a.s.data(), d, K, M, m0F, mF0); },
            [](uint nb, uint M, uint E, uchar pat) { A_q6_k a; a.ql = filled<uint>(size_t(E)*nb*M*32, pat); a.qh = filled<uint>(size_t(E)*nb*M*16, pat); a.d = filled<half>(size_t(E)*nb*M, pat); a.s = filled<char>(size_t(E)*nb*M*16, pat); return a; });
    }

#ifdef SJ_HAVE_S819
    // ★Sovereign 0003: the S16.819 kernels under the narrowed arithmetic shift show the phone's live pattern (q5_0, the model's row of 704)
    {
        const uint K = 704, nblk = K / QK5_0;
        std::vector<block_q5_0> src(size_t(E) * M * nblk);
        fill_random(src);
        A_q5_0 a; a.qs = filled<uint>(size_t(E)*nblk*M*4, 0xCD); a.qh = filled<uint>(size_t(E)*nblk*M, 0xCD); a.d = filled<half>(size_t(E)*nblk*M, 0xCD);
        std::vector<block_q5_0> back = filled<block_q5_0>(src.size(), 0xAB);
        launch(M, nblk, E, [&] { ash::kernel_convert_block_q5_0_trans4_ns(reinterpret_cast<ash::block_q5_0 *>(src.data()), a.qs.data(), a.qh.data(), a.d.data(), K, M); });
        launch(M, nblk, E, [&] { ash::kernel_restore_block_q5_0_trans4_ns(a.qs.data(), a.qh.data(), a.d.data(), reinterpret_cast<ash::block_q5_0 *>(back.data()), K, M); });
        const uchar * x = (const uchar *) src.data(), * y = (const uchar *) back.data();
        const size_t n = src.size() * sizeof(block_q5_0);
        size_t first = n, wrong[22] = {0};
        for (size_t i = 0; i < n; ++i) if (x[i] != y[i]) { if (first == n) first = i; wrong[i % 22]++; }
        bool pattern = first < n;
        for (int p = 0; p < 22; ++p) {
            const bool may_break = p >= 6 && (p - 6) % 2 == 1;   // qs bytes rebuilt from high nibbles
            if (!may_break && wrong[p]) pattern = false;
        }
        std::printf("q5_0, S16.819 kernels, 8-bit arithmetic shift: first wrong byte %zu of %zu; wrong by position in the block:", first, n);
        for (int p = 0; p < 22; ++p) std::printf(" %zu", wrong[p]);
        std::printf("\n");
        report("S16.819 shows the phone's pattern (d, qh, low-nibble bytes whole)", pattern);
    }
#endif

    std::printf(failures ? "FAILED: %d checks differ\n" : "ALL SAME: new repack kernels move exactly the old bytes\n", failures);
    return failures ? 1 : 0;
}
