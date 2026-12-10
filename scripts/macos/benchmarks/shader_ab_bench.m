// shader_ab_bench: bit-exact A/B verifier and GPU-time microbenchmark for one
// compute shader as MetalVI runs it (Metal Shader Converter ABI), without Wine.
//
// Build (scripts/macos/bench-shader-ab.sh does this and caches the binary):
//   clang -fobjc-arc -O2 -I/usr/local/include -framework Metal -framework Foundation \
//     scripts/macos/benchmarks/shader_ab_bench.m -o /tmp/shader_ab_bench
// Without metal_irconverter.h only --base-msl/--new-msl inputs work.
//
// libmetalirconverter is opened at run time (--irconverter-lib, then
// $METAL_IRCONVERTER_LIB, then the standard install paths), so one binary
// serves any converter build. The converter is configured as
// native/victorymetal/src/unix/msc_unix.c configures it: root signature 1.1,
// both heaps directly indexed, IRCompilerSetMinimumGPUFamily,
// IRCompilerSetMinimumDeploymentTarget(macOS), IRCompilerSetCompatibilityFlags,
// descriptor range flags on one-view tables.
//
// Bindings (crates/victory-metal/src/msc.rs, ir.rs): view heap at buffer 0,
// sampler heap at buffer 1, top-level argument buffer at buffer 2 (immutable
// with the PSO hints on). The root layout is victory's
// (crates/victory-gpu/src/backend/metal_compute_encode_v3.rs root_layout_into):
// user-data constants b0 space0, root CBVs, root SRVs, root UAVs in space 1;
// SRVs t255/t254/t240/t241 and UAVs u253/u231 stay root descriptors, every other
// root SRV/UAV is a one-view descriptor table. Without --root the layout comes
// from the DXIL container's PSV0 bindings.
//
// Exit codes: 0 pass, 1 verify mismatch, 2 usage or setup error, 3 GPU command
// buffer error (fault), 4 an arm is not deterministic across runs.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dlfcn.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if __has_include(<metal_irconverter/metal_irconverter.h>)
#include <metal_irconverter/metal_irconverter.h>
#define HAVE_IRCONVERTER 1
#else
#define HAVE_IRCONVERTER 0
#endif

#define EXIT_MISMATCH 1
#define EXIT_USAGE 2
#define EXIT_GPU 3
#define EXIT_UNSTABLE 4

// victory-shader emit constants (crates/victory-shader/src/emit/shader.rs).
#define USER_DATA_SPACE 0u
#define ROOT_CBV_SPACE 1u
#define SLOT_STRIDES 255u
#define SLOT_MEMORY 254u
#define SLOT_FAULTS 253u
#define SLOT_SAMPLER_HEAP 241u
#define SLOT_VIEW_ADDRESSES 240u
#define SLOT_CONST_WINDOW_FAULTS 231u
#define SLOT_STRIDES_COUNT (1u << 21)
#define OURS_BYTES (16u << 20) /* 2 * SLOT_STRIDES_COUNT dwords; MEMORY_PAGES * 8 */
#define CBV_BYTES 65536u      /* the largest D3D12 constant buffer */
#define ENTRY_BYTES 24u        /* IRDescriptorTableEntry */

static void die(int code, const char *fmt, ...) __attribute__((format(printf, 2, 3), noreturn));
static void die(int code, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "shader_ab_bench: ");
    vfprintf(stderr, fmt, ap);
    fprintf(stderr, "\n");
    va_end(ap);
    exit(code);
}

// ---------------------------------------------------------------- options

enum { FILL_ZERO, FILL_SMALL, FILL_RANDOM, FILL_EDGE };
enum { TEX_2D, TEX_2DARRAY, TEX_3D, TEX_CUBE, TEX_BUFFER, TEX_KINDS };
static const char *const kTexNames[TEX_KINDS] = {"2d", "2darray", "3d", "cube", "buffer"};

#define MAX_SLOT_TEX 64
#define MAX_USER 64

typedef struct {
    const char *base_dxil, *new_dxil, *base_lib, *new_lib, *base_msl, *new_msl;
    const char *entry, *irconverter_lib, *root, *save_metallib;
    uint32_t grid[3], threads[3];
    int threads_set;
    uint32_t compat, desc_flags;
    const char *gpu_family, *deploy;
    int iters, warmup, batch, verify_runs, verify_only;
    uint64_t seed;
    uint32_t out_bufs, buf_kb, heap_slots, sampler_slots, user_dwords, static_samplers, view_stride;
    int static_samplers_set;
    int fill_user, fill_cbv, fill_buf;
    uint32_t user_data[MAX_USER];
    int user_data_n;
    int heap_tex;
    uint32_t slot_tex_slot[MAX_SLOT_TEX];
    int slot_tex_kind[MAX_SLOT_TEX];
    int slot_tex_n;
    int tex_format; /* 0 rgba16f, 1 rgba32f, 2 r32u, 3 rgba8 */
    long ulp;       /* -1: bit-exact */
    int pso_hints, tg_cap;
} Opts;

static void usage(void) __attribute__((noreturn));
static void usage(void) {
    fprintf(stderr,
        "usage: shader_ab_bench (--base-dxil F --new-dxil F | --base-metallib F --new-metallib F |\n"
        "                        --base-msl F --new-msl F) [options]\n"
        "  --grid X,Y,Z          threadgroups to dispatch (D3D Dispatch), default 64,1,1\n"
        "  --threads X,Y,Z       threads per group (default: MSC reflection, else DXIL PSV0; 64,1,1 for MSL)\n"
        "  --entry NAME          function name (default: reflection, else the first kernel)\n"
        "  --root SPEC           root layout, comma list in root parameter order:\n"
        "                        const:N cbv:R srv:R uav:R tsrv:R tuav:R (space 1, const space 0;\n"
        "                        append @S for another space). Default: victory's layout from PSV0\n"
        "  --user-dwords N       dwords of the user-data constants when derived (default 64)\n"
        "  --static-samplers N   static samplers s0..sN-1 space0 (default: from PSV0)\n"
        "  --compat 0xMASK       IRCompatibilityFlags (default 0x20d; default|bounds|none)\n"
        "  --desc-flags 0xMASK   descriptor range flags of one-view tables (default 0x0)\n"
        "  --gpu-family NAME     apple7|apple8|apple9|apple10|metal3 (default apple9)\n"
        "  --deploy VER|none     minimum macOS deployment target (default 15.0)\n"
        "  --irconverter-lib P   libmetalirconverter.dylib (else $METAL_IRCONVERTER_LIB, standard paths)\n"
        "  --iters N             timed A B pairs (default 200), --warmup N (default 20)\n"
        "  --batch N             dispatches per command buffer (default 1; time is per dispatch)\n"
        "  --verify-only         skip timing; --verify-runs N (default 3)\n"
        "  --ulp N               accept float dwords within N ulp (default: bit-exact)\n"
        "  --seed N              pattern seed (default 42)\n"
        "  --out-bufs N          distinct heap buffer views (default 16), --buf-kb K each (default 1024)\n"
        "  --heap-slots N        view heap entries (default 1024), --sampler-slots N (default 64)\n"
        "  --heap-tex KIND       texture behind heap entries: 2d|2darray|3d|cube|buffer (default 2d)\n"
        "  --slot-tex I:KIND,..  per heap slot texture kind overrides\n"
        "  --tex-format F        rgba16f|rgba32f|r32u|rgba8 (default rgba16f)\n"
        "  --view-stride N       SLOT_STRIDES dword per heap slot (default 16)\n"
        "  --fill-user M, --fill-cbv M, --fill-buf M   zero|small|random|edge\n"
        "                        (defaults small, small, edge)\n"
        "  --user-data V,V,..    leading user-data dwords (hex or decimal)\n"
        "  --pso-hints on|off    victory's compute PSO hints (default on)\n"
        "  --tg-cap on|off       maxTotalThreadsPerThreadgroup = threads (default off)\n"
        "  --save-metallib PFX   write PFX.base.metallib and PFX.new.metallib (DXIL inputs)\n");
    exit(EXIT_USAGE);
}

static uint64_t parse_u64(const char *s, const char *what) {
    char *end = NULL;
    if (!s || !*s) die(EXIT_USAGE, "%s: missing value", what);
    unsigned long long v = strtoull(s, &end, 0);
    if (*end) die(EXIT_USAGE, "%s: bad number '%s'", what, s);
    return (uint64_t)v;
}

static void parse_xyz(const char *s, uint32_t out[3], const char *what) {
    unsigned a = 0, b = 1, c = 1;
    int n = sscanf(s, "%u,%u,%u", &a, &b, &c);
    if (n < 1 || !a || !b || !c) die(EXIT_USAGE, "%s: expected X[,Y[,Z]] of positive integers, got '%s'", what, s);
    out[0] = a, out[1] = b, out[2] = c;
}

static int parse_fill(const char *s) {
    if (!strcmp(s, "zero")) return FILL_ZERO;
    if (!strcmp(s, "small")) return FILL_SMALL;
    if (!strcmp(s, "random")) return FILL_RANDOM;
    if (!strcmp(s, "edge")) return FILL_EDGE;
    die(EXIT_USAGE, "unknown fill mode '%s' (zero|small|random|edge)", s);
}

static int parse_tex(const char *s) {
    for (int i = 0; i < TEX_KINDS; i++)
        if (!strcmp(s, kTexNames[i])) return i;
    die(EXIT_USAGE, "unknown texture kind '%s' (2d|2darray|3d|cube|buffer)", s);
}

static int parse_onoff(const char *s, const char *what) {
    if (!strcmp(s, "on") || !strcmp(s, "1")) return 1;
    if (!strcmp(s, "off") || !strcmp(s, "0")) return 0;
    die(EXIT_USAGE, "%s: expected on|off, got '%s'", what, s);
}

/* 0x followed by hex digits only, no bit outside `known` (msc_unix.c msc_mask). */
static uint32_t parse_mask(const char *s, uint32_t known, const char *what) {
    char *end = NULL;
    if (!(s[0] == '0' && (s[1] == 'x' || s[1] == 'X') && s[2])) die(EXIT_USAGE, "%s: expected 0x<hex>, got '%s'", what, s);
    unsigned long v = strtoul(s + 2, &end, 16);
    if (*end || (v & ~(unsigned long)known)) die(EXIT_USAGE, "%s: bad mask '%s' (known bits 0x%x)", what, s, known);
    return (uint32_t)v;
}

static const char *next_arg(int argc, char **argv, int *i) {
    if (*i + 1 >= argc) die(EXIT_USAGE, "%s needs a value", argv[*i]);
    return argv[++*i];
}

static void parse_args(int argc, char **argv, Opts *o) {
    memset(o, 0, sizeof(*o));
    o->grid[0] = 64, o->grid[1] = 1, o->grid[2] = 1;
    o->compat = 0x20d;
    o->gpu_family = "apple9";
    o->deploy = "15.0";
    o->iters = 200, o->warmup = 20, o->batch = 1, o->verify_runs = 3;
    o->seed = 42;
    o->out_bufs = 16, o->buf_kb = 1024, o->heap_slots = 1024, o->sampler_slots = 64;
    o->user_dwords = 64, o->view_stride = 16;
    o->fill_user = FILL_SMALL, o->fill_cbv = FILL_SMALL, o->fill_buf = FILL_EDGE;
    o->heap_tex = TEX_2D;
    o->ulp = -1;
    o->pso_hints = 1;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
#define NEXT() next_arg(argc, argv, &i)
        if (!strcmp(a, "-h") || !strcmp(a, "--help")) usage();
        else if (!strcmp(a, "--base-dxil")) o->base_dxil = NEXT();
        else if (!strcmp(a, "--new-dxil")) o->new_dxil = NEXT();
        else if (!strcmp(a, "--base-metallib")) o->base_lib = NEXT();
        else if (!strcmp(a, "--new-metallib")) o->new_lib = NEXT();
        else if (!strcmp(a, "--base-msl")) o->base_msl = NEXT();
        else if (!strcmp(a, "--new-msl")) o->new_msl = NEXT();
        else if (!strcmp(a, "--entry")) o->entry = NEXT();
        else if (!strcmp(a, "--irconverter-lib")) o->irconverter_lib = NEXT();
        else if (!strcmp(a, "--root")) o->root = NEXT();
        else if (!strcmp(a, "--save-metallib")) o->save_metallib = NEXT();
        else if (!strcmp(a, "--grid")) parse_xyz(NEXT(), o->grid, a);
        else if (!strcmp(a, "--threads")) parse_xyz(NEXT(), o->threads, a), o->threads_set = 1;
        else if (!strcmp(a, "--compat")) {
            const char *v = NEXT();
            if (!strcmp(v, "default")) o->compat = 0x20d;
            else if (!strcmp(v, "bounds")) o->compat = 0x1;
            else if (!strcmp(v, "none")) o->compat = 0;
            else o->compat = parse_mask(v, 0x7FFu, a); /* MSC_COMPAT_KNOWN */
        } else if (!strcmp(a, "--desc-flags")) {
            const char *v = NEXT();
            o->desc_flags = !strcmp(v, "none") ? 0 : parse_mask(v, 0x3u, a);
        } else if (!strcmp(a, "--gpu-family")) o->gpu_family = NEXT();
        else if (!strcmp(a, "--deploy")) o->deploy = NEXT();
        else if (!strcmp(a, "--iters")) o->iters = (int)parse_u64(NEXT(), a);
        else if (!strcmp(a, "--warmup")) o->warmup = (int)parse_u64(NEXT(), a);
        else if (!strcmp(a, "--batch")) o->batch = (int)parse_u64(NEXT(), a);
        else if (!strcmp(a, "--verify-runs")) o->verify_runs = (int)parse_u64(NEXT(), a);
        else if (!strcmp(a, "--verify-only")) o->verify_only = 1;
        else if (!strcmp(a, "--ulp")) o->ulp = (long)parse_u64(NEXT(), a);
        else if (!strcmp(a, "--seed")) o->seed = parse_u64(NEXT(), a);
        else if (!strcmp(a, "--out-bufs")) o->out_bufs = (uint32_t)parse_u64(NEXT(), a);
        else if (!strcmp(a, "--buf-kb")) o->buf_kb = (uint32_t)parse_u64(NEXT(), a);
        else if (!strcmp(a, "--heap-slots")) o->heap_slots = (uint32_t)parse_u64(NEXT(), a);
        else if (!strcmp(a, "--sampler-slots")) o->sampler_slots = (uint32_t)parse_u64(NEXT(), a);
        else if (!strcmp(a, "--user-dwords")) o->user_dwords = (uint32_t)parse_u64(NEXT(), a);
        else if (!strcmp(a, "--static-samplers")) o->static_samplers = (uint32_t)parse_u64(NEXT(), a), o->static_samplers_set = 1;
        else if (!strcmp(a, "--view-stride")) o->view_stride = (uint32_t)parse_u64(NEXT(), a);
        else if (!strcmp(a, "--fill-user")) o->fill_user = parse_fill(NEXT());
        else if (!strcmp(a, "--fill-cbv")) o->fill_cbv = parse_fill(NEXT());
        else if (!strcmp(a, "--fill-buf")) o->fill_buf = parse_fill(NEXT());
        else if (!strcmp(a, "--heap-tex")) o->heap_tex = parse_tex(NEXT());
        else if (!strcmp(a, "--pso-hints")) o->pso_hints = parse_onoff(NEXT(), a);
        else if (!strcmp(a, "--tg-cap")) o->tg_cap = parse_onoff(NEXT(), a);
        else if (!strcmp(a, "--tex-format")) {
            const char *v = NEXT();
            if (!strcmp(v, "rgba16f")) o->tex_format = 0;
            else if (!strcmp(v, "rgba32f")) o->tex_format = 1;
            else if (!strcmp(v, "r32u")) o->tex_format = 2;
            else if (!strcmp(v, "rgba8")) o->tex_format = 3;
            else die(EXIT_USAGE, "unknown --tex-format '%s'", v);
        } else if (!strcmp(a, "--user-data")) {
            char *dup = strdup(NEXT()), *save = NULL;
            for (char *t = strtok_r(dup, ",", &save); t; t = strtok_r(NULL, ",", &save)) {
                if (o->user_data_n >= MAX_USER) die(EXIT_USAGE, "--user-data: at most %d dwords", MAX_USER);
                o->user_data[o->user_data_n++] = (uint32_t)parse_u64(t, a);
            }
            free(dup);
        } else if (!strcmp(a, "--slot-tex")) {
            char *dup = strdup(NEXT()), *save = NULL;
            for (char *t = strtok_r(dup, ",", &save); t; t = strtok_r(NULL, ",", &save)) {
                char *colon = strchr(t, ':');
                if (!colon) die(EXIT_USAGE, "--slot-tex: expected SLOT:KIND, got '%s'", t);
                *colon = 0;
                if (o->slot_tex_n >= MAX_SLOT_TEX) die(EXIT_USAGE, "--slot-tex: at most %d overrides", MAX_SLOT_TEX);
                o->slot_tex_slot[o->slot_tex_n] = (uint32_t)parse_u64(t, a);
                o->slot_tex_kind[o->slot_tex_n++] = parse_tex(colon + 1);
            }
            free(dup);
        } else die(EXIT_USAGE, "unknown argument '%s' (--help)", a);
#undef NEXT
    }
    int kinds = !!(o->base_dxil || o->new_dxil) + !!(o->base_lib || o->new_lib) + !!(o->base_msl || o->new_msl);
    if (kinds != 1)
        die(EXIT_USAGE, "give exactly one input pair: --base-dxil/--new-dxil, --base-metallib/--new-metallib or --base-msl/--new-msl");
    if (!!o->base_dxil != !!o->new_dxil || !!o->base_lib != !!o->new_lib || !!o->base_msl != !!o->new_msl)
        die(EXIT_USAGE, "both a base and a new input are required");
    if (o->iters < 1 || o->batch < 1 || o->verify_runs < 1) die(EXIT_USAGE, "--iters, --batch and --verify-runs must be >= 1");
    if (!o->out_bufs || !o->buf_kb || !o->heap_slots || !o->sampler_slots) die(EXIT_USAGE, "buffer and heap sizes must be > 0");
    if (o->buf_kb > (1u << 22)) die(EXIT_USAGE, "--buf-kb too large (bounded views take a 32-bit size)");
    if (o->user_dwords < 1 || o->user_dwords > 1024) die(EXIT_USAGE, "--user-dwords must be 1..1024");
}

// ---------------------------------------------------------------- patterns

static uint64_t splitmix(uint64_t *s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static uint64_t fnv1a(const char *s, uint64_t seed) {
    uint64_t h = 14695981039346656037ULL ^ seed;
    for (; *s; s++) h = (h ^ (uint8_t)*s) * 1099511628211ULL;
    return h;
}

// 0.0, -0.0, 1.0, -1.0, NaN, +Inf, -Inf, subnormals, FLT_MIN/MAX, boundary u32s.
static const uint32_t kEdges[] = {
    0x00000000u, 0x80000000u, 0x3f800000u, 0xbf800000u, 0x7fc00000u, 0xffc00000u, 0x7f800000u,
    0xff800000u, 0x00000001u, 0x007fffffu, 0x807fffffu, 0x80000001u, 0x00800000u, 0x7f7fffffu,
    0xff7fffffu, 0xffffffffu, 0x7fffffffu, 0x00000002u, 0xfffffffeu, 0x3f000000u, 0x0000ffffu,
    0x00010000u,
};

/* zero; small: 0..15 (safe as indices); random: any u32; edge: 1/8 edge
 * values, 1/2 floats in [-4, 4), the rest random u32. */
static void fill_bytes(uint8_t *p, size_t n, int mode, uint64_t seed) {
    uint64_t s = seed;
    size_t words = n / 4;
    for (size_t i = 0; i < words; i++) {
        uint64_t r = splitmix(&s);
        uint32_t v;
        switch (mode) {
        case FILL_ZERO: v = 0; break;
        case FILL_SMALL: v = (uint32_t)(r % 16); break;
        case FILL_RANDOM: v = (uint32_t)r; break;
        default:
            if ((r & 7) == 0) {
                v = kEdges[(r >> 8) % (sizeof(kEdges) / sizeof(kEdges[0]))];
            } else if ((r & 7) < 5) {
                float f = (float)((double)((r >> 16) & 0xffffff) / (double)0x1000000 * 8.0 - 4.0);
                memcpy(&v, &f, 4);
            } else {
                v = (uint32_t)(r >> 32);
            }
        }
        memcpy(p + i * 4, &v, 4);
    }
    for (size_t i = words * 4; i < n; i++) p[i] = mode == FILL_ZERO ? 0 : (uint8_t)splitmix(&s);
}

// ---------------------------------------------------------------- root layout

enum { RP_CONST, RP_CBV, RP_SRV, RP_UAV, RP_TSRV, RP_TUAV };
static const char *const kRpNames[] = {"const", "cbv", "srv", "uav", "tsrv", "tuav"};
/* IRResourceType of each kind's top-level location (crates/victory-metal/src/ir.rs). */
static const uint32_t kRpLocType[] = {1, 2, 3, 4, 0, 0};
#define MAX_PARAMS 64

typedef struct {
    int kind;
    uint32_t reg, space, num;
} RootParam;

typedef struct {
    uint32_t type, space, slot, offset; /* IRResourceType numbering */
    uint64_t size;
} Loc;

static void parse_root(const char *spec, RootParam *out, uint32_t *n) {
    char *dup = strdup(spec), *save = NULL;
    *n = 0;
    for (char *t = strtok_r(dup, ",", &save); t; t = strtok_r(NULL, ",", &save)) {
        char *colon = strchr(t, ':');
        if (!colon) die(EXIT_USAGE, "--root: expected KIND:VALUE, got '%s'", t);
        *colon = 0;
        int kind = -1;
        for (int k = 0; k < 6; k++)
            if (!strcmp(t, kRpNames[k])) kind = k;
        if (kind < 0) die(EXIT_USAGE, "--root: unknown kind '%s' (const|cbv|srv|uav|tsrv|tuav)", t);
        if (*n >= MAX_PARAMS) die(EXIT_USAGE, "--root: at most %d parameters", MAX_PARAMS);
        char *at = strchr(colon + 1, '@');
        RootParam p = {kind, 0, kind == RP_CONST ? USER_DATA_SPACE : ROOT_CBV_SPACE, 0};
        if (at) *at = 0, p.space = (uint32_t)parse_u64(at + 1, "--root space");
        uint32_t v = (uint32_t)parse_u64(colon + 1, "--root value");
        if (kind == RP_CONST) p.num = v;
        else p.reg = v;
        if (kind == RP_CONST && (!v || v > 1024)) die(EXIT_USAGE, "--root const:N needs 1..1024 dwords");
        out[(*n)++] = p;
    }
    free(dup);
}

/* PSV0 of a DXIL container (crates/victory-shader/src/emit/container.rs psv):
 * u32 runtime-info size, runtime info (compute threads at bytes 36..48), u32
 * binding count, then if nonzero u32 entry size and entries of
 * {type, space, lower, upper, kind, flags}. */
typedef struct {
    uint32_t type, space, lower, upper;
} PsvBinding;

static uint32_t rd32(const uint8_t *p) {
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

static int psv0_read(NSData *dxil, uint32_t threads[3], PsvBinding *b, uint32_t *nb, uint32_t max) {
    const uint8_t *p = dxil.bytes;
    size_t len = dxil.length;
    *nb = 0;
    if (len < 32 || memcmp(p, "DXBC", 4)) return 0;
    uint32_t parts = rd32(p + 28);
    if (32 + (size_t)parts * 4 > len) return 0;
    for (uint32_t i = 0; i < parts; i++) {
        uint32_t off = rd32(p + 32 + i * 4);
        if ((size_t)off + 8 > len || memcmp(p + off, "PSV0", 4)) continue;
        size_t at = (size_t)off + 8, end = at + rd32(p + off + 4);
        if (end > len || at + 4 > end) return 0;
        uint32_t info = rd32(p + at);
        if (at + 4 + info + 4 > end) return 0;
        if (info >= 48) threads[0] = rd32(p + at + 40), threads[1] = rd32(p + at + 44), threads[2] = rd32(p + at + 48);
        at += 4 + info;
        uint32_t count = rd32(p + at);
        at += 4;
        if (count) {
            if (at + 4 > end) return 0;
            uint32_t esz = rd32(p + at);
            at += 4;
            if (esz < 16 || at + (size_t)esz * count > end) return 0;
            if (count > max) return 0;
            for (uint32_t k = 0; k < count; k++, at += esz)
                b[(*nb)++] = (PsvBinding){rd32(p + at), rd32(p + at + 4), rd32(p + at + 8), rd32(p + at + 12)};
        }
        return 1;
    }
    return 0;
}

static int cmp_param(const void *a, const void *b) {
    const RootParam *x = a, *y = b;
    if (x->kind != y->kind) return x->kind - y->kind;
    return x->reg < y->reg ? -1 : x->reg > y->reg;
}

/* victory's root_layout_into from the bindings: constants, CBVs, SRVs, UAVs,
 * each group by ascending register. */
static void derive_root(const char *arm, const PsvBinding *b, uint32_t nb, uint32_t user_dwords, RootParam *out,
                        uint32_t *n, uint32_t *samplers) {
    RootParam cb[MAX_PARAMS], srv[MAX_PARAMS], uav[MAX_PARAMS];
    uint32_t ncb = 0, nsrv = 0, nuav = 0;
    int has_user = 0;
    *samplers = 0;
    for (uint32_t i = 0; i < nb; i++) {
        uint32_t t = b[i].type, s = b[i].space, r = b[i].lower;
        if (b[i].upper != b[i].lower)
            die(EXIT_USAGE, "%s: PSV0 binding type %u space %u spans registers %u..%u; pass --root", arm, t, s, r, b[i].upper);
        if (t == 1 && s == 0) {
            if (r + 1 > *samplers) *samplers = r + 1;
        } else if (t == 2 && s == USER_DATA_SPACE && r == 0) {
            has_user = 1;
        } else if (t == 2 && s == ROOT_CBV_SPACE && ncb < MAX_PARAMS) {
            cb[ncb++] = (RootParam){RP_CBV, r, s, 0};
        } else if (t >= 3 && t <= 5 && s == ROOT_CBV_SPACE && nsrv < MAX_PARAMS) {
            int ours = r == SLOT_STRIDES || r == SLOT_MEMORY || r == SLOT_VIEW_ADDRESSES || r == SLOT_SAMPLER_HEAP;
            srv[nsrv++] = (RootParam){ours ? RP_SRV : RP_TSRV, r, s, 0};
        } else if (t >= 6 && t <= 9 && s == ROOT_CBV_SPACE && nuav < MAX_PARAMS) {
            int ours = r == SLOT_FAULTS || r == SLOT_CONST_WINDOW_FAULTS;
            uav[nuav++] = (RootParam){ours ? RP_UAV : RP_TUAV, r, s, 0};
        } else {
            die(EXIT_USAGE, "%s: PSV0 binding type %u register %u space %u is not in victory's layout; pass --root", arm, t, r, s);
        }
    }
    qsort(cb, ncb, sizeof(RootParam), cmp_param);
    qsort(srv, nsrv, sizeof(RootParam), cmp_param);
    qsort(uav, nuav, sizeof(RootParam), cmp_param);
    *n = 0;
    if (has_user + ncb + nsrv + nuav > MAX_PARAMS) die(EXIT_USAGE, "%s: too many root parameters", arm);
    if (has_user) out[(*n)++] = (RootParam){RP_CONST, 0, USER_DATA_SPACE, user_dwords};
    for (uint32_t i = 0; i < ncb; i++) out[(*n)++] = cb[i];
    for (uint32_t i = 0; i < nsrv; i++) out[(*n)++] = srv[i];
    for (uint32_t i = 0; i < nuav; i++) out[(*n)++] = uav[i];
}

/* The layout MSL inputs are written against: parameters in order, constants
 * 4-byte aligned, every address 8-byte aligned. */
static uint32_t packed_layout(const RootParam *p, uint32_t n, Loc *loc) {
    uint32_t off = 0;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t size = p[i].kind == RP_CONST ? p[i].num * 4 : 8;
        if (p[i].kind != RP_CONST) off = (off + 7) & ~7u;
        loc[i] = (Loc){kRpLocType[p[i].kind], p[i].space, p[i].kind == RP_CONST ? 0 : p[i].reg, off, size};
        off += size;
    }
    return (off + 7) & ~7u;
}

// ---------------------------------------------------------------- Metal Shader Converter

#if HAVE_IRCONVERTER
#define IR_FUNCS(X)                                                                                     \
    X(IRRootSignatureCreateFromDescriptor) X(IRRootSignatureDestroy) X(IRRootSignatureGetResourceCount) \
    X(IRRootSignatureGetResourceLocations) X(IRCompilerCreate) X(IRCompilerDestroy)                    \
    X(IRCompilerSetGlobalRootSignature) X(IRCompilerSetMinimumGPUFamily)                                \
    X(IRCompilerSetMinimumDeploymentTarget) X(IRCompilerSetCompatibilityFlags) X(IRObjectCreateFromDXIL) \
    X(IRObjectDestroy) X(IRCompilerAllocCompileAndLink) X(IRMetalLibBinaryCreate)                       \
    X(IRMetalLibBinaryDestroy) X(IRObjectGetMetalLibBinary) X(IRMetalLibGetBytecodeSize)               \
    X(IRMetalLibGetBytecode) X(IRShaderReflectionCreate) X(IRShaderReflectionDestroy)                  \
    X(IRObjectGetReflection) X(IRShaderReflectionGetEntryPointFunctionName)                            \
    X(IRShaderReflectionCopyComputeInfo) X(IRShaderReflectionReleaseComputeInfo) X(IRErrorGetCode)    \
    X(IRErrorDestroy)
#define IR_DECL(name) static __typeof__(&name) p_##name;
IR_FUNCS(IR_DECL)
#undef IR_DECL
#endif

static int g_ir_loaded;
static char g_ir_path[1024];

static void ir_load(const char *explicit_path) {
#if HAVE_IRCONVERTER
    const char *cands[] = {
        explicit_path,
        getenv("METAL_IRCONVERTER_LIB"),
        "/usr/local/lib/libmetalirconverter.dylib",
        "/opt/homebrew/lib/libmetalirconverter.dylib",
    };
    for (size_t i = 0; i < sizeof(cands) / sizeof(cands[0]); i++) {
        const char *c = cands[i];
        if (!c || !*c) continue;
        void *h = dlopen(c, RTLD_NOW | RTLD_LOCAL);
        if (!h) {
            if (i < 2) die(EXIT_USAGE, "cannot open %s: %s", c, dlerror());
            continue;
        }
        int ok = 1;
#define IR_LOAD(name)                                                \
    p_##name = (__typeof__(&name))dlsym(h, #name);                   \
    if (!p_##name) {                                                 \
        fprintf(stderr, "shader_ab_bench: %s lacks %s\n", c, #name); \
        ok = 0;                                                      \
    }
        IR_FUNCS(IR_LOAD)
#undef IR_LOAD
        if (!ok) die(EXIT_USAGE, "%s is not a usable libmetalirconverter", c);
        snprintf(g_ir_path, sizeof(g_ir_path), "%s", c);
        g_ir_loaded = 1;
        return;
    }
#else
    (void)explicit_path;
#endif
}

#if HAVE_IRCONVERTER
static IRGPUFamily ir_family(const char *name) {
    static const struct { const char *name; IRGPUFamily family; } families[] = {
        {"apple7", IRGPUFamilyApple7}, {"apple8", IRGPUFamilyApple8}, {"apple9", IRGPUFamilyApple9},
        {"apple10", IRGPUFamilyApple10}, {"metal3", IRGPUFamilyMetal3}};
    for (size_t i = 0; i < sizeof(families) / sizeof(families[0]); i++)
        if (!strcmp(name, families[i].name)) return families[i].family;
    die(EXIT_USAGE, "unknown --gpu-family '%s' (apple7|apple8|apple9|apple10|metal3)", name);
}

static void ir_fail(const char *arm, const char *what, IRError *err) __attribute__((noreturn));
static void ir_fail(const char *arm, const char *what, IRError *err) {
    if (err) {
        unsigned code = (unsigned)p_IRErrorGetCode(err);
        p_IRErrorDestroy(err);
        die(EXIT_USAGE, "%s: %s failed (IRError code %u)", arm, what, code);
    }
    die(EXIT_USAGE, "%s: %s failed", arm, what);
}

/* msc_unix.c compile(): the same root signature from the same parameters. */
static IRRootSignature *ir_root_sig(const char *arm, const RootParam *p, uint32_t n, uint32_t nsamplers, uint32_t desc_flags) {
    IRRootParameter1 rp[MAX_PARAMS];
    IRDescriptorRange1 ranges[MAX_PARAMS];
    IRStaticSamplerDescriptor ss[MAX_PARAMS];
    memset(rp, 0, sizeof(rp));
    memset(ranges, 0, sizeof(ranges));
    memset(ss, 0, sizeof(ss));
    if (nsamplers > MAX_PARAMS) die(EXIT_USAGE, "%s: at most %d static samplers", arm, MAX_PARAMS);
    for (uint32_t i = 0; i < n; i++) {
        rp[i].ShaderVisibility = IRShaderVisibilityAll;
        switch (p[i].kind) {
        case RP_CONST:
            rp[i].ParameterType = IRRootParameterType32BitConstants;
            rp[i].Constants.ShaderRegister = p[i].reg;
            rp[i].Constants.RegisterSpace = p[i].space;
            rp[i].Constants.Num32BitValues = p[i].num;
            break;
        case RP_CBV:
        case RP_SRV:
        case RP_UAV:
            rp[i].ParameterType = p[i].kind == RP_CBV   ? IRRootParameterTypeCBV
                                  : p[i].kind == RP_SRV ? IRRootParameterTypeSRV
                                                        : IRRootParameterTypeUAV;
            rp[i].Descriptor.ShaderRegister = p[i].reg;
            rp[i].Descriptor.RegisterSpace = p[i].space;
            rp[i].Descriptor.Flags = IRRootDescriptorFlagNone;
            break;
        default:
            ranges[i].RangeType = p[i].kind == RP_TSRV ? IRDescriptorRangeTypeSRV : IRDescriptorRangeTypeUAV;
            ranges[i].NumDescriptors = 1;
            ranges[i].BaseShaderRegister = p[i].reg;
            ranges[i].RegisterSpace = p[i].space;
            ranges[i].Flags = (IRDescriptorRangeFlags)desc_flags;
            ranges[i].OffsetInDescriptorsFromTableStart = 0;
            rp[i].ParameterType = IRRootParameterTypeDescriptorTable;
            rp[i].DescriptorTable.NumDescriptorRanges = 1;
            rp[i].DescriptorTable.pDescriptorRanges = &ranges[i];
        }
    }
    for (uint32_t i = 0; i < nsamplers; i++) {
        /* D3D12 numbers: MIN_MAG_MIP_LINEAR, CLAMP, NEVER, no LOD limits. */
        ss[i].Filter = (IRFilter)0x15;
        ss[i].AddressU = ss[i].AddressV = ss[i].AddressW = (IRTextureAddressMode)3;
        ss[i].MipLODBias = 0.0f;
        ss[i].MaxAnisotropy = 1;
        ss[i].ComparisonFunc = (IRComparisonFunction)1;
        ss[i].BorderColor = (IRStaticBorderColor)0;
        ss[i].MinLOD = 0.0f;
        ss[i].MaxLOD = 3.402823466e+38f;
        ss[i].ShaderRegister = i;
        ss[i].RegisterSpace = 0;
        ss[i].ShaderVisibility = IRShaderVisibilityAll;
    }
    IRVersionedRootSignatureDescriptor desc;
    memset(&desc, 0, sizeof(desc));
    desc.version = IRRootSignatureVersion_1_1;
    desc.desc_1_1.NumParameters = n;
    desc.desc_1_1.pParameters = rp;
    desc.desc_1_1.NumStaticSamplers = nsamplers;
    desc.desc_1_1.pStaticSamplers = ss;
    desc.desc_1_1.Flags = IRRootSignatureFlagCBVSRVUAVHeapDirectlyIndexed | IRRootSignatureFlagSamplerHeapDirectlyIndexed;
    IRError *err = NULL;
    IRRootSignature *sig = p_IRRootSignatureCreateFromDescriptor(&desc, &err);
    if (!sig) ir_fail(arm, "IRRootSignatureCreateFromDescriptor", err);
    return sig;
}

static uint32_t ir_layout(const char *arm, IRRootSignature *sig, Loc *loc, uint32_t *nloc) {
    size_t count = p_IRRootSignatureGetResourceCount(sig);
    if (count > MAX_PARAMS * 2) die(EXIT_USAGE, "%s: root signature has %zu locations", arm, count);
    uint32_t top = 0;
    *nloc = (uint32_t)count;
    if (!count) return 0;
    IRResourceLocation *l = calloc(count, sizeof(IRResourceLocation));
    p_IRRootSignatureGetResourceLocations(sig, l);
    for (size_t i = 0; i < count; i++) {
        loc[i] = (Loc){(uint32_t)l[i].resourceType, l[i].space, l[i].slot, l[i].topLevelOffset, (uint64_t)l[i].sizeBytes};
        uint32_t end = l[i].topLevelOffset + (uint32_t)l[i].sizeBytes;
        if (end > top) top = end;
    }
    free(l);
    return (top + 7) & ~7u;
}

static NSData *ir_compile(const char *arm, NSData *dxil, IRRootSignature *sig, const Opts *o, char *entry, size_t entry_sz,
                          uint32_t tg[3]) {
    IRCompiler *compiler = p_IRCompilerCreate();
    p_IRCompilerSetGlobalRootSignature(compiler, sig);
    p_IRCompilerSetMinimumGPUFamily(compiler, ir_family(o->gpu_family));
    if (strcmp(o->deploy, "none")) p_IRCompilerSetMinimumDeploymentTarget(compiler, IROperatingSystem_macOS, o->deploy);
    p_IRCompilerSetCompatibilityFlags(compiler, (IRCompatibilityFlags)o->compat);
    IRError *err = NULL;
    IRObject *input = p_IRObjectCreateFromDXIL((const uint8_t *)dxil.bytes, dxil.length, IRBytecodeOwnershipNone);
    IRObject *output = p_IRCompilerAllocCompileAndLink(compiler, NULL, input, &err);
    if (!output) ir_fail(arm, "IRCompilerAllocCompileAndLink", err);
    IRMetalLibBinary *lib = p_IRMetalLibBinaryCreate();
    if (!p_IRObjectGetMetalLibBinary(output, IRShaderStageCompute, lib))
        die(EXIT_USAGE, "%s: IRObjectGetMetalLibBinary: no compute metallib (not a compute shader?)", arm);
    size_t n = p_IRMetalLibGetBytecodeSize(lib);
    NSMutableData *bytes = [NSMutableData dataWithLength:n];
    p_IRMetalLibGetBytecode(lib, (uint8_t *)bytes.mutableBytes);
    IRShaderReflection *refl = p_IRShaderReflectionCreate();
    entry[0] = 0;
    if (p_IRObjectGetReflection(output, IRShaderStageCompute, refl)) {
        const char *e = p_IRShaderReflectionGetEntryPointFunctionName(refl);
        if (e) snprintf(entry, entry_sz, "%s", e);
        IRVersionedCSInfo info;
        if (p_IRShaderReflectionCopyComputeInfo(refl, IRReflectionVersion_1_0, &info)) {
            tg[0] = info.info_1_0.tg_size[0], tg[1] = info.info_1_0.tg_size[1], tg[2] = info.info_1_0.tg_size[2];
            p_IRShaderReflectionReleaseComputeInfo(&info);
        }
    }
    p_IRShaderReflectionDestroy(refl);
    p_IRMetalLibBinaryDestroy(lib);
    p_IRObjectDestroy(output);
    p_IRObjectDestroy(input);
    p_IRCompilerDestroy(compiler);
    return bytes;
}
#endif

// ---------------------------------------------------------------- resources

/* Every buffer whose contents both arms see and the verifier compares. */
#define MAX_BUFS 256
typedef struct {
    char name[48];
    size_t len;
    int fill;
    int strides; /* SLOT_STRIDES contents */
} BufSpec;

typedef struct {
    BufSpec b[MAX_BUFS];
    int n;
    int heap_views; /* the first heap_views specs back the view heap */
    int tex_used[TEX_KINDS];
} Plan;

static int plan_find(const Plan *pl, const char *name) {
    for (int i = 0; i < pl->n; i++)
        if (!strcmp(pl->b[i].name, name)) return i;
    return -1;
}

static void plan_add(Plan *pl, const char *name, size_t len, int fill, int strides) {
    if (plan_find(pl, name) >= 0) return;
    if (pl->n >= MAX_BUFS) die(EXIT_USAGE, "too many buffers");
    BufSpec *b = &pl->b[pl->n++];
    snprintf(b->name, sizeof(b->name), "%s", name);
    b->len = len, b->fill = fill, b->strides = strides;
}

static void param_buffer_name(const RootParam *p, char *out, size_t n) {
    static const char *const regs[] = {"b", "b", "t", "u", "t", "u"};
    snprintf(out, n, "%s %s%u space%u", kRpNames[p->kind], regs[p->kind], p->reg, p->space);
}

static int is_ours_srv(const RootParam *p) {
    return p->kind == RP_SRV && p->space == ROOT_CBV_SPACE &&
           (p->reg == SLOT_STRIDES || p->reg == SLOT_MEMORY || p->reg == SLOT_VIEW_ADDRESSES);
}

static int is_ours_uav(const RootParam *p) {
    return p->kind == RP_UAV && p->space == ROOT_CBV_SPACE && (p->reg == SLOT_FAULTS || p->reg == SLOT_CONST_WINDOW_FAULTS);
}

static int is_sampler_heap_srv(const RootParam *p) {
    return p->kind == RP_SRV && p->space == ROOT_CBV_SPACE && p->reg == SLOT_SAMPLER_HEAP;
}

/* Root CBVs: 64 KiB. Ours (strides, memory directory, view addresses, faults):
 * 16 MiB, zero but the strides of the heap slots. Other views: --buf-kb. */
static void plan_params(Plan *pl, const Opts *o, const RootParam *p, uint32_t n) {
    char name[48];
    for (uint32_t i = 0; i < n; i++) {
        if (p[i].kind == RP_CONST || is_sampler_heap_srv(&p[i])) continue;
        param_buffer_name(&p[i], name, sizeof(name));
        if (p[i].kind == RP_CBV) plan_add(pl, name, CBV_BYTES, o->fill_cbv, 0);
        else if (is_ours_srv(&p[i])) plan_add(pl, name, OURS_BYTES, FILL_ZERO, p[i].reg == SLOT_STRIDES);
        else if (is_ours_uav(&p[i])) plan_add(pl, name, OURS_BYTES, FILL_ZERO, 0);
        else plan_add(pl, name, (size_t)o->buf_kb * 1024, o->fill_buf, 0);
    }
}

static int slot_kind(const Opts *o, uint32_t slot) {
    for (int i = 0; i < o->slot_tex_n; i++)
        if (o->slot_tex_slot[i] == slot) return o->slot_tex_kind[i];
    return o->heap_tex;
}

static MTLPixelFormat tex_format(const Opts *o, uint32_t *bpp) {
    switch (o->tex_format) {
    case 1: *bpp = 16; return MTLPixelFormatRGBA32Float;
    case 2: *bpp = 4; return MTLPixelFormatR32Uint;
    case 3: *bpp = 4; return MTLPixelFormatRGBA8Unorm;
    default: *bpp = 8; return MTLPixelFormatRGBA16Float;
    }
}

/* Dummy textures: 64x64 2D, 64x64x4 2D array, 16^3 3D, 32x32 cube; one mip. */
static void tex_dims(int kind, uint32_t *w, uint32_t *h, uint32_t *d, uint32_t *slices) {
    *d = 1, *slices = 1;
    switch (kind) {
    case TEX_2DARRAY: *w = *h = 64, *slices = 4; break;
    case TEX_3D: *w = *h = *d = 16; break;
    case TEX_CUBE: *w = *h = 32, *slices = 6; break;
    default: *w = *h = 64;
    }
}

static size_t tex_bytes(const Opts *o, int kind) {
    uint32_t w, h, d, slices, bpp;
    tex_dims(kind, &w, &h, &d, &slices);
    tex_format(o, &bpp);
    return (size_t)w * h * d * slices * bpp;
}

@interface Arm : NSObject
@property(nonatomic, copy) NSString *label;
@property(nonatomic) RootParam *params;
@property(nonatomic) uint32_t nparams, nsamplers, nloc, topSize;
@property(nonatomic) Loc *loc;
@property(nonatomic, strong) id<MTLLibrary> library;
@property(nonatomic, copy) NSString *entry;
@property(nonatomic) MTLSize threads;
@property(nonatomic, strong) id<MTLComputePipelineState> pso;
@property(nonatomic, strong) NSMutableArray<id<MTLBuffer>> *bufs;
@property(nonatomic, strong) NSMutableArray *texs;    /* id<MTLTexture> or NSNull per kind */
@property(nonatomic, strong) NSMutableArray *texRead; /* readback id<MTLBuffer> or NSNull per kind */
@property(nonatomic, strong) NSMutableArray<id<MTLResource>> *uses;
@property(nonatomic, strong) id<MTLBuffer> heap, samplerHeap, tables, topBuf;
@property(nonatomic, strong) NSMutableData *top;
@property(nonatomic, strong) id<MTLSamplerState> sampler;
@end

@implementation Arm
- (void)dealloc {
    free(_params);
    free(_loc);
}
@end

static NSData *read_file(const char *path) {
    NSData *d = [NSData dataWithContentsOfFile:@(path)];
    if (!d) die(EXIT_USAGE, "cannot read %s", path);
    return d;
}

static void put_u64(NSMutableData *d, uint32_t at, uint64_t v) {
    if ((size_t)at + 8 > d.length) die(EXIT_USAGE, "top-level offset %u out of range", at);
    memcpy((uint8_t *)d.mutableBytes + at, &v, 8);
}

/* IRDescriptorTableEntry {gpuVA, textureViewID, metadata}. */
static void put_entry(uint8_t *at, uint64_t va, uint64_t tex, uint64_t meta) {
    memcpy(at, &va, 8);
    memcpy(at + 8, &tex, 8);
    memcpy(at + 16, &meta, 8);
}

static uint64_t buf_meta(size_t len) {
    return len > 0xffffffffu ? 0xffffffffu : (uint64_t)len; /* kIRBufSizeMask */
}

static id<MTLTexture> make_texture(id<MTLDevice> dev, const Opts *o, int kind) {
    uint32_t w, h, d, slices, bpp;
    tex_dims(kind, &w, &h, &d, &slices);
    MTLTextureDescriptor *td = [MTLTextureDescriptor new];
    td.pixelFormat = tex_format(o, &bpp);
    td.textureType = kind == TEX_2DARRAY ? MTLTextureType2DArray
                     : kind == TEX_3D    ? MTLTextureType3D
                     : kind == TEX_CUBE  ? MTLTextureTypeCube
                                         : MTLTextureType2D;
    td.width = w, td.height = h, td.depth = d;
    td.arrayLength = kind == TEX_2DARRAY ? slices : 1;
    td.mipmapLevelCount = 1;
    td.storageMode = MTLStorageModePrivate;
    td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    id<MTLTexture> t = [dev newTextureWithDescriptor:td];
    if (!t) die(EXIT_USAGE, "cannot make the %s dummy texture", kTexNames[kind]);
    return t;
}

/* Copies between a texture and a tightly packed buffer, slice by slice. */
static void blit_tex(id<MTLBlitCommandEncoder> blit, const Opts *o, int kind, id<MTLTexture> t, id<MTLBuffer> b, int to_texture) {
    uint32_t w, h, d, slices, bpp;
    tex_dims(kind, &w, &h, &d, &slices);
    tex_format(o, &bpp);
    NSUInteger row = (NSUInteger)w * bpp, image = row * h, slice = image * d;
    for (uint32_t s = 0; s < slices; s++) {
        if (to_texture)
            [blit copyFromBuffer:b sourceOffset:slice * s sourceBytesPerRow:row sourceBytesPerImage:image
                      sourceSize:MTLSizeMake(w, h, d) toTexture:t destinationSlice:s destinationLevel:0
               destinationOrigin:MTLOriginMake(0, 0, 0)];
        else
            [blit copyFromTexture:t sourceSlice:s sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                       sourceSize:MTLSizeMake(w, h, d) toBuffer:b destinationOffset:slice * s
           destinationBytesPerRow:row destinationBytesPerImage:image];
    }
}

static void build_resources(id<MTLDevice> dev, const Opts *o, const Plan *pl, Arm *a, NSArray<NSData *> *pristine) {
    a.bufs = [NSMutableArray array];
    a.uses = [NSMutableArray array];
    for (int i = 0; i < pl->n; i++) {
        id<MTLBuffer> b = [dev newBufferWithLength:pl->b[i].len options:MTLResourceStorageModeShared];
        if (!b) die(EXIT_USAGE, "cannot allocate %zu bytes for %s", pl->b[i].len, pl->b[i].name);
        memcpy(b.contents, pristine[i].bytes, pl->b[i].len);
        [a.bufs addObject:b];
        [a.uses addObject:b];
    }
    a.texs = [NSMutableArray array];
    a.texRead = [NSMutableArray array];
    for (int k = 0; k < TEX_KINDS; k++) {
        if (k == TEX_BUFFER || !pl->tex_used[k]) {
            [a.texs addObject:[NSNull null]];
            [a.texRead addObject:[NSNull null]];
            continue;
        }
        id<MTLTexture> t = make_texture(dev, o, k);
        [a.texs addObject:t];
        [a.uses addObject:t];
        [a.texRead addObject:[dev newBufferWithLength:tex_bytes(o, k) options:MTLResourceStorageModeShared]];
    }
    /* Typed-buffer views of the heap buffers (--heap-tex buffer, --slot-tex I:buffer). */
    NSMutableArray<id<MTLTexture>> *typed = [NSMutableArray array];
    if (pl->tex_used[TEX_BUFFER]) {
        for (int v = 0; v < pl->heap_views; v++) {
            id<MTLBuffer> b = a.bufs[v];
            NSUInteger width = b.length / 16;
            MTLTextureDescriptor *td =
                [MTLTextureDescriptor textureBufferDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float
                                                                       width:width
                                                             resourceOptions:MTLResourceStorageModeShared
                                                                       usage:MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite];
            id<MTLTexture> t = [b newTextureWithDescriptor:td offset:0 bytesPerRow:width * 16];
            if (!t) die(EXIT_USAGE, "cannot make a texture-buffer view of %s", pl->b[v].name);
            [typed addObject:t];
            [a.uses addObject:t];
        }
    }
    id<MTLTexture> deftex = nil;
    for (int k = 0; k < TEX_BUFFER && !deftex; k++)
        if (pl->tex_used[k]) deftex = a.texs[k];

    /* Sampler heap (gpuResourceID needs supportArgumentBuffers). */
    MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new];
    sd.minFilter = MTLSamplerMinMagFilterLinear;
    sd.magFilter = MTLSamplerMinMagFilterLinear;
    sd.mipFilter = MTLSamplerMipFilterLinear;
    sd.sAddressMode = MTLSamplerAddressModeRepeat;
    sd.tAddressMode = MTLSamplerAddressModeRepeat;
    sd.rAddressMode = MTLSamplerAddressModeRepeat;
    sd.supportArgumentBuffers = YES;
    a.sampler = [dev newSamplerStateWithDescriptor:sd];
    if (!a.sampler) die(EXIT_USAGE, "cannot make the sampler");
    a.samplerHeap = [dev newBufferWithLength:(NSUInteger)o->sampler_slots * ENTRY_BYTES options:MTLResourceStorageModeShared];
    for (uint32_t i = 0; i < o->sampler_slots; i++) /* IRDescriptorTableSetSampler: id, 0, LOD bias 0 */
        put_entry((uint8_t *)a.samplerHeap.contents + (size_t)i * ENTRY_BYTES, a.sampler.gpuResourceID._impl, 0, 0);

    /* View heap: every slot a buffer view (gpuVA + size) and a texture id, so
     * buffer and texture reads alike find a valid resource. */
    a.heap = [dev newBufferWithLength:(NSUInteger)o->heap_slots * ENTRY_BYTES options:MTLResourceStorageModeShared];
    for (uint32_t i = 0; i < o->heap_slots; i++) {
        int v = (int)(i % (uint32_t)pl->heap_views);
        id<MTLBuffer> b = a.bufs[v];
        uint8_t *at = (uint8_t *)a.heap.contents + (size_t)i * ENTRY_BYTES;
        int kind = slot_kind(o, i);
        if (kind == TEX_BUFFER)
            put_entry(at, b.gpuAddress, typed[v].gpuResourceID._impl, buf_meta(b.length) | 1ULL << 63); /* kIRTypedBufferOffset */
        else
            put_entry(at, b.gpuAddress, ((id<MTLTexture>)a.texs[kind]).gpuResourceID._impl, buf_meta(b.length));
    }

    /* Top level; one-view tables live in `tables`, entry i for parameter i. */
    a.top = [NSMutableData dataWithLength:a.topSize ? a.topSize : 8];
    a.tables = [dev newBufferWithLength:(NSUInteger)(a.nparams + 1) * ENTRY_BYTES options:MTLResourceStorageModeShared];
    [a.uses addObject:a.tables];
    [a.uses addObject:a.samplerHeap];
    char name[48];
    for (uint32_t i = 0; i < a.nloc; i++) {
        Loc l = a.loc[i];
        if (i >= a.nparams) { /* static sampler table, if any */
            if (l.size >= 8) put_u64(a.top, l.offset, a.samplerHeap.gpuAddress);
            continue;
        }
        const RootParam *p = &a.params[i];
        if (p->kind == RP_CONST) {
            NSMutableData *vals = [NSMutableData dataWithLength:(NSUInteger)p->num * 4];
            fill_bytes(vals.mutableBytes, vals.length, o->fill_user, fnv1a("user data", o->seed));
            for (int k = 0; k < o->user_data_n && (uint32_t)k < p->num; k++)
                memcpy((uint8_t *)vals.mutableBytes + k * 4, &o->user_data[k], 4);
            size_t bytes = vals.length < l.size ? vals.length : (size_t)l.size;
            if ((size_t)l.offset + bytes > a.top.length) die(EXIT_USAGE, "constants past the top level");
            memcpy((uint8_t *)a.top.mutableBytes + l.offset, vals.bytes, bytes);
            continue;
        }
        if (is_sampler_heap_srv(p)) {
            put_u64(a.top, l.offset, a.samplerHeap.gpuAddress);
            continue;
        }
        param_buffer_name(p, name, sizeof(name));
        int bi = plan_find(pl, name);
        if (bi < 0) die(EXIT_USAGE, "internal: no buffer for %s", name);
        id<MTLBuffer> b = a.bufs[bi];
        if (p->kind == RP_TSRV || p->kind == RP_TUAV) {
            uint8_t *at = (uint8_t *)a.tables.contents + (size_t)i * ENTRY_BYTES;
            put_entry(at, b.gpuAddress, deftex ? deftex.gpuResourceID._impl : 0, buf_meta(b.length));
            put_u64(a.top, l.offset, a.tables.gpuAddress + (uint64_t)i * ENTRY_BYTES);
        } else {
            put_u64(a.top, l.offset, b.gpuAddress);
        }
    }
    if (a.top.length > 4096) /* setBytes limit */
        a.topBuf = [dev newBufferWithBytes:a.top.bytes length:a.top.length options:MTLResourceStorageModeShared];
}

static void fill_strides(uint8_t *p, size_t len, const Opts *o) {
    size_t n = len / 4;
    for (uint32_t i = 0; i < o->heap_slots && i < n && i < SLOT_STRIDES_COUNT; i++) memcpy(p + (size_t)i * 4, &o->view_stride, 4);
}

// ---------------------------------------------------------------- dispatch

static void encode(id<MTLCommandBuffer> cb, Arm *a, const Opts *o, int dispatches) {
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:a.pso];
    [enc setBuffer:a.heap offset:0 atIndex:0];
    [enc setBuffer:a.samplerHeap offset:0 atIndex:1];
    if (a.topBuf) [enc setBuffer:a.topBuf offset:0 atIndex:2];
    else [enc setBytes:a.top.bytes length:a.top.length atIndex:2];
    for (id<MTLResource> r in a.uses) [enc useResource:r usage:MTLResourceUsageRead | MTLResourceUsageWrite];
    MTLSize groups = MTLSizeMake(o->grid[0], o->grid[1], o->grid[2]);
    for (int i = 0; i < dispatches; i++) [enc dispatchThreadgroups:groups threadsPerThreadgroup:a.threads];
    [enc endEncoding];
}

static void check_cb(id<MTLCommandBuffer> cb, const char *what) {
    if (cb.status == MTLCommandBufferStatusError || cb.error)
        die(EXIT_GPU, "%s: GPU command buffer error: %s (bindings or synthetic inputs made the shader fault; "
                      "try --fill-cbv zero --fill-user zero, --user-data, --heap-tex/--slot-tex)",
            what, cb.error ? cb.error.localizedDescription.UTF8String : "status error");
}

static void reset_arm(id<MTLCommandQueue> q, const Opts *o, const Plan *pl, Arm *a, NSArray<NSData *> *pristine, NSArray *texPristine) {
    for (int i = 0; i < pl->n; i++) memcpy(a.bufs[i].contents, pristine[i].bytes, pl->b[i].len);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    for (int k = 0; k < TEX_BUFFER; k++)
        if (pl->tex_used[k]) blit_tex(blit, o, k, a.texs[k], texPristine[k], 1);
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    check_cb(cb, "reset");
}

static void readback_textures(id<MTLCommandQueue> q, const Opts *o, const Plan *pl, Arm *a) {
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    for (int k = 0; k < TEX_BUFFER; k++)
        if (pl->tex_used[k]) blit_tex(blit, o, k, a.texs[k], a.texRead[k], 0);
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    check_cb(cb, "readback");
}

// ---------------------------------------------------------------- compare

typedef struct {
    size_t bytes, diff_dwords;
    long max_ulp;
    int found;
    char where[64];
    size_t offset;
    uint32_t a, b;
} Cmp;

static long ulp_dist(uint32_t a, uint32_t b) {
    float fa, fb;
    memcpy(&fa, &a, 4);
    memcpy(&fb, &b, 4);
    if (isnan(fa) && isnan(fb)) return 0;
    if (isnan(fa) || isnan(fb)) return -1;
    int64_t ia = (a & 0x80000000u) ? -(int64_t)(a & 0x7fffffffu) : (int64_t)a;
    int64_t ib = (b & 0x80000000u) ? -(int64_t)(b & 0x7fffffffu) : (int64_t)b;
    int64_t d = ia - ib;
    return (long)(d < 0 ? -d : d);
}

static void note_diff(Cmp *c, const char *where, size_t offset, uint32_t a, uint32_t b) {
    c->diff_dwords++;
    if (c->found) return;
    c->found = 1;
    snprintf(c->where, sizeof(c->where), "%s", where);
    c->offset = offset, c->a = a, c->b = b;
}

static void compare_region(Cmp *c, const char *where, const uint8_t *a, const uint8_t *b, size_t len, long ulp) {
    c->bytes += len;
    if (!memcmp(a, b, len)) return;
    size_t words = len / 4;
    for (size_t i = 0; i < words; i++) {
        uint32_t x, y;
        memcpy(&x, a + i * 4, 4);
        memcpy(&y, b + i * 4, 4);
        if (x == y) continue;
        if (ulp >= 0) {
            long d = ulp_dist(x, y);
            if (d >= 0 && d <= ulp) {
                if (d > c->max_ulp) c->max_ulp = d;
                continue;
            }
        }
        note_diff(c, where, i * 4, x, y);
    }
    for (size_t i = words * 4; i < len; i++)
        if (a[i] != b[i]) note_diff(c, where, i, a[i], b[i]);
}

static NSMutableArray<NSData *> *snapshot(const Plan *pl, Arm *a) {
    NSMutableArray<NSData *> *s = [NSMutableArray array];
    for (int i = 0; i < pl->n; i++) [s addObject:[NSData dataWithBytes:a.bufs[i].contents length:pl->b[i].len]];
    for (int k = 0; k < TEX_BUFFER; k++)
        if (pl->tex_used[k]) {
            id<MTLBuffer> r = a.texRead[k];
            [s addObject:[NSData dataWithBytes:r.contents length:r.length]];
        }
    return s;
}

static NSArray<NSString *> *snapshot_names(const Plan *pl) {
    NSMutableArray<NSString *> *n = [NSMutableArray array];
    for (int i = 0; i < pl->n; i++) [n addObject:@(pl->b[i].name)];
    for (int k = 0; k < TEX_BUFFER; k++)
        if (pl->tex_used[k]) [n addObject:[NSString stringWithFormat:@"texture %s", kTexNames[k]]];
    return n;
}

static Cmp compare_snaps(NSArray<NSData *> *x, NSArray<NSData *> *y, NSArray<NSString *> *names, long ulp) {
    Cmp c;
    memset(&c, 0, sizeof(c));
    for (NSUInteger i = 0; i < x.count; i++)
        compare_region(&c, names[i].UTF8String, x[i].bytes, y[i].bytes, x[i].length, ulp);
    return c;
}

static void print_mismatch(const char *label, const char *left, const char *right, const Cmp *c) {
    float fa, fb;
    memcpy(&fa, &c->a, 4);
    memcpy(&fb, &c->b, 4);
    printf("%s: %zu differing dwords in %zu bytes; first in [%s] at byte 0x%zx (dword %zu): "
           "%s=0x%08x (%.9g) %s=0x%08x (%.9g)\n",
           label, c->diff_dwords, c->bytes, c->where, c->offset, c->offset / 4, left, c->a, (double)fa, right, c->b, (double)fb);
}

// ---------------------------------------------------------------- stats

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

typedef struct {
    double p50, p90, min, mean;
} Stats;

static Stats stats(double *v, int n) {
    qsort(v, (size_t)n, sizeof(double), cmp_double);
    Stats s = {v[n / 2], v[(int)((n - 1) * 0.9)], v[0], 0};
    for (int i = 0; i < n; i++) s.mean += v[i];
    s.mean /= n;
    return s;
}

// ---------------------------------------------------------------- arms

static void load_arm(id<MTLDevice> dev, const Opts *o, Arm *a, const char *dxil_path, const char *lib_path, const char *msl_path,
                     const char *which) {
    char entry[256] = {0};
    uint32_t tg[3] = {0, 0, 0};
    RootParam params[MAX_PARAMS];
    uint32_t np = 0, nsamplers = o->static_samplers;
    const char *label = a.label.UTF8String;
    NSData *dxil = dxil_path ? read_file(dxil_path) : nil;
    if (o->root) {
        parse_root(o->root, params, &np);
    } else if (dxil) {
        PsvBinding b[MAX_PARAMS * 2];
        uint32_t nb = 0, derived = 0;
        if (!psv0_read(dxil, tg, b, &nb, MAX_PARAMS * 2)) die(EXIT_USAGE, "%s: %s has no readable PSV0 part; pass --root", label, dxil_path);
        derive_root(label, b, nb, o->user_dwords, params, &np, &derived);
        if (!o->static_samplers_set) nsamplers = derived;
    } else if (lib_path) {
        die(EXIT_USAGE, "--base-metallib/--new-metallib need --root (the layout the metallib was converted with)");
    } else {
        die(EXIT_USAGE, "--base-msl/--new-msl need --root (packed layout)");
    }
    a.params = calloc(MAX_PARAMS, sizeof(RootParam));
    memcpy(a.params, params, sizeof(RootParam) * np);
    a.nparams = np, a.nsamplers = nsamplers;
    a.loc = calloc(MAX_PARAMS * 2, sizeof(Loc));
    uint32_t nloc = 0, top = 0;
    NSError *err = nil;
    if (msl_path) {
        top = packed_layout(params, np, a.loc);
        nloc = np;
        NSString *src = [NSString stringWithContentsOfFile:@(msl_path) encoding:NSUTF8StringEncoding error:&err];
        if (!src) die(EXIT_USAGE, "cannot read %s", msl_path);
        a.library = [dev newLibraryWithSource:src options:[MTLCompileOptions new] error:&err];
        if (!a.library) die(EXIT_USAGE, "%s: MSL compile failed: %s", label, err.localizedDescription.UTF8String);
    } else {
#if HAVE_IRCONVERTER
        if (!g_ir_loaded) die(EXIT_USAGE, "libmetalirconverter not found: pass --irconverter-lib or set METAL_IRCONVERTER_LIB");
        IRRootSignature *sig = ir_root_sig(label, params, np, nsamplers, o->desc_flags);
        top = ir_layout(label, sig, a.loc, &nloc);
        if (dxil) {
            uint32_t rtg[3] = {0, 0, 0};
            NSData *metallib = ir_compile(label, dxil, sig, o, entry, sizeof(entry), rtg);
            if (rtg[0] && rtg[1] && rtg[2]) memcpy(tg, rtg, sizeof(tg));
            if (o->save_metallib) {
                NSString *path = [NSString stringWithFormat:@"%s.%s.metallib", o->save_metallib, which];
                if (![metallib writeToFile:path atomically:YES]) die(EXIT_USAGE, "cannot write %s", path.UTF8String);
                printf("%s: wrote %s (%zu bytes)\n", label, path.UTF8String, (size_t)metallib.length);
            }
            dispatch_data_t data = dispatch_data_create(metallib.bytes, metallib.length, dispatch_get_main_queue(),
                                                        DISPATCH_DATA_DESTRUCTOR_DEFAULT);
            a.library = [dev newLibraryWithData:data error:&err];
        } else {
            a.library = [dev newLibraryWithURL:[NSURL fileURLWithPath:@(lib_path)] error:&err];
        }
        p_IRRootSignatureDestroy(sig);
        if (!a.library) die(EXIT_USAGE, "%s: cannot load the metallib: %s", label, err.localizedDescription.UTF8String);
#else
        (void)which;
        (void)lib_path;
        die(EXIT_USAGE, "built without metal_irconverter.h (install Metal Shader Converter, rebuild with -I/usr/local/include); "
                        "only --base-msl/--new-msl work");
#endif
    }
    if (nloc < np) die(EXIT_USAGE, "%s: root layout has %u locations for %u parameters", label, nloc, np);
    for (uint32_t i = 0; i < np; i++)
        if (a.loc[i].type != kRpLocType[params[i].kind])
            die(EXIT_USAGE, "%s: location %u is IRResourceType %u, parameter %s wants %u", label, i, a.loc[i].type,
                kRpNames[params[i].kind], kRpLocType[params[i].kind]);
    a.nloc = nloc, a.topSize = top;

    NSString *name = o->entry ? @(o->entry) : (entry[0] ? @(entry) : nil);
    id<MTLFunction> fn = nil;
    if (name) {
        fn = [a.library newFunctionWithName:name];
    } else {
        for (NSString *n in [a.library.functionNames sortedArrayUsingSelector:@selector(compare:)]) {
            id<MTLFunction> f = [a.library newFunctionWithName:n];
            if (f.functionType == MTLFunctionTypeKernel) {
                fn = f, name = n;
                break;
            }
        }
    }
    if (!fn) die(EXIT_USAGE, "%s: no kernel function%s%s", label, name ? " named " : "", name ? name.UTF8String : "");
    a.entry = name;
    if (o->threads_set) memcpy(tg, o->threads, sizeof(tg));
    if (!(tg[0] && tg[1] && tg[2])) {
        if (msl_path) tg[0] = 64, tg[1] = 1, tg[2] = 1;
        else die(EXIT_USAGE, "%s: no threadgroup size from reflection; pass --threads", label);
    }
    a.threads = MTLSizeMake(tg[0], tg[1], tg[2]);

    MTLComputePipelineDescriptor *pd = [MTLComputePipelineDescriptor new];
    pd.computeFunction = fn;
    pd.label = [NSString stringWithFormat:@"%@ %@", a.label, name];
    uint64_t total = (uint64_t)tg[0] * tg[1] * tg[2];
    if (o->pso_hints) { /* ComputePipelineHints::for_title */
        pd.threadGroupSizeIsMultipleOfThreadExecutionWidth = total % 32 == 0;
        pd.buffers[2].mutability = MTLMutabilityImmutable;
    }
    if (o->tg_cap && total > 0 && total <= 1024 && total % 32 == 0) pd.maxTotalThreadsPerThreadgroup = (NSUInteger)total;
    a.pso = [dev newComputePipelineStateWithDescriptor:pd options:MTLPipelineOptionNone reflection:nil error:&err];
    if (!a.pso) die(EXIT_USAGE, "%s: compute pipeline failed: %s", label, err.localizedDescription.UTF8String);
    if (total > a.pso.maxTotalThreadsPerThreadgroup)
        die(EXIT_USAGE, "%s: threadgroup of %llu threads exceeds the pipeline's maxTotalThreadsPerThreadgroup %lu", label,
            (unsigned long long)total, (unsigned long)a.pso.maxTotalThreadsPerThreadgroup);
}

static void print_arm(Arm *a) {
    printf("%-4s entry=%s threads=%lu,%lu,%lu maxTotalThreadsPerThreadgroup=%lu threadExecutionWidth=%lu "
           "staticThreadgroupMemoryLength=%lu top_level_bytes=%u static_samplers=%u root=",
           a.label.UTF8String, a.entry.UTF8String, (unsigned long)a.threads.width, (unsigned long)a.threads.height,
           (unsigned long)a.threads.depth, (unsigned long)a.pso.maxTotalThreadsPerThreadgroup,
           (unsigned long)a.pso.threadExecutionWidth, (unsigned long)a.pso.staticThreadgroupMemoryLength, a.topSize,
           a.nsamplers);
    if (!a.nparams) printf("none");
    for (uint32_t i = 0; i < a.nparams; i++) {
        const RootParam *p = &a.params[i];
        printf("%s%s:%u", i ? "," : "", kRpNames[p->kind], p->kind == RP_CONST ? p->num : p->reg);
        if (p->space != (p->kind == RP_CONST ? USER_DATA_SPACE : ROOT_CBV_SPACE)) printf("@%u", p->space);
    }
    printf("\n");
}

// ---------------------------------------------------------------- main

int main(int argc, char **argv) {
    @autoreleasepool {
        setvbuf(stdout, NULL, _IOLBF, 0);
        Opts o;
        parse_args(argc, argv, &o);
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) die(EXIT_USAGE, "no Metal device");
        if (!o.base_msl) ir_load(o.irconverter_lib);
        printf("device=%s irconverter=%s compat=0x%x gpu_family=%s deploy=%s desc_flags=0x%x grid=%u,%u,%u seed=%llu\n",
               dev.name.UTF8String, g_ir_loaded ? g_ir_path : "unused", o.compat, o.gpu_family, o.deploy, o.desc_flags,
               o.grid[0], o.grid[1], o.grid[2], (unsigned long long)o.seed);

        Arm *A = [Arm new], *B = [Arm new];
        A.label = @"base";
        B.label = @"new";
        load_arm(dev, &o, A, o.base_dxil, o.base_lib, o.base_msl, "base");
        load_arm(dev, &o, B, o.new_dxil, o.new_lib, o.new_msl, "new");
        print_arm(A);
        print_arm(B);
        if (A.threads.width != B.threads.width || A.threads.height != B.threads.height || A.threads.depth != B.threads.depth)
            printf("note: threadgroup sizes differ; each arm dispatches %u,%u,%u groups of its own size\n", o.grid[0], o.grid[1],
                   o.grid[2]);

        /* One plan for both arms: identical contents under identical names. */
        Plan *pl = calloc(1, sizeof(Plan));
        char name[48];
        for (uint32_t v = 0; v < o.out_bufs; v++) {
            snprintf(name, sizeof(name), "heap view %u", v);
            plan_add(pl, name, (size_t)o.buf_kb * 1024, o.fill_buf, 0);
        }
        pl->heap_views = (int)o.out_bufs;
        plan_params(pl, &o, A.params, A.nparams);
        plan_params(pl, &o, B.params, B.nparams);
        pl->tex_used[o.heap_tex] = 1;
        for (int i = 0; i < o.slot_tex_n; i++) pl->tex_used[o.slot_tex_kind[i]] = 1;
        if (!pl->tex_used[TEX_2D] && !pl->tex_used[TEX_2DARRAY] && !pl->tex_used[TEX_3D] && !pl->tex_used[TEX_CUBE])
            pl->tex_used[TEX_2D] = 1; /* one-view tables name a texture too */

        NSMutableArray<NSData *> *pristine = [NSMutableArray array];
        size_t total_bytes = 0;
        for (int i = 0; i < pl->n; i++) {
            NSMutableData *d = [NSMutableData dataWithLength:pl->b[i].len];
            fill_bytes(d.mutableBytes, d.length, pl->b[i].fill, fnv1a(pl->b[i].name, o.seed));
            if (pl->b[i].strides) fill_strides(d.mutableBytes, d.length, &o);
            [pristine addObject:d];
            total_bytes += d.length;
        }
        NSMutableArray *texPristine = [NSMutableArray array];
        for (int k = 0; k < TEX_KINDS; k++) {
            if (k == TEX_BUFFER || !pl->tex_used[k]) {
                [texPristine addObject:[NSNull null]];
                continue;
            }
            size_t n = tex_bytes(&o, k);
            id<MTLBuffer> b = [dev newBufferWithLength:n options:MTLResourceStorageModeShared];
            snprintf(name, sizeof(name), "texture %s", kTexNames[k]);
            fill_bytes(b.contents, n, o.fill_buf, fnv1a(name, o.seed));
            [texPristine addObject:b];
        }
        build_resources(dev, &o, pl, A, pristine);
        build_resources(dev, &o, pl, B, pristine);
        printf("resources: %d buffers (%.1f MiB per arm), heap %u slots, sampler heap %u slots, heap-tex %s\n", pl->n,
               (double)total_bytes / 1048576.0, o.heap_slots, o.sampler_slots, kTexNames[o.heap_tex]);

        /* Verify: each run resets both arms to the same contents, dispatches
         * once and compares every buffer and texture. */
        id<MTLCommandQueue> q = [dev newCommandQueue];
        NSArray<NSString *> *names = snapshot_names(pl);
        NSMutableArray<NSData *> *initial = nil, *first[2] = {nil, nil};
        Arm *arms[2] = {A, B};
        int mismatch = 0, unstable = 0;
        Cmp worst;
        memset(&worst, 0, sizeof(worst));
        long max_ulp = 0;
        size_t compared = 0;
        for (int r = 0; r < o.verify_runs; r++) {
            NSMutableArray<NSData *> *snap[2];
            for (int k = 0; k < 2; k++) {
                Arm *a = arms[k];
                reset_arm(q, &o, pl, a, pristine, texPristine);
                if (!initial) {
                    readback_textures(q, &o, pl, a);
                    initial = snapshot(pl, a);
                }
                id<MTLCommandBuffer> cb = [q commandBuffer];
                encode(cb, a, &o, 1);
                [cb commit];
                [cb waitUntilCompleted];
                check_cb(cb, a.label.UTF8String);
                readback_textures(q, &o, pl, a);
                snap[k] = snapshot(pl, a);
            }
            if (r == 0) {
                first[0] = snap[0], first[1] = snap[1];
                Cmp w = compare_snaps(initial, snap[0], names, -1);
                printf("base changed %zu dwords of %zu bytes%s\n", w.diff_dwords, w.bytes,
                       w.diff_dwords ? "" : " (none: check --root, --grid and the inputs)");
            } else {
                for (int k = 0; k < 2; k++) {
                    Cmp s = compare_snaps(first[k], snap[k], names, -1);
                    if (!s.diff_dwords) continue;
                    unstable = 1;
                    printf("VERIFY: UNSTABLE %s run %d differs from its run 0\n", arms[k].label.UTF8String, r);
                    print_mismatch("  detail", "run0", "runN", &s);
                }
            }
            Cmp c = compare_snaps(snap[0], snap[1], names, o.ulp);
            compared = c.bytes;
            if (c.max_ulp > max_ulp) max_ulp = c.max_ulp;
            if (c.diff_dwords) {
                if (!mismatch) worst = c;
                mismatch = 1;
            }
        }
        int verdict = mismatch ? EXIT_MISMATCH : unstable ? EXIT_UNSTABLE : 0;
        if (mismatch) {
            printf("VERIFY: FAIL (%d runs)\n", o.verify_runs);
            print_mismatch("  mismatch", "base", "new", &worst);
        } else if (!unstable) {
            if (o.ulp >= 0)
                printf("VERIFY: PASS (within %ld ulp, max %ld, across %zu bytes, %d runs)\n", o.ulp, max_ulp, compared, o.verify_runs);
            else
                printf("VERIFY: PASS (bit-exact across %zu bytes, %d runs)\n", compared, o.verify_runs);
        }

        /* Timing: A B A B command buffers, GPUStartTime..GPUEndTime each. */
        Stats sa = {0, 0, 0, 0}, sb = {0, 0, 0, 0};
        int timed = 0;
        if (!o.verify_only) {
            reset_arm(q, &o, pl, A, pristine, texPristine);
            reset_arm(q, &o, pl, B, pristine, texPristine);
            double *ta = calloc((size_t)o.iters, sizeof(double)), *tb = calloc((size_t)o.iters, sizeof(double));
            for (int i = -o.warmup; i < o.iters; i++) {
                @autoreleasepool {
                    id<MTLCommandBuffer> ca = [q commandBuffer];
                    encode(ca, A, &o, o.batch);
                    [ca commit];
                    id<MTLCommandBuffer> cn = [q commandBuffer];
                    encode(cn, B, &o, o.batch);
                    [cn commit];
                    [cn waitUntilCompleted];
                    [ca waitUntilCompleted];
                    check_cb(ca, "base timing");
                    check_cb(cn, "new timing");
                    if (i >= 0) {
                        ta[i] = (ca.GPUEndTime - ca.GPUStartTime) * 1e6 / o.batch;
                        tb[i] = (cn.GPUEndTime - cn.GPUStartTime) * 1e6 / o.batch;
                    }
                }
            }
            sa = stats(ta, o.iters);
            sb = stats(tb, o.iters);
            free(ta);
            free(tb);
            timed = 1;
            double delta = sb.p50 - sa.p50, pct = sa.p50 > 0 ? delta / sa.p50 * 100.0 : 0.0;
            printf("TIMING: base p50=%.2f us (p90=%.2f, min=%.2f) | new p50=%.2f us (p90=%.2f, min=%.2f) | delta=%+.1f%% (%+.2f us)"
                   " [%d A B pairs, %d dispatch%s per command buffer]\n",
                   sa.p50, sa.p90, sa.min, sb.p50, sb.p90, sb.min, pct, delta, o.iters, o.batch, o.batch == 1 ? "" : "es");
        }

        const char *vtext = verdict == 0 ? "PASS" : verdict == EXIT_MISMATCH ? "FAIL" : "UNSTABLE";
        printf("SHADER_AB_RESULT verify=%s verify_bytes=%zu verify_runs=%d diff_dwords=%zu", vtext, compared, o.verify_runs,
               worst.diff_dwords);
        if (worst.found) printf(" first_diff_buffer=\"%s\" first_diff_byte=%zu first_diff_dword=%zu", worst.where, worst.offset, worst.offset / 4);
        printf(" base_threads=%lu,%lu,%lu new_threads=%lu,%lu,%lu base_tew=%lu new_tew=%lu base_max_tpt=%lu new_max_tpt=%lu"
               " base_tg_mem=%lu new_tg_mem=%lu",
               (unsigned long)A.threads.width, (unsigned long)A.threads.height, (unsigned long)A.threads.depth,
               (unsigned long)B.threads.width, (unsigned long)B.threads.height, (unsigned long)B.threads.depth,
               (unsigned long)A.pso.threadExecutionWidth, (unsigned long)B.pso.threadExecutionWidth,
               (unsigned long)A.pso.maxTotalThreadsPerThreadgroup, (unsigned long)B.pso.maxTotalThreadsPerThreadgroup,
               (unsigned long)A.pso.staticThreadgroupMemoryLength, (unsigned long)B.pso.staticThreadgroupMemoryLength);
        if (timed)
            printf(" base_p50_us=%.3f base_p90_us=%.3f base_min_us=%.3f base_mean_us=%.3f new_p50_us=%.3f new_p90_us=%.3f"
                   " new_min_us=%.3f new_mean_us=%.3f delta_pct=%.2f delta_us=%.3f iters=%d batch=%d",
                   sa.p50, sa.p90, sa.min, sa.mean, sb.p50, sb.p90, sb.min, sb.mean,
                   sa.p50 > 0 ? (sb.p50 - sa.p50) / sa.p50 * 100.0 : 0.0, sb.p50 - sa.p50, o.iters, o.batch);
        printf("\n");
        free(pl);
        return verdict;
    }
}
