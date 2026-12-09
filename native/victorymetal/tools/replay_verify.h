// Portable half of `shader_replay.mm` (#5906 V5): output comparison, decoders,
// tolerances, verdicts and manifest parsing. Plain C++17: no Objective-C, no Metal,
// so `replay_verify_test.mm` runs it on Linux (`build_replay_verify_test.sh`).
#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

namespace replay {

struct VerifyStats {
  bool pass = true;
  uint64_t compared_resources = 0;
  uint64_t compared_bytes = 0;
  uint64_t bit_diffs = 0;
  uint64_t byte_diffs = 0;
  uint64_t new_nan_inf = 0;
  uint32_t max_ulp = 0;
  double max_abs_err = 0.0;
  double p99_abs_err = 0.0;
  std::string status;
  std::string failure_detail;
  std::vector<std::string> inconclusive; // "label: reason" of each inconclusive resource

  std::string status_str() const {
    if (!status.empty()) return status;
    return pass ? "PASS" : "FAIL";
  }
};

inline uint16_t read_le16(const uint8_t *p) {
  return static_cast<uint16_t>(uint16_t(p[0]) | (uint16_t(p[1]) << 8));
}

inline uint32_t read_le32(const uint8_t *p) {
  return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

inline uint64_t read_le64(const uint8_t *p) {
  return uint64_t(read_le32(p)) | (uint64_t(read_le32(p + 4)) << 32);
}

// ============================================================================
// IEEE helpers
// ============================================================================

inline int64_t float_to_ordered_int(uint32_t bits) {
  if (bits & 0x80000000u) {
    return -static_cast<int64_t>(bits & 0x7FFFFFFFu);
  }
  return static_cast<int64_t>(bits);
}

inline bool f16_is_nan(uint16_t bits) {
  return ((bits & 0x7C00u) == 0x7C00u) && ((bits & 0x03FFu) != 0u);
}

inline bool f16_is_inf(uint16_t bits) {
  return ((bits & 0x7C00u) == 0x7C00u) && ((bits & 0x03FFu) == 0u);
}

// Signed half-float ordered integer distance: +0.0 (0x0000) and -0.0 (0x8000) both map to 0.
inline int32_t f16_to_ordered_int(uint16_t bits) {
  if (bits & 0x8000u) {
    return -static_cast<int32_t>(bits & 0x7FFFu);
  }
  return static_cast<int32_t>(bits);
}

// Exact IEEE-754 binary16 -> binary32 decode.
inline float f16_to_f32(uint16_t bits) {
  uint32_t sign = static_cast<uint32_t>(bits >> 15) << 31;
  uint32_t exp = (bits >> 10) & 0x1Fu;
  uint32_t mant = bits & 0x03FFu;
  uint32_t f32_bits = 0;
  if (exp == 0u) {
    if (mant == 0u) {
      f32_bits = sign;
    } else {
      uint32_t e = 113u; // 127 - 14
      while ((mant & 0x0400u) == 0u) {
        mant <<= 1;
        --e;
      }
      mant &= 0x03FFu;
      f32_bits = sign | (e << 23) | (mant << 13);
    }
  } else if (exp == 31u) {
    if (mant == 0u) {
      f32_bits = sign | 0x7F800000u;
    } else {
      f32_bits = sign | 0x7FC00000u | (mant << 13);
    }
  } else {
    f32_bits = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &f32_bits, sizeof(out));
  return out;
}

// ============================================================================
// Per-resource classes and tolerances (spec §1, `differential-shader-gate.md`)
// ============================================================================

// How a resource's bytes are read: by the format the shader sees (a texture's view format,
// a typed buffer's format), else by the capture's element hint.
enum class Decoder {
  Bits,      // integers, masks, ids, raw bytes: bitwise
  F32,       // IEEE binary32 lanes: ULP + abs (or abs + rel under fast math)
  F16,       // IEEE binary16 lanes: ULP + abs
  D32F,      // depth: 0 ULP
  Unorm,     // `channels` x `channel_bits` unsigned normalized codes
  Snorm,     // the same, signed (the two lowest codes are both -1.0)
  RGB10A2,   // 10:10:10:2 unorm codes
  RG11B10F,  // 11:11:10 unsigned small floats
  RGB9E5,    // shared-exponent floats
  None,      // no decoder: identical bytes pass, any difference is inconclusive
};

struct ResourceClass {
  Decoder decoder = Decoder::Bits;
  uint32_t element_bytes = 4; // one compared element (a lane for f32/f16/d32f, a pixel otherwise)
  uint32_t channels = 1;      // Unorm/Snorm
  uint32_t channel_bits = 8;  // Unorm/Snorm
  const char *name = "bits";
};

// The class of `MTLPixelFormat` value `fmt`.
inline ResourceClass class_of_format(uint32_t fmt) {
  auto norm = [](Decoder d, uint32_t channels, uint32_t bits, const char *name) {
    return ResourceClass{d, channels * bits / 8, channels, bits, name};
  };
  auto bits = [](uint32_t bytes) { return ResourceClass{Decoder::Bits, bytes, 1, 8, "bits"}; };
  switch (fmt) {
  case 1: case 10: case 11: return norm(Decoder::Unorm, 1, 8, "unorm8");   // A8, R8 (sRGB)
  case 12: return norm(Decoder::Snorm, 1, 8, "snorm8");
  case 13: case 14: case 253: return bits(1);                                // R8 int, Stencil8
  case 20: case 250: return norm(Decoder::Unorm, 1, 16, "unorm16");        // R16, Depth16
  case 22: return norm(Decoder::Snorm, 1, 16, "snorm16");
  case 23: case 24: return bits(2);
  case 25: return ResourceClass{Decoder::F16, 2, 1, 16, "f16"};
  case 30: case 31: return norm(Decoder::Unorm, 2, 8, "unorm8");
  case 32: return norm(Decoder::Snorm, 2, 8, "snorm8");
  case 33: case 34: return bits(2);
  case 53: case 54: return bits(4);
  case 55: return ResourceClass{Decoder::F32, 4, 1, 32, "f32"};
  case 60: return norm(Decoder::Unorm, 2, 16, "unorm16");
  case 62: return norm(Decoder::Snorm, 2, 16, "snorm16");
  case 63: case 64: return bits(4);
  case 65: return ResourceClass{Decoder::F16, 2, 1, 16, "f16"};
  case 70: case 71: case 80: case 81: return norm(Decoder::Unorm, 4, 8, "unorm8"); // RGBA8, BGRA8
  case 72: return norm(Decoder::Snorm, 4, 8, "snorm8");
  case 73: case 74: return bits(4);
  case 90: case 94: return ResourceClass{Decoder::RGB10A2, 4, 4, 10, "rgb10a2"}; // RGB10A2, BGR10A2
  case 91: return bits(4);
  case 92: return ResourceClass{Decoder::RG11B10F, 4, 3, 11, "rg11b10f"};
  case 93: return ResourceClass{Decoder::RGB9E5, 4, 3, 9, "rgb9e5"};
  case 103: case 104: return bits(8);
  case 105: return ResourceClass{Decoder::F32, 4, 1, 32, "f32"};
  case 110: return norm(Decoder::Unorm, 4, 16, "unorm16");
  case 112: return norm(Decoder::Snorm, 4, 16, "snorm16");
  case 113: case 114: return bits(8);
  case 115: return ResourceClass{Decoder::F16, 2, 1, 16, "f16"};
  case 123: case 124: return bits(16);
  case 125: return ResourceClass{Decoder::F32, 4, 1, 32, "f32"};
  // Depth32Float, and Depth32Float_Stencil8 read back as its depth plane.
  case 252: case 260: return ResourceClass{Decoder::D32F, 4, 1, 32, "d32f"};
  default: return ResourceClass{Decoder::None, 1, 1, 8, "no-decoder"};
  }
}

// A buffer's class: its typed view's format, else the capture's element hint.
inline ResourceClass class_of_buffer(const std::string &element_hint, bool typed, uint32_t typed_format) {
  if (typed && typed_format != 0) return class_of_format(typed_format);
  if (element_hint == "f32") return ResourceClass{Decoder::F32, 4, 1, 32, "f32"};
  if (element_hint == "f16") return ResourceClass{Decoder::F16, 2, 1, 16, "f16"};
  return ResourceClass{Decoder::Bits, 4, 1, 8, "bits"};
}

// A texture's class: the format of the view the shader reads and writes.
inline ResourceClass class_of_texture(uint32_t view_pixel_format) { return class_of_format(view_pixel_format); }

enum class VerifyMode {
  Spec,  // per resource, by class (§1); the default
  Exact, // every resource bitwise (debug)
};

// The candidate's floating point profile (manifest `pair.candidate.math_mode` / `transcendental`).
struct FpProfile {
  bool fast_math = false;
  bool transcendental = false;
  bool relaxed() const { return fast_math || transcendental; }
};

// Thresholds of §1. `--max-ulp` / `--max-abs` set the f32 element ones.
struct Tolerance {
  VerifyMode mode = VerifyMode::Spec;
  uint32_t f32_ulp = 4;          // element fails with ULP above this ...
  double f32_abs = 1e-6;         // ... and abs above this
  uint32_t f32_p99_ulp = 2;      // resource fails with p99 ULP above this
  double fast_abs = 1e-5;        // relaxed f32: abs > fast_abs * max(1, |base|) ...
  double fast_rel = 1e-4;        // ... or rel above this (|base| > 1e-6 only)
  uint32_t f16_ulp = 2;
  double f16_abs = 1e-3;         // f16: abs > f16_abs * max(1, |base|)
  uint32_t code_diff = 1;        // unorm/snorm: any element further than this fails ...
  double code_one_share = 0.001; // ... and more than 0.1 % of elements off by one code
  double packed_float_rel = 1.0 / 64.0; // RG11B10F / RGB9E5: rel above 2^-6
};

struct ResourceResult {
  std::string label;
  std::string class_name;
  std::string status = "PASS"; // PASS | FAIL | INCONCLUSIVE
  std::string reason;          // first failing rule: bits, ulp, p99-ulp, abs, rel, code, code-share,
                               // new-nan-inf, nan-lost, multiset, size, no-decoder, aa-unstable
  std::string detail;
  uint64_t compared_bytes = 0;
  uint64_t elements = 0;
  uint64_t diff_elements = 0;
  uint64_t bit_diffs = 0;
  uint64_t new_nan_inf = 0;
  uint64_t nan_lost = 0;
  uint32_t max_ulp = 0;
  uint32_t p99_ulp = 0;
  uint32_t max_code_diff = 0;
  double max_abs = 0.0;
  double p99_abs = 0.0;
  double max_rel = 0.0;
  int64_t first_diff = -1; // element index
  int64_t worst = -1;      // element index of the largest ULP / code / abs difference
  uint32_t channel_mask = 0; // bit c: a channel c (or lane c of a pixel) differs
  bool nondeterministic = false; // A/A: the baseline differs from itself by order only
  bool multiset = false;         // compared as a multiset of elements

  bool failed() const { return status == "FAIL"; }
  bool inconclusive() const { return status == "INCONCLUSIVE"; }
};

namespace detail {

inline void fail(ResourceResult &r, const char *reason, const std::string &what) {
  if (r.status == "FAIL") return;
  r.status = "FAIL";
  r.reason = reason;
  r.detail = r.label + " " + what;
}

// Nearest-rank percentile of `v` (sorted in place).
template <typename T> T percentile(std::vector<T> &v, double p) {
  if (v.empty()) return T{};
  std::sort(v.begin(), v.end());
  size_t rank = static_cast<size_t>(std::ceil(p * double(v.size())));
  return v[std::min(v.size(), std::max<size_t>(rank, 1)) - 1];
}

inline uint32_t f32_bits(float f) {
  uint32_t b;
  std::memcpy(&b, &f, 4);
  return b;
}

inline float bits_f32(uint32_t b) {
  float f;
  std::memcpy(&f, &b, 4);
  return f;
}

// A small unsigned float of `mbits` mantissa bits and a 5-bit exponent (RG11B10F channels).
inline float small_float(uint32_t exp, uint32_t mant, uint32_t mbits) {
  if (exp == 31) return mant == 0 ? INFINITY : NAN;
  if (exp == 0) return std::ldexp(float(mant), -14 - int(mbits));
  return std::ldexp(1.0f + float(mant) / float(1u << mbits), int(exp) - 15);
}

} // namespace detail

// RG11B10F decode of one 32-bit element: r = bits 0..10, g = 11..21 (6-bit mantissa,
// 5-bit exponent), b = 22..31 (5-bit mantissa).
inline void decode_rg11b10f(uint32_t v, float out[3]) {
  out[0] = detail::small_float((v >> 6) & 31, v & 63, 6);
  out[1] = detail::small_float((v >> 17) & 31, (v >> 11) & 63, 6);
  out[2] = detail::small_float((v >> 27) & 31, (v >> 22) & 31, 5);
}

// RGB9E5 decode: 9-bit mantissas r, g, b at bits 0, 9, 18 and a shared 5-bit exponent at 27:
// value = mantissa * 2^(exponent - 15 - 9).
inline void decode_rgb9e5(uint32_t v, float out[3]) {
  int e = int(v >> 27) - 24;
  for (int c = 0; c < 3; ++c) out[c] = std::ldexp(float((v >> (9 * c)) & 511), e);
}

// Codes of a unorm/snorm element (`channels` x `bits`, little endian), snorm codes clamped to
// -(2^(bits-1) - 1) (both lowest codes are -1.0), or RGB10A2's four.
inline void element_codes(const ResourceClass &cls, const uint8_t *p, int32_t out[4]) {
  if (cls.decoder == Decoder::RGB10A2) {
    uint32_t v = read_le32(p);
    out[0] = int32_t(v & 1023);
    out[1] = int32_t((v >> 10) & 1023);
    out[2] = int32_t((v >> 20) & 1023);
    out[3] = int32_t(v >> 30);
    return;
  }
  for (uint32_t c = 0; c < cls.channels; ++c) {
    uint32_t raw = cls.channel_bits == 8 ? p[c] : read_le16(p + 2 * c);
    if (cls.decoder == Decoder::Snorm) {
      int32_t s = cls.channel_bits == 8 ? int32_t(int8_t(raw)) : int32_t(int16_t(raw));
      int32_t lowest = -((1 << (cls.channel_bits - 1)) - 1);
      out[c] = std::max(s, lowest);
    } else {
      out[c] = int32_t(raw);
    }
  }
}

namespace detail {

// IEEE lane comparison shared by f32, f16 and depth. `e`/`a` decoded, `ord_*` the
// sign-magnitude ordered integers (both zeros are 0), `*_denorm` whether a value is zero or
// subnormal. Returns false when the lane already failed on a NaN/Inf rule.
struct Lane {
  bool e_nan, a_nan, e_inf, a_inf, e_tiny, a_tiny;
  double e, a;
  int64_t ord_e, ord_a;
};

inline bool special_ok(ResourceResult &r, const Lane &l, size_t i, const char *what) {
  if (!(l.e_nan || l.a_nan || l.e_inf || l.a_inf)) return true;
  if (l.e_nan && l.a_nan) return true;
  if (l.e_inf && l.a_inf && std::signbit(l.e) == std::signbit(l.a)) return true;
  std::ostringstream oss;
  oss << what << "[" << i << "] exp=" << l.e << " act=" << l.a;
  if ((l.e_nan && !l.a_nan) || (l.e_inf && !l.a_inf && !l.a_nan)) {
    r.nan_lost += 1;
    fail(r, "nan-lost", oss.str());
  } else {
    r.new_nan_inf += 1;
    fail(r, "new-nan-inf", oss.str());
  }
  return false;
}

} // namespace detail

// Candidate `cand` against baseline `base` (`len` bytes each) of one resource, by its class.
inline ResourceResult compare_resource(const std::string &label, const ResourceClass &cls_in, const uint8_t *base,
                                       const uint8_t *cand, size_t len, const Tolerance &tol,
                                       const FpProfile &fp = FpProfile{}) {
  ResourceResult r;
  r.label = label;
  ResourceClass cls = tol.mode == VerifyMode::Exact ? ResourceClass{Decoder::Bits, 1, 1, 8, "bits"} : cls_in;
  r.class_name = cls.name;
  r.compared_bytes = len;
  const size_t eb = std::max<uint32_t>(1, cls.element_bytes);
  r.elements = len / eb;

  // Bitwise census first: every class reports its differing elements and bits.
  for (size_t i = 0; i < len; ++i) {
    uint8_t x = base[i] ^ cand[i];
    if (!x) continue;
    r.bit_diffs += uint64_t(__builtin_popcount(x));
  }
  for (size_t e = 0; e < r.elements; ++e) {
    if (std::memcmp(base + e * eb, cand + e * eb, eb) != 0) {
      if (r.first_diff < 0) r.first_diff = int64_t(e);
      r.diff_elements += 1;
    }
  }
  // Bytes past the last whole element are compared bitwise for every class.
  for (size_t i = r.elements * eb; i < len; ++i) {
    if (base[i] != cand[i]) {
      detail::fail(r, "bits", "tail byte " + std::to_string(i) + " differs");
      break;
    }
  }
  if (r.bit_diffs == 0) return r;

  switch (cls.decoder) {
  case Decoder::Bits: {
    if (r.first_diff >= 0) r.worst = r.first_diff;
    detail::fail(r, "bits", "bit-exact mismatch at element " + std::to_string(r.first_diff) + " (" +
                                std::to_string(r.diff_elements) + " elements, " + std::to_string(r.bit_diffs) +
                                " bits)");
    return r;
  }
  case Decoder::None: {
    if (r.status != "FAIL") {
      r.status = "INCONCLUSIVE";
      r.reason = "no-decoder";
      r.detail = label + " differs in a format without a decoder";
    }
    return r;
  }
  case Decoder::F32:
  case Decoder::D32F:
  case Decoder::F16: {
    const bool half = cls.decoder == Decoder::F16;
    const bool depth = cls.decoder == Decoder::D32F;
    const bool relaxed = cls.decoder == Decoder::F32 && fp.relaxed();
    const size_t lane = half ? 2 : 4;
    std::vector<uint32_t> ulps;
    std::vector<double> abss;
    ulps.reserve(r.elements);
    abss.reserve(r.elements);
    uint32_t worst_ulp = 0;
    for (size_t i = 0; i < r.elements; ++i) {
      const uint8_t *pe = base + i * lane, *pa = cand + i * lane;
      if (std::memcmp(pe, pa, lane) == 0) {
        ulps.push_back(0);
        abss.push_back(0.0);
        continue;
      }
      r.channel_mask |= 1u << (i % 4);
      detail::Lane l{};
      if (half) {
        uint16_t e = read_le16(pe), a = read_le16(pa);
        l = {f16_is_nan(e), f16_is_nan(a), f16_is_inf(e), f16_is_inf(a), (e & 0x7c00) == 0, (a & 0x7c00) == 0,
             double(f16_to_f32(e)), double(f16_to_f32(a)), f16_to_ordered_int(e), f16_to_ordered_int(a)};
      } else {
        uint32_t e = read_le32(pe), a = read_le32(pa);
        float fe = detail::bits_f32(e), fa = detail::bits_f32(a);
        l = {std::isnan(fe), std::isnan(fa), std::isinf(fe), std::isinf(fa), (e & 0x7f800000u) == 0,
             (a & 0x7f800000u) == 0, double(fe), double(fa), float_to_ordered_int(e), float_to_ordered_int(a)};
      }
      if (!detail::special_ok(r, l, i, half ? "f16" : "f32")) continue;
      // Denormals: a flushed side (zero) against a subnormal one is equal.
      if (l.e_tiny && l.a_tiny && (l.e == 0.0 || l.a == 0.0)) {
        ulps.push_back(0);
        abss.push_back(0.0);
        continue;
      }
      uint32_t ulp = static_cast<uint32_t>(std::min<int64_t>(std::llabs(l.ord_e - l.ord_a), UINT32_MAX));
      double abs_err = std::fabs(l.e - l.a);
      double rel = l.e != 0.0 ? abs_err / std::fabs(l.e) : 0.0;
      ulps.push_back(ulp);
      abss.push_back(abs_err);
      r.max_abs = std::max(r.max_abs, abs_err);
      if (std::fabs(l.e) > 1e-6) r.max_rel = std::max(r.max_rel, rel);
      if (ulp > worst_ulp) {
        worst_ulp = ulp;
        r.worst = int64_t(i);
      }
      std::ostringstream oss;
      oss << (half ? "f16[" : depth ? "d32f[" : "f32[") << i << "] ULP=" << ulp << " abs=" << abs_err << " (exp=" << l.e
          << " act=" << l.a << ")";
      if (depth) {
        if (ulp > 0) detail::fail(r, "ulp", oss.str());
      } else if (half) {
        if (ulp > tol.f16_ulp) detail::fail(r, "ulp", oss.str());
        else if (abs_err > tol.f16_abs * std::max(1.0, std::fabs(l.e))) detail::fail(r, "abs", oss.str());
      } else if (relaxed) {
        if (abs_err > tol.fast_abs * std::max(1.0, std::fabs(l.e))) detail::fail(r, "abs", oss.str());
        else if (std::fabs(l.e) > 1e-6 && rel > tol.fast_rel) detail::fail(r, "rel", oss.str());
      } else if (ulp > tol.f32_ulp && abs_err > tol.f32_abs) {
        detail::fail(r, "ulp", oss.str());
      }
    }
    r.max_ulp = worst_ulp;
    r.p99_ulp = detail::percentile(ulps, 0.99);
    r.p99_abs = detail::percentile(abss, 0.99);
    if (cls.decoder == Decoder::F32 && !relaxed && r.p99_ulp > tol.f32_p99_ulp)
      detail::fail(r, "p99-ulp", "p99 ULP " + std::to_string(r.p99_ulp) + " > " + std::to_string(tol.f32_p99_ulp));
    return r;
  }
  case Decoder::Unorm:
  case Decoder::Snorm:
  case Decoder::RGB10A2: {
    uint64_t one_code = 0;
    for (size_t i = 0; i < r.elements; ++i) {
      const uint8_t *pe = base + i * eb, *pa = cand + i * eb;
      if (std::memcmp(pe, pa, eb) == 0) continue;
      int32_t ce[4] = {}, ca[4] = {};
      element_codes(cls, pe, ce);
      element_codes(cls, pa, ca);
      uint32_t worst = 0;
      for (uint32_t c = 0; c < 4 && c < std::max<uint32_t>(cls.channels, 1); ++c) {
        uint32_t d = uint32_t(std::abs(ce[c] - ca[c]));
        if (d) r.channel_mask |= 1u << c;
        worst = std::max(worst, d);
      }
      if (worst > r.max_code_diff) {
        r.max_code_diff = worst;
        r.worst = int64_t(i);
      }
      if (worst == 1) one_code += 1;
      if (worst > tol.code_diff)
        detail::fail(r, "code", "element " + std::to_string(i) + " off by " + std::to_string(worst) + " codes");
    }
    if (r.elements > 0 && double(one_code) > tol.code_one_share * double(r.elements))
      detail::fail(r, "code-share",
                   std::to_string(one_code) + " of " + std::to_string(r.elements) + " elements off by one code");
    return r;
  }
  case Decoder::RG11B10F:
  case Decoder::RGB9E5: {
    for (size_t i = 0; i < r.elements; ++i) {
      uint32_t e = read_le32(base + i * 4), a = read_le32(cand + i * 4);
      if (e == a) continue;
      float fe[3], fa[3];
      if (cls.decoder == Decoder::RG11B10F) {
        decode_rg11b10f(e, fe);
        decode_rg11b10f(a, fa);
      } else {
        decode_rgb9e5(e, fe);
        decode_rgb9e5(a, fa);
      }
      for (int c = 0; c < 3; ++c) {
        if (detail::f32_bits(fe[c]) == detail::f32_bits(fa[c])) continue;
        r.channel_mask |= 1u << c;
        detail::Lane l{std::isnan(fe[c]), std::isnan(fa[c]), std::isinf(fe[c]), std::isinf(fa[c]), false, false,
                       double(fe[c]), double(fa[c]), 0, 0};
        if (!detail::special_ok(r, l, i, cls.name)) continue;
        double abs_err = std::fabs(l.e - l.a);
        double rel = abs_err / std::max(std::fabs(l.e), std::ldexp(1.0, -14));
        r.max_abs = std::max(r.max_abs, abs_err);
        if (rel > r.max_rel) {
          r.max_rel = rel;
          r.worst = int64_t(i);
        }
        if (rel > tol.packed_float_rel) {
          std::ostringstream oss;
          oss << cls.name << "[" << i << "." << c << "] rel=" << rel << " (exp=" << l.e << " act=" << l.a << ")";
          detail::fail(r, "rel", oss.str());
        }
      }
    }
    return r;
  }
  }
  return r;
}

// ============================================================================
// A/A: the baseline twice (spec §1 append/atomic row, §2.2)
// ============================================================================

enum class AaOutcome {
  Deterministic, // both baseline runs are the same bytes
  OrderOnly,     // the same multiset of elements in another order (append / atomic outputs)
  Unstable,      // the baseline disagrees with itself in values: nothing to judge against
};

namespace detail {

// Element indices of `p` (`n` elements of `eb` bytes) in byte order of the elements.
inline std::vector<size_t> sorted_elements(const uint8_t *p, size_t n, size_t eb) {
  std::vector<size_t> idx(n);
  for (size_t i = 0; i < n; ++i) idx[i] = i;
  std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return std::memcmp(p + a * eb, p + b * eb, eb) < 0; });
  return idx;
}

// Elements of `a` not matched by an equal element of `b` (multiset difference size).
inline uint64_t multiset_misses(const uint8_t *a, const uint8_t *b, size_t len, size_t eb) {
  size_t n = len / eb;
  auto ia = sorted_elements(a, n, eb), ib = sorted_elements(b, n, eb);
  uint64_t misses = 0;
  size_t i = 0, j = 0;
  while (i < n && j < n) {
    int c = std::memcmp(a + ia[i] * eb, b + ib[j] * eb, eb);
    if (c == 0) {
      ++i;
      ++j;
    } else if (c < 0) {
      ++misses;
      ++i;
    } else {
      ++j;
    }
  }
  return misses + (n - i);
}

} // namespace detail

// How the baseline's second run `b` compares with its first `a`, by `cls`'s elements.
inline AaOutcome compare_aa(const ResourceClass &cls, const uint8_t *a, const uint8_t *b, size_t len) {
  if (std::memcmp(a, b, len) == 0) return AaOutcome::Deterministic;
  size_t eb = std::max<uint32_t>(1, cls.element_bytes);
  if (len % eb != 0) return AaOutcome::Unstable;
  return detail::multiset_misses(a, b, len, eb) == 0 ? AaOutcome::OrderOnly : AaOutcome::Unstable;
}

// Candidate against baseline for an output whose baseline differs from itself by order only:
// the multiset of elements must match bitwise (a separate counter stays a bitwise output).
inline ResourceResult compare_multiset(const std::string &label, const ResourceClass &cls, const uint8_t *base,
                                       const uint8_t *cand, size_t len) {
  ResourceResult r;
  r.label = label;
  r.class_name = cls.name;
  r.compared_bytes = len;
  r.nondeterministic = true;
  r.multiset = true;
  size_t eb = std::max<uint32_t>(1, cls.element_bytes);
  r.elements = len / eb;
  for (size_t i = 0; i < len; ++i) r.bit_diffs += uint64_t(__builtin_popcount(unsigned(base[i] ^ cand[i])));
  if (len % eb != 0) {
    detail::fail(r, "multiset", "length is not whole elements");
    return r;
  }
  r.diff_elements = detail::multiset_misses(base, cand, len, eb);
  if (r.diff_elements != 0)
    detail::fail(r, "multiset",
                 std::to_string(r.diff_elements) + " of " + std::to_string(r.elements) +
                     " baseline elements have no equal candidate element");
  return r;
}

// The result of an output the baseline does not reproduce in value (A/A unstable).
inline ResourceResult aa_unstable(const std::string &label, const ResourceClass &cls, size_t len) {
  ResourceResult r;
  r.label = label;
  r.class_name = cls.name;
  r.compared_bytes = len;
  r.nondeterministic = true;
  r.status = "INCONCLUSIVE";
  r.reason = "aa-unstable";
  r.detail = label + ": the baseline disagrees with itself in values (A/A)";
  return r;
}

// Candidate against baseline by the A/A outcome: by class, as a multiset, or inconclusive.
inline ResourceResult judge_output(const std::string &label, const ResourceClass &cls, AaOutcome aa,
                                   const uint8_t *base, const uint8_t *cand, size_t len, const Tolerance &tol,
                                   const FpProfile &fp) {
  switch (aa) {
  case AaOutcome::Deterministic: return compare_resource(label, cls, base, cand, len, tol, fp);
  case AaOutcome::OrderOnly: return compare_multiset(label, cls, base, cand, len);
  case AaOutcome::Unstable: return aa_unstable(label, cls, len);
  }
  return aa_unstable(label, cls, len);
}

// ============================================================================
// Typed buffer views with an element skip (B2)
// ============================================================================

// How the replay lays out a typed buffer view. The runtime makes the view at the offset rounded
// down to the format's linear alignment, `skip` elements before the first one, and keeps `skip`
// in `meta_hi & 0xff` (`typed_view` in `view_and_sampler_caches.rs`); Direct MSL reads element
// `index + skip`, and the descriptor's `gpu_va` is the first element. A version 2 capture keeps
// those `skip` elements in front of the data (`typed_prefix_bytes`), so the replay rebuilds the
// same view: buffer start = view start, `meta_hi` whole, `gpu_va` past the prefix.
struct TypedViewPlan {
  uint64_t buffer_bytes = 0;  // bytes the file, the golden and the view cover
  uint64_t view_elements = 0; // texture-buffer view width
  uint64_t entry_offset = 0;  // descriptor gpu_va = buffer start + this
  uint32_t meta_hi = 0;       // descriptor meta_hi to write
  bool inconclusive = false;  // a skip without its captured elements: typed-skip
};

inline TypedViewPlan plan_typed_view(uint32_t meta_hi, bool has_prefix_field, uint64_t prefix_bytes,
                                     uint64_t size_bytes, uint32_t element_bytes) {
  const uint64_t eb = std::max<uint32_t>(1, element_bytes);
  const uint64_t skip = meta_hi & 0xffu;
  if (skip == 0) return {size_bytes, size_bytes / eb, 0, meta_hi, false};
  if (has_prefix_field && prefix_bytes == skip * eb)
    return {prefix_bytes + size_bytes, (prefix_bytes + size_bytes) / eb, prefix_bytes, meta_hi, false};
  // Not captured (a version 1 bundle, or the source buffer did not reach back): the view starts
  // at the first element with no skip. Direct MSL reads the same elements, but a shader that
  // ignores the skip reads other bytes than at runtime, so the output is not judged.
  return {size_bytes, size_bytes / eb, 0, meta_hi & ~0xffu, true};
}

// ============================================================================
// The manifest's MSC / Direct MSL pair (manifest version 2, `metal_shader_capture.rs`)
// ============================================================================

// A minimal JSON reader for the manifest: objects, arrays, strings, numbers, true/false/null.
struct Json {
  enum class Kind { Null, Bool, Num, Str, Arr, Obj } kind = Kind::Null;
  bool b = false;
  double num = 0.0;
  std::string str; // a string's value, or a number's text
  std::vector<Json> arr;
  std::vector<std::pair<std::string, Json>> obj;

  const Json *get(const std::string &key) const {
    for (const auto &kv : obj)
      if (kv.first == key) return &kv.second;
    return nullptr;
  }
  bool is_null() const { return kind == Kind::Null; }
};

namespace detail {

struct JsonReader {
  explicit JsonReader(const std::string &text) : s(text) {}
  const std::string &s;
  size_t at = 0;

  void ws() {
    while (at < s.size() && (s[at] == ' ' || s[at] == '\n' || s[at] == '\r' || s[at] == '\t')) ++at;
  }
  bool lit(const char *w) {
    size_t n = std::strlen(w);
    if (s.compare(at, n, w) != 0) return false;
    at += n;
    return true;
  }
  bool string(std::string &out) {
    if (at >= s.size() || s[at] != '"') return false;
    ++at;
    while (at < s.size() && s[at] != '"') {
      char c = s[at++];
      if (c != '\\') {
        out.push_back(c);
        continue;
      }
      if (at >= s.size()) return false;
      char e = s[at++];
      switch (e) {
      case 'n': out.push_back('\n'); break;
      case 't': out.push_back('\t'); break;
      case 'r': out.push_back('\r'); break;
      case 'b': out.push_back('\b'); break;
      case 'f': out.push_back('\f'); break;
      case 'u': {
        if (at + 4 > s.size()) return false;
        unsigned cp = unsigned(std::strtoul(s.substr(at, 4).c_str(), nullptr, 16));
        at += 4;
        if (cp < 0x80) {
          out.push_back(char(cp));
        } else if (cp < 0x800) {
          out.push_back(char(0xc0 | (cp >> 6)));
          out.push_back(char(0x80 | (cp & 0x3f)));
        } else {
          out.push_back(char(0xe0 | (cp >> 12)));
          out.push_back(char(0x80 | ((cp >> 6) & 0x3f)));
          out.push_back(char(0x80 | (cp & 0x3f)));
        }
        break;
      }
      default: out.push_back(e);
      }
    }
    if (at >= s.size()) return false;
    ++at;
    return true;
  }
  bool value(Json &v, int depth) {
    if (depth > 64) return false;
    ws();
    if (at >= s.size()) return false;
    char c = s[at];
    if (c == '{') {
      v.kind = Json::Kind::Obj;
      ++at;
      ws();
      if (at < s.size() && s[at] == '}') return ++at, true;
      for (;;) {
        ws();
        std::string key;
        if (!string(key)) return false;
        ws();
        if (at >= s.size() || s[at++] != ':') return false;
        Json item;
        if (!value(item, depth + 1)) return false;
        v.obj.emplace_back(std::move(key), std::move(item));
        ws();
        if (at < s.size() && s[at] == ',') { ++at; continue; }
        if (at < s.size() && s[at] == '}') return ++at, true;
        return false;
      }
    }
    if (c == '[') {
      v.kind = Json::Kind::Arr;
      ++at;
      ws();
      if (at < s.size() && s[at] == ']') return ++at, true;
      for (;;) {
        Json item;
        if (!value(item, depth + 1)) return false;
        v.arr.push_back(std::move(item));
        ws();
        if (at < s.size() && s[at] == ',') { ++at; continue; }
        if (at < s.size() && s[at] == ']') return ++at, true;
        return false;
      }
    }
    if (c == '"') {
      v.kind = Json::Kind::Str;
      return string(v.str);
    }
    if (lit("true")) return v.kind = Json::Kind::Bool, v.b = true, true;
    if (lit("false")) return v.kind = Json::Kind::Bool, v.b = false, true;
    if (lit("null")) return v.kind = Json::Kind::Null, true;
    size_t start = at;
    while (at < s.size() && (std::isdigit(static_cast<unsigned char>(s[at])) || s[at] == '-' || s[at] == '+' ||
                             s[at] == '.' || s[at] == 'e' || s[at] == 'E'))
      ++at;
    if (at == start) return false;
    v.kind = Json::Kind::Num;
    v.str = s.substr(start, at - start);
    v.num = std::strtod(v.str.c_str(), nullptr);
    return true;
  }
};

} // namespace detail

inline bool parse_json(const std::string &text, Json &out, std::string &err) {
  detail::JsonReader r(text);
  if (!r.value(out, 0)) {
    err = "invalid JSON near byte " + std::to_string(r.at);
    return false;
  }
  r.ws();
  if (r.at != text.size()) {
    err = "trailing bytes after JSON at " + std::to_string(r.at);
    return false;
  }
  return true;
}

// `MTLCompileOptions` a source side compiles under. `"default"` leaves a field at Metal's
// default, as the runtime does.
struct CompilePlan {
  bool present = false;
  bool language_known = false;
  uint32_t language_major = 0, language_minor = 0;
  std::string fast_math_enabled = "default";
  std::string math_mode = "default";
  std::vector<std::pair<std::string, std::string>> preprocessor_macros;

  // `MTLLanguageVersion` value of the language version: (major << 16) | minor (3.2 = 196610).
  uint64_t metal_language_version() const { return (uint64_t(language_major) << 16) | language_minor; }
};

// Compute pipeline descriptor fields of one side.
struct PsoParams {
  uint32_t max_total_threads = 0; // maxTotalThreadsPerThreadgroup, 0: Metal's default
  bool tg_multiple_of_execution_width = false;
  uint32_t immutable_buffers_mask = 0;
  uint32_t threadgroup[3] = {1, 1, 1};

  bool operator==(const PsoParams &o) const {
    return max_total_threads == o.max_total_threads &&
           tg_multiple_of_execution_width == o.tg_multiple_of_execution_width &&
           immutable_buffers_mask == o.immutable_buffers_mask && threadgroup[0] == o.threadgroup[0] &&
           threadgroup[1] == o.threadgroup[1] && threadgroup[2] == o.threadgroup[2];
  }
  bool operator!=(const PsoParams &o) const { return !(*this == o); }
};

struct PairSidePlan {
  std::string kind; // msc | air | source
  std::string file;
  std::string entry;
  PsoParams pso;
  std::string math_mode; // candidate: safe | fast
  bool transcendental = false;
  CompilePlan compile;
};

struct PairPlan {
  bool present = false; // the manifest has a `pair` object
  std::string executed = "baseline";
  PairSidePlan baseline;
  bool has_candidate = false;
  PairSidePlan candidate;
  std::string no_pair_reason;
  std::vector<std::string> function_constants;
};

namespace detail {

inline bool side_plan(const Json &j, PairSidePlan &out, std::string &err) {
  auto str = [&](const char *k, std::string &dst) {
    const Json *v = j.get(k);
    if (!v || v->kind != Json::Kind::Str) return err = std::string("pair side lacks ") + k, false;
    dst = v->str;
    return true;
  };
  if (!str("kind", out.kind) || !str("file", out.file) || !str("entry", out.entry)) return false;
  const Json *pso = j.get("pso");
  if (!pso || pso->kind != Json::Kind::Obj) return err = "pair side lacks pso", false;
  auto u32 = [](const Json *v) { return v && v->kind == Json::Kind::Num ? uint32_t(v->num) : 0u; };
  out.pso.max_total_threads = u32(pso->get("max_total_threads_per_threadgroup"));
  const Json *mult = pso->get("threadgroup_size_is_multiple_of_execution_width");
  out.pso.tg_multiple_of_execution_width = mult && mult->kind == Json::Kind::Bool && mult->b;
  out.pso.immutable_buffers_mask = u32(pso->get("immutable_buffers_mask"));
  const Json *tg = pso->get("threadgroup");
  if (tg && tg->kind == Json::Kind::Arr && tg->arr.size() == 3)
    for (int i = 0; i < 3; ++i) out.pso.threadgroup[i] = std::max(1u, u32(&tg->arr[i]));
  if (const Json *m = j.get("math_mode"); m && m->kind == Json::Kind::Str) out.math_mode = m->str;
  if (const Json *t = j.get("transcendental"); t && t->kind == Json::Kind::Bool) out.transcendental = t->b;
  const Json *co = j.get("compile_options");
  if (co && co->kind == Json::Kind::Obj) {
    out.compile.present = true;
    const Json *lv = co->get("language_version");
    if (lv && lv->kind == Json::Kind::Str) {
      unsigned major = 0, minor = 0;
      char dot = 0;
      std::istringstream in(lv->str);
      if (in >> major >> dot >> minor && dot == '.' && in.peek() == EOF && major > 0) {
        out.compile.language_known = true;
        out.compile.language_major = major;
        out.compile.language_minor = minor;
      }
    }
    if (const Json *v = co->get("fast_math_enabled"); v && v->kind == Json::Kind::Str) out.compile.fast_math_enabled = v->str;
    if (const Json *v = co->get("math_mode"); v && v->kind == Json::Kind::Str) out.compile.math_mode = v->str;
    if (const Json *m = co->get("preprocessor_macros"); m && m->kind == Json::Kind::Obj)
      for (const auto &kv : m->obj) out.compile.preprocessor_macros.emplace_back(kv.first, kv.second.str);
  }
  return true;
}

} // namespace detail

// The `pair` object of a manifest's text. A manifest without one (version 1) gives
// `present == false`; a malformed pair is an error.
inline bool parse_pair(const std::string &manifest_json, PairPlan &out, std::string &err) {
  Json root;
  if (!parse_json(manifest_json, root, err)) return false;
  const Json *pair = root.get("pair");
  if (!pair || pair->is_null()) return true;
  if (pair->kind != Json::Kind::Obj) return err = "pair is not an object", false;
  out.present = true;
  if (const Json *e = pair->get("executed"); e && e->kind == Json::Kind::Str) out.executed = e->str;
  const Json *base = pair->get("baseline");
  if (!base || !detail::side_plan(*base, out.baseline, err)) return err.empty() ? (err = "pair lacks baseline", false) : false;
  const Json *cand = pair->get("candidate");
  if (cand && !cand->is_null()) {
    if (!detail::side_plan(*cand, out.candidate, err)) return false;
    out.has_candidate = true;
  }
  if (const Json *r = pair->get("no_pair_reason"); r && r->kind == Json::Kind::Str) out.no_pair_reason = r->str;
  if (const Json *fc = pair->get("function_constants"); fc && fc->kind == Json::Kind::Arr)
    for (const auto &c : fc->arr) out.function_constants.push_back(c.str);
  return true;
}

// Which shaders a bundle replays. Without --baseline/--candidate/--msl both come from the
// manifest's pair: MSC's metallib as the baseline, the Direct MSL candidate as the runtime
// loaded it. Either flag replaces its side (the by-hash directories of manual runs).
struct ShaderChoice {
  std::string no_pair_reason;  // nonempty: INCONCLUSIVE no-pair, nothing to replay
  bool base_from_pair = false, cand_from_pair = false;
  PairSidePlan base, cand;     // the pair's sides when taken from it
  PsoParams pso;               // the same descriptor fields for both sides
  bool pso_sides_differ = false; // the runtime made the two sides' pipelines differently
  FpProfile fp;
};

inline ShaderChoice choose_shaders(const PairPlan &pair, bool explicit_baseline, bool explicit_candidate) {
  ShaderChoice c;
  const bool want_base = !explicit_baseline, want_cand = !explicit_candidate;
  if (want_base || want_cand) {
    if (!pair.present) {
      c.no_pair_reason = "no-pair-in-manifest";
      return c;
    }
    if (want_cand && !pair.has_candidate) {
      c.no_pair_reason = pair.no_pair_reason.empty() ? "no-candidate" : pair.no_pair_reason;
      return c;
    }
    if (!pair.function_constants.empty()) {
      c.no_pair_reason = "function-constants-unsupported";
      return c;
    }
    if (want_cand && pair.candidate.kind == "source" && !(pair.candidate.compile.present && pair.candidate.compile.language_known)) {
      c.no_pair_reason = "compile-options-unknown";
      return c;
    }
  }
  if (pair.present) {
    c.base = pair.baseline;
    c.base_from_pair = want_base;
    if (pair.has_candidate) {
      c.cand = pair.candidate;
      c.cand_from_pair = want_cand;
      c.fp.fast_math = pair.candidate.math_mode == "fast";
      c.fp.transcendental = pair.candidate.transcendental;
      c.pso_sides_differ = pair.baseline.pso != pair.candidate.pso;
    }
    // One descriptor for both sides, so a difference comes from the shaders: the baseline's
    // (MSC's pipeline as the game made it).
    c.pso = pair.baseline.pso;
  }
  return c;
}

// ============================================================================
// Bundle verdict (spec §2.5): PASS, FAIL or INCONCLUSIVE, never an empty PASS
// ============================================================================

// What one bundle's replay found, beside its resources' results.
struct BundleFacts {
  std::string no_pair_reason;        // nonempty: no baseline/candidate pair to compare
  std::string baseline_error;        // the baseline failed to build or its command buffer failed
  std::string candidate_error;       // the same for the candidate (with a working baseline: FAIL)
  uint64_t uav_outputs = 0;          // writable outputs the bundle declares
  std::vector<std::string> missing_golden; // outputs whose golden is not named, or named but absent
  std::vector<std::string> golden_mismatch; // outputs the executed side's replay does not reproduce
  std::vector<std::string> typed_skip;     // typed views with a skip the replay cannot rebuild
  bool allow_incomplete = false;     // an incomplete bundle replayed under --allow-incomplete
  std::vector<ResourceResult> resources;   // candidate against baseline, one per output
};

struct Verdict {
  std::string verdict = "PASS"; // PASS | FAIL | INCONCLUSIVE
  std::string status = "PASS";  // first reason as a status: FAIL, NO_PAIR, BASELINE_ERROR,
                                // NO_OUTPUTS_COMPARED, NO_GOLDEN, BASELINE_GOLDEN_MISMATCH, INCONCLUSIVE
  std::vector<std::string> reasons;
  std::string detail;
  uint64_t compared_bytes = 0;
};

inline Verdict bundle_verdict(const BundleFacts &f) {
  Verdict v;
  for (const auto &r : f.resources) v.compared_bytes += r.compared_bytes;
  auto inconclusive = [&v](const char *status, const std::string &reason, const std::string &detail) {
    if (v.verdict == "PASS") {
      v.verdict = "INCONCLUSIVE";
      v.status = status;
      v.detail = detail;
    }
    v.reasons.push_back(reason);
  };
  if (!f.no_pair_reason.empty()) {
    inconclusive("NO_PAIR", "no-pair:" + f.no_pair_reason, "no MSC / Direct MSL pair: " + f.no_pair_reason);
    return v;
  }
  if (!f.baseline_error.empty()) {
    inconclusive("BASELINE_ERROR", "baseline-error", f.baseline_error);
    return v;
  }
  // FAIL: a working baseline and a candidate that fails to run or differs past §1.
  if (!f.candidate_error.empty()) {
    v.verdict = v.status = "FAIL";
    v.reasons.push_back("candidate-error");
    v.detail = f.candidate_error;
  }
  for (const auto &r : f.resources) {
    if (!r.failed()) continue;
    if (v.verdict != "FAIL") {
      v.verdict = v.status = "FAIL";
      v.detail = r.detail;
    }
    v.reasons.push_back(r.label + ":" + r.reason);
  }
  if (v.verdict == "FAIL") return v;
  if (f.uav_outputs == 0 || f.resources.empty() || v.compared_bytes == 0)
    inconclusive("NO_OUTPUTS_COMPARED", "no-outputs-compared",
                 "no output compared (outputs=" + std::to_string(f.uav_outputs) + ", compared_bytes=" +
                     std::to_string(v.compared_bytes) + ")");
  for (const auto &label : f.missing_golden) inconclusive("NO_GOLDEN", "no-golden:" + label, label + " has no golden");
  for (const auto &label : f.golden_mismatch)
    inconclusive("BASELINE_GOLDEN_MISMATCH", "golden-mismatch:" + label,
                 label + ": the replay does not reproduce the captured golden");
  for (const auto &label : f.typed_skip)
    inconclusive("INCONCLUSIVE", "typed-skip:" + label, label + ": typed view with a skip, no prefix captured");
  for (const auto &r : f.resources)
    if (r.inconclusive()) inconclusive("INCONCLUSIVE", r.label + ":" + r.reason, r.detail);
  if (f.allow_incomplete) inconclusive("INCONCLUSIVE", "allow-incomplete", "incomplete bundle replayed on request");
  return v;
}

// Folds one resource's result into a bundle's aggregate.
inline void fold(VerifyStats &agg, const ResourceResult &r) {
  agg.compared_resources += 1;
  agg.compared_bytes += r.compared_bytes;
  agg.bit_diffs += r.bit_diffs;
  agg.byte_diffs += r.diff_elements;
  agg.new_nan_inf += r.new_nan_inf + r.nan_lost;
  agg.max_ulp = std::max(agg.max_ulp, r.max_ulp);
  agg.max_abs_err = std::max(agg.max_abs_err, r.max_abs);
  agg.p99_abs_err = std::max(agg.p99_abs_err, r.p99_abs);
  if (r.failed()) {
    agg.pass = false;
    if (agg.failure_detail.empty()) agg.failure_detail = r.detail;
  } else if (r.inconclusive()) {
    agg.inconclusive.push_back(r.label + ": " + r.reason);
  }
}

} // namespace replay
