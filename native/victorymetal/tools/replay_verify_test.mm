// Host tests of replay_verify.h (#5906 V5). Plain C++17, no Objective-C: build and run with
// build_replay_verify_test.sh on Linux or macOS. Every input is synthetic, made here.
#include "replay_verify.h"

#include <cstdio>
#include <functional>
#include <map>

using namespace replay;

namespace {

int g_failures = 0;
int g_checks = 0;
std::string g_test;

#define CHECK(cond)                                                                    \
  do {                                                                                 \
    ++g_checks;                                                                        \
    if (!(cond)) {                                                                     \
      ++g_failures;                                                                    \
      std::fprintf(stderr, "FAIL %s: %s:%d: %s\n", g_test.c_str(), __FILE__, __LINE__, #cond); \
    }                                                                                  \
  } while (0)

std::vector<std::pair<std::string, std::function<void()>>> &registry() {
  static std::vector<std::pair<std::string, std::function<void()>>> tests;
  return tests;
}

struct Register {
  Register(const char *name, std::function<void()> fn) { registry().emplace_back(name, std::move(fn)); }
};

#define TEST(name)                                  \
  void name();                                      \
  const Register name##_reg(#name, name);           \
  void name()

std::vector<uint8_t> f32s(const std::vector<uint32_t> &bits) {
  std::vector<uint8_t> out(bits.size() * 4);
  for (size_t i = 0; i < bits.size(); ++i) std::memcpy(out.data() + i * 4, &bits[i], 4);
  return out;
}

std::vector<uint8_t> f16s(const std::vector<uint16_t> &bits) {
  std::vector<uint8_t> out(bits.size() * 2);
  for (size_t i = 0; i < bits.size(); ++i) std::memcpy(out.data() + i * 2, &bits[i], 2);
  return out;
}

std::vector<uint8_t> u32s(const std::vector<uint32_t> &v) { return f32s(v); }

uint32_t fbits(float f) {
  uint32_t b;
  std::memcpy(&b, &f, 4);
  return b;
}

ResourceResult cmp(const ResourceClass &cls, const std::vector<uint8_t> &base, const std::vector<uint8_t> &cand,
                   FpProfile fp = {}, Tolerance tol = {}) {
  return compare_resource("res", cls, base.data(), cand.data(), base.size(), tol, fp);
}

// ---------------------------------------------------------------------------
// Engine cases kept from W12-314 (its --selftest): identical, bit flip, NaN, f16.
// ---------------------------------------------------------------------------

TEST(f16_decode_matches_ldexp_for_all_65536_patterns) {
  for (uint32_t b = 0; b < 65536; ++b) {
    uint16_t h = static_cast<uint16_t>(b);
    float got = f16_to_f32(h);
    uint32_t e = (h >> 10) & 0x1f, m = h & 0x3ff;
    double sign = (h & 0x8000) ? -1.0 : 1.0;
    if (e == 31) {
      CHECK(m == 0 ? std::isinf(got) && std::signbit(got) == (sign < 0) : std::isnan(got));
      continue;
    }
    double want = e == 0 ? sign * std::ldexp(double(m), -24) : sign * std::ldexp(double(m | 0x400), int(e) - 25);
    CHECK(double(got) == want && std::signbit(got) == (sign < 0));
  }
}

TEST(identical_outputs_pass_and_one_flipped_int_bit_fails) {
  std::vector<uint8_t> a(64, 0x5a), b = a;
  auto same = cmp(class_of_buffer("u32", false, 0), a, b);
  CHECK(same.status == "PASS" && same.compared_bytes == 64 && same.bit_diffs == 0);
  b[17] ^= 0x10;
  auto flip = cmp(class_of_buffer("u32", false, 0), a, b);
  CHECK(flip.failed() && flip.reason == "bits" && flip.bit_diffs == 1 && flip.diff_elements == 1 && flip.first_diff == 4);
}

TEST(f32_new_nan_fails_and_f16_signed_zeros_are_equal) {
  auto nan = cmp(class_of_buffer("f32", false, 0), f32s({0x3f800000u, 0x40000000u}), f32s({0x7fc00000u, 0x40000000u}));
  CHECK(nan.failed() && nan.reason == "new-nan-inf" && nan.new_nan_inf == 1);
  auto zeros = cmp(class_of_format(25), f16s({0x0000, 0x3c00}), f16s({0x8000, 0x3c01}));
  CHECK(zeros.status == "PASS" && zeros.max_ulp == 1);
}

// ---------------------------------------------------------------------------
// B3: classes by format, packed decoders, per-resource thresholds (spec §1).
// ---------------------------------------------------------------------------

TEST(b3_class_follows_the_format_not_the_hint) {
  CHECK(class_of_texture(70).decoder == Decoder::Unorm && class_of_texture(70).channels == 4);
  CHECK(class_of_texture(80).decoder == Decoder::Unorm);                 // BGRA8Unorm
  CHECK(class_of_texture(72).decoder == Decoder::Snorm);
  CHECK(class_of_texture(90).decoder == Decoder::RGB10A2);
  CHECK(class_of_texture(92).decoder == Decoder::RG11B10F);
  CHECK(class_of_texture(93).decoder == Decoder::RGB9E5);
  CHECK(class_of_texture(115).decoder == Decoder::F16 && class_of_texture(115).element_bytes == 2);
  CHECK(class_of_texture(252).decoder == Decoder::D32F);
  CHECK(class_of_texture(53).decoder == Decoder::Bits);                  // R32Uint
  CHECK(class_of_texture(130).decoder == Decoder::None);                 // BC1: no decoder
  // A typed buffer reads by its format even when the capture hinted f32.
  CHECK(class_of_buffer("f32", true, 92).decoder == Decoder::RG11B10F);
  CHECK(class_of_buffer("f32", false, 0).decoder == Decoder::F32);
  CHECK(class_of_buffer("u32", false, 0).decoder == Decoder::Bits);
}

TEST(b3_unorm8_one_code_on_few_elements_passes_more_fails) {
  ResourceClass rgba8 = class_of_format(70);
  std::vector<uint8_t> base(4000), cand;
  for (size_t i = 0; i < base.size(); ++i) base[i] = uint8_t(i * 7);
  cand = base;
  cand[3] = uint8_t(base[3] + 1); // pixel 0 alpha, one code
  auto one = cmp(rgba8, base, cand);
  CHECK(one.status == "PASS" && one.max_code_diff == 1 && one.channel_mask == 0x8 && one.diff_elements == 1);
  cand[4 * 500 + 1] = uint8_t(base[4 * 500 + 1] - 1); // a second pixel: 2 of 1000 > 0.1 %
  auto two = cmp(rgba8, base, cand);
  CHECK(two.failed() && two.reason == "code-share");
  cand = base;
  cand[6] = uint8_t(base[6] + 2); // pixel 1 blue, two codes
  auto far = cmp(rgba8, base, cand);
  CHECK(far.failed() && far.reason == "code" && far.max_code_diff == 2 && far.worst == 1 && far.channel_mask == 0x4);
  // BGRA8 is the same codes in another order.
  CHECK(cmp(class_of_format(80), base, cand).reason == "code");
}

TEST(b3_snorm_lowest_codes_are_equal) {
  ResourceClass snorm = class_of_format(72);
  // -128 (0x80) and -127 (0x81) are both -1.0.
  auto ends = cmp(snorm, {0x80, 0x00, 0x7f, 0x10}, {0x81, 0x00, 0x7f, 0x10});
  CHECK(ends.status == "PASS" && ends.max_code_diff == 0);
  auto two = cmp(snorm, {0x80, 0x00, 0x7f, 0x10}, {0x80, 0x00, 0x7d, 0x10});
  CHECK(two.failed() && two.reason == "code" && two.max_code_diff == 2);
  int32_t codes[4];
  const uint8_t s16[4] = {0x00, 0x80, 0xff, 0x7f}; // RG16Snorm: -32768, 32767
  element_codes(class_of_format(62), s16, codes);
  CHECK(codes[0] == -32767 && codes[1] == 32767);
}

TEST(b3_rgb10a2_decodes_by_hand_vectors) {
  // r=1023 g=0 b=512 a=3: 0x3ff | 512<<20 | 3<<30.
  const uint32_t v = 0xE00003FFu;
  int32_t c[4];
  uint8_t bytes[4];
  std::memcpy(bytes, &v, 4);
  element_codes(class_of_format(90), bytes, c);
  CHECK(c[0] == 1023 && c[1] == 0 && c[2] == 512 && c[3] == 3);
  auto two = cmp(class_of_format(90), u32s({v}), u32s({0xE02003FFu})); // b = 514
  CHECK(two.failed() && two.reason == "code" && two.max_code_diff == 2 && two.channel_mask == 0x4);
  std::vector<uint32_t> many(2000, v), moved = many;
  moved[1234] = 0xE01003FFu; // b = 513: one code on 1 of 2000
  auto one = cmp(class_of_format(90), u32s(many), u32s(moved));
  CHECK(one.status == "PASS" && one.max_code_diff == 1);
}

TEST(b3_rg11b10f_decodes_and_uses_rel_two_to_minus_six) {
  float f[3];
  decode_rg11b10f(0x702003C0u, f); // r=1.0 (exp 15), g=2.0 (exp 16), b=0.5 (exp 14)
  CHECK(f[0] == 1.0f && f[1] == 2.0f && f[2] == 0.5f);
  decode_rg11b10f(0x000007C0u | 0x000007C1u << 11, f); // r=+inf, g=NaN
  CHECK(std::isinf(f[0]) && std::isnan(f[1]));
  decode_rg11b10f(0x00000001u, f); // r subnormal: 1/64 * 2^-14
  CHECK(f[0] == std::ldexp(1.0f, -20));
  ResourceClass cls = class_of_format(92);
  auto one = cmp(cls, u32s({0x3C0u}), u32s({0x3C1u})); // 1 + 2^-6: rel = 2^-6, not above
  CHECK(one.status == "PASS" && one.max_rel == 1.0 / 64);
  auto two = cmp(cls, u32s({0x3C0u}), u32s({0x3C2u}));
  CHECK(two.failed() && two.reason == "rel");
  auto nan = cmp(cls, u32s({0x3C0u}), u32s({0x7C1u}));
  CHECK(nan.failed() && nan.reason == "new-nan-inf");
  auto lost = cmp(cls, u32s({0x7C1u}), u32s({0x3C0u}));
  CHECK(lost.failed() && lost.reason == "nan-lost");
}

TEST(b3_rgb9e5_decodes_with_a_shared_exponent) {
  float f[3];
  decode_rgb9e5(0x80010100u, f); // r=256, g=128, b=0 at exponent 16: 1.0, 0.5, 0
  CHECK(f[0] == 1.0f && f[1] == 0.5f && f[2] == 0.0f);
  ResourceClass cls = class_of_format(93);
  CHECK(cmp(cls, u32s({0x80010100u}), u32s({0x80010101u})).status == "PASS"); // rel 1/256
  auto far = cmp(cls, u32s({0x80010100u}), u32s({0x80010105u}));              // rel 5/256
  CHECK(far.failed() && far.reason == "rel");
}

TEST(b3_f32_thresholds_are_per_element_and_p99) {
  ResourceClass f32 = class_of_format(55);
  std::vector<uint32_t> ones(1000, 0x3f800000u), c = ones;
  c[10] = 0x3f800005u; // +5 ULP at 1.0: abs 6e-7 < 1e-6, near-zero rule; p99 is 0
  auto near = cmp(f32, u32s(ones), u32s(c));
  CHECK(near.status == "PASS" && near.max_ulp == 5 && near.worst == 10);
  std::vector<uint32_t> big(1000, 0x447a0000u), cb = big; // 1000.0
  cb[3] = 0x447a0005u; // +5 ULP: abs 3e-4
  auto far = cmp(f32, u32s(big), u32s(cb));
  CHECK(far.failed() && far.reason == "ulp");
  c = ones;
  for (int i = 0; i < 20; ++i) c[i] = 0x3f800003u; // 2 % of lanes at 3 ULP: p99 = 3
  auto p99 = cmp(f32, u32s(ones), u32s(c));
  CHECK(p99.failed() && p99.reason == "p99-ulp" && p99.p99_ulp == 3);
  // The --selftest drift: +5 ULP on 3.4375 (1.2e-6) in one of 256 lanes fails per element.
  std::vector<uint32_t> st(256, fbits(3.4375f)), sd = st;
  sd[9] += 5;
  auto drift = cmp(f32, u32s(st), u32s(sd));
  CHECK(drift.failed() && drift.reason == "ulp" && drift.max_ulp == 5 && drift.p99_ulp == 0);
  Tolerance loose;
  loose.f32_p99_ulp = 3;
  CHECK(cmp(f32, u32s(ones), u32s(c), {}, loose).status == "PASS");
}

TEST(b3_f32_fast_math_uses_abs_and_rel) {
  ResourceClass f32 = class_of_format(55);
  FpProfile fast{true, false};
  auto ok = cmp(f32, u32s({fbits(1.0f)}), u32s({fbits(1.0f + 5e-6f)}), fast);
  CHECK(ok.status == "PASS");
  auto abs = cmp(f32, u32s({fbits(1.0f)}), u32s({fbits(1.0f + 2e-5f)}), fast);
  CHECK(abs.failed() && abs.reason == "abs");
  auto rel = cmp(f32, u32s({fbits(0.01f)}), u32s({fbits(0.01f * (1.0f + 2e-4f))}), FpProfile{false, true});
  CHECK(rel.failed() && rel.reason == "rel");
}

TEST(b3_nan_inf_denormal_and_depth_rules) {
  ResourceClass f32 = class_of_format(55);
  auto lost = cmp(f32, u32s({0x7fc00000u}), u32s({0x00000000u}));
  CHECK(lost.failed() && lost.reason == "nan-lost" && lost.nan_lost == 1);
  CHECK(cmp(f32, u32s({0x7fc00000u}), u32s({0x7fc00001u})).status == "PASS"); // NaN payloads
  auto inf = cmp(f32, u32s({0x7f800000u}), u32s({0xff800000u}));
  CHECK(inf.failed() && inf.reason == "new-nan-inf");
  CHECK(cmp(f32, u32s({0x00000001u}), u32s({0x00000000u})).status == "PASS"); // flushed denormal
  auto norm = cmp(f32, u32s({0x00000001u}), u32s({0x00800000u}));            // denormal vs normal
  CHECK(norm.failed() && norm.reason == "p99-ulp");
  ResourceClass d32 = class_of_format(252);
  CHECK(cmp(d32, u32s({0x00000000u}), u32s({0x80000000u})).status == "PASS");
  auto d = cmp(d32, u32s({0x3f000000u}), u32s({0x3f000001u}));
  CHECK(d.failed() && d.reason == "ulp");
}

TEST(b3_f16_ulp_and_abs) {
  ResourceClass f16 = class_of_format(25);
  CHECK(cmp(f16, f16s({0x63d0}), f16s({0x63d1})).status == "PASS"); // 1000 + 0.5: 1 ULP, abs < 1
  auto three = cmp(f16, f16s({0x3c00}), f16s({0x3c03}));
  CHECK(three.failed() && three.reason == "ulp" && three.max_ulp == 3);
}

TEST(b3_no_decoder_is_inconclusive_unless_identical_and_exact_mode_is_bitwise) {
  ResourceClass bc1 = class_of_format(130);
  CHECK(cmp(bc1, {1, 2, 3, 4}, {1, 2, 3, 4}).status == "PASS");
  auto diff = cmp(bc1, {1, 2, 3, 4}, {1, 2, 3, 5});
  CHECK(diff.inconclusive() && diff.reason == "no-decoder");
  Tolerance exact;
  exact.mode = VerifyMode::Exact;
  auto bits = cmp(class_of_format(70), {10, 20, 30, 40}, {11, 20, 30, 40}, {}, exact);
  CHECK(bits.failed() && bits.reason == "bits");
}

// ---------------------------------------------------------------------------
// B1: no empty PASS. Missing golden, nothing compared, no pair: INCONCLUSIVE.
// ---------------------------------------------------------------------------

ResourceResult passing(const char *label, uint64_t bytes) {
  ResourceResult r;
  r.label = label;
  r.compared_bytes = bytes;
  return r;
}

TEST(b1_complete_bundle_passes) {
  BundleFacts f;
  f.uav_outputs = 2;
  f.resources = {passing("buf_0", 1024), passing("tex_1", 4096)};
  Verdict v = bundle_verdict(f);
  CHECK(v.verdict == "PASS" && v.status == "PASS" && v.reasons.empty() && v.compared_bytes == 5120);
}

TEST(b1_named_but_absent_golden_is_inconclusive) {
  BundleFacts f;
  f.uav_outputs = 1;
  f.resources = {passing("buf_0", 1024)};
  f.missing_golden = {"buf_0"};
  Verdict v = bundle_verdict(f);
  CHECK(v.verdict == "INCONCLUSIVE" && v.status == "NO_GOLDEN" && v.reasons == std::vector<std::string>{"no-golden:buf_0"});
}

TEST(b1_nothing_compared_is_inconclusive) {
  BundleFacts none;
  Verdict v = bundle_verdict(none);
  CHECK(v.verdict == "INCONCLUSIVE" && v.status == "NO_OUTPUTS_COMPARED");
  BundleFacts zero;
  zero.uav_outputs = 1;
  zero.resources = {passing("buf_0", 0)};
  CHECK(bundle_verdict(zero).status == "NO_OUTPUTS_COMPARED");
}

TEST(b1_fail_outranks_inconclusive_and_errors_split_by_side) {
  BundleFacts f;
  f.uav_outputs = 2;
  ResourceResult bad = passing("buf_1", 64);
  bad.status = "FAIL";
  bad.reason = "bits";
  bad.detail = "buf_1 bit-exact mismatch";
  f.resources = {passing("buf_0", 64), bad};
  f.missing_golden = {"buf_0"};
  Verdict v = bundle_verdict(f);
  CHECK(v.verdict == "FAIL" && v.status == "FAIL" && v.reasons == std::vector<std::string>{"buf_1:bits"});

  BundleFacts base_err;
  base_err.baseline_error = "baseline dispatch failed";
  CHECK(bundle_verdict(base_err).verdict == "INCONCLUSIVE" && bundle_verdict(base_err).status == "BASELINE_ERROR");
  BundleFacts cand_err;
  cand_err.uav_outputs = 1;
  cand_err.candidate_error = "candidate command buffer error";
  CHECK(bundle_verdict(cand_err).verdict == "FAIL");

  BundleFacts mismatch;
  mismatch.uav_outputs = 1;
  mismatch.resources = {passing("buf_0", 64)};
  mismatch.golden_mismatch = {"buf_0"};
  CHECK(bundle_verdict(mismatch).status == "BASELINE_GOLDEN_MISMATCH");

  BundleFacts no_pair;
  no_pair.no_pair_reason = "printer-refused";
  Verdict np = bundle_verdict(no_pair);
  CHECK(np.verdict == "INCONCLUSIVE" && np.status == "NO_PAIR" && np.reasons == std::vector<std::string>{"no-pair:printer-refused"});
}

// ---------------------------------------------------------------------------
// B4: A/A. Order-only baseline differences are judged as multisets.
// ---------------------------------------------------------------------------

TEST(b4_aa_tells_order_from_values) {
  ResourceClass u32 = class_of_buffer("u32", false, 0);
  auto a = u32s({1, 2, 3, 4}), same = a, perm = u32s({2, 1, 4, 3}), other = u32s({2, 1, 4, 5});
  CHECK(compare_aa(u32, a.data(), same.data(), a.size()) == AaOutcome::Deterministic);
  CHECK(compare_aa(u32, a.data(), perm.data(), a.size()) == AaOutcome::OrderOnly);
  CHECK(compare_aa(u32, a.data(), other.data(), a.size()) == AaOutcome::Unstable);
  // Duplicates count: {1,1,2} is not {1,2,2}.
  auto d1 = u32s({1, 1, 2}), d2 = u32s({2, 1, 2});
  CHECK(compare_aa(u32, d1.data(), d2.data(), d1.size()) == AaOutcome::Unstable);
}

TEST(b4_append_output_is_a_multiset_when_the_baseline_reorders) {
  ResourceClass u32 = class_of_buffer("u32", false, 0);
  Tolerance tol;
  auto base = u32s({10, 20, 30, 40}), cand = u32s({40, 30, 20, 10}), lost = u32s({40, 30, 20, 11});
  // Deterministic baseline: order counts, bitwise.
  CHECK(judge_output("append", u32, AaOutcome::Deterministic, base.data(), cand.data(), base.size(), tol, {}).failed());
  auto same = judge_output("append", u32, AaOutcome::OrderOnly, base.data(), cand.data(), base.size(), tol, {});
  CHECK(same.status == "PASS" && same.multiset && same.nondeterministic && same.diff_elements == 0);
  auto miss = judge_output("append", u32, AaOutcome::OrderOnly, base.data(), lost.data(), base.size(), tol, {});
  CHECK(miss.failed() && miss.reason == "multiset" && miss.diff_elements == 1);
  // The counter is its own output, deterministic: compared bitwise.
  auto c4 = u32s({4}), c5 = u32s({5});
  CHECK(judge_output("counter", u32, AaOutcome::Deterministic, c4.data(), c5.data(), 4, tol, {}).reason == "bits");
}

TEST(b4_unstable_baseline_makes_the_bundle_inconclusive) {
  ResourceClass f32 = class_of_format(55);
  auto r = judge_output("atomics", f32, AaOutcome::Unstable, nullptr, nullptr, 64, Tolerance{}, {});
  CHECK(r.inconclusive() && r.reason == "aa-unstable");
  BundleFacts f;
  f.uav_outputs = 1;
  f.resources = {r};
  Verdict v = bundle_verdict(f);
  CHECK(v.verdict == "INCONCLUSIVE" && v.reasons == std::vector<std::string>{"atomics:aa-unstable"});
}

// ---------------------------------------------------------------------------
// B2: typed views with an element skip are rebuilt as at runtime, or inconclusive.
// ---------------------------------------------------------------------------

// The values a shader reads through a typed view for indices 0..n-1: `honor_skip` like Direct
// MSL (`index + (meta_hi & 0xff)`), else like a reader that ignores the skip.
std::vector<uint32_t> typed_reads(const std::vector<uint32_t> &view, uint32_t meta_hi, size_t n, bool honor_skip) {
  std::vector<uint32_t> out;
  for (size_t i = 0; i < n; ++i) out.push_back(view[i + (honor_skip ? (meta_hi & 0xff) : 0)]);
  return out;
}

TEST(b2_skip_view_reads_what_the_runtime_read) {
  // Runtime memory from the aligned view start: 3 skipped elements, then the view's 8.
  const std::vector<uint32_t> runtime_view = {901, 902, 903, 1, 2, 3, 4, 5, 6, 7, 8};
  const uint32_t meta_hi = 0x303; // skip 3, OOB bits 8/9 set
  const size_t n = 8;
  // Version 2 capture: file = prefix (12 B) + data (32 B).
  TypedViewPlan plan = plan_typed_view(meta_hi, true, 12, 32, 4);
  CHECK(!plan.inconclusive && plan.buffer_bytes == 44 && plan.view_elements == 11 && plan.entry_offset == 12 &&
        plan.meta_hi == 0x303);
  std::vector<uint32_t> replay_view(runtime_view.begin(), runtime_view.begin() + plan.view_elements);
  for (bool honor : {true, false})
    CHECK(typed_reads(replay_view, plan.meta_hi, n, honor) == typed_reads(runtime_view, meta_hi, n, honor));
  // The old layout (view at the first element, skip masked off) shifts a skip-ignoring reader
  // by 3 elements against the runtime.
  std::vector<uint32_t> old_view(runtime_view.begin() + 3, runtime_view.end());
  CHECK(typed_reads(old_view, meta_hi & ~0xffu, n, false) != typed_reads(runtime_view, meta_hi, n, false));
}

TEST(b2_skip_without_captured_prefix_is_inconclusive) {
  TypedViewPlan legacy = plan_typed_view(0x303, false, 0, 32, 4); // version 1 bundle
  CHECK(legacy.inconclusive && legacy.meta_hi == 0x300 && legacy.buffer_bytes == 32 && legacy.entry_offset == 0);
  TypedViewPlan short_source = plan_typed_view(0x3, true, 0, 32, 4); // capture could not reach back
  CHECK(short_source.inconclusive);
  TypedViewPlan wrong = plan_typed_view(0x3, true, 8, 32, 4); // prefix != skip * element
  CHECK(wrong.inconclusive);
  TypedViewPlan none = plan_typed_view(0x300, false, 0, 32, 4); // no skip: nothing to rebuild
  CHECK(!none.inconclusive && none.meta_hi == 0x300 && none.view_elements == 8);
  BundleFacts f;
  f.uav_outputs = 1;
  f.resources = {passing("buf_0", 32)};
  f.typed_skip = {"buf_0"};
  Verdict v = bundle_verdict(f);
  CHECK(v.verdict == "INCONCLUSIVE" && v.reasons == std::vector<std::string>{"typed-skip:buf_0"});
}

// ---------------------------------------------------------------------------
// Part A on the replay side: the bundle's pair, its compile options and PSO fields.
// ---------------------------------------------------------------------------

std::string manifest_with_pair(const std::string &pair) {
  return "{\n  \"version\": 2,\n  \"shader_hash\": \"0a5ecfee6b79e13b\",\n  \"pair\": " + pair + ",\n  \"budget_bytes_cap\": 1\n}\n";
}

const char *kSourcePair = R"({
    "executed": "candidate",
    "baseline": {"kind": "msc", "file": "pair/baseline.metallib", "entry": "main0", "pso": {"max_total_threads_per_threadgroup": 64, "threadgroup_size_is_multiple_of_execution_width": true, "immutable_buffers_mask": 4, "threadgroup": [64, 1, 1]}, "math_mode": null, "transcendental": false, "compile_options": null},
    "candidate": {"kind": "source", "file": "pair/candidate.metal", "entry": "vm_main", "pso": {"max_total_threads_per_threadgroup": 0, "threadgroup_size_is_multiple_of_execution_width": true, "immutable_buffers_mask": 4, "threadgroup": [64, 1, 1]}, "math_mode": "fast", "transcendental": true, "compile_options": {"language_version": "3.2", "fast_math_enabled": "default", "math_mode": "default", "preprocessor_macros": {}}},
    "no_pair_reason": null,
    "function_constants": []
  })";

TEST(pair_source_side_carries_exact_compile_options_and_one_pso) {
  PairPlan pair;
  std::string err;
  CHECK(parse_pair(manifest_with_pair(kSourcePair), pair, err));
  CHECK(pair.present && pair.has_candidate && pair.executed == "candidate");
  CHECK(pair.baseline.kind == "msc" && pair.baseline.file == "pair/baseline.metallib" && pair.baseline.entry == "main0");
  CHECK(pair.candidate.kind == "source" && pair.candidate.file == "pair/candidate.metal");
  const CompilePlan &c = pair.candidate.compile;
  CHECK(c.present && c.language_known && c.language_major == 3 && c.language_minor == 2);
  CHECK(c.metal_language_version() == 196610); // MTLLanguageVersion3_2 = (3 << 16) + 2
  CHECK(c.fast_math_enabled == "default" && c.math_mode == "default" && c.preprocessor_macros.empty());
  ShaderChoice choice = choose_shaders(pair, false, false);
  CHECK(choice.no_pair_reason.empty() && choice.base_from_pair && choice.cand_from_pair);
  // MSC carried the TG cap, Direct MSL did not: both replay with the baseline's fields.
  CHECK(choice.pso_sides_differ && choice.pso.max_total_threads == 64 && choice.pso.immutable_buffers_mask == 4 &&
        choice.pso.tg_multiple_of_execution_width && choice.pso.threadgroup[0] == 64);
  CHECK(choice.fp.fast_math && choice.fp.transcendental);
}

TEST(pair_missing_or_unusable_is_no_pair) {
  PairPlan legacy;
  std::string err;
  CHECK(parse_pair("{\"version\": 1, \"shader_hash\": \"ab\"}", legacy, err) && !legacy.present);
  CHECK(choose_shaders(legacy, false, false).no_pair_reason == "no-pair-in-manifest");
  CHECK(choose_shaders(legacy, true, true).no_pair_reason.empty()); // manual by-hash directories

  std::string refused = kSourcePair;
  refused.replace(refused.find("\"candidate\": {"), refused.find("\"no_pair_reason\": null") - refused.find("\"candidate\": {"),
                  "\"candidate\": null,\n    ");
  refused.replace(refused.find("\"no_pair_reason\": null"), 22, "\"no_pair_reason\": \"printer-refused\"");
  PairPlan p;
  CHECK(parse_pair(manifest_with_pair(refused), p, err));
  CHECK(p.present && !p.has_candidate && p.no_pair_reason == "printer-refused");
  CHECK(choose_shaders(p, false, false).no_pair_reason == "printer-refused");
  // An explicit --candidate replaces the missing side.
  CHECK(choose_shaders(p, false, true).no_pair_reason.empty());

  std::string unknown = kSourcePair;
  unknown.replace(unknown.find("\"3.2\""), 5, "\"unknown\"");
  PairPlan u;
  CHECK(parse_pair(manifest_with_pair(unknown), u, err) && !u.candidate.compile.language_known);
  CHECK(choose_shaders(u, false, false).no_pair_reason == "compile-options-unknown");

  std::string consts = kSourcePair;
  consts.replace(consts.find("\"function_constants\": []"), 24, "\"function_constants\": [\"fc0\"]");
  PairPlan fc;
  CHECK(parse_pair(manifest_with_pair(consts), fc, err));
  CHECK(choose_shaders(fc, false, false).no_pair_reason == "function-constants-unsupported");

  PairPlan bad;
  CHECK(!parse_pair("{\"pair\": {\"executed\": ", bad, err) && !err.empty());
}

// Manifests the Rust capture writer made (`metal_shader_capture` test
// `pair_manifest_fixtures_for_the_replay`, VICTORY_REPLAY_PAIR_FIXTURES=<dir>). Skipped when
// the variable is unset.
TEST(pair_reads_manifests_the_capture_writer_made) {
  const char *dir = std::getenv("VICTORY_REPLAY_PAIR_FIXTURES");
  if (!dir || !*dir) {
    std::printf("skip pair_reads_manifests_the_capture_writer_made (VICTORY_REPLAY_PAIR_FIXTURES unset)\n");
    return;
  }
  auto read = [&](const char *name) {
    std::string path = std::string(dir) + "/" + name, text;
    if (FILE *f = std::fopen(path.c_str(), "rb")) {
      char buf[4096];
      size_t n;
      while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) text.append(buf, n);
      std::fclose(f);
    }
    CHECK(!text.empty());
    return text;
  };
  std::string err;
  PairPlan air, src, none;
  CHECK(parse_pair(read("air.json"), air, err));
  CHECK(air.has_candidate && air.candidate.kind == "air" && air.candidate.file == "pair/candidate.dmsl.metallib" &&
        !air.candidate.compile.present && air.executed == "candidate" && air.baseline.pso.max_total_threads == 64);
  CHECK(choose_shaders(air, false, false).no_pair_reason.empty());
  CHECK(parse_pair(read("source.json"), src, err));
  CHECK(src.candidate.kind == "source" && src.candidate.compile.language_known &&
        src.candidate.compile.metal_language_version() == 196610 && src.candidate.math_mode == "fast" &&
        src.candidate.transcendental);
  CHECK(parse_pair(read("no_pair.json"), none, err));
  CHECK(!none.has_candidate && choose_shaders(none, false, false).no_pair_reason == "candidate-metal-failed");
}

} // namespace

int main() {
  for (auto &[name, fn] : registry()) {
    g_test = name;
    int before = g_failures;
    fn();
    std::printf("%s %s\n", g_failures == before ? "ok  " : "FAIL", name.c_str());
  }
  std::printf("%d checks, %d failed, %zu tests\n", g_checks, g_failures, registry().size());
  return g_failures == 0 ? 0 : 1;
}
