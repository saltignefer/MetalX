// W12-314: Standalone Native macOS M3 Max Compute Shader Replay & Bit-Verify Harness
//
// Zero Wine, zero game boot. Compiles in < 1s on macOS:
//   clang++ -std=c++17 -O2 -fobjc-arc -framework Metal -framework Foundation \
//     native/victorymetal/tools/shader_replay.mm -o shader_replay
//
// Modes:
//   --bundle <dir>          Replay a single captured compute bundle
//   --suite <dir>           Replay all bundles (manifest.json subdirs) under <dir>
//   --baseline <path>       Baseline shader (.vmsl, .metallib, .dmsl.metallib, .vmsc, .metal)
//                           or directory of per-hash shaders when using --suite. Without it
//                           the baseline is the bundle's MSC metallib (manifest `pair`)
//   --candidate <path>      Candidate shader or directory of per-hash shaders. Without it the
//                           candidate is the bundle's Direct MSL side as the runtime loaded it
//                           (its .dmsl.metallib, or its source with the recorded compile
//                           options); no pair in the manifest gives INCONCLUSIVE no-pair
//   --msl <path>            Standalone raw Metal source (sets candidate, and baseline if unset)
//   --entry <name>          Override kernel entry point (default: manifest entry / vm_main / main0)
//   --iters <N>             Timed iterations per shader (default: 30)
//   --warmup <N>            Warmup iterations before timing (default: 5)
//   --verify-mode <mode>    spec | exact (default: spec). spec: per-resource class and
//                           thresholds (replay_verify.h, spec §1); ulp/abs are aliases of it
//   --max-ulp <N>           f32 element ULP threshold (default: 4)
//   --max-abs <F>           f32 element abs threshold (default: 1e-6)
//   --tg-cap                Cap both PSOs' maxTotalThreadsPerThreadgroup to the threadgroup
//                           (without it both sides use the pair's baseline descriptor fields)
//   --allow-incomplete      Allow replaying truncated or non-replayable bundles (debug only)
//   --selftest              Run built-in real-GPU Metal self-tests (pass/bitflip/NaN/ULP/f16/RW reset)
//   --json <path>           Write JSON summary report
//   --md <path>             Write Markdown summary table

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <dispatch/dispatch.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#include "replay_verify.h"

namespace {

using namespace replay;

// 24-byte IRDescriptorTableEntry matching MetalVI's compute ABI (`msl/abi.rs`).
struct __attribute__((packed)) IRDescriptorTableEntry {
  uint64_t gpu_va;
  uint64_t texture_view_id;
  uint32_t meta_lo;
  uint32_t meta_hi;
};
static_assert(sizeof(IRDescriptorTableEntry) == 24, "IRDescriptorTableEntry must be 24 bytes");

struct CliOptions {
  std::string bundle_dir;
  std::string suite_dir;
  std::string baseline_path;
  std::string candidate_path;
  std::string msl_path;
  std::string entry_override;
  std::string json_out;
  std::string md_out;
  int iters = 30;
  int warmup = 5;
  Tolerance tolerance; // per resource class (spec §1); `--verify-mode exact` makes it bitwise
  bool tg_cap = false;
  bool allow_incomplete = false;
  bool selftest = false;
  std::string selftest_expect_fail; // optional: "bit" | "nan" | "ulp"
};

struct TopLevelEntrySpec {
  std::string kind;
  uint32_t space = 0;
  uint32_t slot = 0;
  uint32_t offset = 0;
  uint64_t size = 8;
};

struct BufferBindingSpec {
  uint32_t id = 0;
  std::string binding_kind; // heap_slot | root_descriptor | one_view_table | const_window
  bool has_heap_slot = false;
  uint32_t heap_slot = 0;
  bool has_top_offset = false;
  uint32_t top_offset = 0;
  uint64_t original_gpu_va = 0;
  uint32_t meta_lo = 0;
  uint32_t meta_hi = 0;
  uint64_t size_bytes = 0;
  bool is_uav = false;
  std::string element_hint = "u32"; // u32 | f32 | f16 | raw
  bool has_typed_format = false;
  uint32_t typed_pixel_format = 0;
  bool has_typed_prefix = false;   // manifest version 2 writes `typed_prefix_bytes`
  uint64_t typed_prefix_bytes = 0; // skipped elements in front of the data (file and golden)
  std::string file;
  std::string golden_file;
  std::string golden_mode = "none"; // none | full | sparse_pages
};

struct TextureBindingSpec {
  uint32_t id = 0;
  bool has_heap_slot = false;
  uint32_t heap_slot = 0;
  bool has_top_offset = false;
  uint32_t top_offset = 0;
  uint64_t original_resource_id = 0;
  uint32_t backing_texture_type = 2;
  uint32_t backing_mip_count = 1;
  uint32_t backing_array_length = 1;
  uint32_t alloc_first_mip = 0;
  uint32_t texture_type = 2;
  uint32_t pixel_format = 70;
  uint32_t view_pixel_format = 70;
  uint32_t view_texture_type = 2;
  uint32_t width = 1;
  uint32_t height = 1;
  uint32_t depth = 1;
  uint32_t mipmap_level_count = 1;
  uint32_t array_length = 1;
  uint32_t sample_count = 1;
  uint32_t usage = 7;
  uint16_t view_first_mip = 0;
  uint16_t view_mip_count = 1;
  uint16_t view_first_slice = 0;
  uint16_t view_slice_count = 1;
  uint8_t view_swizzle[4] = {2, 3, 4, 5}; // MTLTextureSwizzle: R, G, B, A
  uint32_t meta_lo = 0;
  uint32_t meta_hi = 0;
  bool is_uav = false;
  std::string element_hint = "raw";
  uint32_t bytes_per_row = 0;
  uint32_t bytes_per_image = 0;
  uint32_t captured_mips = 1;
  uint32_t captured_slices = 1;
  std::string file;
  std::string golden_file;
  std::string golden_mode = "none";
};

struct SamplerBindingSpec {
  uint32_t id = 0;
  std::string binding_kind; // sampler_heap | static_table
  uint32_t slot = 0;
  bool has_top_offset = false;
  uint32_t top_offset = 0;
  uint32_t min_filter = 0;
  uint32_t mag_filter = 0;
  uint32_t mip_filter = 0;
  uint32_t s_address_mode = 0;
  uint32_t t_address_mode = 0;
  uint32_t r_address_mode = 0;
  uint32_t border_color = 0;
  uint32_t compare_function = 7;
  float lod_min_clamp = 0.0f;
  float lod_max_clamp = 1000.0f;
  uint32_t max_anisotropy = 1;
  float lod_bias = 0.0f;
};

struct SparsePageSpec {
  uint64_t offset = 0;
  uint32_t len = 0;
  uint64_t file_offset = 0;
};

struct SparseResourceSpec {
  uint64_t total_bytes = 0;
  uint32_t page_size = 4096;
  std::vector<SparsePageSpec> pages;
};

struct BundleManifest {
  uint32_t version = 1;
  std::string shader_hash;
  std::string shader_file;
  std::string entry_point = "vm_main";
  std::string stage = "compute";
  uint64_t frame = 0;
  uint64_t dispatch_seq = 0;
  uint32_t threadgroup[3] = {1, 1, 1};
  uint32_t grid[3] = {1, 1, 1};
  bool grid_is_indirect = false;
  uint64_t top_bytes_len = 0;
  std::string top_file;
  std::string heap_file;
  uint32_t heap_slot_count = 0;
  uint32_t heap_clamp_count = 0;
  std::string sampler_heap_file;
  uint32_t sampler_heap_slot_count = 0;
  std::vector<TopLevelEntrySpec> top_level_layout;
  std::vector<BufferBindingSpec> buffers;
  std::vector<TextureBindingSpec> textures;
  std::vector<SamplerBindingSpec> samplers;
  std::map<std::string, SparseResourceSpec> golden_pages;
  bool truncated_by_budget = false;
  bool replayable = true;
  std::vector<std::string> skipped_slots;
  std::vector<std::string> skipped_slot_reasons;
  std::vector<std::string> unresolved_roots;
};

struct PipelineInfo {
  id<MTLComputePipelineState> pso = nil;
  uint64_t agx_bytes = 0;
  uint32_t max_total_threads = 0;
  uint32_t thread_exec_width = 0;
  uint64_t static_tg_mem_bytes = 0;
  std::string entry_name;
};

struct TimingStats {
  double min_us = 0.0;
  double p50_us = 0.0;
  double p90_us = 0.0;
  bool used_hw_counters = false;
};

struct ShaderReport {
  std::string hash;
  std::string stage;
  std::string bundle_dir;
  uint64_t base_agx_bytes = 0;
  uint64_t cand_agx_bytes = 0;
  uint32_t max_tg = 0;
  uint32_t exec_width = 0;
  uint64_t static_tg_mem = 0;
  TimingStats base_time;
  TimingStats cand_time;
  double speedup = 1.0;
  VerifyStats verify;          // aggregate of `resources`, kept for the printed line
  Verdict verdict;             // PASS | FAIL | INCONCLUSIVE with reasons (spec §2.5)
  std::vector<ResourceResult> resources;
  std::string pair_source = "explicit"; // pair | pair+explicit | explicit
  std::string baseline_kind, candidate_kind; // msc | air | source | explicit
  bool pso_sides_differ = false;    // the runtime made the two pipelines with different fields
  uint32_t pso_max_total_threads = 0; // the one maxTotalThreadsPerThreadgroup both sides used
  std::string timing_error;         // timing stopped early; the verdict stands
};

// ============================================================================
// File & JSON Utilities
// ============================================================================

static bool read_file_bytes(const std::string &path, std::vector<uint8_t> &out) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f.is_open()) return false;
  std::streamsize sz = f.tellg();
  if (sz < 0) return false;
  out.resize(static_cast<size_t>(sz));
  f.seekg(0, std::ios::beg);
  if (sz > 0 && !f.read(reinterpret_cast<char *>(out.data()), sz)) return false;
  return true;
}

static bool is_directory(const std::string &path) {
  struct stat st;
  if (stat(path.c_str(), &st) != 0) return false;
  return S_ISDIR(st.st_mode);
}

static bool file_exists(const std::string &path) {
  struct stat st;
  return stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

static uint32_t float_to_bits(float v) {
  uint32_t b = 0;
  std::memcpy(&b, &v, sizeof(b));
  return b;
}

static std::string ns_str(id obj, const std::string &fallback = "") {
  if ([obj isKindOfClass:[NSString class]]) {
    return std::string([(NSString *)obj UTF8String]);
  }
  return fallback;
}

static uint64_t ns_u64(id obj, uint64_t fallback = 0) {
  if ([obj isKindOfClass:[NSNumber class]]) {
    return [(NSNumber *)obj unsignedLongLongValue];
  }
  return fallback;
}

static uint32_t ns_u32(id obj, uint32_t fallback = 0) {
  if ([obj isKindOfClass:[NSNumber class]]) {
    return [(NSNumber *)obj unsignedIntValue];
  }
  return fallback;
}

static float ns_f32(id obj, float fallback = 0.0f) {
  if ([obj isKindOfClass:[NSNumber class]]) {
    return [(NSNumber *)obj floatValue];
  }
  return fallback;
}

static bool ns_bool(id obj, bool fallback = false) {
  if ([obj isKindOfClass:[NSNumber class]]) {
    return [(NSNumber *)obj boolValue] ? true : false;
  }
  return fallback;
}

static std::string json_escape(const std::string &s) {
  std::string out = "\"";
  for (char c : s) {
    if (c == '"') out += "\\\"";
    else if (c == '\\') out += "\\\\";
    else if (c == '\n') out += "\\n";
    else if (c == '\r') out += "\\r";
    else if (c == '\t') out += "\\t";
    else out.push_back(c);
  }
  out.push_back('"');
  return out;
}

// ============================================================================
// Manifest & Golden Pages Loader
// ============================================================================

static bool load_manifest(const std::string &bundle_dir, BundleManifest &m, std::string &err_out) {
  std::string mpath = bundle_dir + "/manifest.json";
  NSData *data = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:mpath.c_str()]];
  if (!data) {
    err_out = "failed to read " + mpath;
    return false;
  }
  NSError *nserr = nil;
  id parsed = [NSJSONSerialization JSONObjectWithData:data options:0 error:&nserr];
  if (![parsed isKindOfClass:[NSDictionary class]]) {
    err_out = "invalid manifest JSON: " + std::string(nserr ? nserr.localizedDescription.UTF8String : "not an object");
    return false;
  }
  NSDictionary *root = (NSDictionary *)parsed;
  m.version = ns_u32(root[@"version"], 1);
  m.shader_hash = ns_str(root[@"shader_hash"]);
  m.shader_file = ns_str(root[@"shader_file"]);
  m.entry_point = ns_str(root[@"entry_point"], "vm_main");
  m.stage = ns_str(root[@"stage"], "compute");
  m.frame = ns_u64(root[@"frame"]);
  m.dispatch_seq = ns_u64(root[@"dispatch_seq"]);
  m.grid_is_indirect = ns_bool(root[@"grid_is_indirect"]);
  m.top_bytes_len = ns_u64(root[@"top_bytes_len"]);
  m.top_file = ns_str(root[@"top_file"]);
  m.heap_file = ns_str(root[@"heap_file"]);
  m.heap_slot_count = ns_u32(root[@"heap_slot_count"]);
  m.heap_clamp_count = ns_u32(root[@"heap_clamp_count"], 0);
  m.sampler_heap_file = ns_str(root[@"sampler_heap_file"]);
  m.sampler_heap_slot_count = ns_u32(root[@"sampler_heap_slot_count"]);
  m.truncated_by_budget = ns_bool(root[@"truncated_by_budget"], false);
  m.replayable = ns_bool(root[@"replayable"], true);

  NSArray *skipped = root[@"skipped_slots"];
  if ([skipped isKindOfClass:[NSArray class]]) {
    for (id item in skipped) {
      std::string s = ns_str(item);
      if (!s.empty()) m.skipped_slots.push_back(std::move(s));
    }
  }
  NSArray *skipped_reasons = root[@"skipped_slot_reasons"];
  if ([skipped_reasons isKindOfClass:[NSArray class]]) {
    for (id item in skipped_reasons) {
      std::string s = ns_str(item);
      if (!s.empty()) m.skipped_slot_reasons.push_back(std::move(s));
    }
  }
  NSArray *unresolved = root[@"unresolved_roots"];
  if ([unresolved isKindOfClass:[NSArray class]]) {
    for (id item in unresolved) {
      std::string s = ns_str(item);
      if (!s.empty()) m.unresolved_roots.push_back(std::move(s));
    }
  }

  NSArray *tll = root[@"top_level_layout"];
  if ([tll isKindOfClass:[NSArray class]]) {
    for (NSDictionary *le in tll) {
      if (![le isKindOfClass:[NSDictionary class]]) continue;
      TopLevelEntrySpec spec;
      spec.kind = ns_str(le[@"kind"]);
      spec.space = ns_u32(le[@"space"]);
      spec.slot = ns_u32(le[@"slot"]);
      spec.offset = ns_u32(le[@"offset"]);
      spec.size = ns_u64(le[@"size"], 8);
      m.top_level_layout.push_back(std::move(spec));
    }
  }

  NSArray *tg = root[@"threadgroup"];
  if ([tg isKindOfClass:[NSArray class]] && tg.count == 3) {
    for (int i = 0; i < 3; ++i) m.threadgroup[i] = std::max(1u, ns_u32(tg[i], 1));
  }
  NSArray *gr = root[@"grid"];
  if ([gr isKindOfClass:[NSArray class]] && gr.count == 3) {
    for (int i = 0; i < 3; ++i) m.grid[i] = ns_u32(gr[i], 0);
  }

  NSArray *bufs = root[@"buffers"];
  if ([bufs isKindOfClass:[NSArray class]]) {
    for (NSDictionary *b in bufs) {
      if (![b isKindOfClass:[NSDictionary class]]) continue;
      BufferBindingSpec spec;
      spec.id = ns_u32(b[@"id"]);
      spec.binding_kind = ns_str(b[@"binding_kind"], "heap_slot");
      if ([b[@"heap_slot"] isKindOfClass:[NSNumber class]]) {
        spec.has_heap_slot = true;
        spec.heap_slot = ns_u32(b[@"heap_slot"]);
      }
      if ([b[@"top_offset"] isKindOfClass:[NSNumber class]]) {
        spec.has_top_offset = true;
        spec.top_offset = ns_u32(b[@"top_offset"]);
      }
      spec.original_gpu_va = ns_u64(b[@"original_gpu_va"]);
      spec.meta_lo = ns_u32(b[@"meta_lo"]);
      spec.meta_hi = ns_u32(b[@"meta_hi"]);
      spec.size_bytes = ns_u64(b[@"size_bytes"]);
      spec.is_uav = ns_bool(b[@"is_uav"]);
      spec.element_hint = ns_str(b[@"element_hint"], "u32");
      if ([b[@"typed_pixel_format"] isKindOfClass:[NSNumber class]]) {
        spec.has_typed_format = true;
        spec.typed_pixel_format = ns_u32(b[@"typed_pixel_format"]);
      }
      if ([b[@"typed_prefix_bytes"] isKindOfClass:[NSNumber class]]) {
        spec.has_typed_prefix = true;
        spec.typed_prefix_bytes = ns_u64(b[@"typed_prefix_bytes"]);
      }
      spec.file = ns_str(b[@"file"]);
      spec.golden_file = ns_str(b[@"golden_file"]);
      spec.golden_mode = ns_str(b[@"golden_mode"], "none");
      m.buffers.push_back(std::move(spec));
    }
  }

  NSArray *texs = root[@"textures"];
  if ([texs isKindOfClass:[NSArray class]]) {
    for (NSDictionary *t in texs) {
      if (![t isKindOfClass:[NSDictionary class]]) continue;
      TextureBindingSpec spec;
      spec.id = ns_u32(t[@"id"]);
      if ([t[@"heap_slot"] isKindOfClass:[NSNumber class]]) {
        spec.has_heap_slot = true;
        spec.heap_slot = ns_u32(t[@"heap_slot"]);
      }
      if ([t[@"top_offset"] isKindOfClass:[NSNumber class]]) {
        spec.has_top_offset = true;
        spec.top_offset = ns_u32(t[@"top_offset"]);
      }
      spec.original_resource_id = ns_u64(t[@"original_resource_id"]);
      spec.texture_type = ns_u32(t[@"texture_type"], 2);
      spec.pixel_format = ns_u32(t[@"pixel_format"], 70);
      spec.backing_texture_type = ns_u32(t[@"backing_texture_type"], spec.texture_type);
      spec.view_pixel_format = ns_u32(t[@"view_pixel_format"], spec.pixel_format);
      spec.view_texture_type = ns_u32(t[@"view_texture_type"], spec.texture_type);
      spec.alloc_first_mip = ns_u32(t[@"alloc_first_mip"], 0);
      spec.width = std::max(1u, ns_u32(t[@"width"], 1));
      spec.height = std::max(1u, ns_u32(t[@"height"], 1));
      spec.depth = std::max(1u, ns_u32(t[@"depth"], 1));
      spec.mipmap_level_count = std::max(1u, ns_u32(t[@"mipmap_level_count"], 1));
      spec.array_length = std::max(1u, ns_u32(t[@"array_length"], 1));
      spec.backing_mip_count = std::max(1u, ns_u32(t[@"backing_mip_count"], spec.mipmap_level_count));
      spec.backing_array_length = std::max(1u, ns_u32(t[@"backing_array_length"], spec.array_length));
      spec.sample_count = std::max(1u, ns_u32(t[@"sample_count"], 1));
      spec.usage = ns_u32(t[@"usage"], 7);
      spec.view_first_mip = static_cast<uint16_t>(ns_u32(t[@"view_first_mip"], 0));
      spec.view_mip_count = static_cast<uint16_t>(std::max(1u, ns_u32(t[@"view_mip_count"], 1)));
      spec.view_first_slice = static_cast<uint16_t>(ns_u32(t[@"view_first_slice"], 0));
      spec.view_slice_count = static_cast<uint16_t>(std::max(1u, ns_u32(t[@"view_slice_count"], 1)));
      NSArray *swz = t[@"view_swizzle"];
      if ([swz isKindOfClass:[NSArray class]] && swz.count == 4) {
        for (int i = 0; i < 4; ++i) {
          spec.view_swizzle[i] = static_cast<uint8_t>(ns_u32(swz[i], spec.view_swizzle[i]));
        }
      }
      spec.meta_lo = ns_u32(t[@"meta_lo"]);
      spec.meta_hi = ns_u32(t[@"meta_hi"]);
      spec.is_uav = ns_bool(t[@"is_uav"]);
      spec.element_hint = ns_str(t[@"element_hint"], "raw");
      spec.bytes_per_row = ns_u32(t[@"bytes_per_row"]);
      spec.bytes_per_image = ns_u32(t[@"bytes_per_image"]);
      spec.captured_mips = std::max(1u, ns_u32(t[@"captured_mips"], 1));
      spec.captured_slices = std::max(1u, ns_u32(t[@"captured_slices"], 1));
      spec.file = ns_str(t[@"file"]);
      spec.golden_file = ns_str(t[@"golden_file"]);
      spec.golden_mode = ns_str(t[@"golden_mode"], "none");
      m.textures.push_back(std::move(spec));
    }
  }

  NSArray *smps = root[@"samplers"];
  if ([smps isKindOfClass:[NSArray class]]) {
    for (NSDictionary *s in smps) {
      if (![s isKindOfClass:[NSDictionary class]]) continue;
      SamplerBindingSpec spec;
      spec.id = ns_u32(s[@"id"]);
      spec.binding_kind = ns_str(s[@"binding_kind"], "sampler_heap");
      spec.slot = ns_u32(s[@"slot"]);
      if ([s[@"top_offset"] isKindOfClass:[NSNumber class]]) {
        spec.has_top_offset = true;
        spec.top_offset = ns_u32(s[@"top_offset"]);
      }
      spec.min_filter = ns_u32(s[@"min_filter"]);
      spec.mag_filter = ns_u32(s[@"mag_filter"]);
      spec.mip_filter = ns_u32(s[@"mip_filter"]);
      spec.s_address_mode = ns_u32(s[@"s_address_mode"]);
      spec.t_address_mode = ns_u32(s[@"t_address_mode"]);
      spec.r_address_mode = ns_u32(s[@"r_address_mode"]);
      spec.border_color = ns_u32(s[@"border_color"]);
      spec.compare_function = ns_u32(s[@"compare_function"], 7);
      spec.lod_min_clamp = ns_f32(s[@"lod_min_clamp"], 0.0f);
      spec.lod_max_clamp = ns_f32(s[@"lod_max_clamp"], 1000.0f);
      spec.max_anisotropy = std::max(1u, ns_u32(s[@"max_anisotropy"], 1));
      spec.lod_bias = ns_f32(s[@"lod_bias"], 0.0f);
      m.samplers.push_back(std::move(spec));
    }
  }

  // Load optional golden_pages.json for sparse UAV golden reconstruction.
  std::string gppath = bundle_dir + "/golden_pages.json";
  NSData *gpdata = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:gppath.c_str()]];
  if (gpdata) {
    id gparsed = [NSJSONSerialization JSONObjectWithData:gpdata options:0 error:nil];
    if ([gparsed isKindOfClass:[NSDictionary class]]) {
      NSDictionary *resources = ((NSDictionary *)gparsed)[@"resources"];
      if ([resources isKindOfClass:[NSDictionary class]]) {
        for (NSString *key in resources) {
          NSDictionary *ro = resources[key];
          if (![ro isKindOfClass:[NSDictionary class]]) continue;
          SparseResourceSpec sr;
          sr.total_bytes = ns_u64(ro[@"total_bytes"]);
          sr.page_size = ns_u32(ro[@"page_size"], 4096);
          NSArray *pages = ro[@"pages"];
          if ([pages isKindOfClass:[NSArray class]]) {
            for (NSDictionary *po in pages) {
              if (![po isKindOfClass:[NSDictionary class]]) continue;
              SparsePageSpec ps;
              ps.offset = ns_u64(po[@"offset"]);
              ps.len = ns_u32(po[@"len"]);
              ps.file_offset = ns_u64(po[@"file_offset"]);
              sr.pages.push_back(ps);
            }
          }
          m.golden_pages[std::string(key.UTF8String)] = std::move(sr);
        }
      }
    }
  }
  return true;
}

static bool reconstruct_golden(
    const std::vector<uint8_t> &pre,
    size_t expected_bytes,
    const std::string &golden_mode,
    const std::vector<uint8_t> &golden_raw,
    const std::map<std::string, SparseResourceSpec> &pages_map,
    const std::string &res_key,
    std::vector<uint8_t> &out,
    std::string &err_out) {
  if (golden_mode == "full") {
    if (golden_raw.size() != expected_bytes || expected_bytes == 0) {
      err_out = "golden size mismatch for " + res_key + " (got " +
                std::to_string(golden_raw.size()) + "B, expected " +
                std::to_string(expected_bytes) + "B)";
      return false;
    }
    out = golden_raw;
    return true;
  }
  if (golden_mode == "sparse_pages") {
    auto it = pages_map.find(res_key);
    if (it == pages_map.end()) {
      err_out = "missing golden_pages entry for " + res_key;
      return false;
    }
    const SparseResourceSpec &sr = it->second;
    if (sr.total_bytes != expected_bytes || expected_bytes == 0) {
      err_out = "sparse golden total_bytes mismatch for " + res_key + " (got " +
                std::to_string(sr.total_bytes) + "B, expected " +
                std::to_string(expected_bytes) + "B)";
      return false;
    }
    out.assign(static_cast<size_t>(sr.total_bytes), 0);
    size_t copy_n = std::min(pre.size(), out.size());
    if (copy_n > 0) std::memcpy(out.data(), pre.data(), copy_n);
    for (const auto &p : sr.pages) {
      if (p.offset + p.len > out.size() || p.file_offset + p.len > golden_raw.size()) {
        err_out = "sparse page out of bounds for " + res_key;
        return false;
      }
      std::memcpy(out.data() + p.offset, golden_raw.data() + p.file_offset, p.len);
    }
    return true;
  }
  err_out = "unsupported golden_mode: " + golden_mode;
  return false;
}

// The golden bytes of one writable output into `out`; false with `note` saying why there are
// none (not captured, named but absent, or not rebuildable).
static bool load_golden(const std::string &bundle_dir, const std::string &mode, const std::string &file,
                        const std::vector<uint8_t> &pre, size_t expected_bytes,
                        const std::map<std::string, SparseResourceSpec> &pages, const std::string &key,
                        std::vector<uint8_t> &out, std::string &note) {
  if (mode == "none") {
    note = key + ": no golden captured";
    return false;
  }
  std::vector<uint8_t> raw;
  if (file.empty() || !read_file_bytes(bundle_dir + "/" + file, raw)) {
    note = key + ": golden " + (file.empty() ? std::string("not named") : file + " absent") + " (mode " + mode + ")";
    return false;
  }
  std::string err;
  if (!reconstruct_golden(pre, expected_bytes, mode, raw, pages, key, out, err)) {
    note = err;
    return false;
  }
  return true;
}

// ============================================================================
// Shader Loader (.vmsl / .metallib / .dmsl.metallib / .vmsc / .metal)
// ============================================================================

static id<MTLLibrary> load_library_from_bytes(
    id<MTLDevice> device,
    const std::vector<uint8_t> &raw,
    const std::string &source_hint,
    std::string &err_out) {
  NSError *nserr = nil;

  // 1. `.vmsl` container: "VMSL" + format(1) + kind(0=source,1=refused) + u32_le len + utf8 text
  if (raw.size() >= 10 && std::memcmp(raw.data(), "VMSL", 4) == 0) {
    uint8_t format = raw[4];
    uint8_t kind = raw[5];
    uint32_t len = read_le32(raw.data() + 6);
    if (format != 1 || raw.size() < 10u + len) {
      err_out = "malformed .vmsl container: " + source_hint;
      return nil;
    }
    if (kind != 0) {
      std::string reason(reinterpret_cast<const char *>(raw.data() + 10), len);
      err_out = ".vmsl entry is refused: " + reason;
      return nil;
    }
    NSString *src = [[NSString alloc] initWithBytes:raw.data() + 10
                                             length:len
                                           encoding:NSUTF8StringEncoding];
    if (!src) {
      err_out = ".vmsl source is not valid UTF-8";
      return nil;
    }
    MTLCompileOptions *opts = [MTLCompileOptions new];
    if (@available(macOS 15.0, *)) {
      opts.languageVersion = MTLLanguageVersion3_2;
    } else {
      opts.languageVersion = MTLLanguageVersion3_1;
    }
    id<MTLLibrary> lib = [device newLibraryWithSource:src options:opts error:&nserr];
    if (!lib) {
      err_out = "MSL compile failed (" + source_hint + "): " +
                std::string(nserr ? nserr.localizedDescription.UTF8String : "unknown");
    }
    return lib;
  }

  // 2. Direct `.metallib` / `.dmsl.metallib` ("MTLB" magic header)
  if (raw.size() >= 88 && std::memcmp(raw.data(), "MTLB", 4) == 0) {
    dispatch_data_t dd = dispatch_data_create(raw.data(), raw.size(), nil, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    id<MTLLibrary> lib = [device newLibraryWithData:dd error:&nserr];
    if (!lib) {
      err_out = "newLibraryWithData failed (" + source_hint + "): " +
                std::string(nserr ? nserr.localizedDescription.UTF8String : "unknown");
    }
    return lib;
  }

  // 3. `.vmsc` cache blob: scan for embedded valid MTLB header (size at +0x10 matches payload)
  for (size_t off = 0; off + 88 <= raw.size(); ++off) {
    if (raw[off] == 'M' && raw[off + 1] == 'T' && raw[off + 2] == 'L' && raw[off + 3] == 'B') {
      uint64_t mtlb_sz = read_le64(raw.data() + off + 0x10);
      if (mtlb_sz >= 88 && off + mtlb_sz <= raw.size()) {
        dispatch_data_t dd = dispatch_data_create(raw.data() + off,
                                                  static_cast<size_t>(mtlb_sz),
                                                  nil,
                                                  DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        id<MTLLibrary> lib = [device newLibraryWithData:dd error:&nserr];
        if (lib) return lib;
      }
    }
  }

  // 4. Plain raw MSL text (.metal / .msl)
  NSString *src = [[NSString alloc] initWithBytes:raw.data()
                                           length:raw.size()
                                         encoding:NSUTF8StringEncoding];
  if (!src) {
    err_out = "file is neither .vmsl, .metallib, .vmsc, nor UTF-8 MSL: " + source_hint;
    return nil;
  }
  MTLCompileOptions *opts = [MTLCompileOptions new];
  if (@available(macOS 15.0, *)) {
    opts.languageVersion = MTLLanguageVersion3_2;
  } else {
    opts.languageVersion = MTLLanguageVersion3_1;
  }
  id<MTLLibrary> lib = [device newLibraryWithSource:src options:opts error:&nserr];
  if (!lib) {
    err_out = "raw MSL compile failed (" + source_hint + "): " +
              std::string(nserr ? nserr.localizedDescription.UTF8String : "unknown");
  }
  return lib;
}

// The descriptor fields of a pipeline from the manifest's threadgroup (bundles without a pair,
// selftest): `--tg-cap` caps it to the threadgroup, as `threadgroup_cap` in msc.rs.
static PsoParams pso_for_threadgroup(const uint32_t threadgroup[3], bool tg_cap) {
  PsoParams p;
  for (int i = 0; i < 3; ++i) p.threadgroup[i] = threadgroup[i];
  uint64_t total = uint64_t(threadgroup[0]) * uint64_t(threadgroup[1]) * uint64_t(threadgroup[2]);
  if (tg_cap && total > 0 && total <= 1024 && (total % 32 == 0)) {
    p.tg_multiple_of_execution_width = true;
    p.max_total_threads = static_cast<uint32_t>(total);
  }
  return p;
}

static bool build_pipeline(
    id<MTLDevice> device,
    id<MTLLibrary> lib,
    const std::string &preferred_entry,
    const PsoParams &params,
    PipelineInfo &out,
    std::string &err_out) {
  std::vector<std::string> candidates;
  if (!preferred_entry.empty()) candidates.push_back(preferred_entry);
  candidates.push_back("vm_main");
  candidates.push_back("main0");
  candidates.push_back("main");

  id<MTLFunction> fn = nil;
  std::string chosen;
  for (const auto &name : candidates) {
    fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
    if (fn) {
      chosen = name;
      break;
    }
  }
  if (!fn) {
    NSArray<NSString *> *names = lib.functionNames;
    if (names.count > 0) {
      fn = [lib newFunctionWithName:names[0]];
      chosen = std::string(names[0].UTF8String);
    }
  }
  if (!fn) {
    err_out = "no compute function found in MTLLibrary";
    return false;
  }

  MTLComputePipelineDescriptor *desc = [MTLComputePipelineDescriptor new];
  desc.computeFunction = fn;
  // The fields the runtime set (`ComputePipelineHints`), the same for both sides of a pair.
  desc.threadGroupSizeIsMultipleOfThreadExecutionWidth = params.tg_multiple_of_execution_width ? YES : NO;
  if (params.max_total_threads != 0) {
    desc.maxTotalThreadsPerThreadgroup = static_cast<NSUInteger>(params.max_total_threads);
  }
  for (uint32_t i = 0; i < 31; ++i) {
    if (params.immutable_buffers_mask & (1u << i)) desc.buffers[i].mutability = MTLMutabilityImmutable;
  }

  NSError *nserr = nil;
  id<MTLComputePipelineState> pso = [device newComputePipelineStateWithDescriptor:desc
                                                                          options:MTLPipelineOptionNone
                                                                       reflection:nil
                                                                            error:&nserr];
  if (!pso) {
    err_out = "newComputePipelineStateWithDescriptor failed: " +
              std::string(nserr ? nserr.localizedDescription.UTF8String : "unknown");
    return false;
  }

  // Measure compiled AGX binary bytes via an MTLBinaryArchive serialized to a temp file.
  uint64_t agx_bytes = 0;
  MTLBinaryArchiveDescriptor *arch_desc = [MTLBinaryArchiveDescriptor new];
  id<MTLBinaryArchive> archive = [device newBinaryArchiveWithDescriptor:arch_desc error:nil];
  if (archive) {
    if ([archive addComputePipelineFunctionsWithDescriptor:desc error:nil]) {
      static std::atomic<uint64_t> tmp_seq{0};
      uint64_t seq = tmp_seq.fetch_add(1, std::memory_order_relaxed);
      NSString *tmp_name = [NSString stringWithFormat:@"shader_replay_%d_%llu.metallib",
                                                      getpid(),
                                                      static_cast<unsigned long long>(seq)];
      NSURL *tmp_url = [NSURL fileURLWithPath:[NSTemporaryDirectory() stringByAppendingPathComponent:tmp_name]];
      if ([archive serializeToURL:tmp_url error:nil]) {
        NSDictionary *attrs = [[NSFileManager defaultManager] attributesOfItemAtPath:tmp_url.path error:nil];
        if (attrs) agx_bytes = [attrs fileSize];
        [[NSFileManager defaultManager] removeItemAtURL:tmp_url error:nil];
      }
    }
  }

  out.pso = pso;
  out.agx_bytes = agx_bytes;
  out.max_total_threads = static_cast<uint32_t>(pso.maxTotalThreadsPerThreadgroup);
  out.thread_exec_width = static_cast<uint32_t>(pso.threadExecutionWidth);
  out.static_tg_mem_bytes = static_cast<uint64_t>(pso.staticThreadgroupMemoryLength);
  out.entry_name = chosen;
  return true;
}

// ============================================================================
// GPU Resource Bundle & Replay Execution
// ============================================================================

struct LiveBuffer {
  BufferBindingSpec spec;
  size_t logical_len = 0;
  id<MTLBuffer> live = nil;
  id<MTLBuffer> init_copy = nil; // immutable pre-dispatch bytes for RW reset
  id<MTLTexture> typed_view = nil;
  std::vector<uint8_t> pre_bytes;
  std::vector<uint8_t> golden_bytes;
  bool has_golden = false;
  std::string golden_note; // why a writable output has no golden (none named, file absent, bad)
};

struct LiveTexture {
  TextureBindingSpec spec;
  id<MTLTexture> backing = nil;
  id<MTLTexture> view = nil;
  id<MTLBuffer> init_staging = nil; // immutable pre-dispatch texel bytes for RW reset
  id<MTLBuffer> readback_staging = nil;
  std::vector<uint8_t> pre_bytes;
  std::vector<uint8_t> golden_bytes;
  bool has_golden = false;
  std::string golden_note;
};

struct ReplayScene {
  BundleManifest manifest;
  std::vector<std::string> typed_skip; // typed views whose skip the replay cannot rebuild
  id<MTLBuffer> heap_buf = nil;
  id<MTLBuffer> sampler_heap_buf = nil;
  id<MTLBuffer> top_buf = nil;
  std::vector<id<MTLBuffer>> aux_tables;
  std::vector<LiveBuffer> buffers;
  std::vector<LiveTexture> textures;
  std::vector<id<MTLSamplerState>> samplers;
  std::vector<id<MTLResource>> used_read;
  std::vector<id<MTLResource>> used_rw;
};

static bool mtl_pixel_format_layout(uint32_t fmt, uint32_t &bw, uint32_t &bh, uint32_t &block_bytes) {
  switch (fmt) {
    case 1:   // A8Unorm
    case 10:  // R8Unorm
    case 11:  // R8Unorm_sRGB
    case 12:  // R8Snorm
    case 13:  // R8Uint
    case 14:  // R8Sint
    case 253: // Stencil8
    case 261: // X32_Stencil8 (stencil plane)
    case 262: // X24_Stencil8 (stencil plane)
      bw = 1; bh = 1; block_bytes = 1;
      return true;
    case 20:  // R16Unorm
    case 22:  // R16Snorm
    case 23:  // R16Uint
    case 24:  // R16Sint
    case 25:  // R16Float
    case 30:  // RG8Unorm
    case 31:  // RG8Unorm_sRGB
    case 32:  // RG8Snorm
    case 33:  // RG8Uint
    case 34:  // RG8Sint
    case 40:  // B5G6R5Unorm
    case 41:  // A1BGR5Unorm
    case 42:  // ABGR4Unorm
    case 43:  // BGR5A1Unorm
    case 250: // Depth16Unorm
      bw = 1; bh = 1; block_bytes = 2;
      return true;
    case 53:  // R32Uint
    case 54:  // R32Sint
    case 55:  // R32Float
    case 60:  // RG16Unorm
    case 62:  // RG16Snorm
    case 63:  // RG16Uint
    case 64:  // RG16Sint
    case 65:  // RG16Float
    case 70:  // RGBA8Unorm
    case 71:  // RGBA8Unorm_sRGB
    case 72:  // RGBA8Snorm
    case 73:  // RGBA8Uint
    case 74:  // RGBA8Sint
    case 80:  // BGRA8Unorm
    case 81:  // BGRA8Unorm_sRGB
    case 90:  // RGB10A2Unorm
    case 91:  // RGB10A2Uint
    case 92:  // RG11B10Float
    case 93:  // RGB9E5Float
    case 94:  // BGR10A2Unorm
    case 252: // Depth32Float
    case 255: // Depth24Unorm_Stencil8 (depth plane)
    case 260: // Depth32Float_Stencil8 (depth plane)
    case 554: // BGR10_XR
    case 555: // BGR10_XR_sRGB
      bw = 1; bh = 1; block_bytes = 4;
      return true;
    case 103: // RG32Uint
    case 104: // RG32Sint
    case 105: // RG32Float
    case 110: // RGBA16Unorm
    case 112: // RGBA16Snorm
    case 113: // RGBA16Uint
    case 114: // RGBA16Sint
    case 115: // RGBA16Float
    case 552: // BGRA10_XR
    case 553: // BGRA10_XR_sRGB
      bw = 1; bh = 1; block_bytes = 8;
      return true;
    case 123: // RGBA32Uint
    case 124: // RGBA32Sint
    case 125: // RGBA32Float
      bw = 1; bh = 1; block_bytes = 16;
      return true;
    case 130: // BC1_RGBA
    case 131: // BC1_RGBA_sRGB
    case 140: // BC4_RUnorm
    case 141: // BC4_RSnorm
      bw = 4; bh = 4; block_bytes = 8;
      return true;
    case 132: // BC2_RGBA
    case 133: // BC2_RGBA_sRGB
    case 134: // BC3_RGBA
    case 135: // BC3_RGBA_sRGB
    case 142: // BC5_RGUnorm
    case 143: // BC5_RGSnorm
    case 150: // BC6H_RGBFloat
    case 151: // BC6H_RGBUfloat
    case 152: // BC7_RGBAUnorm
    case 153: // BC7_RGBAUnorm_sRGB
      bw = 4; bh = 4; block_bytes = 16;
      return true;
    default:
      return false;
  }
}

static size_t mtl_pixel_format_bytes(uint32_t fmt) {
  uint32_t bw = 0, bh = 0, block_bytes = 0;
  if (!mtl_pixel_format_layout(fmt, bw, bh, block_bytes) || bw != 1 || bh != 1) {
    return 0;
  }
  return block_bytes;
}

static MTLBlitOption depth_stencil_blit_option(const TextureBindingSpec &spec) {
  if (spec.pixel_format == 260u) {
    if (spec.view_pixel_format == 261u || spec.view_pixel_format == 253u) {
      return MTLBlitOptionStencilFromDepthStencil;
    }
    return MTLBlitOptionDepthFromDepthStencil;
  }
  return MTLBlitOptionNone;
}

static bool is_depth_or_stencil_format(uint32_t fmt) {
  return fmt == 250u || fmt == 252u || fmt == 253u || fmt == 255u || fmt == 260u || fmt == 261u || fmt == 262u;
}

static uint32_t backing_total_slices(uint32_t tex_type, uint32_t array_length) {
  uint32_t arr = std::max(1u, array_length);
  if (tex_type == MTLTextureTypeCube) return 6u;
  if (tex_type == MTLTextureTypeCubeArray) return 6u * arr;
  if (tex_type == MTLTextureType1DArray ||
      tex_type == MTLTextureType2DArray ||
      tex_type == MTLTextureType2DMultisampleArray) {
    return arr;
  }
  return 1u;
}

static uint32_t compute_metal_mip(const TextureBindingSpec &spec) {
  uint32_t m = (spec.view_first_mip >= spec.alloc_first_mip)
                   ? (uint32_t(spec.view_first_mip) - spec.alloc_first_mip)
                   : 0u;
  uint32_t max_m = std::max(1u, spec.backing_mip_count) - 1u;
  return std::min(m, max_m);
}

static bool compute_tex_mip_layout(
    const TextureBindingSpec &spec,
    uint32_t m,
    uint32_t base_metal_mip,
    uint32_t &level_out,
    uint32_t &mw_out,
    uint32_t &mh_out,
    uint32_t &md_out,
    uint32_t &bpr_out,
    uint32_t &bpi_out,
    uint64_t &slice_stride_out) {
  level_out = base_metal_mip + m;
  if (level_out >= std::max(1u, spec.backing_mip_count)) return false;
  mw_out = std::max(1u, spec.width >> level_out);
  mh_out = std::max(1u, spec.height >> level_out);
  md_out = (spec.backing_texture_type == MTLTextureType3D) ? std::max(1u, spec.depth >> level_out) : 1u;
  if (m == 0 && spec.bytes_per_row > 0 && spec.bytes_per_image > 0) {
    bpr_out = spec.bytes_per_row;
    bpi_out = spec.bytes_per_image;
  } else {
    uint32_t bw = 1, bh = 1, block_bytes = 0;
    if (!mtl_pixel_format_layout(spec.view_pixel_format, bw, bh, block_bytes)) {
      if (!mtl_pixel_format_layout(spec.pixel_format, bw, bh, block_bytes)) return false;
    }
    uint64_t blocks_x = (uint64_t(mw_out) + bw - 1u) / bw;
    uint64_t blocks_y = (uint64_t(mh_out) + bh - 1u) / bh;
    uint64_t raw_bpr = ((blocks_x * uint64_t(block_bytes)) + 255u) & ~uint64_t(255u);
    uint64_t raw_bpi = raw_bpr * blocks_y;
    if (raw_bpr == 0 || raw_bpr > UINT32_MAX || raw_bpi == 0 || raw_bpi > UINT32_MAX) return false;
    bpr_out = static_cast<uint32_t>(raw_bpr);
    bpi_out = static_cast<uint32_t>(raw_bpi);
  }
  slice_stride_out = uint64_t(bpi_out) * uint64_t(md_out);
  return slice_stride_out > 0;
}

static bool check_cb_status(id<MTLCommandBuffer> cb, const char *phase, std::string &err_out) {
  if (cb.status == MTLCommandBufferStatusError || cb.status != MTLCommandBufferStatusCompleted) {
    std::string msg = cb.error ? std::string(cb.error.localizedDescription.UTF8String)
                               : ("unexpected MTLCommandBufferStatus=" + std::to_string(int(cb.status)));
    err_out = std::string("Metal command buffer error during ") + phase + ": " + msg;
    return false;
  }
  return true;
}

static bool build_scene(
    id<MTLDevice> device,
    id<MTLCommandQueue> queue,
    const std::string &bundle_dir,
    const BundleManifest &manifest,
    ReplayScene &scene,
    std::string &err_out) {
  scene.manifest = manifest;

  // Load raw buffer(2) `top`, then zero EVERY non-constant GPU pointer slot according to
  // `top_level_layout` so stale capture-process GPU virtual addresses can never be dereferenced.
  std::vector<uint8_t> top_bytes;
  if (!manifest.top_file.empty()) {
    if (!read_file_bytes(bundle_dir + "/" + manifest.top_file, top_bytes)) {
      err_out = "failed to read top file: " + manifest.top_file;
      return false;
    }
  }
  if (top_bytes.size() < 24) top_bytes.resize(24, 0);
  for (const auto &tle : manifest.top_level_layout) {
    if (tle.kind == "constant") continue;
    size_t off = static_cast<size_t>(tle.offset);
    size_t sz = (tle.size > 0) ? static_cast<size_t>(tle.size) : 8u;
    if (off < top_bytes.size()) {
      size_t clear_len = std::min(sz, top_bytes.size() - off);
      std::memset(top_bytes.data() + off, 0, clear_len);
    }
  }

  // Start `heap` and `sampler_heap` ZEROED — NEVER copy raw capture-process GPU addresses or
  // resource IDs from disk! Only explicitly reconstructed manifest entries are patched below.
  uint32_t heap_slots = manifest.heap_slot_count;
  if (manifest.heap_clamp_count > 0 && manifest.heap_clamp_count < UINT32_MAX) {
    heap_slots = std::max(heap_slots, manifest.heap_clamp_count + 1u);
  }
  for (const auto &b : manifest.buffers) {
    if (b.has_heap_slot) heap_slots = std::max(heap_slots, b.heap_slot + 1);
  }
  for (const auto &t : manifest.textures) {
    if (t.has_heap_slot) heap_slots = std::max(heap_slots, t.heap_slot + 1);
  }
  size_t min_heap_bytes = std::max<size_t>(24, size_t(heap_slots) * sizeof(IRDescriptorTableEntry));
  std::vector<uint8_t> heap_bytes(min_heap_bytes, 0);

  uint32_t smp_slots = manifest.sampler_heap_slot_count;
  for (const auto &s : manifest.samplers) {
    if (s.binding_kind == "sampler_heap") smp_slots = std::max(smp_slots, s.slot + 1);
  }
  size_t min_smp_bytes = std::max<size_t>(24, size_t(smp_slots) * sizeof(IRDescriptorTableEntry));
  std::vector<uint8_t> smp_heap_bytes(min_smp_bytes, 0);

  // Allocate & populate buffers, patching heap slots / top offsets.
  for (const auto &spec : manifest.buffers) {
    LiveBuffer lb;
    lb.spec = spec;
    if (!spec.file.empty()) {
      if (!read_file_bytes(bundle_dir + "/" + spec.file, lb.pre_bytes)) {
        err_out = "failed to read buffer file: " + spec.file;
        return false;
      }
    }
    size_t exact_len = (spec.size_bytes > 0) ? static_cast<size_t>(spec.size_bytes) : lb.pre_bytes.size();
    // A typed view with an element skip covers the captured skipped elements too (B2).
    const bool typed = spec.has_typed_format && spec.typed_pixel_format != 0;
    TypedViewPlan typed_plan{exact_len, 0, 0, spec.meta_hi, false};
    if (typed) {
      typed_plan = plan_typed_view(spec.meta_hi, spec.has_typed_prefix, spec.typed_prefix_bytes, exact_len,
                                   static_cast<uint32_t>(mtl_pixel_format_bytes(spec.typed_pixel_format)));
      exact_len = static_cast<size_t>(typed_plan.buffer_bytes);
      if (typed_plan.inconclusive) scene.typed_skip.push_back("buf_" + std::to_string(spec.id));
    }
    lb.logical_len = exact_len;
    size_t alloc_len = std::max<size_t>(16, std::max<size_t>(lb.pre_bytes.size(), exact_len));
    // `SLOT_STRIDES` holds SLOT_STRIDES_COUNT (1 << 21) stride dwords followed by
    // SLOT_STRIDES_COUNT min-LOD dwords (16 MiB total). Zero-pad up to 16 MiB so any
    // shader reading `SLOT_STRIDES[SLOT_STRIDES_COUNT + idx]` stays safely in-bounds.
    if (spec.binding_kind == "slot_strides") {
      constexpr size_t kSlotStridesFullBytes = (size_t(1u) << 21) * 8u;
      alloc_len = std::max(alloc_len, kSlotStridesFullBytes);
    }
    size_t typed_elem_bytes = 0;
    size_t typed_bpr = 0;
    if (spec.has_typed_format && spec.typed_pixel_format != 0) {
      typed_elem_bytes = mtl_pixel_format_bytes(spec.typed_pixel_format);
      if (typed_elem_bytes == 0) {
        err_out = "unsupported typed buffer pixel format " +
                  std::to_string(spec.typed_pixel_format) + " for buf_" + std::to_string(spec.id);
        return false;
      }
      NSUInteger row_align = [device minimumLinearTextureAlignmentForPixelFormat:
                                         static_cast<MTLPixelFormat>(spec.typed_pixel_format)];
      if (row_align == 0) row_align = 16;
      typed_bpr = ((alloc_len + row_align - 1u) / row_align) * row_align;
      alloc_len = std::max(alloc_len, typed_bpr);
    }
    lb.pre_bytes.resize(alloc_len, 0);
    lb.live = [device newBufferWithBytes:lb.pre_bytes.data()
                                  length:alloc_len
                                 options:MTLResourceStorageModeShared];
    if (!lb.live) {
      err_out = "failed to allocate MTLBuffer for buf_" + std::to_string(spec.id);
      return false;
    }
    if (spec.is_uav) {
      lb.init_copy = [device newBufferWithBytes:lb.pre_bytes.data()
                                         length:alloc_len
                                        options:MTLResourceStorageModeShared];
      scene.used_rw.push_back(lb.live);
    } else {
      scene.used_read.push_back(lb.live);
    }

    // Optional typed texture-buffer view (derive element count from exact `spec.size_bytes`,
    // only padding the backing `MTLBuffer` allocation to >= 16B / row_align).
    uint64_t view_res_id = 0;
    if (spec.has_typed_format && spec.typed_pixel_format != 0) {
      MTLTextureDescriptor *td = [MTLTextureDescriptor new];
      td.textureType = MTLTextureTypeTextureBuffer;
      td.pixelFormat = static_cast<MTLPixelFormat>(spec.typed_pixel_format);
      td.width = std::max<NSUInteger>(1, static_cast<NSUInteger>(typed_plan.view_elements));
      td.usage = spec.is_uav ? (MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite)
                             : MTLTextureUsageShaderRead;
      td.storageMode = MTLStorageModeShared;
      lb.typed_view = [lb.live newTextureWithDescriptor:td offset:0 bytesPerRow:typed_bpr];
      if (!lb.typed_view) {
        err_out = "failed to create typed buffer view for buf_" + std::to_string(spec.id);
        return false;
      }
      view_res_id = lb.typed_view.gpuResourceID._impl;
      (spec.is_uav ? scene.used_rw : scene.used_read).push_back(lb.typed_view);
    }

    // Golden bytes of a writable output. One the manifest names but the bundle lacks (or
    // cannot rebuild) makes the bundle INCONCLUSIVE, never an empty PASS (spec §2.5).
    if (spec.is_uav) {
      lb.has_golden = load_golden(bundle_dir, spec.golden_mode, spec.golden_file, lb.pre_bytes, lb.logical_len,
                                  manifest.golden_pages, "buf_" + std::to_string(spec.id), lb.golden_bytes,
                                  lb.golden_note);
    }

    // Patch descriptor slot or top-level argument buffer. A typed view's entry keeps the
    // runtime's `meta_hi` and points past the captured skipped elements (`plan_typed_view`).
    const uint32_t patched_meta_hi = typed_plan.meta_hi;
    const uint64_t entry_va = lb.live.gpuAddress + typed_plan.entry_offset;
    if (spec.binding_kind == "heap_slot" && spec.has_heap_slot) {
      size_t off = size_t(spec.heap_slot) * sizeof(IRDescriptorTableEntry);
      IRDescriptorTableEntry entry{};
      entry.gpu_va = entry_va;
      entry.texture_view_id = view_res_id;
      entry.meta_lo = spec.meta_lo;
      entry.meta_hi = patched_meta_hi;
      std::memcpy(heap_bytes.data() + off, &entry, sizeof(entry));
    } else if ((spec.binding_kind == "root_descriptor" || spec.binding_kind == "const_window" ||
                spec.binding_kind == "slot_strides") &&
               spec.has_top_offset) {
      if (size_t(spec.top_offset) + 8 <= top_bytes.size()) {
        uint64_t va = lb.live.gpuAddress;
        std::memcpy(top_bytes.data() + spec.top_offset, &va, 8);
      }
    } else if (spec.binding_kind == "one_view_table" && spec.has_top_offset) {
      IRDescriptorTableEntry entry{};
      entry.gpu_va = entry_va;
      entry.texture_view_id = view_res_id;
      entry.meta_lo = spec.meta_lo;
      entry.meta_hi = patched_meta_hi;
      id<MTLBuffer> tbl = [device newBufferWithBytes:&entry
                                              length:sizeof(entry)
                                             options:MTLResourceStorageModeShared];
      scene.aux_tables.push_back(tbl);
      scene.used_read.push_back(tbl);
      if (size_t(spec.top_offset) + 8 <= top_bytes.size()) {
        uint64_t va = tbl.gpuAddress;
        std::memcpy(top_bytes.data() + spec.top_offset, &va, 8);
      }
    }

    scene.buffers.push_back(std::move(lb));
  }

  // Allocate backing textures, upload mip+slice data at true Metal indices, construct exact
  // texture views, patch `view.gpuResourceID` into `heap`, and mark BOTH backing and view resident.
  for (const auto &spec : manifest.textures) {
    LiveTexture lt;
    lt.spec = spec;
    if (!spec.file.empty()) {
      if (!read_file_bytes(bundle_dir + "/" + spec.file, lt.pre_bytes)) {
        err_out = "failed to read texture file: " + spec.file;
        return false;
      }
    }

    const bool is_depth_tex = is_depth_or_stencil_format(spec.pixel_format);
    MTLTextureDescriptor *td = [MTLTextureDescriptor new];
    td.textureType = static_cast<MTLTextureType>(spec.backing_texture_type);
    td.pixelFormat = static_cast<MTLPixelFormat>(spec.pixel_format);
    td.width = spec.width;
    td.height = spec.height;
    td.depth = (spec.backing_texture_type == MTLTextureType3D) ? spec.depth : 1;
    td.mipmapLevelCount = std::max(1u, spec.backing_mip_count);
    td.arrayLength = (spec.backing_texture_type == MTLTextureType2DArray ||
                      spec.backing_texture_type == MTLTextureType1DArray ||
                      spec.backing_texture_type == MTLTextureTypeCubeArray ||
                      spec.backing_texture_type == MTLTextureType2DMultisampleArray)
                         ? std::max(1u, spec.backing_array_length)
                         : 1;
    td.sampleCount = spec.sample_count;
    const bool has_custom_swizzle =
        (spec.view_swizzle[0] != 2 || spec.view_swizzle[1] != 3 ||
         spec.view_swizzle[2] != 4 || spec.view_swizzle[3] != 5);
    MTLTextureUsage usage = static_cast<MTLTextureUsage>(spec.usage | MTLTextureUsageShaderRead |
                                                         (spec.is_uav ? MTLTextureUsageShaderWrite : 0));
    if (spec.view_pixel_format != spec.pixel_format ||
        spec.view_texture_type != spec.backing_texture_type ||
        has_custom_swizzle) {
      usage |= MTLTextureUsagePixelFormatView;
    }
    td.usage = usage;
    td.storageMode = is_depth_tex ? MTLStorageModePrivate : MTLStorageModeShared;

    lt.backing = [device newTextureWithDescriptor:td];
    if (!lt.backing) {
      err_out = "failed to allocate backing MTLTexture for tex_" + std::to_string(spec.id);
      return false;
    }

    const uint32_t metal_mip = compute_metal_mip(spec);
    const uint32_t total_slices = backing_total_slices(spec.backing_texture_type, spec.backing_array_length);
    const uint32_t first_slice = std::min<uint32_t>(spec.view_first_slice, total_slices - 1u);
    const uint32_t view_mips = std::min<uint32_t>(
        std::max<uint32_t>(1u, spec.view_mip_count),
        std::max(1u, spec.backing_mip_count) - metal_mip);
    const uint32_t view_slices = std::min<uint32_t>(
        std::max<uint32_t>(1u, spec.view_slice_count),
        total_slices - first_slice);

    if (!lt.pre_bytes.empty()) {
      lt.init_staging = [device newBufferWithBytes:lt.pre_bytes.data()
                                            length:lt.pre_bytes.size()
                                           options:MTLResourceStorageModeShared];
      if (spec.is_uav) {
        lt.readback_staging = [device newBufferWithLength:lt.pre_bytes.size()
                                                  options:MTLResourceStorageModeShared];
      }
      const uint32_t captured_mips = std::min<uint32_t>(
          std::max(1u, spec.captured_mips),
          std::max(1u, spec.backing_mip_count) - metal_mip);
      if (is_depth_tex) {
        // Depth/stencil textures use private storage and blit upload (with depth/stencil option for D32F_S8).
        MTLBlitOption blit_opt = depth_stencil_blit_option(spec);
        id<MTLCommandBuffer> up_cb = [queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [up_cb blitCommandEncoder];
        uint64_t running_off = 0;
        for (uint32_t m = 0; m < captured_mips; ++m) {
          uint32_t level = 0, mw = 0, mh = 0, md = 0, bpr = 0, bpi = 0;
          uint64_t slice_stride = 0;
          if (!compute_tex_mip_layout(spec, m, metal_mip, level, mw, mh, md, bpr, bpi, slice_stride)) break;
          for (uint32_t s = 0; s < spec.captured_slices; ++s) {
            uint64_t off = running_off + slice_stride * uint64_t(s);
            if (off + slice_stride > lt.pre_bytes.size()) break;
            if (first_slice + s >= total_slices) break;
            [blit copyFromBuffer:lt.init_staging
                    sourceOffset:off
               sourceBytesPerRow:bpr
             sourceBytesPerImage:(spec.backing_texture_type == MTLTextureType3D ? bpi : 0)
                      sourceSize:MTLSizeMake(mw, mh, md)
                       toTexture:lt.backing
                destinationSlice:first_slice + s
                destinationLevel:level
               destinationOrigin:MTLOriginMake(0, 0, 0)
                         options:blit_opt];
          }
          running_off += slice_stride * uint64_t(spec.captured_slices);
        }
        [blit endEncoding];
        [up_cb commit];
        [up_cb waitUntilCompleted];
        if (!check_cb_status(up_cb, "init_depth_texture_upload", err_out)) return false;
      } else {
        uint64_t running_off = 0;
        for (uint32_t m = 0; m < captured_mips; ++m) {
          uint32_t level = 0, mw = 0, mh = 0, md = 0, bpr = 0, bpi = 0;
          uint64_t slice_stride = 0;
          if (!compute_tex_mip_layout(spec, m, metal_mip, level, mw, mh, md, bpr, bpi, slice_stride)) break;
          for (uint32_t s = 0; s < spec.captured_slices; ++s) {
            uint64_t off = running_off + slice_stride * uint64_t(s);
            if (off + slice_stride > lt.pre_bytes.size()) break;
            if (first_slice + s >= total_slices) break;
            [lt.backing replaceRegion:MTLRegionMake3D(0, 0, 0, mw, mh, md)
                          mipmapLevel:level
                                slice:first_slice + s
                            withBytes:lt.pre_bytes.data() + off
                          bytesPerRow:bpr
                        bytesPerImage:(spec.backing_texture_type == MTLTextureType3D ? bpi : 0)];
          }
          running_off += slice_stride * uint64_t(spec.captured_slices);
        }
      }
    }

    MTLTextureSwizzleChannels swizzle = MTLTextureSwizzleChannelsMake(
        static_cast<MTLTextureSwizzle>(spec.view_swizzle[0]),
        static_cast<MTLTextureSwizzle>(spec.view_swizzle[1]),
        static_cast<MTLTextureSwizzle>(spec.view_swizzle[2]),
        static_cast<MTLTextureSwizzle>(spec.view_swizzle[3]));
    lt.view = [lt.backing newTextureViewWithPixelFormat:static_cast<MTLPixelFormat>(spec.view_pixel_format)
                                           textureType:static_cast<MTLTextureType>(spec.view_texture_type)
                                                levels:NSMakeRange(metal_mip, view_mips)
                                                slices:NSMakeRange(first_slice, view_slices)
                                               swizzle:swizzle];
    if (!lt.view) {
      err_out = "failed to create MTLTexture view for tex_" + std::to_string(spec.id);
      return false;
    }

    // Call useResource on BOTH backing texture and texture view!
    // Include writable null-texture sentinels in `used_rw` while gating golden/readback on `is_uav`.
    if (spec.is_uav || (spec.usage & MTLTextureUsageShaderWrite)) {
      scene.used_rw.push_back(lt.backing);
      scene.used_rw.push_back(lt.view);
    } else {
      scene.used_read.push_back(lt.backing);
      scene.used_read.push_back(lt.view);
    }
    if (spec.is_uav) {
      lt.has_golden = load_golden(bundle_dir, spec.golden_mode, spec.golden_file, lt.pre_bytes, lt.pre_bytes.size(),
                                  manifest.golden_pages, "tex_" + std::to_string(spec.id), lt.golden_bytes,
                                  lt.golden_note);
    }

    if (spec.has_heap_slot) {
      size_t off = size_t(spec.heap_slot) * sizeof(IRDescriptorTableEntry);
      IRDescriptorTableEntry entry{};
      entry.gpu_va = 0;
      entry.texture_view_id = lt.view.gpuResourceID._impl;
      entry.meta_lo = spec.meta_lo;
      entry.meta_hi = spec.meta_hi;
      std::memcpy(heap_bytes.data() + off, &entry, sizeof(entry));
    }
    scene.textures.push_back(std::move(lt));
  }

  // Allocate samplers & patch sampler_heap + static sampler tables.
  std::map<uint32_t, std::vector<std::pair<uint32_t, IRDescriptorTableEntry>>> static_tables;
  for (const auto &spec : manifest.samplers) {
    MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new];
    sd.minFilter = static_cast<MTLSamplerMinMagFilter>(spec.min_filter);
    sd.magFilter = static_cast<MTLSamplerMinMagFilter>(spec.mag_filter);
    sd.mipFilter = static_cast<MTLSamplerMipFilter>(spec.mip_filter);
    sd.sAddressMode = static_cast<MTLSamplerAddressMode>(spec.s_address_mode);
    sd.tAddressMode = static_cast<MTLSamplerAddressMode>(spec.t_address_mode);
    sd.rAddressMode = static_cast<MTLSamplerAddressMode>(spec.r_address_mode);
    sd.borderColor = static_cast<MTLSamplerBorderColor>(spec.border_color);
    sd.compareFunction = static_cast<MTLCompareFunction>(spec.compare_function);
    sd.lodMinClamp = spec.lod_min_clamp;
    sd.lodMaxClamp = spec.lod_max_clamp;
    sd.maxAnisotropy = std::max(1u, spec.max_anisotropy);
    sd.normalizedCoordinates = YES;
    sd.supportArgumentBuffers = YES;
    id<MTLSamplerState> state = [device newSamplerStateWithDescriptor:sd];
    if (!state) continue;
    scene.samplers.push_back(state);

    IRDescriptorTableEntry entry{};
    entry.gpu_va = state.gpuResourceID._impl;
    entry.texture_view_id = 0;
    entry.meta_lo = float_to_bits(spec.lod_bias);
    entry.meta_hi = 0;

    if (spec.binding_kind == "sampler_heap") {
      size_t off = size_t(spec.slot) * sizeof(IRDescriptorTableEntry);
      if (off + sizeof(entry) <= smp_heap_bytes.size()) {
        std::memcpy(smp_heap_bytes.data() + off, &entry, sizeof(entry));
      }
    } else if (spec.binding_kind == "static_table" && spec.has_top_offset) {
      static_tables[spec.top_offset].push_back({spec.slot, entry});
    }
  }

  for (const auto &kv : static_tables) {
    uint32_t top_off = kv.first;
    uint32_t max_slot = 0;
    for (const auto &p : kv.second) max_slot = std::max(max_slot, p.first + 1);
    std::vector<IRDescriptorTableEntry> tbl_entries(max_slot);
    std::memset(tbl_entries.data(), 0, tbl_entries.size() * sizeof(IRDescriptorTableEntry));
    for (const auto &p : kv.second) tbl_entries[p.first] = p.second;
    id<MTLBuffer> tbl = [device newBufferWithBytes:tbl_entries.data()
                                            length:tbl_entries.size() * sizeof(IRDescriptorTableEntry)
                                           options:MTLResourceStorageModeShared];
    scene.aux_tables.push_back(tbl);
    scene.used_read.push_back(tbl);
    if (size_t(top_off) + 8 <= top_bytes.size()) {
      uint64_t va = tbl.gpuAddress;
      std::memcpy(top_bytes.data() + top_off, &va, 8);
    }
  }

  scene.heap_buf = [device newBufferWithBytes:heap_bytes.data()
                                       length:heap_bytes.size()
                                      options:MTLResourceStorageModeShared];
  scene.sampler_heap_buf = [device newBufferWithBytes:smp_heap_bytes.data()
                                               length:smp_heap_bytes.size()
                                              options:MTLResourceStorageModeShared];

  // Patch SLOT_SAMPLER_HEAP (root SRV t241 in ROOT_CBV_SPACE=1) to point to replay's sampler_heap_buf.
  for (const auto &tle : manifest.top_level_layout) {
    if (tle.kind == "srv" && tle.space == 1u && tle.slot == 241u) {
      if (size_t(tle.offset) + 8 <= top_bytes.size() && scene.sampler_heap_buf) {
        uint64_t va = scene.sampler_heap_buf.gpuAddress;
        std::memcpy(top_bytes.data() + tle.offset, &va, 8);
      }
    }
  }

  scene.top_buf = [device newBufferWithBytes:top_bytes.data()
                                      length:top_bytes.size()
                                     options:MTLResourceStorageModeShared];
  return true;
}

static bool has_rw_uavs(const ReplayScene &scene) {
  for (const auto &b : scene.buffers) {
    if (b.spec.is_uav && b.init_copy) return true;
  }
  for (const auto &t : scene.textures) {
    if (t.spec.is_uav && t.init_staging) return true;
  }
  return false;
}

static bool has_rw_textures(const ReplayScene &scene) {
  for (const auto &t : scene.textures) {
    if (t.spec.is_uav && t.readback_staging) return true;
  }
  return false;
}

static void encode_reset_rw_uavs(id<MTLCommandBuffer> cb, const ReplayScene &scene) {
  if (!has_rw_uavs(scene)) return;

  id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
  for (const auto &b : scene.buffers) {
    if (b.spec.is_uav && b.init_copy) {
      [blit copyFromBuffer:b.init_copy sourceOffset:0 toBuffer:b.live destinationOffset:0 size:b.live.length];
    }
  }
  for (const auto &t : scene.textures) {
    if (t.spec.is_uav && t.init_staging) {
      uint32_t base_mip = compute_metal_mip(t.spec);
      uint32_t total_slices = backing_total_slices(t.spec.backing_texture_type, t.spec.backing_array_length);
      uint32_t first_slice = std::min<uint32_t>(t.spec.view_first_slice, total_slices - 1u);
      uint32_t captured_mips = std::min<uint32_t>(
          std::max(1u, t.spec.captured_mips),
          std::max(1u, t.spec.backing_mip_count) - base_mip);
      MTLBlitOption opt = depth_stencil_blit_option(t.spec);
      uint64_t running_off = 0;
      for (uint32_t m = 0; m < captured_mips; ++m) {
        uint32_t level = 0, mw = 0, mh = 0, md = 0, bpr = 0, bpi = 0;
        uint64_t slice_stride = 0;
        if (!compute_tex_mip_layout(t.spec, m, base_mip, level, mw, mh, md, bpr, bpi, slice_stride)) break;
        for (uint32_t s = 0; s < t.spec.captured_slices; ++s) {
          uint64_t off = running_off + slice_stride * uint64_t(s);
          if (off + slice_stride > t.init_staging.length) break;
          if (first_slice + s >= total_slices) break;
          [blit copyFromBuffer:t.init_staging
                  sourceOffset:off
             sourceBytesPerRow:bpr
           sourceBytesPerImage:(t.spec.backing_texture_type == MTLTextureType3D ? bpi : 0)
                    sourceSize:MTLSizeMake(mw, mh, md)
                     toTexture:t.backing
              destinationSlice:first_slice + s
              destinationLevel:level
             destinationOrigin:MTLOriginMake(0, 0, 0)
                       options:opt];
        }
        running_off += slice_stride * uint64_t(t.spec.captured_slices);
      }
    }
  }
  [blit endEncoding];
}

static void encode_readback_rw_textures(id<MTLCommandBuffer> cb, const ReplayScene &scene) {
  if (!has_rw_textures(scene)) return;
  id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
  for (const auto &t : scene.textures) {
    if (!t.spec.is_uav || !t.readback_staging) continue;
    uint32_t base_mip = compute_metal_mip(t.spec);
    uint32_t total_slices = backing_total_slices(t.spec.backing_texture_type, t.spec.backing_array_length);
    uint32_t first_slice = std::min<uint32_t>(t.spec.view_first_slice, total_slices - 1u);
    uint32_t captured_mips = std::min<uint32_t>(
        std::max(1u, t.spec.captured_mips),
        std::max(1u, t.spec.backing_mip_count) - base_mip);
    MTLBlitOption opt = depth_stencil_blit_option(t.spec);
    uint64_t running_off = 0;
    for (uint32_t m = 0; m < captured_mips; ++m) {
      uint32_t level = 0, mw = 0, mh = 0, md = 0, bpr = 0, bpi = 0;
      uint64_t slice_stride = 0;
      if (!compute_tex_mip_layout(t.spec, m, base_mip, level, mw, mh, md, bpr, bpi, slice_stride)) break;
      for (uint32_t s = 0; s < t.spec.captured_slices; ++s) {
        uint64_t off = running_off + slice_stride * uint64_t(s);
        if (off + slice_stride > t.readback_staging.length) break;
        if (first_slice + s >= total_slices) break;
        [blit copyFromTexture:t.backing
                  sourceSlice:first_slice + s
                  sourceLevel:level
                 sourceOrigin:MTLOriginMake(0, 0, 0)
                   sourceSize:MTLSizeMake(mw, mh, md)
                     toBuffer:t.readback_staging
            destinationOffset:off
       destinationBytesPerRow:bpr
     destinationBytesPerImage:(t.spec.backing_texture_type == MTLTextureType3D ? bpi : 0)
                      options:opt];
      }
      running_off += slice_stride * uint64_t(t.spec.captured_slices);
    }
  }
  [blit endEncoding];
}

struct TimestampHarness {
  id<MTLCounterSampleBuffer> sample_buf = nil;
  double gpu_tick_to_us = 0.001; // default: 1 tick = 1 ns -> 0.001 us
  bool available = false;

  void init(id<MTLDevice> device) {
    id<MTLCounterSet> ts_set = nil;
    for (id<MTLCounterSet> cs in device.counterSets) {
      if ([cs.name isEqualToString:MTLCommonCounterSetTimestamp]) {
        ts_set = cs;
        break;
      }
    }
    if (!ts_set) return;
    MTLCounterSampleBufferDescriptor *desc = [MTLCounterSampleBufferDescriptor new];
    desc.counterSet = ts_set;
    desc.sampleCount = 2;
    desc.storageMode = MTLStorageModeShared;
    desc.label = @"shader_replay_timestamps";
    sample_buf = [device newCounterSampleBufferWithDescriptor:desc error:nil];
    if (!sample_buf) return;

    // Calibrate GPU timestamp domain against CPU timestamp nanoseconds.
    MTLTimestamp cpu0 = 0, gpu0 = 0, cpu1 = 0, gpu1 = 0;
    [device sampleTimestamps:&cpu0 gpuTimestamp:&gpu0];
    usleep(2000);
    [device sampleTimestamps:&cpu1 gpuTimestamp:&gpu1];
    if (cpu1 > cpu0 && gpu1 > gpu0) {
      double cpu_ns = double(cpu1 - cpu0);
      double gpu_ticks = double(gpu1 - gpu0);
      gpu_tick_to_us = (cpu_ns / gpu_ticks) * 1e-3;
    }
    available = true;
  }
};

static bool run_one_dispatch(
    id<MTLCommandQueue> queue,
    const ReplayScene &scene,
    id<MTLComputePipelineState> pso,
    const TimestampHarness &ts,
    bool readback_textures,
    bool &used_hw_counter,
    double &elapsed_us,
    std::string &err_out) {
  used_hw_counter = false;
  elapsed_us = 0.0;
  @autoreleasepool {
    // 1. Put RW UAV reset blit in its own separate command buffer so GPUStartTime/GPUEndTime
    // fallback timing on the compute CB never includes reset-blit overhead.
    if (has_rw_uavs(scene)) {
      id<MTLCommandBuffer> reset_cb = [queue commandBuffer];
      encode_reset_rw_uavs(reset_cb, scene);
      [reset_cb commit];
      [reset_cb waitUntilCompleted];
      if (!check_cb_status(reset_cb, "reset_rw_uavs", err_out)) return false;
    }

    // 2. Zero-grid indirect dispatch: skip dispatch cleanly rather than forcing 1x1x1.
    if (scene.manifest.grid[0] == 0 || scene.manifest.grid[1] == 0 || scene.manifest.grid[2] == 0) {
      if (readback_textures && has_rw_textures(scene)) {
        id<MTLCommandBuffer> rb_cb = [queue commandBuffer];
        encode_readback_rw_textures(rb_cb, scene);
        [rb_cb commit];
        [rb_cb waitUntilCompleted];
        if (!check_cb_status(rb_cb, "readback_rw_textures", err_out)) return false;
      }
      return true;
    }

    // 3. Dedicated timed compute command buffer.
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    MTLComputePassDescriptor *pass_desc = [MTLComputePassDescriptor computePassDescriptor];
    if (ts.available && ts.sample_buf) {
      pass_desc.sampleBufferAttachments[0].sampleBuffer = ts.sample_buf;
      pass_desc.sampleBufferAttachments[0].startOfEncoderSampleIndex = 0;
      pass_desc.sampleBufferAttachments[0].endOfEncoderSampleIndex = 1;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDescriptor:pass_desc];
    [enc setComputePipelineState:pso];
    [enc setBuffer:scene.heap_buf offset:0 atIndex:0];
    [enc setBuffer:scene.sampler_heap_buf offset:0 atIndex:1];
    [enc setBuffer:scene.top_buf offset:0 atIndex:2];

    for (id<MTLResource> r : scene.used_read) {
      [enc useResource:r usage:MTLResourceUsageRead];
    }
    for (id<MTLResource> r : scene.used_rw) {
      [enc useResource:r usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];
    }

    MTLSize grid = MTLSizeMake(scene.manifest.grid[0],
                               scene.manifest.grid[1],
                               scene.manifest.grid[2]);
    MTLSize tg = MTLSizeMake(std::max(1u, scene.manifest.threadgroup[0]),
                             std::max(1u, scene.manifest.threadgroup[1]),
                             std::max(1u, scene.manifest.threadgroup[2]));
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    [enc endEncoding];

    [cb commit];
    [cb waitUntilCompleted];
    if (!check_cb_status(cb, "compute_dispatch", err_out)) return false;

    if (ts.available && ts.sample_buf) {
      NSData *resolved = [ts.sample_buf resolveCounterRange:NSMakeRange(0, 2)];
      if (resolved && resolved.length >= 2 * sizeof(MTLCounterResultTimestamp)) {
        const auto *vals = reinterpret_cast<const MTLCounterResultTimestamp *>(resolved.bytes);
        if (vals[0].timestamp != MTLCounterErrorValue &&
            vals[1].timestamp != MTLCounterErrorValue &&
            vals[1].timestamp >= vals[0].timestamp) {
          used_hw_counter = true;
          elapsed_us = double(vals[1].timestamp - vals[0].timestamp) * ts.gpu_tick_to_us;
        }
      }
    }
    if (!used_hw_counter) {
      double dt_s = cb.GPUEndTime - cb.GPUStartTime;
      elapsed_us = (dt_s > 0.0) ? (dt_s * 1e6) : 0.0;
    }

    // 4. Separate readback CB when capturing UAV textures on iter 0.
    if (readback_textures && has_rw_textures(scene)) {
      id<MTLCommandBuffer> rb_cb = [queue commandBuffer];
      encode_readback_rw_textures(rb_cb, scene);
      [rb_cb commit];
      [rb_cb waitUntilCompleted];
      if (!check_cb_status(rb_cb, "readback_rw_textures", err_out)) return false;
    }
    return true;
  }
}

static TimingStats summarize_samples(std::vector<double> samples, bool used_hw) {
  TimingStats st;
  st.used_hw_counters = used_hw;
  if (samples.empty()) return st;
  std::sort(samples.begin(), samples.end());
  st.min_us = samples.front();
  st.p50_us = samples[samples.size() / 2];
  size_t p90_idx = static_cast<size_t>(std::floor(0.90 * double(samples.size() - 1)));
  st.p90_us = samples[p90_idx];
  return st;
}

struct CapturedOutputs {
  std::map<uint32_t, std::vector<uint8_t>> buffers;
  std::map<uint32_t, std::vector<uint8_t>> textures;
};

static CapturedOutputs snapshot_uav_outputs(const ReplayScene &scene) {
  CapturedOutputs out;
  for (const auto &b : scene.buffers) {
    if (!b.spec.is_uav) continue;
    const uint8_t *ptr = static_cast<const uint8_t *>(b.live.contents);
    size_t snap_len = (b.logical_len > 0) ? std::min<size_t>(b.logical_len, b.live.length) : b.live.length;
    out.buffers[b.spec.id] = std::vector<uint8_t>(ptr, ptr + snap_len);
  }
  for (const auto &t : scene.textures) {
    if (!t.spec.is_uav || !t.readback_staging) continue;
    const uint8_t *ptr = static_cast<const uint8_t *>(t.readback_staging.contents);
    out.textures[t.spec.id] = std::vector<uint8_t>(ptr, ptr + t.readback_staging.length);
  }
  return out;
}

static std::string resolve_shader_file_for_hash(const std::string &path_or_dir, const std::string &hash) {
  if (path_or_dir.empty()) return "";
  if (!is_directory(path_or_dir)) return path_or_dir;
  const char *exts[] = {".vmsl", ".dmsl.metallib", ".metallib", ".vmsc", ".metal", ".msl"};
  for (const char *ext : exts) {
    std::string full = path_or_dir + "/" + hash + ext;
    if (file_exists(full)) return full;
    if (hash.size() > 8) {
      std::string short_full = path_or_dir + "/" + hash.substr(0, 8) + ext;
      if (file_exists(short_full)) return short_full;
    }
  }
  return "";
}

// The library of a pair side's `raw` bytes: a source side with the exact compile options the
// runtime used (manifest `compile_options`), anything else by its bytes.
static id<MTLLibrary> load_side_library(id<MTLDevice> device, const std::vector<uint8_t> &raw,
                                        const std::string &hint, const CompilePlan &plan, std::string &err_out) {
  if (!plan.present) return load_library_from_bytes(device, raw, hint, err_out);
  NSString *src = [[NSString alloc] initWithBytes:raw.data() length:raw.size() encoding:NSUTF8StringEncoding];
  if (!src) {
    err_out = "source side is not UTF-8: " + hint;
    return nil;
  }
  MTLCompileOptions *opts = [MTLCompileOptions new];
  opts.languageVersion = static_cast<MTLLanguageVersion>(plan.metal_language_version());
  if (plan.fast_math_enabled != "default") {
    err_out = "unsupported fast_math_enabled " + plan.fast_math_enabled + " (the runtime leaves it default)";
    return nil;
  }
  if (plan.math_mode != "default") {
    err_out = "unsupported math_mode " + plan.math_mode + " (the runtime leaves it default)";
    return nil;
  }
  if (!plan.preprocessor_macros.empty()) {
    NSMutableDictionary<NSString *, NSObject *> *macros = [NSMutableDictionary new];
    for (const auto &kv : plan.preprocessor_macros) {
      macros[[NSString stringWithUTF8String:kv.first.c_str()]] = [NSString stringWithUTF8String:kv.second.c_str()];
    }
    opts.preprocessorMacros = macros;
  }
  NSError *nserr = nil;
  id<MTLLibrary> lib = [device newLibraryWithSource:src options:opts error:&nserr];
  if (!lib) {
    err_out = "source side compile failed (" + hint + "): " +
              std::string(nserr ? nserr.localizedDescription.UTF8String : "unknown");
  }
  return lib;
}

static bool replay_one_bundle(
    id<MTLDevice> device,
    id<MTLCommandQueue> queue,
    const TimestampHarness &ts,
    const std::string &bundle_dir,
    const CliOptions &opts,
    ShaderReport &report,
    std::string &err_out) {
  BundleManifest manifest;
  if (!load_manifest(bundle_dir, manifest, err_out)) return false;

  report.hash = manifest.shader_hash;
  report.stage = manifest.stage;
  report.bundle_dir = bundle_dir;

  // Reject truncated or non-replayable bundles loudly unless --allow-incomplete is explicitly set.
  if (!opts.allow_incomplete && (manifest.truncated_by_budget || !manifest.replayable)) {
    std::ostringstream oss;
    oss << "bundle is incomplete/non-replayable (truncated_by_budget="
        << (manifest.truncated_by_budget ? "true" : "false")
        << ", replayable=" << (manifest.replayable ? "true" : "false");
    if (!manifest.unresolved_roots.empty()) {
      oss << ", unresolved_roots=[";
      for (size_t i = 0; i < manifest.unresolved_roots.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << manifest.unresolved_roots[i];
      }
      oss << "]";
    }
    if (!manifest.skipped_slots.empty()) {
      oss << ", skipped_slots=" << manifest.skipped_slots.size();
    }
    oss << "); pass --allow-incomplete to override for debugging";
    err_out = oss.str();
    return false;
  }

  // The pair: MSC's metallib and the Direct MSL candidate the capture kept, unless
  // --baseline/--candidate/--msl name a side (by-hash directories for manual runs).
  PairPlan pair;
  {
    std::vector<uint8_t> text;
    if (!read_file_bytes(bundle_dir + "/manifest.json", text) ||
        !parse_pair(std::string(text.begin(), text.end()), pair, err_out)) {
      if (err_out.empty()) err_out = "failed to read manifest.json";
      return false;
    }
  }
  const bool explicit_base = !opts.baseline_path.empty() || !opts.msl_path.empty();
  const bool explicit_cand = !opts.candidate_path.empty() || !opts.msl_path.empty();
  const ShaderChoice choice = choose_shaders(pair, explicit_base, explicit_cand);
  report.pair_source = pair.present ? (explicit_base || explicit_cand ? "pair+explicit" : "pair") : "explicit";
  report.baseline_kind = choice.base_from_pair ? choice.base.kind : "explicit";
  report.candidate_kind = choice.cand_from_pair ? choice.cand.kind : "explicit";
  report.pso_sides_differ = choice.pso_sides_differ;
  if (!choice.no_pair_reason.empty()) {
    BundleFacts facts;
    facts.no_pair_reason = choice.no_pair_reason;
    report.verdict = bundle_verdict(facts);
    report.verify.pass = false;
    report.verify.status = report.verdict.status;
    report.verify.failure_detail = report.verdict.detail;
    return true;
  }

  auto explicit_file = [&](const char *side, const std::string &path, std::string &file) {
    if (!opts.msl_path.empty() && path.empty()) {
      file = opts.msl_path;
      return true;
    }
    file = resolve_shader_file_for_hash(path, manifest.shader_hash);
    if (file.empty()) err_out = std::string(side) + " shader not found for hash " + manifest.shader_hash + " in " + path;
    return !file.empty();
  };
  std::string base_file, cand_file;
  if (choice.base_from_pair) {
    base_file = bundle_dir + "/" + choice.base.file;
  } else if (!explicit_file("baseline", opts.baseline_path, base_file)) {
    return false;
  }
  if (choice.cand_from_pair) {
    cand_file = bundle_dir + "/" + choice.cand.file;
  } else if (!explicit_file("candidate", opts.candidate_path, cand_file)) {
    return false;
  }
  auto entry_of = [&](bool from_pair, const PairSidePlan &side) {
    if (!opts.entry_override.empty()) return opts.entry_override;
    return from_pair ? side.entry : manifest.entry_point;
  };
  // One descriptor for both sides (the pair's baseline fields, else the manifest threadgroup);
  // --tg-cap caps both alike.
  PsoParams pso = pair.present ? choice.pso : pso_for_threadgroup(manifest.threadgroup, opts.tg_cap);
  if (pair.present && opts.tg_cap) pso.max_total_threads = pso_for_threadgroup(manifest.threadgroup, true).max_total_threads;
  report.pso_max_total_threads = pso.max_total_threads;

  auto build_side = [&](const char *side, const std::string &file, bool from_pair, const PairSidePlan &plan,
                        PipelineInfo &pipe) -> bool {
    std::vector<uint8_t> raw;
    if (!read_file_bytes(file, raw)) {
      err_out = std::string("failed to read ") + side + " shader: " + file;
      return false;
    }
    const CompilePlan no_plan;
    id<MTLLibrary> lib = load_side_library(device, raw, file, from_pair ? plan.compile : no_plan, err_out);
    if (!lib) return false;
    return build_pipeline(device, lib, entry_of(from_pair, plan), pso, pipe, err_out);
  };
  PipelineInfo cand_pipe, base_pipe;
  if (!build_side("candidate", cand_file, choice.cand_from_pair, choice.cand, cand_pipe)) return false;
  if (base_file == cand_file && entry_of(choice.base_from_pair, choice.base) == entry_of(choice.cand_from_pair, choice.cand)) {
    base_pipe = cand_pipe;
  } else if (!build_side("baseline", base_file, choice.base_from_pair, choice.base, base_pipe)) {
    return false;
  }

  ReplayScene scene;
  if (!build_scene(device, queue, bundle_dir, manifest, scene, err_out)) return false;

  // Iteration 0 on fresh inputs: the baseline, then the candidate (spec §2). The candidate is
  // judged against the baseline by each output's class (§1); a golden only checks that the
  // side the game ran reproduces under replay.
  BundleFacts facts;
  facts.allow_incomplete = manifest.truncated_by_budget || !manifest.replayable;
  facts.typed_skip = scene.typed_skip;
  bool dummy_hw = false;
  double dummy_us = 0.0;
  CapturedOutputs base_out, base_again;
  {
    // A/A: the baseline twice on fresh inputs. An output it changes only in order is an
    // append/atomic output (judged as a multiset), one it changes in value is unjudgeable.
    std::string run_err;
    if (!run_one_dispatch(queue, scene, base_pipe.pso, ts, true, dummy_hw, dummy_us, run_err)) {
      facts.baseline_error = "baseline dispatch failed: " + run_err;
    } else {
      base_out = snapshot_uav_outputs(scene);
      if (!run_one_dispatch(queue, scene, base_pipe.pso, ts, true, dummy_hw, dummy_us, run_err)) {
        facts.baseline_error = "baseline A/A dispatch failed: " + run_err;
      } else {
        base_again = snapshot_uav_outputs(scene);
      }
    }
  }
  CapturedOutputs cand_out;
  if (facts.baseline_error.empty()) {
    std::string run_err;
    if (!run_one_dispatch(queue, scene, cand_pipe.pso, ts, true, dummy_hw, dummy_us, run_err)) {
      facts.candidate_error = "candidate dispatch failed: " + run_err;
    } else {
      cand_out = snapshot_uav_outputs(scene);
    }
  }

  const FpProfile fp = choice.fp;
  // The golden is the output of the side the game ran.
  const bool executed_candidate = pair.present && pair.executed == "candidate";
  Tolerance bitwise = opts.tolerance;
  bitwise.mode = VerifyMode::Exact;
  const bool ran = facts.baseline_error.empty() && facts.candidate_error.empty();
  auto add_output = [&](const std::string &label, const ResourceClass &cls, bool has_golden,
                        const std::string &golden_note, const std::vector<uint8_t> &golden,
                        const std::vector<uint8_t> *base, const std::vector<uint8_t> *base2,
                        const std::vector<uint8_t> &cand) {
    facts.uav_outputs += 1;
    if (!has_golden) facts.missing_golden.push_back(golden_note.empty() ? label : golden_note);
    if (!ran) return;
    const std::vector<uint8_t> *expected = base ? base : (has_golden ? &golden : nullptr);
    AaOutcome aa = AaOutcome::Deterministic;
    if (base && base2) {
      aa = base->size() == base2->size() ? compare_aa(cls, base->data(), base2->data(), base->size()) : AaOutcome::Unstable;
    }
    if (expected) {
      if (expected->size() != cand.size() || cand.empty()) {
        ResourceResult r;
        r.label = label;
        r.status = "FAIL";
        r.reason = "size";
        r.detail = label + " size mismatch (expected=" + std::to_string(expected->size()) +
                   "B, actual=" + std::to_string(cand.size()) + "B)";
        facts.resources.push_back(r);
      } else {
        facts.resources.push_back(
            judge_output(label, cls, aa, expected->data(), cand.data(), cand.size(), opts.tolerance, fp));
      }
    }
    if (has_golden) {
      const std::vector<uint8_t> &executed = (base && !executed_candidate) ? *base : cand;
      const bool reproduced =
          executed.size() == golden.size() &&
          (aa == AaOutcome::OrderOnly
               ? !compare_multiset(label, cls, golden.data(), executed.data(), golden.size()).failed()
               : !compare_resource(label, cls, golden.data(), executed.data(), golden.size(), bitwise).failed());
      if (aa != AaOutcome::Unstable && !reproduced) {
        facts.golden_mismatch.push_back(label);
      }
    }
  };
  for (const auto &b : scene.buffers) {
    if (!b.spec.is_uav) continue;
    add_output("buf_" + std::to_string(b.spec.id),
               class_of_buffer(b.spec.element_hint, b.spec.has_typed_format, b.spec.typed_pixel_format), b.has_golden,
               b.golden_note, b.golden_bytes, &base_out.buffers[b.spec.id],
               &base_again.buffers[b.spec.id], cand_out.buffers[b.spec.id]);
  }
  for (const auto &t : scene.textures) {
    if (!t.spec.is_uav) continue;
    add_output("tex_" + std::to_string(t.spec.id), class_of_texture(t.spec.view_pixel_format), t.has_golden,
               t.golden_note, t.golden_bytes, &base_out.textures[t.spec.id],
               &base_again.textures[t.spec.id], cand_out.textures[t.spec.id]);
  }
  report.verdict = bundle_verdict(facts);
  report.resources = facts.resources;
  for (const auto &r : facts.resources) fold(report.verify, r);
  report.verify.pass = report.verdict.verdict == "PASS";
  report.verify.status = report.verdict.status;
  report.verify.failure_detail = report.verdict.detail;
  if (!ran) return true;

  // Warmup, then interleaved A/B timing (A B A B ...) against thermal and clock drift. A
  // failure here leaves the verdict as judged above and is reported beside it.
  std::vector<double> base_samples, cand_samples;
  bool base_hw = false, cand_hw = false;
  auto timed = [&](const char *side, id<MTLComputePipelineState> pso, bool keep, std::vector<double> &samples,
                   bool &used_hw) {
    bool hw = false;
    double us = 0.0;
    std::string run_err;
    if (!run_one_dispatch(queue, scene, pso, ts, false, hw, us, run_err)) {
      report.timing_error = std::string(side) + " timing dispatch failed: " + run_err;
      return false;
    }
    if (keep) {
      samples.push_back(us);
      used_hw |= hw;
    }
    return true;
  };
  for (int i = 0; i < opts.warmup + opts.iters; ++i) {
    const bool keep = i >= opts.warmup;
    if (!timed("baseline", base_pipe.pso, keep, base_samples, base_hw) ||
        !timed("candidate", cand_pipe.pso, keep, cand_samples, cand_hw)) {
      break;
    }
  }

  report.base_agx_bytes = base_pipe.agx_bytes;
  report.cand_agx_bytes = cand_pipe.agx_bytes;
  report.max_tg = cand_pipe.max_total_threads;
  report.exec_width = cand_pipe.thread_exec_width;
  report.static_tg_mem = cand_pipe.static_tg_mem_bytes;
  report.base_time = summarize_samples(base_samples, base_hw);
  report.cand_time = summarize_samples(cand_samples, cand_hw);
  if (report.cand_time.p50_us > 0.0) {
    report.speedup = report.base_time.p50_us / report.cand_time.p50_us;
  } else {
    report.speedup = 1.0;
  }
  return true;
}

// ============================================================================
// Built-in Real-GPU Metal Self-Test (--selftest)
// ============================================================================

static int run_selftest(id<MTLDevice> device, id<MTLCommandQueue> queue, const TimestampHarness &ts, const CliOptions &opts) {
  std::printf("[selftest] GPU: %s (hw_timestamp_counters=%s)\n",
              device.name.UTF8String,
              ts.available ? "yes" : "fallback");

  // Synthetic MetalVI-ABI compute kernels reading buffer(0) heap (IRDescriptorTableEntry).
  // Slot 0: RW integer UAV (uint32[256])
  // Slot 1: RW float UAV (float[256])
  const char *kBaseKernel = R"MSL(
#include <metal_stdlib>
using namespace metal;
struct VEntry { device uchar* va; uchar _pad[8]; uint meta_lo; uint meta_hi; };
kernel void vm_main(
    constant uchar* res [[buffer(0)]],
    constant uchar* smp [[buffer(1)]],
    constant uchar* top [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  (void)smp; (void)top;
  if (tid >= 256u) return;
  constant VEntry* e0 = (constant VEntry*)(res + 0ul * 24ul);
  constant VEntry* e1 = (constant VEntry*)(res + 1ul * 24ul);
  device uint* u_buf = (device uint*)e0->va;
  device float* f_buf = (device float*)e1->va;
  u_buf[tid] = u_buf[tid] + 1u;
  f_buf[tid] = f_buf[tid] * 1.5f + 0.25f;
}
)MSL";

  const char *kBitFlipKernel = R"MSL(
#include <metal_stdlib>
using namespace metal;
struct VEntry { device uchar* va; uchar _pad[8]; uint meta_lo; uint meta_hi; };
kernel void vm_main(
    constant uchar* res [[buffer(0)]],
    constant uchar* smp [[buffer(1)]],
    constant uchar* top [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  (void)smp; (void)top;
  if (tid >= 256u) return;
  constant VEntry* e0 = (constant VEntry*)(res + 0ul * 24ul);
  constant VEntry* e1 = (constant VEntry*)(res + 1ul * 24ul);
  device uint* u_buf = (device uint*)e0->va;
  device float* f_buf = (device float*)e1->va;
  uint v = u_buf[tid] + 1u;
  if (tid == 17u) v ^= 1u; // 1-bit flip
  u_buf[tid] = v;
  f_buf[tid] = f_buf[tid] * 1.5f + 0.25f;
}
)MSL";

  const char *kNanKernel = R"MSL(
#include <metal_stdlib>
using namespace metal;
struct VEntry { device uchar* va; uchar _pad[8]; uint meta_lo; uint meta_hi; };
kernel void vm_main(
    constant uchar* res [[buffer(0)]],
    constant uchar* smp [[buffer(1)]],
    constant uchar* top [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  (void)smp; (void)top;
  if (tid >= 256u) return;
  constant VEntry* e0 = (constant VEntry*)(res + 0ul * 24ul);
  constant VEntry* e1 = (constant VEntry*)(res + 1ul * 24ul);
  device uint* u_buf = (device uint*)e0->va;
  device float* f_buf = (device float*)e1->va;
  u_buf[tid] = u_buf[tid] + 1u;
  float r = f_buf[tid] * 1.5f + 0.25f;
  if (tid == 5u) r = as_type<float>(0x7fc00000u); // injected NaN
  f_buf[tid] = r;
}
)MSL";

  const char *kUlpDriftKernel = R"MSL(
#include <metal_stdlib>
using namespace metal;
struct VEntry { device uchar* va; uchar _pad[8]; uint meta_lo; uint meta_hi; };
kernel void vm_main(
    constant uchar* res [[buffer(0)]],
    constant uchar* smp [[buffer(1)]],
    constant uchar* top [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  (void)smp; (void)top;
  if (tid >= 256u) return;
  constant VEntry* e0 = (constant VEntry*)(res + 0ul * 24ul);
  constant VEntry* e1 = (constant VEntry*)(res + 1ul * 24ul);
  device uint* u_buf = (device uint*)e0->va;
  device float* f_buf = (device float*)e1->va;
  u_buf[tid] = u_buf[tid] + 1u;
  float r = f_buf[tid] * 1.5f + 0.25f;
  if (tid == 9u) r = as_type<float>(as_type<uint>(r) + 5u); // +5 ULP drift
  f_buf[tid] = r;
}
)MSL";

  auto compile_src = [&](const char *src, PipelineInfo &pi) -> bool {
    std::string err;
    std::vector<uint8_t> bytes(src, src + std::strlen(src));
    id<MTLLibrary> lib = load_library_from_bytes(device, bytes, "<selftest>", err);
    if (!lib) {
      std::fprintf(stderr, "[selftest] compile error: %s\n", err.c_str());
      return false;
    }
    uint32_t tg[3] = {64, 1, 1};
    if (!build_pipeline(device, lib, "vm_main", pso_for_threadgroup(tg, false), pi, err)) {
      std::fprintf(stderr, "[selftest] pipeline error: %s\n", err.c_str());
      return false;
    }
    return true;
  };

  PipelineInfo p_base, p_bitflip, p_nan, p_ulp;
  if (!compile_src(kBaseKernel, p_base) || !compile_src(kBitFlipKernel, p_bitflip) ||
      !compile_src(kNanKernel, p_nan) || !compile_src(kUlpDriftKernel, p_ulp)) {
    return 1;
  }

  // Build synthetic ReplayScene in memory with 2 RW UAV buffers.
  ReplayScene scene;
  scene.manifest.shader_hash = "selftest00000001";
  scene.manifest.threadgroup[0] = 64;
  scene.manifest.threadgroup[1] = 1;
  scene.manifest.threadgroup[2] = 1;
  scene.manifest.grid[0] = 4;
  scene.manifest.grid[1] = 1;
  scene.manifest.grid[2] = 1;

  std::vector<uint32_t> init_u(256);
  std::vector<float> init_f(256);
  for (uint32_t i = 0; i < 256; ++i) {
    init_u[i] = 1000u + i;
    init_f[i] = float(i) * 0.125f + 1.0f;
  }

  LiveBuffer lb0;
  lb0.spec.id = 0;
  lb0.spec.is_uav = true;
  lb0.spec.element_hint = "u32";
  lb0.live = [device newBufferWithBytes:init_u.data() length:1024 options:MTLResourceStorageModeShared];
  lb0.init_copy = [device newBufferWithBytes:init_u.data() length:1024 options:MTLResourceStorageModeShared];
  scene.used_rw.push_back(lb0.live);

  LiveBuffer lb1;
  lb1.spec.id = 1;
  lb1.spec.is_uav = true;
  lb1.spec.element_hint = "f32";
  lb1.live = [device newBufferWithBytes:init_f.data() length:1024 options:MTLResourceStorageModeShared];
  lb1.init_copy = [device newBufferWithBytes:init_f.data() length:1024 options:MTLResourceStorageModeShared];
  scene.used_rw.push_back(lb1.live);

  IRDescriptorTableEntry heap_entries[2] = {};
  heap_entries[0].gpu_va = lb0.live.gpuAddress;
  heap_entries[0].meta_lo = 1024;
  heap_entries[1].gpu_va = lb1.live.gpuAddress;
  heap_entries[1].meta_lo = 1024;

  scene.heap_buf = [device newBufferWithBytes:heap_entries length:sizeof(heap_entries) options:MTLResourceStorageModeShared];
  uint8_t zeros[24] = {};
  scene.sampler_heap_buf = [device newBufferWithBytes:zeros length:24 options:MTLResourceStorageModeShared];
  scene.top_buf = [device newBufferWithBytes:zeros length:24 options:MTLResourceStorageModeShared];
  scene.buffers.push_back(std::move(lb0));
  scene.buffers.push_back(std::move(lb1));

  bool hw = false;
  double dt_us = 0.0;
  std::string run_err;
  // Run baseline once to get golden outputs.
  if (!run_one_dispatch(queue, scene, p_base.pso, ts, false, hw, dt_us, run_err)) {
    std::fprintf(stderr, "[selftest] FAIL baseline dispatch: %s\n", run_err.c_str());
    return 1;
  }
  CapturedOutputs golden = snapshot_uav_outputs(scene);

  // Check 1: Identical candidate -> VERIFY PASS: 0 bit diffs.
  if (!run_one_dispatch(queue, scene, p_base.pso, ts, false, hw, dt_us, run_err)) {
    std::fprintf(stderr, "[selftest] FAIL check 1 dispatch: %s\n", run_err.c_str());
    return 1;
  }
  CapturedOutputs same = snapshot_uav_outputs(scene);
  const ResourceClass u32_cls = class_of_buffer("u32", false, 0), f32_cls = class_of_buffer("f32", false, 0);
  const Tolerance spec_tol;
  VerifyStats v_same;
  fold(v_same, compare_resource("buf_0", u32_cls, golden.buffers[0].data(), same.buffers[0].data(), 1024, spec_tol));
  fold(v_same, compare_resource("buf_1", f32_cls, golden.buffers[1].data(), same.buffers[1].data(), 1024, spec_tol));
  if (!v_same.pass || v_same.bit_diffs != 0 || v_same.compared_resources != 2 || v_same.compared_bytes != 2048) {
    std::fprintf(stderr, "[selftest] FAIL check 1 (identical): bit_diffs=%llu %s\n",
                 static_cast<unsigned long long>(v_same.bit_diffs), v_same.failure_detail.c_str());
    return 1;
  }
  std::printf("[selftest] 1/5 identical candidate: VERIFY PASS: 0 bit diffs (agx_bytes=%llu, max_tg=%u)\n",
              static_cast<unsigned long long>(p_base.agx_bytes), p_base.max_total_threads);

  // Check 2: 1-bit flipped integer output -> VERIFY FAIL.
  if (!run_one_dispatch(queue, scene, p_bitflip.pso, ts, false, hw, dt_us, run_err)) {
    std::fprintf(stderr, "[selftest] FAIL check 2 dispatch: %s\n", run_err.c_str());
    return 1;
  }
  CapturedOutputs bf = snapshot_uav_outputs(scene);
  VerifyStats v_bf;
  fold(v_bf, compare_resource("buf_0", u32_cls, golden.buffers[0].data(), bf.buffers[0].data(), 1024, spec_tol));
  if (opts.selftest_expect_fail == "bit") {
    std::fprintf(stderr, "VERIFY FAIL: %s\n", v_bf.failure_detail.c_str());
    return v_bf.pass ? 0 : 1;
  }
  if (v_bf.pass || v_bf.bit_diffs != 1) {
    std::fprintf(stderr, "[selftest] FAIL check 2 (1-bit flip): expected fail with 1 bit diff, got pass=%d bits=%llu\n",
                 int(v_bf.pass), static_cast<unsigned long long>(v_bf.bit_diffs));
    return 1;
  }
  std::printf("[selftest] 2/5 1-bit flipped int UAV: VERIFY FAIL detected cleanly (bit_diffs=1)\n");

  // Check 3a: Injected NaN -> VERIFY FAIL.
  if (!run_one_dispatch(queue, scene, p_nan.pso, ts, false, hw, dt_us, run_err)) {
    std::fprintf(stderr, "[selftest] FAIL check 3a dispatch: %s\n", run_err.c_str());
    return 1;
  }
  CapturedOutputs nan_out = snapshot_uav_outputs(scene);
  VerifyStats v_nan;
  fold(v_nan, compare_resource("buf_1", f32_cls, golden.buffers[1].data(), nan_out.buffers[1].data(), 1024, spec_tol));
  if (opts.selftest_expect_fail == "nan") {
    std::fprintf(stderr, "VERIFY FAIL: %s\n", v_nan.failure_detail.c_str());
    return v_nan.pass ? 0 : 1;
  }
  if (v_nan.pass || v_nan.new_nan_inf != 1) {
    std::fprintf(stderr, "[selftest] FAIL check 3a (injected NaN): expected fail with new_nan_inf=1\n");
    return 1;
  }

  // Check 3b: >ULP float drift (+5 ULP > 2) -> VERIFY FAIL.
  if (!run_one_dispatch(queue, scene, p_ulp.pso, ts, false, hw, dt_us, run_err)) {
    std::fprintf(stderr, "[selftest] FAIL check 3b dispatch: %s\n", run_err.c_str());
    return 1;
  }
  CapturedOutputs ulp_out = snapshot_uav_outputs(scene);
  VerifyStats v_ulp;
  // tid 9 lands on 3.4375: +5 ULP there is 1.2e-6, past both f32 element thresholds.
  fold(v_ulp, compare_resource("buf_1", f32_cls, golden.buffers[1].data(), ulp_out.buffers[1].data(), 1024, spec_tol));
  if (opts.selftest_expect_fail == "ulp") {
    std::fprintf(stderr, "VERIFY FAIL: %s\n", v_ulp.failure_detail.c_str());
    return v_ulp.pass ? 0 : 1;
  }
  if (v_ulp.pass || v_ulp.max_ulp != 5) {
    std::fprintf(stderr, "[selftest] FAIL check 3b (>ULP drift): expected fail with max_ulp=5, got pass=%d ulp=%u\n",
                 int(v_ulp.pass), v_ulp.max_ulp);
    return 1;
  }
  std::printf("[selftest] 3/5 injected NaN & +5 ULP drift: VERIFY FAIL detected cleanly (nan=1, max_ulp=5)\n");

  // Check 4: In-place RW buffer reset between timed iterations.
  std::vector<double> times;
  for (int i = 0; i < 8; ++i) {
    double iter_us = 0.0;
    if (!run_one_dispatch(queue, scene, p_base.pso, ts, false, hw, iter_us, run_err)) {
      std::fprintf(stderr, "[selftest] FAIL check 4 iter %d: %s\n", i, run_err.c_str());
      return 1;
    }
    times.push_back(iter_us);
  }
  CapturedOutputs after_8 = snapshot_uav_outputs(scene);
  const uint32_t *u_vals = reinterpret_cast<const uint32_t *>(after_8.buffers[0].data());
  for (uint32_t i = 0; i < 256; ++i) {
    if (u_vals[i] != init_u[i] + 1u) {
      std::fprintf(stderr, "[selftest] FAIL check 4 (RW reset): idx=%u expected=%u actual=%u (state leaked across iterations!)\n",
                   i, init_u[i] + 1u, u_vals[i]);
      return 1;
    }
  }
  TimingStats st = summarize_samples(times, hw);
  std::printf("[selftest] 4/5 in-place RW UAV reset across 8 timed iterations: PASS (p50=%.2f us, min=%.2f us)\n",
              st.p50_us, st.min_us);

  // Check 5: IEEE-754 f16 verification (RGBA16F 0.0 vs 65504.0 fails abs; +1 ULP passes vs +5 ULP fails; +-0 in ULP mode).
  {
    const uint16_t rgba_exp[4] = {0x0000u, 0x3C00u, 0x3C00u, 0x0000u}; // {0.0, 1.0, 1.0, +0.0}
    const uint16_t rgba_max[4] = {0x7BFFu, 0x3C00u, 0x3C00u, 0x0000u}; // {65504.0, 1.0, 1.0, +0.0}
    const uint16_t rgba_1u[4]  = {0x0000u, 0x3C01u, 0x3C00u, 0x8000u}; // {0.0, 1.0+1ulp, 1.0, -0.0}
    const uint16_t rgba_5u[4]  = {0x0000u, 0x3C05u, 0x3C00u, 0x0000u}; // {0.0, 1.0+5ulp, 1.0, +0.0}

    VerifyStats v_f16_abs;
    fold(v_f16_abs, compare_resource("tex_f16_abs", class_of_format(115), reinterpret_cast<const uint8_t *>(rgba_exp),
                                         reinterpret_cast<const uint8_t *>(rgba_max), sizeof(rgba_exp), spec_tol));
    if (v_f16_abs.pass || std::fabs(v_f16_abs.max_abs_err - 65504.0) > 1e-3) {
      std::fprintf(stderr, "[selftest] FAIL check 5a (f16 0.0 vs 65504.0 abs): pass=%d err=%g\n",
                   int(v_f16_abs.pass), v_f16_abs.max_abs_err);
      return 1;
    }

    VerifyStats v_f16_1u;
    fold(v_f16_1u, compare_resource("tex_f16_1u", class_of_format(115), reinterpret_cast<const uint8_t *>(rgba_exp),
                                         reinterpret_cast<const uint8_t *>(rgba_1u), sizeof(rgba_exp), spec_tol));
    if (!v_f16_1u.pass || v_f16_1u.max_ulp != 1) {
      std::fprintf(stderr, "[selftest] FAIL check 5b (f16 +1 ULP & +-0): pass=%d max_ulp=%u\n",
                   int(v_f16_1u.pass), v_f16_1u.max_ulp);
      return 1;
    }

    VerifyStats v_f16_5u;
    fold(v_f16_5u, compare_resource("tex_f16_5u", class_of_format(115), reinterpret_cast<const uint8_t *>(rgba_exp),
                                         reinterpret_cast<const uint8_t *>(rgba_5u), sizeof(rgba_exp), spec_tol));
    if (v_f16_5u.pass || v_f16_5u.max_ulp != 5) {
      std::fprintf(stderr, "[selftest] FAIL check 5c (f16 +5 ULP > 2): pass=%d max_ulp=%u\n",
                   int(v_f16_5u.pass), v_f16_5u.max_ulp);
      return 1;
    }
  }
  std::printf("[selftest] 5/5 IEEE-754 f16 RGBA16F (0 vs 65504 abs fail, +1/+5 ULP, +-0): PASS\n");
  std::printf("[selftest] ALL 5 CHECKS PASSED\n");
  return 0;
}

// ============================================================================
// Report Writers (--json and --md)
// ============================================================================

static bool write_json_report(const std::string &path, const std::vector<ShaderReport> &reports) {
  std::ofstream out(path);
  if (!out.is_open()) return false;
  out << "{\n  \"version\": 2,\n  \"shaders\": [\n";
  for (size_t i = 0; i < reports.size(); ++i) {
    const auto &r = reports[i];
    out << "    {\n"
        << "      \"hash\": " << json_escape(r.hash) << ",\n"
        << "      \"stage\": " << json_escape(r.stage) << ",\n"
        << "      \"bundle\": " << json_escape(r.bundle_dir) << ",\n"
        << "      \"base_agx_bytes\": " << r.base_agx_bytes << ",\n"
        << "      \"cand_agx_bytes\": " << r.cand_agx_bytes << ",\n"
        << "      \"max_tg\": " << r.max_tg << ",\n"
        << "      \"exec_width\": " << r.exec_width << ",\n"
        << "      \"static_tg_mem\": " << r.static_tg_mem << ",\n"
        << "      \"base_min_us\": " << std::fixed << std::setprecision(3) << r.base_time.min_us << ",\n"
        << "      \"base_p50_us\": " << r.base_time.p50_us << ",\n"
        << "      \"base_p90_us\": " << r.base_time.p90_us << ",\n"
        << "      \"cand_min_us\": " << r.cand_time.min_us << ",\n"
        << "      \"cand_p50_us\": " << r.cand_time.p50_us << ",\n"
        << "      \"cand_p90_us\": " << r.cand_time.p90_us << ",\n"
        << "      \"speedup\": " << r.speedup << ",\n"
        << "      \"hw_counters\": " << (r.cand_time.used_hw_counters ? "true" : "false") << ",\n"
        << "      \"compared_resources\": " << r.verify.compared_resources << ",\n"
        << "      \"compared_bytes\": " << r.verify.compared_bytes << ",\n"
        << "      \"bit_diffs\": " << r.verify.bit_diffs << ",\n"
        << "      \"byte_diffs\": " << r.verify.byte_diffs << ",\n"
        << "      \"new_nan_inf\": " << r.verify.new_nan_inf << ",\n"
        << "      \"max_ulp\": " << r.verify.max_ulp << ",\n"
        << "      \"max_abs_err\": " << std::scientific << std::setprecision(6) << r.verify.max_abs_err << ",\n"
        << "      \"p99_abs_err\": " << r.verify.p99_abs_err << ",\n"
        << "      \"status\": " << json_escape(r.verify.status_str()) << ",\n"
        << "      \"verdict\": " << json_escape(r.verdict.verdict) << ",\n"
        << "      \"pair\": {\"source\": " << json_escape(r.pair_source) << ", \"baseline\": " << json_escape(r.baseline_kind)
        << ", \"candidate\": " << json_escape(r.candidate_kind)
        << ", \"pso_sides_differ\": " << (r.pso_sides_differ ? "true" : "false")
        << ", \"max_total_threads_per_threadgroup\": " << r.pso_max_total_threads << "},\n"
        << "      \"reasons\": [";
    for (size_t k = 0; k < r.verdict.reasons.size(); ++k) out << (k ? ", " : "") << json_escape(r.verdict.reasons[k]);
    out << "],\n"
        << "      \"resources\": [";
    for (size_t k = 0; k < r.resources.size(); ++k) {
      const auto &x = r.resources[k];
      out << (k ? "," : "") << "\n        {\"label\": " << json_escape(x.label) << ", \"class\": " << json_escape(x.class_name)
          << ", \"status\": " << json_escape(x.status) << ", \"reason\": " << json_escape(x.reason)
          << ", \"compared_bytes\": " << x.compared_bytes << ", \"elements\": " << x.elements
          << ", \"diff_elements\": " << x.diff_elements << ", \"bit_diffs\": " << x.bit_diffs
          << ", \"new_nan_inf\": " << x.new_nan_inf << ", \"nan_lost\": " << x.nan_lost << ", \"max_ulp\": " << x.max_ulp
          << ", \"p99_ulp\": " << x.p99_ulp << ", \"max_code_diff\": " << x.max_code_diff << ", \"max_abs\": " << x.max_abs
          << ", \"p99_abs\": " << x.p99_abs << ", \"max_rel\": " << x.max_rel << ", \"first_diff\": " << x.first_diff
          << ", \"worst\": " << x.worst << ", \"channel_mask\": " << x.channel_mask
          << ", \"nondeterministic\": " << (x.nondeterministic ? "true" : "false")
          << ", \"multiset\": " << (x.multiset ? "true" : "false") << "}";
    }
    out << (r.resources.empty() ? "" : "\n      ") << "],\n"
        << "      \"timing_error\": " << json_escape(r.timing_error) << ",\n"
        << "      \"failure_detail\": " << json_escape(r.verify.failure_detail) << "\n"
        << "    }" << (i + 1 < reports.size() ? "," : "") << "\n";
  }
  out << "  ]\n}\n";
  return true;
}

static bool write_md_report(const std::string &path, const std::vector<ShaderReport> &reports) {
  std::ofstream out(path);
  if (!out.is_open()) return false;
  out << "| hash | stage | agx_bytes | max_tg | tg_mem | base_p50_us | cand_p50_us | speedup | bit_diffs | max_ulp | verdict | status |\n";
  out << "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|\n";
  for (const auto &r : reports) {
    out << "| `" << r.hash << "` | " << r.stage
        << " | " << r.cand_agx_bytes
        << " | " << r.max_tg
        << " | " << r.static_tg_mem
        << " | " << std::fixed << std::setprecision(2) << r.base_time.p50_us
        << " | " << r.cand_time.p50_us
        << " | " << std::setprecision(3) << r.speedup << "x"
        << " | " << r.verify.bit_diffs
        << " | " << r.verify.max_ulp
        << " | " << r.verdict.verdict
        << " | " << r.verify.status_str()
        << " |\n";
  }
  return true;
}

static void print_usage() {
  std::printf(
      "Usage: shader_replay [options]\n"
      "  --bundle <dir>            Single captured compute bundle directory\n"
      "  --suite <dir>             Directory containing multiple bundle subdirs\n"
      "  --baseline <path|dir>     Baseline shader (.vmsl/.metallib/.vmsc/.metal) or dir (default: bundle pair, MSC)\n"
      "  --candidate <path|dir>    Candidate shader (.vmsl/.metallib/.vmsc/.metal) or dir (default: bundle pair, Direct MSL)\n"
      "  --msl <path>              Standalone raw Metal source file\n"
      "  --entry <name>            Override kernel entry point name\n"
      "  --iters <N>               Timed iterations (default: 30)\n"
      "  --warmup <N>              Warmup iterations (default: 5)\n"
      "  --verify-mode <mode>      spec (per resource class, default; ulp/abs are aliases) | exact (bitwise)\n"
      "  --max-ulp <N>             f32 element ULP threshold (default: 4)\n"
      "  --max-abs <F>             f32 element abs threshold (default: 1e-6)\n"
      "  --tg-cap                  Cap PSO maxTotalThreadsPerThreadgroup to manifest threadgroup\n"
      "  --allow-incomplete        Allow replaying truncated/non-replayable bundles (debug only)\n"
      "  --selftest                Run real-GPU Metal self-tests\n"
      "  --json <path>             Write JSON summary report\n"
      "  --md <path>               Write Markdown summary table\n"
      "Exit status: 0 every bundle PASS, 1 any FAIL, 4 no FAIL but some INCONCLUSIVE.\n");
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    CliOptions opts;
    for (int i = 1; i < argc; ++i) {
      std::string arg = argv[i];
      auto next = [&](std::string &dst) -> bool {
        if (i + 1 >= argc) {
          std::fprintf(stderr, "missing argument for %s\n", arg.c_str());
          return false;
        }
        dst = argv[++i];
        return true;
      };
      if (arg == "--help" || arg == "-h") {
        print_usage();
        return 0;
      } else if (arg == "--bundle") {
        if (!next(opts.bundle_dir)) return 2;
      } else if (arg == "--suite") {
        if (!next(opts.suite_dir)) return 2;
      } else if (arg == "--baseline") {
        if (!next(opts.baseline_path)) return 2;
      } else if (arg == "--candidate") {
        if (!next(opts.candidate_path)) return 2;
      } else if (arg == "--msl") {
        if (!next(opts.msl_path)) return 2;
      } else if (arg == "--entry") {
        if (!next(opts.entry_override)) return 2;
      } else if (arg == "--json") {
        if (!next(opts.json_out)) return 2;
      } else if (arg == "--md") {
        if (!next(opts.md_out)) return 2;
      } else if (arg == "--iters") {
        std::string v;
        if (!next(v)) return 2;
        opts.iters = std::max(1, std::atoi(v.c_str()));
      } else if (arg == "--warmup") {
        std::string v;
        if (!next(v)) return 2;
        opts.warmup = std::max(0, std::atoi(v.c_str()));
      } else if (arg == "--verify-mode" || arg == "--profile") {
        std::string v;
        if (!next(v)) return 2;
        if (v == "exact") {
          opts.tolerance.mode = VerifyMode::Exact;
        } else if (v == "spec" || v == "ulp" || v == "ulp2" || v == "abs" || v == "abs1e5") {
          // Per-resource thresholds; `ulp`/`abs` were run-wide modes and now name this one.
          opts.tolerance.mode = VerifyMode::Spec;
        } else {
          std::fprintf(stderr, "unknown verify mode: %s\n", v.c_str());
          return 2;
        }
      } else if (arg == "--max-ulp") {
        std::string v;
        if (!next(v)) return 2;
        opts.tolerance.f32_ulp = static_cast<uint32_t>(std::max(0, std::atoi(v.c_str())));
      } else if (arg == "--max-abs") {
        std::string v;
        if (!next(v)) return 2;
        opts.tolerance.f32_abs = std::atof(v.c_str());
      } else if (arg == "--tg-cap") {
        opts.tg_cap = true;
      } else if (arg == "--allow-incomplete") {
        opts.allow_incomplete = true;
      } else if (arg == "--selftest") {
        opts.selftest = true;
      } else if (arg == "--selftest-expect-fail") {
        opts.selftest = true;
        if (!next(opts.selftest_expect_fail)) return 2;
      } else {
        std::fprintf(stderr, "unknown option: %s\n", arg.c_str());
        print_usage();
        return 2;
      }
    }

    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device) {
      std::fprintf(stderr, "error: no Metal device available\n");
      return 1;
    }
    id<MTLCommandQueue> queue = [device newCommandQueue];
    if (!queue) {
      std::fprintf(stderr, "error: failed to create MTLCommandQueue\n");
      return 1;
    }

    TimestampHarness ts;
    ts.init(device);

    if (opts.selftest) {
      return run_selftest(device, queue, ts, opts);
    }

    std::vector<std::string> bundles;
    if (!opts.bundle_dir.empty()) {
      bundles.push_back(opts.bundle_dir);
    }
    if (!opts.suite_dir.empty()) {
      NSString *root = [NSString stringWithUTF8String:opts.suite_dir.c_str()];
      NSArray<NSString *> *items = [[NSFileManager defaultManager] contentsOfDirectoryAtPath:root error:nil];
      NSArray<NSString *> *sorted = [items sortedArrayUsingSelector:@selector(compare:)];
      for (NSString *item in sorted) {
        std::string sub = opts.suite_dir + "/" + std::string(item.UTF8String);
        if (is_directory(sub) && file_exists(sub + "/manifest.json")) {
          bundles.push_back(sub);
        }
      }
    }

    if (bundles.empty()) {
      std::fprintf(stderr, "error: specify --bundle <dir>, --suite <dir>, or --selftest\n");
      print_usage();
      return 2;
    }

    std::vector<ShaderReport> reports;
    bool any_fail = false, any_inconclusive = false;
    for (const auto &bdir : bundles) {
      ShaderReport rep;
      std::string err;
      if (!replay_one_bundle(device, queue, ts, bdir, opts, rep, err)) {
        // A bundle the replay cannot run is reported, never dropped (an empty run is no PASS).
        std::fprintf(stderr, "ERROR [%s]: %s\n", bdir.c_str(), err.c_str());
        rep.bundle_dir = bdir;
        rep.verdict.verdict = "INCONCLUSIVE";
        rep.verdict.status = "ERROR";
        rep.verdict.reasons = {"replay-error"};
        rep.verdict.detail = err;
        rep.verify.pass = false;
        rep.verify.status = "ERROR";
        rep.verify.failure_detail = err;
        any_inconclusive = true;
        reports.push_back(std::move(rep));
        continue;
      }
      std::printf(
          "[%s %s] hash=%s agx=%lluB max_tg=%u base_p50=%.2fus cand_p50=%.2fus speedup=%.3fx compared=%llu/%lluB bit_diffs=%llu max_ulp=%u %s%s\n",
          rep.verdict.verdict.c_str(),
          rep.verify.status_str().c_str(),
          rep.hash.c_str(),
          static_cast<unsigned long long>(rep.cand_agx_bytes),
          rep.max_tg,
          rep.base_time.p50_us,
          rep.cand_time.p50_us,
          rep.speedup,
          static_cast<unsigned long long>(rep.verify.compared_resources),
          static_cast<unsigned long long>(rep.verify.compared_bytes),
          static_cast<unsigned long long>(rep.verify.bit_diffs),
          rep.verify.max_ulp,
          rep.verdict.verdict == "PASS" ? "VERIFY PASS" : rep.verdict.verdict == "FAIL" ? "VERIFY FAIL" : "VERIFY INCONCLUSIVE",
          rep.verify.failure_detail.empty() ? "" : (" (" + rep.verify.failure_detail + ")").c_str());
      any_fail |= rep.verdict.verdict == "FAIL";
      any_inconclusive |= rep.verdict.verdict == "INCONCLUSIVE";
      reports.push_back(std::move(rep));
    }

    if (!opts.json_out.empty() && !write_json_report(opts.json_out, reports)) {
      std::fprintf(stderr, "error: failed to write JSON report to %s\n", opts.json_out.c_str());
      return 1;
    }
    if (!opts.md_out.empty() && !write_md_report(opts.md_out, reports)) {
      std::fprintf(stderr, "error: failed to write Markdown report to %s\n", opts.md_out.c_str());
      return 1;
    }

    // 0: every bundle PASS; 1: a FAIL; 4: no FAIL, some INCONCLUSIVE (not a clean run).
    return any_fail ? 1 : any_inconclusive ? 4 : 0;
  }
}
