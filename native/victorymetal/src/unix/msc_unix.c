/* victorymetal: unix side of the Metal Shader Converter calls (msc.h).
 * Links libmetalirconverter (Apple's Metal Shader Converter, x86_64 slice). */
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <metal_irconverter/metal_irconverter.h>

#include "../msc.h"

typedef int NTSTATUS;
#define STATUS_SUCCESS 0

/* Converter options, read once from the environment. Unset (or empty, or
 * "default") gives the defaults every Apple GPU takes: Apple7 (M1/M2 run
 * it), no deployment target, compatibility flags 0xd (BoundsCheck for
 * shortened buffer views and null descriptors, TextureMinLODClamp,
 * SamplerLODBias for ordinary Sample), no descriptor range flags. The macOS
 * launcher sets VICTORY_MSC_GPU_FAMILY=apple9 VICTORY_MSC_DEPLOY_TARGET=15.0
 * on an Apple9 GPU (launcher/macos/src/runtime.rs).
 *   VICTORY_MSC_GPU_FAMILY    apple7 | apple8 | apple9 | apple10 | metal3
 *   VICTORY_MSC_DEPLOY_TARGET macOS version such as 15.0 | none (not set)
 *   VICTORY_MSC_COMPAT_FLAGS  default | bounds | none | 0x<IRCompatibilityFlags mask>
 *   VICTORY_MSC_DESC_FLAGS    default | data_volatile | descriptors_volatile | none | 0x<mask of 0x3>
 * An unknown value is reported once and the default is kept.
 * crates/victory-metal/src/msc/options.rs parses the same way: the pipeline
 * caches key on what the converter is told. */
#define MSC_GPU_FAMILY_DEFAULT IRGPUFamilyApple7
#define MSC_GPU_FAMILY_DEFAULT_NAME "apple7"
#define MSC_DEPLOY_TARGET_DEFAULT "" /* IRCompilerSetMinimumDeploymentTarget not called */
#define MSC_COMPAT_DEFAULT                                                                     \
  (IRCompatibilityFlags)(IRCompatibilityFlagBoundsCheck | IRCompatibilityFlagTextureMinLODClamp | \
                         IRCompatibilityFlagSamplerLODBias) /* 0xd */
#define MSC_COMPAT_KNOWN 0x7FFu /* IRCompatibilityFlagBoundsCheck .. EnsureTGMemoryCoherency */
#define MSC_DESC_DEFAULT IRDescriptorRangeFlagNone
#define MSC_DESC_KNOWN 0x3u /* IRDescriptorRangeFlagDescriptorsVolatile | DataVolatile */

static struct {
  IRGPUFamily gpu_family;
  const char *gpu_family_name;
  char deploy_target[16]; /* empty: IRCompilerSetMinimumDeploymentTarget not called */
  IRCompatibilityFlags compat;
  IRDescriptorRangeFlags desc;
  int serialize; /* VICTORY_MSC_SERIALIZE: one compile at a time unless "0" */
} msc_opts;
static pthread_once_t msc_opts_once = PTHREAD_ONCE_INIT;
/* x86_64 MSC 4.0.3 under Rosetta 2 corrupts metallibs process-wide when compiles
 * overlap (m3-msc-mt-determinism: 680/1000 truncated, no crash); one at a time is
 * byte-identical to arm64. */
static pthread_mutex_t msc_compile_lock = PTHREAD_MUTEX_INITIALIZER;

static void msc_opts_bad(const char *var, const char *value) {
  fprintf(stderr, "victorymetal msc: unknown %s=%s, using the default\n", var, value);
}

/* digits in up to three dot-separated groups, e.g. 15, 15.0, 13.0.0 */
static int msc_version_ok(const char *v) {
  size_t n = strlen(v);
  if (n == 0 || n >= sizeof(msc_opts.deploy_target))
    return 0;
  int groups = 1, digits = 0;
  for (const char *c = v; *c; c++) {
    if (*c >= '0' && *c <= '9') {
      digits++;
    } else if (*c == '.' && digits) {
      groups++;
      digits = 0;
    } else {
      return 0;
    }
  }
  return digits && groups <= 3;
}

/* 0x followed by hex digits only, no bit outside `known` */
static int msc_mask(const char *v, unsigned long known, unsigned long *mask) {
  char *end = NULL;
  if (!(v[0] == '0' && (v[1] == 'x' || v[1] == 'X') && v[2] && strspn(v + 2, "0123456789abcdefABCDEF") == strlen(v + 2)))
    return 0;
  *mask = strtoul(v + 2, &end, 16);
  return *end == 0 && (*mask & ~known) == 0;
}

static void msc_opts_read(void) {
  const char *v;
  msc_opts.gpu_family = MSC_GPU_FAMILY_DEFAULT;
  msc_opts.gpu_family_name = MSC_GPU_FAMILY_DEFAULT_NAME;
  if ((v = getenv("VICTORY_MSC_GPU_FAMILY")) && *v && strcmp(v, "default")) {
    static const struct { const char *name; IRGPUFamily family; } families[] = {
        {"apple7", IRGPUFamilyApple7}, {"apple8", IRGPUFamilyApple8}, {"apple9", IRGPUFamilyApple9},
        {"apple10", IRGPUFamilyApple10}, {"metal3", IRGPUFamilyMetal3}};
    size_t i;
    for (i = 0; i < sizeof(families) / sizeof(families[0]); i++)
      if (!strcmp(v, families[i].name))
        break;
    if (i < sizeof(families) / sizeof(families[0])) {
      msc_opts.gpu_family = families[i].family;
      msc_opts.gpu_family_name = families[i].name;
    } else {
      msc_opts_bad("VICTORY_MSC_GPU_FAMILY", v);
    }
  }

  snprintf(msc_opts.deploy_target, sizeof(msc_opts.deploy_target), "%s", MSC_DEPLOY_TARGET_DEFAULT);
  if ((v = getenv("VICTORY_MSC_DEPLOY_TARGET")) && *v && strcmp(v, "default")) {
    if (!strcmp(v, "none"))
      msc_opts.deploy_target[0] = 0;
    else if (msc_version_ok(v))
      snprintf(msc_opts.deploy_target, sizeof(msc_opts.deploy_target), "%s", v);
    else
      msc_opts_bad("VICTORY_MSC_DEPLOY_TARGET", v);
  }

  msc_opts.compat = MSC_COMPAT_DEFAULT;
  if ((v = getenv("VICTORY_MSC_COMPAT_FLAGS")) && *v && strcmp(v, "default")) {
    if (!strcmp(v, "bounds")) {
      msc_opts.compat = IRCompatibilityFlagBoundsCheck;
    } else if (!strcmp(v, "none")) {
      msc_opts.compat = IRCompatibilityFlagNone;
    } else {
      unsigned long mask = 0;
      if (msc_mask(v, MSC_COMPAT_KNOWN, &mask))
        msc_opts.compat = (IRCompatibilityFlags)mask;
      else
        msc_opts_bad("VICTORY_MSC_COMPAT_FLAGS", v);
    }
  }

  msc_opts.desc = MSC_DESC_DEFAULT;
  if ((v = getenv("VICTORY_MSC_DESC_FLAGS")) && *v && strcmp(v, "default")) {
    if (!strcmp(v, "data_volatile"))
      msc_opts.desc = IRDescriptorRangeFlagDataVolatile;
    else if (!strcmp(v, "descriptors_volatile"))
      msc_opts.desc = IRDescriptorRangeFlagDescriptorsVolatile;
    else if (!strcmp(v, "none"))
      msc_opts.desc = IRDescriptorRangeFlagNone;
    else {
      unsigned long mask = 0;
      if (msc_mask(v, MSC_DESC_KNOWN, &mask))
        msc_opts.desc = (IRDescriptorRangeFlags)mask;
      else
        msc_opts_bad("VICTORY_MSC_DESC_FLAGS", v);
    }
  }

  v = getenv("VICTORY_MSC_SERIALIZE");
  msc_opts.serialize = !(v && !strcmp(v, "0"));
  fprintf(stderr, "victorymetal msc: opts gpu_family=%s deploy_target=%s compat_flags=0x%x desc_flags=0x%x serialize=%d\n",
          msc_opts.gpu_family_name, msc_opts.deploy_target[0] ? msc_opts.deploy_target : "unset",
          (unsigned)msc_opts.compat, (unsigned)msc_opts.desc, msc_opts.serialize);
}

static void fail(struct msc_compile_params *p, const char *what, IRError *err) {
  if (err) {
    snprintf(p->error, sizeof(p->error), "%s (IRError code %u)", what, IRErrorGetCode(err));
    IRErrorDestroy(err);
  } else {
    snprintf(p->error, sizeof(p->error), "%s", what);
  }
  p->ret = -1;
}

static NTSTATUS compile_unlocked(struct msc_compile_params *p, struct msc_stage_in_params *stage_in,
                                 struct msc_geometry_params *geometry) {
  p->metallib = NULL;
  p->metallib_len = 0;
  p->threadgroup[0] = p->threadgroup[1] = p->threadgroup[2] = 0;
  p->needs_draw_params = 0;
  p->payload_memory_length = 0;
  p->num_vertex_inputs = 0;

  /* Root signature 1.1: constants and root descriptors in order, heaps
   * directly indexed (the flags victory's D3D12 root signatures carry). */
  IRRootParameter1 *rp = calloc(p->num_params ? p->num_params : 1, sizeof(IRRootParameter1));
  IRDescriptorRange1 *ranges = calloc(p->num_params ? p->num_params : 1, sizeof(IRDescriptorRange1));
  for (uint32_t i = 0; i < p->num_params; i++) {
    const struct msc_root_param *in = &p->params[i];
    rp[i].ShaderVisibility = IRShaderVisibilityAll;
    switch (in->kind) {
    case MSC_CONSTANTS:
      rp[i].ParameterType = IRRootParameterType32BitConstants;
      rp[i].Constants.ShaderRegister = in->shader_register;
      rp[i].Constants.RegisterSpace = in->space;
      rp[i].Constants.Num32BitValues = in->num_32bit_values;
      break;
    case MSC_CBV:
    case MSC_SRV:
    case MSC_UAV:
      rp[i].ParameterType = in->kind == MSC_CBV ? IRRootParameterTypeCBV
                            : in->kind == MSC_SRV ? IRRootParameterTypeSRV
                                                  : IRRootParameterTypeUAV;
      rp[i].Descriptor.ShaderRegister = in->shader_register;
      rp[i].Descriptor.RegisterSpace = in->space;
      rp[i].Descriptor.Flags = IRRootDescriptorFlagNone;
      break;
    case MSC_TABLE_SRV:
    case MSC_TABLE_UAV:
      ranges[i].RangeType = in->kind == MSC_TABLE_SRV ? IRDescriptorRangeTypeSRV : IRDescriptorRangeTypeUAV;
      ranges[i].NumDescriptors = 1;
      ranges[i].BaseShaderRegister = in->shader_register;
      ranges[i].RegisterSpace = in->space;
      ranges[i].Flags = msc_opts.desc;
      ranges[i].OffsetInDescriptorsFromTableStart = 0;
      rp[i].ParameterType = IRRootParameterTypeDescriptorTable;
      rp[i].DescriptorTable.NumDescriptorRanges = 1;
      rp[i].DescriptorTable.pDescriptorRanges = &ranges[i];
      break;
    default:
      free(rp);
      free(ranges);
      fail(p, "unknown root parameter kind", NULL);
      return STATUS_SUCCESS;
    }
  }
  IRStaticSamplerDescriptor *ss = calloc(p->num_samplers ? p->num_samplers : 1, sizeof(IRStaticSamplerDescriptor));
  for (uint32_t i = 0; i < p->num_samplers; i++) {
    const struct msc_static_sampler *in = &p->samplers[i];
    ss[i].Filter = (IRFilter)in->filter;
    ss[i].AddressU = (IRTextureAddressMode)in->address_u;
    ss[i].AddressV = (IRTextureAddressMode)in->address_v;
    ss[i].AddressW = (IRTextureAddressMode)in->address_w;
    ss[i].MipLODBias = in->mip_lod_bias;
    ss[i].MaxAnisotropy = in->max_anisotropy;
    ss[i].ComparisonFunc = (IRComparisonFunction)in->comparison_func;
    ss[i].BorderColor = (IRStaticBorderColor)in->border_color;
    ss[i].MinLOD = in->min_lod;
    ss[i].MaxLOD = in->max_lod;
    ss[i].ShaderRegister = in->shader_register;
    ss[i].RegisterSpace = in->register_space;
    ss[i].ShaderVisibility = IRShaderVisibilityAll;
  }

  IRVersionedRootSignatureDescriptor desc;
  memset(&desc, 0, sizeof(desc));
  desc.version = IRRootSignatureVersion_1_1;
  desc.desc_1_1.NumParameters = p->num_params;
  desc.desc_1_1.pParameters = rp;
  desc.desc_1_1.NumStaticSamplers = p->num_samplers;
  desc.desc_1_1.pStaticSamplers = ss;
  desc.desc_1_1.Flags = IRRootSignatureFlagCBVSRVUAVHeapDirectlyIndexed | IRRootSignatureFlagSamplerHeapDirectlyIndexed;

  IRError *err = NULL;
  IRRootSignature *sig = IRRootSignatureCreateFromDescriptor(&desc, &err);
  free(rp);
  free(ranges);
  free(ss);
  if (!sig) {
    fail(p, "IRRootSignatureCreateFromDescriptor", err);
    return STATUS_SUCCESS;
  }

  p->num_locations = 0;
  p->top_level_size = 0;
  size_t nloc = IRRootSignatureGetResourceCount(sig);
  if (nloc > MSC_MAX_LOCATIONS) {
    IRRootSignatureDestroy(sig);
    fail(p, "root signature has too many parameters", NULL);
    return STATUS_SUCCESS;
  }
  if (nloc) {
    IRResourceLocation *loc = calloc(nloc, sizeof(IRResourceLocation));
    IRRootSignatureGetResourceLocations(sig, loc);
    for (size_t i = 0; i < nloc; i++) {
      p->locations[i].type = loc[i].resourceType;
      p->locations[i].space = loc[i].space;
      p->locations[i].slot = loc[i].slot;
      p->locations[i].offset = loc[i].topLevelOffset;
      p->locations[i].size = loc[i].sizeBytes;
      uint32_t end = loc[i].topLevelOffset + (uint32_t)loc[i].sizeBytes;
      if (end > p->top_level_size)
        p->top_level_size = end;
    }
    p->num_locations = (uint32_t)nloc;
    free(loc);
  }

  IRCompiler *compiler = IRCompilerCreate();
  IRCompilerSetGlobalRootSignature(compiler, sig);
  IRCompilerSetMinimumGPUFamily(compiler, msc_opts.gpu_family);
  if (msc_opts.deploy_target[0])
    IRCompilerSetMinimumDeploymentTarget(compiler, IROperatingSystem_macOS, msc_opts.deploy_target);
  /* The Rust caller requests a separate fragment variant through reserved.
   * Clear it to acknowledge the option without changing the Wine ABI. */
  if (p->stage == IRShaderStageFragment && p->reserved == 1) {
    IRCompilerSetDualSourceBlendingConfiguration(compiler, IRDualSourceBlendingConfigurationForceEnabled);
    p->reserved = 0;
  }
  /* D3D12 semantics: reads past a view give 0, writes past it are dropped
   * (title memory is the GPU's memory here: a stray write is corruption). */
  IRCompatibilityFlags compat = msc_opts.compat;
  if (p->compat_override & MSC_COMPAT_OVERRIDE) {
    compat = (IRCompatibilityFlags)(p->compat_override & MSC_COMPAT_KNOWN);
    p->compat_override = 0;
  }
  IRCompilerSetCompatibilityFlags(compiler, compat);
  if (geometry && p->stage == IRShaderStageVertex) {
    IRCompilerEnableGeometryAndTessellationEmulation(compiler, true);
    IRCompilerSetInputTopology(compiler, IRInputTopologyTriangle);
  }
  if (stage_in)
    IRCompilerSetStageInGenerationMode(compiler, IRStageInCodeGenerationModeUseSeparateStageInFunction);
  IRObject *input = IRObjectCreateFromDXIL(p->dxil, p->dxil_len, IRBytecodeOwnershipNone);
  IRObject *output = IRCompilerAllocCompileAndLink(compiler, NULL, input, &err);
  if (!output) {
    fail(p, "IRCompilerAllocCompileAndLink", err);
  } else {
    IRMetalLibBinary *lib = IRMetalLibBinaryCreate();
    if (!IRObjectGetMetalLibBinary(output, (IRShaderStage)p->stage, lib)) {
      fail(p, "IRObjectGetMetalLibBinary: no metallib for that stage", NULL);
    } else {
      size_t n = IRMetalLibGetBytecodeSize(lib);
      p->metallib = malloc(n);
      IRMetalLibGetBytecode(lib, p->metallib);
      p->metallib_len = n;
      p->ret = 0;
      IRShaderReflection *named = IRShaderReflectionCreate();
      p->entry[0] = 0;
      if (IRObjectGetReflection(output, (IRShaderStage)p->stage, named)) {
        const char *e = IRShaderReflectionGetEntryPointFunctionName(named);
        if (e)
          snprintf(p->entry, sizeof(p->entry), "%s", e);
        if (geometry && p->stage == IRShaderStageGeometry) {
          IRVersionedGSInfo gs;
          if (IRShaderReflectionCopyGeometryInfo(named, IRReflectionVersion_1_0, &gs)) {
            if (gs.info_1_0.input_primitive == IRInputPrimitiveTriangle) {
              geometry->max_input_primitives = gs.info_1_0.max_input_primitives_per_mesh_threadgroup;
              geometry->max_payload_size = gs.info_1_0.max_payload_size_in_bytes;
              geometry->gs_instances = gs.info_1_0.instance_count;
            }
            IRShaderReflectionReleaseGeometryInfo(&gs);
          }
        }
        if (stage_in) {
          IRVersionedInputLayoutDescriptor layout = {0};
          layout.version = IRInputLayoutDescriptorVersion_1;
          layout.desc_1_0.numElements = stage_in->count;
          for (uint32_t i = 0; i < stage_in->count; ++i) {
            const struct msc_input_element *e = &stage_in->elements[i];
            layout.desc_1_0.semanticNames[i] = e->semantic;
            layout.desc_1_0.inputElementDescs[i] = (IRInputElementDescriptor1){
                .semanticIndex = e->semantic_index, .format = (IRFormat)e->format,
                .inputSlot = e->slot, .alignedByteOffset = e->offset,
                .inputSlotClass = e->per_instance ? IRInputClassificationPerInstanceData : IRInputClassificationPerVertexData,
                .instanceDataStepRate = e->per_instance ? e->step_rate : 0,
            };
          }
          IRMetalLibBinary *helper = IRMetalLibBinaryCreate();
          if (helper && IRMetalLibSynthesizeStageInFunction(compiler, named, &layout, helper)) {
            stage_in->metallib_len = IRMetalLibGetBytecodeSize(helper);
            stage_in->metallib = malloc(stage_in->metallib_len);
            if (stage_in->metallib)
              IRMetalLibGetBytecode(helper, stage_in->metallib);
          }
          if (helper)
            IRMetalLibBinaryDestroy(helper);
        }
      }
      IRShaderReflectionDestroy(named);
      if (stage_in && !stage_in->metallib) {
        free(p->metallib);
        p->metallib = NULL;
        p->metallib_len = 0;
        fail(p, "IRMetalLibSynthesizeStageInFunction", NULL);
      }
      if (p->stage == IRShaderStageCompute) {
        IRShaderReflection *refl = IRShaderReflectionCreate();
        if (IRObjectGetReflection(output, IRShaderStageCompute, refl)) {
          IRVersionedCSInfo info;
          if (IRShaderReflectionCopyComputeInfo(refl, IRReflectionVersion_1_0, &info)) {
            p->threadgroup[0] = info.info_1_0.tg_size[0];
            p->threadgroup[1] = info.info_1_0.tg_size[1];
            p->threadgroup[2] = info.info_1_0.tg_size[2];
            IRShaderReflectionReleaseComputeInfo(&info);
          }
        }
        IRShaderReflectionDestroy(refl);
      } else if (p->stage == IRShaderStageVertex) {
        IRShaderReflection *refl = IRShaderReflectionCreate();
        if (IRObjectGetReflection(output, IRShaderStageVertex, refl)) {
          IRVersionedVSInfo info;
          if (IRShaderReflectionCopyVertexInfo(refl, IRReflectionVersion_1_0, &info)) {
            if (geometry)
              geometry->vertex_output_size = info.info_1_0.vertex_output_size_in_bytes;
            p->needs_draw_params = info.info_1_0.needs_draw_params ? 1 : 0;
            size_t n = info.info_1_0.num_vertex_inputs;
            if (n > MSC_MAX_VERTEX_INPUTS)
              n = MSC_MAX_VERTEX_INPUTS;
            p->num_vertex_inputs = (uint32_t)n;
            for (size_t i = 0; i < n; i++) {
              memset(&p->vertex_inputs[i], 0, sizeof(p->vertex_inputs[i]));
              if (info.info_1_0.vertex_inputs[i].name)
                snprintf(p->vertex_inputs[i].name, sizeof(p->vertex_inputs[i].name), "%s",
                         info.info_1_0.vertex_inputs[i].name);
              p->vertex_inputs[i].attribute_index = info.info_1_0.vertex_inputs[i].attributeIndex;
            }
            IRShaderReflectionReleaseVertexInfo(&info);
          }
        }
        IRShaderReflectionDestroy(refl);
      } else if (p->stage == IRShaderStageMesh) {
        IRShaderReflection *refl = IRShaderReflectionCreate();
        if (IRObjectGetReflection(output, IRShaderStageMesh, refl)) {
          IRVersionedMSInfo info;
          if (IRShaderReflectionCopyMeshInfo(refl, IRReflectionVersion_1_0, &info)) {
            p->threadgroup[0] = info.info_1_0.num_threads[0];
            p->threadgroup[1] = info.info_1_0.num_threads[1];
            p->threadgroup[2] = info.info_1_0.num_threads[2];
            p->payload_memory_length = info.info_1_0.max_payload_size_in_bytes;
            IRShaderReflectionReleaseMeshInfo(&info);
          }
        }
        IRShaderReflectionDestroy(refl);
      }
    }
    IRMetalLibBinaryDestroy(lib);
    IRObjectDestroy(output);
  }
  IRObjectDestroy(input);
  IRCompilerDestroy(compiler);
  IRRootSignatureDestroy(sig);
  return STATUS_SUCCESS;
}

/* Every MSC call of one compile (root signature to IRCompilerDestroy) under
 * msc_compile_lock, unless VICTORY_MSC_SERIALIZE=0 (tests). */
static NTSTATUS compile(struct msc_compile_params *p, struct msc_stage_in_params *stage_in,
                        struct msc_geometry_params *geometry) {
  pthread_once(&msc_opts_once, msc_opts_read);
  if (!msc_opts.serialize)
    return compile_unlocked(p, stage_in, geometry);
  pthread_mutex_lock(&msc_compile_lock);
  NTSTATUS status = compile_unlocked(p, stage_in, geometry);
  pthread_mutex_unlock(&msc_compile_lock);
  return status;
}

NTSTATUS _MSC_Compile(void *args) {
  return compile(args, NULL, NULL);
}

NTSTATUS _MSC_CompileGeometry(void *args) {
  struct msc_geometry_params *p = args;
  struct msc_stage_in_params *s = &p->stage_in;
  s->metallib = NULL;
  s->metallib_len = 0;
  p->vertex_output_size = p->max_input_primitives = p->max_payload_size = p->gs_instances = 0;
  if (s->compile->stage == IRShaderStageVertex && s->count <= 31)
    return compile(s->compile, s, p);
  if (s->compile->stage == IRShaderStageGeometry && !s->count)
    return compile(s->compile, NULL, p);
  fail(s->compile, "invalid triangle geometry-emulation stage or vertex layout", NULL);
  return STATUS_SUCCESS;
}

NTSTATUS _MSC_Free(void *args) {
  struct msc_free_params *p = args;
  free(p->ptr);
  return STATUS_SUCCESS;
}
