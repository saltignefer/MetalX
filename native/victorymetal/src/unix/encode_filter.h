/* victorymetal: redundant encoder-state filter for one command chain
 * (VICTORY_METAL_BRIDGE_ENCODE_FAST=1, off by default).
 *
 * _MTL{Render,Compute}CommandEncoder_encodeCommands send every command of a
 * chain to Metal. The PE side already drops a repeated state key per pass
 * (victory-gpu pass_state.rs), but one key fans out into several sends
 * here: a rasterizer command is five, a DSSO two, and the DXMT geometry and
 * tessellation draws re-bind their object buffers on every draw. Chains
 * built outside RenderPassState are not filtered at all.
 *
 * The filter shadows what this encoder has been sent and answers, per
 * command, which of its sends would change encoder state. A send is
 * dropped only when the shadow knows the slot holds exactly that value. A
 * slot is known only after this chain set it; anything the filter cannot
 * model (an unknown command, an indirect command buffer, bytes bound over a
 * buffer, a multi-viewport set) makes the affected slots, or all of them,
 * unknown again. A filter lives for one encodeCommands call, so every
 * handle it compares is alive and bound to the encoder for its whole life.
 *
 * Vertex, mesh and object buffer tables are treated as one aliased table:
 * a write to slot i of one makes slot i of the other two unknown, which is
 * exact whether or not Metal shares them.
 *
 * Pure C with no Objective-C: the includer has already included
 * winemetal.h and airconv_public.h. Proved in
 * scripts/formal/bridge_encode_filter/check.py, tested on the host by
 * native/victorymetal/tests/encode_filter.c. */
#ifndef VICTORYMETAL_ENCODE_FILTER_H
#define VICTORYMETAL_ENCODE_FILTER_H

#include <stdbool.h>
#include <stdint.h>
#include <string.h>

/* Every send of the command. */
#define VM_EF_ALL 0xffffffffu
/* Single-send commands: the send. */
#define VM_EF_EMIT 0x1u
/* WMTRenderCommandSetRasterizerState, one bit per send in the order made. */
#define VM_EF_FILL 0x1u
#define VM_EF_CULL 0x2u
#define VM_EF_CLIP 0x4u
#define VM_EF_BIAS 0x8u
#define VM_EF_WINDING 0x10u
/* SetDSSO: setDepthStencilState, setStencilReferenceValue.
 * SetBlendFactorAndStencilRef: setBlendColor, setStencilReferenceValue. */
#define VM_EF_STATE 0x1u
#define VM_EF_STENCIL 0x2u
/* DXMT geometry and tessellation draws: their buffer sends in the order
 * made (the draw itself is always sent). */
#define VM_EF_SET0 0x1u
#define VM_EF_SET1 0x2u
#define VM_EF_SET2 0x4u
/* Set on every draw command: the draw is never dropped, so a command that
 * returns 0 can be skipped whole. */
#define VM_EF_DRAW 0x80u

#define VM_EF_BUFFER_SLOTS 32
#define VM_EF_TEXTURE_SLOTS 128
#define VM_EF_USES 32

struct vm_ef_buffers {
  uint32_t known;
  struct {
    uint64_t object, offset;
  } slot[VM_EF_BUFFER_SLOTS];
};

struct vm_ef_textures {
  uint64_t known[VM_EF_TEXTURE_SLOTS / 64];
  uint64_t slot[VM_EF_TEXTURE_SLOTS];
};

/* The latest useResource of each resource: its (usage, stages). One entry
 * per resource, overwritten by every call that differs from it. */
struct vm_ef_uses {
  uint32_t count;
  struct {
    uint64_t resource;
    uint32_t usage, stages;
  } use[VM_EF_USES];
};

enum vm_ef_stage { VM_EF_VERTEX, VM_EF_MESH, VM_EF_OBJECT, VM_EF_FRAGMENT, VM_EF_STAGES };

enum {
  VM_RF_PSO = 1u << 0,
  VM_RF_DSS = 1u << 1,
  VM_RF_FILL = 1u << 2,
  VM_RF_CULL = 1u << 3,
  VM_RF_CLIP = 1u << 4,
  VM_RF_BIAS = 1u << 5,
  VM_RF_WINDING = 1u << 6,
  VM_RF_STENCIL = 1u << 7,
  VM_RF_BLEND = 1u << 8,
  VM_RF_VIEWPORT = 1u << 9,
  VM_RF_SCISSOR = 1u << 10,
};

struct vm_render_filter {
  uint32_t known; /* VM_RF_* */
  uint64_t pso, dss;
  uint32_t fill, cull, clip, winding, stencil;
  uint32_t bias[3];
  uint32_t blend[4];
  uint64_t viewport[6];
  uint64_t scissor[4];
  struct vm_ef_buffers buffers[VM_EF_STAGES];
  struct vm_ef_textures fragment_textures;
  struct vm_ef_uses uses;
};

enum {
  VM_CF_PSO = 1u << 0,
};

struct vm_compute_filter {
  uint32_t known; /* VM_CF_* */
  uint64_t pso;
  struct vm_ef_buffers buffers;
  struct vm_ef_textures textures;
  struct vm_ef_uses uses;
};

/* Nothing known. Only the masks are written: a slot is read only while its
 * known bit is set. */
static inline void
vm_ef_buffers_reset(struct vm_ef_buffers *t) {
  t->known = 0;
}

static inline void
vm_ef_textures_reset(struct vm_ef_textures *t) {
  memset(t->known, 0, sizeof(t->known));
}

static inline void
vm_render_filter_reset(struct vm_render_filter *f) {
  f->known = 0;
  for (unsigned s = 0; s < VM_EF_STAGES; s++)
    vm_ef_buffers_reset(&f->buffers[s]);
  vm_ef_textures_reset(&f->fragment_textures);
  f->uses.count = 0;
}

static inline void
vm_compute_filter_reset(struct vm_compute_filter *f) {
  f->known = 0;
  vm_ef_buffers_reset(&f->buffers);
  vm_ef_textures_reset(&f->textures);
  f->uses.count = 0;
}

/* setBuffer:offset:atIndex: of (object, offset) at index: whether to send. */
static inline bool
vm_ef_bind(struct vm_ef_buffers *t, unsigned index, uint64_t object, uint64_t offset) {
  if (index >= VM_EF_BUFFER_SLOTS)
    return true;
  uint32_t bit = 1u << index;
  if ((t->known & bit) && t->slot[index].object == object && t->slot[index].offset == offset)
    return false;
  t->known |= bit;
  t->slot[index].object = object;
  t->slot[index].offset = offset;
  return true;
}

/* setBufferOffset:atIndex:. Known only when the buffer is: the offset alone
 * says nothing about which buffer the slot holds. */
static inline bool
vm_ef_offset(struct vm_ef_buffers *t, unsigned index, uint64_t offset) {
  if (index >= VM_EF_BUFFER_SLOTS)
    return true;
  uint32_t bit = 1u << index;
  if (!(t->known & bit))
    return true;
  if (t->slot[index].offset == offset)
    return false;
  t->slot[index].offset = offset;
  return true;
}

static inline void
vm_ef_forget(struct vm_ef_buffers *t, unsigned index) {
  if (index < VM_EF_BUFFER_SLOTS)
    t->known &= ~(1u << index);
}

static inline bool
vm_ef_texture(struct vm_ef_textures *t, unsigned index, uint64_t texture) {
  if (index >= VM_EF_TEXTURE_SLOTS)
    return true;
  uint64_t bit = 1ull << (index % 64);
  uint64_t *known = &t->known[index / 64];
  if ((*known & bit) && t->slot[index] == texture)
    return false;
  *known |= bit;
  t->slot[index] = texture;
  return true;
}

/* useResource: whether to send. A later useResource of a resource
 * reconfigures it, so only an exact repeat of that resource's latest
 * (usage, stages) is dropped: Read|Write, Read, Read|Write sends all three.
 * The repeat changes nothing whether Metal replaces the declaration, updates
 * only the named stages, or unions usages. A full table only stops
 * remembering new resources. */
static inline bool
vm_ef_use(struct vm_ef_uses *u, uint64_t resource, uint32_t usage, uint32_t stages) {
  for (uint32_t i = 0; i < u->count; i++) {
    if (u->use[i].resource != resource)
      continue;
    if (u->use[i].usage == usage && u->use[i].stages == stages)
      return false;
    u->use[i].usage = usage;
    u->use[i].stages = stages;
    return true;
  }
  if (u->count < VM_EF_USES) {
    u->use[u->count].resource = resource;
    u->use[u->count].usage = usage;
    u->use[u->count].stages = stages;
    u->count++;
  }
  return true;
}

static inline bool
vm_ef_scalar(uint32_t *known, uint32_t bit, void *slot, const void *value, size_t size) {
  if ((*known & bit) && !memcmp(slot, value, size))
    return false;
  *known |= bit;
  memcpy(slot, value, size);
  return true;
}

/* A vertex, mesh or object slot written: the same slot of the other two is
 * no longer known (vm_render_filter, aliasing). */
static inline void
vm_rf_alias(struct vm_render_filter *f, enum vm_ef_stage stage, unsigned index) {
  if (stage == VM_EF_FRAGMENT)
    return;
  for (unsigned s = VM_EF_VERTEX; s <= VM_EF_OBJECT; s++) {
    if (s != (unsigned)stage)
      vm_ef_forget(&f->buffers[s], index);
  }
}

static inline bool
vm_rf_bind(struct vm_render_filter *f, enum vm_ef_stage stage, unsigned index, uint64_t object, uint64_t offset) {
  bool send = vm_ef_bind(&f->buffers[stage], index, object, offset);
  if (send)
    vm_rf_alias(f, stage, index);
  return send;
}

static inline bool
vm_rf_offset(struct vm_render_filter *f, enum vm_ef_stage stage, unsigned index, uint64_t offset) {
  bool send = vm_ef_offset(&f->buffers[stage], index, offset);
  if (send)
    vm_rf_alias(f, stage, index);
  return send;
}

static inline uint32_t
vm_ef_bit(bool send, uint32_t bit) {
  return send ? bit : 0;
}

/* The sends of one render command to make, as VM_EF_* bits. Updates the
 * shadow as if they were made. */
static inline uint32_t
vm_render_filter_cmd(struct vm_render_filter *f, const struct wmtcmd_base *cmd) {
  switch ((enum WMTRenderCommandType)cmd->type) {
  case WMTRenderCommandNop:
  case WMTRenderCommandDraw:
  case WMTRenderCommandDrawIndexed:
  case WMTRenderCommandDrawIndirect:
  case WMTRenderCommandDrawIndexedIndirect:
  case WMTRenderCommandDrawMeshThreadgroups:
  case WMTRenderCommandDrawMeshThreadgroupsIndirect:
  case WMTRenderCommandMemoryBarrier:
  case WMTRenderCommandWaitForFence:
  case WMTRenderCommandUpdateFence:
  case WMTRenderCommandDispatchThreadsPerTile:
  case WMTRenderCommandSetVisibilityMode:
    return VM_EF_ALL;
  case WMTRenderCommandUseResource: {
    const struct wmtcmd_render_useresource *c = (const void *)cmd;
    return vm_ef_bit(vm_ef_use(&f->uses, c->resource, (uint32_t)c->usage, (uint32_t)c->stages), VM_EF_EMIT);
  }
  case WMTRenderCommandSetVertexBuffer:
  case WMTRenderCommandSetFragmentBuffer:
  case WMTRenderCommandSetMeshBuffer:
  case WMTRenderCommandSetObjectBuffer: {
    const struct wmtcmd_render_setbuffer *c = (const void *)cmd;
    enum vm_ef_stage stage = cmd->type == WMTRenderCommandSetVertexBuffer ? VM_EF_VERTEX
                             : cmd->type == WMTRenderCommandSetFragmentBuffer ? VM_EF_FRAGMENT
                             : cmd->type == WMTRenderCommandSetMeshBuffer     ? VM_EF_MESH
                                                                              : VM_EF_OBJECT;
    return vm_ef_bit(vm_rf_bind(f, stage, c->index, c->buffer, c->offset), VM_EF_EMIT);
  }
  case WMTRenderCommandSetVertexBufferOffset:
  case WMTRenderCommandSetFragmentBufferOffset:
  case WMTRenderCommandSetMeshBufferOffset:
  case WMTRenderCommandSetObjectBufferOffset: {
    const struct wmtcmd_render_setbufferoffset *c = (const void *)cmd;
    enum vm_ef_stage stage = cmd->type == WMTRenderCommandSetVertexBufferOffset     ? VM_EF_VERTEX
                             : cmd->type == WMTRenderCommandSetFragmentBufferOffset ? VM_EF_FRAGMENT
                             : cmd->type == WMTRenderCommandSetMeshBufferOffset     ? VM_EF_MESH
                                                                                    : VM_EF_OBJECT;
    return vm_ef_bit(vm_rf_offset(f, stage, c->index, c->offset), VM_EF_EMIT);
  }
  case WMTRenderCommandSetFragmentBytes: {
    const struct wmtcmd_render_setbytes *c = (const void *)cmd;
    vm_ef_forget(&f->buffers[VM_EF_FRAGMENT], c->index);
    return VM_EF_ALL;
  }
  case WMTRenderCommandSetFragmentTexture: {
    const struct wmtcmd_render_settexture *c = (const void *)cmd;
    return vm_ef_bit(vm_ef_texture(&f->fragment_textures, c->index, c->texture), VM_EF_EMIT);
  }
  case WMTRenderCommandSetRasterizerState: {
    const struct wmtcmd_render_setrasterizerstate *c = (const void *)cmd;
    uint32_t fill = c->fill_mode, cull = c->cull_mode, clip = c->depth_clip_mode, winding = c->winding;
    uint32_t bias[3];
    memcpy(&bias[0], &c->depth_bias, 4);
    memcpy(&bias[1], &c->scole_scale, 4);
    memcpy(&bias[2], &c->depth_bias_clamp, 4);
    uint32_t send = 0;
    if (vm_ef_scalar(&f->known, VM_RF_FILL, &f->fill, &fill, 4))
      send |= VM_EF_FILL;
    if (vm_ef_scalar(&f->known, VM_RF_CULL, &f->cull, &cull, 4))
      send |= VM_EF_CULL;
    if (vm_ef_scalar(&f->known, VM_RF_CLIP, &f->clip, &clip, 4))
      send |= VM_EF_CLIP;
    if (vm_ef_scalar(&f->known, VM_RF_BIAS, f->bias, bias, sizeof(bias)))
      send |= VM_EF_BIAS;
    if (vm_ef_scalar(&f->known, VM_RF_WINDING, &f->winding, &winding, 4))
      send |= VM_EF_WINDING;
    return send;
  }
  case WMTRenderCommandSetViewports:
    f->known &= ~(uint32_t)VM_RF_VIEWPORT;
    return VM_EF_ALL;
  case WMTRenderCommandSetScissorRects:
    f->known &= ~(uint32_t)VM_RF_SCISSOR;
    return VM_EF_ALL;
  case WMTRenderCommandSetViewport: {
    const struct wmtcmd_render_setviewport *c = (const void *)cmd;
    uint64_t v[6];
    _Static_assert(sizeof(v) == sizeof(c->viewport), "viewport is six doubles");
    memcpy(v, &c->viewport, sizeof(v));
    return vm_ef_bit(vm_ef_scalar(&f->known, VM_RF_VIEWPORT, f->viewport, v, sizeof(v)), VM_EF_EMIT);
  }
  case WMTRenderCommandSetScissorRect: {
    const struct wmtcmd_render_setscissorrect *c = (const void *)cmd;
    uint64_t r[4];
    _Static_assert(sizeof(r) == sizeof(c->scissor_rect), "scissor is four u64");
    memcpy(r, &c->scissor_rect, sizeof(r));
    return vm_ef_bit(vm_ef_scalar(&f->known, VM_RF_SCISSOR, f->scissor, r, sizeof(r)), VM_EF_EMIT);
  }
  case WMTRenderCommandSetPSO: {
    const struct wmtcmd_render_setpso *c = (const void *)cmd;
    return vm_ef_bit(vm_ef_scalar(&f->known, VM_RF_PSO, &f->pso, &c->pso, 8), VM_EF_EMIT);
  }
  case WMTRenderCommandSetDepthStencilState: {
    const struct wmtcmd_render_setdepthstencilstate *c = (const void *)cmd;
    return vm_ef_bit(vm_ef_scalar(&f->known, VM_RF_DSS, &f->dss, &c->depth_stencil_state, 8), VM_EF_EMIT);
  }
  case WMTRenderCommandSetDSSO: {
    const struct wmtcmd_render_setdsso *c = (const void *)cmd;
    uint32_t stencil = c->stencil_ref;
    uint32_t send = 0;
    if (vm_ef_scalar(&f->known, VM_RF_DSS, &f->dss, &c->dsso, 8))
      send |= VM_EF_STATE;
    if (vm_ef_scalar(&f->known, VM_RF_STENCIL, &f->stencil, &stencil, 4))
      send |= VM_EF_STENCIL;
    return send;
  }
  case WMTRenderCommandSetBlendFactorAndStencilRef:
  case WMTRenderCommandSetBlendFactor: {
    const struct wmtcmd_render_setblendcolor *c = (const void *)cmd;
    uint32_t blend[4];
    memcpy(&blend[0], &c->red, 4);
    memcpy(&blend[1], &c->green, 4);
    memcpy(&blend[2], &c->blue, 4);
    memcpy(&blend[3], &c->alpha, 4);
    uint32_t send = 0;
    if (vm_ef_scalar(&f->known, VM_RF_BLEND, f->blend, blend, sizeof(blend)))
      send |= VM_EF_STATE;
    if (cmd->type == WMTRenderCommandSetBlendFactorAndStencilRef) {
      uint32_t stencil = c->stencil_ref;
      if (vm_ef_scalar(&f->known, VM_RF_STENCIL, &f->stencil, &stencil, 4))
        send |= VM_EF_STENCIL;
    }
    return send;
  }
  case WMTRenderCommandSetStencilRef: {
    const struct wmtcmd_render_setstencilref *c = (const void *)cmd;
    uint32_t stencil = c->stencil_ref;
    return vm_ef_bit(vm_ef_scalar(&f->known, VM_RF_STENCIL, &f->stencil, &stencil, 4), VM_EF_EMIT);
  }
  /* The DXMT draws: the buffer sends _MTLRenderCommandEncoder_encodeCommands
   * makes around each draw, plus VM_EF_DRAW. Each send is filtered in its own
   * statement, in the order the encoder makes them: the indirect draws bind
   * object slot SM50_BINDING_INDEX_INDIRECT_ARGUMENTS before the draw and
   * SM50_BINDING_INDEX_DRAW_ARGUMENTS after it, and both name slot 4, so the
   * second answer depends on the shadow the first one left. */
  case WMTRenderCommandDXMTGeometryDraw:
  case WMTRenderCommandDXMTTessellationMeshDraw: {
    uint64_t args = cmd->type == WMTRenderCommandDXMTGeometryDraw
                        ? ((const struct wmtcmd_render_dxmt_geometry_draw *)(const void *)cmd)->draw_arguments_offset
                        : ((const struct wmtcmd_render_dxmt_tessellation_mesh_draw *)(const void *)cmd)
                              ->draw_arguments_offset;
    uint32_t send = VM_EF_DRAW;
    if (vm_rf_offset(f, VM_EF_OBJECT, SM50_BINDING_INDEX_DRAW_ARGUMENTS, args))
      send |= VM_EF_SET0;
    return send;
  }
  case WMTRenderCommandDXMTGeometryDrawIndexed:
  case WMTRenderCommandDXMTTessellationMeshDrawIndexed: {
    uint64_t index_buffer, index_offset, args;
    if (cmd->type == WMTRenderCommandDXMTGeometryDrawIndexed) {
      const struct wmtcmd_render_dxmt_geometry_draw_indexed *c = (const void *)cmd;
      index_buffer = c->index_buffer;
      index_offset = c->index_buffer_offset;
      args = c->draw_arguments_offset;
    } else {
      const struct wmtcmd_render_dxmt_tessellation_mesh_draw_indexed *c = (const void *)cmd;
      index_buffer = c->index_buffer;
      index_offset = c->index_buffer_offset;
      args = c->draw_arguments_offset;
    }
    uint32_t send = VM_EF_DRAW;
    if (vm_rf_bind(f, VM_EF_OBJECT, SM50_BINDING_INDEX_INDEX_BUFFER, index_buffer, index_offset))
      send |= VM_EF_SET0;
    if (vm_rf_offset(f, VM_EF_OBJECT, SM50_BINDING_INDEX_DRAW_ARGUMENTS, args))
      send |= VM_EF_SET1;
    return send;
  }
  case WMTRenderCommandDXMTGeometryDrawIndirect:
  case WMTRenderCommandDXMTTessellationMeshDrawIndirect: {
    uint64_t indirect, indirect_offset, imm;
    if (cmd->type == WMTRenderCommandDXMTGeometryDrawIndirect) {
      const struct wmtcmd_render_dxmt_geometry_draw_indirect *c = (const void *)cmd;
      indirect = c->indirect_args_buffer;
      indirect_offset = c->indirect_args_offset;
      imm = c->imm_draw_arguments;
    } else {
      const struct wmtcmd_render_dxmt_tessellation_mesh_draw_indirect *c = (const void *)cmd;
      indirect = c->indirect_args_buffer;
      indirect_offset = c->indirect_args_offset;
      imm = c->imm_draw_arguments;
    }
    uint32_t send = VM_EF_DRAW;
    if (vm_rf_bind(f, VM_EF_OBJECT, SM50_BINDING_INDEX_INDIRECT_ARGUMENTS, indirect, indirect_offset))
      send |= VM_EF_SET0;
    /* the draw */
    if (vm_rf_bind(f, VM_EF_OBJECT, SM50_BINDING_INDEX_DRAW_ARGUMENTS, imm, 0))
      send |= VM_EF_SET1;
    return send;
  }
  case WMTRenderCommandDXMTGeometryDrawIndexedIndirect:
  case WMTRenderCommandDXMTTessellationMeshDrawIndexedIndirect: {
    uint64_t index_buffer, index_offset, indirect, indirect_offset, imm;
    if (cmd->type == WMTRenderCommandDXMTGeometryDrawIndexedIndirect) {
      const struct wmtcmd_render_dxmt_geometry_draw_indexed_indirect *c = (const void *)cmd;
      index_buffer = c->index_buffer;
      index_offset = c->index_buffer_offset;
      indirect = c->indirect_args_buffer;
      indirect_offset = c->indirect_args_offset;
      imm = c->imm_draw_arguments;
    } else {
      const struct wmtcmd_render_dxmt_tessellation_mesh_draw_indexed_indirect *c = (const void *)cmd;
      index_buffer = c->index_buffer;
      index_offset = c->index_buffer_offset;
      indirect = c->indirect_args_buffer;
      indirect_offset = c->indirect_args_offset;
      imm = c->imm_draw_arguments;
    }
    uint32_t send = VM_EF_DRAW;
    if (vm_rf_bind(f, VM_EF_OBJECT, SM50_BINDING_INDEX_INDEX_BUFFER, index_buffer, index_offset))
      send |= VM_EF_SET0;
    if (vm_rf_bind(f, VM_EF_OBJECT, SM50_BINDING_INDEX_INDIRECT_ARGUMENTS, indirect, indirect_offset))
      send |= VM_EF_SET1;
    /* the draw */
    if (vm_rf_bind(f, VM_EF_OBJECT, SM50_BINDING_INDEX_DRAW_ARGUMENTS, imm, 0))
      send |= VM_EF_SET2;
    return send;
  }
  case WMTRenderCommandExecuteCommandsInBuffer:
  default:
    /* An indirect command buffer may leave any binding behind; a command
     * the filter does not know may set anything. */
    vm_render_filter_reset(f);
    return VM_EF_ALL;
  }
}

/* The sends of one compute command to make. The threadgroup size a SetPSO
 * carries is the caller's own state and is always taken. */
static inline uint32_t
vm_compute_filter_cmd(struct vm_compute_filter *f, const struct wmtcmd_base *cmd) {
  switch ((enum WMTComputeCommandType)cmd->type) {
  case WMTComputeCommandNop:
  case WMTComputeCommandDispatch:
  case WMTComputeCommandDispatchThreads:
  case WMTComputeCommandDispatchIndirect:
  case WMTComputeCommandUpdateFence:
  case WMTComputeCommandWaitForFence:
  case WMTComputeCommandMemoryBarrier:
    return VM_EF_ALL;
  case WMTComputeCommandSetPSO: {
    const struct wmtcmd_compute_setpso *c = (const void *)cmd;
    return vm_ef_bit(vm_ef_scalar(&f->known, VM_CF_PSO, &f->pso, &c->pso, 8), VM_EF_EMIT);
  }
  case WMTComputeCommandSetBuffer: {
    const struct wmtcmd_compute_setbuffer *c = (const void *)cmd;
    return vm_ef_bit(vm_ef_bind(&f->buffers, c->index, c->buffer, c->offset), VM_EF_EMIT);
  }
  case WMTComputeCommandSetBufferOffset: {
    const struct wmtcmd_compute_setbufferoffset *c = (const void *)cmd;
    return vm_ef_bit(vm_ef_offset(&f->buffers, c->index, c->offset), VM_EF_EMIT);
  }
  case WMTComputeCommandSetBytes: {
    const struct wmtcmd_compute_setbytes *c = (const void *)cmd;
    vm_ef_forget(&f->buffers, c->index);
    return VM_EF_ALL;
  }
  case WMTComputeCommandSetTexture: {
    const struct wmtcmd_compute_settexture *c = (const void *)cmd;
    return vm_ef_bit(vm_ef_texture(&f->textures, c->index, c->texture), VM_EF_EMIT);
  }
  case WMTComputeCommandUseResource: {
    const struct wmtcmd_compute_useresource *c = (const void *)cmd;
    return vm_ef_bit(vm_ef_use(&f->uses, c->resource, (uint32_t)c->usage, 0), VM_EF_EMIT);
  }
  case WMTComputeCommandExecuteCommandsInBuffer:
  default:
    vm_compute_filter_reset(f);
    return VM_EF_ALL;
  }
}

#endif
