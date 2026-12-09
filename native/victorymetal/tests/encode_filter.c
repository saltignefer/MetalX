/* Host test of src/unix/encode_filter.h (VICTORY_METAL_BRIDGE_ENCODE_FAST).
 *
 * Random render and compute chains run through a model encoder twice: once
 * with every send (the filter off) and once with only the sends the filter
 * keeps, applied as _MTL*CommandEncoder_encodeCommands applies them. At
 * every draw, dispatch and at the end both encoders must hold the same
 * state and the same residency. The vertex, mesh and object tables run both
 * as separate tables and as one shared table, and residency is kept under
 * both readings of a repeated useResource:usage:stages: (the latest call
 * replaces the resource's declaration, or it sets the usage of only the
 * stages it names), so the filter is right whichever Metal does. Mutants of
 * the filter must be caught.
 *
 * cc -std=gnu2x -O1 -Wall -Wextra -Werror -I native/victorymetal/src \
 *    -I native/victorymetal/src/airconv native/victorymetal/tests/encode_filter.c */
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "winemetal.h"
#include "airconv_public.h"

/* Mutants: each breaks one rule of the filter. */
static int mutant;
#define MUT(n) (mutant == (n))
#define MUTANTS 6

#undef memcmp
#define memcmp(a, b, n) (MUT(1) ? 0 : memcmp(a, b, n))
#include "../src/unix/encode_filter.h"
#undef memcmp

/* ---- model encoder ---------------------------------------------------- */

#define SLOTS 8 /* buffer slots exercised (SM50 indices 3 and 4 included) */
#define TEXS 4
#define UNKNOWN_HANDLE 0xdeadull

struct mbuf {
  uint64_t object, offset;
  bool bytes;
};

struct model {
  bool shared; /* vertex, mesh and object share one table */
  uint64_t pso, dss, tg;
  uint32_t fill, cull, clip, winding, stencil;
  uint32_t bias[3], blend[4];
  uint32_t viewports;
  uint64_t viewport[6], scissor[4];
  uint32_t scissors;
  struct mbuf buf[4][SLOTS];
  uint64_t tex[TEXS];
  uint32_t uses;
  /* One entry per resource. (u, s): the latest call, which replaces the
   * declaration. stage[b]: the usage of render stage bit b set by the latest
   * call naming it (bit 32: compute), which updates only the named stages. */
  struct {
    uint64_t r;
    uint32_t u, s;
    uint32_t stage[33];
  } use[256];
};

static struct mbuf *
mslot(struct model *m, unsigned stage, unsigned index) {
  if (m->shared && stage != VM_EF_FRAGMENT)
    stage = VM_EF_VERTEX;
  return &m->buf[stage][index];
}

static void
m_bind(struct model *m, unsigned stage, unsigned index, uint64_t object, uint64_t offset) {
  *mslot(m, stage, index) = (struct mbuf){object, offset, false};
}

static void
m_offset(struct model *m, unsigned stage, unsigned index, uint64_t offset) {
  mslot(m, stage, index)->offset = offset;
}

static void
m_use(struct model *m, uint64_t r, uint32_t u, uint32_t s) {
  uint32_t i = 0;
  while (i < m->uses && m->use[i].r != r)
    i++;
  if (i == m->uses) {
    assert(m->uses < 256);
    memset(&m->use[i], 0, sizeof(m->use[i]));
    m->use[i].r = r;
    m->uses++;
  }
  m->use[i].u = u;
  m->use[i].s = s;
  if (!s)
    m->use[i].stage[32] = u;
  for (unsigned b = 0; b < 32; b++)
    if (s & (1u << b))
      m->use[i].stage[b] = u;
}

static uint64_t rng = 88172645463325252ull;
static uint64_t
rnd(void) {
  rng ^= rng << 13;
  rng ^= rng >> 7;
  rng ^= rng << 17;
  return rng;
}
static uint64_t
pick(uint64_t n) {
  return rnd() % n;
}

/* An indirect command buffer may leave any state: both encoders get the
 * same scramble (same seed). */
static void
m_scramble(struct model *m, uint64_t seed) {
  uint64_t save = rng;
  rng = seed | 1;
  m->pso = pick(3) + 1;
  m->stencil = (uint32_t)pick(3);
  for (unsigned s = 0; s < 4; s++)
    for (unsigned i = 0; i < SLOTS; i++)
      m->buf[s][i] = (struct mbuf){pick(3) + 1, pick(3), false};
  for (unsigned i = 0; i < TEXS; i++)
    m->tex[i] = pick(3) + 1;
  rng = save;
}

static int
use_cmp(const void *a, const void *b) {
  uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
  return x < y ? -1 : x > y;
}

static bool
m_equal(struct model *a, struct model *b) {
  if (a->uses != b->uses)
    return false;
  qsort(a->use, a->uses, sizeof(a->use[0]), use_cmp);
  qsort(b->use, b->uses, sizeof(b->use[0]), use_cmp);
  for (uint32_t i = 0; i < a->uses; i++)
    if (a->use[i].r != b->use[i].r || a->use[i].u != b->use[i].u || a->use[i].s != b->use[i].s ||
        memcmp(a->use[i].stage, b->use[i].stage, sizeof(a->use[i].stage)))
      return false;
  for (unsigned s = 0; s < 4; s++)
    for (unsigned i = 0; i < SLOTS; i++) {
      const struct mbuf *x = &a->buf[s][i], *y = &b->buf[s][i];
      if (x->object != y->object || x->offset != y->offset || x->bytes != y->bytes)
        return false;
    }
#define SAME(field) (!memcmp(&a->field, &b->field, sizeof(a->field)))
  return SAME(pso) && SAME(dss) && SAME(tg) && SAME(fill) && SAME(cull) && SAME(clip) && SAME(winding) &&
         SAME(stencil) && SAME(bias) && SAME(blend) && SAME(viewports) && SAME(viewport) && SAME(scissor) &&
         SAME(scissors) && SAME(tex);
#undef SAME
}

/* ---- commands --------------------------------------------------------- */

union rcmd {
  struct wmtcmd_base base;
  struct wmtcmd_render_setbuffer buffer;
  struct wmtcmd_render_setbufferoffset offset;
  struct wmtcmd_render_setbytes bytes;
  struct wmtcmd_render_settexture texture;
  struct wmtcmd_render_useresource use;
  struct wmtcmd_render_setrasterizerstate raster;
  struct wmtcmd_render_setviewport viewport;
  struct wmtcmd_render_setviewports viewports;
  struct wmtcmd_render_setscissorrect scissor;
  struct wmtcmd_render_setscissorrects scissors;
  struct wmtcmd_render_setpso pso;
  struct wmtcmd_render_setdepthstencilstate dss;
  struct wmtcmd_render_setdsso dsso;
  struct wmtcmd_render_setblendcolor blend;
  struct wmtcmd_render_setstencilref stencil;
  struct wmtcmd_render_executecommands icb;
  struct wmtcmd_render_dxmt_geometry_draw gd;
  struct wmtcmd_render_dxmt_geometry_draw_indexed gdi;
  struct wmtcmd_render_dxmt_geometry_draw_indirect gdx;
  struct wmtcmd_render_dxmt_geometry_draw_indexed_indirect gdix;
  struct wmtcmd_render_dxmt_tessellation_mesh_draw td;
  struct wmtcmd_render_dxmt_tessellation_mesh_draw_indexed tdi;
  struct wmtcmd_render_dxmt_tessellation_mesh_draw_indirect tdx;
  struct wmtcmd_render_dxmt_tessellation_mesh_draw_indexed_indirect tdix;
  uint8_t raw[160];
};

static float
fbits(uint32_t v) {
  float f;
  memcpy(&f, &v, 4);
  return f;
}

static const uint32_t float_pool[] = {0, 0x80000000u, 0x3f800000u, 0x7fc00000u, 0x7fc00001u};

static void
random_render(union rcmd *c) {
  memset(c, 0, sizeof(*c));
  static const uint16_t kinds[] = {
      WMTRenderCommandSetVertexBuffer, WMTRenderCommandSetVertexBufferOffset, WMTRenderCommandSetFragmentBuffer,
      WMTRenderCommandSetFragmentBufferOffset, WMTRenderCommandSetMeshBuffer, WMTRenderCommandSetMeshBufferOffset,
      WMTRenderCommandSetObjectBuffer, WMTRenderCommandSetObjectBufferOffset, WMTRenderCommandSetFragmentBytes,
      WMTRenderCommandSetFragmentTexture, WMTRenderCommandUseResource, WMTRenderCommandSetRasterizerState,
      WMTRenderCommandSetViewport, WMTRenderCommandSetViewports, WMTRenderCommandSetScissorRect,
      WMTRenderCommandSetScissorRects, WMTRenderCommandSetPSO, WMTRenderCommandSetDepthStencilState,
      WMTRenderCommandSetDSSO, WMTRenderCommandSetBlendFactor, WMTRenderCommandSetBlendFactorAndStencilRef,
      WMTRenderCommandSetStencilRef, WMTRenderCommandDraw, WMTRenderCommandMemoryBarrier,
      WMTRenderCommandExecuteCommandsInBuffer, WMTRenderCommandDXMTGeometryDraw,
      WMTRenderCommandDXMTGeometryDrawIndexed, WMTRenderCommandDXMTGeometryDrawIndirect,
      WMTRenderCommandDXMTGeometryDrawIndexedIndirect, WMTRenderCommandDXMTTessellationMeshDraw,
      WMTRenderCommandDXMTTessellationMeshDrawIndexed, WMTRenderCommandDXMTTessellationMeshDrawIndirect,
      WMTRenderCommandDXMTTessellationMeshDrawIndexedIndirect, Unused1,
  };
  c->base.type = kinds[pick(sizeof(kinds) / sizeof(kinds[0]))];
  uint64_t h = pick(3) + 1, o = pick(3) * 16, h2 = pick(3) + 1, o2 = pick(3) * 16, h3 = pick(3) + 1;
  uint8_t idx = (uint8_t)pick(SLOTS);
  switch (c->base.type) {
  case WMTRenderCommandSetVertexBuffer:
  case WMTRenderCommandSetFragmentBuffer:
  case WMTRenderCommandSetMeshBuffer:
  case WMTRenderCommandSetObjectBuffer:
    c->buffer.buffer = h;
    c->buffer.offset = o;
    c->buffer.index = idx;
    break;
  case WMTRenderCommandSetVertexBufferOffset:
  case WMTRenderCommandSetFragmentBufferOffset:
  case WMTRenderCommandSetMeshBufferOffset:
  case WMTRenderCommandSetObjectBufferOffset:
    c->offset.offset = o;
    c->offset.index = idx;
    break;
  case WMTRenderCommandSetFragmentBytes:
    c->bytes.index = idx;
    break;
  case WMTRenderCommandSetFragmentTexture:
    c->texture.texture = h;
    c->texture.index = (uint8_t)pick(TEXS);
    break;
  case WMTRenderCommandUseResource:
    /* Read, Write, Read|Write over Vertex, Fragment, Vertex|Fragment. */
    c->use.resource = h;
    c->use.usage = (enum WMTResourceUsage)(pick(3) + 1);
    c->use.stages = (enum WMTRenderStages)(pick(3) + 1);
    break;
  case WMTRenderCommandSetRasterizerState:
    c->raster.fill_mode = (enum WMTTriangleFillMode)pick(2);
    c->raster.cull_mode = (enum WMTCullMode)pick(2);
    c->raster.depth_clip_mode = (enum WMTDepthClipMode)pick(2);
    c->raster.winding = (enum WMTWinding)pick(2);
    c->raster.depth_bias = fbits(float_pool[pick(5)]);
    c->raster.scole_scale = fbits(float_pool[pick(5)]);
    c->raster.depth_bias_clamp = fbits(float_pool[pick(5)]);
    break;
  case WMTRenderCommandSetViewport:
    c->viewport.viewport.width = (double)pick(2);
    c->viewport.viewport.zfar = pick(2) ? -0.0 : 0.0;
    break;
  case WMTRenderCommandSetScissorRect:
    c->scissor.scissor_rect.width = pick(2);
    break;
  case WMTRenderCommandSetPSO:
    c->pso.pso = h;
    break;
  case WMTRenderCommandSetDepthStencilState:
    c->dss.depth_stencil_state = h;
    break;
  case WMTRenderCommandSetDSSO:
    c->dsso.dsso = h;
    c->dsso.stencil_ref = (uint8_t)pick(2);
    break;
  case WMTRenderCommandSetBlendFactor:
  case WMTRenderCommandSetBlendFactorAndStencilRef:
    c->blend.red = fbits(float_pool[pick(5)]);
    c->blend.alpha = fbits(float_pool[pick(5)]);
    c->blend.stencil_ref = (uint8_t)pick(2);
    break;
  case WMTRenderCommandSetStencilRef:
    c->stencil.stencil_ref = (uint8_t)pick(2);
    break;
  case WMTRenderCommandExecuteCommandsInBuffer:
    c->icb.indirect_command_buffer = rnd();
    break;
  case WMTRenderCommandDXMTGeometryDraw:
    c->gd.draw_arguments_offset = o;
    break;
  case WMTRenderCommandDXMTTessellationMeshDraw:
    c->td.draw_arguments_offset = o;
    break;
  case WMTRenderCommandDXMTGeometryDrawIndexed:
    c->gdi.draw_arguments_offset = o;
    c->gdi.index_buffer = h;
    c->gdi.index_buffer_offset = o2;
    break;
  case WMTRenderCommandDXMTTessellationMeshDrawIndexed:
    c->tdi.draw_arguments_offset = o;
    c->tdi.index_buffer = h;
    c->tdi.index_buffer_offset = o2;
    break;
  case WMTRenderCommandDXMTGeometryDrawIndirect:
    c->gdx.imm_draw_arguments = h;
    c->gdx.indirect_args_buffer = h2;
    c->gdx.indirect_args_offset = o;
    break;
  case WMTRenderCommandDXMTTessellationMeshDrawIndirect:
    c->tdx.imm_draw_arguments = h;
    c->tdx.indirect_args_buffer = h2;
    c->tdx.indirect_args_offset = o;
    break;
  case WMTRenderCommandDXMTGeometryDrawIndexedIndirect:
    c->gdix.imm_draw_arguments = h;
    c->gdix.indirect_args_buffer = h2;
    c->gdix.indirect_args_offset = o;
    c->gdix.index_buffer = h3;
    c->gdix.index_buffer_offset = o2;
    break;
  case WMTRenderCommandDXMTTessellationMeshDrawIndexedIndirect:
    c->tdix.imm_draw_arguments = h;
    c->tdix.indirect_args_buffer = h2;
    c->tdix.indirect_args_offset = o;
    c->tdix.index_buffer = h3;
    c->tdix.index_buffer_offset = o2;
    break;
  default:
    break;
  }
}

/* A draw reads the state: the two encoders must agree. */
static int draws_checked;
static bool
observe(struct model *a, struct model *b) {
  draws_checked++;
  return m_equal(a, b);
}

/* Applies the sends of `c` in `send` as _MTLRenderCommandEncoder_encodeCommands
 * does. Returns true when the command is a draw. */
static bool
apply_render(struct model *m, const union rcmd *c, uint32_t send) {
  if (!send)
    return false;
  const unsigned D = SM50_BINDING_INDEX_DRAW_ARGUMENTS, I = SM50_BINDING_INDEX_INDEX_BUFFER;
  switch (c->base.type) {
  case WMTRenderCommandSetVertexBuffer:
    m_bind(m, VM_EF_VERTEX, c->buffer.index, c->buffer.buffer, c->buffer.offset);
    return false;
  case WMTRenderCommandSetFragmentBuffer:
    m_bind(m, VM_EF_FRAGMENT, c->buffer.index, c->buffer.buffer, c->buffer.offset);
    return false;
  case WMTRenderCommandSetMeshBuffer:
    m_bind(m, VM_EF_MESH, c->buffer.index, c->buffer.buffer, c->buffer.offset);
    return false;
  case WMTRenderCommandSetObjectBuffer:
    m_bind(m, VM_EF_OBJECT, c->buffer.index, c->buffer.buffer, c->buffer.offset);
    return false;
  case WMTRenderCommandSetVertexBufferOffset:
    m_offset(m, VM_EF_VERTEX, c->offset.index, c->offset.offset);
    return false;
  case WMTRenderCommandSetFragmentBufferOffset:
    m_offset(m, VM_EF_FRAGMENT, c->offset.index, c->offset.offset);
    return false;
  case WMTRenderCommandSetMeshBufferOffset:
    m_offset(m, VM_EF_MESH, c->offset.index, c->offset.offset);
    return false;
  case WMTRenderCommandSetObjectBufferOffset:
    m_offset(m, VM_EF_OBJECT, c->offset.index, c->offset.offset);
    return false;
  case WMTRenderCommandSetFragmentBytes:
    *mslot(m, VM_EF_FRAGMENT, c->bytes.index) = (struct mbuf){0, 0, true};
    return false;
  case WMTRenderCommandSetFragmentTexture:
    m->tex[c->texture.index] = c->texture.texture;
    return false;
  case WMTRenderCommandUseResource:
    m_use(m, c->use.resource, c->use.usage, c->use.stages);
    return false;
  case WMTRenderCommandSetRasterizerState:
    if (send & VM_EF_FILL)
      m->fill = c->raster.fill_mode;
    if (send & VM_EF_CULL)
      m->cull = c->raster.cull_mode;
    if (send & VM_EF_CLIP)
      m->clip = c->raster.depth_clip_mode;
    if (send & VM_EF_BIAS) {
      memcpy(&m->bias[0], &c->raster.depth_bias, 4);
      memcpy(&m->bias[1], &c->raster.scole_scale, 4);
      memcpy(&m->bias[2], &c->raster.depth_bias_clamp, 4);
    }
    if (send & VM_EF_WINDING)
      m->winding = c->raster.winding;
    return false;
  case WMTRenderCommandSetViewport:
    m->viewports = 1;
    memcpy(m->viewport, &c->viewport.viewport, sizeof(m->viewport));
    return false;
  case WMTRenderCommandSetViewports:
    m->viewports = 2;
    m->viewport[0] = UNKNOWN_HANDLE;
    return false;
  case WMTRenderCommandSetScissorRect:
    m->scissors = 1;
    memcpy(m->scissor, &c->scissor.scissor_rect, sizeof(m->scissor));
    return false;
  case WMTRenderCommandSetScissorRects:
    m->scissors = 2;
    m->scissor[0] = UNKNOWN_HANDLE;
    return false;
  case WMTRenderCommandSetPSO:
    m->pso = c->pso.pso;
    return false;
  case WMTRenderCommandSetDepthStencilState:
    m->dss = c->dss.depth_stencil_state;
    return false;
  case WMTRenderCommandSetDSSO:
    if (send & VM_EF_STATE)
      m->dss = c->dsso.dsso;
    if (send & VM_EF_STENCIL)
      m->stencil = c->dsso.stencil_ref;
    return false;
  case WMTRenderCommandSetBlendFactor:
  case WMTRenderCommandSetBlendFactorAndStencilRef:
    if (send & VM_EF_STATE) {
      memcpy(&m->blend[0], &c->blend.red, 4);
      memcpy(&m->blend[1], &c->blend.green, 4);
      memcpy(&m->blend[2], &c->blend.blue, 4);
      memcpy(&m->blend[3], &c->blend.alpha, 4);
    }
    if (c->base.type == WMTRenderCommandSetBlendFactorAndStencilRef && (send & VM_EF_STENCIL))
      m->stencil = c->blend.stencil_ref;
    return false;
  case WMTRenderCommandSetStencilRef:
    m->stencil = c->stencil.stencil_ref;
    return false;
  case WMTRenderCommandExecuteCommandsInBuffer:
    m_scramble(m, c->icb.indirect_command_buffer);
    return false;
  case WMTRenderCommandDraw:
    return true;
  case WMTRenderCommandDXMTGeometryDraw:
  case WMTRenderCommandDXMTTessellationMeshDraw:
    if (send & VM_EF_SET0)
      m_offset(m, VM_EF_OBJECT, D, c->gd.draw_arguments_offset);
    return true;
  case WMTRenderCommandDXMTGeometryDrawIndexed:
    if (send & VM_EF_SET0)
      m_bind(m, VM_EF_OBJECT, I, c->gdi.index_buffer, c->gdi.index_buffer_offset);
    if (send & VM_EF_SET1)
      m_offset(m, VM_EF_OBJECT, D, c->gdi.draw_arguments_offset);
    return true;
  case WMTRenderCommandDXMTTessellationMeshDrawIndexed:
    if (send & VM_EF_SET0)
      m_bind(m, VM_EF_OBJECT, I, c->tdi.index_buffer, c->tdi.index_buffer_offset);
    if (send & VM_EF_SET1)
      m_offset(m, VM_EF_OBJECT, D, c->tdi.draw_arguments_offset);
    return true;
  default:
    return false;
  }
}

/* Mutant 5, the filter of 15f74f5b: every (resource, usage, stages) seen is
 * remembered for good, so Read|Write, Read, Read|Write drops the third. */
static struct {
  uint32_t count;
  struct {
    uint64_t r;
    uint32_t u, s;
  } use[256];
} old_uses;

static bool
old_use(uint64_t r, uint32_t u, uint32_t s) {
  for (uint32_t i = 0; i < old_uses.count; i++)
    if (old_uses.use[i].r == r && old_uses.use[i].u == u && old_uses.use[i].s == s)
      return false;
  if (old_uses.count < 256) {
    old_uses.use[old_uses.count].r = r;
    old_uses.use[old_uses.count].u = u;
    old_uses.use[old_uses.count].s = s;
    old_uses.count++;
  }
  return true;
}

/* The indirect DXMT draws set a slot, draw, then set it again: the draw
 * sees the state between. False when the two encoders disagreed. */
static bool
run_render_cmd(struct model *full, struct model *fast, struct vm_render_filter *f, const union rcmd *c) {
  const unsigned D = SM50_BINDING_INDEX_DRAW_ARGUMENTS, I = SM50_BINDING_INDEX_INDEX_BUFFER,
                 X = SM50_BINDING_INDEX_INDIRECT_ARGUMENTS;
  struct vm_render_filter before = *f;
  uint32_t send = vm_render_filter_cmd(f, &c->base);
  if (MUT(2) && c->base.type == WMTRenderCommandSetFragmentBytes)
    send = 0;
  if (MUT(5) && c->base.type == WMTRenderCommandUseResource)
    send = old_use(c->use.resource, c->use.usage, c->use.stages) ? VM_EF_EMIT : 0;
  uint16_t t = c->base.type;
  if (t == WMTRenderCommandDXMTGeometryDrawIndirect || t == WMTRenderCommandDXMTTessellationMeshDrawIndirect ||
      t == WMTRenderCommandDXMTGeometryDrawIndexedIndirect ||
      t == WMTRenderCommandDXMTTessellationMeshDrawIndexedIndirect) {
    bool indexed = t == WMTRenderCommandDXMTGeometryDrawIndexedIndirect ||
                   t == WMTRenderCommandDXMTTessellationMeshDrawIndexedIndirect;
    uint64_t imm, ind, ind_off, ib = 0, ib_off = 0;
    if (t == WMTRenderCommandDXMTGeometryDrawIndirect) {
      imm = c->gdx.imm_draw_arguments, ind = c->gdx.indirect_args_buffer, ind_off = c->gdx.indirect_args_offset;
    } else if (t == WMTRenderCommandDXMTTessellationMeshDrawIndirect) {
      imm = c->tdx.imm_draw_arguments, ind = c->tdx.indirect_args_buffer, ind_off = c->tdx.indirect_args_offset;
    } else if (t == WMTRenderCommandDXMTGeometryDrawIndexedIndirect) {
      imm = c->gdix.imm_draw_arguments, ind = c->gdix.indirect_args_buffer, ind_off = c->gdix.indirect_args_offset;
      ib = c->gdix.index_buffer, ib_off = c->gdix.index_buffer_offset;
    } else {
      imm = c->tdix.imm_draw_arguments, ind = c->tdix.indirect_args_buffer, ind_off = c->tdix.indirect_args_offset;
      ib = c->tdix.index_buffer, ib_off = c->tdix.index_buffer_offset;
    }
    assert(send & VM_EF_DRAW);
    uint32_t b_ind = indexed ? VM_EF_SET1 : VM_EF_SET0, b_imm = indexed ? VM_EF_SET2 : VM_EF_SET1;
    if (MUT(6)) {
      /* The restore filtered before the indirect bind, as `f(a) | f(b)` may
       * evaluate: it answers against the slot the draw has not yet changed. */
      *f = before;
      send = VM_EF_DRAW;
      if (indexed && vm_rf_bind(f, VM_EF_OBJECT, I, ib, ib_off))
        send |= VM_EF_SET0;
      bool restore = vm_rf_bind(f, VM_EF_OBJECT, D, imm, 0);
      if (vm_rf_bind(f, VM_EF_OBJECT, X, ind, ind_off))
        send |= b_ind;
      if (restore)
        send |= b_imm;
    }
    if (indexed) {
      m_bind(full, VM_EF_OBJECT, I, ib, ib_off);
      if (send & VM_EF_SET0)
        m_bind(fast, VM_EF_OBJECT, I, ib, ib_off);
    }
    m_bind(full, VM_EF_OBJECT, X, ind, ind_off);
    if (send & b_ind)
      m_bind(fast, VM_EF_OBJECT, X, ind, ind_off);
    if (!observe(full, fast))
      return false;
    m_bind(full, VM_EF_OBJECT, D, imm, 0);
    if (send & b_imm)
      m_bind(fast, VM_EF_OBJECT, D, imm, 0);
    return true;
  }
  bool draw = apply_render(full, c, VM_EF_ALL);
  apply_render(fast, c, send);
  if (draw && !(send & (VM_EF_DRAW | VM_EF_EMIT)))
    return false; /* a draw was dropped */
  return !draw || observe(full, fast);
}

/* ---- compute ---------------------------------------------------------- */

union ccmd {
  struct wmtcmd_base base;
  struct wmtcmd_compute_setpso pso;
  struct wmtcmd_compute_setbuffer buffer;
  struct wmtcmd_compute_setbufferoffset offset;
  struct wmtcmd_compute_setbytes bytes;
  struct wmtcmd_compute_settexture texture;
  struct wmtcmd_compute_useresource use;
  struct wmtcmd_compute_executecommands icb;
  uint8_t raw[96];
};

static void
random_compute(union ccmd *c) {
  memset(c, 0, sizeof(*c));
  static const uint16_t kinds[] = {
      WMTComputeCommandNop,         WMTComputeCommandDispatch,    WMTComputeCommandSetPSO,
      WMTComputeCommandSetBuffer,   WMTComputeCommandSetBufferOffset, WMTComputeCommandUseResource,
      WMTComputeCommandSetBytes,    WMTComputeCommandSetTexture,  WMTComputeCommandMemoryBarrier,
      WMTComputeCommandExecuteCommandsInBuffer, 77,
  };
  c->base.type = kinds[pick(sizeof(kinds) / sizeof(kinds[0]))];
  uint64_t h = pick(3) + 1, o = pick(3) * 16;
  uint8_t idx = (uint8_t)pick(SLOTS);
  switch (c->base.type) {
  case WMTComputeCommandSetPSO:
    c->pso.pso = h;
    c->pso.threadgroup_size.width = pick(2) + 1;
    break;
  case WMTComputeCommandSetBuffer:
    c->buffer.buffer = h;
    c->buffer.offset = o;
    c->buffer.index = idx;
    break;
  case WMTComputeCommandSetBufferOffset:
    c->offset.offset = o;
    c->offset.index = idx;
    break;
  case WMTComputeCommandSetBytes:
    c->bytes.index = idx;
    break;
  case WMTComputeCommandSetTexture:
    c->texture.texture = h;
    c->texture.index = (uint8_t)pick(TEXS);
    break;
  case WMTComputeCommandUseResource:
    c->use.resource = h;
    c->use.usage = (enum WMTResourceUsage)(pick(3) + 1);
    break;
  case WMTComputeCommandExecuteCommandsInBuffer:
    c->icb.indirect_command_buffer = rnd();
    break;
  }
}

/* As _MTLComputeCommandEncoder_encodeCommands: the threadgroup size of a
 * SetPSO is taken whether or not the pipeline is sent. */
static bool
apply_compute(struct model *m, const union ccmd *c, uint32_t send) {
  switch (c->base.type) {
  case WMTComputeCommandSetPSO:
    if (send)
      m->pso = c->pso.pso;
    if (!MUT(3) || send)
      m->tg = c->pso.threadgroup_size.width;
    return false;
  case WMTComputeCommandSetBuffer:
    if (send)
      m_bind(m, VM_EF_VERTEX, c->buffer.index, c->buffer.buffer, c->buffer.offset);
    return false;
  case WMTComputeCommandSetBufferOffset:
    if (send)
      m_offset(m, VM_EF_VERTEX, c->offset.index, c->offset.offset);
    return false;
  case WMTComputeCommandSetBytes:
    if (send)
      *mslot(m, VM_EF_VERTEX, c->bytes.index) = (struct mbuf){0, 0, true};
    return false;
  case WMTComputeCommandSetTexture:
    if (send)
      m->tex[c->texture.index] = c->texture.texture;
    return false;
  case WMTComputeCommandUseResource:
    if (send)
      m_use(m, c->use.resource, c->use.usage, 0);
    return false;
  case WMTComputeCommandExecuteCommandsInBuffer:
    if (send)
      m_scramble(m, c->icb.indirect_command_buffer);
    return false;
  case WMTComputeCommandDispatch:
    return send != 0;
  default:
    return false;
  }
}

/* ---- driver ----------------------------------------------------------- */

static uint64_t commands, dropped;

/* One random chain. False when the two encoders disagreed. */
static bool
render_chain(bool shared, unsigned length) {
  static struct model full, fast;
  memset(&full, 0, sizeof(full));
  full.shared = shared;
  /* The encoder starts in a state the filter does not know. */
  m_scramble(&full, rnd());
  fast = full;
  struct vm_render_filter f;
  vm_render_filter_reset(&f);
  old_uses.count = 0;
  for (unsigned i = 0; i < length; i++) {
    union rcmd c;
    random_render(&c);
    struct vm_render_filter probe = f;
    commands++;
    dropped += !vm_render_filter_cmd(&probe, &c.base);
    if (!run_render_cmd(&full, &fast, &f, &c))
      return false;
  }
  return observe(&full, &fast);
}

static bool
compute_chain(unsigned length) {
  static struct model full, fast;
  memset(&full, 0, sizeof(full));
  m_scramble(&full, rnd());
  fast = full;
  struct vm_compute_filter f;
  vm_compute_filter_reset(&f);
  old_uses.count = 0;
  for (unsigned i = 0; i < length; i++) {
    union ccmd c;
    random_compute(&c);
    uint32_t send = vm_compute_filter_cmd(&f, &c.base);
    if (MUT(4) && c.base.type == WMTComputeCommandUseResource)
      f.uses.count = 0, send = 0;
    if (MUT(5) && c.base.type == WMTComputeCommandUseResource)
      send = old_use(c.use.resource, c.use.usage, 0) ? VM_EF_EMIT : 0;
    bool draw = apply_compute(&full, &c, VM_EF_ALL);
    apply_compute(&fast, &c, send);
    if (draw && !observe(&full, &fast))
      return false;
  }
  return observe(&full, &fast);
}

static bool
suite(unsigned chains) {
  for (unsigned n = 0; n < chains; n++) {
    unsigned length = 1 + (unsigned)pick(60);
    if (!render_chain(n & 1, length) || !compute_chain(length))
      return false;
  }
  return true;
}

static uint32_t
use_cmd(struct vm_render_filter *f, uint64_t r, uint32_t usage, uint32_t stages) {
  union rcmd c;
  memset(&c, 0, sizeof(c));
  c.base.type = WMTRenderCommandUseResource;
  c.use.resource = r;
  c.use.usage = (enum WMTResourceUsage)usage;
  c.use.stages = (enum WMTRenderStages)stages;
  return vm_render_filter_cmd(f, &c.base);
}

/* A later useResource reconfigures the resource: a return to an earlier
 * (usage, stages) is sent again. */
static void
directed_uses(void) {
  const uint32_t R = WMTResourceUsageRead, W = WMTResourceUsageWrite, V = WMTRenderStageVertex,
                 F = WMTRenderStageFragment;
  struct vm_render_filter f;
  vm_render_filter_reset(&f);
  assert(use_cmd(&f, 5, R | W, F) == VM_EF_EMIT);
  assert(use_cmd(&f, 5, R, F) == VM_EF_EMIT);
  assert(use_cmd(&f, 5, R | W, F) == VM_EF_EMIT);
  assert(use_cmd(&f, 5, R | W, F) == 0);
  /* Another resource between leaves this one's latest call in place. */
  assert(use_cmd(&f, 6, R, F) == VM_EF_EMIT);
  assert(use_cmd(&f, 5, R | W, F) == 0);
  /* Stages narrowed, then widened again. */
  assert(use_cmd(&f, 5, R, V | F) == VM_EF_EMIT);
  assert(use_cmd(&f, 5, R, F) == VM_EF_EMIT);
  assert(use_cmd(&f, 5, R, V | F) == VM_EF_EMIT);
  /* Disjoint stages with different usage. */
  assert(use_cmd(&f, 5, R, V) == VM_EF_EMIT);
  assert(use_cmd(&f, 5, W, F) == VM_EF_EMIT);
  assert(use_cmd(&f, 5, R, V) == VM_EF_EMIT);
  assert(use_cmd(&f, 5, R, V) == 0);

  struct vm_compute_filter g;
  vm_compute_filter_reset(&g);
  union ccmd c;
  memset(&c, 0, sizeof(c));
  c.base.type = WMTComputeCommandUseResource;
  c.use.resource = 5;
  static const uint32_t usages[] = {WMTResourceUsageRead | WMTResourceUsageWrite, WMTResourceUsageRead,
                                    WMTResourceUsageRead | WMTResourceUsageWrite};
  for (unsigned i = 0; i < 3; i++) {
    c.use.usage = (enum WMTResourceUsage)usages[i];
    assert(vm_compute_filter_cmd(&g, &c.base) == VM_EF_EMIT);
  }
  assert(vm_compute_filter_cmd(&g, &c.base) == 0);
}

/* Each indirect DXMT draw binds the indirect buffer at object slot 4, draws,
 * and restores the immediate buffer there: immediate bound, indirect draw,
 * restore, then a draw that reads the immediate buffer. */
static void
directed_indirect(void) {
  static const uint16_t kinds[] = {
      WMTRenderCommandDXMTGeometryDrawIndirect,
      WMTRenderCommandDXMTTessellationMeshDrawIndirect,
      WMTRenderCommandDXMTGeometryDrawIndexedIndirect,
      WMTRenderCommandDXMTTessellationMeshDrawIndexedIndirect,
  };
  const uint64_t IMM = 11, IND = 12, IB = 13;
  for (unsigned k = 0; k < 4; k++) {
    for (unsigned shared = 0; shared < 2; shared++) {
      static struct model full, fast;
      memset(&full, 0, sizeof(full));
      full.shared = shared;
      fast = full;
      struct vm_render_filter f;
      vm_render_filter_reset(&f);
      union rcmd c;
      memset(&c, 0, sizeof(c));
      c.base.type = WMTRenderCommandSetObjectBuffer;
      c.buffer.buffer = IMM;
      c.buffer.index = SM50_BINDING_INDEX_DRAW_ARGUMENTS;
      assert(run_render_cmd(&full, &fast, &f, &c));
      bool indexed = k >= 2;
      uint32_t bind = indexed ? VM_EF_SET1 : VM_EF_SET0, restore = indexed ? VM_EF_SET2 : VM_EF_SET1;
      for (unsigned round = 0; round < 3; round++) {
        memset(&c, 0, sizeof(c));
        c.base.type = kinds[k];
        switch (k) {
        case 0:
          c.gdx.imm_draw_arguments = IMM, c.gdx.indirect_args_buffer = IND, c.gdx.indirect_args_offset = 32;
          break;
        case 1:
          c.tdx.imm_draw_arguments = IMM, c.tdx.indirect_args_buffer = IND, c.tdx.indirect_args_offset = 32;
          break;
        case 2:
          c.gdix.imm_draw_arguments = IMM, c.gdix.indirect_args_buffer = IND, c.gdix.indirect_args_offset = 32;
          c.gdix.index_buffer = IB;
          break;
        default:
          c.tdix.imm_draw_arguments = IMM, c.tdix.indirect_args_buffer = IND, c.tdix.indirect_args_offset = 32;
          c.tdix.index_buffer = IB;
          break;
        }
        struct vm_render_filter probe = f;
        uint32_t send = vm_render_filter_cmd(&probe, &c.base);
        /* Slot 4 holds the immediate buffer: the indirect bind and the
         * restore are both needed, every time. */
        assert(send & VM_EF_DRAW);
        assert(send & bind);
        assert(send & restore);
        if (indexed)
          assert((send & VM_EF_SET0) == (round == 0 ? VM_EF_SET0 : 0));
        assert(run_render_cmd(&full, &fast, &f, &c));
        const struct mbuf *slot = mslot(&fast, VM_EF_OBJECT, SM50_BINDING_INDEX_DRAW_ARGUMENTS);
        assert(slot->object == IMM && slot->offset == 0 && !slot->bytes);
        /* The next draw reads the immediate buffer at offset 0. */
        memset(&c, 0, sizeof(c));
        c.base.type = WMTRenderCommandDXMTGeometryDraw;
        assert(vm_render_filter_cmd(&probe, &c.base) == VM_EF_DRAW);
        assert(run_render_cmd(&full, &fast, &f, &c));
      }
    }
  }
}

/* Directed cases: what the filter must drop. */
static void
directed(void) {
  struct vm_render_filter f;
  vm_render_filter_reset(&f);
  union rcmd c;
  memset(&c, 0, sizeof(c));
  c.base.type = WMTRenderCommandSetPSO;
  c.pso.pso = 7;
  assert(vm_render_filter_cmd(&f, &c.base) == VM_EF_EMIT);
  assert(vm_render_filter_cmd(&f, &c.base) == 0);
  memset(&c, 0, sizeof(c));
  c.base.type = WMTRenderCommandSetRasterizerState;
  c.raster.cull_mode = (enum WMTCullMode)1;
  assert(vm_render_filter_cmd(&f, &c.base) == 0x1f);
  c.raster.cull_mode = (enum WMTCullMode)2;
  assert(vm_render_filter_cmd(&f, &c.base) == VM_EF_CULL);
  c.raster.depth_bias = -0.0f; /* bits differ from +0 */
  assert(vm_render_filter_cmd(&f, &c.base) == VM_EF_BIAS);
  memset(&c, 0, sizeof(c));
  c.base.type = WMTRenderCommandDXMTGeometryDraw;
  c.gd.draw_arguments_offset = 64;
  /* Slot 4 unknown: the offset form is sent. */
  assert(vm_render_filter_cmd(&f, &c.base) == (VM_EF_DRAW | VM_EF_SET0));
  memset(&c, 0, sizeof(c));
  c.base.type = WMTRenderCommandSetObjectBuffer;
  c.buffer.buffer = 9;
  c.buffer.offset = 64;
  c.buffer.index = SM50_BINDING_INDEX_DRAW_ARGUMENTS;
  assert(vm_render_filter_cmd(&f, &c.base) == VM_EF_EMIT);
  memset(&c, 0, sizeof(c));
  c.base.type = WMTRenderCommandDXMTGeometryDraw;
  c.gd.draw_arguments_offset = 64;
  assert(vm_render_filter_cmd(&f, &c.base) == VM_EF_DRAW);
  /* A vertex bind at the same slot: the object slot is no longer known. */
  memset(&c, 0, sizeof(c));
  c.base.type = WMTRenderCommandSetVertexBuffer;
  c.buffer.buffer = 9;
  c.buffer.offset = 64;
  c.buffer.index = SM50_BINDING_INDEX_DRAW_ARGUMENTS;
  assert(vm_render_filter_cmd(&f, &c.base) == VM_EF_EMIT);
  memset(&c, 0, sizeof(c));
  c.base.type = WMTRenderCommandDXMTGeometryDraw;
  c.gd.draw_arguments_offset = 64;
  assert(vm_render_filter_cmd(&f, &c.base) == (VM_EF_DRAW | VM_EF_SET0));
  /* Residency: only a repeat of the latest call for the resource drops. */
  memset(&c, 0, sizeof(c));
  c.base.type = WMTRenderCommandUseResource;
  c.use.resource = 3;
  c.use.usage = (enum WMTResourceUsage)1;
  c.use.stages = (enum WMTRenderStages)2;
  assert(vm_render_filter_cmd(&f, &c.base) == VM_EF_EMIT);
  assert(vm_render_filter_cmd(&f, &c.base) == 0);
  c.use.stages = (enum WMTRenderStages)1;
  assert(vm_render_filter_cmd(&f, &c.base) == VM_EF_EMIT);
  directed_uses();
  /* An ICB forgets everything. */
  memset(&c, 0, sizeof(c));
  c.base.type = WMTRenderCommandExecuteCommandsInBuffer;
  assert(vm_render_filter_cmd(&f, &c.base) == VM_EF_ALL);
  memset(&c, 0, sizeof(c));
  c.base.type = WMTRenderCommandSetPSO;
  c.pso.pso = 7;
  assert(vm_render_filter_cmd(&f, &c.base) == VM_EF_EMIT);
}

int
main(int argc, char **argv) {
  unsigned chains = argc > 1 ? (unsigned)strtoul(argv[1], NULL, 10) : 20000;
  directed();
  directed_indirect();
  mutant = 0;
  if (!suite(chains)) {
    fprintf(stderr, "encode_filter: filtered encoder diverged\n");
    return 1;
  }
  printf("encode_filter: %u chains, %d draw/dispatch observations equal, %llu of %llu render commands dropped\n",
         chains, draws_checked, (unsigned long long)dropped, (unsigned long long)commands);
  int killed = 0;
  for (mutant = 1; mutant <= MUTANTS; mutant++) {
    rng = 0x9e3779b97f4a7c15ull + (uint64_t)mutant;
    bool ok = suite(chains);
    printf("mutant %d: %s\n", mutant, ok ? "SURVIVED" : "killed");
    killed += !ok;
  }
  if (killed != MUTANTS) {
    fprintf(stderr, "encode_filter: a mutant survived\n");
    return 1;
  }
  return 0;
}
