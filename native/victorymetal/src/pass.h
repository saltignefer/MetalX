/* victorymetal: one unix call per encoder pass. MetalVI's own addition to
 * the winemetal layer (not from dxmt).
 *
 * The winemetal calls for a pass are an autorelease pool, the encoder, an
 * optional label (NSString + setLabel), the command chain, endEncoding and
 * the pool's drain: five to seven Wine unix calls, each a Rosetta round
 * trip. These entry points do all of it on the unix side in one call.
 * Layout is shared with victory-metal's pass.rs. */
#ifndef VICTORYMETAL_PASS_H
#define VICTORYMETAL_PASS_H

#include <stddef.h>
#include <stdint.h>

#ifndef WINEMETAL_API
#ifdef __WINE_PE_BUILD
#define WINEMETAL_API __declspec(dllexport)
#else
#define WINEMETAL_API
#endif
#endif

#define VM_UNIX_ENCODE_COMPUTE_PASS 158
#define VM_UNIX_ENCODE_RENDER_PASS 159
#define VM_UNIX_ENCODE_BLIT_PASS 160

struct vm_encode_pass_params {
  /* in: the command buffer. */
  uint64_t cmdbuf;
  /* in: render: a struct WMTRenderPassInfo *; compute: 1 for a concurrent
   * encoder, 0 for a serial one; blit: 0. */
  uint64_t info;
  /* in: the first struct wmtcmd_base of the pass's command chain, or 0. */
  uint64_t cmd_head;
  /* in: UTF-8 label bytes (not NUL terminated), or 0 for no label. */
  uint64_t label;
  uint64_t label_length;
  /* out: the encoder, already ended; 0 when it could not be made. */
  uint64_t encoder;
};

_Static_assert(sizeof(struct vm_encode_pass_params) == 48, "encode pass params layout");
_Static_assert(offsetof(struct vm_encode_pass_params, cmd_head) == 16, "encode pass params layout");
_Static_assert(offsetof(struct vm_encode_pass_params, label_length) == 32, "encode pass params layout");
_Static_assert(offsetof(struct vm_encode_pass_params, encoder) == 40, "encode pass params layout");

/* Each makes the encoder, labels it, encodes the chain and ends it, inside
 * one autorelease pool. 1 when the encoder was made. */
WINEMETAL_API int32_t VM_EncodeComputePass(struct vm_encode_pass_params *params);
WINEMETAL_API int32_t VM_EncodeRenderPass(struct vm_encode_pass_params *params);
WINEMETAL_API int32_t VM_EncodeBlitPass(struct vm_encode_pass_params *params);

/* One crossing for a run of passes (design-native-arm64-encode N4): each op
 * is a compute/render/blit pass as above, or a command-buffer event signal
 * or wait. All ops share one autorelease pool on the unix side. */
#define VM_UNIX_ENCODE_PASSES 163

enum vm_encode_op_kind {
  VM_ENCODE_OP_COMPUTE = 1,      /* info: 0; flags below; cmd_head: compute chain */
  VM_ENCODE_OP_RENDER = 2,       /* info: struct WMTRenderPassInfo *; cmd_head: render chain */
  VM_ENCODE_OP_BLIT = 3,         /* info: 0; cmd_head: blit chain */
  VM_ENCODE_OP_SIGNAL_EVENT = 4, /* info: id<MTLSharedEvent>; cmd_head: value */
  VM_ENCODE_OP_WAIT_EVENT = 5,   /* info: id<MTLSharedEvent>; cmd_head: value */
};

#define VM_ENCODE_OP_CONCURRENT 0x1 /* compute: MTLDispatchTypeConcurrent */

enum vm_encode_op_status {
  VM_ENCODE_OP_PENDING = 0,
  VM_ENCODE_OP_DONE = 1,
  /* The encoder could not be made. A blit encoder carrying only the op's
   * fence waits/updates was encoded in its place, so the intra-CB fence
   * chain stays intact; the op's other commands were dropped. */
  VM_ENCODE_OP_STANDIN = 2,
  VM_ENCODE_OP_FAILED = 3, /* not even the stand-in could be made */
};

struct vm_encode_op {
  uint16_t kind;
  uint16_t flags;
  uint32_t status; /* out */
  uint64_t info;
  uint64_t cmd_head;
  uint64_t label; /* UTF-8, not NUL terminated, or 0 */
  uint64_t label_length;
};

_Static_assert(sizeof(struct vm_encode_op) == 40, "encode op layout");
_Static_assert(offsetof(struct vm_encode_op, status) == 4, "encode op layout");
_Static_assert(offsetof(struct vm_encode_op, info) == 8, "encode op layout");
_Static_assert(offsetof(struct vm_encode_op, label_length) == 32, "encode op layout");

struct vm_encode_passes_params {
  uint64_t cmdbuf;
  uint64_t ops; /* struct vm_encode_op[count] */
  uint32_t count;
  uint32_t flags;  /* 0 */
  uint32_t done;   /* out: ops with status DONE */
  uint32_t failed; /* out: ops with STANDIN or FAILED */
};

_Static_assert(sizeof(struct vm_encode_passes_params) == 32, "encode passes params layout");
_Static_assert(offsetof(struct vm_encode_passes_params, count) == 16, "encode passes params layout");
_Static_assert(offsetof(struct vm_encode_passes_params, done) == 24, "encode passes params layout");

/* Encodes ops[0..count) in order into cmdbuf under one autorelease pool.
 * Returns the number of DONE ops. */
WINEMETAL_API uint32_t VM_EncodePasses(struct vm_encode_passes_params *params);

#endif
