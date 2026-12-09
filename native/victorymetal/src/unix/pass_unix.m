/* Native pass helpers included by winemetal_unix.c. */
/* Rosetta's CLOCK_THREAD_CPUTIME_ID can report host counter ticks as ns.
 * THREAD_BASIC_INFO returns seconds and microseconds on both architectures. */
static uint64_t
thread_cpu_ns(thread_port_t thread) {
  thread_basic_info_data_t info;
  mach_msg_type_number_t count = THREAD_BASIC_INFO_COUNT;
  if (thread_info(thread, THREAD_BASIC_INFO, (thread_info_t)&info, &count) != KERN_SUCCESS)
    return UINT64_MAX;
  uint64_t sec = (uint64_t)info.user_time.seconds + info.system_time.seconds;
  uint64_t us = (uint64_t)info.user_time.microseconds + info.system_time.microseconds;
  return sec * 1000000000 + us * 1000;
}

static id<MTLCommandBuffer>
make_command_buffer(id<MTLCommandQueue> queue) {
  if (!gpu_fault_info_enabled())
    return [queue commandBuffer];
  MTLCommandBufferDescriptor *desc = [[MTLCommandBufferDescriptor alloc] init];
  desc.errorOptions = MTLCommandBufferErrorOptionEncoderExecutionStatus;
  id<MTLCommandBuffer> cb = [queue commandBufferWithDescriptor:desc];
  [desc release];
  return cb;
}

static NTSTATUS
_MTLCommandQueue_commandBuffer(void *obj) {
  struct unixcall_generic_obj_obj_ret *params = obj;
  if (params->handle) {
    params->ret = (obj_handle_t)make_command_buffer((id<MTLCommandQueue>)params->handle);
  } else {
    /* The owned request uses a nil legacy receiver. An older unixlib
     * returns nil without creating a buffer and leaves handle zero. */
    if (params->ret) {
      @autoreleasepool {
        params->ret = (obj_handle_t)[make_command_buffer((id<MTLCommandQueue>)params->ret) retain];
      }
    }
    params->handle = 1;
  }
  return STATUS_SUCCESS;
}

/* Cache only the descriptor's scalar configuration, on its encoding
 * thread. Metal copies it at encoder creation. Unbind every resource
 * immediately afterwards so an idle thread cannot pin a render target. */
struct render_descriptor_slot {
  struct WMTRenderPassInfo layout;
  MTLRenderPassDescriptor *descriptor;
  bool busy;
};

static void
destroy_render_slot(void *ptr) {
  struct render_descriptor_slot *slot = ptr;
  [slot->descriptor release];
  free(slot);
}

static struct render_descriptor_slot *
render_slot(void) {
  static pthread_key_t key;
  static int error;
  static dispatch_once_t once;
  dispatch_once(&once, ^{ error = pthread_key_create(&key, destroy_render_slot); });
  if (error)
    return NULL;
  struct render_descriptor_slot *slot = pthread_getspecific(key);
  if (!slot) {
    slot = calloc(1, sizeof(*slot));
    if (!slot || pthread_setspecific(key, slot)) {
      free(slot);
      return NULL;
    }
  }
  return slot->busy ? NULL : slot;
}

static struct WMTRenderPassInfo
render_layout(const struct WMTRenderPassInfo *info) {
  struct WMTRenderPassInfo layout = *info;
  for (unsigned i = 0; i < 8; i++) {
    layout.colors[i].texture = !!info->colors[i].texture;
    layout.colors[i].resolve_texture = !!info->colors[i].resolve_texture;
  }
  layout.depth.texture = !!info->depth.texture;
  layout.stencil.texture = !!info->stencil.texture;
  layout.visibility_buffer = !!info->visibility_buffer;
  return layout;
}

static MTLRenderPassDescriptor *
new_render_descriptor(const struct WMTRenderPassInfo *info) {
  MTLRenderPassDescriptor *descriptor = [[MTLRenderPassDescriptor alloc] init];
  /* Only what differs from a fresh descriptor is set: each colorAttachments[i]
   * access makes an attachment object, and a fresh one already has no
   * texture, level/slice/depthPlane 0, no resolve target and the default
   * clear values, which Metal reads only for MTLLoadActionClear. The PE side
   * zero-fills the info, so a slot without a texture is unused. */
  for (unsigned i = 0; i < 8; i++) {
    const struct WMTColorAttachmentInfo *c = &info->colors[i];
    if (!c->texture)
      continue;
    MTLRenderPassColorAttachmentDescriptor *a = descriptor.colorAttachments[i];
    a.loadAction = (MTLLoadAction)c->load_action;
    a.storeAction = (MTLStoreAction)c->store_action;
    if (c->level)
      a.level = c->level;
    if (c->slice)
      a.slice = c->slice;
    if (c->depth_plane)
      a.depthPlane = c->depth_plane;
    if (c->load_action == WMTLoadActionClear)
      a.clearColor = MTLClearColorMake(c->clear_color.r, c->clear_color.g, c->clear_color.b, c->clear_color.a);
    if (c->resolve_texture) {
      if (c->resolve_level)
        a.resolveLevel = c->resolve_level;
      if (c->resolve_slice)
        a.resolveSlice = c->resolve_slice;
      if (c->resolve_depth_plane)
        a.resolveDepthPlane = c->resolve_depth_plane;
    }
  }

  if (info->depth.texture) {
    MTLRenderPassDepthAttachmentDescriptor *d = descriptor.depthAttachment;
    d.loadAction = (MTLLoadAction)info->depth.load_action;
    d.storeAction = (MTLStoreAction)info->depth.store_action;
    if (info->depth.level)
      d.level = info->depth.level;
    if (info->depth.slice)
      d.slice = info->depth.slice;
    if (info->depth.depth_plane)
      d.depthPlane = info->depth.depth_plane;
    if (info->depth.load_action == WMTLoadActionClear)
      d.clearDepth = info->depth.clear_depth;
  }

  if (info->stencil.texture) {
    MTLRenderPassStencilAttachmentDescriptor *st = descriptor.stencilAttachment;
    st.loadAction = (MTLLoadAction)info->stencil.load_action;
    st.storeAction = (MTLStoreAction)info->stencil.store_action;
    if (info->stencil.level)
      st.level = info->stencil.level;
    if (info->stencil.slice)
      st.slice = info->stencil.slice;
    if (info->stencil.depth_plane)
      st.depthPlane = info->stencil.depth_plane;
    if (info->stencil.load_action == WMTLoadActionClear)
      st.clearStencil = info->stencil.clear_stencil;
  }

  descriptor.defaultRasterSampleCount = info->default_raster_sample_count;
  if (info->render_target_array_length)
    descriptor.renderTargetArrayLength = info->render_target_array_length;
  if (info->render_target_height)
    descriptor.renderTargetHeight = info->render_target_height;
  if (info->render_target_width)
    descriptor.renderTargetWidth = info->render_target_width;

  if (info->tile_height && info->tile_width) {
    descriptor.tileWidth = info->tile_width;
    descriptor.tileHeight = info->tile_height;
  }
  return descriptor;
}

static void
bind_render_targets(MTLRenderPassDescriptor *descriptor, const struct WMTRenderPassInfo *info, bool bind) {
  for (unsigned i = 0; i < 8; i++) {
    const struct WMTColorAttachmentInfo *c = &info->colors[i];
    if (!c->texture)
      continue;
    MTLRenderPassColorAttachmentDescriptor *a = descriptor.colorAttachments[i];
    a.texture = bind ? (id<MTLTexture>)c->texture : nil;
    if (c->resolve_texture)
      a.resolveTexture = bind ? (id<MTLTexture>)c->resolve_texture : nil;
  }
  if (info->depth.texture)
    descriptor.depthAttachment.texture = bind ? (id<MTLTexture>)info->depth.texture : nil;
  if (info->stencil.texture)
    descriptor.stencilAttachment.texture = bind ? (id<MTLTexture>)info->stencil.texture : nil;
  if (info->visibility_buffer)
    descriptor.visibilityResultBuffer = bind ? (id<MTLBuffer>)info->visibility_buffer : nil;
}

static NTSTATUS
_MTLCommandBuffer_renderCommandEncoder(void *obj) {
  struct unixcall_generic_obj_uint64_obj_ret *params = obj;
  const struct WMTRenderPassInfo *info = (const void *)(uintptr_t)params->arg;
  struct render_descriptor_slot *slot = render_slot();
  MTLRenderPassDescriptor *descriptor;
  if (slot) {
    slot->busy = true;
    struct WMTRenderPassInfo layout = render_layout(info);
    if (!slot->descriptor || memcmp(&slot->layout, &layout, sizeof(layout))) {
      [slot->descriptor release];
      slot->descriptor = new_render_descriptor(info);
      slot->layout = layout;
    }
    descriptor = slot->descriptor;
  } else {
    descriptor = new_render_descriptor(info);
  }
  bind_render_targets(descriptor, info, true);
  id<MTLRenderCommandEncoder> encoder = [(id<MTLCommandBuffer>)params->handle renderCommandEncoderWithDescriptor:descriptor];
  if (slot) {
    bind_render_targets(descriptor, info, false);
    slot->busy = false;
  } else {
    [descriptor release];
  }
  if (gpu_fault_info_enabled())
    encoder.label = @"render helper";
  VM_PROFILE_COUNT(VM_PROFILE_RENDER_ENCODER);
  params->ret = (obj_handle_t)encoder;
  return STATUS_SUCCESS;
}
