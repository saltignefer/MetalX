/* split bridge selector table (SPEC App. A on e7211f0e, 173 unix entries).
 * SB_SEL(sel, unix name, class, ownership of returned objects, Slice 1 status)
 * class: ASYNC_RING | SYNC_BYPASS | SYNC_FENCED | SHM_NOCOPY | WINDOW_PRESENT | PROXY_LOCAL | UNSUPPORTED
 * ownership (r-opus P1-4): NONE | PLUS1 (new/copy, err_out) | AUTORELEASED | BORROWED | MIXED
 *   every daemon object that crosses to the proxy holds exactly one daemon +1 per crossing;
 *   AUTORELEASED/BORROWED returns are retained by the daemon before its pool drains.
 * status: IMPL | REFUSE (deliberate clean failure the caller handles) | NOTIMPL (STATUS_NOT_IMPLEMENTED).
 * Checked by split_inventory.py --check (every production-called selector is IMPL or REFUSE)
 * and by split_selftest. Hand-maintained. */
#pragma once

#define SB_SELECTORS(SB_SEL) \
  SB_SEL(0, NSObject_retain, PROXY_LOCAL, NONE, IMPL) /* rust proxy refcount +1 (no IPC); unknown handle -> RETAIN record */ \
  SB_SEL(1, NSObject_release, ASYNC_RING, NONE, IMPL) /* rust proxy refcount -1; at 0 RELEASE(h, crossings) record (R1/R2, P1-4) */ \
  SB_SEL(2, NSArray_object, SYNC_BYPASS, BORROWED, IMPL) /* rust daemon +1 before its pool drains; proxy pool owns it */ \
  SB_SEL(3, NSArray_count, SYNC_BYPASS, NONE, IMPL) /* rust flat params */ \
  SB_SEL(4, MTLCopyAllDevices, SYNC_BYPASS, PLUS1, IMPL) /* rust P1-1: Device::first() needs it */ \
  SB_SEL(5, MTLDevice_recommendedMaxWorkingSetSize, SYNC_BYPASS, NONE, IMPL) /* rust flat params */ \
  SB_SEL(6, MTLDevice_currentAllocatedSize, SYNC_FENCED, NONE, IMPL) /* rust flat params, fence = the last RELEASE record (none pending: bypass); Slice 4: answered from the daemon's published reading when current */ \
  SB_SEL(7, MTLDevice_name, SYNC_BYPASS, AUTORELEASED, IMPL) /* rust daemon +1 before its pool drains */ \
  SB_SEL(8, NSString_getCString, SYNC_BYPASS, NONE, IMPL) /* rust out buffer copied back; proxy-local NSString token answered locally */ \
  SB_SEL(9, MTLDevice_newCommandQueue, SYNC_BYPASS, PLUS1, IMPL) /* rust  */ \
  SB_SEL(10, NSAutoreleasePool_alloc_init, PROXY_LOCAL, NONE, IMPL) /* rust proxy pool token + objc_autoreleasePoolPush */ \
  SB_SEL(11, MTLCommandQueue_commandBuffer, ASYNC_RING, MIXED, IMPL) /* rust client handle bit63; legacy form autoreleased, VM_NewCommandBuffer form +1 */ \
  SB_SEL(12, MTLCommandBuffer_commit, ASYNC_RING, NONE, IMPL) /* rust deep copy into the ring record */ \
  SB_SEL(13, MTLCommandBuffer_waitUntilCompleted, SYNC_FENCED, NONE, IMPL) /* rust blocking wait on the caller slot own daemon thread (P1-3); Slice 4: the reply carries the terminal status */ \
  SB_SEL(14, MTLCommandBuffer_status, SYNC_FENCED, NONE, IMPL) /* rust flat params, fence = ring appended; Slice 4: after waitUntilCompleted, from the proxy cache */ \
  SB_SEL(15, MTLDevice_newSharedEvent, SYNC_BYPASS, PLUS1, IMPL) /* rust  */ \
  SB_SEL(16, MTLSharedEvent_signaledValue, SYNC_FENCED, NONE, IMPL) /* rust flat params, fence = ring appended */ \
  SB_SEL(17, MTLCommandBuffer_encodeSignalEvent, ASYNC_RING, NONE, IMPL) /* rust deep copy into the ring record */ \
  SB_SEL(18, MTLDevice_newBuffer, SHM_NOCOPY, PLUS1, IMPL) /* rust Shared ptr==0: shm region, slot recycled from daemon NoCopy deallocator; ptr!=0: per-wrap export */ \
  SB_SEL(19, MTLDevice_newSamplerState, SYNC_BYPASS, PLUS1, IMPL) /* rust  */ \
  SB_SEL(20, MTLDevice_newDepthStencilState, SYNC_BYPASS, PLUS1, IMPL) /* rust  */ \
  SB_SEL(21, MTLDevice_newTexture, SYNC_BYPASS, PLUS1, IMPL) /* rust  */ \
  SB_SEL(22, MTLBuffer_newTexture, SYNC_BYPASS, PLUS1, IMPL) /* rust  */ \
  SB_SEL(23, MTLTexture_newTextureView, SYNC_BYPASS, PLUS1, IMPL) /* rust  */ \
  SB_SEL(24, MTLDevice_minimumLinearTextureAlignmentForPixelFormat, SYNC_BYPASS, NONE, IMPL) /* rust flat params */ \
  SB_SEL(25, MTLDevice_newLibrary, SYNC_BYPASS, PLUS1, IMPL) /* rust object and err_out both +1 */ \
  SB_SEL(26, MTLLibrary_newFunction, SYNC_BYPASS, PLUS1, IMPL) /* rust  */ \
  SB_SEL(27, NSString_lengthOfBytesUsingEncoding, SYNC_BYPASS, NONE, IMPL) /* flat params */ \
  SB_SEL(28, NSObject_description, SYNC_BYPASS, AUTORELEASED, IMPL) /* rust daemon +1 before its pool drains */ \
  SB_SEL(29, MTLDevice_newComputePipelineState, SYNC_BYPASS, PLUS1, IMPL) /* rust object and err_out both +1 */ \
  SB_SEL(30, MTLCommandBuffer_blitCommandEncoder, ASYNC_RING, AUTORELEASED, IMPL) /* rust fallback encoders; client handle bit63 */ \
  SB_SEL(31, MTLCommandBuffer_computeCommandEncoder, ASYNC_RING, AUTORELEASED, IMPL) /* rust fallback encoders; client handle bit63 */ \
  SB_SEL(32, MTLCommandBuffer_renderCommandEncoder, ASYNC_RING, AUTORELEASED, IMPL) /* rust fallback encoders; client handle bit63 */ \
  SB_SEL(33, MTLCommandEncoder_endEncoding, ASYNC_RING, NONE, IMPL) /* rust deep copy into the ring record */ \
  SB_SEL(34, MTLDevice_newRenderPipelineState, SYNC_BYPASS, PLUS1, IMPL) /* rust object and err_out both +1 */ \
  SB_SEL(35, MTLDevice_newMeshRenderPipelineState, SYNC_BYPASS, PLUS1, IMPL) /* rust object and err_out both +1 */ \
  SB_SEL(36, MTLBlitCommandEncoder_encodeCommands, ASYNC_RING, NONE, IMPL) /* rust deep copy into the ring record */ \
  SB_SEL(37, MTLComputeCommandEncoder_encodeCommands, ASYNC_RING, NONE, IMPL) /* rust deep copy into the ring record */ \
  SB_SEL(38, MTLRenderCommandEncoder_encodeCommands, ASYNC_RING, NONE, IMPL) /* rust deep copy into the ring record */ \
  SB_SEL(39, MTLTexture_pixelFormat, SYNC_BYPASS, NONE, IMPL) /* rust flat params */ \
  SB_SEL(40, MTLTexture_width, SYNC_BYPASS, NONE, IMPL) /* rust flat params */ \
  SB_SEL(41, MTLTexture_height, SYNC_BYPASS, NONE, IMPL) /* rust flat params */ \
  SB_SEL(42, MTLTexture_depth, SYNC_BYPASS, NONE, IMPL) /* rust flat params */ \
  SB_SEL(43, MTLTexture_arrayLength, SYNC_BYPASS, NONE, IMPL) /* rust flat params */ \
  SB_SEL(44, MTLTexture_mipmapLevelCount, SYNC_BYPASS, NONE, IMPL) /* rust flat params */ \
  SB_SEL(45, MTLTexture_replaceRegion, ASYNC_RING, NONE, IMPL) /* rust deep copy into the ring record */ \
  SB_SEL(46, MTLBuffer_didModifyRange, ASYNC_RING, NONE, IMPL) /* deep copy into the ring record */ \
  SB_SEL(47, MTLCommandBuffer_presentDrawable, WINDOW_PRESENT, NONE, IMPL) /* rust ring record; IOSurface slot shown by the proxy present thread */ \
  SB_SEL(48, MTLCommandBuffer_presentDrawableAfterMinimumDuration, WINDOW_PRESENT, NONE, IMPL) /* rust ring record; IOSurface slot shown by the proxy present thread */ \
  SB_SEL(49, MTLDevice_supportsFamily, SYNC_BYPASS, NONE, IMPL) /* rust flat params */ \
  SB_SEL(50, MTLDevice_supportsBCTextureCompression, SYNC_BYPASS, NONE, IMPL) /* flat params */ \
  SB_SEL(51, MTLDevice_supportsTextureSampleCount, SYNC_BYPASS, NONE, IMPL) /* flat params */ \
  SB_SEL(52, MTLDevice_hasUnifiedMemory, SYNC_BYPASS, NONE, IMPL) /* rust flat params */ \
  SB_SEL(53, MTLCaptureManager_sharedCaptureManager, UNSUPPORTED, NONE, NOTIMPL) /* no production caller; STATUS_NOT_IMPLEMENTED + log in split mode */ \
  SB_SEL(54, MTLCaptureManager_startCapture, UNSUPPORTED, NONE, NOTIMPL) /* no production caller; STATUS_NOT_IMPLEMENTED + log in split mode */ \
  SB_SEL(55, MTLCaptureManager_stopCapture, UNSUPPORTED, NONE, NOTIMPL) /* no production caller; STATUS_NOT_IMPLEMENTED + log in split mode */ \
  SB_SEL(56, MTLDevice_newTemporalScaler, UNSUPPORTED, NONE, NOTIMPL) /* no production caller; STATUS_NOT_IMPLEMENTED + log in split mode */ \
  SB_SEL(57, MTLDevice_newSpatialScaler, UNSUPPORTED, NONE, NOTIMPL) /* no production caller; STATUS_NOT_IMPLEMENTED + log in split mode */ \
  SB_SEL(58, MTLCommandBuffer_encodeTemporalScale, UNSUPPORTED, NONE, NOTIMPL) /* no production caller; STATUS_NOT_IMPLEMENTED + log in split mode */ \
  SB_SEL(59, MTLCommandBuffer_encodeSpatialScale, UNSUPPORTED, NONE, NOTIMPL) /* no production caller; STATUS_NOT_IMPLEMENTED + log in split mode */ \
  SB_SEL(60, NSString_string, PROXY_LOCAL, AUTORELEASED, IMPL) /* rust proxy-local NSString token (bytes kept in the proxy) */ \
  SB_SEL(61, NSString_alloc_init, PROXY_LOCAL, PLUS1, IMPL) /* rust proxy-local NSString token */ \
  SB_SEL(62, DeveloperHUDProperties_instance, UNSUPPORTED, NONE, NOTIMPL) /* no production caller; STATUS_NOT_IMPLEMENTED + log in split mode */ \
  SB_SEL(63, DeveloperHUDProperties_addLabel, UNSUPPORTED, NONE, NOTIMPL) /* no production caller; STATUS_NOT_IMPLEMENTED + log in split mode */ \
  SB_SEL(64, DeveloperHUDProperties_updateLabel, UNSUPPORTED, NONE, NOTIMPL) /* no production caller; STATUS_NOT_IMPLEMENTED + log in split mode */ \
  SB_SEL(65, DeveloperHUDProperties_remove, UNSUPPORTED, NONE, NOTIMPL) /* no production caller; STATUS_NOT_IMPLEMENTED + log in split mode */ \
  SB_SEL(66, MetalDrawable_texture, WINDOW_PRESENT, BORROWED, IMPL) /* rust daemon texture of the IOSurface slot (swapchain keeps +1) */ \
  SB_SEL(67, MetalLayer_nextDrawable, WINDOW_PRESENT, AUTORELEASED, IMPL) /* rust proxy-local drawable token; waits in the proxy for a free slot */ \
  SB_SEL(68, MTLDevice_supportsFXSpatialScaler, SYNC_BYPASS, NONE, IMPL) /* flat params */ \
  SB_SEL(69, MTLDevice_supportsFXTemporalScaler, SYNC_BYPASS, NONE, IMPL) /* flat params */ \
  SB_SEL(70, MetalLayer_setProps, WINDOW_PRESENT, NONE, IMPL) /* rust device stripped, applied locally; SWAPCHAIN message resizes daemon surfaces */ \
  SB_SEL(71, MetalLayer_getProps, WINDOW_PRESENT, NONE, IMPL) /* rust local layer read + mirrored device */ \
  SB_SEL(72, CreateMetalViewFromHWND, WINDOW_PRESENT, PLUS1, IMPL) /* rust runs in the Wine process with device stripped; layer/view proxy-local */ \
  SB_SEL(73, ReleaseMetalView, WINDOW_PRESENT, NONE, IMPL) /* rust Wine process */ \
  SB_SEL(74, SM50Initialize, PROXY_LOCAL, NONE, IMPL) /* airconv stubs, in process */ \
  SB_SEL(75, SM50Destroy, PROXY_LOCAL, NONE, IMPL) /* airconv stubs, in process */ \
  SB_SEL(76, SM50Compile, PROXY_LOCAL, NONE, IMPL) /* airconv stubs, in process */ \
  SB_SEL(77, SM50GetCompiledBitcode, PROXY_LOCAL, NONE, IMPL) /* airconv stubs, in process */ \
  SB_SEL(78, SM50DestroyBitcode, PROXY_LOCAL, NONE, IMPL) /* airconv stubs, in process */ \
  SB_SEL(79, SM50GetErrorMessage, PROXY_LOCAL, NONE, IMPL) /* airconv stubs, in process */ \
  SB_SEL(80, SM50FreeError, PROXY_LOCAL, NONE, IMPL) /* airconv stubs, in process */ \
  SB_SEL(81, SM50CompileGeometryPipelineVertex, PROXY_LOCAL, NONE, IMPL) /* airconv stubs, in process */ \
  SB_SEL(82, SM50CompileGeometryPipelineGeometry, PROXY_LOCAL, NONE, IMPL) /* airconv stubs, in process */ \
  SB_SEL(84, SM50CompileTessellationPipelineHull, PROXY_LOCAL, NONE, IMPL) /* airconv stubs, in process */ \
  SB_SEL(85, SM50CompileTessellationPipelineDomain, PROXY_LOCAL, NONE, IMPL) /* airconv stubs, in process */ \
  SB_SEL(86, MTLCommandEncoder_setLabel, ASYNC_RING, NONE, IMPL) /* rust deep copy into the ring record */ \
  SB_SEL(87, MTLDevice_setShouldMaximizeConcurrentCompilation, SYNC_BYPASS, NONE, IMPL) /* rust flat params */ \
  SB_SEL(88, SM50GetArgumentsInfo, PROXY_LOCAL, NONE, IMPL) /* airconv stubs, in process */ \
  SB_SEL(89, MTLCommandBuffer_error, SYNC_FENCED, AUTORELEASED, IMPL) /* rust  */ \
  SB_SEL(90, MTLCommandBuffer_logs, UNSUPPORTED, NONE, NOTIMPL) /* no production caller; STATUS_NOT_IMPLEMENTED + log in split mode */ \
  SB_SEL(91, MTLLogContainer_enumerate, UNSUPPORTED, NONE, NOTIMPL) /* no production caller; STATUS_NOT_IMPLEMENTED + log in split mode */ \
  SB_SEL(92, CGColorSpace_checkColorSpaceSupported, PROXY_LOCAL, NONE, IMPL) /* no Metal object; in process */ \
  SB_SEL(93, MetalLayer_setColorSpace, WINDOW_PRESENT, NONE, REFUSE) /* rust returns false in Slice 1 (present.rs handles it) */ \
  SB_SEL(94, WMTGetPrimaryDisplayId, PROXY_LOCAL, NONE, IMPL) /* no Metal object; in process */ \
  SB_SEL(95, WMTGetSecondaryDisplayId, PROXY_LOCAL, NONE, IMPL) /* no Metal object; in process */ \
  SB_SEL(96, WMTGetDisplayDescription, PROXY_LOCAL, NONE, IMPL) /* no Metal object; in process */ \
  SB_SEL(97, MetalLayer_getEDRValue, WINDOW_PRESENT, NONE, IMPL) /* proxy-local layer; in process */ \
  SB_SEL(98, MTLLibrary_newFunctionWithConstants, UNSUPPORTED, NONE, NOTIMPL) /* no production caller; STATUS_NOT_IMPLEMENTED + log in split mode */ \
  SB_SEL(99, WMTQueryDisplaySetting, PROXY_LOCAL, NONE, IMPL) /* no Metal object; in process */ \
  SB_SEL(100, WMTUpdateDisplaySetting, PROXY_LOCAL, NONE, IMPL) /* no Metal object; in process */ \
  SB_SEL(101, WMTQueryDisplaySettingForLayer, WINDOW_PRESENT, NONE, IMPL) /* proxy-local layer; in process */ \
  SB_SEL(102, MTLCommandBuffer_encodeWaitForEvent, ASYNC_RING, NONE, IMPL) /* rust deep copy into the ring record */ \
  SB_SEL(103, MTLSharedEvent_signalValue, ASYNC_RING, NONE, IMPL) /* rust deep copy into the ring record */ \
  SB_SEL(104, MTLSharedEvent_setWin32EventAtValue, UNSUPPORTED, NONE, NOTIMPL) /* no production caller; STATUS_NOT_IMPLEMENTED + log in split mode */ \
  SB_SEL(105, MTLDevice_newFence, SYNC_BYPASS, PLUS1, IMPL) /* rust P1-2: daemon handle from a proxy pool refilled by NEW_FENCES(64) */ \
  SB_SEL(106, MTLDevice_newEvent, SYNC_BYPASS, PLUS1, IMPL) /* rust  */ \
  SB_SEL(107, MTLBuffer_updateContents, UNSUPPORTED, NONE, NOTIMPL) /* no production caller; STATUS_NOT_IMPLEMENTED + log in split mode */ \
  SB_SEL(108, SharedEventListener_create, UNSUPPORTED, NONE, NOTIMPL) /* no production caller; STATUS_NOT_IMPLEMENTED + log in split mode */ \
  SB_SEL(109, SharedEventListener_start, UNSUPPORTED, NONE, NOTIMPL) /* no production caller; STATUS_NOT_IMPLEMENTED + log in split mode */ \
  SB_SEL(110, SharedEventListener_destroy, UNSUPPORTED, NONE, NOTIMPL) /* no production caller; STATUS_NOT_IMPLEMENTED + log in split mode */ \
  SB_SEL(111, WMTGetOSVersion, PROXY_LOCAL, NONE, IMPL) /* rust no Metal object; in process */ \
  SB_SEL(112, MTLDevice_newBinaryArchive, SYNC_BYPASS, PLUS1, IMPL) /* rust object and err_out both +1 */ \
  SB_SEL(113, MTLBinaryArchive_serialize, SYNC_FENCED, PLUS1, IMPL) /* rust err_out +1 */ \
  SB_SEL(114, DispatchData_alloc_init, SYNC_BYPASS, PLUS1, IMPL) /* rust  */ \
  SB_SEL(115, CacheReader_alloc_init, UNSUPPORTED, NONE, NOTIMPL) /* no production caller; STATUS_NOT_IMPLEMENTED + log in split mode */ \
  SB_SEL(116, CacheReader_get, UNSUPPORTED, NONE, NOTIMPL) /* no production caller; STATUS_NOT_IMPLEMENTED + log in split mode */ \
  SB_SEL(117, CacheWriter_alloc_init, UNSUPPORTED, NONE, NOTIMPL) /* no production caller; STATUS_NOT_IMPLEMENTED + log in split mode */ \
  SB_SEL(118, CacheWriter_set, UNSUPPORTED, NONE, NOTIMPL) /* no production caller; STATUS_NOT_IMPLEMENTED + log in split mode */ \
  SB_SEL(119, WMTSetMetalShaderCachePath, UNSUPPORTED, NONE, NOTIMPL) /* no production caller; STATUS_NOT_IMPLEMENTED + log in split mode */ \
  SB_SEL(120, MTLDevice_newSharedTexture, UNSUPPORTED, NONE, NOTIMPL) /* no production caller; STATUS_NOT_IMPLEMENTED + log in split mode */ \
  SB_SEL(121, WMTBootstrapRegister, UNSUPPORTED, NONE, NOTIMPL) /* no production caller; STATUS_NOT_IMPLEMENTED + log in split mode */ \
  SB_SEL(122, WMTBootstrapLookUp, UNSUPPORTED, NONE, NOTIMPL) /* no production caller; STATUS_NOT_IMPLEMENTED + log in split mode */ \
  SB_SEL(123, MTLSharedEvent_createMachPort, UNSUPPORTED, NONE, NOTIMPL) /* no production caller; STATUS_NOT_IMPLEMENTED + log in split mode */ \
  SB_SEL(124, MTLDevice_newSharedEventWithMachPort, UNSUPPORTED, NONE, NOTIMPL) /* no production caller; STATUS_NOT_IMPLEMENTED + log in split mode */ \
  SB_SEL(125, MTLDevice_registryID, SYNC_BYPASS, NONE, IMPL) /* flat params */ \
  SB_SEL(126, MTLSharedEvent_waitUntilSignaledValue, SYNC_FENCED, NONE, IMPL) /* rust blocking wait on the caller slot own daemon thread (P1-3) */ \
  SB_SEL(127, MTLCounterSampleBuffer_newTimestampBuffer, UNSUPPORTED, NONE, NOTIMPL) /* no production caller; STATUS_NOT_IMPLEMENTED + log in split mode */ \
  SB_SEL(128, MTLCounterSampleBuffer_resolveCounterRange, UNSUPPORTED, NONE, NOTIMPL) /* no production caller; STATUS_NOT_IMPLEMENTED + log in split mode */ \
  SB_SEL(129, MTLCommandBuffer_blitCommandEncoderWithSampleBuffers, UNSUPPORTED, NONE, NOTIMPL) /* no production caller; STATUS_NOT_IMPLEMENTED + log in split mode */ \
  SB_SEL(130, MTLCommandBuffer_property, UNSUPPORTED, NONE, NOTIMPL) /* no production caller; STATUS_NOT_IMPLEMENTED + log in split mode */ \
  SB_SEL(131, MTLDevice_newTileRenderPipelineState, UNSUPPORTED, NONE, NOTIMPL) /* no production caller; STATUS_NOT_IMPLEMENTED + log in split mode */ \
  SB_SEL(132, MTLDevice_newResidencySet, SYNC_BYPASS, PLUS1, IMPL) /* rust object and err_out both +1 */ \
  SB_SEL(133, MTLResidencySet_addAllocations, ASYNC_RING, NONE, IMPL) /* rust deep copy into the ring record */ \
  SB_SEL(134, MTLResidencySet_removeAllocations, ASYNC_RING, NONE, IMPL) /* rust deep copy into the ring record */ \
  SB_SEL(135, MTLResidencySet_removeAllAllocations, ASYNC_RING, NONE, IMPL) /* rust deep copy into the ring record */ \
  SB_SEL(136, MTLResidencySet_commit, ASYNC_RING, NONE, IMPL) /* rust deep copy into the ring record */ \
  SB_SEL(137, MTLCommandQueue_addResidencySet, ASYNC_RING, NONE, IMPL) /* rust deep copy into the ring record */ \
  SB_SEL(138, MTLDevice_newHeap, SYNC_BYPASS, PLUS1, IMPL) /* rust  */ \
  SB_SEL(139, MTLDevice_heapBufferSizeAndAlign, SYNC_BYPASS, NONE, IMPL) /* flat params */ \
  SB_SEL(140, MTLDevice_heapTextureSizeAndAlign, SYNC_BYPASS, NONE, IMPL) /* rust flat params */ \
  SB_SEL(141, MTLHeap_newBuffer, SHM_NOCOPY, NONE, REFUSE) /* no CPU-visible heap buffers in split mode: returns 0 */ \
  SB_SEL(142, MTLHeap_newTexture, SYNC_BYPASS, PLUS1, IMPL) /* rust bypass, one fenced retry on nil (r-opus P2-5) */ \
  SB_SEL(143, MTLDevice_newIndirectCommandBuffer, UNSUPPORTED, NONE, NOTIMPL) /* no production caller; STATUS_NOT_IMPLEMENTED + log in split mode */ \
  SB_SEL(144, MTLDevice_newLibraryWithSource, SYNC_BYPASS, PLUS1, IMPL) /* rust object and err_out both +1 */ \
  SB_SEL(145, MTLTexture_getBytes, SYNC_FENCED, NONE, IMPL) /* rust exact bytes (pixel format block rows), OUT only, copied back from the slot */ \
  SB_SEL(146, MSC_Compile, PROXY_LOCAL, NONE, IMPL) /* rust no Metal object; in process */ \
  SB_SEL(147, MSC_Free, PROXY_LOCAL, NONE, IMPL) /* rust no Metal object; in process */ \
  SB_SEL(148, VM_GpuResourceID, SYNC_BYPASS, NONE, IMPL) /* rust flat params */ \
  SB_SEL(149, VM_NewRenderPipelineWithVertex, SYNC_BYPASS, PLUS1, IMPL) /* rust object and err_out both +1 */ \
  SB_SEL(150, VM_FX_Call, SYNC_BYPASS, MIXED, IMPL) /* rust MetalFX: descriptor/frame copied with its handles; CREATE_* +1, ENCODE_* with a command buffer fenced */ \
  SB_SEL(151, VM_ResidencyBytes, SYNC_FENCED, NONE, IMPL) /* rust flat params, fence = ring appended */ \
  SB_SEL(152, VM_SetShaderHud, WINDOW_PRESENT, NONE, IMPL) /* rust proxy-local layer; in process */ \
  SB_SEL(153, MSC_CompileGeometry, PROXY_LOCAL, NONE, IMPL) /* rust no Metal object; in process */ \
  SB_SEL(154, VM_NewGeometryPipeline, SYNC_BYPASS, PLUS1, IMPL) /* rust object and err_out both +1 */ \
  SB_SEL(155, VM_PublishArchiveExclusive, PROXY_LOCAL, NONE, IMPL) /* rust no Metal object; in process */ \
  SB_SEL(156, VM_FrameProfileEnable, SYNC_BYPASS, NONE, IMPL) /* rust accepted flag from the daemon */ \
  SB_SEL(157, VM_FrameProfileTake, SYNC_FENCED, NONE, IMPL) /* rust flat params, fence = ring appended */ \
  SB_SEL(158, VM_EncodeComputePass, ASYNC_RING, NONE, IMPL) /* rust deep copy into the ring record */ \
  SB_SEL(159, VM_EncodeRenderPass, ASYNC_RING, NONE, IMPL) /* rust deep copy into the ring record */ \
  SB_SEL(160, VM_EncodeBlitPass, ASYNC_RING, NONE, IMPL) /* rust deep copy into the ring record */ \
  SB_SEL(161, MTLHeap_maxAvailableSizeWithAlignment, SYNC_BYPASS, NONE, IMPL) /* rust bypass (r-opus P2-5) */ \
  SB_SEL(162, MTLHeap_usedSize, SYNC_BYPASS, NONE, IMPL) /* rust bypass (r-opus P2-5) */ \
  SB_SEL(163, VM_EncodePasses, ASYNC_RING, NONE, IMPL) /* rust deep copy into the ring record */ \
  SB_SEL(164, VM_HeapNewTextureFit, SYNC_BYPASS, PLUS1, IMPL) /* rust bypass, one fenced retry on nil (r-opus P2-5) */ \
  SB_SEL(165, VM_RtCaps, SYNC_BYPASS, NONE, IMPL) /* rust Slice 5: flat params, device IN; no device or no RT answers supports_raytracing=0 */ \
  SB_SEL(166, VM_RtPrepare, SYNC_BYPASS, PLUS1, IMPL) /* rust Slice 5: items + geometries deep-copied, items copied back; every made out_as is one +1 crossing; one fenced retry of the rest when the heap filled */ \
  SB_SEL(167, VM_EncodeAccelerationStructurePass, SYNC_BYPASS, NONE, IMPL) /* rust Slice 5: ordered sync call (fenced, bounded): ops/geometries/uses/label deep-copied; only the ops that pass encode_op's static checks are sent; done is the daemon's own prefix (P1-1); #5981 VICTORY_METAL_ASYNC_AS_ENCODE=1: an ASYNC_RING record whose done the PE side reads at seal (as_async.h) */ \
  SB_SEL(168, VM_HostMemory, SYNC_BYPASS, NONE, IMPL) /* rust flat params */ \
  SB_SEL(169, VM_PoolHeapNew, SHM_NOCOPY, PLUS1, IMPL) /* rust sync in the daemon; the buffer contents are mapped into the proxy (SB_CTL_POOL_EXPORT, one entry per VM piece) */ \
  SB_SEL(170, VM_ThreadQos, PROXY_LOCAL, NONE, IMPL) /* rust no Metal object; in process */ \
  SB_SEL(171, VM_GpuProfile, SYNC_BYPASS, MIXED, IMPL) /* rust Slice 5: CAPS/CALIBRATE sync; NEW_BUFFER sync, +1 sample buffer tracked by the daemon until its final release; ENCODE and RESOLVE ordered sync calls (fenced, bounded): ENCODE answers the encoder and ret the daemon made (P1-2), RESOLVE reads only the samples this command buffer use set up */ \
  SB_SEL(172, VM_RemapPages, PROXY_LOCAL, NONE, IMPL) /* rust in process, then mirrored into overlapping daemon wrap regions (SB_CTL_REGION_REMAP) */ \
  SB_SEL(175, VM_ThreadCounts, PROXY_LOCAL, NONE, IMPL) /* rust no Metal object; in process */ \
  SB_SEL(178, VM_NewComputePipelineTgCap, SYNC_BYPASS, PLUS1, IMPL) /* rust selector 29's info deep-copied, the cap and its answer flat; pso and err_out both +1 */ \
  SB_SEL(179, VM_NewMeshPipelineTgCap, SYNC_BYPASS, PLUS1, IMPL) /* rust selector 35's info deep-copied, the two caps and their answers flat; pso and err_out both +1 */ \

/* The length of __wine_unix_call_funcs (winemetal_unix.c): one past the
 * highest selector above. A table of another length is another build. */
#define SB_UNIX_COUNT 180
