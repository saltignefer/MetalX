//! PE->unix calls by unix call number, counted by victorymetal's frame
//! profile (`VM_TakeUnixCallHistogram`, frame_profile.h), and the bridge
//! function behind each number: what the frame profile's `unix_top` names.

/// The numbers the PE side counts one by one (`VM_UNIX_CALL_CODES`).
pub const CODES: usize = 256;

/// `__wine_unix_call_funcs` of `native/victorymetal/src/unix/winemetal_unix.c`
/// by number, without the `_`/`thunk_` prefix (checked against it by a test).
/// A number the table leaves out is `UNKNOWN`.
const NAMES: [&str; 180] = [
    "NSObject_retain",
    "NSObject_release",
    "NSArray_object",
    "NSArray_count",
    "MTLCopyAllDevices",
    "MTLDevice_recommendedMaxWorkingSetSize",
    "MTLDevice_currentAllocatedSize",
    "MTLDevice_name",
    "NSString_getCString",
    "MTLDevice_newCommandQueue",
    "NSAutoreleasePool_alloc_init",
    "MTLCommandQueue_commandBuffer",
    "MTLCommandBuffer_commit",
    "MTLCommandBuffer_waitUntilCompleted",
    "MTLCommandBuffer_status",
    "MTLDevice_newSharedEvent",
    "MTLSharedEvent_signaledValue",
    "MTLCommandBuffer_encodeSignalEvent",
    "MTLDevice_newBuffer",
    "MTLDevice_newSamplerState",
    "MTLDevice_newDepthStencilState",
    "MTLDevice_newTexture",
    "MTLBuffer_newTexture",
    "MTLTexture_newTextureView",
    "MTLDevice_minimumLinearTextureAlignmentForPixelFormat",
    "MTLDevice_newLibrary",
    "MTLLibrary_newFunction",
    "NSString_lengthOfBytesUsingEncoding",
    "NSObject_description",
    "MTLDevice_newComputePipelineState",
    "MTLCommandBuffer_blitCommandEncoder",
    "MTLCommandBuffer_computeCommandEncoder",
    "MTLCommandBuffer_renderCommandEncoder",
    "MTLCommandEncoder_endEncoding",
    "MTLDevice_newRenderPipelineState",
    "MTLDevice_newMeshRenderPipelineState",
    "MTLBlitCommandEncoder_encodeCommands",
    "MTLComputeCommandEncoder_encodeCommands",
    "MTLRenderCommandEncoder_encodeCommands",
    "MTLTexture_pixelFormat",
    "MTLTexture_width",
    "MTLTexture_height",
    "MTLTexture_depth",
    "MTLTexture_arrayLength",
    "MTLTexture_mipmapLevelCount",
    "MTLTexture_replaceRegion",
    "MTLBuffer_didModifyRange",
    "MTLCommandBuffer_presentDrawable",
    "MTLCommandBuffer_presentDrawableAfterMinimumDuration",
    "MTLDevice_supportsFamily",
    "MTLDevice_supportsBCTextureCompression",
    "MTLDevice_supportsTextureSampleCount",
    "MTLDevice_hasUnifiedMemory",
    "MTLCaptureManager_sharedCaptureManager",
    "MTLCaptureManager_startCapture",
    "MTLCaptureManager_stopCapture",
    "MTLDevice_newTemporalScaler",
    "MTLDevice_newSpatialScaler",
    "MTLCommandBuffer_encodeTemporalScale",
    "MTLCommandBuffer_encodeSpatialScale",
    "NSString_string",
    "NSString_alloc_init",
    "DeveloperHUDProperties_instance",
    "DeveloperHUDProperties_addLabel",
    "DeveloperHUDProperties_updateLabel",
    "DeveloperHUDProperties_remove",
    "MetalDrawable_texture",
    "MetalLayer_nextDrawable",
    "MTLDevice_supportsFXSpatialScaler",
    "MTLDevice_supportsFXTemporalScaler",
    "MetalLayer_setProps",
    "MetalLayer_getProps",
    "CreateMetalViewFromHWND",
    "ReleaseMetalView",
    "SM50Initialize",
    "SM50Destroy",
    "SM50Compile",
    "SM50GetCompiledBitcode",
    "SM50DestroyBitcode",
    "SM50GetErrorMessage",
    "SM50FreeError",
    "SM50CompileGeometryPipelineVertex",
    "SM50CompileGeometryPipelineGeometry",
    "NULL",
    "SM50CompileTessellationPipelineHull",
    "SM50CompileTessellationPipelineDomain",
    "MTLCommandEncoder_setLabel",
    "MTLDevice_setShouldMaximizeConcurrentCompilation",
    "SM50GetArgumentsInfo",
    "MTLCommandBuffer_error",
    "MTLCommandBuffer_logs",
    "MTLLogContainer_enumerate",
    "CGColorSpace_checkColorSpaceSupported",
    "MetalLayer_setColorSpace",
    "WMTGetPrimaryDisplayId",
    "WMTGetSecondaryDisplayId",
    "WMTGetDisplayDescription",
    "MetalLayer_getEDRValue",
    "MTLLibrary_newFunctionWithConstants",
    "WMTQueryDisplaySetting",
    "WMTUpdateDisplaySetting",
    "WMTQueryDisplaySettingForLayer",
    "MTLCommandBuffer_encodeWaitForEvent",
    "MTLSharedEvent_signalValue",
    "MTLSharedEvent_setWin32EventAtValue",
    "MTLDevice_newFence",
    "MTLDevice_newEvent",
    "MTLBuffer_updateContents",
    "SharedEventListener_create",
    "SharedEventListener_start",
    "SharedEventListener_destroy",
    "WMTGetOSVersion",
    "MTLDevice_newBinaryArchive",
    "MTLBinaryArchive_serialize",
    "DispatchData_alloc_init",
    "CacheReader_alloc_init",
    "CacheReader_get",
    "CacheWriter_alloc_init",
    "CacheWriter_set",
    "WMTSetMetalShaderCachePath",
    "MTLDevice_newSharedTexture",
    "WMTBootstrapRegister",
    "WMTBootstrapLookUp",
    "MTLSharedEvent_createMachPort",
    "MTLDevice_newSharedEventWithMachPort",
    "MTLDevice_registryID",
    "MTLSharedEvent_waitUntilSignaledValue",
    "MTLCounterSampleBuffer_newTimestampBuffer",
    "MTLCounterSampleBuffer_resolveCounterRange",
    "MTLCommandBuffer_blitCommandEncoderWithSampleBuffers",
    "MTLCommandBuffer_property",
    "MTLDevice_newTileRenderPipelineState",
    "MTLDevice_newResidencySet",
    "MTLResidencySet_addAllocations",
    "MTLResidencySet_removeAllocations",
    "MTLResidencySet_removeAllAllocations",
    "MTLResidencySet_commit",
    "MTLCommandQueue_addResidencySet",
    "MTLDevice_newHeap",
    "MTLDevice_heapBufferSizeAndAlign",
    "MTLDevice_heapTextureSizeAndAlign",
    "MTLHeap_newBuffer",
    "MTLHeap_newTexture",
    "MTLDevice_newIndirectCommandBuffer",
    "MTLDevice_newLibraryWithSource",
    "MTLTexture_getBytes",
    "MSC_Compile",
    "MSC_Free",
    "VM_GpuResourceID",
    "VM_NewRenderPipelineWithVertex",
    "VM_FX_Call",
    "VM_ResidencyBytes",
    "VM_SetShaderHud",
    "MSC_CompileGeometry",
    "VM_NewGeometryPipeline",
    "VM_PublishArchiveExclusive",
    "VM_FrameProfileEnable",
    "VM_FrameProfileTake",
    "VM_EncodeComputePass",
    "VM_EncodeRenderPass",
    "VM_EncodeBlitPass",
    "MTLHeap_maxAvailableSizeWithAlignment",
    "MTLHeap_usedSize",
    "VM_EncodePasses",
    "VM_HeapNewTextureFit",
    "VM_RtCaps",
    "VM_RtPrepare",
    "VM_EncodeAccelerationStructurePass",
    "VM_HostMemory",
    "VM_PoolHeapNew",
    "VM_ThreadQos",
    "VM_GpuProfile",
    "VM_RemapPages",
    // 173 and 174 belong to other lines (VM_ComputePsoLimits on
    // t3/a-u1-metal-pool, VM_ThreadTiers on t3/thread-tiers).
    UNKNOWN,
    UNKNOWN,
    "VM_ThreadCounts",
    // 176 and 177 belong to other lines (VM_HostRegion, VM_ReleaseObjects).
    UNKNOWN,
    UNKNOWN,
    "VM_NewComputePipelineTgCap",
    "VM_NewMeshPipelineTgCap",
];

const UNKNOWN: &str = "unknown";

/// The bridge function behind unix call number `code`.
pub fn name(code: usize) -> &'static str {
    NAMES.get(code).copied().unwrap_or(UNKNOWN)
}

/// The `n` numbers called most, most first (ties: lower number first);
/// numbers never called are left out.
pub fn top(counts: &[u64], n: usize) -> Vec<(usize, u64)> {
    let mut called: Vec<(usize, u64)> = counts
        .iter()
        .copied()
        .enumerate()
        .filter(|&(_, calls)| calls != 0)
        .collect();
    called.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    called.truncate(n);
    called
}

/// Reads and resets the calls per number; `None` when collection is off or
/// victorymetal.dll predates the histogram.
#[cfg(windows)]
pub fn take() -> Option<Vec<u64>> {
    use std::sync::OnceLock;
    static F: OnceLock<usize> = OnceLock::new();
    let f = *F.get_or_init(|| crate::sys::symbol(b"VM_TakeUnixCallHistogram\0") as usize);
    if f == 0 {
        return None;
    }
    let mut counts = vec![0; CODES];
    // SAFETY: frame_profile.h's signature; `counts` holds CODES entries.
    let written = unsafe {
        core::mem::transmute::<usize, unsafe extern "C" fn(*mut u64, u32) -> u32>(f)(
            counts.as_mut_ptr(),
            CODES as u32,
        )
    };
    (written != 0).then(|| {
        counts.truncate(written as usize);
        counts
    })
}

#[cfg(test)]
mod tests {
    use super::{CODES, NAMES, UNKNOWN, name, top};

    const UNIX: &str = include_str!("../../../native/victorymetal/src/unix/winemetal_unix.c");
    const HEADERS: [&str; 7] = [
        include_str!("../../../native/victorymetal/src/msc.h"),
        include_str!("../../../native/victorymetal/src/metalfx.h"),
        include_str!("../../../native/victorymetal/src/frame_profile.h"),
        include_str!("../../../native/victorymetal/src/winemetal_thunks.h"),
        include_str!("../../../native/victorymetal/src/pass.h"),
        include_str!("../../../native/victorymetal/src/rt.h"),
        include_str!("../../../native/victorymetal/src/gpu_profile.h"),
    ];

    fn define(symbol: &str) -> usize {
        HEADERS
            .iter()
            .flat_map(|header| header.lines())
            .find_map(|line| {
                let rest = line.strip_prefix("#define ")?.strip_prefix(symbol)?;
                rest.trim().parse().ok()
            })
            .unwrap_or_else(|| panic!("no #define {symbol}"))
    }

    fn without_comments(text: &str) -> String {
        let mut out = String::new();
        let mut rest = text;
        while let Some(start) = rest.find("/*") {
            out.push_str(&rest[..start]);
            rest = &rest[start..][rest[start..].find("*/").expect("closed comment") + 2..];
        }
        out + rest
    }

    /// The unix side's call table, numbered as Wine dispatches it.
    fn unix_table() -> Vec<(usize, String)> {
        let start = UNIX
            .find("const void *__wine_unix_call_funcs[] = {")
            .expect("the unix call table");
        let body = &UNIX[start..];
        let body = &body[body.find('{').unwrap() + 1..body.find("};").unwrap()];
        let mut next = 0;
        without_comments(body)
            .split(',')
            .map(str::trim)
            .filter(|entry| !entry.is_empty())
            .map(|entry| {
                let function = match entry.strip_prefix('[') {
                    Some(designated) => {
                        let (symbol, function) = designated.split_once(']').unwrap();
                        next = define(symbol.trim());
                        function.trim().trim_start_matches('=').trim()
                    }
                    None => entry,
                };
                let function = function.trim_start_matches('&');
                let function = function
                    .strip_prefix("thunk_")
                    .or_else(|| function.strip_prefix('_'))
                    .unwrap_or(function);
                next += 1;
                (next - 1, function.to_owned())
            })
            .collect()
    }

    #[test]
    fn names_follow_the_unix_call_table() {
        let table = unix_table();
        assert_eq!(table.iter().map(|&(code, _)| code + 1).max(), Some(NAMES.len()));
        for (code, function) in &table {
            assert_eq!(name(*code), function, "unix call {code}");
        }
        for (code, &function) in NAMES.iter().enumerate() {
            if !table.iter().any(|&(c, _)| c == code) {
                assert_eq!(function, UNKNOWN, "unix call {code} is not in the table");
            }
        }
        assert!(NAMES.len() <= CODES);
        assert_eq!(name(CODES), UNKNOWN);
    }

    /// The WoW64 table has every victorymetal addition the native one has,
    /// at the same number.
    #[test]
    fn the_wow64_table_has_the_additions() {
        let wow64 = UNIX
            .split("const void *__wine_unix_call_wow64_funcs[] = {")
            .nth(1)
            .and_then(|body| body.split("};").next())
            .expect("the WoW64 unix call table");
        for entry in ["[VM_UNIX_HEAP_USED_SIZE] = &_MTLHeap_usedSize,",
            "[VM_UNIX_ENCODE_PASSES] = &_VM_EncodePasses,",
            "[VM_UNIX_HEAP_NEW_TEXTURE_FIT] = &_VM_HeapNewTextureFit,",
            "[VM_UNIX_RT_CAPS] = &_VM_RtCaps,",
            "[VM_UNIX_RT_PREPARE] = &_VM_RtPrepare,",
            "[VM_UNIX_ENCODE_ACCEL_PASS] = &_VM_EncodeAccelerationStructurePass,",
            "[VM_UNIX_HOST_MEMORY] = &_VM_HostMemory,",
            "[VM_UNIX_POOL_HEAP_NEW] = &_VM_PoolHeapNew,",
            "[VM_UNIX_GPU_PROFILE] = &_VM_GpuProfile,",
            "[VM_UNIX_THREAD_QOS] = &_VM_ThreadQos,",
            "[VM_UNIX_THREAD_COUNTS] = &_VM_ThreadCounts,",
            "[VM_UNIX_NEW_COMPUTE_PSO_TG_CAP] = &_VM_NewComputePipelineTgCap,",
            "[VM_UNIX_NEW_MESH_PSO_TG_CAP] = &_VM_NewMeshPipelineTgCap,"]
        {
            assert!(wow64.contains(entry), "WoW64 table lacks {entry}");
        }
        assert_eq!(define("VM_UNIX_ENCODE_PASSES"), 163);
        assert_eq!(name(163), "VM_EncodePasses");
        assert_eq!(define("VM_UNIX_HEAP_NEW_TEXTURE_FIT"), 164);
        assert_eq!(name(164), "VM_HeapNewTextureFit");
        assert_eq!(define("VM_UNIX_RT_CAPS"), 165);
        assert_eq!(name(165), "VM_RtCaps");
        assert_eq!(define("VM_UNIX_RT_PREPARE"), 166);
        assert_eq!(name(166), "VM_RtPrepare");
        assert_eq!(define("VM_UNIX_ENCODE_ACCEL_PASS"), 167);
        assert_eq!(name(167), "VM_EncodeAccelerationStructurePass");
        assert_eq!(define("VM_UNIX_HOST_MEMORY"), 168);
        assert_eq!(name(168), "VM_HostMemory");
        assert_eq!(define("VM_UNIX_POOL_HEAP_NEW"), 169);
        assert_eq!(name(169), "VM_PoolHeapNew");
        assert_eq!(define("VM_UNIX_GPU_PROFILE"), 171);
        assert_eq!(name(171), "VM_GpuProfile");
        // 169 stays U1's (VM_PoolHeapNew on t3/a-on-main).
        assert_eq!(define("VM_UNIX_THREAD_QOS"), 170);
        assert_eq!(name(170), "VM_ThreadQos");
        assert_eq!(define("VM_UNIX_THREAD_COUNTS"), 175);
        assert_eq!(name(175), "VM_ThreadCounts");
        assert_eq!(define("VM_UNIX_NEW_COMPUTE_PSO_TG_CAP"), 178);
        assert_eq!(name(178), "VM_NewComputePipelineTgCap");
        assert_eq!(define("VM_UNIX_NEW_MESH_PSO_TG_CAP"), 179);
        assert_eq!(name(179), "VM_NewMeshPipelineTgCap");
    }

    #[test]
    fn top_callers_come_most_first_without_the_uncalled() {
        let mut counts = vec![0; CODES];
        counts[0] = 90_000;
        counts[1] = 90_000;
        counts[37] = 3_000;
        counts[158] = 2_500;
        counts[40] = 7;
        assert_eq!(top(&counts, 3), [(0, 90_000), (1, 90_000), (37, 3_000)]);
        assert_eq!(top(&counts, 10).len(), 5);
        assert!(top(&[0; 4], 10).is_empty());
        assert_eq!(name(158), "VM_EncodeComputePass");
    }
}
