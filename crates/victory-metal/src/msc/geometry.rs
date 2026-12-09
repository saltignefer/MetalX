/// Reflection needed to construct a triangle-list geometry emulation pipeline.
#[derive(Clone, Copy, Debug)]
pub struct GeometryConfig {
    pub vertex_output_size: u32,
    pub max_input_primitives: u32,
    pub max_payload_size: u32,
}

/// MSC's triangle-list object/mesh draw ABI (Metal 3 runtime helper).
#[derive(Clone, Copy, Debug)]
pub struct GeometryDraw {
    pub args: [u8; 20],
    pub info: [u8; 24],
    pub groups: [u64; 3],
    pub object_threads: [u64; 3],
    pub mesh_threads: [u64; 3],
}

impl GeometryConfig {
    pub fn object_vertex_stride(self) -> Option<u32> {
        if self.vertex_output_size == 0
            || !(1..=256).contains(&self.max_input_primitives)
            || !(1..=16384).contains(&self.max_payload_size)
        {
            return None;
        }
        let primitives = ((16384 - 32) / self.vertex_output_size / 3)
            .min(1024 * self.max_input_primitives)
            .min(256 / 3);
        (primitives != 0).then_some(primitives * 3)
    }

    /// The index address points at the start of the index view; `first` is in elements.
    /// Returns None for an empty draw or invalid config.
    pub fn draw(
        self,
        count: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
        index: Option<(u8, u64, i32)>,
    ) -> Option<GeometryDraw> {
        let stride = self.object_vertex_stride()?;
        let count = count / 3 * 3;
        if count == 0 || instances == 0 || instances > u16::MAX.into() {
            return None;
        }
        let (args_words, index_type, address) = match index {
            None => ([count, instances, first, first_instance, 0], 0u16, 0u64),
            Some((t @ 0..=1, address, base)) if address != 0 => (
                [count, instances, first, base as u32, first_instance],
                u16::from(t) + 1,
                address,
            ),
            _ => return None,
        };
        let mut args = [0; 20];
        for (out, value) in args.chunks_exact_mut(4).zip(args_words) {
            out.copy_from_slice(&value.to_le_bytes());
        }
        Some(GeometryDraw {
            args,
            info: self.draw_info(stride, index_type, address),
            groups: [u64::from(count.div_ceil(stride)), u64::from(instances), 1],
            object_threads: [u64::from(stride), 1, 1],
            mesh_threads: [u64::from(self.max_input_primitives), 1, 1],
        })
    }

    pub(crate) fn draw_info(self, stride: u32, index_type: u16, address: u64) -> [u8; 24] {
        let mut info = [0; 24];
        info[..2].copy_from_slice(&index_type.to_le_bytes());
        info[2] = 3; // IRRuntimePrimitiveTypeTriangle
        info[3] = 3; // threadsPerPatch
        // gsInstanceCount is the GS `[instance(N)]` count (always 1 here,
        // checked in convert_geometry); draw instancing is already carried by
        // groups[1] = instances and args[1] = instances. Passing `instances`
        // here causes MSC's object shader to spawn `instances^2` mesh groups
        // and hit Metal Code=8 OOM.
        for (out, value) in info[4..16].chunks_exact_mut(2).zip([
            self.max_input_primitives,
            stride,
            self.max_input_primitives,
            1,
            stride / 3,
            3,
        ]) {
            out.copy_from_slice(&(value as u16).to_le_bytes());
        }
        info[16..].copy_from_slice(&address.to_le_bytes());
        info
    }
}

pub const VERTEX_TABLE_SLOTS: usize = 31;

/// One entry of MSC's IRRuntimeVertexBuffers table (vertex bind point 6).
#[derive(Clone, Copy, Debug, Default)]
pub struct VertexBufferEntry {
    pub address: u64,
    pub length: u32,
    pub stride: u32,
}

/// Serialize the GPU addresses and draw-time buffer sizes and strides.
pub fn vertex_table_bytes(
    entries: &[VertexBufferEntry; VERTEX_TABLE_SLOTS],
) -> [u8; VERTEX_TABLE_SLOTS * 16] {
    let mut bytes = [0; VERTEX_TABLE_SLOTS * 16];
    for (out, entry) in bytes.chunks_exact_mut(16).zip(entries) {
        out[..8].copy_from_slice(&entry.address.to_le_bytes());
        out[8..12].copy_from_slice(&entry.length.to_le_bytes());
        out[12..].copy_from_slice(&entry.stride.to_le_bytes());
    }
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    fn u16_at(bytes: &[u8], at: usize) -> u16 {
        u16::from_le_bytes(bytes[at..at + 2].try_into().unwrap())
    }

    fn u32_at(bytes: &[u8], at: usize) -> u32 {
        u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
    }

    fn u64_at(bytes: &[u8], at: usize) -> u64 {
        u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap())
    }

    #[test]
    fn vertex_table_packs_address_length_and_stride() {
        let mut entries = [VertexBufferEntry::default(); VERTEX_TABLE_SLOTS];
        entries[2] = VertexBufferEntry {
            address: 0x1234_5678_9abc,
            length: 144,
            stride: 24,
        };
        let table = vertex_table_bytes(&entries);
        assert_eq!(&table[..32], &[0; 32]);
        assert_eq!(u64_at(&table, 32), 0x1234_5678_9abc);
        assert_eq!(u32_at(&table, 40), 144);
        assert_eq!(u32_at(&table, 44), 24);
    }

    #[test]
    fn geometry_config_stride_and_validation() {
        // vertex_output_size=16 -> (16384-32)/16/3 = 340, capped to 256/3 = 85 prims -> 255 verts.
        let cfg = GeometryConfig {
            vertex_output_size: 16,
            max_input_primitives: 32,
            max_payload_size: 16256,
        };
        assert_eq!(cfg.object_vertex_stride(), Some(255));

        // Large vertex output (e.g. 256 bytes): (16384-32)/256/3 = 21 prims -> 63 verts.
        let big = GeometryConfig {
            vertex_output_size: 256,
            max_input_primitives: 32,
            max_payload_size: 16384,
        };
        assert_eq!(big.object_vertex_stride(), Some(63));

        // Invalid configs.
        assert_eq!(
            GeometryConfig {
                vertex_output_size: 0,
                max_input_primitives: 32,
                max_payload_size: 1024
            }
            .object_vertex_stride(),
            None
        );
        assert_eq!(
            GeometryConfig {
                vertex_output_size: 16,
                max_input_primitives: 0,
                max_payload_size: 1024
            }
            .object_vertex_stride(),
            None
        );
        assert_eq!(
            GeometryConfig {
                vertex_output_size: 16,
                max_input_primitives: 257,
                max_payload_size: 1024
            }
            .object_vertex_stride(),
            None
        );
        assert_eq!(
            GeometryConfig {
                vertex_output_size: 16,
                max_input_primitives: 32,
                max_payload_size: 0
            }
            .object_vertex_stride(),
            None
        );
        assert_eq!(
            GeometryConfig {
                vertex_output_size: 16,
                max_input_primitives: 32,
                max_payload_size: 16385
            }
            .object_vertex_stride(),
            None
        );
        assert_eq!(
            GeometryConfig {
                vertex_output_size: 6000,
                max_input_primitives: 32,
                max_payload_size: 16384
            }
            .object_vertex_stride(),
            None
        );
    }

    #[test]
    fn geometry_draw_abi_layout_direct_and_indexed() {
        let cfg = GeometryConfig {
            vertex_output_size: 16,
            max_input_primitives: 32,
            max_payload_size: 16256,
        };

        // Direct draw spanning 2 object threadgroups (288 > 255) and 3 instances, truncated from 290 to 288.
        let direct = cfg.draw(290, 3, 6, 2, None).unwrap();
        assert_eq!(direct.groups, [2, 3, 1]);
        assert_eq!(direct.object_threads, [255, 1, 1]);
        assert_eq!(direct.mesh_threads, [32, 1, 1]);
        assert_eq!(
            [0, 4, 8, 12, 16].map(|o| u32_at(&direct.args, o)),
            [288, 3, 6, 2, 0]
        );
        assert_eq!(u16_at(&direct.info, 0), 0); // kIRNonIndexedDraw
        assert_eq!(direct.info[2], 3); // IRRuntimePrimitiveTypeTriangle
        assert_eq!(direct.info[3], 3); // threadsPerPatch
        assert_eq!(u16_at(&direct.info, 4), 32); // maxInputPrimitivesPerMeshThreadgroup
        assert_eq!(u16_at(&direct.info, 6), 255); // objectThreadgroupVertexStride
        assert_eq!(u16_at(&direct.info, 8), 32); // meshThreadgroupPrimitiveStride
        assert_eq!(u16_at(&direct.info, 10), 1); // gsInstanceCount
        assert_eq!(u16_at(&direct.info, 12), 85); // patchesPerObjectThreadgroup
        assert_eq!(u16_at(&direct.info, 14), 3); // inputControlPointsPerPatch
        assert_eq!(u64_at(&direct.info, 16), 0);

        // R16 indexed with negative baseVertex, R32 indexed.
        let r16 = cfg
            .draw(6, 1, 1, 0, Some((0, 0x1234_5678_9abc, -5)))
            .unwrap();
        assert_eq!(
            [0, 4, 8, 12, 16].map(|o| u32_at(&r16.args, o)),
            [6, 1, 1, (-5i32) as u32, 0]
        );
        assert_eq!(u16_at(&r16.info, 0), 1);
        assert_eq!(u64_at(&r16.info, 16), 0x1234_5678_9abc);

        let r32 = cfg.draw(3, 2, 4, 5, Some((1, 0xdead_beef, 10))).unwrap();
        assert_eq!(
            [0, 4, 8, 12, 16].map(|o| u32_at(&r32.args, o)),
            [3, 2, 4, 10, 5]
        );
        assert_eq!(u16_at(&r32.info, 0), 2);
        assert_eq!(u64_at(&r32.info, 16), 0xdead_beef);

        // Rejections.
        assert!(cfg.draw(2, 1, 0, 0, None).is_none());
        assert!(cfg.draw(3, 0, 0, 0, None).is_none());
        assert!(cfg.draw(3, 1, 0, 0, Some((0, 0, 0))).is_none());
        assert!(cfg.draw(3, 1, 0, 0, Some((2, 0x1000, 0))).is_none());
    }
}
