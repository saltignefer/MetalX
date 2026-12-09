//! What a texture is made with, kept on the Rust side: none of it can change
//! after creation, and every getter of it on `MTLTexture` costs a Wine unix
//! call (a Rosetta round trip).

/// `MTLTextureType` values (dxmt's `WMTTextureType`).
pub(crate) mod kind {
    pub(crate) const ARRAY_1D: u32 = 1;
    pub(crate) const ARRAY_2D: u32 = 3;
    pub(crate) const CUBE: u32 = 5;
    pub(crate) const CUBE_ARRAY: u32 = 6;
    pub(crate) const TYPE_3D: u32 = 7;
    pub(crate) const MULTISAMPLE_ARRAY_2D: u32 = 8;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureMeta {
    pub pixel_format: u32,
    pub texture_type: u32,
    pub width: u64,
    pub height: u64,
    pub depth: u64,
    pub array_length: u64,
    pub mipmap_level_count: u64,
    pub sample_count: u64,
    pub usage: u32,
}

impl TextureMeta {
    /// What `newTextureViewWithPixelFormat:textureType:levels:slices:` makes
    /// of this texture: the view's level 0 is level `levels.0` here.
    pub fn view(
        &self,
        pixel_format: u32,
        texture_type: u32,
        levels: (u16, u16),
        slices: (u16, u16),
    ) -> Self {
        let level = u32::from(levels.0);
        let extent = |axis: u64| axis.checked_shr(level).unwrap_or(0).max(1);
        let slices = u64::from(slices.1);
        let array_length = match texture_type {
            kind::ARRAY_1D | kind::ARRAY_2D | kind::MULTISAMPLE_ARRAY_2D => slices,
            kind::CUBE_ARRAY => slices / 6,
            // A cube view's six slices are its faces, one texture.
            kind::CUBE => 1,
            _ => 1,
        };
        Self {
            pixel_format,
            texture_type,
            width: extent(self.width),
            height: extent(self.height),
            depth: if texture_type == kind::TYPE_3D {
                extent(self.depth)
            } else {
                1
            },
            array_length: array_length.max(1),
            mipmap_level_count: u64::from(levels.1).max(1),
            sample_count: self.sample_count,
            usage: self.usage,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{TextureMeta, kind};

    const PARENT: TextureMeta = TextureMeta {
        pixel_format: 115,
        texture_type: kind::ARRAY_2D,
        width: 2560,
        height: 1440,
        depth: 1,
        array_length: 4,
        mipmap_level_count: 12,
        sample_count: 1,
        usage: 7,
    };

    #[test]
    fn a_view_starts_at_its_first_level_and_keeps_its_slices() {
        let view = PARENT.view(70, 2, (3, 1), (2, 1));
        assert_eq!(
            view,
            TextureMeta {
                pixel_format: 70,
                texture_type: 2,
                width: 320,
                height: 180,
                depth: 1,
                array_length: 1,
                mipmap_level_count: 1,
                sample_count: 1,
                usage: 7,
            }
        );
        let array = PARENT.view(115, kind::ARRAY_2D, (0, 12), (1, 3));
        assert_eq!(
            (array.width, array.array_length, array.mipmap_level_count),
            (2560, 3, 12)
        );
    }

    #[test]
    fn small_mips_and_cubes_follow_metal() {
        let tiny = PARENT.view(115, 2, (13, 1), (0, 1));
        assert_eq!((tiny.width, tiny.height), (1, 1));
        let cubes = TextureMeta {
            texture_type: kind::CUBE_ARRAY,
            array_length: 2,
            ..PARENT
        };
        assert_eq!(
            cubes
                .view(115, kind::CUBE_ARRAY, (0, 1), (0, 12))
                .array_length,
            2
        );
        assert_eq!(cubes.view(115, kind::CUBE, (0, 1), (6, 6)).array_length, 1);
        let volume = TextureMeta {
            texture_type: kind::TYPE_3D,
            depth: 64,
            array_length: 1,
            ..PARENT
        };
        assert_eq!(volume.view(115, kind::TYPE_3D, (2, 1), (0, 1)).depth, 16);
    }
}
