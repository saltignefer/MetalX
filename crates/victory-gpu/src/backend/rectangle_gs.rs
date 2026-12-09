//! The generated rectangle GS depends only on the linked shader signatures.

use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex, OnceLock};

use victory_shader::{Container, FourCC, ShaderError};

type SignatureKey = (Option<blake3::Hash>, Option<blake3::Hash>);
type Generated = Result<Arc<[u8]>, Arc<ShaderError>>;

#[derive(Default)]
struct Memo(Mutex<HashMap<SignatureKey, Arc<OnceLock<Generated>>>>);

pub(super) fn emit(vs: &[u8], ps: Option<&[u8]>) -> Generated {
    static MEMO: LazyLock<Memo> = LazyLock::new(Memo::default);
    MEMO.emit(vs, ps)
}

impl Memo {
    fn emit(&self, vs: &[u8], ps: Option<&[u8]>) -> Generated {
        let outputs = signature(vs, FourCC::OSG1)?;
        let inputs = match ps {
            Some(ps) => signature(ps, FourCC::ISG1)?,
            None => None,
        };
        let entry = self
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entry((outputs, inputs))
            .or_default()
            .clone();
        entry
            .get_or_init(|| {
                victory_shader::emit::rect_list_gs(vs, ps)
                    .map(Arc::from)
                    .map_err(Arc::new)
            })
            .clone()
    }
}

fn signature(dxil: &[u8], kind: FourCC) -> Result<Option<blake3::Hash>, ShaderError> {
    Ok(Container::parse(dxil)?
        .part(kind)
        .map(|part| blake3::hash(part.data)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn signature(name: &[u8], kind: u32, component: u32, mask: u8) -> Vec<u8> {
        let mut bytes = Vec::new();
        for word in [1, 8, 0, 40, 0, kind, component, 0, u32::from(mask), 0] {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        bytes.extend_from_slice(name);
        bytes.push(0);
        bytes
    }

    fn container(kind: [u8; 4], sig: &[u8], digest_byte: u8) -> Vec<u8> {
        let mut bytes = b"DXBC".to_vec();
        bytes.extend_from_slice(&[digest_byte; 16]);
        for word in [1, (44 + sig.len()) as u32, 1, 36] {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        bytes.extend_from_slice(&kind);
        bytes.extend_from_slice(&(sig.len() as u32).to_le_bytes());
        bytes.extend_from_slice(sig);
        bytes
    }

    #[test]
    fn distinct_containers_share_gs_when_both_signatures_match() {
        let vs_sig = signature(b"SV_Position", 1, 3, 0xf);
        let ps_sig = signature(b"VICTORYPRIMID", 0, 1, 1);
        let vs = container(*b"OSG1", &vs_sig, 0);
        let ps = container(*b"ISG1", &ps_sig, 1);
        let first = super::emit(&vs, Some(&ps)).unwrap();
        let repeated = super::emit(
            &container(*b"OSG1", &vs_sig, 2),
            Some(&container(*b"ISG1", &ps_sig, 3)),
        )
        .unwrap();
        assert!(Arc::ptr_eq(&first, &repeated));

        let without_pixel = super::emit(&vs, None).unwrap();
        assert_ne!(first, without_pixel);
        let mut invalid_vs_sig = vs_sig;
        invalid_vs_sig[32] = 1; // Position now has only one component.
        assert!(super::emit(&container(*b"OSG1", &invalid_vs_sig, 0), Some(&ps)).is_err());
    }
}
