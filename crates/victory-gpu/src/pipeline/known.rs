//! What program each of the title's own containers holds, so that a pipeline
//! made from loose pieces ([`super::pieces`]) is taken for the program it
//! stands for wherever the layer names programs by the hash of the title's
//! container (the bake list, `VICTORY_SKIP_PIPELINES`) or by a name the
//! container carries (the ambient passes, the ray-tracing switches).
//!
//! A container made from pieces is ours: its hash is not the title's, and it
//! holds no names as text. Both kinds of container carry the title's own
//! 16-byte key of the program (`victory_shader::pieces::program_of_stock`
//! and `program_of_pieces`), and this index maps that key to what the
//! title's containers of it are: their logged hashes and which of [`NAMES`]
//! they carry.
//!
//! The index is fed by the title's containers as they arrive
//! ([`note_stock`]), only in a run that makes pipelines from pieces
//! (`VICTORY_PIPELINE_PIECES=1`) or that is asked to fill it
//! (`VICTORY_PIPELINE_INDEX=1`, for a run without pieces whose title passes
//! every container itself). It is kept in the pipeline cache folder
//! (`pieces-programs.v1`), so a later run with pieces knows the programs an
//! earlier run saw: a title that makes a pipeline from pieces never passes
//! the container of that program in the same run.
//!
//! Hashes and name bits only: nothing of the title's bytes is kept.

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Mutex, OnceLock};

use victory_shader::pieces::ProgramHash;

/// The program names the layer looks for in a container's text, which a
/// container made from pieces does not carry. In every container seen with
/// one, it lies inside [`PREFIX`].
pub(super) const NAMES: [&[u8]; 6] = [
    b"CS_RaytracingResolve",
    b"CS_ScreenProbes_ActivateRays",
    b"CS_ScreenProbes_TemporalResolve",
    b"ps_sky_paraboloid_reflection",
    BAKE_NAMES[0],
    BAKE_NAMES[1],
];

/// The starts of the names of the title's decoration bake pixel programs
/// (`PS_DecorationBlend_0011_ff00f5de_Wrapped`, 51 of them in all:
/// [`super::Shader::is_bake_pixel`]).
pub(super) const BAKE_NAMES: [&[u8]; 2] = [b"PS_DecorationBlend_", b"PS_BakeDecorations_"];

/// How much of a container is searched for [`NAMES`] and its `HASH` part.
const PREFIX: usize = 8192;

/// The file of the index in the pipeline cache folder.
pub(super) const FILE: &str = "pieces-programs.v1";
const HEADER: &[u8] = b"VPPI\x01\r\n\0";
/// The program key, the logged hash as a number, the name bits, and the
/// first byte of the record's BLAKE3.
const RECORD: usize = 16 + 8 + 1 + 1;
/// Containers of one program kept at most (variants of a program share its
/// key).
const MAX_STOCK: usize = 16;

/// What the index knows of one program.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(super) struct Known {
    /// The logged hashes (the first 16 hex digits of the BLAKE3) of the
    /// title's containers that hold it.
    pub(super) stock: Vec<u64>,
    /// Bit n: a container of it carries `NAMES[n]`.
    pub(super) named: u8,
}

/// Program key to what is known of it.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(super) struct Index(HashMap<ProgramHash, Known>);

impl Index {
    /// Notes that the container with logged hash `stock` holds `program`
    /// and carries `named`; whether that is news.
    pub(super) fn insert(&mut self, program: ProgramHash, stock: u64, named: u8) -> bool {
        let k = self.0.entry(program).or_default();
        let new_name = named & !k.named != 0;
        k.named |= named;
        if k.stock.contains(&stock) || k.stock.len() == MAX_STOCK {
            return new_name;
        }
        k.stock.push(stock);
        true
    }

    pub(super) fn get(&self, program: &ProgramHash) -> Option<&Known> {
        self.0.get(program)
    }

    /// The records of a file; a torn or garbled record is skipped.
    pub(super) fn decode(bytes: &[u8]) -> Self {
        let mut index = Self::default();
        let Some(records) = bytes.strip_prefix(HEADER) else {
            return index;
        };
        for r in records.as_chunks::<RECORD>().0 {
            if blake3::hash(&r[..RECORD - 1]).as_bytes()[0] != r[RECORD - 1] {
                continue;
            }
            let program: ProgramHash = r[..16].try_into().expect("16 bytes");
            let stock = u64::from_le_bytes(r[16..24].try_into().expect("8 bytes"));
            index.insert(program, stock, r[24]);
        }
        index
    }

    /// One record of a file.
    pub(super) fn record(program: &ProgramHash, stock: u64, named: u8) -> [u8; RECORD] {
        let mut r = [0u8; RECORD];
        r[..16].copy_from_slice(program);
        r[16..24].copy_from_slice(&stock.to_le_bytes());
        r[24] = named;
        r[RECORD - 1] = blake3::hash(&r[..RECORD - 1]).as_bytes()[0];
        r
    }
}

/// Which of [`NAMES`] the first [`PREFIX`] bytes of `container` carry.
pub(super) fn name_bits(container: &[u8]) -> u8 {
    let prefix = &container[..container.len().min(PREFIX)];
    let mut bits = 0;
    for (at, &b) in prefix.iter().enumerate() {
        // (every name starts with "CS_", "ps_" or "PS_": most bytes are none)
        if b != b'C' && b != b'p' && b != b'P' {
            continue;
        }
        for (n, name) in NAMES.iter().enumerate() {
            if prefix[at..].starts_with(name) {
                bits |= 1 << n;
            }
        }
    }
    bits
}

/// The logged hash of a container as a number.
pub(super) fn stock_number(hash: &str) -> Option<u64> {
    u64::from_str_radix(hash, 16).ok()
}

/// The process's index and the records it has not written yet.
struct State {
    index: Index,
    pending: Vec<u8>,
}

fn state() -> &'static Mutex<State> {
    static STATE: OnceLock<Mutex<State>> = OnceLock::new();
    STATE.get_or_init(|| {
        Mutex::new(State {
            index: Index::default(),
            pending: Vec::new(),
        })
    })
}

/// Whether the title's containers are noted ([`note_stock`]).
pub(super) fn recording() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        super::pieces::asked() || std::env::var("VICTORY_PIPELINE_INDEX").is_ok_and(|v| v == "1")
    })
}

/// Notes a container the title passed itself, the first time the shader
/// table sees it. Title thread: a walk of its part table and a search of its
/// first 8 KiB for the names, then a lookup; a container with no `HASH`
/// part costs the walk only.
pub(super) fn note_stock(container: &[u8], hash: &str) {
    let Some(program) = victory_shader::pieces::program_of_stock(container) else {
        return;
    };
    let Some(stock) = stock_number(hash) else {
        return;
    };
    let named = name_bits(container);
    let mut s = state().lock().unwrap_or_else(|e| e.into_inner());
    if s.index.insert(program, stock, named) {
        s.pending.extend(Index::record(&program, stock, named));
    }
}

/// Reads the index kept in `dir` into the process's.
pub(super) fn load(dir: &Path) {
    let read = Index::decode(&std::fs::read(dir.join(FILE)).unwrap_or_default());
    let mut s = state().lock().unwrap_or_else(|e| e.into_inner());
    for (program, k) in read.0 {
        for stock in k.stock {
            s.index.insert(program, stock, k.named);
        }
    }
    let programs = s.index.0.len();
    drop(s);
    if programs > 0 {
        tracing::info!(programs, "programs of the title's containers known from earlier runs, which pipelines from pieces are matched by");
    }
}

/// Appends what was noted since the last save to the file in `dir`.
pub(super) fn save(dir: &Path) {
    use std::io::Write;
    let pending = std::mem::take(&mut state().lock().unwrap_or_else(|e| e.into_inner()).pending);
    if pending.is_empty() {
        return;
    }
    let path = dir.join(FILE);
    // (a file of another format is started again: its records are no use)
    let fresh = std::fs::read(&path).map_or(true, |b| !b.starts_with(HEADER));
    let written = std::fs::create_dir_all(dir)
        .and_then(|()| std::fs::OpenOptions::new().create(true).append(true).open(&path))
        .and_then(|mut f| {
            if fresh {
                f.set_len(0)?;
                f.write_all(HEADER)?;
            }
            f.write_all(&pending)
        });
    if let Err(e) = written {
        tracing::warn!(error = %e, "the index of the title's programs was not written");
    }
}

/// The logged hashes of the title's containers that hold `program`; empty
/// when none is known.
pub(super) fn stock_hashes(program: &ProgramHash) -> Vec<String> {
    let s = state().lock().unwrap_or_else(|e| e.into_inner());
    s.index
        .get(program)
        .map(|k| k.stock.iter().map(|n| format!("{n:016x}")).collect())
        .unwrap_or_default()
}

/// Whether a title container of `program` carries `name` (one of [`NAMES`]).
pub(super) fn program_named(program: &ProgramHash, name: &[u8]) -> bool {
    let Some(bit) = NAMES.iter().position(|n| *n == name) else {
        return false;
    };
    let s = state().lock().unwrap_or_else(|e| e.into_inner());
    s.index.get(program).is_some_and(|k| k.named >> bit & 1 != 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn records_round_trip_and_garbled_ones_are_skipped() {
        let (a, b) = ([1u8; 16], [2u8; 16]);
        let mut file = HEADER.to_vec();
        file.extend(Index::record(&a, 0x0123_4567_89ab_cdef, 0b1000));
        file.extend(Index::record(&b, 7, 0));
        // a second container of `a`, and the first again
        file.extend(Index::record(&a, 8, 0b0001));
        file.extend(Index::record(&a, 0x0123_4567_89ab_cdef, 0));
        let mut bad = Index::record(&b, 9, 0);
        bad[3] ^= 1;
        file.extend(bad);
        // a torn end
        file.extend(&Index::record(&b, 10, 0)[..7]);
        let index = Index::decode(&file);
        assert_eq!(
            index.get(&a),
            Some(&Known {
                stock: vec![0x0123_4567_89ab_cdef, 8],
                named: 0b1001
            })
        );
        assert_eq!(index.get(&b).unwrap().stock, [7]);
        assert!(Index::decode(b"not an index").0.is_empty());
    }

    #[test]
    fn a_program_keeps_a_bounded_list_of_containers() {
        let mut index = Index::default();
        let p = [3u8; 16];
        for n in 0..40 {
            index.insert(p, n, 0);
        }
        assert_eq!(index.get(&p).unwrap().stock.len(), MAX_STOCK);
        // a new name is still news once the list is full
        assert!(index.insert(p, 99, 0b10));
        assert!(!index.insert(p, 99, 0b10));
    }

    #[test]
    fn names_are_found_in_the_prefix_only() {
        let mut c = vec![0u8; 100];
        c.extend(b"ps_sky_paraboloid_reflection");
        c.extend(b"..CS_ScreenProbes_ActivateRays..");
        assert_eq!(name_bits(&c), 0b1010);
        let mut far = vec![0u8; PREFIX];
        far.extend(b"CS_RaytracingResolve");
        assert_eq!(name_bits(&far), 0);
        assert_eq!(stock_number("0123456789abcdef"), Some(0x0123_4567_89ab_cdef));
        assert_eq!(stock_number("not hex"), None);
    }

    /// The decoration bake's programs are known by the start of their
    /// names, which begin with "PS_".
    #[test]
    fn bake_names_are_found_by_their_start() {
        let mut c = b"..\0PS_DecorationBlend_0011_ff00f5de_Wrapped\0..".to_vec();
        assert_eq!(name_bits(&c), 0b01_0000);
        c.extend(b"PS_BakeDecorations_0100_583f45fe_Wrapped");
        assert_eq!(name_bits(&c), 0b11_0000);
        assert_eq!(name_bits(b"PS_PedSkin_0001 PS_Decoration"), 0);
    }

    #[test]
    fn saved_records_load_in_a_later_run() {
        let dir = tempfile::tempdir().unwrap();
        let mut file = HEADER.to_vec();
        file.extend(Index::record(&[9; 16], 0x11, 0b100));
        std::fs::write(dir.path().join(FILE), &file).unwrap();
        load(dir.path());
        assert_eq!(stock_hashes(&[9; 16]), ["0000000000000011"]);
        assert!(program_named(&[9; 16], b"CS_ScreenProbes_TemporalResolve"));
        assert!(!program_named(&[9; 16], b"ps_sky_paraboloid_reflection"));
        assert!(!program_named(&[9; 16], b"a name the index does not keep"));
    }
}
