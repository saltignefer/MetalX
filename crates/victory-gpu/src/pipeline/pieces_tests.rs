//! Tests of pipelines made from pieces: descriptions in this test's own
//! memory stand for title memory ([`read_title`]).

use super::*;
use crate::backend::metal_map::{MtlCompareFunction, MtlStencilOperation};
use crate::backend::metal_render_map::{self as map, MtlVertexFormat};
use crate::object::{S_OK, slot};

/// `s_endpgm`.
const END: u32 = 0xBF81_0000;

fn put(to: &mut [u8], at: usize, v: u32) {
    to[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

fn pair(bytes: &[u8]) -> Pair {
    Pair {
        address: bytes.as_ptr() as u64,
        len: bytes.len() as u64,
    }
}

/// The run's switches with `only` and refusal at creation.
fn switches(only: Option<&str>) -> Switches {
    Switches {
        only: only.map(str::to_owned),
        refuse: true,
    }
}

/// A metadata piece whose only record is the last one: `tag` and `records`
/// say the stage's kind, `dwords` the code it counts, `digest` the hash.
fn metadata(tag: u32, records: usize, dwords: u32, digest: [u8; 16]) -> Vec<u8> {
    let mut m = vec![0u8; records + 32];
    put(&mut m, 0, tag);
    put(&mut m, 8, dwords);
    m[records] = 0x43;
    m[records + 4..records + 20].copy_from_slice(&digest);
    m
}

/// A compute packet: an `x`x8x1 group, 6 user SGPRs.
fn compute_packet(x: u8) -> [u8; 0x1c] {
    let mut p = [0u8; 0x1c];
    p[0x0c..0x12].copy_from_slice(&[x, 0, 8, 0, 1, 0]);
    put(&mut p, 0x18, 6 << 1);
    p
}

/// A root signature of ours, as the title would have one.
fn root() -> This {
    let blob = [1u8, 2, 3, 4];
    let iid = crate::object::guid(0xc54a6b66, 0x72df, 0x4ee8, [0x8b, 0xe5, 0xa9, 0x46, 0xa1, 0x42, 0x92, 0x14]);
    let mut out = std::ptr::null();
    assert_eq!(crate::root::create(std::ptr::null(), 0, blob.as_ptr(), blob.len(), &iid, &mut out), S_OK);
    out
}

fn release(p: This) -> u32 {
    slot::<extern "system" fn(This) -> u32>(p, 0x10)(p)
}

/// A graphics packet without a pixel stage: registers as the calls seen had
/// them, with nothing enabled.
fn graphics_packet() -> Vec<u8> {
    let mut p = vec![0u8; 0x17c];
    p[0x28..0x2c].copy_from_slice(&[0x1c, 0x01, 0x44, 0x00]);
    // 2 VGPR granules and 9 user SGPRs for the vertex stage, no parameter
    // exports, one position.
    put(&mut p, 0x38, 1);
    put(&mut p, 0x3c, 9 << 1);
    put(&mut p, 0x84, 0x80);
    put(&mut p, 0x90, 4);
    put(&mut p, 0x7c, 0x00cc_0000);
    put(&mut p, 0x9c, 0x0008_0000);
    put(&mut p, 0xa0, 0x0020_1a42);
    // Depth test and write, less-or-equal; stencil off.
    put(&mut p, 0xb8, 0x36);
    put(&mut p, 0xc0, 0x0100_ff00);
    put(&mut p, 0xc4, 0x0100_ff00);
    put(&mut p, 0xcc, u32::MAX);
    for n in 0..8 {
        put(&mut p, 0xd0 + 4 * n, 1 << 31);
    }
    p
}

/// A state piece: no target, a 32-bit float depth buffer, triangles, one
/// element of three floats.
fn state_piece() -> Vec<u8> {
    let mut s = vec![0u8; 0x4c];
    (s[0x24], s[0x26]) = (40, 3);
    put(&mut s, 0x1c, u32::MAX);
    put(&mut s, 0x28, 1);
    s.extend(1u32.to_le_bytes());
    s.extend(9u32.to_le_bytes());
    s.extend(b"POSITION\0");
    for v in [0u32, 6, 0, 0, 0, 0] {
        s.extend(v.to_le_bytes());
    }
    let block = (s.len() - 0x4c) as u32;
    put(&mut s, 0x38, block);
    s.resize(s.len().next_multiple_of(4), 0);
    s
}

/// A graphics stage's code: `words`, then the 40 bytes its metadata does
/// not count.
fn graphics_code(words: &[u32]) -> Vec<u8> {
    let mut c: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    c.resize(c.len() + 40, 0);
    c
}

/// A vertex program that fetches POSITION itself (the table of vertex
/// buffers in s0 and s1, the base vertex in s2) and exports it, with
/// `extra` (a `v_mov_b32` of a constant into v6, so that programs differ)
/// before the end.
fn fetching_vertex(extra: u32) -> Vec<u8> {
    graphics_code(&[
        0x3D << 26 | 0x02 << 18 | 4 << 6,
        125 << 25,   // s_load_dwordx4 s[4:7], s[0:1], 0
        0x4A02_0002, // v_add_nc_u32 v1, s2, v0
        0x38 << 26 | 0x0F << 18 | 1 << 13,
        0x80 << 24 | 1 << 16 | 2 << 8 | 1, // buffer_load_dwordx3 v[2:4], v1, s[4:7], 0 idxen
        0x7E0A_02F2,                       // v_mov_b32 v5, 1.0
        0x7E0C_0280 | extra,               // v_mov_b32 v6, <extra>
        0xF800_08CF,
        0x0504_0302, // exp pos0 v2, v3, v4, v5 done
        END,
    ])
}

/// A vertex program the translator refuses: an instruction word that is
/// no GFX10 instruction.
fn untranslatable_vertex() -> Vec<u8> {
    graphics_code(&[0xFFFF_FFFF, END])
}

/// The graphics description of a vertex stage only.
struct Described {
    packet: Vec<u8>,
    state: Vec<u8>,
    code: Vec<u8>,
    meta: Vec<u8>,
}

impl Described {
    fn new(code: Vec<u8>, digest: [u8; 16]) -> Described {
        let dwords = ((code.len() - 40) / 4) as u32;
        Described {
            packet: graphics_packet(),
            state: state_piece(),
            meta: metadata(2, 0x10, dwords, digest),
            code,
        }
    }

    fn desc(&self) -> GraphicsDesc {
        GraphicsDesc {
            root: root() as u64,
            packet: pair(&self.packet),
            state: pair(&self.state),
            vertex_code: pair(&self.code),
            vertex_metadata: pair(&self.meta),
            ..Default::default()
        }
    }
}

#[test]
fn only_graphics_is_made_from_pieces_unless_asked() {
    let kinds = |only| [Kind::Graphics, Kind::Compute].map(|k| switches(only).allows(k));
    assert_eq!(kinds(None), [true, false]);
    assert_eq!(kinds(Some("graphics")), [true, false]);
    assert_eq!(kinds(Some("")), [true, false]);
    assert_eq!(kinds(Some("something else")), [true, false]);
    assert_eq!(kinds(Some("compute")), [false, true]);
    assert_eq!(kinds(Some("all")), [true, true]);
    assert_eq!(kinds(Some(" both ")), [true, true]);
}

#[test]
fn compute_from_pieces_is_left_to_the_title_by_default() {
    let packet = compute_packet(8);
    let piece = [0u8; 0x14];
    let code = [0x00, 0x00, 0x81, 0xbf, 0, 0, 0, 0];
    let meta = metadata(0x403, 0x18, 2, [0x51; 16]);
    let d = ComputeDesc {
        root: root() as u64,
        packet: pair(&packet),
        pipeline: pair(&piece),
        code: pair(&code),
        metadata: pair(&meta),
    };
    let iid = super::super::PIPELINE_IIDS[0];
    let mut out = std::ptr::null();
    assert_eq!(compute(&switches(None), (&raw const d).cast(), &iid, &mut out), Err(KIND_LEFT));
    assert!(out.is_null());
    // Without the switch the method still answers as a cache miss.
    let mut miss = root();
    assert_eq!(super::super::deserialize_compute_x(std::ptr::null(), (&raw const d).cast(), &iid, &mut miss), crate::object::E_NOTIMPL);
    assert!(miss.is_null());
}

#[test]
fn a_compute_pipeline_from_pieces_is_a_pipeline() {
    let packet = compute_packet(8);
    let piece = [0u8; 0x14];
    // `s_endpgm`, then a dword the program never reaches.
    let code = [0x00, 0x00, 0x81, 0xbf, 0, 0, 0, 0];
    let meta = metadata(0x403, 0x18, 2, [0x52; 16]);
    let mut d = ComputeDesc {
        root: root() as u64,
        packet: pair(&packet),
        pipeline: pair(&piece),
        code: pair(&code),
        metadata: pair(&meta),
    };
    let on = switches(Some("compute"));
    let iid = super::super::PIPELINE_IIDS[0];
    let mut out = std::ptr::null();
    assert_eq!(compute(&on, (&raw const d).cast(), &iid, &mut out), Ok(S_OK));
    let p = super::super::pipeline(out);
    assert_eq!(p.shaders.len(), 1);
    assert_eq!(p.shaders[0].stage, "compute");
    // The container holds the pieces as they were read, and is found as
    // the program it is; it was translated when the pipeline was made.
    assert!(p.shaders[0].translated.get().is_some_and(Option::is_some));
    let c = victory_shader::Container::parse(p.shaders[0].container()).unwrap();
    let programs = victory_shader::native_programs(c.native_part().unwrap().data).unwrap();
    assert_eq!(programs[0].code, code);
    assert_eq!(programs[0].stage, victory_shader::HwStage::Cs);
    // The same pieces again share the shader.
    let mut again = std::ptr::null();
    assert_eq!(compute(&on, (&raw const d).cast(), &iid, &mut again), Ok(S_OK));
    assert!(Arc::ptr_eq(&p.shaders[0], &super::super::pipeline(again).shaders[0]));
    for p in [out, again] {
        assert_eq!(release(p), 0);
    }

    // What is not a description of this kind makes nothing.
    let mut none = std::ptr::null();
    let mut refused = |d: &ComputeDesc| compute(&on, (&raw const *d).cast(), &iid, &mut none).is_err();
    d.root = packet.as_ptr() as u64;
    assert!(refused(&d), "a first word that is no root signature");
    d.root = 8;
    assert!(refused(&d), "a first word that is no address");
    d.root = root() as u64;
    d.packet.len = 0x20;
    assert!(refused(&d), "a packet of another length");
    d.packet = pair(&packet);
    d.code.len = 6;
    assert!(refused(&d), "code that is not whole dwords");
    d.code.len = u64::MAX;
    assert!(refused(&d), "an absurd code length");
    d.code = pair(&code);
    d.code.address = 0x10;
    assert!(refused(&d), "code at no address");
    d.code = pair(&code);
    d.metadata.len = 0x39;
    assert!(refused(&d), "metadata that is not whole records");
    d.metadata = pair(&meta[..0x18]);
    assert!(refused(&d), "metadata without a record");
    let wrong = metadata(0x403, 0x18, 3, [0x52; 16]);
    d.metadata = pair(&wrong);
    assert!(refused(&d), "metadata that counts another code size");
    assert!(none.is_null());
    assert!(compute(&on, std::ptr::null(), &iid, &mut none).is_err());
    assert!(compute(&on, 0x10 as *const u8, &iid, &mut none).is_err());
}

/// `VICTORY_SHADER_F16_NEAREST_NATIVE` reads the entry FLOAT_MODE as
/// `VICTORY_SHADER_F16_PACKED` does: with packed off and the native conversion on,
/// [`filled`] records the packet's mode, which the translation then takes
/// (victory-shader `f16_nearest_native_takes_the_mode_a_pieces_container_records`).
#[test]
fn the_entry_float_mode_is_recorded_for_f16_nearest_native_without_f16_packed() {
    let mut packet = compute_packet(8);
    // COMPUTE_PGM_RSRC1 with FLOAT_MODE 0xC0: to nearest even, f16 denormals kept.
    put(&mut packet, 0x14, 1 | 0xC0 << 12);
    let recorded = |f16_packed: bool, f16_nearest_native: bool| {
        let draft = pieces::compute(&packet, 4, 0x18 + 32).unwrap();
        let bytes = with_entry_mode(draft, records_entry_mode(f16_packed, f16_nearest_native)).bytes;
        pieces::entry_float_mode(&victory_shader::Container::parse(&bytes).unwrap())
    };
    assert_eq!(recorded(false, false), None, "both off: the container as before");
    assert_eq!(recorded(true, false), Some(0xC0));
    assert_eq!(recorded(false, true), Some(0xC0), "F16_PACKED off, F16_NEAREST_NATIVE on");
    assert_eq!(recorded(true, true), Some(0xC0));
}

#[test]
fn a_graphics_pipeline_is_assembled_from_its_stages() {
    let d = Described::new(fetching_vertex(0), [0x61; 16]);
    let desc = d.desc();
    let (stages, state) = graphics_parts(&desc).unwrap();
    assert_eq!(stages.iter().map(|s| s.0).collect::<Vec<_>>(), ["vertex"]);
    let iid = super::super::PIPELINE_IIDS[0];
    let mut out = std::ptr::null();
    assert_eq!(graphics(&switches(None), (&raw const desc).cast(), &iid, &mut out), Ok(S_OK));
    let p = super::super::pipeline(out);
    assert_eq!(p.shaders.iter().map(|s| s.stage).collect::<Vec<_>>(), ["vertex"]);
    // the stage is the container the parts made, translated at creation
    assert_eq!(p.shaders[0].container(), &stages[0].1[..]);
    let t = p.shaders[0].translated.get().and_then(Option::as_ref).expect("translated at creation");
    assert_eq!(t.host.stage, victory_shader::HwStage::Vs);
    // The state: depth test and write less-or-equal into a D32 buffer, back
    // faces culled, counter-clockwise front faces, no colour written.
    assert_eq!((state.primitive_topology_type, state.num_render_targets, state.dsv_format), (3, 0, 40));
    let ds = &state.depth_stencil;
    assert!(ds.depth_enable && ds.depth_write_mask && !ds.stencil_enable);
    assert_eq!(ds.depth_func, 4);
    assert_eq!(state.rasterizer.cull_mode, d3d::CULL_BACK);
    assert!(state.rasterizer.front_counter_clockwise && state.rasterizer.depth_clip_enable);
    assert!(state.blend.render_targets.iter().all(|t| t.render_target_write_mask == 0 && !t.blend_enable));
    assert_eq!(state.elements.len(), 1);
    assert_eq!(
        (state.elements[0].semantic_name.as_str(), state.elements[0].format, state.elements[0].aligned_byte_offset),
        ("POSITION", 6, 0)
    );
    assert_eq!(release(out), 0);

    // A third stage, a pixel stage the packet has none for, and registers
    // outside what is mapped make nothing.
    let mut none = std::ptr::null();
    let mut refused = |d: &GraphicsDesc| graphics(&switches(None), (&raw const *d).cast(), &iid, &mut none).is_err();
    let mut e = d.desc();
    e.rest[0] = 1;
    assert!(refused(&e), "a word after the two stages");
    e.rest[0] = 0;
    e.pixel_code = pair(&d.code);
    e.pixel_metadata = pair(&d.meta);
    assert!(refused(&e), "a pixel stage without its registers");
    (e.pixel_code, e.pixel_metadata) = Default::default();
    e.vertex_code = Pair::default();
    assert!(refused(&e), "no vertex stage");
    e.vertex_code = pair(&d.code);
    for (at, value) in [(0xa0, 0x0020_1a48), (0xb8, 0x3e), (0x9c, 0x0408_0000), (0x7c, 0x00aa_0010)] {
        let mut other = d.packet.clone();
        put(&mut other, at, value);
        e.packet = pair(&other);
        assert!(refused(&e), "register at {at:#x}");
    }
    assert!(none.is_null());
}

/// A shader's default translation and its variants share one parse of the
/// container ([`super::super::frontend`]), with the facts a fresh parse gives,
/// and the emitter takes its program: the native code (`native_programs`) is
/// parsed once per container, whether the DXIL comes from a shader or from
/// the free translation, or offline warm-up's translation of a shader it
/// admits.
#[test]
fn a_shaders_translations_share_one_frontend() {
    use crate::shader_cache::PixelVariant;
    use victory_shader::native::native_parses;
    let d = Described::new(fetching_vertex(0x2a), [0x7a; 16]);
    let (stages, _) = graphics_parts(&d.desc()).unwrap();
    let shader = super::super::shader("vertex", &stages[0].1);
    let before = (super::super::frontend::parses(), native_parses());
    let t = shader.translated_pixel(PixelVariant::default()).expect("translates");
    let frontend = shader.frontend().as_ref().expect("parses");
    // Another variant (whether or not a vertex program takes it) reads the
    // same frontend.
    let _ = shader.translated_pixel(PixelVariant { quad_mask: true, ..Default::default() });
    assert!(std::ptr::eq(frontend, shader.frontend().as_ref().unwrap()));
    assert_eq!((super::super::frontend::parses() - before.0, native_parses() - before.1), (1, 1));

    let fresh = super::super::frontend::Frontend::parse(shader.container()).unwrap();
    assert_eq!(fresh.program(shader.container()), frontend.program(shader.container()));
    assert_eq!(fresh.hash, frontend.hash);
    assert_eq!(fresh.facts, frontend.facts);
    assert_eq!((t.stores, t.image_stores), (fresh.facts.stores, fresh.facts.image_stores));
    assert_eq!(t.used, fresh.program(shader.container()).unwrap().used);
    assert_eq!(t.host.stage, victory_shader::HwStage::Vs);
    // The free `translate` (offline warm-up's `translate_from` with an empty
    // cell) parses the native code once on its own and agrees with the
    // emitter's own parse.
    let before = native_parses();
    let alone = super::super::translate(shader.container(), PixelVariant::default()).unwrap();
    assert_eq!(alone.host.dxil, t.host.dxil);
    assert_eq!(native_parses() - before, 1);
    let emitted = victory_shader::emit::translate(shader.container()).unwrap();
    assert_eq!(emitted.dxil, t.host.dxil);
    // Offline warm-up parses the program for the stage and hash; the
    // translation of a shader it admits reads that parse.
    let before = native_parses();
    let program = super::super::frontend::Program::parse(shader.container()).unwrap();
    assert_eq!((program.program.stage, program.hash), (victory_shader::HwStage::Vs, fresh.hash));
    assert_eq!(native_parses() - before, 1);
    let (decoded, warmed) = super::super::translate_parsed(
        shader.container(), program, std::time::Duration::ZERO, PixelVariant::default(),
    );
    let warmed = warmed.unwrap();
    assert_eq!(decoded.facts, fresh.facts);
    assert_eq!(warmed.host.dxil, t.host.dxil);
    let host = super::super::warm_host(shader.container(), &decoded, warmed).unwrap();
    assert_eq!(host.dxil, t.host.dxil);
    assert_eq!(native_parses() - before, 1);
}

/// `VICTORY_METAL_FAST_SHADER_HIT=1`: a frontend whose facts come from their
/// disk entry, and a heap access from its, are bit for bit the cold parse's
/// and analysis's, and the hit parses no native code until the program is
/// asked for.
#[test]
fn cached_frontend_facts_and_heap_access_match_a_cold_parse() {
    use super::super::frontend::{Facts, Frontend};
    use crate::backend::metal_heap_access as heap;
    use victory_shader::native::native_parses;
    let dir = tempfile::tempdir().unwrap();
    for program in [fetching_vertex(0x2a), fetching_vertex(0x15)] {
        let d = Described::new(program, [0x7a; 16]);
        let (stages, _) = graphics_parts(&d.desc()).unwrap();
        let container = stages[0].1.as_slice();
        let cold = Frontend::parse(container).unwrap();
        let cold_program = cold.program(container).unwrap();
        assert_eq!(cold.facts, Facts::of(cold_program));

        // The first ask parses and writes the entry; its program is the cold one.
        let before = native_parses();
        let made = Frontend::cached(container, Some(dir.path())).unwrap();
        assert_eq!(native_parses() - before, 1);
        assert_eq!((made.hash, &made.facts), (cold.hash, &cold.facts));
        assert_eq!(made.program(container).unwrap(), cold_program);
        assert_eq!(native_parses() - before, 1, "the parse is kept");

        // A hit: the same facts with nothing parsed, the program on demand.
        let before = native_parses();
        let hit = Frontend::cached(container, Some(dir.path())).unwrap();
        assert_eq!(native_parses() - before, 0, "a hit parses nothing");
        assert_eq!((hit.hash, &hit.facts), (cold.hash, &cold.facts));
        assert_eq!(hit.hash, blake3::hash(container));
        assert_eq!(hit.program(container).unwrap(), cold_program);
        assert_eq!(native_parses() - before, 1);

        // Heap access: the analysis's, then the entry's without analyzing.
        let analyzed = heap::analyze(cold_program, container).and_then(|a| a.heap_access());
        let stored = heap::cached(Some(dir.path()), container, || heap::of_program(cold_program, container));
        assert_eq!(stored, analyzed);
        let replayed = heap::cached(Some(dir.path()), container, || panic!("analyzed a disk hit"));
        assert_eq!(replayed, analyzed);
    }
    let entries = |prefix: &str| {
        std::fs::read_dir(dir.path())
            .unwrap()
            .filter(|e| e.as_ref().unwrap().file_name().to_string_lossy().starts_with(prefix))
            .count()
    };
    assert_eq!((entries("frontend-facts-"), entries("heap-access-")), (2, 2));
}

/// Offline warm-up (`translate_parsed` under `VICTORY_METAL_FAST_SHADER_HIT=1`)
/// keeps the facts entry a run then hits without parsing.
#[test]
fn offline_warm_keeps_the_facts_entry_a_run_hits() {
    use super::super::frontend::{Frontend, Program};
    use victory_shader::native::native_parses;
    let dir = tempfile::tempdir().unwrap();
    let d = Described::new(fetching_vertex(0x2a), [0x7b; 16]);
    let (stages, _) = graphics_parts(&d.desc()).unwrap();
    let container = stages[0].1.as_slice();
    let warmed = Frontend::kept(container, Some(dir.path()), Program::parse(container).unwrap());
    assert_eq!(warmed.facts, Frontend::parse(container).unwrap().facts);
    let before = native_parses();
    let hit = Frontend::cached(container, Some(dir.path())).unwrap();
    assert_eq!(native_parses() - before, 0, "the warm-up's entry is a hit");
    assert_eq!((hit.hash, &hit.facts), (warmed.hash, &warmed.facts));
}

/// A pixel shader's rectangle variant emits from the frontend's program too:
/// the frontend's parse is the only native parse.
#[test]
fn a_rectangle_variant_shares_the_shaders_native_parse() {
    use crate::shader_cache::PixelVariant;
    use victory_shader::native::native_parses;
    let container = super::super::tests::pixel_container(true);
    let shader = super::super::shader("pixel", &container);
    let before = (super::super::frontend::parses(), native_parses());
    let rectangle = PixelVariant { integer_targets: 2, rectangle: true, quad_mask: false };
    let linked = shader.translated_pixel(rectangle).expect("rectangle linkage");
    assert_eq!((super::super::frontend::parses() - before.0, native_parses() - before.1), (1, 1));
    let alone = victory_shader::emit::translate_rectangle_pixel_with_integer_targets(&container, 2).unwrap();
    assert_eq!(linked.host.dxil, alone.dxil);
}

/// A stage that does not translate refuses its pipeline when it is made, so
/// the title falls back to the pipeline it makes from its stream; the next
/// description with that stage is refused by the list without translating.
#[test]
fn a_stage_that_does_not_translate_refuses_its_pipeline_at_creation() {
    let d = Described::new(untranslatable_vertex(), [0x62; 16]);
    let desc = d.desc();
    let iid = super::super::PIPELINE_IIDS[0];
    let mut out = std::ptr::null();
    assert_eq!(graphics(&switches(None), (&raw const desc).cast(), &iid, &mut out), Err("a stage that does not translate"));
    assert!(out.is_null());
    // with refusal turned off the pipeline is handed out, and draws nothing
    let off = Switches {
        refuse: false,
        ..switches(None)
    };
    assert_eq!(graphics(&off, (&raw const desc).cast(), &iid, &mut out), Ok(S_OK));
    assert!(!out.is_null());
    assert!(super::super::pipeline(out).shaders[0].translation().is_none());
    assert_eq!(release(out), 0);
}

/// A stage on the list of earlier runs is refused before anything is
/// translated, and made again once it is off the list.
#[test]
fn a_stage_that_did_not_translate_before_is_refused() {
    let d = Described::new(fetching_vertex(0x81), [0x63; 16]);
    let desc = d.desc();
    let (stages, _) = graphics_parts(&desc).unwrap();
    let key = crate::shader_cache::untranslated_key(&stages[0].1);
    untranslated().write().unwrap().insert(key);
    let iid = super::super::PIPELINE_IIDS[0];
    let mut out = std::ptr::null();
    assert_eq!(
        graphics(&switches(None), (&raw const desc).cast(), &iid, &mut out),
        Err("a stage that did not translate in an earlier run of this translator")
    );
    assert!(out.is_null());
    untranslated().write().unwrap().remove(&key);
    assert_eq!(graphics(&switches(None), (&raw const desc).cast(), &iid, &mut out), Ok(S_OK));
    assert_eq!(release(out), 0);
}

#[test]
fn the_list_of_untranslated_stages_reads_back() {
    use std::io::Write;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("nested").join(UNTRANSLATED);
    assert!(load_untranslated(&path).is_empty());
    let (a, b) = ([1u8; 32], [2u8; 32]);
    append_untranslated(&path, &a);
    append_untranslated(&path, &b);
    append_untranslated(&path, &a);
    // a write that stopped half way
    std::fs::OpenOptions::new().append(true).open(&path).unwrap().write_all(&[9u8; 7]).unwrap();
    assert_eq!(load_untranslated(&path), [a, b].into_iter().collect());
}

/// The key of a container that did not translate names the translator: the
/// same container under another translator is another key.
#[test]
fn untranslated_keys_are_per_container() {
    let one = crate::shader_cache::untranslated_key(b"one container");
    assert_eq!(one, crate::shader_cache::untranslated_key(b"one container"));
    assert_ne!(one, crate::shader_cache::untranslated_key(b"another container"));
    assert_ne!(&one[..], blake3::hash(b"one container").as_bytes());
}

/// A container laid out as the title's: header, part offsets, then each
/// part as its tag, its size and its data.
fn container(parts: &[([u8; 4], &[u8])]) -> Vec<u8> {
    let table = 0x20 + 4 * parts.len();
    let total = table + parts.iter().map(|p| 8 + p.1.len()).sum::<usize>();
    let mut out = b"DXBC".to_vec();
    out.extend([0u8; 16]);
    out.extend(1u32.to_le_bytes());
    out.extend((total as u32).to_le_bytes());
    out.extend((parts.len() as u32).to_le_bytes());
    let mut at = table;
    for p in parts {
        out.extend((at as u32).to_le_bytes());
        at += 8 + p.1.len();
    }
    for (tag, data) in parts {
        out.extend(tag);
        out.extend((data.len() as u32).to_le_bytes());
        out.extend(*data);
    }
    out
}

/// A shader from pieces keeps the program's key, and is taken for the
/// title's container of the same program by the lists of stock hashes;
/// its own hash stays the container's, which the same pieces give again,
/// so the Metal manifest and `used-graphics-recipes.v1` key on it across
/// runs.
#[test]
fn a_shader_from_pieces_carries_the_identity_of_its_program() {
    let digest = [0x64; 16];
    let d = Described::new(fetching_vertex(0x82), digest);
    let (stages, _) = graphics_parts(&d.desc()).unwrap();
    let made = super::super::shader_keyed("vertex", Cow::Owned(stages[0].1.clone()), true);
    assert_eq!(made.program, Some(digest));
    // the same pieces give the same container, hash and shader
    let (again, _) = graphics_parts(&d.desc()).unwrap();
    let same = super::super::shader_keyed("vertex", Cow::Owned(again[0].1.clone()), true);
    assert!(Arc::ptr_eq(&made, &same));
    // the hash is the container's and reads as the recipe file's number
    assert_eq!(made.hash, blake3::hash(made.container()).to_hex()[..16]);
    assert!(u64::from_str_radix(&made.hash, 16).is_ok());
    assert_eq!(format!("{made:?}"), format!("vertex {}", made.hash));

    // The title's own container of the program: a HASH part (flags, then
    // the digest) and a name the layer looks for.
    let mut hash_part = vec![0u8; 4];
    hash_part.extend(digest);
    let stock_bytes = container(&[(*b"HASH", &hash_part), (*b"SFI0", b"..ps_sky_paraboloid_reflection..")]);
    let stock = super::super::shader_keyed("pixel", Cow::Owned(stock_bytes), true);
    assert_eq!(stock.program, None);
    assert_ne!(stock.hash, made.hash);
    assert!(made.is(&stock.hash), "a pipeline from pieces matches the stock hash of its program");
    assert!(made.is(&made.hash));
    assert!(!made.is("0000000000000000"));
    assert!(made.has_name(b"ps_sky_paraboloid_reflection"));
    // a title container never stands for one from pieces: plain equality
    assert!(!stock.is(&made.hash));
    assert!(stock.is(&stock.hash));

    // a program nothing is known of matches nothing but its own hash
    let lone_desc = Described::new(fetching_vertex(0x83), [0x65; 16]);
    let (lone, _) = graphics_parts(&lone_desc.desc()).unwrap();
    let lone = super::super::shader_keyed("vertex", Cow::Owned(lone[0].1.clone()), true);
    assert_eq!(lone.program, Some([0x65; 16]));
    assert!(lone.is(&lone.hash));
    assert!(!lone.is(&stock.hash) && !lone.has_name(b"ps_sky_paraboloid_reflection"));
}

/// The state of a packet with blend and stencil set, as the Metal backend
/// maps it: what a pipeline from pieces draws with there.
#[test]
fn registers_become_blend_and_stencil_state_on_metal() {
    let mut packet = graphics_packet();
    // Colour on, target 1 without its alpha; source alpha over, with its
    // own alpha factors (one, inverse source alpha).
    put(&mut packet, 0x7c, 0x00cc_0010);
    put(&mut packet, 0xcc, 0xffff_ff7f);
    let over = 1 << 30 | 1 << 29 | 5 << 24 | 1 << 16 | 5 << 8 | 4;
    for n in 0..8 {
        put(&mut packet, 0xd0 + 4 * n, over);
    }
    // Stencil on with its own back face: front replaces where it passes,
    // back inverts where depth fails; functions equal and not-equal; masks
    // 0xf0 and 0x0f.
    put(&mut packet, 0xb8, 1 | 0x80 | 2 << 8 | 5 << 20 | 7 << 4);
    put(&mut packet, 0xbc, 3 << 4 | 7 << 20);
    for at in [0xc0, 0xc4] {
        put(&mut packet, at, 1 << 24 | 0x0f << 16 | 0xf0 << 8);
    }
    let g = Graphics::parse(&packet, &state_piece(), false).unwrap();
    let s = state_of(&g).unwrap();
    let t = &s.blend.render_targets[0];
    assert!(t.blend_enable);
    assert_eq!((t.src_blend, t.dest_blend, t.blend_op), (d3d::BLEND_SRC_ALPHA, d3d::BLEND_INV_SRC_ALPHA, d3d::BLEND_OP_ADD));
    assert_eq!((t.src_blend_alpha, t.dest_blend_alpha), (d3d::BLEND_ONE, d3d::BLEND_INV_SRC_ALPHA));
    assert_eq!((t.render_target_write_mask, s.blend.render_targets[1].render_target_write_mask), (0xf, 0x7));
    assert!(s.blend.independent_blend_enable);
    let ds = &s.depth_stencil;
    assert!(ds.stencil_enable && !ds.depth_enable);
    assert_eq!((ds.stencil_read_mask, ds.stencil_write_mask), (0xf0, 0x0f));
    assert_eq!((ds.front.pass_op, ds.front.func), (d3d::STENCIL_REPLACE, 3));
    assert_eq!((ds.back.depth_fail_op, ds.back.func), (d3d::STENCIL_INVERT, 6));
    assert_eq!(ds.depth_func, d3d::COMPARISON_ALWAYS);

    // Through the Metal mapping: the attribute, the depth attachment, the
    // stencil faces, the blend of the first colour attachment.
    let mapped = map::map_pipeline_state(&s);
    let attr = &mapped.vertex.attributes[0];
    assert_eq!((attr.format, attr.offset, attr.buffer_index), (Some(MtlVertexFormat::Float3), 0, 0));
    let (front, back) = (&mapped.depth_stencil.front, &mapped.depth_stencil.back);
    assert_eq!(front.depth_pass, MtlStencilOperation::Replace);
    assert_eq!(back.depth_fail, MtlStencilOperation::Invert);
    assert_eq!((front.compare, back.compare), (MtlCompareFunction::Equal, MtlCompareFunction::NotEqual));
    assert_eq!((front.read_mask, front.write_mask), (0xf0, 0x0f));
    assert_eq!(mapped.color[0].map(|c| c.blending_enabled), None, "no colour target in the state piece");

    // A factor outside the table (BOTH_SRC_ALPHA), and masks that differ by face.
    let mut odd = packet.clone();
    put(&mut odd, 0xd0, over & !0x1f | 11);
    assert!(state_of(&Graphics::parse(&odd, &state_piece(), false).unwrap()).is_err());
    let mut faces = packet.clone();
    put(&mut faces, 0xc4, 1 << 24);
    assert!(state_of(&Graphics::parse(&faces, &state_piece(), false).unwrap()).is_err());
}

/// The state of a packet with `blend` in every target's blend register.
fn blended(blend: u32) -> m::PipelineStateInput {
    let mut packet = graphics_packet();
    put(&mut packet, 0x7c, 0x00cc_0010);
    for n in 0..8 {
        put(&mut packet, 0xd0 + 4 * n, blend);
    }
    state_of(&Graphics::parse(&packet, &state_piece(), false).unwrap()).unwrap()
}

#[test]
fn colour_factors_in_the_alpha_slots_become_alpha_factors() {
    // One table for both (bit 29 clear): the hardware reads colour factors
    // in the alpha slots as alpha ones; D3D12 and Metal refuse them there.
    for (src, dst, want) in [
        (2, 3, (d3d::BLEND_SRC_ALPHA, d3d::BLEND_INV_SRC_ALPHA)),
        (8, 9, (d3d::BLEND_DEST_ALPHA, d3d::BLEND_INV_DEST_ALPHA)),
        (4, 5, (d3d::BLEND_SRC_ALPHA, d3d::BLEND_INV_SRC_ALPHA)),
        (0, 1, (d3d::BLEND_ZERO, d3d::BLEND_ONE)),
    ] {
        let s = blended(1 << 30 | dst << 8 | src);
        let t = &s.blend.render_targets[0];
        assert_eq!((t.src_blend_alpha, t.dest_blend_alpha), want);
        assert_eq!(t.src_blend, src as i32 + 1);
        assert_eq!(t.dest_blend, dst as i32 + 1);
    }
    let s = blended(1 << 30 | 1 << 29 | 9 << 24 | 8 << 16 | 1 << 8 | 1);
    let t = &s.blend.render_targets[0];
    assert_eq!((t.src_blend_alpha, t.dest_blend_alpha), (d3d::BLEND_DEST_ALPHA, d3d::BLEND_INV_DEST_ALPHA));
}

#[test]
fn constant_factors_map_and_the_unsettled_ones_are_refused() {
    // constant colour and its inverse, in colour and (read as alpha) in alpha
    let s = blended(1 << 30 | 14 << 8 | 13);
    let t = &s.blend.render_targets[0];
    assert_eq!((t.src_blend, t.dest_blend), (d3d::BLEND_BLEND_FACTOR, d3d::BLEND_INV_BLEND_FACTOR));
    assert_eq!(
        (t.src_blend_alpha, t.dest_blend_alpha),
        (d3d::BLEND_BLEND_FACTOR, d3d::BLEND_INV_BLEND_FACTOR)
    );
    // Metal blends with the blend colour the title's OMSetBlendFactor sets.
    use crate::backend::metal_map::{MtlBlendFactor, map_blend_factor};
    assert_eq!(map_blend_factor(t.src_blend), Some(MtlBlendFactor::BlendColor));
    assert_eq!(map_blend_factor(t.dest_blend), Some(MtlBlendFactor::OneMinusBlendColor));
    // BOTH_SRC_ALPHA (11), BOTH_INV_SRC_ALPHA (12), CONSTANT_ALPHA (19, 20)
    for bad in [11, 12, 19, 20] {
        let mut packet = graphics_packet();
        put(&mut packet, 0x7c, 0x00cc_0010);
        put(&mut packet, 0xd0, 1 << 30 | bad);
        assert!(state_of(&Graphics::parse(&packet, &state_piece(), false).unwrap()).is_err(), "{bad}");
    }
    // dual-source needs the second colour export, which a packet without
    // a pixel stage does not have
    let mut packet = graphics_packet();
    put(&mut packet, 0x7c, 0x00cc_0010);
    put(&mut packet, 0xd0, 1 << 30 | 15 << 8 | 1);
    assert!(state_of(&Graphics::parse(&packet, &state_piece(), false).unwrap()).is_err());
}

#[test]
fn colour_control_with_the_dual_quad_bit_is_a_plain_copy() {
    let mut packet = graphics_packet();
    put(&mut packet, 0x7c, 0x00cc_0011);
    assert!(state_of(&Graphics::parse(&packet, &state_piece(), false).unwrap()).is_ok());
    for cc in [0x0066_0010, 0x00cc_0020] {
        put(&mut packet, 0x7c, cc);
        assert!(state_of(&Graphics::parse(&packet, &state_piece(), false).unwrap()).is_err(), "{cc:#x}");
    }
}

#[test]
fn depth_formats_are_depth_stencil_formats() {
    assert_eq!(depth_format_of(0), Some(d3d::UNKNOWN));
    for (given, want) in [
        (20, d3d::D32_FLOAT_S8X24_UINT),
        (19, d3d::D32_FLOAT_S8X24_UINT),
        (40, d3d::D32_FLOAT),
        (39, d3d::D32_FLOAT),
        (41, d3d::D32_FLOAT),
        (45, d3d::D24_UNORM_S8_UINT),
        (44, d3d::D24_UNORM_S8_UINT),
        (118, d3d::D24_UNORM_S8_UINT),
        (119, d3d::D24_UNORM_S8_UINT),
        (55, d3d::D16_UNORM),
        (53, d3d::D16_UNORM),
        (56, d3d::D16_UNORM),
    ] {
        assert_eq!(depth_format_of(given), Some(want), "{given}");
    }
    for given in [1, 2, 10, 28, 87, 255] {
        assert_eq!(depth_format_of(given), None, "{given}");
    }
}

#[test]
fn extra_stage_slots_are_refused_by_slot() {
    assert_eq!(other_stages(&[0; 20]), Ok(()));
    let mut reasons = Vec::new();
    for slot in 0..5 {
        let mut rest = [0u64; 20];
        rest[slot * 4 + 3] = 0x40;
        reasons.push(other_stages(&rest).unwrap_err());
    }
    reasons.sort_unstable();
    reasons.dedup();
    assert_eq!(reasons.len(), 5);
}

/// The D3D12 host's state for a pipeline from pieces gives the Metal
/// backend back the input it was made from.
#[cfg(windows)]
#[test]
fn the_host_state_gives_metal_the_same_input() {
    let mut packet = graphics_packet();
    put(&mut packet, 0x7c, 0x00cc_0010);
    put(&mut packet, 0xd0, 1 << 30 | 5 << 8 | 4);
    let s = state_of(&Graphics::parse(&packet, &state_piece(), false).unwrap()).unwrap();
    assert_eq!(super::super::host::GraphicsState::from_input(&s).metal_input(), s);
}

/// An element's semantic index (word 0 after its name) reaches the host's
/// input layout, where the Metal backend finds the attribute by name and
/// index (`TEXCOORD1`) and D3D12 by both fields.
#[test]
fn the_semantic_index_reaches_the_input_layout() {
    let mut piece = state_piece();
    // the count, the name's length and "POSITION\0", then word 0
    put(&mut piece, 0x4c + 4 + 4 + 9, 1);
    let s = state_of(&Graphics::parse(&graphics_packet(), &piece, false).unwrap()).unwrap();
    assert_eq!(
        (s.elements[0].semantic_name.as_str(), s.elements[0].semantic_index),
        ("POSITION", 1)
    );
    let s = state_of(&Graphics::parse(&graphics_packet(), &state_piece(), false).unwrap()).unwrap();
    assert_eq!(s.elements[0].semantic_index, 0);
}
