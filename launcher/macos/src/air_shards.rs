// The Direct MSL AIR archive shard names a run opens, by the exact grammar `victory-gpu`'s
// `metal.rs` `archive_stem` / `graphics_archive_prefix` and `metal_archive_files.rs`
// `archive_file_name` / `RenderArchiveFiles::scan` build them: a fixed stem, then each
// optional lever tag at most once and in the runtime's order (`-lean` last, W12-227), then
// `-air` and the shard.
// `compile_dmsl_air.py` `COMPUTE_AIR` / `GRAPHICS_AIR` hold the same grammar. Plain `std`, no
// inner attributes: `victory-gpu`'s `metal.rs` tests `include!` this file to check it against
// every stem the runtime makes.

/// `ARCHIVE_SHARDS` (8): the shard slots a run opens.
const AIR_SHARDS: u8 = 8;

/// Compute AIR (`ArchiveKind::DirectComputeAir` / `DirectComputeNarrowAir`):
/// `compute_archive_prefix(true, flags, rays)` (`-flags`, `-rtopt2`), `native_fcmp_prefix`
/// (`-nfcmp`), `narrow_prefix` (`-n64`), `lean_archive_prefix` (`-lean`, W12-227),
/// `fast_bounds_archive_prefix` (`-fb`, W12-242), `bounds_v2_archive_prefix` (`-fb2`, W12-250),
/// `bounds_v3_archive_prefix` (`-fb3`, W12-316), then optional `-trh`/`-tr` (W12-255), then
/// `POST_TEX_READ_TAGS`, then `-air`.
const COMPUTE_TAGS: [&str; 8] = ["flags", "rtopt2", "nfcmp", "n64", "lean", "fb", "fb2", "fb3"];

/// Render AIR (`ArchiveKind::RenderAir`): `archive_prefix(.., hints)` (`-hints`),
/// `native_fcmp_prefix` (`-nfcmp`), `discard_return_prefix` (`-dret`).
const RENDER_TAGS: [&str; 3] = ["hints", "nfcmp", "dret"];

/// Mesh AIR (`ArchiveKind::MeshAir`): as render, with `mesh_tg_cap_prefix` (`-mtcap`) after
/// `-hints`.
const MESH_TAGS: [&str; 4] = ["hints", "mtcap", "nfcmp", "dret"];

/// The pixel form tags after `-dps` (`metal_direct_msl_ps_forms.rs` `archive_suffix`), then
/// `lean_archive_prefix`'s `-lean` (W12-227), `fast_bounds_archive_prefix`'s `-fb` (W12-242),
/// `bounds_v2_archive_prefix`'s `-fb2` (W12-250), `bounds_v3_archive_prefix`'s `-fb3` (W12-316),
/// then optional `-trh`/`-tr` (W12-255), then `POST_TEX_READ_TAGS`, then `-air`.
const FORM_TAGS: [&str; 6] = ["pswf", "pscmp", "lean", "fb", "fb2", "fb3"];

/// Tags applied after `-trh`/`-tr` and strictly before `-air`.
const POST_TEX_READ_TAGS: [&str; 7] = ["bd", "rv3", "tbc", "agxun", "eslim", "agxfp", "agxvb"];
/// Fragment-only tags applied after `POST_TEX_READ_TAGS` and strictly before `-air`.
const GRAPHICS_POST_TAGS: [&str; 1] = ["psopt"];

/// `rest` after `-<tag>` for each tag of `tags` it starts with, in that order, each a whole
/// part of the name (followed by `-`, `.` or the end).
fn ordered_tags<'a>(mut rest: &'a str, tags: &[&str]) -> &'a str {
    for tag in tags {
        if let Some(after) = rest.strip_prefix('-').and_then(|after| after.strip_prefix(tag))
            && (after.is_empty() || after.starts_with(['-', '.']))
        {
            rest = after;
        }
    }
    rest
}

/// Strips at most one mutually exclusive tag from `choices` (e.g. `-trh` or `-tr`, W12-255).
fn optional_one_of<'a>(rest: &'a str, choices: &[&str]) -> &'a str {
    for tag in choices {
        if let Some(after) = rest.strip_prefix('-').and_then(|after| after.strip_prefix(tag))
            && (after.is_empty() || after.starts_with(['-', '.']))
        {
            return after;
        }
    }
    rest
}

/// Mutually exclusive `VICTORY_SHADER_DMSL_TEX_READ_OPT` tags (`-trh` for `hoist`, `-tr` for `hw`).
const TEX_READ_TAGS: [&str; 2] = ["trh", "tr"];

/// `compute-pso-dmsl-v2[-flags][-rtopt2][-nfcmp][-n64][-lean][-fb][-fb2][-fb3][-trh|-tr][-bd][-rv3][-tbc][-agxun][-eslim][-agxfp][-agxvb]-air-<0..7>.metallib`,
/// opened by that exact name (`archive_file_name(prefix, shard, true)`), never a generation.
pub(crate) fn compute_air_shard(name: &str) -> bool {
    name.strip_prefix("compute-pso-dmsl-v2")
        .map(|rest| ordered_tags(rest, &COMPUTE_TAGS))
        .map(|rest| optional_one_of(rest, &TEX_READ_TAGS))
        .map(|rest| ordered_tags(rest, &POST_TEX_READ_TAGS))
        .and_then(|rest| rest.strip_prefix("-air-"))
        .and_then(|rest| rest.strip_suffix(".metallib"))
        .is_some_and(|shard| matches!(shard.as_bytes(), [digit @ b'0'..=b'9'] if digit - b'0' < AIR_SHARDS))
}

/// `render-pso[-hints][-nfcmp][-dret]` or `mesh-pso[-hints][-mtcap][-nfcmp][-dret]`, then
/// `-dps[-pswf][-pscmp][-lean][-fb][-fb2][-fb3][-trh|-tr][-bd][-rv3][-tbc][-agxun][-eslim][-agxfp][-agxvb][-psopt]-air`, shard 0 without its index and 1..7 with it
/// (`archive_file_name(prefix, shard, false)`), a base file or a `.g<u64>` generation of it
/// (`generation_index`), all ignoring ASCII case as `RenderArchiveFiles::scan` does.
pub(crate) fn graphics_air_shard(name: &str) -> bool {
    let name = name.to_ascii_lowercase();
    let Some(rest) = name
        .strip_prefix("render-pso")
        .map(|rest| ordered_tags(rest, &RENDER_TAGS))
        .or_else(|| name.strip_prefix("mesh-pso").map(|rest| ordered_tags(rest, &MESH_TAGS)))
        .and_then(|rest| rest.strip_prefix("-dps"))
        .map(|rest| ordered_tags(rest, &FORM_TAGS))
        .map(|rest| optional_one_of(rest, &TEX_READ_TAGS))
        .map(|rest| ordered_tags(rest, &POST_TEX_READ_TAGS))
        .map(|rest| ordered_tags(rest, &GRAPHICS_POST_TAGS))
        .and_then(|rest| rest.strip_prefix("-air"))
        .and_then(|rest| rest.strip_suffix(".metallib"))
    else {
        return false;
    };
    let rest = match rest.strip_prefix('-') {
        Some(after) => match after.as_bytes().first() {
            Some(&shard @ b'1'..=b'9') if shard - b'0' < AIR_SHARDS => &after[1..],
            _ => return false,
        },
        None => rest,
    };
    match rest.strip_prefix(".g") {
        Some(generation) => generation.bytes().all(|b| b.is_ascii_digit()) && generation.parse::<u64>().is_ok(),
        None => rest.is_empty(),
    }
}
