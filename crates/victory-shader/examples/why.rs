//! Translation diagnostics on a 32-lane host.
//! `VICTORY_WAVE_WHY=1 cargo run -p victory-shader --example why -- <file.cdxil>`
//!
//! `WHY_LDS_PAST=1`: translate as a face program (`emit::LDS_PAST_HEADER`, the whole 32 KiB of
//! LDS), as the runtime does for a container whose BLAKE3 is on that list. `WHY_HOST_F64=0`:
//! no f64 on the host, as on Metal.
fn main() {
    let wave: u32 = std::env::var("SURVEY_HOST_WAVE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(32);
    victory_shader::emit::set_host_max_wave(wave);
    if std::env::var_os("WHY_HOST_F64").is_some_and(|v| v == "0") {
        victory_shader::emit::set_host_f64(false);
    }
    let past = std::env::var_os("WHY_LDS_PAST").is_some_and(|v| v == "1");
    for path in std::env::args().skip(1) {
        let bytes = std::fs::read(&path).expect("read");
        eprintln!("=== {path}");
        let host = victory_shader::emit::with_lds_past_header(past, || victory_shader::emit::translate(&bytes));
        match host {
            Ok(h) => eprintln!(
                "RESULT ok dxil_bytes={} wave={:?}",
                h.dxil.len(),
                victory_shader::emit::last_wave()
            ),
            Err(e) => eprintln!("RESULT err {e}"),
        }
    }
}
