use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::PathBuf;

mod lock;

fn main() {
    let dir = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").expect("set by Cargo"));
    let lock = std::fs::read_to_string(dir.join("../../Cargo.lock")).expect("read workspace lockfile");
    let entries = lock::dependency_entries(&lock, "victory-shader");
    let manifest = std::fs::read(dir.join("Cargo.toml")).expect("read translator manifest");
    let workspace = std::fs::read(dir.join("../../Cargo.toml")).expect("read workspace manifest");
    let mut hash = DefaultHasher::new();
    entries.hash(&mut hash);
    manifest.hash(&mut hash);
    workspace.hash(&mut hash);
    for path in ["../../Cargo.lock", "../../Cargo.toml", "Cargo.toml", "build.rs", "lock.rs"] {
        println!("cargo:rerun-if-changed={path}");
    }
    println!("cargo:rustc-env=VICTORY_SHADER_DEPENDENCY_HASH={:016x}", hash.finish());
}
