use super::*;
use std::os::windows::fs::OpenOptionsExt;

fn converted() -> Converted {
    Converted {
        metallib: b"test metallib".to_vec(),
        entry: "main".into(),
        threadgroup: [0; 3],
        top_level: TopLevel::new(Vec::new(), 0),
        needs_draw_params: false,
        payload_memory_length: 0,
        vertex_inputs: Vec::new(),
    }
}

#[test]
fn stale_conversion_temps_do_not_block_or_change_a_new_entry() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("same.Fragment.vmsc");
    let stale = path.with_extension(format!("{}.0.tmp", std::process::id()));
    std::fs::write(&stale, b"incomplete from previous session").unwrap();
    let c = converted();
    save_conversion(&path, &c).unwrap();
    assert_eq!(crate::read_file(&path).unwrap(), c.to_bytes());
    assert_eq!(crate::read_file(&stale).unwrap(), b"incomplete from previous session");
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 2);
}

#[test]
fn same_key_published_while_converting() {
    for share in [3, 7] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("same.Fragment.vmsc");
        let c = converted();
        let bytes = c.to_bytes();
        std::fs::write(&path, &bytes).unwrap();
        let _reader = std::fs::OpenOptions::new().read(true).share_mode(share).open(&path).unwrap();
        let result = save_conversion(&path, &c);
        println!("same-key publication share={share}: {result:?}");
        assert!(result.is_ok());
        assert_eq!(crate::read_file(&path).unwrap(), bytes);
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
    }
}

#[test]
fn corrupt_published_entry_cannot_hide_rename_failure() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("same.Fragment.vmsc");
    let c = converted();
    let bytes = c.to_bytes();
    let mut corrupt = bytes.clone();
    *corrupt.last_mut().unwrap() ^= 1;
    for existing in [bytes[..bytes.len() - 1].to_vec(), corrupt] {
        std::fs::write(&path, &existing).unwrap();
        let _reader = std::fs::OpenOptions::new().read(true).share_mode(3).open(&path).unwrap();
        let error = save_conversion(&path, &c).unwrap_err();
        assert!(error.starts_with("publishing "));
        assert_eq!(crate::read_file(&path).unwrap(), existing);
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
    }
}

#[test]
fn missing_destination_cannot_hide_write_failure() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("missing").join("same.Fragment.vmsc");
    let error = save_conversion(&path, &converted()).unwrap_err();
    assert!(error.starts_with("creating "));
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
}

#[test]
fn new_entry_is_published_and_unlocked_corruption_replaced() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("same.Fragment.vmsc");
    let c = converted();
    for existing in [None, Some(b"truncated".as_slice())] {
        if let Some(existing) = existing {
            std::fs::write(&path, existing).unwrap();
        }
        save_conversion(&path, &c).unwrap();
        assert_eq!(crate::read_file(&path).unwrap(), c.to_bytes());
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
    }
}

#[test]
fn directory_at_destination_cannot_hide_rename_failure() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("same.Fragment.vmsc");
    std::fs::create_dir(&path).unwrap();
    let error = save_conversion(&path, &converted()).unwrap_err();
    assert!(error.starts_with("publishing "));
    assert!(path.is_dir());
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
}
