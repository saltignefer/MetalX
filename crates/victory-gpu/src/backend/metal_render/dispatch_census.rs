//! Opt-in counts of the Metal command stream, for the question of where a
//! frame's GPU time goes by command count. Off by default; off, each entry
//! point is one cached flag check.
//!
//! `VICTORY_METAL_DISPATCH_CENSUS=1`: one `MetalDispatchCensus` line per
//! presented 3D frame. Title compute dispatches by pipeline hash, the
//! backend's own dispatches by class, title draws by primary pipeline hash,
//! memory barriers and the shape of the title compute encoders.
//!
//! The accumulator is pure (no Metal types), so its tests run on the host.
#![cfg_attr(not(windows), allow(dead_code))]

use std::collections::HashMap;
use std::fmt::Write;
use std::sync::{Mutex, MutexGuard, OnceLock};

fn flag(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|value| value == "1")
}

/// Whether `VICTORY_METAL_DISPATCH_CENSUS=1`.
pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| flag("VICTORY_METAL_DISPATCH_CENSUS"))
}

/// The census line's byte budget; entries past it are counted in `truncated`.
pub(super) const LINE_CAP: usize = 16 << 10;
/// Render pipelines listed per line.
pub(super) const RS_TOP: usize = 64;

/// Backend dispatches that are not the title's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Helper {
    /// Indirect argument translation (dispatch and hoisted draw arguments).
    IndirectArgs,
    SkinFill,
    /// The ambient replacement kernels after a title dispatch.
    Ambient,
    /// Dispatches in a title compute encoder that no class above claims.
    Other,
}

const HELPERS: usize = 4;
const HELPER_KEYS: [&str; HELPERS] = ["helper_indirect", "helper_skinfill", "helper_ambient", "helper_other"];

/// How one title compute dispatch ran.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TitleGrid {
    Direct([u32; 3]),
    /// Its translated arguments: one native indirect dispatch per record.
    Indirect { records: u64 },
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct CsEntry {
    pub(super) direct: u64,
    pub(super) indirect: u64,
    /// Direct dispatches with a zero threadgroup product.
    pub(super) zero: u64,
    /// Sum of the direct threadgroup products (saturated on overflow).
    pub(super) groups: u64,
}

impl CsEntry {
    fn count(&self) -> u64 {
        self.direct + self.indirect
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct RsEntry {
    pub(super) draws: u64,
    pub(super) indirect: u64,
}

/// What one compute encoder added beyond its title dispatches, gathered
/// while its steps are built and kept only if the encoder is made.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct EncoderTally {
    helpers: [u64; HELPERS],
}

impl EncoderTally {
    pub(super) fn helper(&mut self, class: Helper, dispatches: u64) {
        self.helpers[class as usize] += dispatches;
    }
}

/// One presented frame's counts.
#[derive(Debug, Default)]
pub(super) struct Census {
    cs: HashMap<Box<str>, CsEntry>,
    rs: HashMap<Box<str>, RsEntry>,
    helpers: [u64; HELPERS],
    indirect_records: u64,
    groups_overflow: u64,
    draws: u64,
    barriers_cs: u64,
    barriers_rs: u64,
    /// Title compute encoders by title dispatch count: 0 (helpers only), 1, more.
    cs_helper_only: u64,
    cs_single: u64,
    cs_multi_serial: u64,
    cs_multi_concurrent: u64,
    depth_sync_encoders: u64,
    /// What `MetalFrameProfile` counts as `dispatches`, at the same site.
    profile_dispatches: u64,
}

fn product(groups: [u32; 3]) -> Option<u64> {
    u64::from(groups[0]).checked_mul(u64::from(groups[1]))?.checked_mul(u64::from(groups[2]))
}

impl Census {
    /// One title dispatch of pipeline `hash`.
    pub(super) fn title(&mut self, hash: &str, grid: TitleGrid) {
        if !self.cs.contains_key(hash) {
            self.cs.insert(hash.into(), CsEntry::default());
        }
        let entry = self.cs.get_mut(hash).expect("inserted above");
        match grid {
            TitleGrid::Direct(groups) => {
                entry.direct += 1;
                let product = product(groups);
                entry.zero += u64::from(product == Some(0));
                match product.and_then(|p| entry.groups.checked_add(p)) {
                    Some(sum) => entry.groups = sum,
                    None => {
                        entry.groups = u64::MAX;
                        self.groups_overflow += 1;
                    }
                }
            }
            TitleGrid::Indirect { records } => {
                entry.indirect += 1;
                self.indirect_records += records;
            }
        }
    }

    /// A title compute encoder made with `title` title dispatches (whose
    /// native dispatch commands number `title_records`), `dispatch_steps`
    /// native dispatches in all and `barriers` memory barriers. Dispatches
    /// that neither the title nor `tally` accounts for count as
    /// [`Helper::Other`].
    pub(super) fn compute_encoder(&mut self, title: usize, title_records: u64, dispatch_steps: u64,
        barriers: u64, concurrent: bool, tally: &EncoderTally) {
        let claimed = title_records + tally.helpers.iter().sum::<u64>();
        for (total, add) in self.helpers.iter_mut().zip(tally.helpers) {
            *total += add;
        }
        self.helpers[Helper::Other as usize] += dispatch_steps.saturating_sub(claimed);
        self.barriers_cs += barriers;
        match (title, concurrent) {
            (0, _) => self.cs_helper_only += 1,
            (1, _) => self.cs_single += 1,
            (_, false) => self.cs_multi_serial += 1,
            (_, true) => self.cs_multi_concurrent += 1,
        }
    }

    /// A compute encoder of backend dispatches only, outside title encoders.
    pub(super) fn helper_encoder(&mut self, class: Helper, dispatches: u64, barriers: u64) {
        self.helpers[class as usize] += dispatches;
        self.barriers_cs += barriers;
    }

    pub(super) fn profile_dispatches(&mut self, n: u64) {
        self.profile_dispatches += n;
    }

    pub(super) fn depth_sync_encoders(&mut self, n: u64) {
        self.depth_sync_encoders += n;
    }

    /// One title draw of primary pipeline `hash`.
    pub(super) fn draw(&mut self, hash: &str, indirect: bool) {
        if !self.rs.contains_key(hash) {
            self.rs.insert(hash.into(), RsEntry::default());
        }
        let entry = self.rs.get_mut(hash).expect("inserted above");
        entry.draws += 1;
        entry.indirect += u64::from(indirect);
        self.draws += 1;
    }

    pub(super) fn render_barriers(&mut self, n: u64) {
        self.barriers_rs += n;
    }

    /// Title dispatches as `MetalFrameProfile` counts them: one per command.
    pub(super) fn title_dispatches(&self) -> u64 {
        self.cs.values().map(CsEntry::count).sum()
    }

    pub(super) fn helper_dispatches(&self) -> u64 {
        self.helpers.iter().sum()
    }

    /// The `MetalDispatchCensus` line, at most about `cap` bytes.
    pub(super) fn line(&self, frame: u64, cap: usize) -> String {
        let mut cs: Vec<(&str, &CsEntry)> = self.cs.iter().map(|(hash, entry)| (&**hash, entry)).collect();
        cs.sort_unstable_by(|a, b| b.1.count().cmp(&a.1.count()).then(a.0.cmp(b.0)));
        let mut rs: Vec<(&str, &RsEntry)> = self.rs.iter().map(|(hash, entry)| (&**hash, entry)).collect();
        rs.sort_unstable_by(|a, b| b.1.draws.cmp(&a.1.draws).then(a.0.cmp(b.0)));
        rs.truncate(RS_TOP);

        let mut head = String::with_capacity(768);
        let _ = write!(head,
            "MetalDispatchCensus frame={frame} draws={} dispatches={} helpers={} barriers_cs={} barriers_rs={} \
             cs_pipelines={} rs_pipelines={} indirect_records={} zero_grid={} groups_overflow={}",
            self.draws, self.title_dispatches(), self.helper_dispatches(), self.barriers_cs, self.barriers_rs,
            self.cs.len(), self.rs.len(), self.indirect_records,
            self.cs.values().map(|entry| entry.zero).sum::<u64>(), self.groups_overflow);
        for (key, count) in HELPER_KEYS.iter().zip(self.helpers) {
            let _ = write!(head, " {key}={count}");
        }
        let _ = write!(head,
            " depth_sync_encoders={} cs_enc_helper_only={} cs_enc_single={} cs_enc_multi={} \
             cs_enc_multi_serial={} cs_enc_multi_concurrent={}",
            self.depth_sync_encoders, self.cs_helper_only, self.cs_single,
            self.cs_multi_serial + self.cs_multi_concurrent, self.cs_multi_serial, self.cs_multi_concurrent);
        let delta = i128::from(self.title_dispatches()) - i128::from(self.profile_dispatches);
        if delta != 0 {
            let _ = write!(head, " mismatch={delta}");
        }

        // Room for ` truncated=N`, then the lists. The render list keeps up
        // to a quarter of what is left; the compute list may use the rest.
        let room = cap.saturating_sub(head.len() + 24 + " cs= rs=".len());
        let mut rs_text = String::new();
        let mut rs_listed = 0;
        let mut cs_text = String::new();
        let mut cs_listed = 0;
        let rs_room = room / 4;
        for (hash, entry) in &rs {
            let token = format!("{hash}:{}:{}", entry.draws, entry.indirect);
            if rs_text.len() + token.len() + 1 > rs_room {
                break;
            }
            if rs_listed != 0 { rs_text.push(','); }
            rs_text.push_str(&token);
            rs_listed += 1;
        }
        let cs_room = room - rs_text.len();
        for (hash, entry) in &cs {
            let token = format!("{hash}:{}:{}:{}:{}", entry.direct, entry.indirect, entry.zero, entry.groups);
            if cs_text.len() + token.len() + 1 > cs_room {
                break;
            }
            if cs_listed != 0 { cs_text.push(','); }
            cs_text.push_str(&token);
            cs_listed += 1;
        }
        let truncated = (cs.len() - cs_listed) + (rs.len() - rs_listed);
        let mut line = head;
        if truncated != 0 {
            let _ = write!(line, " truncated={truncated}");
        }
        let _ = write!(line, " cs={cs_text} rs={rs_text}");
        line
    }
}

fn census() -> MutexGuard<'static, Census> {
    static CENSUS: OnceLock<Mutex<Census>> = OnceLock::new();
    CENSUS.get_or_init(Mutex::default).lock().unwrap_or_else(|e| e.into_inner())
}

/// Adds to this frame's census. Callers check [`enabled`] first.
pub(super) fn record(f: impl FnOnce(&mut Census)) {
    f(&mut census());
}

/// The title's present of `frame`: logs this frame's line when it was a
/// presented 3D frame, and starts the next frame's counts either way.
/// Off, one cached flag check.
pub(super) fn finish_frame(frame: u64, three_d: bool) {
    if !enabled() {
        return;
    }
    let counts = std::mem::take(&mut *census());
    if three_d {
        tracing::info!("{}", counts.line(frame, LINE_CAP));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn field<'a>(line: &'a str, key: &str) -> Option<&'a str> {
        line.split(' ').find_map(|part| part.strip_prefix(key)?.strip_prefix('='))
    }

    #[test]
    fn counts_title_dispatches_by_pipeline() {
        let mut census = Census::default();
        census.title("aa", TitleGrid::Direct([4, 2, 1]));
        census.title("aa", TitleGrid::Direct([3, 1, 1]));
        census.title("aa", TitleGrid::Indirect { records: 5 });
        census.title("bb", TitleGrid::Indirect { records: 1 });
        census.profile_dispatches(4);
        assert_eq!(census.cs["aa"], CsEntry { direct: 2, indirect: 1, zero: 0, groups: 11 });
        assert_eq!(census.cs["bb"], CsEntry { direct: 0, indirect: 1, zero: 0, groups: 0 });
        assert_eq!(census.title_dispatches(), 4);
        assert_eq!(census.indirect_records, 6);
        let line = census.line(9, LINE_CAP);
        assert!(line.starts_with("MetalDispatchCensus frame=9 "), "{line}");
        assert_eq!(field(&line, "dispatches"), Some("4"));
        assert_eq!(field(&line, "cs"), Some("aa:2:1:0:11,bb:0:1:0:0"));
        assert_eq!(field(&line, "mismatch"), None);
    }

    #[test]
    fn zero_grids_and_overflow() {
        let mut census = Census::default();
        census.title("aa", TitleGrid::Direct([0, 7, 1]));
        census.title("aa", TitleGrid::Direct([1, 1, 0]));
        census.title("aa", TitleGrid::Direct([2, 2, 2]));
        assert_eq!(census.cs["aa"], CsEntry { direct: 3, indirect: 0, zero: 2, groups: 8 });
        census.title("big", TitleGrid::Direct([u32::MAX; 3]));
        census.title("big", TitleGrid::Direct([1, 1, 1]));
        assert_eq!(census.cs["big"].groups, u64::MAX);
        assert_eq!(census.groups_overflow, 2);
        let line = census.line(1, LINE_CAP);
        assert_eq!(field(&line, "zero_grid"), Some("2"));
        assert_eq!(field(&line, "groups_overflow"), Some("2"));
    }

    #[test]
    fn helper_classes_and_encoder_shapes() {
        let mut census = Census::default();
        let mut tally = EncoderTally::default();
        tally.helper(Helper::IndirectArgs, 2);
        tally.helper(Helper::Ambient, 3);
        // 2 title dispatches as 3 native commands, 2 + 3 helpers, 1 unclaimed.
        census.compute_encoder(2, 3, 9, 1, false, &tally);
        census.compute_encoder(1, 1, 1, 0, false, &EncoderTally::default());
        let mut skin = EncoderTally::default();
        skin.helper(Helper::SkinFill, 2);
        census.compute_encoder(0, 0, 2, 0, false, &skin);
        census.compute_encoder(3, 3, 3, 2, true, &EncoderTally::default());
        census.helper_encoder(Helper::IndirectArgs, 5, 1);
        census.depth_sync_encoders(2);
        census.draw("rr", false);
        census.draw("rr", true);
        census.draw("qq", false);
        census.render_barriers(3);
        let line = census.line(2, LINE_CAP);
        for (key, value) in [
            ("helper_indirect", "7"), ("helper_skinfill", "2"), ("helper_ambient", "3"), ("helper_other", "1"),
            ("helpers", "13"), ("barriers_cs", "4"), ("barriers_rs", "3"), ("draws", "3"),
            ("depth_sync_encoders", "2"), ("cs_enc_helper_only", "1"), ("cs_enc_single", "1"), ("cs_enc_multi", "2"),
            ("cs_enc_multi_serial", "1"), ("cs_enc_multi_concurrent", "1"), ("rs_pipelines", "2"), ("cs_pipelines", "0"),
        ] {
            assert_eq!(field(&line, key), Some(value), "{key} in {line}");
        }
        assert_eq!(field(&line, "rs"), Some("rr:2:1,qq:1:0"));
    }

    #[test]
    fn reports_a_mismatch_with_the_frame_profile() {
        let mut census = Census::default();
        census.title("aa", TitleGrid::Direct([1, 1, 1]));
        census.profile_dispatches(3);
        assert_eq!(field(&census.line(1, LINE_CAP), "mismatch"), Some("-2"));
    }

    #[test]
    fn caps_the_line_and_counts_dropped_entries() {
        let mut census = Census::default();
        for n in 0..2000u32 {
            let hash = format!("{n:016x}");
            for _ in 0..=(n % 7) {
                census.title(&hash, TitleGrid::Direct([n, 1, 1]));
            }
            census.draw(&hash, n % 2 == 0);
        }
        let line = census.line(5, LINE_CAP);
        assert!(line.len() <= LINE_CAP, "{}", line.len());
        let cs = field(&line, "cs").unwrap().split(',').count();
        let rs = field(&line, "rs").unwrap().split(',').count();
        assert_eq!(rs, RS_TOP);
        let truncated: usize = field(&line, "truncated").unwrap().parse().unwrap();
        assert_eq!(cs + truncated, 2000);
        // Sorted by count, largest first.
        let counts: Vec<u64> = field(&line, "cs").unwrap().split(',')
            .map(|entry| entry.split(':').nth(1).unwrap().parse().unwrap()).collect();
        assert!(counts.windows(2).all(|pair| pair[0] >= pair[1]));
        assert_eq!(counts[0], 7);

        let mut small = Census::default();
        small.title("aa", TitleGrid::Direct([1, 1, 1]));
        assert_eq!(field(&small.line(1, LINE_CAP), "truncated"), None);
    }

    #[test]
    fn empty_lists_stay_parseable() {
        let line = Census::default().line(3, LINE_CAP);
        assert!(line.ends_with(" cs= rs="), "{line}");
    }
}
