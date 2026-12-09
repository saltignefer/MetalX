use super::*;
use crate::emit::bitcode::wave_xcl::{ExchangeSite, XclOutcome};
use crate::emit::bitcode::xcl_banks::{Banks, compact, exchange_banks};

thread_local! {
    /// Set while [`with_banks`] makes a lowering without the exchange banks.
    static UNBANKED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Set while [`with_slim_tg`] retries a lowering per-lane so `wave_xcl` can batch exchanges.
    static UNSLIM: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether a lowering starts with `VICTORY_SHADER_EXCHANGE_BANKS` (or the compact banks of
/// `VICTORY_SHADER_WAVE32_LDS_V2` / `VICTORY_SHADER_WAVE64_OPT_V2`).
pub(super) fn banks_on() -> bool {
    exchange_banks() != 0
        || crate::emit::wave32_lds_v2::on()
        || crate::emit::wave64_opt_v2()
}

/// Whether `VICTORY_SHADER_AGX_EXCHANGE_SLIM` `tg` mode is active for the current lowering
/// attempt (off when banked or after [`Stop::Unslim`] falls back to per-lane scratch for
/// `wave_xcl` multi-exchange barrier batching).
pub(super) fn slim_tg_on() -> bool {
    crate::agx_exchange_slim::mode().tg() && !banks_on() && !UNSLIM.get()
}

/// `f` (a [`Lower::new`]) with the exchange banks, or without them where `on` is false: the
/// lowering made again after [`Stop::Unbank`] is the one the switch off gives.
pub(super) fn with_banks<T>(on: bool, f: impl FnOnce() -> T) -> T {
    let was = UNBANKED.replace(!on);
    let r = f();
    UNBANKED.set(was);
    r
}

/// `f` (a [`Lower::new`]) with `AGX_EXCHANGE_SLIM` `tg` mode allowed (`on`), or forced off
/// (`!on`) after [`Stop::Unslim`] detected batchable multi-exchange pairs.
pub(super) fn with_slim_tg<T>(on: bool, f: impl FnOnce() -> T) -> T {
    let was = UNSLIM.replace(!on);
    let r = f();
    UNSLIM.set(was);
    r
}

pub(super) struct Exchange {
    /// First scratch dword in the LDS array.
    pub(super) base: u32,
    /// A group of at most 32 threads has no other half.
    pub(super) small: bool,
    /// Per IR block, whether every lane reaches the exchange.
    pub(super) all: Vec<bool>,
    /// One dword per lane instead of one per host wave.
    pub(super) per_lane: bool,
    /// The exchange must preserve the program's LDS.
    pub(super) borrowed: bool,
    /// `VICTORY_SHADER_WAVE32_LDS_V2`: `banks` are compact ([`compact`]), past the
    /// exchange's own dwords.
    pub(super) compact: bool,
    /// `VICTORY_SHADER_EXCHANGE_BANKS`: (dwords per bank, banks); the other banks follow
    /// the first ([`Lower::bank_exchanges`]).
    pub(super) banks: Option<(u32, u32)>,
    /// With banks: the (store, load) scratch pointers of each lane read through the first
    /// exchange dword ([`Lower::lane_through_scratch`]).
    pub(super) clients: Vec<(V, V)>,
}

impl Exchange {
    /// The exchange for a group of `group` threads beside the program's `lds` dwords: its own
    /// scratch past every dword the program can address (the header's, or the whole host
    /// array of a [`super::lds_past::floor`]) where that leaves room for the wave ticket, else
    /// the program's first dwords, saved and put back around each exchange.
    pub(super) fn new(
        lds: &mut u32,
        group: u32,
        scheduled: bool,
        all: Vec<bool>,
        native: &NativeProgram,
    ) -> Option<Self> {
        let slim_tg = slim_tg_on();
        let per_lane = scheduled && !slim_tg;
        let dwords = if per_lane {
            scheduled_exchange_dwords(group)
        } else {
            2 * group.div_ceil(64)
        };
        // (a program past its header addresses every dword up to the floor: scratch there
        // would overwrite its values)
        let held = (*lds).max(super::lds_past::floor(native));
        // Leave room for the wave ticket whenever it fits beside the program's LDS.
        if held + dwords < THREADGROUP_LDS_LIMIT_DWORDS {
            let base = *lds;
            *lds += dwords;
            return Some(Self { base, small: group <= 32, all, per_lane, borrowed: false, banks: None, compact: false, clients: Vec::new() });
        }
        if group <= 32 {
            return Some(Self { base: 0, small: true, all, per_lane: false, borrowed: false, banks: None, compact: false, clients: Vec::new() });
        }
        // Borrow one dword per thread. Every exchange address is covered,
        // including the live portion of a partial wave.
        (group <= held && held <= THREADGROUP_LDS_LIMIT_DWORDS && crate::emit::group_sync() != 0)
            .then_some(Self { base: 0, small: false, all, per_lane: true, borrowed: true, banks: None, compact: false, clients: Vec::new() })
    }

    /// The exchange in several banks from its first dword on, where
    /// `VICTORY_SHADER_EXCHANGE_BANKS=1` and the program is one full console wave (64 threads),
    /// its scratch is its own (not borrowed, no LDS addressed past the header), the halves
    /// meet with a real group barrier, and the banks fit beside room for the wave ticket.
    /// Each bank has one dword per lane, so every scratch dword has a single writer, the
    /// lane it belongs to (the model `bitcode::xcl_banks` is proved in).
    pub(super) fn banked(mut self, lds: &mut u32, group: u32, native: &NativeProgram) -> Self {
        if crate::emit::wave32_lds_v2::on()
            || (crate::emit::wave64_opt_v2() && exchange_banks() == 0)
        {
            return self.compact(lds, group, native);
        }
        let count = if UNBANKED.get() { 0 } else { exchange_banks() };
        let dwords = scheduled_exchange_dwords(group);
        if count < 2
            || self.borrowed
            || self.small
            || group != 64
            || crate::emit::group_sync() == 0
            || super::lds_past::floor(native) != 0
            || self.base + count * dwords >= THREADGROUP_LDS_LIMIT_DWORDS
        {
            return self;
        }
        *lds = self.base + count * dwords;
        self.per_lane = true;
        self.banks = Some((dwords, count));
        self
    }
}

impl Exchange {
    /// [`Exchange::banked`] under `VICTORY_SHADER_WAVE32_LDS_V2`: under the same conditions,
    /// one dword per lane (as the banks have it) and the compact banks ([`compact`]) after them.
    fn compact(mut self, lds: &mut u32, group: u32, native: &NativeProgram) -> Self {
        let (count, added) = if crate::emit::wave64_opt_v2() {
            let Some(c) =
                compact::count_for(self.base, THREADGROUP_LDS_LIMIT_DWORDS, compact::V2_MAX_COUNT)
            else {
                return self;
            };
            (c, c * 2 * compact::MEMBERS)
        } else {
            (compact::COUNT, compact::dwords())
        };
        let end = self.base + compact::OWN + added;
        if UNBANKED.get()
            || self.borrowed
            || self.small
            || group != 64
            || scheduled_exchange_dwords(group) != compact::OWN
            || crate::emit::group_sync() == 0
            || super::lds_past::floor(native) != 0
            || end >= THREADGROUP_LDS_LIMIT_DWORDS
        {
            return self;
        }
        *lds = end;
        self.per_lane = true;
        self.banks = Some((2 * compact::MEMBERS, count));
        self.compact = true;
        self
    }
}

impl Lower<'_> {
    /// `exchange`: each host wave gives `mine` (the same in all its lanes) for its half; both get
    /// (lower half's, upper half's). A group with no upper half gets 0 for it.
    pub(super) fn exchange_halves(&mut self, at: usize, mine: V) -> (V, V) {
        let Some(exchange) = self.exchange.as_ref().filter(|e| !e.small) else {
            let z = self.s.m.i32(0);
            return (mine, z);
        };
        let (slot, per_lane, borrowed) = (exchange.base, exchange.per_lane, exchange.borrowed);
        let parts = super::super::xcl_wave_opt();
        let record = self.scheduled.is_some()
            && !borrowed
            && (parts.batch || parts.dead)
            || exchange.banks.is_some();
        if self.local {
            // each host wave on its own: its half holds `mine`, the other nothing
            let cl = self.console_lane();
            let (k32, z) = (self.s.m.i32(32), self.s.m.i32(0));
            let upper = self.s.m.cmp(at, pred::IUGE, cl, k32);
            let lo = self.s.m.select(at, upper, z, mine);
            let hi = self.s.m.select(at, upper, mine, z);
            return (lo, hi);
        }
        // Each half publishes its value before either half reads the pair.
        let start = self.s.m.inst_count();
        let pair = self.exchange_pair();
        let cl = self.console_lane();
        let (lane, upper) = if per_lane {
            (cl, self.s.m.i32(32))
        } else {
            let five = self.s.m.i32(5);
            (self.s.m.bin(at, Bin::LShr, cl, five), self.s.m.i32(1))
        };
        let index = self.s.m.bin(at, Bin::Add, pair, lane);
        let lds = self.s.lds();
        let saved = self.borrow_exchange(at);
        let ptr = self.s.m.element(at, lds, index);
        let store = self.s.m.inst_count();
        self.s.m.store(at, ptr, mine);
        if crate::agx_exchange_slim::mode().tg() && !per_lane && !borrowed {
            self.s.m.mark_exchange_store(store);
            self.s.flags |= flags::WAVE_OPS;
        }
        let publish = self.s.m.inst_count();
        self.group_sync(at);
        let k1 = self.s.m.bin(at, Bin::Add, pair, upper);
        let p0 = self.s.m.element(at, lds, pair);
        let lo = self.s.m.load(at, p0);
        let group = self.s.threads.expect("compute").iter().product::<u32>();
        let (hi, hi_ptr) = if (1..=32).contains(&(group % 64)) {
            // This console wave may have no upper half. Read a live slot
            // in that case and substitute an empty ballot or no value.
            let stride = if per_lane { 64 } else { 2 };
            let last = self.s.m.i32(slot + group / 64 * stride);
            let present = self.s.m.cmp(at, pred::NE, pair, last);
            let other = self.s.m.select(at, present, k1, pair);
            let ptr = self.s.m.element(at, lds, other);
            let hi = self.s.m.load(at, ptr);
            let zero = self.s.m.i32(0);
            (self.s.m.select(at, present, hi, zero), ptr)
        } else {
            let p1 = self.s.m.element(at, lds, k1);
            (self.s.m.load(at, p1), p1)
        };
        let read_done = self.s.m.inst_count();
        self.finish_exchange(at, saved);
        if record {
            self.xcl_exchanges.push(ExchangeSite {
                at, start, end: self.s.m.inst_count(), mine, lo, hi, lane: cl,
                store, publish, read_done, lo_ptr: p0, hi_ptr,
            });
        }
        (lo, hi)
    }

    /// `v_readlane_b32` of `lane` where that lane may be in the other host wave: it stores
    /// `a` in the first exchange dword, both halves meet and read it.
    pub(super) fn lane_through_scratch(&mut self, a: V, lane: V) -> V {
        let cl = self.console_lane();
        let mask = self.s.m.i32(63);
        let lane = self.s.m.bin(self.cur, Bin::And, lane, mask);
        let is = self.s.m.cmp(self.cur, pred::EQ, cl, lane);
        let k = self.exchange_pair();
        let saved = self.borrow_exchange(self.cur);
        let at = self.begin_guarded(Some(is));
        let lds = self.s.lds();
        let store = self.s.m.element(self.cur, lds, k);
        self.s.m.store(self.cur, store, a);
        self.end_guarded(at, &[]);
        let c2 = self.cur;
        self.group_sync(c2);
        let load = self.s.m.element(c2, lds, k);
        let r = self.s.m.load(c2, load);
        self.finish_exchange(c2, saved);
        if let Some(e) = self.exchange.as_mut().filter(|e| e.banks.is_some()) {
            e.clients.push((store, load));
        }
        r
    }

    /// Save the borrowed LDS behind a group fence, before any exchange writes.
    pub(super) fn borrow_exchange(&mut self, at: usize) -> Option<(V, V)> {
        if !self.exchange.as_ref().is_some_and(|e| e.borrowed) {
            return None;
        }
        self.group_sync(at);
        let flat = self.s.op(
            self.s.entry, "flattenedThreadIdInGroup.i32", Attr::ReadNone, self.s.t.i32, 96, &[],
        );
        let lds = self.s.lds();
        let ptr = self.s.m.element(at, lds, flat);
        let saved = self.s.m.load(at, ptr);
        self.group_sync(at);
        Some((ptr, saved))
    }

    /// Wait for every exchange read, then put back the program's LDS.
    pub(super) fn finish_exchange(&mut self, at: usize, saved: Option<(V, V)>) {
        self.group_sync(at);
        if let Some((ptr, value)) = saved {
            self.s.m.store(at, ptr, value);
            self.group_sync(at);
        }
    }

    /// The first exchange dword of this thread's console wave, made in the entry block.
    pub(super) fn exchange_pair(&mut self) -> V {
        if let Some(v) = self.pair {
            return v;
        }
        let e = self.s.entry;
        let thread = self.console_thread();
        let six = self.s.m.i32(6);
        let wave = self.s.m.bin(e, Bin::LShr, thread, six);
        let exchange = self.exchange.as_ref().expect("split-wave exchange");
        let shift = self.s.m.i32(if exchange.per_lane { 6 } else { 1 });
        let offset = self.s.m.bin(e, Bin::Shl, wave, shift);
        let base = self.s.m.i32(exchange.base);
        let v = self.s.m.bin(e, Bin::Add, base, offset);
        self.pair = Some(v);
        v
    }

    /// `VICTORY_SHADER_EXCHANGE_BANKS`: the recorded exchanges in several banks, without the
    /// completions a later publication covers (`bitcode::xcl_banks`). `outcome`: what the
    /// scheduled form's dead and batch passes did to them. [`Stop::Unbank`] where that
    /// removes no barrier: the program is lowered again as without the switch.
    pub(super) fn bank_exchanges(&mut self, outcome: &XclOutcome) -> Result<(), Stop> {
        compact::note_removed(0);
        let Some(e) = self.exchange.as_ref() else { return Ok(()) };
        let Some((stride, count)) = e.banks else { return Ok(()) };
        let (base, clients) = (e.base, e.clients.clone());
        let lds = self.s.lds();
        let compact = e.compact.then_some(compact::MEMBERS);
        let banks = Banks { lds, base, stride, count, compact };
        let banked = self.s.m.bank_exchanges(&self.xcl_exchanges, outcome, banks, &clients);
        if banked.removed == 0 {
            return Err(Stop::Unbank);
        }
        if compact.is_some() {
            compact::note_removed(banked.removed as u32);
        }
        Ok(())
    }
}
