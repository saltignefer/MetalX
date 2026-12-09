//! Patch-once for console-only instructions (T8 follow-up). The first time a site traps it is
//! emulated as before, then rewritten so it never traps again:
//! - `monitorx` → NOPs, `mwaitx` → `pause`, `rdpru` → `rdtsc`, `clwb` → NOPs (in place);
//! - `clzero` and `rdpid` → a short jump into the nearest function padding (a run of `int3`),
//!   which jumps on to a trampoline doing the same work and jumping back;
//! - SSE4a `insertq` / `extrq` immediate forms → the same padding/trampoline route, with the
//!   bit field done by ordinary SSE2 + general-register instructions. With no padding in
//!   reach and `VICTORY_LOADER_INSERTQ_JUMP=1`, the instruction's own bytes become a
//!   `jmp rel32` to the trampoline: an immediate form is at least 6 bytes (a 66 or F2 prefix,
//!   `0F 78`, ModRM and two immediates), so the jump and its NOPs stay inside it.
//!
//! Other threads may run the site while it changes: its first byte becomes `int3` before
//! the rest is written, and a breakpoint or a stale trap at a site in the [`Book`] just runs
//! the instruction again.
//!
//! The machine-code generation and the bookkeeping above the Windows glue are pure: inputs
//! are instruction bytes, register numbers or addresses, outputs are `Vec<u8>`, with no
//! process state, so host unit tests (`console_insn_host` in `lib.rs`) build this file on
//! any platform and run the trampolines natively on an x86-64 host.

use super::decode::{ConsoleOnly, SiteBytes};
use std::cell::Cell;
use std::collections::BTreeMap;
#[cfg(windows)]
use std::sync::Mutex;
#[cfg(windows)]
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

// =====================================================================================
// Pure machine-code generation (no Windows calls, no process state).
// =====================================================================================

/// A register number: 0..=15 (rax..r15 / xmm0..xmm15).
type Reg = u8;

/// ModRM byte with both operands registers (mod = 3).
fn modrm_reg(reg: Reg, rm: Reg) -> u8 {
    0xC0 | ((reg & 7) << 3) | (rm & 7)
}

/// NOPs filling `len` bytes (clwb / monitorx replacement).
pub fn fill_nop(len: usize) -> Vec<u8> {
    vec![0x90; len]
}

/// `pause` (F3 90) in the first two bytes, NOPs after (mwaitx replacement).
pub fn fill_pause(len: usize) -> Vec<u8> {
    let mut b = fill_nop(len);
    if len >= 2 {
        b[..2].copy_from_slice(&[0xF3, 0x90]);
    }
    b
}

/// `rdtsc` (0F 31) in the first two bytes, NOPs after (rdpru replacement).
pub fn fill_rdtsc(len: usize) -> Vec<u8> {
    let mut b = fill_nop(len);
    if len >= 2 {
        b[..2].copy_from_slice(&[0x0F, 0x31]);
    }
    b
}

/// rel32 displacement from the end of the relocation instruction at `from_end` to `to`.
/// Computed on i128, so any two addresses give the true distance (none wraps).
pub fn rel32(from_end: usize, to: usize) -> Option<[u8; 4]> {
    let d = to as i128 - from_end as i128;
    i32::try_from(d).ok().map(|d| d.to_le_bytes())
}

/// `at + n`, None past the address space.
fn after(at: usize, n: usize) -> Option<usize> {
    at.checked_add(n)
}

/// The native clzero-loop trampoline body: zero the 64-byte line at rax, advance rax by
/// 0x40, loop back to the head while rax < end. `cmp` is the decoded loop's 3-byte
/// `cmp rax, end_reg`.
pub fn clzero_loop_body(cmp: &[u8]) -> Vec<u8> {
    let mut t = vec![0x51, 0x48, 0x89, 0xC1, 0x48, 0x83, 0xE1, 0xC0]; // push rcx; mov rcx, rax; and rcx, -64
    t.extend_from_slice(&[0x48, 0xC7, 0x01, 0, 0, 0, 0]); // mov qword [rcx], 0
    for off in (8u8..64).step_by(8) {
        t.extend_from_slice(&[0x48, 0xC7, 0x41, off, 0, 0, 0, 0]); // mov qword [rcx+off], 0
    }
    t.extend_from_slice(&[0x59, 0x48, 0x83, 0xC0, 0x40]); // pop rcx; add rax, 0x40
    t.extend_from_slice(cmp); // cmp rax, <end>
    let back = -((t.len() + 2) as i64);
    t.extend_from_slice(&[0x72, back as i8 as u8]); // jb loop
    t
}

/// The lone-clzero trampoline body. `a32`: the site had a 0x67 address-size prefix, so the
/// line is at EAX (zero-extended); otherwise at RAX.
pub fn clzero_body(a32: bool) -> Vec<u8> {
    let mut t = vec![0x9C, 0x51]; // pushfq; push rcx
    t.extend_from_slice(if a32 { &[0x89, 0xC1][..] } else { &[0x48, 0x89, 0xC1][..] }); // mov rcx, rax
    t.extend_from_slice(&[0x48, 0x83, 0xE1, 0xC0]); // and rcx, -64
    t.extend_from_slice(&[0x48, 0xC7, 0x01, 0, 0, 0, 0]); // mov qword [rcx], 0
    for off in (8u8..64).step_by(8) {
        t.extend_from_slice(&[0x48, 0xC7, 0x41, off, 0, 0, 0, 0]); // mov qword [rcx+off], 0
    }
    t.extend_from_slice(&[0x59, 0x9D]); // pop rcx; popfq
    t
}

/// The `rdpid` trampoline body: `mov r<reg>, 0` (processor number 0 is a valid answer).
pub fn rdpid_body(r: Reg) -> Vec<u8> {
    if r < 8 {
        vec![0xB8 + r, 0, 0, 0, 0]
    } else {
        vec![0x41, 0xB8 + (r - 8), 0, 0, 0, 0]
    }
}

/// Site replacement: `jmp rel32 to`, NOP-padded to `len` bytes; None when `len` is under 5
/// or `to` is out of reach.
pub fn jmp_rel_site(len: usize, site: usize, to: usize) -> Option<Vec<u8>> {
    let rel = rel32(after(site, 5)?, to)?;
    let mut s = fill_nop(len.max(5));
    s[0] = 0xE9;
    s[1..5].copy_from_slice(&rel);
    (len >= 5).then_some(s)
}

/// Site replacement: `jmp short pad`, NOP-padded to `len` bytes; None when `len` is under 2
/// or `pad` is out of a short jump's reach.
pub fn jmp_short_site(len: usize, site: usize, pad: usize) -> Option<Vec<u8>> {
    let rel = i8::try_from(pad as i128 - after(site, 2)? as i128).ok()?;
    let mut s = fill_nop(len.max(2));
    s[0] = 0xEB;
    s[1] = rel as u8;
    (len >= 2).then_some(s)
}

/// Padding slot replacement: `jmp rel32 tramp`; None out of reach.
pub fn pad_jump(pad: usize, tramp: usize) -> Option<Vec<u8>> {
    let mut p = vec![0xE9];
    p.extend_from_slice(&rel32(after(pad, 5)?, tramp)?);
    Some(p)
}

/// Trampoline image: `body` followed by `jmp rel32 site_end`; None if out of rel32 range.
pub fn trampoline_image(body: &[u8], tramp: usize, site_end: usize) -> Option<Vec<u8>> {
    let back = rel32(after(tramp, body.len().checked_add(5)?)?, site_end)?;
    let mut t = body.to_vec();
    t.push(0xE9);
    t.extend_from_slice(&back);
    Some(t)
}

/// `movq r64, xmm`: 66 REX.W 0F 7E /r (ModRM reg = xmm, rm = gpr). REX.W is required:
/// without it the same opcode is the 32-bit `movd`; the REX sits after the 66 prefix.
fn movq_gpr_from_xmm(gpr: Reg, xmm: Reg, out: &mut Vec<u8>) {
    out.push(0x66);
    out.push(0x48 | ((xmm & 8) >> 1) | (gpr & 8));
    out.extend_from_slice(&[0x0F, 0x7E, modrm_reg(xmm, gpr)]);
}

/// `movq xmm, r64`: 66 REX.W 0F 6E /r (ModRM reg = xmm, rm = gpr); zeros the xmm high qword.
fn movq_xmm_from_gpr(xmm: Reg, gpr: Reg, out: &mut Vec<u8>) {
    out.push(0x66);
    out.push(0x48 | ((xmm & 8) >> 1) | (gpr & 8));
    out.extend_from_slice(&[0x0F, 0x6E, modrm_reg(xmm, gpr)]);
}

/// `movabs r<gpr>, imm64` (REX.W).
fn movabs(gpr: Reg, imm: u64, out: &mut Vec<u8>) {
    out.push(0x48 | (gpr >> 3));
    out.push(0xB8 + (gpr & 7));
    out.extend_from_slice(&imm.to_le_bytes());
}

/// The ones-mask for a SSE4a field length: 0 (and 64) mean all 64 bits.
fn field_ones(len: u8) -> u64 {
    match len & 63 {
        0 => u64::MAX,
        n => (1u64 << n) - 1,
    }
}

/// SSE4a `extrq xmm, imm8 len, imm8 idx` trampoline body (immediate form only): the low
/// quadword is shifted down by `idx` and masked to `len` bits; the high quadword is zeroed,
/// as the existing emulation does. Scratch: rax/rcx, spilled with push/pop; flags preserved
/// via pushfq/popfq.
pub fn extrq_body(dst: Reg, len: u8, idx: u8) -> Vec<u8> {
    let idx = idx & 63;
    let ones = field_ones(len);
    let mut t = vec![0x9C, 0x50, 0x51]; // pushfq; push rax; push rcx
    movq_gpr_from_xmm(0, dst, &mut t); // movq rax, xmm_dst
    if idx > 0 {
        t.extend_from_slice(&[0x48, 0xC1, 0xE8, idx]); // shr rax, idx
    }
    if ones != u64::MAX {
        movabs(1, ones, &mut t); // movabs rcx, ones
        t.extend_from_slice(&[0x48, 0x21, 0xC8]); // and rax, rcx
    }
    movq_xmm_from_gpr(dst, 0, &mut t); // movq xmm_dst, rax (zeros the high qword)
    t.push(0x59); // pop rcx
    t.push(0x58); // pop rax
    t.push(0x9D); // popfq
    t
}

/// SSE4a `insertq xmm_dst, xmm_src, imm8 len, imm8 idx` trampoline body (immediate form
/// only): the low `len` bits of src are placed at bit `idx` of dst's low quadword; the high
/// quadword is zeroed. Scratch: rax/rcx/rdx, spilled; flags preserved.
pub fn insertq_body(dst: Reg, src: Reg, len: u8, idx: u8) -> Vec<u8> {
    let idx = idx & 63;
    let ones = field_ones(len);
    let mask = ones.checked_shl(idx as u32).unwrap_or(0);
    let not_mask = !mask;
    let mut t = vec![0x9C, 0x50, 0x51, 0x52]; // pushfq; push rax; push rcx; push rdx
    movq_gpr_from_xmm(0, dst, &mut t); // movq rax, xmm_dst
    movq_gpr_from_xmm(2, src, &mut t); // movq rdx, xmm_src
    movabs(1, not_mask, &mut t);
    t.extend_from_slice(&[0x48, 0x21, 0xC8]); // and rax, rcx
    movabs(1, ones, &mut t);
    t.extend_from_slice(&[0x48, 0x21, 0xCA]); // and rdx, rcx
    if idx > 0 {
        t.extend_from_slice(&[0x48, 0xC1, 0xE2, idx]); // shl rdx, idx
    }
    movabs(1, mask, &mut t);
    t.extend_from_slice(&[0x48, 0x21, 0xCA]); // and rdx, rcx
    t.extend_from_slice(&[0x48, 0x09, 0xD0]); // or rax, rdx
    movq_xmm_from_gpr(dst, 0, &mut t); // movq xmm_dst, rax (zeros the high qword)
    t.push(0x5A); // pop rdx
    t.push(0x59); // pop rcx
    t.push(0x58); // pop rax
    t.push(0x9D); // popfq
    t
}

/// A site of `len` bytes replaced by `jmp rel32 tramp` and NOPs, and the trampoline image at
/// `tramp` (`body`, then `jmp rel32` back to `site + len`). None when `len` is under 5 or
/// either jump is out of rel32 reach. The site's bytes are exactly `len` long: the
/// instructions around it are not touched.
pub fn jump_patch(site: usize, len: usize, tramp: usize, body: &[u8]) -> Option<(Vec<u8>, Vec<u8>)> {
    let at_site = jmp_rel_site(len, site, tramp)?;
    let image = trampoline_image(body, tramp, after(site, len)?)?;
    Some((at_site, image))
}

/// The trampoline body for an SSE4a immediate form; None for any other instruction (a
/// register form reads its field from an XMM register at run time).
pub fn sse4a_immediate_body(what: ConsoleOnly) -> Option<Vec<u8>> {
    match what {
        ConsoleOnly::Extrq { dst, src: None, len, idx } => Some(extrq_body(dst, len, idx)),
        ConsoleOnly::Insertq { dst, src, reg: false, len, idx } => Some(insertq_body(dst, src, len, idx)),
        _ => None,
    }
}

/// What became of an SSE4a site that trapped. Each has a counter in the log.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sse4aOutcome {
    /// A short jump into function padding near the site.
    PatchedPad,
    /// A `jmp rel32` in the instruction's own bytes, to a trampoline in the near pool.
    PatchedJump,
    /// A register form. It keeps trapping.
    LeftTrappingReg,
    /// An immediate form with no padding in reach and no trampoline in place: the lever is
    /// off, or the pool had no room within rel32 reach. It keeps trapping.
    LeftTrappingNoPool,
}

impl Sse4aOutcome {
    pub const ALL: [Self; 4] = [Self::PatchedPad, Self::PatchedJump, Self::LeftTrappingReg, Self::LeftTrappingNoPool];
}

/// Routes an SSE4a site: through the padding first, then, when `jump` (the lever) is on, a
/// jump in place. `padding` and `in_place` patch with the trampoline body they are given and
/// say whether they did. None for an instruction that is not SSE4a.
pub fn sse4a_route(what: ConsoleOnly, jump: bool, padding: impl FnOnce(Vec<u8>) -> bool, in_place: impl FnOnce(Vec<u8>) -> bool) -> Option<Sse4aOutcome> {
    if matches!(what, ConsoleOnly::Extrq { src: Some(_), .. } | ConsoleOnly::Insertq { reg: true, .. }) {
        return Some(Sse4aOutcome::LeftTrappingReg);
    }
    let body = sse4a_immediate_body(what)?;
    Some(if padding(body.clone()) {
        Sse4aOutcome::PatchedPad
    } else if jump && in_place(body) {
        Sse4aOutcome::PatchedJump
    } else {
        Sse4aOutcome::LeftTrappingNoPool
    })
}

/// `VICTORY_LOADER_INSERTQ_JUMP`: on only for `1`.
pub fn insertq_jump_lever(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_some_and(|v| v == "1")
}

/// The longest span a site can have: a clzero loop, 12 bytes after its clzero's prefixes (an
/// instruction is at most 15 bytes).
const SPAN_MAX: usize = 32;

/// What the [`Book`] says of an address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SiteState {
    /// Never claimed: its bytes are the title's.
    Free,
    /// Patched or being patched: its bytes may change at any time.
    Claimed,
    /// Could not be patched: emulated every time, its bytes final.
    Refused,
}

/// The patch-once bookkeeping, under one lock so a claim, a refusal and a padding slot taken
/// cannot interleave. `sites` are patched or being patched (start → length), so a trap there
/// runs the site again. `nopatch` could not be patched (start → length, and whether its old
/// bytes are back), so they are emulated every time and never tried again. `pads` are
/// padding slots taken (start, end). Every site span ever claimed stays in `sites` or
/// `nopatch`, so no padding slot is taken over a site's `int3` or bytes.
pub struct Book {
    sites: BTreeMap<usize, usize>,
    nopatch: BTreeMap<usize, (usize, bool)>,
    pads: Vec<(usize, usize)>,
}

impl Book {
    pub const fn new() -> Self {
        Self { sites: BTreeMap::new(), nopatch: BTreeMap::new(), pads: Vec::new() }
    }

    /// Whether [lo, hi) is clear of every site span and padding slot recorded.
    fn clear(&self, lo: usize, hi: usize) -> bool {
        let meets = |&(&at, &len): &(&usize, &usize)| at < hi && at.saturating_add(len) > lo;
        self.sites.range(lo.saturating_sub(SPAN_MAX)..hi).all(|e| !meets(&e))
            && self.nopatch.range(lo.saturating_sub(SPAN_MAX)..hi).all(|(at, (len, _))| !meets(&(at, len)))
            && self.pads.iter().all(|&(a, b)| hi <= a || lo >= b)
    }

    /// Whether the caller patches the `len` bytes at `site`: true for the first trap there,
    /// false for any other, for a site refused before, and for one overlapping a site or a
    /// padding slot taken. The span is recorded before any byte of it changes.
    pub fn claim(&mut self, site: usize, len: usize) -> bool {
        let Some(end) = site.checked_add(len) else { return false };
        if len == 0 || len > SPAN_MAX || !self.clear(site, end) {
            return false;
        }
        self.sites.insert(site, len);
        true
    }

    /// A claimed site that could not be patched: emulated from now on. `restored`: its old
    /// bytes are in place (nothing was written, or the writes were undone); otherwise its
    /// first byte is left an `int3` and a breakpoint there is not run again.
    pub fn refuse(&mut self, site: usize, restored: bool) {
        if let Some(len) = self.sites.remove(&site) {
            self.nopatch.insert(site, (len, restored));
        }
    }

    pub fn state(&self, at: usize) -> SiteState {
        if self.sites.contains_key(&at) {
            SiteState::Claimed
        } else if self.nopatch.contains_key(&at) {
            SiteState::Refused
        } else {
            SiteState::Free
        }
    }

    /// A trap at `rip` (an illegal instruction there, or a breakpoint just after it) at a
    /// site patched or being patched: the new `rip` to run again from. A breakpoint just
    /// after a refused site is its `int3` from before its old bytes were put back.
    pub fn retry_at(&self, rip: usize, breakpoint: bool) -> Option<usize> {
        if self.sites.contains_key(&rip) {
            return Some(rip);
        }
        let before = rip.checked_sub(1)?;
        let ours = self.sites.contains_key(&before) || self.nopatch.get(&before).is_some_and(|&(_, restored)| restored);
        (breakpoint && ours).then_some(before)
    }

    /// Whether a padding slot of 5 bytes at `at` is free: clear of slots taken and of every
    /// site span (an active site's `int3` after four padding bytes reads as a run of five).
    pub fn pad_free(&self, at: usize) -> bool {
        at.checked_add(5).is_some_and(|end| self.clear(at, end))
    }

    /// Takes the padding slot at `at`; false if it is not free.
    pub fn take_pad(&mut self, at: usize) -> bool {
        let free = self.pad_free(at);
        if free {
            self.pads.push((at, at + 5));
        }
        free
    }

    /// Gives back a padding slot taken but left unwritten.
    pub fn release_pad(&mut self, at: usize) {
        self.pads.retain(|&(a, _)| a != at);
    }
}

/// A run of ≥ 5 `int3` within a short jump of `from_end` that is function padding (after a
/// `ret` or a jump, or longer than any immediate) and that `free` allows: the last five
/// bytes of such a run. `w` holds the bytes from `lo`.
pub fn padding_in(w: &[u8], lo: usize, from_end: usize, mut free: impl FnMut(usize) -> bool) -> Option<usize> {
    let mut i = 0;
    while i < w.len() {
        if w[i] != 0xCC {
            i += 1;
            continue;
        }
        let s = i;
        while i < w.len() && w[i] == 0xCC {
            i += 1;
        }
        let run = i - s;
        let after_ret = s >= 1 && w[s - 1] == 0xC3;
        let after_jmp = (s >= 5 && w[s - 5] == 0xE9) || (s >= 2 && w[s - 2] == 0xEB);
        if run >= 5 && (after_ret || after_jmp || run >= 9) && s > 0 && i < w.len() {
            let at = lo.checked_add(i - 5)?;
            let d = at as i128 - from_end as i128;
            if (-128..=127).contains(&d) && free(at) {
                return Some(at);
            }
        }
    }
    None
}

/// The pieces of [at, at + len) on each 4 KiB page, in order; None when the range runs past
/// the address space. Each page's protection is changed and put back on its own.
pub fn page_spans(at: usize, len: usize) -> Option<impl Iterator<Item = (usize, usize)>> {
    const PAGE: usize = 0x1000;
    let end = at.checked_add(len)?;
    let mut p = at;
    Some(std::iter::from_fn(move || {
        (p < end).then(|| {
            let next = (p & !(PAGE - 1)).saturating_add(PAGE).min(end);
            let piece = (p, next - p);
            p = next;
            piece
        })
    }))
}

/// Whose pages a write lands on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pages {
    /// The title's code: its own threads may write an RWX page of it at any time.
    Title,
    /// Our trampoline pool (`near_code`): no title thread writes there.
    Pool,
}

/// Whether a write takes a page through read-only (RX) before putting its protection back,
/// so Rosetta, which retranslates a page only when its protection changes, sees code written
/// to a page that was RWX already. Only our own pool pages, and only with the jump lever on:
/// on an RWX title page a title thread writing at that moment would fault, so title pages
/// keep the protection steps they always had (made RWX, written, put back, cache flushed). An
/// RX title page changes protection on the way already.
pub fn flips_through_rx(pages: Pages, was_rwx: bool, lever: bool) -> bool {
    pages == Pages::Pool && was_rwx && lever
}

/// A write that failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WriteError {
    /// Nothing was written (a page could not be made writable).
    Unwritten,
    /// The bytes were written, but a page's protection could not be put back or the
    /// instruction cache flushed: a thread may still run what was there before.
    Unsettled,
}

/// What [`replace_with`] left at a site.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Replaced {
    /// The new bytes.
    New,
    /// The old bytes: a write failed, and what was written is undone.
    Old,
    /// An `int3` before a tail that could be neither finished nor undone.
    Stranded,
}

/// Replaces `old` at `site` with `new` (the same length) by writes in order: first byte
/// `int3`, then the rest, then the first. Between them a thread that runs the site finds
/// the old instruction, one headed by `int3`, or the new one. A failed write is undone the
/// same way round (`int3` first, then the tail, then the first byte), or finished when the
/// tail cannot go back; an `E9` is never written over a tail that is not the new one, and a
/// tail is never rewritten while an `E9` whose flush failed may still run. `old` is a copy
/// taken before the first write, not the live bytes those writes change.
pub fn replace_with(site: usize, old: SiteBytes, new: &[u8], mut write: impl FnMut(usize, &[u8]) -> Result<(), WriteError>) -> Replaced {
    let old = &old[..];
    debug_assert_eq!(old.len(), new.len());
    match write(site, &[0xCC]) {
        Ok(()) => {}
        Err(WriteError::Unwritten) => return Replaced::Old,
        Err(WriteError::Unsettled) => return undo_head(site, old, &mut write),
    }
    if new.len() > 1 {
        match write(site + 1, &new[1..]) {
            Ok(()) => {}
            Err(WriteError::Unwritten) => return undo_head(site, old, &mut write),
            Err(WriteError::Unsettled) => return undo_tail(site, old, new, &mut write),
        }
    }
    match write(site, &new[..1]) {
        Ok(()) => Replaced::New,
        Err(WriteError::Unwritten) => undo_tail(site, old, new, &mut write),
        // whole and new, maybe unseen: the int3 goes back before the tail changes, and
        // when that int3 is not flushed either, the jump may still run: the tail stays
        Err(WriteError::Unsettled) => match write(site, &[0xCC]) {
            Ok(()) => undo_tail(site, old, new, &mut write),
            Err(WriteError::Unwritten) => Replaced::New,
            Err(WriteError::Unsettled) => Replaced::Stranded,
        },
    }
}

/// `int3` at `site` before the new tail: the old tail back, then the old first byte. When
/// the tail cannot go back, the new first byte finishes the new instruction instead.
fn undo_tail(site: usize, old: &[u8], new: &[u8], write: &mut impl FnMut(usize, &[u8]) -> Result<(), WriteError>) -> Replaced {
    if old.len() > 1 && write(site + 1, &old[1..]) == Err(WriteError::Unwritten) {
        return match write(site, &new[..1]) {
            Err(WriteError::Unwritten) => Replaced::Stranded,
            _ => Replaced::New,
        };
    }
    undo_head(site, old, write)
}

/// `int3` at `site` before the old tail: the old first byte back.
fn undo_head(site: usize, old: &[u8], write: &mut impl FnMut(usize, &[u8]) -> Result<(), WriteError>) -> Replaced {
    match write(site, &old[..1]) {
        Err(WriteError::Unwritten) => Replaced::Stranded,
        _ => Replaced::Old,
    }
}

thread_local! {
    /// This thread is in the patcher.
    static INSIDE: Cell<bool> = const { Cell::new(false) };
}

/// This thread in the patcher (its locks held, or about to be). A vectored handler that runs
/// on the same thread meanwhile (a fault in the patcher's own code) cannot enter, rather
/// than wait on a lock its own thread holds.
pub struct Inside(());

impl Inside {
    pub fn enter() -> Option<Self> {
        // lazily: a guard built for a nested entry would clear the outer one's flag on drop
        INSIDE.try_with(|c| !c.replace(true)).unwrap_or(false).then(|| Self(()))
    }
}

impl Drop for Inside {
    fn drop(&mut self) {
        let _ = INSIDE.try_with(|c| c.set(false));
    }
}

// =====================================================================================
// Windows-only glue: process state, executable memory, the patch-once bookkeeping.
// =====================================================================================

#[cfg(windows)]
static BOOK: Mutex<Book> = Mutex::new(Book::new());
#[cfg(windows)]
static STATE: Mutex<crate::near_code::Areas> = Mutex::new(crate::near_code::Areas::new());
#[cfg(windows)]
pub(crate) static PATCHED: AtomicU64 = AtomicU64::new(0);
#[cfg(windows)]
pub(crate) static REFUSED: AtomicU64 = AtomicU64::new(0);
/// SSE4a sites by [`Sse4aOutcome`], in its order.
#[cfg(windows)]
static SSE4A: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The SSE4a site counters, by [`Sse4aOutcome`] in its order.
#[cfg(windows)]
pub(crate) fn sse4a_counts() -> [u64; 4] {
    SSE4A.each_ref().map(|c| c.load(Relaxed))
}

#[cfg(windows)]
fn insertq_jump() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| insertq_jump_lever(std::env::var_os("VICTORY_LOADER_INSERTQ_JUMP").as_deref()))
}

/// The book, with this thread already [`Inside`].
#[cfg(windows)]
fn book() -> std::sync::MutexGuard<'static, Book> {
    BOOK.lock().unwrap_or_else(|e| e.into_inner())
}

/// A trap at `rip` (an illegal instruction there, or a breakpoint just after it) at a site
/// patched or being patched: the new `rip` to run again from. None from inside the patcher.
#[cfg(windows)]
pub(crate) fn retry_at(rip: usize, breakpoint: bool) -> Option<usize> {
    let _inside = Inside::enter()?;
    book().retry_at(rip, breakpoint)
}

/// What the book says of `at`; None from inside the patcher.
#[cfg(windows)]
pub(crate) fn site_state(at: usize) -> Option<SiteState> {
    let _inside = Inside::enter()?;
    Some(book().state(at))
}

/// Writes `bytes` at `at`, each page made writable and put back on its own.
#[cfg(windows)]
fn write(at: usize, bytes: &[u8], pages: Pages) -> Result<(), WriteError> {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // One write at a time: a second writer on the same page would find it writable, keep
    // that as the protection to restore, and fault when the first one restores read-only.
    static WRITING: Mutex<()> = Mutex::new(());
    let _writing = WRITING.lock().unwrap_or_else(|e| e.into_inner());
    let Some(spans) = page_spans(at, bytes.len()) else { return Err(WriteError::Unwritten) };
    // (page piece, its length, its protection before); a write is at most a page, so two
    let mut held = [(0usize, 0usize, 0u32); 2];
    let mut n = 0;
    let put_back = |held: &[(usize, usize, u32)]| {
        let mut ok = true;
        for &(p, len, old) in held {
            // SAFETY: a page piece made writable just now, back to its own protection.
            ok &= unsafe { VirtualProtect(p as *const _, len, old, &mut 0u32) } != 0;
        }
        ok
    };
    for (p, len) in spans {
        let mut old = 0u32;
        // SAFETY: code bytes of a site we decoded, of padding next to it, or of our own
        // trampoline memory, made writable for the write and put back below.
        if n == held.len() || unsafe { VirtualProtect(p as *const _, len, PAGE_EXECUTE_READWRITE, &mut old) } == 0 {
            if !put_back(&held[..n]) {
                // nothing written, but a page before stays writable
                tracing::error!(at = format_args!("{at:#x}"), "a code page made writable for a patch could not be put back");
            }
            return Err(WriteError::Unwritten);
        }
        held[n] = (p, len, old);
        n += 1;
    }
    for (i, &b) in bytes.iter().enumerate() {
        // SAFETY: every page of [at, at + len) is writable now.
        unsafe { std::ptr::write_volatile((at + i) as *mut u8, b) };
    }
    let mut settled = true;
    for &(p, len, old) in &held[..n] {
        if flips_through_rx(pages, old == PAGE_EXECUTE_READWRITE, insertq_jump()) {
            // SAFETY: our own pool page, read-only for a moment.
            settled &= unsafe { VirtualProtect(p as *const _, len, PAGE_EXECUTE_READ, &mut 0u32) } != 0;
        }
    }
    settled &= put_back(&held[..n]);
    // SAFETY: the bytes just written.
    settled &= unsafe { FlushInstructionCache(GetCurrentProcess(), at as *const _, bytes.len()) } != 0;
    if settled { Ok(()) } else { Err(WriteError::Unsettled) }
}

#[cfg(windows)]
fn replace(site: usize, old: SiteBytes, new: &[u8]) -> Replaced {
    replace_with(site, old, new, |at, b| write(at, b, Pages::Title))
}

/// Room for `n` bytes of trampoline within ±2 GiB of `near`: in an area made for code
/// near it before, or in a new one (`near_code`).
#[cfg(windows)]
fn trampoline(near: usize, n: usize) -> Option<usize> {
    STATE.lock().unwrap_or_else(|e| e.into_inner()).take(near, n, area_near)
}

/// A fresh [`crate::near_code::AREA`] bytes of executable memory within reach of `site`,
/// tried a megabyte at a time outwards from it.
#[cfg(windows)]
fn area_near(site: usize) -> Option<usize> {
    use crate::near_code::{AREA, reaches};
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree};
    let base = site & !0xFFFF;
    for k in 1..2048usize {
        for hint in [base.checked_sub(k * AREA), base.checked_add(k * AREA)].into_iter().flatten() {
            // SAFETY: a fresh allocation at a free address or none.
            let p = unsafe { VirtualAlloc(hint as *const _, AREA, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE) } as usize;
            if p == 0 {
                continue;
            }
            if reaches(p, site) {
                return Some(p);
            }
            // SAFETY: our own allocation of just now, not handed out.
            unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
        }
    }
    None
}

/// Takes a padding slot within a short jump of `from_end` ([`padding_in`]) that no site
/// span or slot taken overlaps, under the book's lock.
#[cfg(windows)]
fn take_padding(from_end: usize) -> Option<usize> {
    let lo = from_end.saturating_sub(128);
    let hi = from_end.checked_add(127)?;
    // The window's bytes: only within the site's committed code region.
    if !super::readable(lo, hi - lo + 1) {
        return None;
    }
    // SAFETY: checked readable.
    let w = unsafe { std::slice::from_raw_parts(lo as *const u8, hi - lo + 1) };
    let mut book = book();
    let pad = padding_in(w, lo, from_end, |at| book.pad_free(at))?;
    book.take_pad(pad).then_some(pad)
}

/// Patches the site just emulated, so it does not trap again. `old`: a copy of the bytes of
/// the instruction to replace (for a clzero loop, the whole loop), taken before any write.
#[cfg(windows)]
pub(crate) fn patch(site: usize, what: ConsoleOnly, old: SiteBytes) {
    let Some(_inside) = Inside::enter() else { return };
    let len = old.len();
    if !book().claim(site, len) {
        return;
    }
    let replaced = match what {
        ConsoleOnly::Clwb | ConsoleOnly::Monitorx => replace(site, old, &fill_nop(len)),
        ConsoleOnly::Mwaitx => replace(site, old, &fill_pause(len)),
        ConsoleOnly::Rdpru => replace(site, old, &fill_rdtsc(len)),
        ConsoleOnly::ClzeroLoop { .. } => {
            // the whole 12-byte loop → `jmp` to the same loop with the line zeroed by stores
            // (jumps reach it only at its head: the loop's own `jb`, or code before it)
            let i = old.iter().position(|&b| b == 0x0F).unwrap_or(0);
            let cmp = &old[i + 7..i + 10];
            let t = clzero_loop_body(cmp);
            via_jump(site, old, t)
        }
        ConsoleOnly::Clzero => {
            let a32 = super::decode::clzero_a32(&old, len);
            let t = clzero_body(a32);
            via_padding(site, old, t)
        }
        ConsoleOnly::Rdpid(r) => {
            // the processor number: 0 (any number is a valid answer)
            let t = rdpid_body(r);
            via_padding(site, old, t)
        }
        // SSE4a immediate forms: bit field done by the trampoline; register forms (len/idx
        // taken from an XMM register) stay trapping for now.
        ConsoleOnly::Extrq { .. } | ConsoleOnly::Insertq { .. } => {
            // a stranded padding attempt leaves the site as it is: no jump over it
            let left = Cell::new(Replaced::Old);
            let route = |r: Replaced| {
                left.set(r);
                r == Replaced::New
            };
            let outcome = sse4a_route(what, insertq_jump(), |t| route(via_padding(site, old, t)), |t| left.get() == Replaced::Old && route(via_jump(site, old, t)));
            if let Some(o) = outcome {
                note_sse4a(o, what, site);
            }
            left.get()
        }
        _ => Replaced::Old,
    };
    match replaced {
        Replaced::New => {
            let n = PATCHED.fetch_add(1, Relaxed) + 1;
            if n <= 64 || n.is_power_of_two() {
                tracing::info!(patched = n, instruction = ?what, at = format_args!("{site:#x}"), "a console CPU instruction patched (no trap there any more)");
            }
        }
        Replaced::Old => {
            REFUSED.fetch_add(1, Relaxed);
            // stays trapping: emulated every time, as before
            book().refuse(site, true);
            static WARNED: AtomicU64 = AtomicU64::new(0);
            if WARNED.fetch_add(1, Relaxed) < 16 {
                tracing::warn!(instruction = ?what, at = format_args!("{site:#x}"), "a console CPU instruction left trapping (no room to patch it, or its write failed and was undone)");
            }
        }
        Replaced::Stranded => {
            REFUSED.fetch_add(1, Relaxed);
            book().refuse(site, false);
            tracing::error!(instruction = ?what, at = format_args!("{site:#x}"), "a console CPU instruction's patch failed half way and could not be undone: an int3 is left there");
        }
    }
}

/// Counts an SSE4a site's outcome and logs the counters.
#[cfg(windows)]
fn note_sse4a(outcome: Sse4aOutcome, what: ConsoleOnly, site: usize) {
    let k = Sse4aOutcome::ALL.iter().position(|&o| o == outcome).unwrap_or(0);
    SSE4A[k].fetch_add(1, Relaxed);
    let [pad, jump, reg, no_pool] = sse4a_counts();
    let n = pad + jump + reg + no_pool;
    if n <= 64 || n.is_power_of_two() {
        tracing::info!(
            outcome = ?outcome,
            instruction = ?what,
            at = format_args!("{site:#x}"),
            insertq_patched_pad = pad,
            insertq_patched_jump = jump,
            insertq_left_trapping_reg = reg,
            insertq_left_trapping_no_pool = no_pool,
            "an SSE4a site trapped for the first time"
        );
    }
}

/// `site` → `jmp short pad`; pad → `jmp trampoline`; trampoline = `body`; `jmp site+len`.
#[cfg(windows)]
fn via_padding(site: usize, old: SiteBytes, body: Vec<u8>) -> Replaced {
    let Some(pad) = site.checked_add(2).and_then(take_padding) else { return Replaced::Old };
    let placed = || {
        let tramp = trampoline(site, body.len() + 5)?;
        let image = trampoline_image(&body, tramp, site.checked_add(old.len())?)?;
        let jump = pad_jump(pad, tramp)?;
        let at_site = jmp_short_site(old.len(), site, pad)?;
        write(tramp, &image, Pages::Pool).ok()?; // our own pool memory, never run before
        write(pad, &jump, Pages::Title).ok()?; // padding: never run before the site jumps there
        Some(at_site)
    };
    match placed() {
        Some(at_site) => replace(site, old, &at_site),
        None => {
            // unwritten, or no longer `int3` (a jump nothing reaches): either way free
            book().release_pad(pad);
            Replaced::Old
        }
    }
}

/// `site` (≥ 5 bytes) → `jmp trampoline`; trampoline = `body`; `jmp site+len`.
#[cfg(windows)]
fn via_jump(site: usize, old: SiteBytes, body: Vec<u8>) -> Replaced {
    if old.len() < 5 {
        return Replaced::Old;
    }
    let Some(tramp) = trampoline(site, body.len() + 5) else { return Replaced::Old };
    let Some((at_site, image)) = jump_patch(site, old.len(), tramp, &body) else { return Replaced::Old };
    if write(tramp, &image, Pages::Pool).is_err() {
        return Replaced::Old; // our own pool memory, never run before
    }
    replace(site, old, &at_site)
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced_x86::{Decoder, DecoderOptions, Mnemonic, OpKind, Register};

    /// 32-bit GPR variants: the rdpid trampoline loads a 32-bit immediate (zero-extended).
    const GPR32: [Register; 16] = [
        Register::EAX,
        Register::ECX,
        Register::EDX,
        Register::EBX,
        Register::ESP,
        Register::EBP,
        Register::ESI,
        Register::EDI,
        Register::R8D,
        Register::R9D,
        Register::R10D,
        Register::R11D,
        Register::R12D,
        Register::R13D,
        Register::R14D,
        Register::R15D,
    ];
    const XMM: [Register; 16] = [
        Register::XMM0,
        Register::XMM1,
        Register::XMM2,
        Register::XMM3,
        Register::XMM4,
        Register::XMM5,
        Register::XMM6,
        Register::XMM7,
        Register::XMM8,
        Register::XMM9,
        Register::XMM10,
        Register::XMM11,
        Register::XMM12,
        Register::XMM13,
        Register::XMM14,
        Register::XMM15,
    ];

    fn decode_all(bytes: &[u8]) -> Vec<iced_x86::Instruction> {
        let mut decoder = Decoder::with_ip(64, bytes, 0, DecoderOptions::NONE);
        let ins: Vec<_> = decoder.iter().collect();
        let consumed: usize = ins.iter().map(|i| i.len()).sum();
        assert_eq!(consumed, bytes.len(), "undecoded bytes: {bytes:02x?}");
        ins
    }

    #[test]
    fn fills_are_byte_exact() {
        assert_eq!(fill_nop(3), vec![0x90, 0x90, 0x90]);
        assert_eq!(fill_pause(4), vec![0xF3, 0x90, 0x90, 0x90]);
        assert_eq!(fill_rdtsc(4), vec![0x0F, 0x31, 0x90, 0x90]);
    }

    #[test]
    fn rdpid_body_all_registers() {
        assert_eq!(rdpid_body(0), vec![0xB8, 0, 0, 0, 0]);
        assert_eq!(rdpid_body(7), vec![0xBF, 0, 0, 0, 0]);
        assert_eq!(rdpid_body(8), vec![0x41, 0xB8, 0, 0, 0, 0]);
        assert_eq!(rdpid_body(15), vec![0x41, 0xBF, 0, 0, 0, 0]);
        for r in 0..16u8 {
            let ins = decode_all(&rdpid_body(r));
            assert_eq!(ins.len(), 1, "r{r}");
            assert_eq!(ins[0].mnemonic(), Mnemonic::Mov, "r{r}: {}", ins[0]);
            assert_eq!(ins[0].op_register(0), GPR32[r as usize], "r{r}: {}", ins[0]);
            assert_eq!(ins[0].op_kind(1), OpKind::Immediate32, "r{r}: {}", ins[0]);
            assert_eq!(ins[0].immediate(1), 0, "r{r}: {}", ins[0]);
        }
    }

    #[test]
    fn rel32_range_boundaries() {
        // Exactly i32::MIN / i32::MAX fit; one past either end does not.
        let base = 0x1_0000_0000usize;
        assert_eq!(rel32(base, base + (i32::MAX as usize)), Some(i32::MAX.to_le_bytes()));
        assert_eq!(rel32(base, base - (i32::MIN.unsigned_abs() as usize)), Some(i32::MIN.to_le_bytes()));
        assert_eq!(rel32(base, base + (i32::MAX as usize) + 1), None);
        assert_eq!(rel32(base, base - (i32::MIN.unsigned_abs() as usize) - 1), None);
    }

    #[test]
    fn clzero_body_is_byte_exact() {
        // 64-bit form (no 0x67 prefix).
        assert_eq!(
            clzero_body(false),
            vec![
                0x9C, 0x51, 0x48, 0x89, 0xC1, 0x48, 0x83, 0xE1, 0xC0,
                0x48, 0xC7, 0x01, 0, 0, 0, 0,
                0x48, 0xC7, 0x41, 0x08, 0, 0, 0, 0,
                0x48, 0xC7, 0x41, 0x10, 0, 0, 0, 0,
                0x48, 0xC7, 0x41, 0x18, 0, 0, 0, 0,
                0x48, 0xC7, 0x41, 0x20, 0, 0, 0, 0,
                0x48, 0xC7, 0x41, 0x28, 0, 0, 0, 0,
                0x48, 0xC7, 0x41, 0x30, 0, 0, 0, 0,
                0x48, 0xC7, 0x41, 0x38, 0, 0, 0, 0,
                0x59, 0x9D,
            ]
        );
        // 32-bit form (0x67 address-size prefix at the site): mov ecx, eax = 89 C1.
        assert_eq!(&clzero_body(true)[2..4], &[0x89, 0xC1]);
        assert_eq!(clzero_body(true).len(), clzero_body(false).len() - 1);
    }

    #[test]
    fn clzero_body_decodes_both_address_sizes() {
        for a32 in [false, true] {
            let ins = decode_all(&clzero_body(a32));
            let m: Vec<_> = ins.iter().map(|i| i.mnemonic()).collect();
            assert_eq!(m.first(), Some(&Mnemonic::Pushfq), "{a32}: {m:?}");
            assert_eq!(m.last(), Some(&Mnemonic::Popfq), "{a32}: {m:?}");
            let mov = ins
                .iter()
                .find(|i| i.mnemonic() == Mnemonic::Mov && (i.op_register(0) == Register::ECX || i.op_register(0) == Register::RCX))
                .unwrap();
            if a32 {
                assert_eq!(mov.op_register(0), Register::ECX, "{mov}");
                assert_eq!(mov.op_register(1), Register::EAX, "{mov}");
            } else {
                assert_eq!(mov.op_register(0), Register::RCX, "{mov}");
                assert_eq!(mov.op_register(1), Register::RAX, "{mov}");
            }
        }
    }

    #[test]
    fn clzero_loop_body_is_byte_exact_and_decodes() {
        let body = clzero_loop_body(&[0x4C, 0x39, 0xD0]);
        assert_eq!(
            body,
            vec![
                0x51, 0x48, 0x89, 0xC1, 0x48, 0x83, 0xE1, 0xC0,
                0x48, 0xC7, 0x01, 0, 0, 0, 0,
                0x48, 0xC7, 0x41, 0x08, 0, 0, 0, 0,
                0x48, 0xC7, 0x41, 0x10, 0, 0, 0, 0,
                0x48, 0xC7, 0x41, 0x18, 0, 0, 0, 0,
                0x48, 0xC7, 0x41, 0x20, 0, 0, 0, 0,
                0x48, 0xC7, 0x41, 0x28, 0, 0, 0, 0,
                0x48, 0xC7, 0x41, 0x30, 0, 0, 0, 0,
                0x48, 0xC7, 0x41, 0x38, 0, 0, 0, 0,
                0x59, 0x48, 0x83, 0xC0, 0x40,
                0x4C, 0x39, 0xD0,
                0x72, 0xAF,
            ]
        );
        let ins = decode_all(&body);
        let m: Vec<_> = ins.iter().map(|i| i.mnemonic()).collect();
        assert_eq!(m[0], Mnemonic::Push);
        assert_eq!(m[1], Mnemonic::Mov);
        assert_eq!(m[2], Mnemonic::And);
        assert_eq!(m.iter().filter(|&&x| x == Mnemonic::Mov).count(), 9);
        assert_eq!(*m.last().unwrap(), Mnemonic::Jb);
        let cmp = ins.iter().find(|i| i.mnemonic() == Mnemonic::Cmp).unwrap();
        assert_eq!(cmp.op_register(0), Register::RAX);
        assert_eq!(cmp.op_register(1), Register::R10);
    }

    #[test]
    fn extrq_body_decodes_every_destination() {
        for dst in 0..16u8 {
            let body = extrq_body(dst, 8, 16);
            let ins = decode_all(&body);
            let m: Vec<_> = ins.iter().map(|i| i.mnemonic()).collect();
            assert_eq!(m[0], Mnemonic::Pushfq, "dst{dst}: {ins:?}");
            assert_eq!(*m.last().unwrap(), Mnemonic::Popfq, "dst{dst}: {ins:?}");
            let from = ins.iter().find(|i| i.mnemonic() == Mnemonic::Movq && i.op_register(1) == XMM[dst as usize]);
            assert!(from.is_some(), "dst{dst}: {ins:?}");
            let to = ins.iter().find(|i| i.mnemonic() == Mnemonic::Movq && i.op_register(0) == XMM[dst as usize]);
            assert!(to.is_some(), "dst{dst}: {ins:?}");
        }
        // len = 0 means 64: no mask `and`.
        let body = extrq_body(0, 0, 0);
        let ins = decode_all(&body);
        assert!(ins.iter().all(|i| i.mnemonic() != Mnemonic::And));
    }

    #[test]
    fn insertq_body_decodes_every_register_pair() {
        for dst in 0..16u8 {
            for src in 0..16u8 {
                let body = insertq_body(dst, src, 8, 16);
                let ins = decode_all(&body);
                let m: Vec<_> = ins.iter().map(|i| i.mnemonic()).collect();
                assert_eq!(m[0], Mnemonic::Pushfq, "dst{dst} src{src}: {ins:?}");
                assert_eq!(*m.last().unwrap(), Mnemonic::Popfq, "dst{dst} src{src}: {ins:?}");
                let read_src = ins.iter().find(|i| i.mnemonic() == Mnemonic::Movq && i.op_register(1) == XMM[src as usize]);
                assert!(read_src.is_some(), "dst{dst} src{src}: {ins:?}");
                let to = ins.iter().find(|i| i.mnemonic() == Mnemonic::Movq && i.op_register(0) == XMM[dst as usize]);
                assert!(to.is_some(), "dst{dst} src{src}: {ins:?}");
            }
        }
    }

    #[test]
    fn site_and_pad_jumps_decode() {
        let site = 0x1000usize;
        let tramp = 0x2000usize;
        let ins = decode_all(&jmp_rel_site(6, site, tramp).unwrap());
        assert_eq!(ins[0].mnemonic(), Mnemonic::Jmp);
        assert_eq!(ins[0].op_kind(0), OpKind::NearBranch64);
        assert_eq!(jmp_rel_site(6, site, tramp).unwrap(), vec![0xE9, 0xFB, 0x0F, 0x00, 0x00, 0x90]);

        let pad = 0x1080usize;
        let ins = decode_all(&jmp_short_site(5, site, pad).unwrap());
        assert_eq!(ins[0].mnemonic(), Mnemonic::Jmp);
        assert_eq!(ins[0].op_kind(0), OpKind::NearBranch64);
        assert_eq!(jmp_short_site(5, site, pad).unwrap(), vec![0xEB, 0x7E, 0x90, 0x90, 0x90]);

        let ins = decode_all(&pad_jump(pad, tramp).unwrap());
        assert_eq!(ins[0].mnemonic(), Mnemonic::Jmp);
        assert_eq!(ins[0].op_kind(0), OpKind::NearBranch64);
        assert_eq!(pad_jump(pad, tramp).unwrap(), vec![0xE9, 0x7B, 0x0F, 0x00, 0x00]);
        // out of reach or too short: no bytes rather than a wrong displacement
        assert_eq!(jmp_short_site(5, site, site + 2 + 128), None);
        assert_eq!(jmp_short_site(1, site, pad), None);
        assert_eq!(jmp_rel_site(4, site, tramp), None);
        assert_eq!(jmp_rel_site(6, 0, 1 << 33), None);
    }

    #[test]
    fn trampoline_image_appends_jmp_back() {
        let body = vec![0x9C, 0x9D];
        let img = trampoline_image(&body, 0x1000, 0x1030).unwrap();
        assert_eq!(&img[..2], &body[..]);
        assert_eq!(img[2], 0xE9);
        // rel32 from 0x1000 + 2 + 5 = 0x1007 to 0x1030 = 0x29.
        assert_eq!(&img[3..], &0x29u32.to_le_bytes());
        // Out of rel32 range: None (2^32 ahead does not fit in i32).
        assert!(trampoline_image(&body, 0, 0x1_0000_0000).is_none());
    }

    /// `insertq xmm(dst), xmm(src), len, idx`, with a REX only when a register needs one.
    fn insertq_bytes(dst: u8, src: u8, len: u8, idx: u8) -> Vec<u8> {
        let mut b = vec![0xF2];
        if dst > 7 || src > 7 {
            b.push(0x40 | (dst & 8) >> 1 | (src & 8) >> 3);
        }
        b.extend_from_slice(&[0x0F, 0x78, modrm_reg(dst, src), len, idx]);
        b
    }

    /// Every prefix sequence of up to three bytes the decoder knows, before each SSE4a opcode
    /// and a range of ModRM bytes: an immediate form it accepts is at least 6 bytes, the same
    /// length iced gives, so a 5-byte `jmp rel32` and its NOPs stay inside it. A register form
    /// is never routed to a jump.
    #[test]
    fn sse4a_immediate_forms_hold_a_jump_in_their_own_bytes() {
        let prefixes: Vec<u8> = [0x66, 0xF2, 0xF3, 0x2E, 0x3E, 0x26, 0x36, 0x64, 0x65, 0x67].into_iter().chain(0x40..=0x4F).collect();
        let mut seqs: Vec<Vec<u8>> = vec![vec![]];
        for _ in 0..3 {
            let next: Vec<_> = seqs.iter().filter(|s| s.len() == seqs.last().unwrap().len()).flat_map(|s| prefixes.iter().map(move |&p| [&s[..], &[p]].concat())).collect();
            seqs.extend(next);
        }
        let (mut immediate, mut register) = (0, 0);
        for pre in &seqs {
            for op in [0x78u8, 0x79] {
                for modrm in [0xC0u8, 0xC1, 0xC7, 0xC8, 0xD5, 0xF9, 0xFF] {
                    let code = [&pre[..], &[0x0F, op, modrm, 0x10, 0x08, 0x90]].concat();
                    let Some((what, len)) = super::super::decode::decode(&code) else { continue };
                    let iced = Decoder::with_ip(64, &code, 0, DecoderOptions::NONE).decode();
                    assert_eq!(iced.len(), len, "{code:02x?}: {iced}");
                    match sse4a_immediate_body(what) {
                        Some(body) => {
                            immediate += 1;
                            assert!(len >= 6, "{code:02x?}");
                            assert!(matches!(iced.mnemonic(), Mnemonic::Insertq | Mnemonic::Extrq), "{code:02x?}: {iced}");
                            let (site, _) = jump_patch(0x1000, len, 0x2000, &body).unwrap();
                            assert_eq!(site.len(), len, "{code:02x?}");
                        }
                        None => {
                            register += 1;
                            assert!(matches!(what, ConsoleOnly::Insertq { reg: true, .. } | ConsoleOnly::Extrq { src: Some(_), .. }), "{what:?}");
                            let never = |_| -> bool { panic!("a register form was patched") };
                            assert_eq!(sse4a_route(what, true, never, never), Some(Sse4aOutcome::LeftTrappingReg));
                        }
                    }
                }
            }
        }
        assert!(immediate > 1000 && register > 1000, "{immediate} {register}");
    }

    /// A target `jmp rel32` at `from_end` reaches, as the CPU sign-extends it.
    fn lands(bytes: &[u8], from_end: usize) -> usize {
        assert_eq!(bytes[0], 0xE9);
        from_end.wrapping_add_signed(i32::from_le_bytes(bytes[1..5].try_into().unwrap()) as isize)
    }

    /// Patches a site of `len` bytes at `site` to a trampoline at `tramp`; whether it did.
    /// Where it does, both jumps land where they should.
    fn patches(site: usize, len: usize, tramp: usize, body: &[u8]) -> bool {
        let Some((at_site, image)) = jump_patch(site, len, tramp, body) else { return false };
        assert_eq!(at_site.len(), len);
        assert!(at_site[5..].iter().all(|&b| b == 0x90));
        assert_eq!(lands(&at_site, site + 5), tramp);
        assert_eq!(&image[..body.len()], body);
        assert_eq!(lands(&image[body.len()..], tramp + body.len() + 5), site + len);
        true
    }

    #[test]
    fn jump_patch_reaches_both_ways_or_refuses() {
        let site = 0x7ff6_0000_0000usize;
        let (max, min) = (i32::MAX as i64, i32::MIN as i64);
        let at = |out: i64| (site as i64 + 5 + out) as usize;
        // The jump back spans `k - out` with k = len - body - 10, so the jump out may span
        // [max(MIN, k - MAX), min(MAX, k - MIN)]. With k = -1 both ends are rel32's own.
        assert!(patches(site, 9, at(max), &[]));
        assert!(!patches(site, 9, at(max + 1), &[]));
        assert!(patches(site, 9, at(min), &[]));
        assert!(!patches(site, 9, at(min - 1), &[]));
        for len in [6usize, 7, 8] {
            let body = insertq_body(3, 12, 8, 16);
            let k = len as i64 - body.len() as i64 - 10;
            let (lo, hi) = (min.max(k - max), max.min(k - min));
            for (out, ok) in [(lo, true), (lo - 1, false), (hi, true), (hi + 1, false), (0x1000, true), (-0x1000, true)] {
                assert_eq!(patches(site, len, at(out), &body), ok, "len {len}, out {out:#x}");
            }
        }
        // too short for a jump, and addresses that wrap
        assert!(!patches(site, 4, site + 0x1000, &[]));
        assert!(!patches(usize::MAX - 2, 6, 0x1000, &[]));
    }

    /// Room the near pool hands out anywhere in its areas is in reach of the site both ways,
    /// to the last byte of an area; an area out of reach is never made.
    #[test]
    fn near_pool_room_is_always_in_jump_reach() {
        use crate::near_code::{AREA, Areas, reaches};
        const GIB: usize = 1 << 30;
        let site = 0x1_4000_0000usize;
        let body = insertq_body(15, 0, 0, 0);
        let n = body.len() + 5;
        for base in [site + 2 * GIB - 2 * AREA, site - (2 * GIB - 2 * AREA), site + AREA, site - AREA] {
            assert!(reaches(base, site));
            let mut areas = Areas::new();
            let mut taken = 0;
            while let Some(at) = areas.take(site, n, |_| (taken == 0).then_some(base)) {
                taken += 1;
                assert!(at >= base && at + n <= base + AREA);
                assert!(jump_patch(site, 7, at, &body).is_some(), "{at:#x}");
            }
            assert_eq!(taken, AREA / n.next_multiple_of(16));
        }
        let mut areas = Areas::new();
        assert_eq!(areas.take(site, n, |s| Some(s + 2 * GIB)), None);
        assert_eq!(areas.take(site, n, |s| Some(s - 2 * GIB)), None);
    }

    #[test]
    fn jump_site_decodes_to_the_jump_and_nops() {
        for len in 6..=8 {
            let (at_site, _) = jump_patch(0x10_0000, len, 0x20_0000, &[0x90]).unwrap();
            let ins = decode_all(&at_site);
            assert_eq!(ins[0].mnemonic(), Mnemonic::Jmp);
            assert_eq!(ins[0].near_branch_target(), 0x20_0000 - 0x10_0000);
            assert!(ins[1..].iter().all(|i| i.mnemonic() == Mnemonic::Nop));
            assert_eq!(ins.len(), 1 + len - 5);
        }
    }

    /// Memory of one site, written through [`replace_with`] by a writer that fails as told:
    /// `fail(k)` for the k-th write (from 0). Every state the bytes pass through, and the end.
    /// The old bytes handed over are copied out of that same memory, as `patch` does, so an
    /// undo reading them back from memory would write the `int3` back instead.
    fn replace_failing(old: &[u8], new: &[u8], fail: impl Fn(usize) -> Option<WriteError>) -> (Replaced, Vec<Vec<u8>>) {
        let mut mem = old.to_vec();
        let mut seen = vec![mem.clone()];
        let mut k = 0;
        let r = replace_with(0x1000, SiteBytes::of(&mem).unwrap(), new, |at, bytes| {
            let f = fail(k);
            k += 1;
            if f == Some(WriteError::Unwritten) {
                return Err(WriteError::Unwritten);
            }
            mem[at - 0x1000..at - 0x1000 + bytes.len()].copy_from_slice(bytes);
            seen.push(mem.clone());
            f.map_or(Ok(()), Err)
        });
        (r, seen)
    }

    /// Every state the site's bytes pass through while being replaced is the old
    /// instruction, one headed by `int3`, or the new one.
    #[test]
    fn replacing_a_site_never_shows_a_torn_instruction() {
        let old = insertq_bytes(9, 2, 8, 16);
        let (new, _) = jump_patch(0x1000, old.len(), 0x9000, &[]).unwrap();
        let (r, seen) = replace_failing(&old, &new, |_| None);
        assert_eq!(r, Replaced::New);
        assert_eq!(seen.last(), Some(&new));
        for state in &seen {
            assert!(*state == old || state[0] == 0xCC || *state == new, "{state:02x?}");
        }
    }

    /// A write that fails at step 1 (`int3`), 2 (the tail) or 3 (the first byte), with
    /// nothing written or written but unsettled, and any writes after it failing too or not:
    /// the site ends old, new or (only when the undo itself cannot write) an `int3` before
    /// the old tail or the new one, never torn on the way, and never `E9` over a tail that is
    /// not the new one.
    #[test]
    fn a_failed_write_is_undone_or_finished() {
        let old = insertq_bytes(9, 2, 8, 16);
        let (new, _) = jump_patch(0x1000, old.len(), 0x9000, &[]).unwrap();
        use WriteError::{Unsettled, Unwritten};
        let mut outcomes = std::collections::BTreeSet::new();
        for step in 0..3 {
            for first in [Unwritten, Unsettled] {
                for later in [None, Some(Unwritten), Some(Unsettled)] {
                    let fail = |k: usize| if k == step { Some(first) } else if k > step { later } else { None };
                    let (r, seen) = replace_failing(&old, &new, fail);
                    for state in &seen {
                        assert!(*state == old || state[0] == 0xCC || *state == new, "step {step} {first:?} {later:?}: {state:02x?}");
                    }
                    let end = seen.last().unwrap();
                    match r {
                        Replaced::New => assert_eq!(end, &new, "step {step} {first:?} {later:?}"),
                        Replaced::Old => assert_eq!(end, &old, "step {step} {first:?} {later:?}"),
                        Replaced::Stranded => {
                            assert_eq!(end[0], 0xCC, "step {step} {first:?} {later:?}");
                            assert!(end[1..] == old[1..] || end[1..] == new[1..]);
                        }
                    }
                    // with every later write going through, a failure is always undone
                    if later.is_none() {
                        assert_eq!(r, Replaced::Old, "step {step} {first:?}");
                    }
                    outcomes.insert(format!("{r:?}"));
                }
            }
        }
        assert_eq!(outcomes.len(), 3, "{outcomes:?}");
        // the cases by name: step 1 fails, nothing written: the site is untouched
        let (r, seen) = replace_failing(&old, &new, |k| (k == 0).then_some(Unwritten));
        assert_eq!((r, seen.len()), (Replaced::Old, 1));
        // step 2 fails: the int3 is taken back, the tail never written, no E9 at all
        let (r, seen) = replace_failing(&old, &new, |k| (k == 1).then_some(Unwritten));
        assert_eq!(r, Replaced::Old);
        assert!(seen.iter().all(|m| m[0] != 0xE9));
        // step 3 fails: tail and first byte back
        let (r, seen) = replace_failing(&old, &new, |k| (k == 2).then_some(Unwritten));
        assert_eq!((r, seen.last()), (Replaced::Old, Some(&old)));
        // the tail cannot go back: the new instruction is finished instead
        let (r, seen) = replace_failing(&old, &new, |k| match k {
            2 => Some(Unwritten),
            3 => Some(Unwritten),
            _ => None,
        });
        assert_eq!((r, seen.last()), (Replaced::New, Some(&new)));
        // step 1 written but unsettled: the old first byte goes back, not the int3 now there
        let (r, seen) = replace_failing(&old, &new, |k| (k == 0).then_some(Unsettled));
        assert_eq!((r, seen.last()), (Replaced::Old, Some(&old)));
        // step 3 unsettled and the int3 put back unsettled too: the jump may still run, so
        // the new tail stays under the int3 (stranded), never the old one
        let (r, seen) = replace_failing(&old, &new, |k| matches!(k, 2 | 3).then_some(Unsettled));
        assert_eq!(r, Replaced::Stranded);
        let end = seen.last().unwrap();
        assert_eq!((end[0], &end[1..]), (0xCC, &new[1..]));
        assert_eq!(seen.len(), 5, "no write after the unsettled int3");
    }

    /// Threads trapping at one site together: one patches it, the rest run it again.
    #[test]
    fn one_claim_per_site_among_threads() {
        use std::sync::{Arc, Barrier, Mutex};
        let book = Arc::new(Mutex::new(Book::new()));
        let barrier = Arc::new(Barrier::new(16));
        let claims: Vec<bool> = (0..16)
            .map(|_| {
                let (book, barrier) = (book.clone(), barrier.clone());
                std::thread::spawn(move || {
                    barrier.wait();
                    book.lock().unwrap().claim(0x5000, 6)
                })
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|t| t.join().unwrap())
            .collect();
        assert_eq!(claims.iter().filter(|&&c| c).count(), 1);
        let mut book = book.lock().unwrap();
        assert_eq!(book.state(0x5000), SiteState::Claimed);
        // a stale trap at the site, or its int3 just after it: run the site again
        assert_eq!(book.retry_at(0x5000, false), Some(0x5000));
        assert_eq!(book.retry_at(0x5001, true), Some(0x5000));
        assert_eq!(book.retry_at(0x5001, false), None);
        assert_eq!(book.retry_at(0x6000, true), None);
        assert_eq!(book.retry_at(0, true), None);
        // no claim inside or across another site's span
        assert!(!book.claim(0x5003, 6));
        assert!(!book.claim(0x4FFC, 6));
        assert!(book.claim(0x5006, 6));
        // a refused site is never claimed again, and its traps are emulated; a breakpoint
        // left from before its bytes went back runs it again, unless it is stranded
        assert!(book.claim(0x7000, 6));
        book.refuse(0x7000, true);
        assert_eq!(book.state(0x7000), SiteState::Refused);
        assert!(!book.claim(0x7000, 6));
        assert_eq!(book.retry_at(0x7000, false), None);
        assert_eq!(book.retry_at(0x7001, true), Some(0x7000));
        assert!(book.claim(0x8000, 6));
        book.refuse(0x8000, false);
        assert_eq!(book.retry_at(0x8001, true), None);
        assert!(!book.claim(usize::MAX - 2, 6));
        assert!(!book.claim(0x9000, 0));
    }

    /// Function padding of 4 `int3` right before a site whose first byte a patcher made
    /// `int3` reads as a run of five: that slot is never taken while the site is claimed, nor
    /// after it is patched or refused. Padding clear of it is.
    #[test]
    fn padding_never_takes_an_active_sites_int3() {
        let lo = 0x4000usize;
        // ret; int3 x4; [site: int3 + insertq tail]; ...
        let mut w = vec![0x90u8; 64];
        w[10] = 0xC3;
        w[11..15].fill(0xCC);
        let site = lo + 15;
        let old = insertq_bytes(0, 1, 8, 16);
        w[15..15 + old.len()].copy_from_slice(&old);
        w[15] = 0xCC;
        let from_end = lo + 40;
        // with no book the run of five is found, at the site's own int3
        assert_eq!(padding_in(&w, lo, from_end, |_| true), Some(site - 4));
        let mut book = Book::new();
        assert!(book.claim(site, old.len()));
        assert_eq!(padding_in(&w, lo, from_end, |at| book.pad_free(at)), None);
        assert!(!book.take_pad(site - 4));
        book.refuse(site, true);
        assert!(!book.pad_free(site - 4));
        // real padding: ret, then nine int3 clear of any site
        w[40] = 0xC3;
        w[41..50].fill(0xCC);
        assert_eq!(padding_in(&w, lo, from_end, |at| book.pad_free(at)), Some(lo + 45));
        assert!(book.take_pad(lo + 45));
        assert!(!book.take_pad(lo + 45));
        assert!(!book.claim(lo + 47, 6), "a site over a slot taken");
        book.release_pad(lo + 45);
        assert!(book.take_pad(lo + 45));
    }

    #[test]
    fn writes_are_split_at_each_page() {
        let spans = |at, len| page_spans(at, len).map(|s| s.collect::<Vec<_>>());
        assert_eq!(spans(0x1FFC, 8), Some(vec![(0x1FFC, 4), (0x2000, 4)]));
        assert_eq!(spans(0x2000, 8), Some(vec![(0x2000, 8)]));
        assert_eq!(spans(0x1000, 0x1000), Some(vec![(0x1000, 0x1000)]));
        assert_eq!(spans(0x1FFF, 0x1001), Some(vec![(0x1FFF, 1), (0x2000, 0x1000)]));
        assert_eq!(spans(0x2000, 0), Some(vec![]));
        assert_eq!(spans(usize::MAX - 4, 4), Some(vec![(usize::MAX - 4, 4)]));
        assert_eq!(spans(usize::MAX - 3, 4), None);
        for at in 0x1F00..0x2100usize {
            for len in [1usize, 5, 6, 15, 100] {
                let s = spans(at, len).unwrap();
                assert_eq!(s.first().unwrap().0, at);
                assert_eq!(s.iter().map(|p| p.1).sum::<usize>(), len);
                assert!(s.windows(2).all(|p| p[0].0 + p[0].1 == p[1].0));
                assert!(s.iter().all(|&(p, n)| n > 0 && p / 0x1000 == (p + n - 1) / 0x1000));
            }
        }
    }

    #[test]
    fn only_our_pool_pages_flip_and_only_with_the_lever() {
        for was_rwx in [false, true] {
            for lever in [false, true] {
                assert!(!flips_through_rx(Pages::Title, was_rwx, lever));
                assert_eq!(flips_through_rx(Pages::Pool, was_rwx, lever), was_rwx && lever);
            }
        }
    }

    /// A handler run on a thread inside the patcher does not enter it again; other threads
    /// and the same thread afterwards do.
    #[test]
    fn the_patcher_is_not_entered_twice_on_one_thread() {
        let outer = Inside::enter().unwrap();
        assert!(Inside::enter().is_none());
        // a refused entry leaves the outer one standing
        assert!(Inside::enter().is_none());
        std::thread::spawn(|| assert!(Inside::enter().is_some())).join().unwrap();
        drop(outer);
        assert!(Inside::enter().is_some());
    }

    /// Displacements on full-width addresses: no wrap and no overflow anywhere.
    #[test]
    fn addresses_near_the_top_never_wrap() {
        let top = usize::MAX;
        assert_eq!(rel32(top, 0), None);
        assert_eq!(rel32(0, top), None);
        assert_eq!(rel32(top - 5, top), Some(5i32.to_le_bytes()));
        assert_eq!(rel32(top, top - 0x80), Some((-0x80i32).to_le_bytes()));
        assert_eq!(rel32(top, top - (1usize << 31)), Some(i32::MIN.to_le_bytes()));
        assert_eq!(rel32(top, top - (1usize << 31) - 1), None);
        assert_eq!(jmp_rel_site(6, top - 2, 0x1000), None);
        assert_eq!(jmp_rel_site(6, top - 5, top), Some(vec![0xE9, 0, 0, 0, 0, 0x90]));
        assert_eq!(jmp_short_site(5, top, top), None);
        assert_eq!(jmp_short_site(5, top - 2, top), Some(vec![0xEB, 0, 0x90, 0x90, 0x90]));
        assert_eq!(pad_jump(top - 4, 0), None);
        assert_eq!(trampoline_image(&[0x90; 8], top - 10, top), None);
        assert_eq!(trampoline_image(&[0x90; 8], top - 13, top), Some(vec![0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0xE9, 0, 0, 0, 0]));
        assert_eq!(jump_patch(top - 5, 6, 0x1000, &[]), None);
        assert_eq!(padding_in(&[0xC3, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0x90], top - 6, top, |_| true), Some(top - 5));
    }

    #[test]
    fn the_jump_lever_is_off_unless_one() {
        use std::ffi::OsStr;
        assert!(insertq_jump_lever(Some(OsStr::new("1"))));
        for v in [None, Some(""), Some("0"), Some("true"), Some("11")] {
            assert!(!insertq_jump_lever(v.map(OsStr::new)), "{v:?}");
        }
        // off: the routes are what they were, and the jump is never tried
        let what = ConsoleOnly::Insertq { dst: 0, src: 1, reg: false, len: 8, idx: 16 };
        let never = |_| -> bool { panic!("the jump was tried with the lever off") };
        assert_eq!(sse4a_route(what, false, |_| true, never), Some(Sse4aOutcome::PatchedPad));
        assert_eq!(sse4a_route(what, false, |_| false, never), Some(Sse4aOutcome::LeftTrappingNoPool));
        // on: padding first, the jump only when it has none
        assert_eq!(sse4a_route(what, true, |_| true, never), Some(Sse4aOutcome::PatchedPad));
        assert_eq!(sse4a_route(what, true, |_| false, |_| true), Some(Sse4aOutcome::PatchedJump));
        assert_eq!(sse4a_route(what, true, |_| false, |_| false), Some(Sse4aOutcome::LeftTrappingNoPool));
        assert_eq!(sse4a_route(ConsoleOnly::Rdpru, true, |_| true, |_| true), None);
        // both routes get the same body
        let mut bodies = vec![];
        sse4a_route(what, true, |b| { bodies.push(b); false }, |_| false);
        assert_eq!(bodies, vec![insertq_body(0, 1, 8, 16)]);
    }

    /// The trampolines run on this machine: a site patched with a jump to its trampoline,
    /// against the reference emulation (`decode::insertq` / `extrq`, the high quadword zeroed)
    /// and, on a CPU with SSE4a, the original instruction.
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    mod native {
        use super::*;
        use super::super::super::decode;

        unsafe extern "C" {
            fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
            fn mprotect(addr: *mut u8, len: usize, prot: i32) -> i32;
            fn munmap(addr: *mut u8, len: usize) -> i32;
        }
        const PAGES: usize = 0x2000;
        const TRAMP: usize = 0x1000;

        /// Two pages: the site (then `ret`) at the start, a trampoline at [`TRAMP`].
        struct Code(*mut u8);

        impl Code {
            fn new() -> Self {
                // SAFETY: a fresh private anonymous mapping.
                let p = unsafe { mmap(std::ptr::null_mut(), PAGES, 3, 0x22, -1, 0) };
                assert!(!p.is_null() && p as isize != -1);
                Self(p)
            }

            /// Places `site` and `tramp` and makes the pages executable.
            fn load(&self, site: &[u8], tramp: &[u8]) {
                // SAFETY: our own mapping, made writable, then filled within its length.
                unsafe {
                    assert_eq!(mprotect(self.0, PAGES, 3), 0);
                    std::ptr::write_bytes(self.0, 0xCC, PAGES);
                    std::ptr::copy_nonoverlapping(site.as_ptr(), self.0, site.len());
                    *self.0.add(site.len()) = 0xC3;
                    std::ptr::copy_nonoverlapping(tramp.as_ptr(), self.0.add(TRAMP), tramp.len());
                    assert_eq!(mprotect(self.0, PAGES, 5), 0);
                }
            }

            fn at(&self) -> usize {
                self.0 as usize
            }
        }

        impl Drop for Code {
            fn drop(&mut self) {
                // SAFETY: our own mapping.
                unsafe { munmap(self.0, PAGES) };
            }
        }

        /// The machine state a run keeps: all XMM registers, rax/rcx/rdx and the flags.
        #[derive(Debug, PartialEq, Eq, Clone, Copy)]
        struct State {
            xmm: [u128; 16],
            gpr: [u64; 3],
            flags: u64,
        }

        /// Calls the code at `at` from `start`, the status flags set by `cmp rax, rcx`.
        fn run(at: usize, start: State) -> State {
            let mut xmm = start.xmm;
            let mut g = [start.gpr[0], start.gpr[1], start.gpr[2], 0, 0];
            // SAFETY: `at` is a site that ends in `ret`, with its trampoline jumping back;
            // the call pushes and pops on our stack only; every register it changes is
            // declared.
            unsafe {
                std::arch::asm!(
                    "movdqu xmm0, [{x}]", "movdqu xmm1, [{x} + 16]", "movdqu xmm2, [{x} + 32]", "movdqu xmm3, [{x} + 48]",
                    "movdqu xmm4, [{x} + 64]", "movdqu xmm5, [{x} + 80]", "movdqu xmm6, [{x} + 96]", "movdqu xmm7, [{x} + 112]",
                    "movdqu xmm8, [{x} + 128]", "movdqu xmm9, [{x} + 144]", "movdqu xmm10, [{x} + 160]", "movdqu xmm11, [{x} + 176]",
                    "movdqu xmm12, [{x} + 192]", "movdqu xmm13, [{x} + 208]", "movdqu xmm14, [{x} + 224]", "movdqu xmm15, [{x} + 240]",
                    "mov rax, [{g}]", "mov rcx, [{g} + 8]", "mov rdx, [{g} + 16]",
                    "cmp rax, rcx",
                    "pushfq", "pop qword ptr [{g} + 24]",
                    "call {f}",
                    "pushfq", "pop qword ptr [{g} + 32]",
                    "mov [{g}], rax", "mov [{g} + 8], rcx", "mov [{g} + 16], rdx",
                    "movdqu [{x}], xmm0", "movdqu [{x} + 16], xmm1", "movdqu [{x} + 32], xmm2", "movdqu [{x} + 48], xmm3",
                    "movdqu [{x} + 64], xmm4", "movdqu [{x} + 80], xmm5", "movdqu [{x} + 96], xmm6", "movdqu [{x} + 112], xmm7",
                    "movdqu [{x} + 128], xmm8", "movdqu [{x} + 144], xmm9", "movdqu [{x} + 160], xmm10", "movdqu [{x} + 176], xmm11",
                    "movdqu [{x} + 192], xmm12", "movdqu [{x} + 208], xmm13", "movdqu [{x} + 224], xmm14", "movdqu [{x} + 240], xmm15",
                    x = in(reg) xmm.as_mut_ptr(),
                    g = in(reg) g.as_mut_ptr(),
                    f = in(reg) at,
                    out("rax") _, out("rcx") _, out("rdx") _,
                    out("xmm0") _, out("xmm1") _, out("xmm2") _, out("xmm3") _, out("xmm4") _, out("xmm5") _, out("xmm6") _, out("xmm7") _,
                    out("xmm8") _, out("xmm9") _, out("xmm10") _, out("xmm11") _, out("xmm12") _, out("xmm13") _, out("xmm14") _, out("xmm15") _,
                );
            }
            // the flags the code was entered with, and what it returned with
            assert_eq!(g[3] & 0x8D5, g[4] & 0x8D5, "status flags changed");
            State { xmm, gpr: [g[0], g[1], g[2]], flags: g[4] & 0x8D5 }
        }

        /// What the reference emulation leaves after `code` (one SSE4a immediate form).
        fn reference(code: &[u8], mut s: State) -> State {
            let (what, _) = decode::decode(code).unwrap();
            let lo = |v: u128| v as u64;
            match what {
                ConsoleOnly::Extrq { dst, src: None, len, idx } => s.xmm[dst as usize] = decode::extrq(lo(s.xmm[dst as usize]), len, idx) as u128,
                ConsoleOnly::Insertq { dst, src, reg: false, len, idx } => {
                    s.xmm[dst as usize] = decode::insertq(lo(s.xmm[dst as usize]), lo(s.xmm[src as usize]), len, idx) as u128
                }
                other => panic!("{other:?}"),
            }
            s
        }

        /// `extrq xmm(dst), len, idx`, with a REX only when the register needs one.
        fn extrq_bytes(dst: u8, len: u8, idx: u8) -> Vec<u8> {
            let mut b = vec![0x66];
            if dst > 7 {
                b.push(0x41);
            }
            b.extend_from_slice(&[0x0F, 0x78, modrm_reg(0, dst), len, idx]);
            b
        }

        struct Rng(u64);

        impl Rng {
            fn next(&mut self) -> u64 {
                self.0 ^= self.0 << 13;
                self.0 ^= self.0 >> 7;
                self.0 ^= self.0 << 17;
                self.0
            }

            fn state(&mut self) -> State {
                State {
                    xmm: std::array::from_fn(|_| (self.next() as u128) << 64 | self.next() as u128),
                    gpr: [self.next(), self.next(), self.next()],
                    flags: 0,
                }
            }
        }

        /// Patches `code` the way the loader does (decode, trampoline body, jump in place),
        /// runs it, and checks it against the reference and the CPU.
        fn check(page: &Code, code: &[u8], rng: &mut Rng) {
            let (what, len) = decode::decode(code).unwrap();
            assert_eq!(len, code.len());
            let body = sse4a_immediate_body(what).unwrap();
            let (at_site, image) = jump_patch(page.at(), len, page.at() + TRAMP, &body).unwrap();
            let start = rng.state();
            page.load(&at_site, &image);
            let mut got = run(page.at(), start);
            let mut want = reference(code, start);
            (got.flags, want.flags) = (0, 0);
            assert_eq!(got, want, "{code:02x?}");
            if std::arch::is_x86_feature_detected!("sse4a") {
                page.load(code, &[]);
                let mut cpu = run(page.at(), start);
                cpu.flags = 0;
                assert_eq!(got, cpu, "the CPU differs: {code:02x?}");
            }
        }

        #[test]
        fn trampolines_match_the_reference_and_the_cpu() {
            let page = Code::new();
            let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
            // every length and index (0 is 64; past bit 63 the field is cut), and the
            // immediates' upper bits, which the CPU ignores
            for len in (0..64u8).chain([64, 0x7F, 0xC5, 0xFF]) {
                for idx in (0..64u8).chain([64, 0x95, 0xFF]) {
                    check(&page, &insertq_bytes(0, 1, len, idx), &mut rng);
                    check(&page, &extrq_bytes(2, len, idx), &mut rng);
                }
            }
            // every register pair, the same register as both, REX on either side
            for dst in 0..16u8 {
                for src in 0..16u8 {
                    check(&page, &insertq_bytes(dst, src, 13, 21), &mut rng);
                }
                check(&page, &extrq_bytes(dst, 13, 21), &mut rng);
            }
        }
    }
}
