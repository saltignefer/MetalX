//! A sampler's LOD bias in samples with explicit gradients, a child module
//! so it shares the emitter's state.
//!
//! The console adds its sampler's LOD bias (S# word 2, bits 0-13, signed
//! 5.8) to every sample's level. Metal Shader Converter adds a sampler's
//! bias (the descriptor's metadata, or a static sampler's `MipLODBias`) to
//! Sample, SampleBias, SampleLevel and SampleCmp, but not to SampleGrad,
//! whose Metal form takes no bias: so the shader scales both gradients by
//! 2^bias there, which raises the level they select by the bias, isotropic
//! or anisotropic (as MetalVI-upstream mandy's `--explicit-lod-bias` does).
//! Only where the host leaves it out ([`super::super::shader::host_sampler_bias`]):
//! a D3D12 host adds the bias to SampleGrad itself.
//!
//! An immediate sampler's bias folds to a constant (0 adds nothing); a
//! sampler the program picks from the heap has its bias read from the
//! host's sampler heap ([`SLOT_SAMPLER_HEAP`]) at the index of its handle.
//!
//! shortcut: SampleCmpLevelZero, the other sample without the bias, keeps
//! level 0. A bias of 0 or below gives level 0 anyway (the level is clamped
//! at 0), and SM 6.6 has no comparison sample at a chosen level. In the
//! title's 25,889 programs every SampleCmpLevelZero (3,685 programs) takes
//! an immediate sampler with bias 0.

use super::super::bitcode::{Attr, Bin, Cast, V, pred};
use super::super::sampler;
use super::super::shader::{
    SAMPLER_BIAS_OFFSET, SAMPLER_ENTRY_BYTES, SLOT_SAMPLER_HEAP, SLOT_STRIDES_COUNT, VIEW_MIN_LOD_STEPS,
    host_sampler_bias,
};
use super::Lower;
use crate::resource::Source;

/// The bias range of the console's sampler (signed 5.8), which also keeps
/// a read of an entry that holds no sampler finite.
const BIAS_MIN: f32 = -32.0;
const BIAS_MAX: f32 = 8191.0 / 256.0;

impl Lower<'_> {
    /// The clamp operand of a sample on texture handle `h` with the
    /// instruction's clamp `cl` (`_cl`), under `VICTORY_SHADER_SAMPLE_VIEW_MIN_LOD=1`
    /// ([`sample_view_min_lod`]): `max(cl, view)`, `view` the SRV's
    /// `ResourceMinLODClamp` (or finest filled level) from the view table
    /// (`view_min_lod`). `None` with the switch off: the operand stays as it was.
    ///
    /// D3D12 bounds every sample by the view's clamp. Metal Shader Converter
    /// reads the descriptor's (`IRCompatibilityFlagTextureMinLODClamp`) only
    /// where the DXIL op has no clamp of its own to pass: on `sample` and
    /// `sampleBias` its Metal `sample` gets the operand, 0 when undefined, so
    /// levels under the view's clamp were read (W12-139 `#26` BC7 blocks).
    /// Passing it here bounds the level as D3D12 does and binds the view's
    /// levels unchanged, so `SampleLevel`, `Load` and `GetDimensions` read
    /// the levels they name (no sliced view; W12-160b).
    pub(super) fn view_clamp(&mut self, h: V, cl: Option<V>) -> Option<V> {
        if !sample_view_min_lod() || !self.s.texture_index.contains_key(&h) {
            return None;
        }
        let cl = cl.unwrap_or_else(|| self.s.m.f32(0));
        Some(self.view_min_lod(h, cl))
    }

    /// The level operand of a `sampleLevel` that stands in for an implicit
    /// sample (a cube with gradients, or no derivatives outside a fragment)
    /// on texture `h` with sampler `src` (handle `sampler`), under
    /// [`sample_view_min_lod`]: `max(lod, floor - bias)`, `floor` the
    /// [`Self::view_clamp`] of `cl` and `bias` the sampler's LOD bias. The host
    /// adds that bias to `sampleLevel` and then applies the descriptor's
    /// minimum (MSC; direct MSL's `level(fmax(lod + bias, vm_ml))`), so the
    /// level read is D3D's `max(lod + bias, floor)`; a floor taken before the
    /// bias would read `floor + bias`. `None` with the switch off.
    ///
    /// shortcut: a sampler the program picks from the heap has its bias read
    /// only where the host binds the sampler heap ([`host_sampler_bias`]);
    /// elsewhere its bias is taken as 0.
    pub(super) fn view_level(&mut self, h: V, src: &Source, sampler: V, cl: Option<V>, lod: V) -> Option<V> {
        let floor = self.view_clamp(h, cl)?;
        let floor = match self.sampler_bias(src, sampler, true) {
            Some(bias) => self.s.m.bin(self.cur, Bin::Sub, floor, bias),
            None => floor,
        };
        Some(self.binary(35, lod, floor)) // FMax
    }

    /// `max(lod, view)`, `view` the minimum LOD the view table holds for
    /// texture handle `h` (`lod` for a handle with no heap index).
    pub(super) fn view_min_lod(&mut self, h: V, lod: V) -> V {
        match self.view_floor(h) {
            Some(floor) => self.binary(35, lod, floor), // FMax
            None => lod,
        }
    }

    /// The view table's minimum LOD of texture handle `h` in mips. The table
    /// holds [`SLOT_STRIDES_COUNT`] of them; a heap index at or past that
    /// (Metal takes larger heaps, whose upper slots the host leaves out of the
    /// table) gives 0, not the floor of the last slot's texture. That check is
    /// made only under [`sample_view_min_lod`]; off, the index is clamped to
    /// the last slot as before.
    fn view_floor(&mut self, h: V) -> Option<V> {
        let &index = self.s.texture_index.get(&h)?;
        let c = self.cur;
        let slot = self.clamp_view_word_index(index);
        let base = self.s.m.i32(SLOT_STRIDES_COUNT);
        let at = self.s.m.bin(c, Bin::Add, base, slot);
        let word = self.view_word(at);
        let q = self.s.m.cast(c, Cast::UiToFp, word, self.s.t.f32);
        let step = self.s.m.f32((1.0 / VIEW_MIN_LOD_STEPS as f32).to_bits());
        let floor = self.s.m.bin(c, Bin::Mul, q, step);
        if !sample_view_min_lod() {
            // Off, the explicit levels keep their DXIL as before W12-160b.
            return Some(floor);
        }
        let cap = self.s.m.i32(SLOT_STRIDES_COUNT);
        let inside = self.s.m.cmp(c, pred::IULT, index, cap);
        let zero = self.s.m.f32(0);
        Some(self.s.m.select(c, inside, floor, zero))
    }

    /// The LOD bias of the sampler `src` names (heap handle `sampler`) that
    /// the host leaves out of a sample with explicit gradients; `None`
    /// when there is none to add.
    pub(super) fn grad_sampler_bias(&mut self, src: &Source, sampler: V) -> Option<V> {
        self.sampler_bias(src, sampler, false)
    }

    /// The LOD bias of the sampler `src` names (heap handle `sampler`);
    /// `None` when it is 0 or unknown. An immediate sampler's is known on any
    /// host with `immediate`; a heap sampler's is read where the host binds
    /// the sampler heap ([`host_sampler_bias`]).
    fn sampler_bias(&mut self, src: &Source, sampler: V, immediate: bool) -> Option<V> {
        if !host_sampler_bias() && !(immediate && matches!(src, Source::Constant(_))) {
            return None;
        }
        if let Source::Constant(words) = src {
            let bias = sampler::lod_bias(*words.get(2)?);
            return (bias != 0.0).then(|| self.s.m.f32(bias.to_bits()));
        }
        let &index = self.s.sampler_index.get(&sampler)?;
        let key = (self.cur, sampler);
        if let Some(&bias) = self.s.sampler_bias.get(&key) {
            return Some(bias);
        }
        let c = self.cur;
        let stride = self.s.m.i32(SAMPLER_ENTRY_BYTES);
        let at = self.s.m.bin(c, Bin::Mul, index, stride);
        let offset = self.s.m.i32(SAMPLER_BIAS_OFFSET);
        let at = self.s.m.bin(c, Bin::Add, at, offset);
        let h = self.s.root_srv_handle(SLOT_SAMPLER_HEAP);
        let iu = self.s.m.undef(self.s.t.i32);
        let mask = self.s.m.i8(1);
        let align = self.s.m.i32(4);
        let r = self.s.op(c, "rawBufferLoad.f32", Attr::ReadOnly, self.s.t.res_ret, 139, &[h, at, iu, mask, align]);
        let bias = self.s.m.extract(c, r, 0);
        let low = self.s.m.f32(BIAS_MIN.to_bits());
        let bias = self.binary(35, bias, low); // FMax (a NaN gives the minimum)
        let high = self.s.m.f32(BIAS_MAX.to_bits());
        let bias = self.binary(36, bias, high); // FMin
        self.s.sampler_bias.insert(key, bias);
        Some(bias)
    }

    /// Scales the first `n` of each of the two gradients in `g` (x at 0,
    /// y at 3) by 2^bias of the sampler `src` names (handle `sampler`).
    pub(super) fn bias_gradients(&mut self, src: &Source, sampler: V, g: &mut [V], n: usize) {
        let Some(bias) = self.grad_sampler_bias(src, sampler) else {
            return;
        };
        let scale = self.unary(21, bias); // exp2
        for k in (0..n).chain(3..3 + n) {
            g[k] = self.s.m.bin(self.cur, Bin::Mul, g[k], scale);
        }
    }

    /// The sum of two biases, either of which may be absent.
    pub(super) fn add_bias(&mut self, a: Option<V>, b: Option<V>) -> Option<V> {
        match (a, b) {
            (Some(a), Some(b)) => Some(self.s.m.bin(self.cur, Bin::Add, a, b)),
            (x, None) | (None, x) => x,
        }
    }

    /// Derivatives in a lane branch may read an inactive neighbor. Each SM 6.6
    /// quad occupies four aligned bits in the ballot, even in a 64-lane wave.
    pub(super) fn complete_sample_quad(&mut self, lane: V) -> V {
        let c = self.cur;
        let i32t = self.s.t.i32;
        let four = self.s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
        let on = self.dispatched.unwrap_or_else(|| self.s.m.bool(true));
        let ballot = self.s.op(c, "waveActiveBallot", Attr::NoUnwind, four, 116, &[on]);
        let mut word = self.s.m.extract(c, ballot, 0);
        for i in 1..self.s.wave_size.unwrap_or(128).div_ceil(32) {
            let next = self.s.m.extract(c, ballot, i);
            let start = self.s.m.i32(32 * i);
            let above = self.s.m.cmp(c, pred::IUGE, lane, start);
            word = self.s.m.select(c, above, next, word);
        }
        let base_mask = self.s.m.i32(28);
        let shift = self.s.m.bin(c, Bin::And, lane, base_mask);
        let nibble = self.s.m.i32(15);
        let bits = self.s.m.bin(c, Bin::Shl, nibble, shift);
        let active = self.s.m.bin(c, Bin::And, word, bits);
        self.s.m.cmp(c, pred::EQ, active, bits)
    }
}

/// Whether implicit and gradient samples take the view's minimum LOD as
/// their clamp operand (`VICTORY_SHADER_SAMPLE_VIEW_MIN_LOD=1`, W12-160b;
/// default off, [`crate::emit::sample_view_min_lod_for`]). Read once. Part
/// of the translation: `victory-gpu`'s shader cache hashes the switch.
pub(in crate::emit) fn sample_view_min_lod() -> bool {
    // Tests ignore the environment: off unless a test sets it.
    #[cfg(test)]
    {
        TEST_SAMPLE_VIEW_MIN_LOD.get().unwrap_or(false)
    }
    #[cfg(not(test))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            crate::emit::sample_view_min_lod_for(std::env::var("VICTORY_SHADER_SAMPLE_VIEW_MIN_LOD").ok().as_deref())
        })
    }
}

#[cfg(test)]
thread_local! {
    pub(in crate::emit) static TEST_SAMPLE_VIEW_MIN_LOD: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}
