//! Random IR programs for tests that compare two implementations of an
//! analysis: blocks, phis and instructions wired at random over a small
//! pool of values, so values meet often (several readers, phis of phis,
//! cycles). The instructions are copies of decoded `templates` whose reads
//! and writes are rewired; the programs need not be SSA nor executable.

use super::{Block, EXEC, Exit, Inst, Phi, Program, Reg, VCC, Value};

/// xorshift64*: a fixed sequence per seed.
pub(crate) struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// A number below `n` (> 0).
    pub fn below(&mut self, n: usize) -> usize {
        (self.next() >> 33) as usize % n
    }
}

/// The program of the instruction `words` (wave32 unless `wave64`).
pub(crate) fn decode(words: &[u32], wave64: bool) -> Program {
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    super::build(&code, wave64, 16).expect("ir::build")
}

/// A register of the few the random programs use: VGPRs, SGPRs, EXEC and VCC.
fn reg(rng: &mut Rng) -> Reg {
    match rng.below(8) {
        0..=2 => Reg::V(rng.below(4) as u8),
        3..=4 => Reg::S(rng.below(4) as u8),
        5 => Reg::S(EXEC + rng.below(2) as u8),
        6 => Reg::S(VCC),
        _ => Reg::Scc,
    }
}

/// A random program of up to `max_blocks` blocks over `values` values,
/// its instructions copies of `templates`. A read keeps its template's
/// register most of the time (so it stays an operand), a write's register
/// is drawn anew half of the time.
pub(crate) fn program(
    rng: &mut Rng,
    templates: &[Inst],
    wave64: bool,
    max_blocks: usize,
    values: u32,
) -> Program {
    let n = 1 + rng.below(max_blocks);
    let value = |rng: &mut Rng| Value(rng.below(values as usize) as u32);
    let blocks = (0..n)
        .map(|_| {
            let preds: Vec<usize> = (0..rng.below(4)).map(|_| rng.below(n)).collect();
            let phis = (0..rng.below(4))
                .map(|_| Phi {
                    reg: reg(rng),
                    value: value(rng),
                    args: (0..preds.len().max(1)).map(|_| value(rng)).collect(),
                })
                .collect();
            let insts = (0..rng.below(7))
                .map(|_| {
                    let mut i = templates[rng.below(templates.len())].clone();
                    for r in &mut i.reads {
                        if rng.below(8) == 0 {
                            r.0 = reg(rng);
                        }
                        r.1 = value(rng);
                    }
                    for w in &mut i.writes {
                        if rng.below(2) == 0 {
                            w.0 = reg(rng);
                        }
                        w.1 = value(rng);
                    }
                    i
                })
                .collect();
            let exit = match rng.below(3) {
                0 => Exit::End,
                1 => Exit::Jump(rng.below(n)),
                _ => Exit::Branch {
                    taken: rng.below(n),
                    not_taken: rng.below(n),
                },
            };
            Block {
                offset: 0,
                preds,
                phis,
                insts,
                exit,
            }
        })
        .collect();
    Program {
        wave64,
        vgprs: 16,
        blocks,
        inputs: Vec::new(),
    }
}
