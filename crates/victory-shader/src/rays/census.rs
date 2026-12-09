//! Which of a program's node tests the ray-query lift takes, and why it
//! leaves the others: what is known of a site before it is lowered (the
//! instruction's form, its descriptor, the stage). The lowering adds what it
//! alone knows (the lane form a console wave64 program runs in) and reports
//! both ([`crate::emit::last_rt_lift`]).

use super::abi;
use crate::gfx10::{Fields, Operand};
use crate::ir::Program;
use crate::native::HwStage;
use crate::resource::{BvhNodes, Resources, Site};

/// A node test the lift takes, or why not.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    Lift,
    Refuse(&'static str),
}

pub const NOT_COMPUTE: &str = "a node test outside a compute program";
pub const OPERANDS: &str =
    "a node test not of 12 (64-bit) or 11 (32-bit) address VGPRs, a 4-dword result, 128-bit descriptor";
pub const NARROW: &str =
    "a node test with 16-bit operands, a partial result or texture fault flags";
pub const HOST_RESOURCE: &str = "a node test of a host resource, not title memory";
pub const DESCRIPTOR: &str = "a node test whose descriptor is not the title's constant one";

/// Each node test of `p`, with the machine offset of its instruction.
pub fn sites(p: &Program, res: &Resources, stage: HwStage) -> Vec<(Site, usize, Verdict)> {
    let mut out = Vec::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            if inst.name().starts_with("image_bvh") {
                out.push(((b, i), inst.machine.offset, verdict(p, res, stage, (b, i))));
            }
        }
    }
    out
}

/// Whether the node test at `site` is of the 32-bit form, the
/// wave-coherent ("Shared") family's: its node is relative to a base the
/// program computes (descriptor dword 0), and the wave walks the top level
/// together, one node for the wave (`emit/rayquery.rs`, the instance
/// election).
pub fn shared(p: &Program, site: Site) -> bool {
    p.blocks[site.0].insts[site.1].name() == "image_bvh_intersect_ray"
}

/// Whether the lift takes the node test at `site` ([`Verdict`]).
pub fn verdict(p: &Program, res: &Resources, stage: HwStage, site: Site) -> Verdict {
    let inst = &p.blocks[site.0].insts[site.1];
    let shared = shared(p, site);
    if stage != HwStage::Cs {
        return Verdict::Refuse(NOT_COMPUTE);
    }
    let Fields::Image {
        data,
        addr,
        rsrc,
        dmask,
        r128,
        a16,
        d16,
        tfe,
        lwe,
        ..
    } = &inst.fields
    else {
        return Verdict::Refuse(OPERANDS);
    };
    if *a16 || *d16 || *tfe || *lwe || *dmask != 0xf {
        return Verdict::Refuse(NARROW);
    }
    let dwords: u8 = addr
        .iter()
        .map(|a| match *a {
            Operand::Vector { dwords, .. } => dwords,
            _ => 0,
        })
        .sum();
    let result = matches!(*data, Operand::Vector { dwords: 4, .. });
    let descriptor = matches!(*rsrc, Operand::Scalar { dwords: 4, .. });
    if dwords != if shared { 11 } else { 12 }
        || addr.iter().any(|a| !matches!(a, Operand::Vector { .. }))
        || !result
        || !descriptor
        || !*r128
    {
        return Verdict::Refuse(OPERANDS);
    }
    match res.bvh.iter().find(|n| n.0 == site).map(|n| n.1) {
        Some(BvhNodes::Memory { .. }) => {}
        _ => return Verdict::Refuse(HOST_RESOURCE),
    }
    // The 64-bit form's node is absolute (dword 0 is 0); the 32-bit form's
    // base is the structure's, which the program computes (the top level's
    // address, an instance's bottom level).
    let words = res.bvh_words.iter().find(|w| w.0 == site).map(|w| w.1);
    let ours = match words {
        Some([w0, rest @ ..]) => {
            rest == [abi::DESCRIPTOR[1], abi::DESCRIPTOR[2], abi::DESCRIPTOR[3]].map(Some)
                && (shared || w0 == Some(abi::DESCRIPTOR[0]))
        }
        None => false,
    };
    if !ours {
        return Verdict::Refuse(DESCRIPTOR);
    }
    Verdict::Lift
}

/// Whether some node test of `p` is lifted: the program's title-memory loads
/// may then read a candidate's triangle node.
pub fn any_lifted(p: &Program, res: &Resources, stage: HwStage) -> bool {
    sites(p, res, stage).iter().any(|s| s.2 == Verdict::Lift)
}
