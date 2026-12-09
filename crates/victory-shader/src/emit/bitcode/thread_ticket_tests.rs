use super::{Bin, Const, Module, Op, Rmw, TypeDef, V, pred};

/// Evaluate lane values from the emitted entry block, in one possible wave order.
pub(in crate::emit) fn entry_values<const N: usize>(
    m: &Module,
    entry: usize,
    waves: &[(u32, Vec<u32>)],
    outputs: [V; N],
    lds_dwords: u32,
) -> Vec<[u32; N]> {
    let mut lds = vec![u32::MAX; lds_dwords as usize];
    let mut synced = false;
    let mut values = vec![Vec::new(); m.insts.len()];
    let read = |values: &[Vec<u32>], value, lane| match value {
        V::Const(i) => {
            let (ty, constant) = &m.consts[i as usize];
            match constant {
                Const::Int(n) if matches!(m.types[ty.0 as usize], TypeDef::Int(1)) => *n as u32 & 1,
                Const::Int(n) => *n as u32,
                c => panic!("unexpected constant {c:?}"),
            }
        }
        V::Inst(i) => values[i as usize][lane],
        _ => panic!("unexpected value {value:?}"),
    };
    let mut lanes = Vec::new();
    for (first_lane, flat_ids) in waves {
        let first = lanes.len();
        let width = flat_ids.len() as u32;
        lanes.extend(flat_ids.iter().enumerate().map(|(rank, &flat)| {
            let rank = rank as u32;
            (first, rank, first_lane + rank, flat, width)
        }));
    }
    for &i in &m.blocks[entry].body {
        values[i as usize] = lanes
            .iter()
            .enumerate()
            .map(|(lane, &(first, rank, lane_index, flat, width))| {
                let arg = |v| read(&values, v, lane);
                match &m.insts[i as usize].op {
                    Op::Bin(op, a, b) => match (op, arg(*a), arg(*b)) {
                        (Bin::Add, a, b) => a.wrapping_add(b),
                        (Bin::And, a, b) => a & b,
                        (Bin::Or, a, b) => a | b,
                        (Bin::Xor, a, b) => a ^ b,
                        (Bin::Shl, a, b) => a << b,
                        (Bin::LShr, a, b) => a >> b,
                        (Bin::UDiv, a, b) => a / b,
                        (Bin::URem, a, b) => a % b,
                        _ => panic!("unexpected binary operation {op:?}"),
                    },
                    Op::Cmp(pred::EQ, a, b) => u32::from(arg(*a) == arg(*b)),
                    Op::Cmp(pred::NE, a, b) => u32::from(arg(*a) != arg(*b)),
                    Op::Cmp(pred::IULT, a, b) => u32::from(arg(*a) < arg(*b)),
                    Op::Cmp(pred::IUGT, a, b) => u32::from(arg(*a) > arg(*b)),
                    Op::Extract(value, 0) => arg(*value),
                    Op::Select(c, a, b) => arg(if arg(*c) != 0 { *a } else { *b }),
                    Op::Gep(_, V::Global(_), indices) => arg(indices[1]),
                    Op::Store(p, v) => { lds[arg(*p) as usize] = arg(*v); 0 }
                    Op::AtomicRmw(Rmw::Xchg, p, v) => {
                        std::mem::replace(&mut lds[arg(*p) as usize], arg(*v))
                    }
                    Op::AtomicRmw(Rmw::Add, p, v) => {
                        assert!(
                            synced,
                            "the reservation needs a group barrier after initialisation"
                        );
                        let slot = &mut lds[arg(*p) as usize];
                        std::mem::replace(slot, slot.wrapping_add(arg(*v)))
                    }
                    Op::Call(f, args) => match m.funcs[*f as usize].name.as_str() {
                        "dx.op.barrier" => {
                            assert_eq!(arg(args[1]), 9, "group sync and LDS fence");
                            synced = true;
                            0
                        }
                        "dx.op.flattenedThreadIdInGroup.i32" => flat,
                        "dx.op.waveGetLaneIndex" => lane_index,
                        "dx.op.waveActiveOp.i32" => width * arg(args[1]),
                        "dx.op.wavePrefixOp.i32" => rank * arg(args[1]),
                        "dx.op.waveReadLaneFirst.i32" => read(&values, args[1], first),
                        "dx.op.waveReadLaneAt.i32" => {
                            let source = arg(args[2]);
                            assert!(source < width);
                            read(&values, args[1], first + source as usize)
                        }
                        "dx.op.waveActiveBallot" => (0..width)
                            .map(|bit| read(&values, args[1], first + bit as usize) << bit)
                            .fold(0, |a, b| a | b),
                        "dx.op.waveAnyTrue" => u32::from(
                            (0..width).any(|src| read(&values, args[1], first + src as usize) != 0),
                        ),
                        "dx.op.waveAllTrue" => u32::from(
                            (0..width).all(|src| read(&values, args[1], first + src as usize) != 0),
                        ),
                        name => panic!("unexpected call {name}"),
                    },
                    op => panic!("unexpected instruction {op:?}"),
                }
            })
            .collect();
    }
    (0..lanes.len())
        .map(|lane| outputs.map(|v| read(&values, v, lane)))
        .collect()
}
