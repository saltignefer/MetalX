//! The structure image contract ([`super::abi`]) and the lifted node test's
//! protocol on the CPU: the title's traversal loops, per-lane (Mixed) and
//! wave-coherent (Shared: one node and one instance for the wave, its
//! popularity order, the lane masks on its stack), walked with the lifted
//! node test's answers from a model of the hardware's ray query (candidates
//! in any order, nearer ones only after a commit; on the opaque path the
//! opaque triangles committed by the hardware itself), against the hit the
//! title would find over every triangle with its own judgment. The DXIL the
//! emitter makes of the same steps is `emit/rayquery.rs`; it cannot run here.

use crate::fxhash::FxHashMap;

use super::abi::{
    self, IMAGE_ROOT, INSTANCE_BASE, INSTANCE_STRIDE, MARK_POINTER, ROOT_POINTER, STUB, STUB_MAGIC,
    TRIANGLE, TRIANGLE_POINTER,
};
use crate::bvh::{self, NONE, Ray};

/// A node pointer's node: `(pointer >> 3) << 6` from the image (the 64-bit
/// form adds the image's address `>> 3` to the pointer).
fn node(image: u64, pointer: u32) -> (u64, u32) {
    let absolute = (image >> 3) + u64::from(pointer);
    ((absolute >> 3) << 6, (absolute & 7) as u32)
}

#[test]
fn the_image_pointers_name_the_contract_bytes() {
    let image = 0x12_3456_7800u64;
    assert_eq!(ROOT_POINTER, 0x25);
    assert_eq!(node(image, ROOT_POINTER), (image + 0x100, 5));
    // The mark: the root under the 16-bit box kind.
    assert_eq!(node(image, MARK_POINTER), (image + 0x100, 4));
    // The candidate's triangle node: 64 bytes into the root box, the
    // node's first triangle. Its metadata bytes 48..64 are root box bytes
    // 112..128, which the box test never reads.
    assert_eq!(
        node(image, TRIANGLE_POINTER),
        (image + u64::from(TRIANGLE), 0)
    );
    assert_eq!(TRIANGLE - IMAGE_ROOT + 48, 112);
    for i in [0, 1, 2, 4095, 5999] {
        let at = image + u64::from(INSTANCE_BASE + INSTANCE_STRIDE * i);
        assert_eq!(node(image, abi::instance_pointer(i)), (at, 6));
        // The title's stack keeps 29 bits of a pointer.
        assert!(abi::instance_pointer(i) < 1 << 29);
    }
    assert_eq!(STUB_MAGIC.to_le_bytes(), *b"VRT1");
    assert_eq!(abi::STUB_SLOT, STUB + 4);
    // C5: a candidate is not opaque (the title judges it), the hit the
    // query committed itself is.
    assert_eq!(
        abi::triangle_dwords(5, 77, false),
        [5 << 8, 77, u32::MAX, 0x89]
    );
    assert_eq!(
        abi::triangle_dwords(5, 77, true),
        [5 << 8 | 1, 77, u32::MAX, 0x89]
    );
    // The wave-coherent top level's children: the root box's first 16 bytes.
    assert_eq!(abi::IMAGE_CHILDREN, IMAGE_ROOT..IMAGE_ROOT + 16);
    // A given triangle node's address is above every other state.
    const {
        assert!(TRIANGLE > abi::GIVEN_ABOVE);
        assert!(abi::DONE < abi::WAITS && abi::WAITS < abi::ELECTED && abi::ELECTED <= abi::GIVEN_ABOVE);
    }
}

/// The C3 header of an image, as dwords (the host writes the rest zero):
/// dword 0 the version and flags, 3 the count of elements, 12 the root.
fn header(count: u32) -> [u32; 16] {
    let mut h = [0; 16];
    (h[0], h[3], h[12]) = (6, count, ROOT_POINTER);
    h
}

/// The title's bottom-level restart once its short stack is empty: the
/// parent of the last node, at dword `(node >> 3) - (([+52] >> 6) - ([+56] >> 2))`
/// of the structure; a parent below 1 ends the walk.
fn restart_parent(image: &[u32], node: u32) -> i32 {
    let off = (image[13] >> 6).wrapping_sub(image[14] >> 2);
    let at = (node >> 3).wrapping_sub(off) as usize;
    image.get(at).map_or(1, |&w| w as i32)
}

#[test]
fn blas_restart_reads_no_parent() {
    // A bottom-level image: the header, the stub, the root box (empty
    // children), whatever the given triangle node holds (nothing: the
    // loads of it are the query's).
    for count in [0, 1, 7, 4096, u32::MAX] {
        let mut image = vec![0u32; (abi::INSTANCE_BASE / 4) as usize];
        image[..16].copy_from_slice(&header(count));
        image[(STUB / 4) as usize] = STUB_MAGIC;
        for k in 0..4 {
            image[(IMAGE_ROOT / 4) as usize + k] = NONE;
        }
        // Every node the lifted test leaves the title at in a bottom level.
        for node in [ROOT_POINTER, TRIANGLE_POINTER, MARK_POINTER] {
            assert!(restart_parent(&image, node) < 1, "count {count}, node {node:#x}");
        }
    }
}

/// A small deterministic generator.
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
    fn unit(&mut self) -> f32 {
        self.next() as f32 / (1u64 << 31) as f32
    }
    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.unit()
    }
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[test]
fn candidate_dwords_give_the_title_the_query_hit_as_the_console_test_does() {
    let mut r = Lcg(7);
    let mut hits = 0;
    for _ in 0..20000 {
        let p: [[f32; 3]; 3] =
            std::array::from_fn(|_| [r.range(-1.0, 1.0), r.range(-1.0, 1.0), r.range(2.0, 6.0)]);
        let ray = Ray::new(
            [r.range(-0.3, 0.3), r.range(-0.3, 0.3), 0.0],
            [r.range(-0.3, 0.3), r.range(-0.3, 0.3), 1.0],
            100.0,
        );
        let [num, den, i, j] = bvh::triangle(&p, &ray);
        if num == f32::INFINITY {
            continue;
        }
        hits += 1;
        // The query's view of the same hit: distance, weights of the
        // second and third vertex, facing.
        let (t, u, v, front) = (num / den, i / den, j / den, den > 0.0);
        // The console's facing is DXR's: clockwise seen from the origin in
        // a left-handed system, i.e. the right-handed normal (p1 - p0) x
        // (p2 - p0) points back along the ray.
        let (e1, e2) = (sub(p[1], p[0]), sub(p[2], p[0]));
        let n = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        let facing = n[0] * ray.direction[0] + n[1] * ray.direction[1] + n[2] * ray.direction[2];
        if facing.abs() > 1e-3 {
            assert_eq!(front, facing < 0.0, "{p:?}");
        }
        // The weights are the hit point's.
        let at: [f32; 3] = std::array::from_fn(|a| ray.origin[a] + t * ray.direction[a]);
        let back: [f32; 3] =
            std::array::from_fn(|a| (1.0 - u - v) * p[0][a] + u * p[1][a] + v * p[2][a]);
        assert!(
            (0..3).all(|a| (at[a] - back[a]).abs() < 1e-3),
            "{at:?} {back:?}"
        );
        // What the title computes from the lifted dwords is the query's own
        // numbers, exactly (the denominator is ±1).
        let d = abi::candidate_dwords(t, u, v, front).map(f32::from_bits);
        let rcp = 1.0 / d[1];
        assert_eq!(d[0] * rcp, t);
        assert_eq!(d[2] * rcp, u);
        assert_eq!(d[3] * rcp, v);
        assert_eq!(d[1] > 0.0, front);
    }
    assert!(hits > 1000, "{hits}");
}


/// The test scene: instances (a translation, a mask, a bottom level) over
/// bottom levels of triangles in object space.
struct Scene {
    instances: Vec<([f32; 3], u32, usize)>,
    blas: Vec<Vec<[[f32; 3]; 3]>>,
}

const TLAS: u64 = 0x1_2345_6700;
fn blas_at(k: usize) -> u64 {
    0x2_0000_0000 + 0x1_0000 * k as u64
}
/// The geometry index of triangle `prim` (two geometries a bottom level):
/// geometry 0 is opaque (D3D12's flag), geometry 1 alpha-tested.
fn geometry(prim: u32) -> u32 {
    prim & 1
}
/// The title's mask test's literal (its `s_and` of `[inst + 48]` bits 24..32).
const TITLE_MASK: u32 = 0xfe;
/// The title's material judgment (its alpha test): geometry 1 of an odd
/// instance is skipped.
fn skipped(instance_id: u32, geometry: u32) -> bool {
    instance_id & 1 == 1 && geometry == 1
}
/// The title's judgment of a hit whose triangle metadata dword is `meta`
/// (D3D12: an opaque triangle is accepted as it is, the others judged).
fn judged(instance_id: u32, meta: u32) -> bool {
    meta & 1 == 1 || !skipped(instance_id, meta >> 8)
}

impl Scene {
    fn new(r: &mut Lcg) -> Self {
        let blas = (0..3)
            .map(|_| {
                (0..12)
                    .map(|_| {
                        let c = [r.range(-1.0, 1.0), r.range(-1.0, 1.0), r.range(-1.0, 1.0)];
                        std::array::from_fn(|_| {
                            [
                                c[0] + r.range(-0.6, 0.6),
                                c[1] + r.range(-0.6, 0.6),
                                c[2] + r.range(-0.6, 0.6),
                            ]
                        })
                    })
                    .collect()
            })
            .collect();
        let instances = (0..8)
            .map(|i| {
                let at = [r.range(-2.0, 2.0), r.range(-2.0, 2.0), r.range(4.0, 12.0)];
                // Instance 5 is masked out by the title (not by the hardware's 0xff).
                let mask = if i == 5 { 0x01 } else { 0xff };
                (at, mask, i % 3)
            })
            .collect();
        Scene { instances, blas }
    }

    /// The host's images in title memory (C3), as dwords by address.
    fn memory(&self) -> FxHashMap<u64, u32> {
        let mut m = FxHashMap::default();
        let image = |m: &mut FxHashMap<u64, u32>, at: u64, slot: u32, count: u32| {
            for (k, &w) in header(count).iter().enumerate() {
                m.insert(at + 4 * k as u64, w);
            }
            m.insert(at + u64::from(STUB), STUB_MAGIC);
            m.insert(at + u64::from(abi::STUB_SLOT), slot);
            for k in 0..4 {
                m.insert(at + 0x100 + 4 * k, NONE);
            }
        };
        image(&mut m, TLAS, 1, self.instances.len() as u32);
        for k in 0..self.blas.len() {
            image(&mut m, blas_at(k), 0, 2);
        }
        for (i, &(t, mask, b)) in self.instances.iter().enumerate() {
            let at = TLAS + u64::from(INSTANCE_BASE + INSTANCE_STRIDE * i as u32);
            m.insert(at + 48, (100 + i as u32) | mask << 24);
            m.insert(at + 52, 0);
            m.insert(at + 56, ROOT_POINTER);
            m.insert(at + 60, (blas_at(b) >> 8) as u32);
            // World to object: the move back.
            for a in 0..3 {
                m.insert(at + 64 + 4 * a as u64, (-t[a]).to_bits());
            }
        }
        m
    }

    fn object_ray(&self, i: usize, world: &Ray, extent: f32) -> Ray {
        let t = self.instances[i].0;
        Ray::new(sub(world.origin, t), world.direction, extent)
    }

    /// What the title finds walking every triangle: the closest it keeps.
    fn reference(&self, world: &Ray) -> Option<(u32, u32, f32)> {
        let mut best: Option<(u32, u32, f32)> = None;
        for (i, &(_, mask, b)) in self.instances.iter().enumerate() {
            if mask & TITLE_MASK == 0 {
                continue;
            }
            let ray = self.object_ray(i, world, world.extent);
            for (prim, p) in self.blas[b].iter().enumerate() {
                let [num, den, ..] = bvh::triangle(p, &ray);
                if num == f32::INFINITY {
                    continue;
                }
                let t = num * (1.0 / den);
                let tmax = best.map_or(world.extent, |h| h.2);
                if t >= 0.0 && t < tmax && !skipped(100 + i as u32, geometry(prim as u32)) {
                    best = Some((100 + i as u32, prim as u32, t));
                }
            }
        }
        best
    }
}

#[derive(Clone, Copy, Debug)]
struct Candidate {
    instance: u32,
    prim: u32,
    t: f32,
    u: f32,
    v: f32,
    front: bool,
}

/// How the query traces ([`crate::rays::flags`]): M1's every triangle a
/// candidate, or the opaque path (geometry 0 opaque, the hardware's mask the
/// title's), with or without the first hit ending the search.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Flags {
    opaque_path: bool,
    first_hit: bool,
}
const NON_OPAQUE: Flags = Flags {
    opaque_path: false,
    first_hit: false,
};

/// The hardware's ray query: every triangle on the ray a candidate (on the
/// opaque path the opaque ones committed as found, not candidates), in an
/// order of its own; after a commit, only nearer ones; with the first hit
/// ending the search, none after a commit.
struct Query<'s> {
    scene: &'s Scene,
    flags: Flags,
    order: Lcg,
    candidates: Vec<(Candidate, bool)>,
    next: usize,
    current: Option<Candidate>,
    committed: Option<Candidate>,
    ended: bool,
}

impl<'s> Query<'s> {
    fn new(scene: &'s Scene, flags: Flags, seed: u64) -> Self {
        Query {
            scene,
            flags,
            order: Lcg(seed),
            candidates: Vec::new(),
            next: 0,
            current: None,
            committed: None,
            ended: false,
        }
    }

    fn trace(&mut self, world: &Ray) {
        self.candidates.clear();
        let hardware_mask = if self.flags.opaque_path { TITLE_MASK } else { 0xff };
        for i in 0..self.scene.instances.len() {
            if self.scene.instances[i].1 & hardware_mask == 0 {
                continue;
            }
            let ray = self.scene.object_ray(i, world, world.extent);
            for (prim, p) in self.scene.blas[self.scene.instances[i].2]
                .iter()
                .enumerate()
            {
                let [num, den, a, b] = bvh::triangle(p, &ray);
                let t = num / den;
                if num != f32::INFINITY && (0.0..=world.extent).contains(&t) {
                    let opaque = self.flags.opaque_path && geometry(prim as u32) == 0;
                    let c = Candidate {
                        instance: i as u32,
                        prim: prim as u32,
                        t,
                        u: a / den,
                        v: b / den,
                        front: den > 0.0,
                    };
                    self.candidates.push((c, opaque));
                }
            }
        }
        for k in (1..self.candidates.len()).rev() {
            let j = self.order.next() as usize % (k + 1);
            self.candidates.swap(k, j);
        }
        (self.next, self.current, self.committed, self.ended) = (0, None, None, false);
    }

    fn proceed(&mut self) -> bool {
        while !self.ended
            && let Some(&(c, opaque)) = self.candidates.get(self.next)
        {
            self.next += 1;
            if self.committed.is_some_and(|h| c.t >= h.t) {
                continue;
            }
            if opaque {
                self.committed = Some(c);
                self.ended = self.flags.first_hit;
                continue;
            }
            self.current = Some(c);
            return true;
        }
        self.current = None;
        false
    }

    fn commit(&mut self) {
        self.committed = self.current;
        self.ended = self.flags.first_hit;
    }
}

/// The lifted node test and loads of one thread, as `emit/rayquery.rs`
/// makes them: the state, the shown flag, the instance of the hit it
/// presents, its vote.
struct Thread<'s> {
    query: Query<'s>,
    state: u32,
    state_high: u32,
    shown: bool,
    instance: u32,
    vote: u32,
}

const NO_VOTE: u32 = u32::MAX;

impl<'s> Thread<'s> {
    fn new(query: Query<'s>) -> Self {
        Thread {
            query,
            state: abi::DONE,
            state_high: 0,
            shown: false,
            instance: 0,
            vote: NO_VOTE,
        }
    }

    /// The hit given to the title's loop.
    fn hit(&self) -> Candidate {
        if self.shown {
            self.query.committed.expect("a committed hit")
        } else {
            self.query.current.expect("a candidate")
        }
    }

    fn load(&self, memory: &FxHashMap<u64, u32>, at: u64) -> u32 {
        let (low, high) = (at as u32, (at >> 32) as u32);
        let offset = low.wrapping_sub(self.state);
        if self.state > abi::GIVEN_ABOVE && high == self.state_high && offset < 64 {
            let c = self.hit();
            let dword = offset / 4;
            let meta = abi::triangle_dwords(geometry(c.prim), c.prim, self.shown);
            return if dword >= 12 {
                meta[dword as usize - 12]
            } else {
                0
            };
        }
        memory.get(&at).copied().unwrap_or(0)
    }

    /// A top level's step: the next candidate, the hit the query committed
    /// (the opaque path), or done.
    fn step(&mut self, shared: bool) -> [u32; 4] {
        let next = if self.query.proceed() {
            Some((self.query.current.unwrap().instance, false))
        } else if self.query.flags.opaque_path {
            self.query.committed.map(|c| (c.instance, true))
        } else {
            None
        };
        let Some((instance, shown)) = next else {
            self.state = abi::DONE;
            return [NONE; 4];
        };
        (self.state, self.shown, self.instance) = (abi::WAITS, shown, instance);
        self.present(shared)
    }

    fn present(&mut self, shared: bool) -> [u32; 4] {
        if shared {
            self.vote = self.instance;
            [NONE, MARK_POINTER, NONE, NONE]
        } else {
            [abi::instance_pointer(self.instance), MARK_POINTER, NONE, NONE]
        }
    }

    /// The lifted node test at `at` (the node's address), kind `kind`.
    fn test(&mut self, memory: &FxHashMap<u64, u32>, at: u64, kind: u32, ray: &Ray, shared: bool) -> [u32; 4] {
        let (low, high) = (at as u32, (at >> 32) as u32);
        let none = [NONE; 4];
        if kind & 6 == 4 {
            let stub = at - u64::from(IMAGE_ROOT - STUB);
            let slot = self.load(memory, stub + 4);
            assert!(
                low & 0xff == 0 && self.load(memory, stub) == STUB_MAGIC && slot <= abi::TOP_SLOTS,
                "a node of no image"
            );
            let left = if shared { abi::ELECTED } else { abi::WAITS };
            if slot != 0 {
                if kind == 5 {
                    self.query.trace(ray);
                    self.shown = false;
                    return self.step(shared);
                }
                if self.state > abi::GIVEN_ABOVE || self.state == left {
                    if self.shown {
                        self.state = abi::DONE;
                        return none;
                    }
                    if self.state > abi::GIVEN_ABOVE && ray.extent <= self.query.current.unwrap().t {
                        self.query.commit();
                    }
                    return self.step(shared);
                }
                if shared && self.state == abi::WAITS {
                    return self.present(shared);
                }
                self.state = abi::DONE;
                return none;
            }
            if self.state == left {
                (self.state, self.state_high) = (low + (TRIANGLE - IMAGE_ROOT), high);
                return [TRIANGLE_POINTER, NONE, NONE, NONE];
            }
            return none;
        }
        if kind == 0 && self.state > abi::GIVEN_ABOVE && self.state == low && self.state_high == high {
            let c = self.hit();
            return abi::candidate_dwords(c.t, c.u, c.v, c.front);
        }
        bvh::MISS.map(f32::to_bits)
    }
}

/// The lifted node tests of the per-lane family.
struct Lifted<'s> {
    memory: FxHashMap<u64, u32>,
    thread: Thread<'s>,
    /// Steps taken, a bound on the walk.
    steps: u32,
}

impl Lifted<'_> {
    fn load(&self, at: u64) -> u32 {
        self.thread.load(&self.memory, at)
    }

    fn test(&mut self, pointer: u64, ray: &Ray) -> [u32; 4] {
        self.steps += 1;
        let kind = (pointer & 7) as u32;
        let at = (pointer >> 3) << 6;
        self.thread.test(&self.memory, at, kind, ray, false)
    }
}

/// The title's per-lane traversal (the Mixed family's loop, as in
/// `IrradianceCache_ShadowTrace` and `ScreenProbes_TraceRays_BVH_*`): a stack
/// of node pointers, child 0 next and the others pushed (triangles before
/// boxes), an instance entered at the stack's depth and left when the stack
/// is back there, the triangle's metadata read after its test.
fn walk(l: &mut Lifted, world: &Ray, any_hit: bool) -> Option<(u32, u32, f32)> {
    let (mut base, mut ray, mut tmax) = (TLAS, *world, world.extent);
    let mut pointer = l.load(TLAS + 48);
    let (mut stack, mut top, mut depth, mut instance) = (Vec::new(), true, 0, 0u64);
    let mut hit = None;
    loop {
        assert!(l.steps < 10_000, "the walk does not end");
        if pointer == NONE {
            if !top && stack.len() == depth {
                (top, ray, base) = (true, *world, TLAS);
            }
            match stack.pop() {
                Some(p) => pointer = p,
                None => break,
            }
            continue;
        }
        let absolute = (base >> 3) + u64::from(pointer);
        let (at, kind) = ((absolute >> 3) << 6, pointer & 7);
        if kind == 6 {
            // The title's mask test, then into the instance.
            if l.load(at + 48) >> 24 & TITLE_MASK == 0 {
                pointer = NONE;
                continue;
            }
            let back: [f32; 3] =
                std::array::from_fn(|a| f32::from_bits(l.load(at + 64 + 4 * a as u64)));
            ray = Ray::new(
                std::array::from_fn(|a| world.origin[a] + back[a]),
                world.direction,
                world.extent,
            );
            (instance, base, top, depth) =
                (at, u64::from(l.load(at + 60)) << 8, false, stack.len());
            pointer = l.load(at + 56) & 0x3fff_ffff;
            continue;
        }
        let mut operands = ray;
        operands.extent = tmax;
        let r = l.test(absolute, &operands);
        if kind >= 4 {
            let mut children: Vec<u32> = r.into_iter().filter(|&c| c != NONE).collect();
            children.sort_by_key(|&c| c & 4 != 0);
            pointer = children.first().copied().unwrap_or(NONE);
            stack.extend(children.iter().skip(1).rev());
            continue;
        }
        let meta = l.load(at + 48);
        let prim = l.load(at + 52 + 4 * u64::from(kind));
        if r[0] != f32::INFINITY.to_bits() {
            let t = f32::from_bits(r[0]) * (1.0 / f32::from_bits(r[1]));
            let id = l.load(instance + 48) & 0xff_ffff;
            if t >= 0.0 && t < tmax && judged(id, meta) {
                tmax = t;
                hit = Some((id, prim, t));
                if any_hit {
                    break;
                }
            }
        }
        // The node's second triangle, if it has one.
        pointer = if kind == 0 && meta >> 7 & 1 == 1 {
            pointer + 1
        } else {
            NONE
        };
    }
    hit
}

/// Whether the title finds the hit `want` (the same instance and triangle,
/// at the query's distance: here `num / den`, the title's `num * (1 / den)`,
/// an ulp apart).
fn same(got: Option<(u32, u32, f32)>, want: Option<(u32, u32, f32)>) -> bool {
    match (got, want) {
        (Some(a), Some(b)) => {
            (a.0, a.1) == (b.0, b.1) && (a.2 - b.2).abs() <= 1e-5 * b.2.abs().max(1.0)
        }
        (a, b) => a.is_none() && b.is_none(),
    }
}

#[test]
fn the_title_loop_on_lifted_node_tests_finds_the_closest_hit_it_keeps() {
    let mut r = Lcg(42);
    let (mut hits, mut rays) = (0, 0);
    for s in 0..10 {
        let scene = Scene::new(&mut r);
        for flags in [NON_OPAQUE, Flags { opaque_path: true, first_hit: false }] {
            let mut lifted = Lifted {
                memory: scene.memory(),
                thread: Thread::new(Query::new(&scene, flags, s)),
                steps: 0,
            };
            for _ in 0..500 {
                let target = [r.range(-2.5, 2.5), r.range(-2.5, 2.5), 8.0];
                let origin = [r.range(-0.5, 0.5), r.range(-0.5, 0.5), 0.0];
                let world = Ray::new(origin, sub(target, origin), r.range(0.5, 2.0));
                let want = scene.reference(&world);
                lifted.steps = 0;
                let got = walk(&mut lifted, &world, false);
                assert!(same(got, want), "scene {s}, {flags:?}, ray {world:?}: got {got:?}, want {want:?}");
                // A shadow ray: hit or not, the same.
                lifted.steps = 0;
                assert_eq!(walk(&mut lifted, &world, true).is_some(), want.is_some());
                rays += 1;
                hits += usize::from(want.is_some());
            }
        }
    }
    assert!(hits > rays / 10 && hits < rays, "{hits} of {rays}");
}

/// The wave-coherent family's top-level popularity order (the title's,
/// `LaserLight` @0x4d0..0x770): each of the node's four children (as
/// `max(child, 0)`) against each result rank of every lane, a score
/// `((n0 * 32 + n1) * 32 + n2) * 32 + n3` over the lanes matching at rank j,
/// over the child's slot (6, 4, 2, 0); the best child is visited next with
/// the lanes matching it, the others with a score are pushed, the best of
/// them last.
fn popularity(children: [u32; 4], results: &[[u32; 4]]) -> ((u32, u32), Vec<(u32, u32)>) {
    let mut keyed: Vec<(u32, u32, u32)> = children
        .iter()
        .enumerate()
        .map(|(k, &child)| {
            let c = (child as i32).max(0) as u32;
            let (mut score, mut mask) = (0u32, 0u32);
            for j in 0..4 {
                let m = results
                    .iter()
                    .enumerate()
                    .filter(|(_, r)| r[j] == c)
                    .fold(0u32, |m, (l, _)| m | 1 << l);
                score = (score & 0xff_ffff) * 32 + m.count_ones();
                mask |= m;
            }
            (score << 3 | (6 - 2 * k as u32), c, mask)
        })
        .collect();
    keyed.sort_by_key(|k| std::cmp::Reverse(k.0));
    let next = (keyed[0].1, keyed[0].2);
    let pushed = keyed[1..]
        .iter()
        .rev()
        .filter(|k| k.0 >= 8)
        .map(|k| (k.1, k.2))
        .collect();
    (next, pushed)
}

#[test]
fn shared_popularity_order() {
    // n_e lanes elected, n_o waiting, the rest done: the instance first with
    // the elected lanes, the mark on the stack with every lane that has a
    // hit to present, nothing else.
    let instance = abi::instance_pointer(3);
    let children = [instance, MARK_POINTER, NONE, NONE];
    for n_e in 1..=32usize {
        for n_o in 0..=32 - n_e {
            let mut results = vec![[NONE; 4]; 32];
            for (l, r) in results.iter_mut().enumerate() {
                if l < n_e {
                    *r = [instance, MARK_POINTER, NONE, NONE];
                } else if l < n_e + n_o {
                    *r = [NONE, MARK_POINTER, NONE, NONE];
                }
            }
            let lanes = |n: usize| if n == 32 { u32::MAX } else { (1u32 << n) - 1 };
            let (next, pushed) = popularity(children, &results);
            assert_eq!(next, (instance, lanes(n_e)), "n_e {n_e} n_o {n_o}");
            assert_eq!(pushed, vec![(MARK_POINTER, lanes(n_e + n_o))], "n_e {n_e} n_o {n_o}");
        }
    }
    // No lane with a hit: no child scores, nothing is visited.
    let (next, pushed) = popularity(children, &vec![[NONE; 4]; 32]);
    assert_eq!(next.1, 0);
    assert!(pushed.is_empty());
}

/// A console wave of the wave-coherent family with lifted node tests: its
/// lanes' threads, title memory, the election the scalar loads see.
struct Wave<'s> {
    memory: FxHashMap<u64, u32>,
    lanes: Vec<Thread<'s>>,
    elected: u32,
    root: u64,
    steps: u32,
}

impl Wave<'_> {
    /// The wave's election after a node test at `at` (the wave's node):
    /// `WaveActiveMin` of the votes; the elected lanes get the instance node.
    fn elect(&mut self, results: &mut [[u32; 4]], at: u64) {
        let e = self.lanes.iter().map(|t| t.vote).min().unwrap_or(NO_VOTE);
        for (t, r) in self.lanes.iter_mut().zip(results.iter_mut()) {
            if t.vote != NO_VOTE && t.vote == e {
                r[0] = abi::instance_pointer(e);
                t.state = abi::ELECTED;
            }
        }
        if e != NO_VOTE {
            (self.elected, self.root) = (e, at);
        }
    }

    /// The wave's scalar load of four dwords at `at`.
    fn scalar_load(&self, at: u64) -> [u32; 4] {
        if self.elected != NO_VOTE && at == self.root {
            return [abi::instance_pointer(self.elected), MARK_POINTER, NONE, NONE];
        }
        std::array::from_fn(|k| self.memory.get(&(at + 4 * k as u64)).copied().unwrap_or(0))
    }

    /// One lane's bottom level (its own short stack), the instance at
    /// `inst`: the title's judgment of each hit, the restart once the stack
    /// is empty. Whether the lane's search ends (a first hit kept).
    fn bottom(&mut self, lane: usize, inst: u64, world: &Ray, tmax: &mut f32, hit: &mut Option<(u32, u32, f32)>, first_hit: bool) -> bool {
        let m = |w: &Self, at: u64| w.lanes[lane].load(&w.memory, at);
        let base = u64::from(m(self, inst + 60)) << 8;
        let back: [f32; 3] = std::array::from_fn(|a| f32::from_bits(m(self, inst + 64 + 4 * a as u64)));
        let ray = Ray::new(std::array::from_fn(|a| world.origin[a] + back[a]), world.direction, world.extent);
        let id = m(self, inst + 48) & 0xff_ffff;
        let (mut pointer, mut last, mut stack) = (m(self, inst + 56) & 0x3fff_ffff, 0, Vec::new());
        loop {
            self.steps += 1;
            assert!(self.steps < 1_000_000, "the walk does not end");
            if pointer == NONE {
                match stack.pop() {
                    Some(p) => pointer = p,
                    None => {
                        // The restart: the parent of the last node.
                        let header: Vec<u32> = (0..64).map(|k| m(self, base + 4 * k)).collect();
                        assert!(restart_parent(&header, last) < 1, "a parent read at {last:#x}");
                        return false;
                    }
                }
                continue;
            }
            last = pointer;
            let (at, kind) = (base + (u64::from(pointer >> 3) << 6), pointer & 7);
            let mut operands = ray;
            operands.extent = *tmax;
            let memory = std::mem::take(&mut self.memory);
            let r = self.lanes[lane].test(&memory, at, kind, &operands, true);
            self.memory = memory;
            if kind >= 4 {
                let children: Vec<u32> = r.into_iter().filter(|&c| c != NONE).collect();
                pointer = children.first().copied().unwrap_or(NONE);
                stack.extend(children.iter().skip(1).rev());
                continue;
            }
            let meta = m(self, at + 48);
            let prim = m(self, at + 52 + 4 * u64::from(kind));
            if r[0] != f32::INFINITY.to_bits() {
                let t = f32::from_bits(r[0]) * (1.0 / f32::from_bits(r[1]));
                if t >= 0.0 && t < *tmax && judged(id, meta) {
                    *tmax = t;
                    *hit = Some((id, prim, t));
                    if first_hit {
                        return true;
                    }
                }
            }
            pointer = NONE;
        }
    }

    /// The title's wave-coherent traversal (`LaserLight`, `RTDistantShadowTrace32`):
    /// one node for the wave and the lanes it is for, a stack of (node, lanes);
    /// at a box node the lanes' node tests, the scalar load of the node's
    /// children, the popularity order; at an instance the title's mask test for
    /// the wave, then each lane's bottom level; a lane whose first hit is kept
    /// leaves the wave's walk.
    fn trace(&mut self, world: &[Ray], first_hit: bool) -> Vec<Option<(u32, u32, f32)>> {
        let n = world.len();
        let mut tmax: Vec<f32> = world.iter().map(|r| r.extent).collect();
        let mut hit = vec![None; n];
        let mut alive: u32 = if n == 32 { u32::MAX } else { (1 << n) - 1 };
        let (mut node, mut mask) = (self.memory[&(TLAS + 48)], alive);
        let mut stack: Vec<(u32, u32)> = Vec::new();
        loop {
            let at = TLAS + (u64::from(node >> 3) << 6);
            if node & 7 == 6 {
                let word = self.memory[&(at + 48)];
                let lanes = if word >> 24 & TITLE_MASK != 0 { mask & alive } else { 0 };
                for lane in (0..n).filter(|&l| lanes >> l & 1 == 1) {
                    if self.bottom(lane, at, &world[lane], &mut tmax[lane], &mut hit[lane], first_hit) {
                        alive &= !(1 << lane);
                    }
                }
                mask = 0;
            } else {
                // (lanes outside the node test keep -1 in its result registers)
                let mut results = vec![[NONE; 4]; n];
                for t in &mut self.lanes {
                    t.vote = NO_VOTE;
                }
                for lane in (0..n).filter(|&l| (mask & alive) >> l & 1 == 1) {
                    let mut ray = world[lane];
                    ray.extent = tmax[lane];
                    let memory = std::mem::take(&mut self.memory);
                    results[lane] = self.lanes[lane].test(&memory, at, node & 7, &ray, true);
                    self.memory = memory;
                }
                self.elect(&mut results, at);
                let children = self.scalar_load(at);
                let (next, pushed) = popularity(children, &results);
                stack.extend(pushed);
                (node, mask) = next;
                self.steps += 1;
                assert!(self.steps < 1_000_000, "the walk does not end");
            }
            // The next node: the best child, else the stack's top for lanes still walking.
            while mask & alive == 0 {
                let Some((p, m)) = stack.pop() else {
                    return hit;
                };
                (node, mask) = (p, m & alive);
            }
            if (node as i32) < 1 {
                return hit;
            }
        }
    }
}

#[test]
fn shared_differential_scene() {
    // 10 scenes, 32 waves of 32 rays each, closest and first hit, on the
    // non-opaque protocol (M1's flags) and the opaque path: the wave finds,
    // lane by lane, the hit the title finds over every triangle.
    let mut r = Lcg(1234);
    let (mut rays, mut hits, mut elections) = (0usize, 0usize, 0usize);
    for s in 0..10u64 {
        let scene = Scene::new(&mut r);
        for flags in [
            NON_OPAQUE,
            Flags { opaque_path: true, first_hit: false },
            Flags { opaque_path: true, first_hit: true },
        ] {
            for w in 0..32u64 {
                let lanes = (0..32)
                    .map(|l| Thread::new(Query::new(&scene, flags, s << 16 | w << 6 | l)))
                    .collect();
                let mut wave = Wave {
                    memory: scene.memory(),
                    lanes,
                    elected: NO_VOTE,
                    root: 0,
                    steps: 0,
                };
                // A tile of rays: nearby origins, spread targets.
                let (cx, cy) = (r.range(-0.5, 0.5), r.range(-0.5, 0.5));
                let world: Vec<Ray> = (0..32)
                    .map(|_| {
                        let target = [r.range(-2.5, 2.5), r.range(-2.5, 2.5), 8.0];
                        let origin = [cx + r.range(-0.05, 0.05), cy + r.range(-0.05, 0.05), 0.0];
                        Ray::new(origin, sub(target, origin), r.range(0.5, 2.0))
                    })
                    .collect();
                let first = flags.first_hit || w % 2 == 1;
                let got = wave.trace(&world, first);
                for (lane, ray) in world.iter().enumerate() {
                    let want = scene.reference(ray);
                    if first {
                        assert_eq!(got[lane].is_some(), want.is_some(), "scene {s} wave {w} lane {lane} {flags:?}");
                    } else {
                        assert!(same(got[lane], want), "scene {s} wave {w} lane {lane} {flags:?}: got {:?}, want {want:?}", got[lane]);
                    }
                    hits += usize::from(want.is_some());
                }
                rays += 32;
                elections += usize::from(wave.elected != NO_VOTE);
            }
        }
    }
    assert!(rays >= 10_000);
    assert!(hits > rays / 10 && hits < rays, "{hits} of {rays}");
    assert!(elections > rays / 64, "{elections}");
}

#[test]
fn c5_opaque_bit() {
    // The title's judgment reads bit 0 of the given triangle's metadata as
    // D3D12's OPAQUE: a candidate is judged (the alpha test may skip it),
    // the hit the query committed itself is accepted as it is.
    let alpha = abi::triangle_dwords(1, 9, false)[0];
    assert!(!judged(101, alpha), "a candidate of the alpha-tested geometry is judged");
    assert!(judged(100, alpha));
    assert!(judged(101, abi::triangle_dwords(1, 9, true)[0]));
    // And with M1's bit (every candidate opaque) the title would keep the
    // hits its alpha test skips: the scene shows it.
    let mut r = Lcg(99);
    let scene = Scene::new(&mut r);
    let skips = (0..2000)
        .filter(|_| {
            let target = [r.range(-2.5, 2.5), r.range(-2.5, 2.5), 8.0];
            let world = Ray::new([0.0; 3], target, 2.0);
            scene.instances.iter().enumerate().any(|(i, &(_, mask, b))| {
                let ray = scene.object_ray(i, &world, 2.0);
                mask & TITLE_MASK != 0
                    && scene.blas[b].iter().enumerate().any(|(prim, p)| {
                        bvh::triangle(p, &ray)[0] != f32::INFINITY
                            && skipped(100 + i as u32, geometry(prim as u32))
                    })
            })
        })
        .count();
    assert!(skips > 0, "the scene has alpha-skipped hits");
}
