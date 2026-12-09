//! The title's ray traversal on the host's ray-tracing hardware
//! (`VICTORY_RT_LIFT=1` or `slim`, Native Metal RT M1 Track 3 and M2).
//!
//! The title walks its own structures: each trace program holds a
//! short-stack loop around `image_bvh64_intersect_ray` (the "Mixed" family:
//! one node test per traversal, a lane per ray) or two around
//! `image_bvh_intersect_ray` (the "Shared" family: the wave walks the top
//! level together, one node and one instance for the wave, then each lane
//! its own bottom level). In place of the
//! console builder's structures the host writes a small image into title
//! memory for each structure it built ([`abi`], contract C3): a stub naming
//! the host structure, an empty root box and, for a top level, the RDNA2
//! instance nodes. A program the lift leaves alone tests the empty root,
//! misses, and goes on as without rays.
//!
//! The lifted node test (`emit/rayquery.rs`) keeps the title's loop as it
//! is (its stack, instance transforms, culling and material decisions) and
//! hands it the candidates of a DXIL `RayQuery` instead of the nodes of a
//! structure, through the four dwords of the node test alone:
//!
//! ```text
//! node                         the lifted node test returns
//! top-level image root         TraceRayInline(host top level, the ray); step
//! top-level mark               commit the candidate if the title kept it (extent at its distance); step
//!   step:                      Proceed(): [the candidate's instance node, mark, -, -] | [-, -, -, -]
//! bottom-level image root      a candidate waits: [the candidate's triangle node, -, -, -]
//! the candidate's triangle     [t * den, den, u * den, v * den], den = +1 front face, -1 back face
//! any other node               the console's node test
//! ```
//!
//! The title's loop takes the instance node (real: the host writes it),
//! runs its own mask test and moves the ray into the instance, tests the
//! bottom level's root, then the triangle, judges the hit with its own
//! code, and pops the mark, which brings it back to the query for the next
//! candidate. The triangle node does not exist: the loads of its metadata
//! dwords by the program read the candidate's ([`abi::triangle_dwords`],
//! contract C5), a candidate not opaque (the title judges it). The query
//! commits only what the title accepted, so the hardware gives nearer
//! candidates only from then on.
//!
//! The wave-coherent family's top level answers for the wave: its lanes
//! elect one instance (`WaveActiveMin` of their candidates' instance
//! indices), the elected lanes get `[instance node, mark, -, -]`, the others
//! `[-, mark, -, -]`, and the wave's scalar load of the root's children reads
//! `[the elected instance node, mark, -, -]`; the title's popularity order
//! visits the instance first and keeps the mark on its stack for the others
//! (M2 DESIGN §3).
//!
//! A site's ray flags ([`flags`], Track B) may leave opaque triangles to the
//! hardware: the hit it commits itself is shown to the title once the query
//! is done, as an opaque triangle. [`taint`] (Track B) narrows the loads that
//! may read a triangle node.
//!
//! [`census`] says which node tests are lifted and why the others are not.

pub mod abi;
pub mod census;
pub mod flags;
pub mod taint;

#[cfg(test)]
mod rays_tests;
