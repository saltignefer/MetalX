# Mesh output overflow

A Metal mesh pipeline has a 32 KiB output budget. The compiler first removes
user-varying channels the paired fragment shader never reads, keeps system
values, and orders fields to minimize alignment padding. The resulting
signatures describe the same guest exports and interpolations. Both the DXIL
validator's rounded record counts and the Metal record sizes must fit.

## Meshlets with more live output than the budget

A group may still have too many live attributes or referenced vertices to fit.
A smaller declared vertex maximum would discard triangles that reference
vertices beyond that maximum. Splitting attribute sets across draws would lose
interpolants at rasterization. The fallback needs to split the primitive set.

1. Lower the guest mesh program to a compute prepass with the original guest
   group and lane IDs. Replace exports with stores to a scratch buffer indexed
   by guest group and vertex or primitive index. Store every live vertex
   attribute, the per-primitive attributes, original primitive IDs, triangle
   indices, and culling state. Record the allocation counts and preserve the
   original memory side effects once per guest invocation.
2. Partition the valid triangles of each group in original primitive order.
   Each batch tracks the set of referenced vertices. Add the next triangle
   only if both output-byte calculations and the host vertex/primitive count
   limits still hold. Start a new batch otherwise, duplicating shared vertices
   and remapping indices within the batch. Write the batch descriptors and
   local-to-guest vertex maps to the scratch buffer.
3. Use the batch count to dispatch a generated mesh shader indirectly. Each
   group reads one batch descriptor, sets its exact vertex and primitive
   counts, and emits its complete attributes and remapped indices. Preserve
   winding, flat interpolation, clip distances, primitive IDs, and the
   fragment signature. An ordered batch list preserves guest primitive order
   wherever the host rasterizer guarantees ordering across mesh groups.

## Runtime and verification

The backend needs a compute-to-mesh dependency, bounded scratch allocation,
indirect dispatch support, and a pipeline variant for the generated mesh stage.
The prepass uses the guest's original root bindings and observes its original
resource barriers. The generated stage needs only the scratch records. Scratch
storage remains alive until all dependent mesh dispatches finish, including
on retries and shutdown. Indirect and direct guest dispatches share the same
partitioner.

CPU tests should check the partitioner against both byte-budget calculations,
including repeated vertex references, degenerate triangles, sparse IDs, and
batches exactly at the limit. Reconstruct the original triangles and their
attributes from the batches and compare all values and identities. Offline
MSC compilation verifies the generated mesh shader. A later GPU comparison
must verify rasterization, blending, depth, and memory writes against a
reference. Until that fallback is implemented, keep the explicit overflow
error for a genuinely oversized live payload.
