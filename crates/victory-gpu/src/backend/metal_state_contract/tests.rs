use super::*;

const SRV: u32 = 0x40 | 0x80;
const COPY_DEST: u32 = 0x400;
const PS: u64 = 0x1cd9_bc63_4417_a981;

fn barrier(texture: u64, before: u32, after: u32) -> Event {
    Event::Barrier { texture, whole: true, states: Some((before, after)) }
}

fn access(texture: u64, access: Access) -> Event {
    Event::Access { texture, resource: 0x1000 + texture as usize, access, shader: PS, range: SubresourceRange::All }
}

fn access_range(texture: u64, access: Access, range: SubresourceRange) -> Event {
    Event::Access { texture, resource: 0x1000 + texture as usize, access, shader: PS, range }
}

fn enhanced(
    texture: u64,
    layout_before: u32,
    layout_after: u32,
    access_before: u32,
    access_after: u32,
    range: SubresourceRange,
) -> Event {
    Event::EnhancedBarrier {
        texture,
        layout_before,
        layout_after,
        access_before,
        access_after,
        sync_before: 0,
        sync_after: 0,
        range,
    }
}

fn enhanced_split(
    texture: u64,
    layout_before: u32,
    layout_after: u32,
    access_before: u32,
    access_after: u32,
    sync_before: u32,
    sync_after: u32,
    range: SubresourceRange,
) -> Event {
    Event::EnhancedBarrier {
        texture,
        layout_before,
        layout_after,
        access_before,
        access_after,
        sync_before,
        sync_after,
        range,
    }
}

fn list(events: &[Event]) -> ListEvents {
    let mut list = ListEvents::default();
    for &e in events {
        list.push(e);
    }
    list
}

#[test]
fn the_switch_is_off_unless_set() {
    assert!(!parse(None));
    assert!(!parse(Some("0")));
    assert!(!parse(Some("shadow")));
    assert!(parse(Some("1")));
    assert!(parse(Some(" ON ")));
    assert!(parse(Some("true")));
}

#[test]
fn verdicts_follow_the_d3d12_states() {
    use Verdict::*;
    // A sampled read: any read state or COMMON; never out of shader reach or UAV.
    assert_eq!(verdict(Access::Srv, SRV), Ok);
    assert_eq!(verdict(Access::Srv, 0), Ok);
    assert_eq!(verdict(Access::Srv, RENDER_TARGET), Bad);
    assert_eq!(verdict(Access::Srv, DEPTH_WRITE), Bad);
    assert_eq!(verdict(Access::Srv, COPY_DEST), Bad);
    assert_eq!(verdict(Access::Srv, UNORDERED_ACCESS), Bad);
    // A depth-read texture also sampled is in reach (DEPTH_READ | SRV).
    assert_eq!(verdict(Access::Srv, DEPTH_READ | SRV), Ok);
    assert_eq!(verdict(Access::Uav, UNORDERED_ACCESS), Ok);
    assert_eq!(verdict(Access::Uav, SRV), Bad);
    assert_eq!(verdict(Access::Uav, 0), Common);
    assert_eq!(verdict(Access::Color, RENDER_TARGET), Ok);
    assert_eq!(verdict(Access::Color, SRV), Bad);
    assert_eq!(verdict(Access::Depth, DEPTH_WRITE), Ok);
    assert_eq!(verdict(Access::Depth, DEPTH_READ), Bad);
    assert_eq!(verdict(Access::DepthReadOnly, DEPTH_READ | SRV), Ok);
    assert_eq!(verdict(Access::DepthReadOnly, SRV), Bad);
    // Read-only states out of shader reach: nothing writes the texture, not bad.
    for state in [DEPTH_READ, 0x800, 0x2000, DEPTH_READ | 0x800] {
        assert_eq!(verdict(Access::Srv, state), ReadOnly, "{state:#x}");
    }
    assert_eq!(verdict(Access::Srv, DEPTH_READ | DEPTH_WRITE), Bad);
    // A console extension bit proves nothing, whatever the access.
    for access in [Access::Srv, Access::Uav, Access::Color, Access::Depth, Access::DepthReadOnly] {
        assert_eq!(verdict(access, 0x4000_0000), Extension);
        assert_eq!(verdict(access, RENDER_TARGET | 0x1_0000), Extension);
    }
}

#[test]
fn read_only_and_extension_states_and_the_declared_rule_count_apart() {
    let mut table = Table::default();
    let mut counts = Counts::default();
    table.close_list(&list(&[
        // Judged by the "before" of the first transition (declared), then by transitions.
        access(1, Access::Srv),
        barrier(1, RENDER_TARGET, SRV),
        access(1, Access::Srv),
        // A depth texture sampled in DEPTH_READ alone, a texture in an extension state.
        barrier(2, DEPTH_WRITE, DEPTH_READ),
        access(2, Access::Srv),
        barrier(3, SRV, 0x4000_0000),
        access(3, Access::Uav),
        // The title's "before" is not what its last transition left.
        barrier(1, UNORDERED_ACCESS, RENDER_TARGET),
    ]), &mut counts);
    assert_eq!((counts.reads_checked, counts.reads_bad), (3, 1));
    assert_eq!((counts.declared_checked, counts.declared_bad), (1, 1));
    assert_eq!((counts.ro_to_sample, counts.depth_to_sample, counts.ext_state), (1, 0, 1));
    assert_eq!((counts.writes_checked, counts.writes_bad), (0, 0));
    assert_eq!(counts.before_mismatch, 1);
}

#[test]
fn a_list_that_keeps_the_contract_has_no_violation() {
    let mut table = Table::default();
    let mut counts = Counts::default();
    table.close_list(&list(&[
        // Declared SRV until its first transition: the read before it is exact.
        access(1, Access::Srv),
        barrier(1, SRV, RENDER_TARGET),
        access(1, Access::Color),
        barrier(1, RENDER_TARGET, SRV),
        access(1, Access::Srv),
        barrier(2, SRV, UNORDERED_ACCESS),
        access(2, Access::Uav),
        barrier(3, SRV, DEPTH_WRITE),
        access(3, Access::Depth),
    ]), &mut counts);
    assert_eq!(counts, Counts {
        lists: 1, reads_checked: 2, writes_checked: 1, att_checked: 2, declared_checked: 1, ..Counts::default()
    });
    assert_eq!(table.census(), [1, 0, 1, 1, 0, 3, 0]);
}

#[test]
fn a_violation_is_counted_and_named() {
    let mut table = Table::default();
    let mut counts = Counts::default();
    table.close_list(&list(&[
        barrier(5, SRV, UNORDERED_ACCESS),
        // Sampled while in UAV.
        access(5, Access::Srv),
        barrier(6, SRV, RENDER_TARGET),
        // Sampled while a render target.
        access(6, Access::Srv),
        // Written through a UAV view while a render target.
        access(6, Access::Uav),
        // Drawn into while a shader resource.
        barrier(7, RENDER_TARGET, SRV),
        access(7, Access::Color),
    ]), &mut counts);
    assert_eq!((counts.reads_checked, counts.reads_bad), (2, 2));
    assert_eq!((counts.writes_checked, counts.writes_bad), (1, 1));
    assert_eq!((counts.att_checked, counts.att_bad), (1, 1));
    assert_eq!(counts.first_bad.as_deref(), Some("0x1005:0x8:srv:1cd9bc634417a981"));
    assert_eq!((counts.rt_to_sample, counts.depth_to_sample, counts.uav_to_sample), (1, 0, 1));
}

#[test]
fn sampled_violations_are_split_by_the_state_met() {
    assert_eq!(sample_violation(RENDER_TARGET), Some(Sample::Rt));
    assert_eq!(sample_violation(DEPTH_WRITE), Some(Sample::Depth));
    assert_eq!(sample_violation(DEPTH_READ), None);
    assert_eq!(sample_violation(UNORDERED_ACCESS), Some(Sample::Uav));
    // In reach: no violation. Out of reach but no RT, depth or UAV: in reads_bad only.
    assert_eq!(sample_violation(DEPTH_READ | SRV), None);
    assert_eq!(sample_violation(SRV), None);
    assert_eq!(sample_violation(COPY_DEST), None);
    for (state, want) in [(RENDER_TARGET, (1, 0, 0)), (DEPTH_WRITE, (0, 1, 0)), (UNORDERED_ACCESS, (0, 0, 1)), (COPY_DEST, (0, 0, 0))] {
        let mut counts = Counts::default();
        Table::default().close_list(&list(&[barrier(1, SRV, state), access(1, Access::Srv)]), &mut counts);
        assert_eq!(counts.reads_bad, 1, "{state:#x}");
        assert_eq!((counts.rt_to_sample, counts.depth_to_sample, counts.uav_to_sample), want, "{state:#x}");
        // A carried violation is in carried_bad, none of the three.
        let mut table = Table::default();
        let mut counts = Counts::default();
        table.close_list(&list(&[barrier(1, SRV, state)]), &mut counts);
        table.close_list(&list(&[access(1, Access::Srv)]), &mut counts);
        assert_eq!((counts.carried_bad, counts.rt_to_sample + counts.depth_to_sample + counts.uav_to_sample), (1, 0));
    }
}

#[test]
fn later_lists_carry_the_state_apart_and_unknown_textures_are_not_checked() {
    let mut table = Table::default();
    let mut counts = Counts::default();
    table.close_list(&list(&[barrier(1, SRV, RENDER_TARGET)]), &mut counts);
    // No transition of 1 in this list: the state comes from the list before.
    // Texture 9 never had one: unknown.
    table.close_list(&list(&[access(1, Access::Srv), access(1, Access::Color), access(9, Access::Srv)]), &mut counts);
    assert_eq!((counts.carried_checked, counts.carried_bad), (2, 1));
    assert_eq!((counts.reads_checked, counts.att_checked), (0, 0));
    assert_eq!(counts.unknown_state, 1);
    // A carried violation names no first_bad: only exact ones do.
    assert_eq!(counts.first_bad, None);
}

#[test]
fn subresource_and_layout_transitions_are_not_checked() {
    let mut table = Table::default();
    let mut counts = Counts::default();
    table.close_list(&list(&[
        Event::Barrier { texture: 1, whole: false, states: Some((SRV, RENDER_TARGET)) },
        access(1, Access::Srv),
        Event::Barrier { texture: 2, whole: true, states: None },
        access(2, Access::Srv),
    ]), &mut counts);
    assert_eq!((counts.mixed, counts.layout, counts.reads_checked), (1, 1, 0));
    // Mixed for the process: a later whole transition does not clear it.
    table.close_list(&list(&[barrier(1, SRV, RENDER_TARGET), access(1, Access::Srv)]), &mut counts);
    assert_eq!(counts.mixed, 2);
    assert_eq!(table.census()[6], 1, "excluded_mixed");
}

/// Resy 11.12: a texture with a one-subresource transition and the halves of a
/// split barrier (the log would read both halves as whole transitions) is no
/// violation, only mixed.
#[test]
fn split_halves_and_subresource_transitions_are_mixed_not_violations() {
    // `list.rs` pushes a split half (BEGIN_ONLY or END_ONLY) and a one-subresource
    // transition with `whole: false`.
    let half = |texture, before, after| Event::Barrier { texture, whole: false, states: Some((before, after)) };
    let mut table = Table::default();
    let mut counts = Counts::default();
    table.close_list(&list(&[
        half(3, SRV, RENDER_TARGET), // BEGIN_ONLY
        access(3, Access::Srv),      // still SRV for the title: read as RT it would be bad
        half(3, SRV, RENDER_TARGET), // END_ONLY
        access(3, Access::Color),
        half(4, SRV, UNORDERED_ACCESS), // one subresource
        access(4, Access::Srv),         // another subresource, still SRV
    ]), &mut counts);
    assert_eq!((counts.reads_bad, counts.writes_bad, counts.att_bad), (0, 0, 0));
    assert_eq!((counts.reads_checked, counts.att_checked), (0, 0));
    assert_eq!(counts.mixed, 3);
    assert_eq!(counts.first_bad, None);
    assert_eq!(table.census()[6], 2, "excluded_mixed");
}

#[test]
fn common_is_no_violation_and_released_textures_leave_the_table() {
    let mut table = Table::default();
    let mut counts = Counts::default();
    table.close_list(&list(&[barrier(4, SRV, 0), access(4, Access::Uav), access(4, Access::Srv)]), &mut counts);
    assert_eq!((counts.common, counts.writes_bad, counts.reads_bad, counts.writes_checked), (1, 0, 0, 1));
    assert_eq!(table.census()[4..], [1, 1, 0]);
    table.forget(4);
    assert_eq!(table.census(), [0; 7]);
}

#[test]
fn a_full_list_is_counted_as_overflow() {
    let mut events = ListEvents::default();
    for _ in 0..ListEvents::CAPACITY + 1 {
        events.push(access(1, Access::Srv));
    }
    let mut counts = Counts::default();
    Table::default().close_list(&events, &mut counts);
    assert_eq!((counts.log_overflow, counts.unknown_state), (1, ListEvents::CAPACITY as u64));
}

#[test]
fn one_line_per_window_of_frames() {
    let mut contract = Contract::default();
    let mut l = list(&[barrier(1, SRV, UNORDERED_ACCESS), access(1, Access::Srv)]);
    l.slot_miss();
    l.compute_unexact();
    assert_eq!(contract.close_list(&l, 10), None);
    assert_eq!(contract.close_list(&list(&[barrier(2, 0, RENDER_TARGET), access(2, Access::Color)]), 129), None);
    let closed = contract.close_list(&list(&[access(2, Access::Color)]), 130).expect("frame 130 closes the window of frame 10");
    assert_eq!((closed.frame, closed.frames, closed.counts.lists), (130, 120, 3));
    let text = line(closed.frame, closed.frames, &closed.counts, closed.census, (7, 4096));
    assert_eq!(text, "[vm-state-contract] frame=130 frames=120 lists=3 reads_checked=1 reads_bad=1 writes_checked=0 writes_bad=0 \
        att_checked=1 att_bad=0 rt_to_sample=0 depth_to_sample=0 uav_to_sample=1 unknown_state=0 mixed=0 \
        excluded_mixed=0 tex_uav=1 tex_rt=1 tex_ds=0 tex_readable=0 \
        heap_uav_tex_views=7 log_overflow=0 common=0 carried_checked=1 carried_bad=0 layout=0 slot_miss=1 \
        compute_unexact=1 tex_common=0 tracked=2 heap_slots=4096 ro_to_sample=0 ext_state=0 \
        declared_checked=0 declared_bad=0 before_mismatch=0 ds_untouched=0 first_bad=0x1001:0x8:srv:1cd9bc634417a981");
    // The next window starts empty.
    let next = contract.close_list(&list(&[]), 250);
    assert_eq!(next.map(|c| c.counts), Some(Counts { lists: 1, ..Counts::default() }));
}

#[test]
fn enhanced_verdicts_cover_layouts_access_and_queue_variants() {
    use Verdict::*;
    // SRV readable layouts with SHADER_RESOURCE or COMMON access.
    for layout in [
        LAYOUT_SHADER_RESOURCE,
        LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE,
        LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE,
        LAYOUT_GENERIC_READ,
        LAYOUT_DIRECT_QUEUE_GENERIC_READ,
        LAYOUT_COMPUTE_QUEUE_GENERIC_READ,
        LAYOUT_COMMON,
        LAYOUT_DIRECT_QUEUE_COMMON,
        LAYOUT_COMPUTE_QUEUE_COMMON,
        LAYOUT_DEPTH_STENCIL_READ,
    ] {
        assert_eq!(enhanced_verdict(Access::Srv, layout, ACCESS_SHADER_RESOURCE), Ok, "srv layout={layout}");
        assert_eq!(enhanced_verdict(Access::Srv, layout, ACCESS_COMMON), Ok, "srv common layout={layout}");
        // NO_ACCESS is never valid for SRV read.
        assert_eq!(enhanced_verdict(Access::Srv, layout, ACCESS_NO_ACCESS), Bad, "srv no_access layout={layout}");
    }
    // Depth read layout with DEPTH_STENCIL_READ access (without SRV bit) is ReadOnly (not bad).
    assert_eq!(enhanced_verdict(Access::Srv, LAYOUT_DEPTH_STENCIL_READ, ACCESS_DEPTH_STENCIL_READ), ReadOnly);
    assert_eq!(enhanced_verdict(Access::Srv, LAYOUT_COPY_SOURCE, ACCESS_COPY_SOURCE), ReadOnly);
    // SRV against write layouts or UNDEFINED is Bad.
    for (layout, acc, expected_sample) in [
        (LAYOUT_RENDER_TARGET, ACCESS_RENDER_TARGET, Some(Sample::Rt)),
        (LAYOUT_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS, Some(Sample::Uav)),
        (LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS, Some(Sample::Uav)),
        (LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS, Some(Sample::Uav)),
        (LAYOUT_DEPTH_STENCIL_WRITE, ACCESS_DEPTH_STENCIL_WRITE, Some(Sample::Depth)),
        (LAYOUT_COPY_DEST, ACCESS_COPY_DEST, None),
        (LAYOUT_UNDEFINED, ACCESS_COMMON, None),
        (LAYOUT_COMMON, ACCESS_UNORDERED_ACCESS, Some(Sample::Uav)),
    ] {
        assert_eq!(enhanced_verdict(Access::Srv, layout, acc), Bad, "layout={layout} acc={acc:#x}");
        assert_eq!(enhanced_sample_violation(layout, acc), expected_sample, "layout={layout} acc={acc:#x}");
    }

    // UAV read/write.
    for layout in [LAYOUT_UNORDERED_ACCESS, LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS, LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS] {
        assert_eq!(enhanced_verdict(Access::Uav, layout, ACCESS_UNORDERED_ACCESS), Ok);
        assert_eq!(enhanced_verdict(Access::Uav, layout, ACCESS_COMMON), Ok);
        assert_eq!(enhanced_verdict(Access::Uav, layout, ACCESS_NO_ACCESS), Bad);
        assert_eq!(enhanced_verdict(Access::Uav, layout, ACCESS_SHADER_RESOURCE), Bad);
    }
    for layout in [LAYOUT_COMMON, LAYOUT_DIRECT_QUEUE_COMMON, LAYOUT_COMPUTE_QUEUE_COMMON] {
        assert_eq!(enhanced_verdict(Access::Uav, layout, ACCESS_UNORDERED_ACCESS), Ok);
        assert_eq!(enhanced_verdict(Access::Uav, layout, ACCESS_COMMON), Common);
        assert_eq!(enhanced_verdict(Access::Uav, layout, ACCESS_SHADER_RESOURCE), Bad);
    }
    assert_eq!(enhanced_verdict(Access::Uav, LAYOUT_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE), Bad);
    assert_eq!(enhanced_verdict(Access::Uav, LAYOUT_RENDER_TARGET, ACCESS_RENDER_TARGET), Bad);

    // Color render target (RTV).
    assert_eq!(enhanced_verdict(Access::Color, LAYOUT_RENDER_TARGET, ACCESS_RENDER_TARGET), Ok);
    assert_eq!(enhanced_verdict(Access::Color, LAYOUT_RENDER_TARGET, ACCESS_COMMON), Ok);
    assert_eq!(enhanced_verdict(Access::Color, LAYOUT_COMMON, ACCESS_RENDER_TARGET), Ok);
    assert_eq!(enhanced_verdict(Access::Color, LAYOUT_COMMON, ACCESS_COMMON), Common);
    assert_eq!(enhanced_verdict(Access::Color, LAYOUT_DIRECT_QUEUE_COMMON, ACCESS_COMMON), Common);
    assert_eq!(enhanced_verdict(Access::Color, LAYOUT_COMPUTE_QUEUE_COMMON, ACCESS_COMMON), Bad);
    assert_eq!(enhanced_verdict(Access::Color, LAYOUT_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE), Bad);
    assert_eq!(enhanced_verdict(Access::Color, LAYOUT_RENDER_TARGET, ACCESS_NO_ACCESS), Bad);

    // Depth/stencil write & read-only.
    assert_eq!(enhanced_verdict(Access::Depth, LAYOUT_DEPTH_STENCIL_WRITE, ACCESS_DEPTH_STENCIL_WRITE), Ok);
    assert_eq!(enhanced_verdict(Access::Depth, LAYOUT_DEPTH_STENCIL_WRITE, ACCESS_COMMON), Ok);
    assert_eq!(enhanced_verdict(Access::Depth, LAYOUT_DEPTH_STENCIL_READ, ACCESS_DEPTH_STENCIL_READ), Bad);
    assert_eq!(enhanced_verdict(Access::Depth, LAYOUT_DIRECT_QUEUE_GENERIC_READ, ACCESS_DEPTH_STENCIL_READ | ACCESS_SHADER_RESOURCE), Bad);
    assert_eq!(enhanced_verdict(Access::Depth, LAYOUT_GENERIC_READ, ACCESS_DEPTH_STENCIL_READ), Bad);
    assert_eq!(enhanced_verdict(Access::Depth, LAYOUT_COMMON, ACCESS_COMMON), Bad);
    assert_eq!(enhanced_verdict(Access::DepthReadOnly, LAYOUT_DEPTH_STENCIL_READ, ACCESS_DEPTH_STENCIL_READ), Ok);
    assert_eq!(enhanced_verdict(Access::DepthReadOnly, LAYOUT_DEPTH_STENCIL_READ, ACCESS_COMMON), Ok);
    assert_eq!(enhanced_verdict(Access::DepthReadOnly, LAYOUT_DEPTH_STENCIL_WRITE, ACCESS_DEPTH_STENCIL_WRITE), Ok);
    assert_eq!(
        enhanced_verdict(Access::DepthReadOnly, LAYOUT_DIRECT_QUEUE_GENERIC_READ, ACCESS_DEPTH_STENCIL_READ | ACCESS_SHADER_RESOURCE),
        Ok
    );
    assert_eq!(
        enhanced_verdict(Access::DepthReadOnly, LAYOUT_GENERIC_READ, ACCESS_DEPTH_STENCIL_READ | ACCESS_SHADER_RESOURCE),
        Bad
    );
    assert_eq!(enhanced_verdict(Access::DepthReadOnly, LAYOUT_GENERIC_READ, ACCESS_COMMON), Bad);
    assert_eq!(enhanced_verdict(Access::DepthReadOnly, LAYOUT_DIRECT_QUEUE_GENERIC_READ, ACCESS_SHADER_RESOURCE), Bad);
    assert_eq!(enhanced_verdict(Access::DepthReadOnly, LAYOUT_DIRECT_QUEUE_GENERIC_READ, ACCESS_DEPTH_STENCIL_WRITE), Bad);
    assert_eq!(enhanced_verdict(Access::DepthReadOnly, LAYOUT_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE), Bad);

    // Unknown/extension layouts and access bits.
    assert_eq!(enhanced_verdict(Access::Srv, 99, ACCESS_SHADER_RESOURCE), Extension);
    assert_eq!(enhanced_verdict(Access::Srv, LAYOUT_SHADER_RESOURCE, 1 << 25), Extension);
}

#[test]
fn enhanced_per_subresource_tracking_avoids_mixed_and_catches_real_mismatches() {
    let mut table = Table::default();
    let mut counts = Counts::default();
    let mip0 = SubresourceRange::single(0, 0, 0);
    let mip1 = SubresourceRange::single(1, 0, 0);
    let mips01 = SubresourceRange::Region {
        first_mip: 0,
        mip_count: 2,
        first_slice: 0,
        slice_count: 1,
        first_plane: 0,
        plane_count: 1,
    };
    table.close_list(
        &list(&[
            // Whole texture enters SHADER_RESOURCE.
            enhanced(1, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, ACCESS_NO_ACCESS, ACCESS_SHADER_RESOURCE, SubresourceRange::All),
            // Only mip 1 transitions to UNORDERED_ACCESS (mip 0 stays SHADER_RESOURCE).
            enhanced(1, LAYOUT_SHADER_RESOURCE, LAYOUT_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS, mip1),
            // Reading mip 0 as SRV and writing mip 1 as UAV are BOTH valid!
            access_range(1, Access::Srv, mip0),
            access_range(1, Access::Uav, mip1),
            // Sampling mips [0..2) hits mip 1 in UNORDERED_ACCESS -> violation caught!
            access_range(1, Access::Srv, mips01),
            // Whole-resource barrier back to SHADER_RESOURCE unifies state cleanly.
            enhanced(1, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE, SubresourceRange::All),
            access_range(1, Access::Srv, mips01),
            access_range(1, Access::Srv, mip1),
        ]),
        &mut counts,
    );
    assert_eq!((counts.reads_checked, counts.reads_bad), (4, 1));
    assert_eq!((counts.writes_checked, counts.writes_bad), (1, 0));
    assert_eq!((counts.uav_to_sample, counts.mixed, counts.layout), (1, 0, 0));
    assert_eq!(table.census(), [0, 0, 0, 1, 0, 1, 0]);
}

#[test]
fn enhanced_split_barriers_mark_pending_until_completed() {
    let mut table = Table::default();
    let mut counts = Counts::default();
    let mip0 = SubresourceRange::single(0, 0, 0);
    table.close_list(
        &list(&[
            // Begin split transition SRV -> RENDER_TARGET (before is SRV, after is Pending).
            access_range(1, Access::Srv, mip0),
            enhanced_split(
                1,
                LAYOUT_SHADER_RESOURCE,
                LAYOUT_RENDER_TARGET,
                ACCESS_SHADER_RESOURCE,
                ACCESS_RENDER_TARGET,
                0,
                SYNC_SPLIT,
                SubresourceRange::All,
            ),
            // Access while split is in flight: pending/unknown, NOT a false violation.
            access_range(1, Access::Srv, mip0),
            // Complete split transition -> now in RENDER_TARGET.
            enhanced_split(
                1,
                LAYOUT_SHADER_RESOURCE,
                LAYOUT_RENDER_TARGET,
                ACCESS_SHADER_RESOURCE,
                ACCESS_RENDER_TARGET,
                SYNC_SPLIT,
                0,
                SubresourceRange::All,
            ),
            access_range(1, Access::Color, mip0),
            // Sampling while in RENDER_TARGET is caught as rt_to_sample!
            access_range(1, Access::Srv, mip0),
        ]),
        &mut counts,
    );
    assert_eq!((counts.reads_checked, counts.reads_bad), (2, 1));
    assert_eq!((counts.declared_checked, counts.declared_bad), (1, 0));
    assert_eq!((counts.att_checked, counts.att_bad), (1, 0));
    assert_eq!((counts.rt_to_sample, counts.unknown_state, counts.mixed, counts.layout), (1, 1, 0, 0));
    assert_eq!(counts.first_bad.as_deref(), Some("0x1001:L0x2/A0x8:srv:1cd9bc634417a981"));
}

#[test]
fn enhanced_carried_per_subresource_overlay_across_lists() {
    let mut table = Table::default();
    let mut counts = Counts::default();
    let slice0 = SubresourceRange::single(0, 0, 0);
    let slice1 = SubresourceRange::single(0, 1, 0);
    // List 1 sets whole texture array to SHADER_RESOURCE.
    table.close_list(
        &list(&[enhanced(1, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, ACCESS_NO_ACCESS, ACCESS_SHADER_RESOURCE, SubresourceRange::All)]),
        &mut counts,
    );
    // List 2 transitions only slice 1 to RENDER_TARGET; slice 0 stays carried SHADER_RESOURCE.
    table.close_list(
        &list(&[
            enhanced(1, LAYOUT_SHADER_RESOURCE, LAYOUT_RENDER_TARGET, ACCESS_SHADER_RESOURCE, ACCESS_RENDER_TARGET, slice1),
            access_range(1, Access::Color, slice1),
            access_range(1, Access::Srv, slice0),
        ]),
        &mut counts,
    );
    assert_eq!((counts.att_checked, counts.att_bad), (1, 0));
    assert_eq!((counts.carried_checked, counts.carried_bad), (1, 0));
    assert_eq!((counts.mixed, counts.layout, counts.unknown_state), (0, 0, 0));
    // List 3 reads both slices without barriers: slice 0 is carried SRV (ok), slice 1 is carried RT (carried_bad).
    table.close_list(&list(&[access_range(1, Access::Srv, slice0), access_range(1, Access::Srv, slice1)]), &mut counts);
    assert_eq!((counts.carried_checked, counts.carried_bad), (3, 1));
}

#[test]
fn enhanced_realistic_frame_sequence_checks_all_accesses_with_zero_layout_or_mixed() {
    let mut table = Table::default();
    let mut counts = Counts::default();
    let p0 = SubresourceRange::single(0, 0, 0);
    let p1 = SubresourceRange::single(0, 0, 1);
    table.close_list(
        &list(&[
            // Color target 1: RT -> SRV.
            enhanced(1, LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET, ACCESS_NO_ACCESS, ACCESS_RENDER_TARGET, SubresourceRange::All),
            access_range(1, Access::Color, p0),
            enhanced(1, LAYOUT_RENDER_TARGET, LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE, ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE, SubresourceRange::All),
            access_range(1, Access::Srv, p0),
            // Depth-stencil 2: plane 0 (depth) -> DSV write -> DSV read + SRV, plane 1 (stencil) stays in DSV write.
            enhanced(2, LAYOUT_UNDEFINED, LAYOUT_DEPTH_STENCIL_WRITE, ACCESS_NO_ACCESS, ACCESS_DEPTH_STENCIL_WRITE, SubresourceRange::All),
            access_range(2, Access::Depth, p0),
            enhanced(2, LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_DEPTH_STENCIL_READ, ACCESS_DEPTH_STENCIL_WRITE, ACCESS_DEPTH_STENCIL_READ | ACCESS_SHADER_RESOURCE, p0),
            access_range(2, Access::DepthReadOnly, p0),
            access_range(2, Access::Srv, p0),
            // Compute UAV 3: COMPUTE_QUEUE_UNORDERED_ACCESS -> GENERIC_READ.
            enhanced(3, LAYOUT_COMMON, LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS, ACCESS_COMMON, ACCESS_UNORDERED_ACCESS, SubresourceRange::All),
            access_range(3, Access::Uav, p0),
            enhanced(3, LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS, LAYOUT_GENERIC_READ, ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE, SubresourceRange::All),
            access_range(3, Access::Srv, p0),
            // Stencil plane 1 still valid for DSV write (independent of plane 0).
            access_range(2, Access::Depth, p1),
        ]),
        &mut counts,
    );
    assert_eq!((counts.reads_checked, counts.reads_bad), (3, 0));
    assert_eq!((counts.writes_checked, counts.writes_bad), (1, 0));
    assert_eq!((counts.att_checked, counts.att_bad), (4, 0));
    assert_eq!((counts.layout, counts.mixed, counts.unknown_state), (0, 0, 0));
    assert_eq!(counts.first_bad, None);
}

#[test]
fn d3d12_subresource_and_view_range_decoding() {
    // ALL_SUBRESOURCES -> All.
    assert_eq!(subresource_range_from_d3d12(Some((4, 2, 1)), ALL_SUBRESOURCES, 0, 0, 0, 0, 0), SubresourceRange::All);
    // Flat subresource index 5 on (mips=4, slices=2, planes=1) -> mip 1, slice 1, plane 0.
    assert_eq!(subresource_range_from_d3d12(Some((4, 2, 1)), 5, 0, 0, 0, 0, 0), SubresourceRange::single(1, 1, 0));
    // Full range collapses to All.
    assert_eq!(subresource_range_from_d3d12(Some((4, 2, 1)), 0, 4, 0, 2, 0, 1), SubresourceRange::All);
    // Partial range stays Region.
    assert_eq!(
        subresource_range_from_d3d12(Some((4, 2, 1)), 1, 2, 0, 1, 0, 1),
        SubresourceRange::Region { first_mip: 1, mip_count: 2, first_slice: 0, slice_count: 1, first_plane: 0, plane_count: 1 }
    );
    // SRV TEXTURE2DARRAY (dim=5): mips [1..3), slices [2..5), plane 0.
    let srv_desc = [0, 5, 0, 0, 1, 2, 2, 3, 0, 0];
    assert_eq!(
        srv_subresource_range(Some((6, 8, 1)), Some(&srv_desc)),
        SubresourceRange::Region { first_mip: 1, mip_count: 2, first_slice: 2, slice_count: 3, first_plane: 0, plane_count: 1 }
    );
    // UAV TEXTURE2D (dim=4): mip 2, plane 0.
    let uav_desc = [0, 4, 2, 0, 0, 0, 0, 0, 0, 0];
    assert_eq!(uav_subresource_range(Some((6, 1, 1)), Some(&uav_desc)), SubresourceRange::single(2, 0, 0));
}

const SYNC_PIXEL_SHADING: u32 = 0x10;
const SYNC_RENDER_TARGET: u32 = 0x40;

#[test]
fn an_access_only_barrier_keeps_the_layout() {
    let mut table = Table::default();
    let mut counts = Counts::default();
    table.close_list(
        &list(&[
            enhanced(1, LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS, ACCESS_NO_ACCESS, ACCESS_UNORDERED_ACCESS, SubresourceRange::All),
            access(1, Access::Uav),
            // UNDEFINED -> UNDEFINED flushes memory and leaves the layout as it is.
            enhanced(1, LAYOUT_UNDEFINED, LAYOUT_UNDEFINED, ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS, SubresourceRange::All),
            access(1, Access::Uav),
            // Without a layout to keep, the access is not judged.
            enhanced(2, LAYOUT_UNDEFINED, LAYOUT_UNDEFINED, ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE, SubresourceRange::All),
            access(2, Access::Srv),
        ]),
        &mut counts,
    );
    assert_eq!((counts.writes_checked, counts.writes_bad, counts.reads_bad), (2, 0, 0));
    assert_eq!(counts.unknown_state, 1);
}

#[test]
fn an_undefined_before_declares_nothing_unless_sync_none() {
    let mut table = Table::default();
    let mut counts = Counts::default();
    let all = SubresourceRange::All;
    table.close_list(
        &list(&[
            enhanced(1, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, ACCESS_NO_ACCESS, ACCESS_SHADER_RESOURCE, all),
            enhanced(2, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, ACCESS_NO_ACCESS, ACCESS_SHADER_RESOURCE, all),
        ]),
        &mut counts,
    );
    let mut counts = Counts::default();
    table.close_list(
        &list(&[
            access(1, Access::Srv),
            access(2, Access::Srv),
            // A discard after the read: the previous layout is irrelevant, the read was legal.
            enhanced_split(1, LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET, ACCESS_NO_ACCESS, ACCESS_RENDER_TARGET,
                SYNC_PIXEL_SHADING, SYNC_RENDER_TARGET, all),
            // `SYNC_NONE` promises no access before it in the list: the read breaks that.
            enhanced(2, LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET, ACCESS_NO_ACCESS, ACCESS_RENDER_TARGET, all),
            access(1, Access::Color),
            access(2, Access::Color),
        ]),
        &mut counts,
    );
    assert_eq!((counts.reads_checked, counts.reads_bad, counts.declared_bad), (1, 1, 1));
    assert_eq!((counts.att_checked, counts.att_bad, counts.unknown_state), (2, 0, 1));
}

#[test]
fn the_entry_cap_forgets_rather_than_exposes_an_older_state() {
    let mut table = Table::default();
    let mut counts = Counts::default();
    let mut events =
        vec![enhanced(1, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, ACCESS_NO_ACCESS, ACCESS_SHADER_RESOURCE, SubresourceRange::All)];
    for slice in 0..=EnhancedMap::MAX_ENTRIES as u16 {
        let range = SubresourceRange::single(0, slice, 0);
        events.push(enhanced(1, LAYOUT_SHADER_RESOURCE, LAYOUT_RENDER_TARGET, ACCESS_SHADER_RESOURCE, ACCESS_RENDER_TARGET, range));
    }
    events.push(access_range(1, Access::Color, SubresourceRange::single(0, 0, 0)));
    events.push(access_range(1, Access::Color, SubresourceRange::single(0, EnhancedMap::MAX_ENTRIES as u16, 0)));
    table.close_list(&list(&events), &mut counts);
    assert_eq!((counts.att_checked, counts.att_bad, counts.unknown_state), (1, 0, 1));
}

#[test]
fn enhanced_depth_readonly_in_direct_queue_generic_read_is_valid() {
    let mut table = Table::default();
    let mut counts = Counts::default();
    let p0 = SubresourceRange::single(0, 0, 0);
    // Reproduces the exact `L0x13/A0xc0:dsr` case from w2-ss-p1b-e12ac-census.
    let acc_dsr_srv = ACCESS_DEPTH_STENCIL_READ | ACCESS_SHADER_RESOURCE;
    assert_eq!(LAYOUT_DIRECT_QUEUE_GENERIC_READ, 0x13);
    assert_eq!(acc_dsr_srv, 0xc0);
    table.close_list(
        &list(&[
            enhanced(1, LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_DIRECT_QUEUE_GENERIC_READ, ACCESS_DEPTH_STENCIL_WRITE, acc_dsr_srv, SubresourceRange::All),
            access_range(1, Access::DepthReadOnly, p0),
            access_range(1, Access::Srv, p0),
            enhanced(2, LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_DEPTH_STENCIL_READ, ACCESS_DEPTH_STENCIL_WRITE, ACCESS_DEPTH_STENCIL_READ, SubresourceRange::All),
            access_range(2, Access::DepthReadOnly, p0),
        ]),
        &mut counts,
    );
    assert_eq!((counts.att_checked, counts.att_bad), (2, 0));
    assert_eq!((counts.reads_checked, counts.reads_bad), (1, 0));
    assert_eq!(counts.first_bad, None);
}

#[test]
fn enhanced_depth_write_in_read_only_layout_is_bad() {
    let mut table = Table::default();
    let mut counts = Counts::default();
    let p0 = SubresourceRange::single(0, 0, 0);
    let acc_dsr_srv = ACCESS_DEPTH_STENCIL_READ | ACCESS_SHADER_RESOURCE;
    table.close_list(
        &list(&[
            enhanced(1, LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_DIRECT_QUEUE_GENERIC_READ, ACCESS_DEPTH_STENCIL_WRITE, acc_dsr_srv, SubresourceRange::All),
            access_range(1, Access::Depth, p0),
            enhanced(2, LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_DEPTH_STENCIL_READ, ACCESS_DEPTH_STENCIL_WRITE, ACCESS_DEPTH_STENCIL_READ, SubresourceRange::All),
            access_range(2, Access::Depth, p0),
        ]),
        &mut counts,
    );
    assert_eq!((counts.att_checked, counts.att_bad), (2, 2));
    assert_eq!(counts.first_bad.as_deref(), Some("0x1001:L0x13/A0xc0:ds:1cd9bc634417a981"));
}

#[test]
fn carried_state_follows_execute_order_not_close_order() {
    let p0 = SubresourceRange::single(0, 0, 0);
    // Title records list B and list A in parallel and closes them in order [B, A],
    // then submits ExecuteCommandLists([A, B]).
    // List A transitions texture 1 from RENDER_TARGET -> SHADER_RESOURCE.
    // List B samples texture 1 without a local barrier (relies on carried state from A).
    let list_b = list(&[access_range(1, Access::Srv, p0)]);
    let list_a = list(&[
        enhanced(1, LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET, ACCESS_NO_ACCESS, ACCESS_RENDER_TARGET, SubresourceRange::All),
        access_range(1, Access::Color, p0),
        enhanced(1, LAYOUT_RENDER_TARGET, LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE, ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE, SubresourceRange::All),
    ]);
    // Prior frame left texture 1 in RENDER_TARGET.
    let prior = list(&[
        enhanced(1, LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET, ACCESS_NO_ACCESS, ACCESS_RENDER_TARGET, SubresourceRange::All),
    ]);

    // Execute order [prior, A, B]: carried state into B is SHADER_RESOURCE -> 0 carried_bad.
    let mut table_exec = Table::default();
    let mut counts_exec = Counts::default();
    for l in [&prior, &list_a, &list_b] {
        table_exec.close_list(l, &mut counts_exec);
    }
    assert!(counts_exec.carried_checked > 0);
    assert_eq!(counts_exec.carried_bad, 0);

    // Reverse / close order [prior, B, A]: B sees RENDER_TARGET -> carried_bad > 0.
    let mut table_close = Table::default();
    let mut counts_close = Counts::default();
    for l in [&prior, &list_b, &list_a] {
        table_close.close_list(l, &mut counts_close);
    }
    assert!(counts_close.carried_checked > 0);
    assert!(counts_close.carried_bad > 0);
}

#[test]
fn flush_emits_incomplete_window_once_and_skips_empty_window() {
    let mut contract = Contract::default();
    // Empty contract: nothing to flush.
    assert_eq!(contract.flush(), None);

    // Partial window (< WINDOW_FRAMES): close_list does not emit yet, flush() emits it.
    assert_eq!(contract.close_list(&list(&[barrier(1, SRV, RENDER_TARGET), access(1, Access::Color)]), 10), None);
    assert_eq!(contract.close_list(&list(&[access(1, Access::Color)]), 45), None);
    let flushed = contract.flush().expect("incomplete window must flush");
    assert_eq!((flushed.frame, flushed.frames, flushed.counts.lists), (45, 35, 2));
    assert_eq!((flushed.counts.att_checked, flushed.counts.carried_checked), (1, 1));
    let text = line(flushed.frame, flushed.frames, &flushed.counts, flushed.census, (0, 0));
    assert!(text.starts_with("[vm-state-contract] frame=45 frames=35 lists=2 "), "{text}");

    // Repeated flush on now-empty window does not duplicate an empty line.
    assert_eq!(contract.flush(), None);
}
