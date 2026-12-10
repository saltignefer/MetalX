//! `gameinput.dll`: input devices from the host. Gamepads come from XInput
//! (host slots 0-3). With no pad connected, PC controls drive a stand-in
//! gamepad. The keyboard and focused mouse also have native devices. A poll
//! thread records changes and runs callbacks on connect and disconnect.
#![allow(non_snake_case)]
// Title code calls these through the objects, passing pointers the real API
// would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::VecDeque;
use std::ffi::c_void;
use std::ops::Deref;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Condvar, LazyLock, Mutex, MutexGuard, PoisonError};
use std::thread::ThreadId;
use std::time::{Duration, Instant};

use super::xasync::{E_INVALIDARG, E_NOTIMPL};
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleExport, HleModule};

pub mod active_input;
#[cfg(windows)]
mod cursor;
mod handoff;
mod record_replay;

pub use active_input::{InputFamily, active_prompt_family};

/// The documented errors.
pub const DEVICE_DISCONNECTED: HRESULT = 0x838A_0001_u32 as i32;
pub const DEVICE_NOT_FOUND: HRESULT = 0x838A_0002_u32 as i32;
pub const READING_NOT_FOUND: HRESULT = 0x838A_0003_u32 as i32;
pub const REFERENCE_TOO_OLD: HRESULT = 0x838A_0004_u32 as i32;
const E_NOINTERFACE: HRESULT = 0x8000_4002_u32 as i32;

/// Input kinds (bits) our devices have.
const KEYBOARD_KIND: u32 = 0x10;
const MOUSE_KIND: u32 = 0x20;
const GAMEPAD_KIND: u32 = 0x4_0000;
/// Device status of a connected device: connected, input enabled.
const STATUS_CONNECTED: u32 = 0x3;
const ASYNC_ENUMERATION: u32 = 1;

/// Gamepad buttons; the title maps each bit to one of its pad buttons.
const MENU: u32 = 0x1;
const VIEW: u32 = 0x2;
const A: u32 = 0x4;
const B: u32 = 0x8;
const X: u32 = 0x10;
const Y: u32 = 0x20;
const UP: u32 = 0x40;
const DOWN: u32 = 0x80;
const LEFT: u32 = 0x100;
const RIGHT: u32 = 0x200;
const LEFT_SHOULDER: u32 = 0x400;
const RIGHT_SHOULDER: u32 = 0x800;
const LEFT_STICK: u32 = 0x1000;
const RIGHT_STICK: u32 = 0x2000;

/// Devices: host pad slots, the stand-in pad, keyboard and mouse.
const PADS: usize = 4;
const FALLBACK: usize = PADS;
const KEYBOARD: usize = PADS + 1;
const MOUSE: usize = PADS + 2;
const DEVICES: usize = MOUSE + 1;

/// Readings kept per device for next/previous lookups.
const HISTORY_US: u64 = 500_000;
const POLL: Duration = Duration::from_millis(8);

const MOUSE_LEFT: u32 = 1 << 0;
const MOUSE_RIGHT: u32 = 1 << 1;
const MOUSE_MIDDLE: u32 = 1 << 2;
#[cfg(any(windows, test))]
const MOUSE_X1: u32 = 1 << 3;
#[cfg(any(windows, test))]
const MOUSE_X2: u32 = 1 << 4;

const ENTER: u8 = 0x0D;
const ESC: u8 = 0x1B;

/// The stand-in pad's digital buttons. Letters name the US key positions.
const FALLBACK_BUTTONS: &[(u8, u32)] = &[
    (ESC, MENU),
    (b'M', VIEW),
    (b'V', VIEW),
    (ENTER, A),
    (0xA0, A), // Left Shift
    (0x08, B), // Backspace
    (b'R', B),
    (0x20, X), // Space
    (b'E', Y),
    (b'F', Y),
    (0x26, UP),
    (b'1', UP),
    (0x28, DOWN),
    (b'2', DOWN),
    (0x25, LEFT),
    (b'3', LEFT),
    (0x27, RIGHT),
    (b'4', RIGHT),
    (0x09, LEFT_SHOULDER), // Tab
    (b'Q', RIGHT_SHOULDER),
    (0xA2, LEFT_STICK), // Left Ctrl
    (b'C', LEFT_STICK),
    (b'G', RIGHT_STICK),
];

/// Set 1 scan codes for the stand-in pad's letter keys, named by their US labels.
const LETTER_POSITIONS: [(u32, u8); 16] = [
    (0x10, b'Q'),
    (0x11, b'W'),
    (0x12, b'E'),
    (0x13, b'R'),
    (0x17, b'I'),
    (0x1E, b'A'),
    (0x1F, b'S'),
    (0x20, b'D'),
    (0x21, b'F'),
    (0x22, b'G'),
    (0x24, b'J'),
    (0x25, b'K'),
    (0x26, b'L'),
    (0x2E, b'C'),
    (0x2F, b'V'),
    (0x32, b'M'),
];

#[cfg(any(windows, test))]
fn letter_position(vk: u8) -> Option<u32> {
    LETTER_POSITIONS.iter().find_map(|&(scan, letter)| (letter == vk).then_some(scan))
}

fn pad_key(key: &KeyState) -> u8 {
    match LETTER_POSITIONS.iter().find(|&&(scan, _)| scan == key.scan_code) {
        Some(&(_, letter)) => letter,
        None if key.virtual_key.is_ascii_uppercase() => 0,
        None => key.virtual_key,
    }
}

/// A gamepad reading: triggers 0 to 1, sticks -1 to 1 (up positive).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct PadState {
    buttons: u32,
    left_trigger: f32,
    right_trigger: f32,
    left_x: f32,
    left_y: f32,
    right_x: f32,
    right_y: f32,
}

#[cfg(any(windows, test))]
#[derive(Default)]
struct PadConnections {
    seen_input: [bool; PADS],
}

#[cfg(any(windows, test))]
impl PadConnections {
    fn filter(&mut self, pads: [Option<PadState>; PADS]) -> [Option<PadState>; PADS] {
        // A wireless receiver can report an all-zero state with its pad off.
        std::array::from_fn(|slot| {
            let pad = pads[slot];
            self.seen_input[slot] =
                pad.is_some_and(|pad| self.seen_input[slot] || pad != PadState::default());
            pad.filter(|_| self.seen_input[slot])
        })
    }
}

/// One key held down: scan code (0xE0xx when extended), character, key.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct KeyState {
    scan_code: u32,
    code_point: u32,
    virtual_key: u8,
    dead_key: bool,
}

const _: () = assert!(size_of::<KeyState>() == 12 && size_of::<PadState>() == 28);

/// GameInput v0 mouse state. The four signed axes are cumulative.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct MouseState {
    buttons: u32,
    position_x: i64,
    position_y: i64,
    wheel_x: i64,
    wheel_y: i64,
}
const _: () = assert!(
    size_of::<MouseState>() == 40
        && std::mem::offset_of!(MouseState, position_x) == 8
        && std::mem::offset_of!(MouseState, wheel_x) == 24
);

#[derive(Clone, Debug, PartialEq)]
struct InputSample {
    pads: [Option<PadState>; PADS],
    pad_connected: [bool; PADS],
    pad_families: [InputFamily; PADS],
    keys: Vec<KeyState>,
    scripted_keys: Vec<u8>,
    focused: bool,
    mouse: Option<MouseState>,
    look: (f32, f32),
    handoff: handoff::Signal,
}

impl Default for InputSample {
    fn default() -> Self {
        Self {
            pads: [None; PADS],
            pad_connected: [false; PADS],
            pad_families: [InputFamily::default(); PADS],
            keys: Vec::new(),
            scripted_keys: Vec::new(),
            focused: true,
            mouse: None,
            look: (0.0, 0.0),
            handoff: handoff::Signal::default(),
        }
    }
}

/// Host input, or a fake in tests.
trait Source: Send {
    fn sample(&mut self) -> InputSample;
    /// Motor speeds: low frequency (left), high frequency (right).
    fn rumble(&mut self, slot: usize, low: u16, high: u16);
    /// Dual-input notification of whether mouse capture is currently allowed.
    fn set_capture_allowed(&mut self, _allowed: bool) {}
}

fn dual_input_enabled() -> bool {
    static ENABLED: LazyLock<bool> = LazyLock::new(|| {
        victory_flags::flag_var!("VICTORY_INPUT_DUAL")
            .is_some_and(|v| v.trim() == "1")
    });
    *ENABLED
}

fn fallback(keys: &[KeyState], mouse: u32, look: (f32, f32)) -> PadState {
    let held = |vk| keys.iter().any(|k| pad_key(k) == vk);
    let on = |vk| u8::from(held(vk)) as f32;
    let buttons = FALLBACK_BUTTONS
        .iter()
        .filter(|(vk, _)| held(*vk))
        .fold(0, |all, (_, bit)| all | bit);
    PadState {
        buttons: buttons
            | if mouse & MOUSE_MIDDLE != 0 {
                RIGHT_STICK
            } else {
                0
            },
        left_trigger: u8::from(mouse & MOUSE_RIGHT != 0).into(),
        right_trigger: u8::from(mouse & MOUSE_LEFT != 0).into(),
        left_x: on(b'D') - on(b'A'),
        left_y: on(b'W') - on(b'S'),
        right_x: if look.0 == 0.0 {
            on(b'L') - on(b'J')
        } else {
            look.0
        },
        right_y: if look.1 == 0.0 {
            on(b'I') - on(b'K')
        } else {
            look.1
        },
    }
}

#[repr(C)]
struct Table<const N: usize>([*const (); N]);
// SAFETY: function addresses only.
unsafe impl<const N: usize> Sync for Table<N> {}

/// The input object; one per hub.
#[repr(C)]
pub struct Object {
    vtable: &'static Table<22>,
    hub: *const Hub,
}

#[repr(C)]
pub struct Device {
    vtable: &'static Table<21>,
    hub: *const Hub,
    index: usize,
    info: DeviceInfo,
}

/// What a device says about itself. The title reads `id` (+0x20); the rest
/// follows the public layout and is zero where we have nothing to say.
#[repr(C)]
#[derive(Default)]
#[allow(dead_code)] // read by title code
struct DeviceInfo {
    size: u32,
    vendor: u16,
    product: u16,
    revision: u16,
    interface: u8,
    collection: u8,
    usage: [u16; 2],
    versions: [u16; 8],
    id: [u8; 32],
    root_id: [u8; 32],
    family: i32,
    capabilities: u32,
    supported_input: u32,
    rumble_motors: u32,
    /// Counts and optional detail pointers.
    rest: [u64; 26],
}

const _: () = assert!(std::mem::offset_of!(DeviceInfo, id) == 0x20);

fn kind(index: usize) -> u32 {
    match index {
        KEYBOARD => KEYBOARD_KIND,
        MOUSE => MOUSE_KIND,
        _ => GAMEPAD_KIND,
    }
}

impl Device {
    fn new(index: usize) -> Device {
        let mut id = [0; 32];
        id[..7].copy_from_slice(b"victory");
        id[31] = index as u8 + 1;
        let info = DeviceInfo {
            size: size_of::<DeviceInfo>() as u32,
            id,
            root_id: id,
            supported_input: kind(index),
            // Low and high frequency.
            rumble_motors: if index < PADS { 0x3 } else { 0 },
            ..Default::default()
        };
        Device {
            vtable: &DEVICE,
            hub: std::ptr::null(),
            index,
            info,
        }
    }

    fn hub(&self) -> &'static Hub {
        // SAFETY: set by `Hub::new`; hubs are never freed.
        unsafe { &*self.hub }
    }
}

#[derive(PartialEq)]
enum Value {
    Pad(PadState),
    Keys(Vec<KeyState>),
    Mouse(MouseState),
}

#[repr(C)]
pub struct Reading {
    vtable: &'static Table<25>,
    refs: AtomicU32,
    device: *const Device,
    sequence: u64,
    timestamp: u64,
    value: Value,
    handoff: Option<handoff::Phase>,
}

impl Reading {
    fn kind(&self) -> u32 {
        match self.value {
            Value::Pad(_) => GAMEPAD_KIND,
            Value::Keys(_) => KEYBOARD_KIND,
            Value::Mouse(_) => MOUSE_KIND,
        }
    }
}

/// A counted reference to a reading.
struct Ref(NonNull<Reading>);

impl Ref {
    fn new(reading: Reading) -> Ref {
        Ref(NonNull::from(Box::leak(Box::new(reading))))
    }

    /// Another reference, for the title.
    fn share(&self) -> *const Reading {
        reading_add_ref(self.0.as_ptr());
        self.0.as_ptr()
    }
}

impl Deref for Ref {
    type Target = Reading;
    fn deref(&self) -> &Reading {
        // SAFETY: we hold a reference, so it is alive.
        unsafe { self.0.as_ref() }
    }
}

impl Drop for Ref {
    fn drop(&mut self) {
        reading_release(self.0.as_ptr());
    }
}

type DeviceCallback = extern "system" fn(u64, *mut c_void, *const Device, u64, u32, u32);

#[derive(Clone, Copy)]
struct Registration {
    token: u64,
    /// One device's address, or 0 for any.
    device: usize,
    kind: u32,
    status: u32,
    context: usize,
    callback: DeviceCallback,
}

impl Registration {
    fn matches(&self, devices: &[Device; DEVICES], index: usize) -> bool {
        kind(index) & self.kind != 0
            && (self.device == 0 || self.device == &devices[index] as *const Device as usize)
    }

    fn event(&self, device: usize, timestamp: u64, current: u32, previous: u32) -> Event {
        Event {
            registration: *self,
            device,
            timestamp,
            current,
            previous,
        }
    }
}

struct Event {
    registration: Registration,
    device: usize,
    timestamp: u64,
    current: u32,
    previous: u32,
}

#[derive(Default)]
struct Slot {
    connected: bool,
    sequence: u64,
    history: VecDeque<Ref>,
}

struct State {
    slots: [Slot; DEVICES],
    handoff: handoff::Phase,
    active_input: active_input::ActiveInputState,
    dual_input: bool,
    active_gamepad: usize,
    last_capture_allowed: Option<bool>,
    callbacks: Vec<Registration>,
    /// Asynchronous enumerations, delivered by the next poll.
    pending: Vec<Event>,
    /// Device callbacks running now: token and thread.
    running: Vec<(u64, ThreadId)>,
}

pub struct Hub {
    object: Object,
    devices: [Device; DEVICES],
    /// Single lock-free active prompt family cell updated by the poll thread.
    prompt_slot: &'static active_input::PromptSlot,
    /// Apart from the state: XInput can be slow, and the title reads
    /// readings every frame.
    source: Mutex<Box<dyn Source>>,
    state: Mutex<State>,
    /// A device callback returned.
    returned: Condvar,
}

fn lock<T: ?Sized>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

// SAFETY: the back pointers are set before the hub is shared and never
// change; what changes sits behind the mutex or is atomic.
unsafe impl Send for Hub {}
// SAFETY: as above.
unsafe impl Sync for Hub {}

static START: LazyLock<Instant> = LazyLock::new(Instant::now);

/// Microseconds, the clock of every timestamp we hand out.
fn now() -> u64 {
    START.elapsed().as_micros() as u64
}

impl Hub {
    #[cfg(test)]
    fn new(source: Box<dyn Source>) -> &'static Hub {
        Self::new_with_config(
            source,
            active_input::PromptMode::Off,
            false,
            Box::leak(Box::new(active_input::PromptSlot::new(None))),
        )
    }

    fn new_with_config(
        source: Box<dyn Source>,
        mode: active_input::PromptMode,
        dual_input: bool,
        prompt_slot: &'static active_input::PromptSlot,
    ) -> &'static Hub {
        prompt_slot.store(mode.initial_family());
        let hub = Box::into_raw(Box::new(Hub {
            object: Object {
                vtable: &INPUT,
                hub: std::ptr::null(),
            },
            devices: std::array::from_fn(Device::new),
            prompt_slot,
            source: Mutex::new(source),
            state: Mutex::new(State {
                slots: Default::default(),
                handoff: Default::default(),
                active_input: active_input::ActiveInputState::new(mode, dual_input),
                dual_input,
                active_gamepad: FALLBACK,
                last_capture_allowed: None,
                callbacks: Vec::new(),
                pending: Vec::new(),
                running: Vec::new(),
            }),
            returned: Condvar::new(),
        }));
        // SAFETY: just allocated and never freed; nothing else sees it yet.
        unsafe {
            (*hub).object.hub = hub;
            for device in &mut (*hub).devices {
                device.hub = hub;
            }
            &*hub
        }
    }

    /// A hub over the host's input, polled from now on.
    fn start(source: Box<dyn Source>) -> &'static Hub {
        let hub = Hub::new_with_config(
            source,
            active_input::configured_mode(),
            dual_input_enabled(),
            victory_core::global_prompt_slot(),
        );
        hub.poll();
        std::thread::spawn(move || {
            loop {
                std::thread::sleep(POLL);
                hub.poll();
            }
        });
        hub
    }

    #[cfg(test)]
    fn active_prompt_family(&self) -> Option<InputFamily> {
        self.prompt_slot.load()
    }

    fn state(&self) -> MutexGuard<'_, State> {
        lock(&self.state)
    }

    /// Reads the host once; device callbacks run on the calling thread.
    fn poll(&self) {
        let sample = lock(&self.source).sample();
        self.poll_sample(sample, now());
    }

    #[cfg(test)]
    fn poll_at(&self, now: u64) {
        let sample = lock(&self.source).sample();
        self.poll_sample(sample, now);
    }

    fn poll_sample(&self, sample: InputSample, now: u64) {
        let (events, capture_allowed) = self
            .state()
            .poll_at(&self.devices, self.prompt_slot, sample, now);
        if let Some(allowed) = capture_allowed {
            lock(&self.source).set_capture_allowed(allowed);
        }
        self.deliver(events);
    }

    /// Runs callbacks, never under our lock: they call back into us. One
    /// unregistered since the event was taken does not run, and
    /// `UnregisterCallback` waits for one that runs.
    fn deliver(&self, events: Vec<Event>) {
        let me = std::thread::current().id();
        for e in events {
            let r = e.registration;
            {
                let mut state = self.state();
                if !state.callbacks.iter().any(|c| c.token == r.token) {
                    continue;
                }
                state.running.push((r.token, me));
            }
            (r.callback)(
                r.token,
                r.context as *mut c_void,
                &self.devices[e.device],
                e.timestamp,
                e.current,
                e.previous,
            );
            let mut state = self.state();
            if let Some(i) = state.running.iter().position(|&x| x == (r.token, me)) {
                state.running.swap_remove(i);
            }
            self.returned.notify_all();
        }
    }

    fn index(&self, device: *const Device) -> Option<usize> {
        self.devices.iter().position(|d| std::ptr::eq(d, device))
    }
}

impl State {
    fn poll_at(
        &mut self,
        devices: &[Device; DEVICES],
        prompt_slot: &active_input::PromptSlot,
        sample: InputSample,
        now: u64,
    ) -> (Vec<Event>, Option<bool>) {
        let InputSample {
            pads,
            pad_connected,
            pad_families,
            keys,
            scripted_keys,
            focused,
            mouse,
            look,
            handoff,
        } = sample;
        self.handoff.signal(handoff);
        self.active_input.observe_sample(
            prompt_slot,
            &pads,
            &pad_connected,
            &pad_families,
            &keys,
            &scripted_keys,
            focused,
            mouse,
            now,
        );
        let mut events = std::mem::take(&mut self.pending);
        let buttons = mouse.map_or(0, |mouse| mouse.buttons);
        if !self.dual_input {
            let first_pad = pads.iter().position(Option::is_some).unwrap_or(FALLBACK);
            let mut update = |index, mut value| {
                let handoff = match &mut value {
                    Some(Value::Pad(pad)) if index == first_pad => self.handoff.apply(pad),
                    _ => None,
                };
                self.update(devices, index, value, handoff, now, &mut events);
            };
            for (slot, pad) in pads.into_iter().enumerate() {
                update(slot, pad.map(Value::Pad));
            }
            let fallback =
                (first_pad == FALLBACK).then(|| Value::Pad(fallback(&keys, buttons, look)));
            update(FALLBACK, fallback);
            update(KEYBOARD, Some(Value::Keys(keys)));
            update(MOUSE, mouse.map(Value::Mouse));
            return (events, None);
        }

        let active_family = self.active_input.active_family();
        let active_pad = if active_family == InputFamily::KeyboardMouse {
            FALLBACK
        } else if let Some(slot) = self.active_input.active_pad_slot()
            && pads[slot].is_some()
        {
            slot
        } else {
            pads.iter().position(Option::is_some).unwrap_or(FALLBACK)
        };
        self.active_gamepad = active_pad;

        let mut update = |index, mut value| {
            let handoff = match &mut value {
                Some(Value::Pad(pad)) if index == active_pad => self.handoff.apply(pad),
                _ => None,
            };
            self.update(devices, index, value, handoff, now, &mut events);
        };
        for (slot, pad) in pads.into_iter().enumerate() {
            let routed = pad.map(|p| {
                Value::Pad(if focused && slot == active_pad {
                    p
                } else {
                    PadState::default()
                })
            });
            update(slot, routed);
        }
        let fallback_state = if focused && active_pad == FALLBACK {
            fallback(&keys, buttons, look)
        } else {
            PadState::default()
        };
        update(FALLBACK, Some(Value::Pad(fallback_state)));
        let routed_keys = if focused && active_pad == FALLBACK {
            keys
        } else {
            Vec::new()
        };
        update(KEYBOARD, Some(Value::Keys(routed_keys)));
        let routed_mouse = if !focused {
            None
        } else if active_pad == FALLBACK {
            mouse.map(Value::Mouse)
        } else {
            mouse.map(|mut m| {
                m.buttons = 0;
                Value::Mouse(m)
            })
        };
        update(MOUSE, routed_mouse);

        let capture_allowed = focused && active_family == InputFamily::KeyboardMouse;
        let capture_update = (self.last_capture_allowed != Some(capture_allowed)).then(|| {
            self.last_capture_allowed = Some(capture_allowed);
            capture_allowed
        });
        (events, capture_update)
    }

    /// Records a device's state: a reading when it changed, callbacks when
    /// the device came or went.
    fn update(
        &mut self,
        devices: &[Device; DEVICES],
        index: usize,
        value: Option<Value>,
        handoff: Option<handoff::Phase>,
        now: u64,
        events: &mut Vec<Event>,
    ) {
        let slot = &mut self.slots[index];
        let was = slot.connected;
        slot.connected = value.is_some();
        if let Some(value) = value
            && (!was || slot.history.back().is_none_or(|r| r.value != value || r.handoff != handoff))
        {
            slot.sequence += 1;
            slot.history.push_back(Ref::new(Reading {
                vtable: &READING,
                refs: AtomicU32::new(1),
                device: &devices[index],
                sequence: slot.sequence,
                timestamp: now,
                value,
                handoff,
            }));
        }
        // Keep one predecessor so a reader can advance into the retained
        // window after a quiet period, even when the input was a short tap.
        let cutoff = now.saturating_sub(HISTORY_US);
        while slot.history.get(1).is_some_and(|r| r.timestamp < cutoff) {
            slot.history.pop_front();
        }
        if was != slot.connected {
            tracing::info!(
                device = index,
                kind = kind(index),
                connected = !was,
                "input device"
            );
            if index == MOUSE && !slot.connected {
                slot.history.clear();
            }
            let (current, previous) = if was {
                (0, STATUS_CONNECTED)
            } else {
                (STATUS_CONNECTED, 0)
            };
            events.extend(
                self.callbacks
                    .iter()
                    .filter(|r| r.matches(devices, index) && r.status & STATUS_CONNECTED != 0)
                    .map(|r| r.event(index, now, current, previous)),
            );
        }
    }
}

#[cfg(windows)]
fn host() -> Box<dyn Source> {
    Box::new(host::Host::default())
}

#[cfg(not(windows))]
fn host() -> Box<dyn Source> {
    struct Nothing;
    impl Source for Nothing {
        fn sample(&mut self) -> InputSample {
            InputSample::default()
        }
        fn rumble(&mut self, _: usize, _: u16, _: u16) {}
    }
    Box::new(Nothing)
}

fn handoff_dir() -> Option<std::ffi::OsString> {
    std::env::var_os("VICTORY_GAMEINPUT_HANDOFF_DIR").filter(|path| !path.is_empty())
}

static HUB: LazyLock<&'static Hub> = LazyLock::new(|| {
    Hub::start(record_replay::configure_source(
        host(),
        handoff_dir().is_some(),
    ))
});

type This = *const Object;
type Out = *mut *const c_void;

/// The DLL's only export (ordinal 1): the input object, static and shared.
pub extern "system" fn GameInputCreate(out: *mut This) -> HRESULT {
    tracing::info!("GameInputCreate");
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null; the title passes room for a pointer.
    unsafe { out.write(&HUB.object) };
    S_OK
}

fn hub(this: This) -> &'static Hub {
    // SAFETY: `this` is a hub's object; hubs are never freed.
    unsafe { &*(*this).hub }
}

/// Clears a COM out pointer and returns `hr`.
fn fail(out: Out, hr: HRESULT) -> HRESULT {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a pointer.
        unsafe { out.write(std::ptr::null()) };
    }
    hr
}

/// Gives the title a reference to `reading`, or fails as with none.
fn hand(out: Out, reading: Option<&Ref>) -> HRESULT {
    match reading {
        _ if out.is_null() => E_INVALIDARG,
        Some(reading) => {
            // SAFETY: checked non-null; the title passes room for a pointer.
            unsafe { out.write(reading.share().cast()) };
            S_OK
        }
        None => fail(out, READING_NOT_FOUND),
    }
}

extern "system" fn no_interface(_: *const c_void, _iid: *const c_void, out: Out) -> HRESULT {
    tracing::warn!("input QueryInterface not implemented");
    fail(out, E_NOINTERFACE)
}
/// The input object and devices live as long as the process.
extern "system" fn add_ref(_: *const c_void) -> u32 {
    1
}

extern "system" fn timestamp(_: This) -> u64 {
    now()
}

extern "system" fn current_reading(
    this: This,
    kind: u32,
    device: *const Device,
    out: Out,
) -> HRESULT {
    let hub = hub(this);
    let state = hub.state();
    let newest = |i: usize| {
        state.slots[i]
            .history
            .back()
            .filter(|r| r.kind() & kind != 0)
    };
    let found = if device.is_null() {
        (0..DEVICES)
            .filter(|&i| state.slots[i].connected)
            .filter(|&i| !state.dual_input || i >= KEYBOARD || i == state.active_gamepad)
            .filter_map(newest)
            .max_by_key(|r| r.timestamp)
    } else {
        match hub.index(device) {
            None => return fail(out, E_INVALIDARG),
            Some(i) if !state.slots[i].connected => return fail(out, DEVICE_DISCONNECTED),
            Some(i) => newest(i),
        }
    };
    tracing::trace!(
        kind = format_args!("{kind:#x}"),
        device = ?hub.index(device),
        sequence = found.map(|r| r.sequence),
        "current reading"
    );
    let result = hand(out, found);
    #[cfg(windows)]
    if result == S_OK && found.is_some_and(|r| r.kind() & (GAMEPAD_KIND | KEYBOARD_KIND) != 0) {
        host::note_title_reading();
    }
    result
}

/// The reading after (`forward`) or before `reference` on its device.
fn relative(
    this: This,
    reference: *const Reading,
    kind: u32,
    device: *const Device,
    out: Out,
    forward: bool,
) -> HRESULT {
    if reference.is_null() {
        return fail(out, E_INVALIDARG);
    }
    let hub = hub(this);
    // SAFETY: a reading we handed out and the title still holds.
    let reference = unsafe { &*reference };
    // shortcut: with no device given only the reference's device is walked,
    // not every device's readings in time order; the title walks
    // only keyboard readings (one device) and the current pad's previous one.
    let Some(index) = hub.index(reference.device) else {
        return fail(out, E_INVALIDARG);
    };
    if !device.is_null() && !std::ptr::eq(device, reference.device) {
        return fail(out, E_INVALIDARG);
    }
    let state = hub.state();
    let history = &state.slots[index].history;
    if history
        .front()
        .is_none_or(|oldest| reference.sequence < oldest.sequence)
    {
        return fail(out, REFERENCE_TOO_OLD);
    }
    let wanted = |r: &&Ref| r.kind() & kind != 0;
    let found = if forward {
        history
            .iter()
            .filter(|r| r.sequence > reference.sequence)
            .find(wanted)
    } else {
        history
            .iter()
            .rev()
            .filter(|r| r.sequence < reference.sequence)
            .find(wanted)
    };
    hand(out, found)
}
extern "system" fn next_reading(
    this: This,
    reference: *const Reading,
    kind: u32,
    device: *const Device,
    out: Out,
) -> HRESULT {
    relative(this, reference, kind, device, out, true)
}
extern "system" fn previous_reading(
    this: This,
    reference: *const Reading,
    kind: u32,
    device: *const Device,
    out: Out,
) -> HRESULT {
    relative(this, reference, kind, device, out, false)
}
/// The device's reading at `time`, among those still kept.
extern "system" fn temporal_reading(
    this: This,
    time: u64,
    device: *const Device,
    out: Out,
) -> HRESULT {
    let hub = hub(this);
    let Some(index) = hub.index(device) else {
        return fail(out, E_INVALIDARG);
    };
    let state = hub.state();
    let history = &state.slots[index].history;
    hand(out, history.iter().rev().find(|r| r.timestamp <= time))
}

static NEXT_TOKEN: AtomicU64 = AtomicU64::new(1);

fn token(out: *mut u64) -> HRESULT {
    if !out.is_null() {
        // SAFETY: checked non-null.
        unsafe { out.write(NEXT_TOKEN.fetch_add(1, Ordering::Relaxed)) };
    }
    S_OK
}

// shortcut: reading callbacks never run; the title registers none
// (it polls).
extern "system" fn register_reading(
    _: This,
    _device: *const c_void,
    _kind: u32,
    _threshold: f32,
    _context: *mut c_void,
    _callback: *const c_void,
    out: *mut u64,
) -> HRESULT {
    tracing::warn!("input reading callbacks are never called");
    token(out)
}

/// Device callbacks run on our poll thread when a device comes or goes.
/// Enumeration reports the devices already there: blocking on the caller's
/// thread before we return (the title registers holding a lock its callback
/// takes again), asynchronous on the next poll.
extern "system" fn register_device(
    this: This,
    device: *const Device,
    kind: u32,
    status: u32,
    enumeration: u32,
    context: *mut c_void,
    callback: Option<DeviceCallback>,
    out: *mut u64,
) -> HRESULT {
    let Some(callback) = callback else {
        return E_INVALIDARG;
    };
    let hub = hub(this);
    let registration = Registration {
        token: NEXT_TOKEN.fetch_add(1, Ordering::Relaxed),
        device: device as usize,
        kind,
        status,
        context: context as usize,
        callback,
    };
    let mut found = Vec::new();
    {
        let mut state = hub.state();
        if enumeration != 0 && status & STATUS_CONNECTED != 0 {
            let now = now();
            found = (0..DEVICES)
                .filter(|&i| state.slots[i].connected && registration.matches(&hub.devices, i))
                .map(|i| registration.event(i, now, STATUS_CONNECTED, 0))
                .collect();
        }
        tracing::info!(
            kind = format_args!("{kind:#x}"),
            enumeration,
            devices = found.len(),
            "input device callback"
        );
        state.callbacks.push(registration);
        if enumeration == ASYNC_ENUMERATION {
            state.pending.append(&mut found);
        }
    }
    if !out.is_null() {
        // SAFETY: checked non-null.
        unsafe { out.write(registration.token) };
    }
    hub.deliver(found);
    S_OK
}
/// Guide button and keyboard layout callbacks: neither ever changes here.
extern "system" fn register_other(
    _: This,
    _device: *const c_void,
    _context: *mut c_void,
    _callback: *const c_void,
    out: *mut u64,
) -> HRESULT {
    token(out)
}

fn forget(this: This, token: u64) {
    let mut state = hub(this).state();
    state.callbacks.retain(|r| r.token != token);
    state.pending.retain(|e| e.registration.token != token);
}
extern "system" fn stop_callback(this: This, token: u64) {
    forget(this, token);
}
/// Stops the callback, then waits up to `timeout` µs for a call of it that
/// is running; false on time-out, or from inside that callback (it cannot
/// wait for itself), as documented. Either way it is never called again.
extern "system" fn unregister_callback(this: This, token: u64, timeout: u64) -> bool {
    forget(this, token);
    let hub = hub(this);
    let me = std::thread::current().id();
    let deadline = Instant::now().checked_add(Duration::from_micros(timeout));
    let mut state = hub.state();
    loop {
        let running = state.running.iter().filter(|r| r.0 == token);
        if running.clone().any(|r| r.1 == me) {
            return false;
        }
        if running.count() == 0 {
            return true;
        }
        state = match deadline {
            None => hub.returned.wait(state).unwrap_or_else(PoisonError::into_inner),
            Some(deadline) => {
                let Some(left) = deadline.checked_duration_since(Instant::now()) else {
                    return false;
                };
                let waited = hub.returned.wait_timeout(state, left);
                waited.unwrap_or_else(PoisonError::into_inner).0
            }
        };
    }
}

/// Dispatcher and aggregate device: no title of ours asks for them.
extern "system" fn create_dispatcher(_: This, out: Out) -> HRESULT {
    tracing::warn!("input dispatcher not implemented");
    fail(out, E_NOTIMPL)
}
extern "system" fn create_aggregate(_: This, _kind: u32, out: Out) -> HRESULT {
    tracing::warn!("aggregate input device not implemented");
    fail(out, E_NOTIMPL)
}
extern "system" fn find_by_id(this: This, id: *const [u8; 32], out: Out) -> HRESULT {
    if id.is_null() || out.is_null() {
        return fail(out, E_INVALIDARG);
    }
    // SAFETY: checked non-null; the title passes a device id.
    let id = unsafe { &*id };
    let hub = hub(this);
    match hub
        .devices
        .iter()
        .find(|d| d.info.id == *id && (d.index != MOUSE || hub.state().slots[MOUSE].connected))
    {
        Some(device) => {
            // SAFETY: checked non-null.
            unsafe { out.write((device as *const Device).cast()) };
            S_OK
        }
        None => fail(out, DEVICE_NOT_FOUND),
    }
}
/// Lookup by object, platform handle or platform string: our devices have
/// none of these.
extern "system" fn find_device(_: This, _value: *const c_void, out: Out) -> HRESULT {
    fail(out, DEVICE_NOT_FOUND)
}
extern "system" fn enable_oem_device(
    _: This,
    _vendor: u16,
    _product: u16,
    _interface: u8,
    _collection: u8,
) -> HRESULT {
    S_OK
}
extern "system" fn set_focus_policy(_: This, _policy: u32) {}

static INPUT: Table<22> = Table([
    no_interface as *const (),        // 0x00
    add_ref as *const (),             // 0x08 AddRef
    add_ref as *const (),             // 0x10 Release
    timestamp as *const (),           // 0x18
    current_reading as *const (),     // 0x20
    next_reading as *const (),        // 0x28
    previous_reading as *const (),    // 0x30
    temporal_reading as *const (),    // 0x38
    register_reading as *const (),    // 0x40
    register_device as *const (),     // 0x48
    register_other as *const (),      // 0x50 guide button
    register_other as *const (),      // 0x58 keyboard layout
    stop_callback as *const (),       // 0x60
    unregister_callback as *const (), // 0x68
    create_dispatcher as *const (),   // 0x70
    create_aggregate as *const (),    // 0x78
    find_by_id as *const (),          // 0x80
    find_device as *const (),         // 0x88 by object
    find_device as *const (),         // 0x90 by platform handle
    find_device as *const (),         // 0x98 by platform string
    enable_oem_device as *const (),   // 0xa0
    set_focus_policy as *const (),    // 0xa8
]);

extern "system" fn device_info(this: *const Device) -> *const DeviceInfo {
    // SAFETY: one of our devices.
    unsafe { &(*this).info }
}
extern "system" fn device_status(this: *const Device) -> u32 {
    // SAFETY: one of our devices.
    let device = unsafe { &*this };
    if device.hub().state().slots[device.index].connected {
        STATUS_CONNECTED
    } else {
        0
    }
}
// shortcut: trigger motors are dropped (XInput has none). The host API that
// drives them without a redistributable is Windows.Gaming.Input (WinRT
// `Gamepad.Vibration`), which needs WinRT bindings this crate lacks outside
// diagnostics builds; the title sends trigger levels in slot 0x50.
extern "system" fn set_rumble(this: *const Device, params: *const [f32; 4]) {
    // SAFETY: one of our devices.
    let device = unsafe { &*this };
    if device.index >= PADS {
        return;
    }
    let [low, high, ..] = if params.is_null() {
        [0.0; 4]
    } else {
        // SAFETY: checked non-null; four motor levels.
        unsafe { *params }
    };
    let speed = |level: f32| (level.clamp(0.0, 1.0) * f32::from(u16::MAX)) as u16;
    lock(&device.hub().source).rumble(device.index, speed(low), speed(high));
}
extern "system" fn unsupported<const SLOT: usize>(_: *const c_void) -> HRESULT {
    tracing::warn!(
        slot = format_args!("{SLOT:#x}"),
        "input device method not implemented"
    );
    E_NOTIMPL
}

static DEVICE: Table<21> = Table([
    no_interface as *const (),        // 0x00
    add_ref as *const (),             // 0x08 AddRef
    add_ref as *const (),             // 0x10 Release
    device_info as *const (),         // 0x18
    device_status as *const (),       // 0x20
    unsupported::<0x28> as *const (), // battery
    unsupported::<0x30> as *const (), // force feedback
    unsupported::<0x38> as *const (), //
    unsupported::<0x40> as *const (), //
    unsupported::<0x48> as *const (), // haptics
    set_rumble as *const (),          // 0x50
    unsupported::<0x58> as *const (), // input synchronization
    unsupported::<0x60> as *const (), //
    unsupported::<0x68> as *const (), // power off
    unsupported::<0x70> as *const (), // raw device access
    unsupported::<0x78> as *const (), //
    unsupported::<0x80> as *const (), //
    unsupported::<0x88> as *const (), //
    unsupported::<0x90> as *const (), //
    unsupported::<0x98> as *const (), //
    unsupported::<0xa0> as *const (), //
]);

fn reading<'a>(this: *const Reading) -> &'a Reading {
    // SAFETY: a reading we handed out and the title still holds.
    unsafe { &*this }
}
extern "system" fn reading_add_ref(this: *const Reading) -> u32 {
    reading(this).refs.fetch_add(1, Ordering::Relaxed) + 1
}
extern "system" fn reading_release(this: *const Reading) -> u32 {
    let left = reading(this).refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if left == 0 {
        // SAFETY: the last reference is gone; `Ref::new` boxed it.
        drop(unsafe { Box::from_raw(this.cast_mut()) });
    }
    left
}
extern "system" fn input_kind(this: *const Reading) -> u32 {
    reading(this).kind()
}
extern "system" fn sequence_number(this: *const Reading, kind: u32) -> u64 {
    let reading = reading(this);
    if reading.kind() & kind != 0 {
        reading.sequence
    } else {
        0
    }
}
extern "system" fn reading_timestamp(this: *const Reading) -> u64 {
    reading(this).timestamp
}
extern "system" fn reading_device(this: *const Reading, out: *mut *const Device) {
    if !out.is_null() {
        // SAFETY: checked non-null; devices need no reference.
        unsafe { out.write(reading(this).device) };
    }
}
extern "system" fn key_count(this: *const Reading) -> u32 {
    match &reading(this).value {
        Value::Keys(keys) => keys.len() as u32,
        _ => 0,
    }
}
extern "system" fn key_state(this: *const Reading, count: u32, out: *mut KeyState) -> u32 {
    let Value::Keys(keys) = &reading(this).value else {
        return 0;
    };
    if out.is_null() {
        return 0;
    }
    let n = keys.len().min(count as usize);
    // SAFETY: the title passes room for `count` keys.
    unsafe { std::ptr::copy_nonoverlapping(keys.as_ptr(), out, n) };
    n as u32
}
extern "system" fn gamepad_state(this: *const Reading, out: *mut PadState) -> bool {
    let reading = reading(this);
    match &reading.value {
        Value::Pad(state) if !out.is_null() => {
            // SAFETY: checked non-null.
            unsafe { out.write(*state) };
            if let Some(phase) = reading.handoff {
                // SAFETY: the reading's device belongs to its process-long hub.
                let device = unsafe { &*reading.device };
                device.hub().state().handoff.observed(phase);
            }
            true
        }
        _ => false,
    }
}
extern "system" fn mouse_state(this: *const Reading, out: *mut MouseState) -> bool {
    match &reading(this).value {
        Value::Mouse(state) if !out.is_null() => {
            // SAFETY: the caller supplies room for the v0 state.
            unsafe { out.write(*state) };
            true
        }
        _ => false,
    }
}

/// Kinds our devices do not have: no count, no state.
extern "system" fn nothing(_: *const c_void) -> usize {
    0
}

static READING: Table<25> = Table([
    no_interface as *const (),      // 0x00
    reading_add_ref as *const (),   // 0x08
    reading_release as *const (),   // 0x10
    input_kind as *const (),        // 0x18
    sequence_number as *const (),   // 0x20
    reading_timestamp as *const (), // 0x28
    reading_device as *const (),    // 0x30
    nothing as *const (),           // 0x38 raw report
    nothing as *const (),           // 0x40 controller axes, buttons, switches
    nothing as *const (),           // 0x48
    nothing as *const (),           // 0x50
    nothing as *const (),           // 0x58
    nothing as *const (),           // 0x60
    nothing as *const (),           // 0x68
    key_count as *const (),         // 0x70
    key_state as *const (),         // 0x78
    mouse_state as *const (),       // 0x80 mouse
    nothing as *const (),           // 0x88 touch
    nothing as *const (),           // 0x90
    nothing as *const (),           // 0x98 motion
    nothing as *const (),           // 0xa0 arcade stick
    nothing as *const (),           // 0xa8 flight stick
    gamepad_state as *const (),     // 0xb0
    nothing as *const (),           // 0xb8 racing wheel
    nothing as *const (),           // 0xc0 UI navigation
]);

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "gameinput",
        dlls: &["gameinput.dll"],
        // Titles import it by ordinal only.
        exports: vec![HleExport {
            name: "#1",
            address: GameInputCreate as *const () as usize,
        }],
    }
}

#[cfg(any(windows, test))]
mod controls {
    use super::*;

    type Point = (i32, i32);
    type Delta = (i64, i64);

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) struct Bounds {
        pub(super) start: Point,
        pub(super) end: Point,
    }

    impl Bounds {
        fn contains(self, (x, y): Point) -> bool {
            (self.start.0..self.end.0).contains(&x) && (self.start.1..self.end.1).contains(&y)
        }

        pub(super) fn center(self) -> Point {
            (
                self.start.0.midpoint(self.end.0).min(self.end.0 - 1),
                self.start.1.midpoint(self.end.1).min(self.end.1 - 1),
            )
        }
    }

    #[derive(Clone, Copy)]
    pub(super) struct MouseFrame {
        pub(super) window: usize,
        pub(super) bounds: Bounds,
        pub(super) point: Point,
        pub(super) buttons: u32,
        pub(super) wheel: Delta,
        pub(super) toggle: bool,
        pub(super) escape: bool,
        pub(super) allow_capture: bool,
        pub(super) capture_lost: bool,
    }

    #[derive(Debug, PartialEq, Eq)]
    pub(super) enum CursorAction {
        Release,
        Capture(Bounds),
        Recenter(Point),
    }

    #[derive(Default)]
    pub(super) struct MouseInput {
        pub(super) state: Option<MouseState>,
        pub(super) look: (f32, f32),
        pub(super) active: bool,
    }

    fn difference(point: Point, reference: Point) -> Delta {
        (
            i64::from(point.0) - i64::from(reference.0),
            i64::from(point.1) - i64::from(reference.1),
        )
    }

    // Keep motion visible to frame-rate readers even though we poll every 8 ms.
    const LOOK_DECAY: Duration = Duration::from_millis(40);
    const PIXELS_PER_FULL_STICK: f32 = 16.0;

    #[derive(Default)]
    pub(super) struct MouseTracker {
        previous: Option<MouseFrame>,
        capture: Option<Bounds>,
        state: MouseState,
        captured_buttons: u32,
        last_motion: Option<(Duration, (f32, f32))>,
    }

    impl MouseTracker {
        #[cfg(windows)]
        pub(super) fn is_captured(&self) -> bool {
            self.capture.is_some()
        }

        pub(super) fn release_capture(
            &mut self,
            mut cursor_lock: impl FnMut(CursorAction) -> bool,
        ) {
            if self.capture.take().is_some() {
                cursor_lock(CursorAction::Release);
            }
            self.last_motion = None;
            self.captured_buttons = 0;
        }

        pub(super) fn sample(
            &mut self,
            mut frame: Option<MouseFrame>,
            elapsed: Duration,
            sensitivity: Option<f32>,
            mut cursor_lock: impl FnMut(CursorAction) -> bool,
        ) -> MouseInput {
            let previous = self.previous.take().filter(|old| {
                frame.is_some_and(|frame| frame.window == old.window && !frame.capture_lost)
            });
            if previous.is_none() {
                if self.capture.take().is_some() {
                    cursor_lock(CursorAction::Release);
                }
                self.last_motion = None;
                self.captured_buttons = 0;
            }
            let Some(current) = frame.as_mut() else {
                return MouseInput::default();
            };

            let inside = current.bounds.contains(current.point);
            let toggle = current.toggle && previous.is_some_and(|old| !old.toggle);
            let pressed = previous.map_or(0, |old| current.buttons & !old.buttons);
            self.captured_buttons &= current.buttons;
            if inside {
                self.captured_buttons |= pressed;
            }
            let old_capture = self.capture;
            let capture = if sensitivity.is_none() || !current.allow_capture || current.escape {
                false
            } else if toggle {
                old_capture.is_none()
            } else {
                old_capture.is_some() || (inside && pressed & MOUSE_LEFT != 0)
            };
            let mut motion = previous
                .filter(|old| old.bounds == current.bounds && current.bounds.contains(old.point))
                .filter(|_| inside || old_capture.is_some())
                .map_or((0, 0), |old| difference(current.point, old.point));
            // Pointer movement can come from the window manager when the
            // Wine window opens. A click or scroll is a deliberate takeover.
            let active = ((inside || old_capture.is_some()) && current.buttons != 0)
                || current.wheel != (0, 0);

            if capture {
                let new_bounds = old_capture != Some(current.bounds);
                let center = current.bounds.center();
                if new_bounds || current.point != center {
                    let action = if new_bounds {
                        CursorAction::Capture(current.bounds)
                    } else {
                        CursorAction::Recenter(center)
                    };
                    if cursor_lock(action) {
                        self.capture = Some(current.bounds);
                        // Compare the next sample to the warp destination.
                        current.point = center;
                    } else {
                        cursor_lock(CursorAction::Release);
                        self.capture = None;
                    }
                }
            } else if self.capture.take().is_some() {
                cursor_lock(CursorAction::Release);
            }

            if old_capture != self.capture
                || previous.is_some_and(|old| old.bounds != current.bounds)
            {
                motion = (0, 0);
                self.last_motion = None;
            }
            self.previous = frame;

            let Some(sensitivity) = sensitivity else {
                return MouseInput {
                    active,
                    ..Default::default()
                };
            };
            let enabled = inside || self.capture.is_some();
            self.state.buttons = 0;
            if let Some(frame) = frame.filter(|_| enabled) {
                self.state.buttons = self.captured_buttons;
                self.state.position_x = self.state.position_x.saturating_add(motion.0);
                self.state.position_y = self.state.position_y.saturating_add(motion.1);
                self.state.wheel_x = self.state.wheel_x.saturating_add(frame.wheel.0);
                self.state.wheel_y = self.state.wheel_y.saturating_add(frame.wheel.1);
                if motion != (0, 0) {
                    let axis = |pixels: i64| {
                        (pixels as f32 / PIXELS_PER_FULL_STICK * sensitivity).clamp(-1.0, 1.0)
                    };
                    self.last_motion = Some((elapsed, (axis(motion.0), -axis(motion.1))));
                }
            } else {
                self.last_motion = None;
            }
            let look = self.last_motion.map_or((0.0, 0.0), |(at, (dx, dy))| {
                let remaining = LOOK_DECAY.saturating_sub(elapsed.saturating_sub(at));
                let weight = remaining.as_secs_f32() / LOOK_DECAY.as_secs_f32();
                (dx * weight, dy * weight)
            });
            MouseInput {
                state: Some(self.state),
                look,
                active,
            }
        }
    }

    pub(super) struct Automation {
        script: Vec<(Duration, u8)>,
        auto_accept: Duration,
        ignore_host_input: bool,
        expires_at: Option<Duration>,
        pulse: AcceptPulse,
    }

    enum AcceptPulse {
        Pending,
        Released(Duration),
        Pressed(Duration),
    }

    impl Automation {
        pub(super) fn new(script: &str, auto_accept: &str, ignore_host_input: bool) -> Self {
            let seconds =
                |value: &str| Duration::try_from_secs_f64(value.trim().parse().ok()?).ok();
            let script = script
                .split(',')
                .filter_map(|entry| {
                    let (at, name) = entry.split_once(':')?;
                    let key = match name.trim() {
                        "Enter" => ENTER,
                        "Esc" => ESC,
                        "Tab" => 0x09,
                        "Back" => 0x08,
                        "Up" => 0x26,
                        "Down" => 0x28,
                        "Left" => 0x25,
                        "Right" => 0x27,
                        name if name.len() == 1 && name.as_bytes()[0].is_ascii_alphanumeric() => {
                            name.as_bytes()[0].to_ascii_uppercase()
                        }
                        _ => return None,
                    };
                    Some((seconds(at)?, key))
                })
                .collect();
            let auto_accept = seconds(auto_accept).unwrap_or_default();
            if !auto_accept.is_zero() {
                tracing::info!(seconds = auto_accept.as_secs_f64(), "GameInput auto-accept enabled");
            }
            Self {
                script,
                auto_accept,
                ignore_host_input,
                expires_at: None,
                pulse: AcceptPulse::Pending,
            }
        }

        pub(super) fn auto_accepting(&self, elapsed: Duration) -> bool {
            !self.auto_accept.is_zero() && self.expires_at.is_none_or(|deadline| elapsed < deadline)
        }

        pub(super) fn stop_auto_accept(&mut self) {
            self.auto_accept = Duration::ZERO;
        }

        /// Scripted keys hold for 200 ms. Auto-accept measures each press and
        /// release from when it is sampled, so a late poll cannot skip an edge.
        pub(super) fn keys(
            &mut self,
            elapsed: Duration,
            real_input: bool,
            title_reading: bool,
        ) -> Vec<u8> {
            const SCRIPT_HOLD: Duration = Duration::from_millis(200);
            let mut keys: Vec<_> = self
                .script
                .iter()
                .filter(|&&(at, _)| elapsed.checked_sub(at).is_some_and(|age| age < SCRIPT_HOLD))
                .map(|&(_, key)| key)
                .collect();
            if self.accept_pressed(elapsed, real_input, title_reading) {
                keys.push(ENTER);
            }
            keys
        }

        fn accept_pressed(&mut self, elapsed: Duration, real_input: bool, title_reading: bool) -> bool {
            if !self.auto_accepting(elapsed) {
                return false;
            }
            if real_input && !self.ignore_host_input {
                self.auto_accept = Duration::ZERO;
                tracing::info!(seconds = elapsed.as_secs_f64(), "GameInput auto-accept stopped by host input");
                return false;
            }
            match self.pulse {
                AcceptPulse::Pending if title_reading => {
                    // Let the title establish its initial keyboard and gamepad
                    // state before it sees a synthetic press.
                    let first_press = elapsed.saturating_add(Duration::from_millis(250));
                    self.expires_at = Some(first_press.saturating_add(self.auto_accept));
                    self.pulse = AcceptPulse::Released(first_press);
                    tracing::info!(seconds = elapsed.as_secs_f64(), "GameInput auto-accept armed");
                    false
                }
                AcceptPulse::Pressed(until) if elapsed >= until => {
                    self.pulse = AcceptPulse::Released(elapsed.saturating_add(Duration::from_secs(1)));
                    false
                }
                AcceptPulse::Released(until) if elapsed >= until => {
                    self.pulse = AcceptPulse::Pressed(elapsed.saturating_add(Duration::from_millis(120)));
                    tracing::debug!(seconds = elapsed.as_secs_f64(), "GameInput auto-accept pressed");
                    true
                }
                AcceptPulse::Pressed(_) => true,
                _ => false,
            }
        }
    }
}

/// Host input: XInput pads, and PC controls while our window has focus.
#[cfg(windows)]
mod host {
    use std::sync::atomic::AtomicBool;

    use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, POINT, RECT, WPARAM};
    use windows_sys::Win32::System::Threading::GetCurrentProcessId;
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
        GetAsyncKeyState, MAPVK_VK_TO_VSC_EX, MapVirtualKeyW, VK_F1, VK_LBUTTON, VK_MBUTTON,
        VK_RBUTTON, VK_RMENU, VK_XBUTTON1, VK_XBUTTON2,
    };
    use windows_sys::Win32::UI::Input::XboxController::{
        XINPUT_GAMEPAD, XINPUT_GAMEPAD_A, XINPUT_GAMEPAD_B, XINPUT_GAMEPAD_BACK,
        XINPUT_GAMEPAD_DPAD_DOWN, XINPUT_GAMEPAD_DPAD_LEFT, XINPUT_GAMEPAD_DPAD_RIGHT,
        XINPUT_GAMEPAD_DPAD_UP, XINPUT_GAMEPAD_LEFT_SHOULDER, XINPUT_GAMEPAD_LEFT_THUMB,
        XINPUT_GAMEPAD_LEFT_THUMB_DEADZONE, XINPUT_GAMEPAD_RIGHT_SHOULDER,
        XINPUT_GAMEPAD_RIGHT_THUMB, XINPUT_GAMEPAD_RIGHT_THUMB_DEADZONE, XINPUT_GAMEPAD_START,
        XINPUT_GAMEPAD_TRIGGER_THRESHOLD, XINPUT_GAMEPAD_X, XINPUT_GAMEPAD_Y, XINPUT_STATE,
        XINPUT_VIBRATION, XInputGetState, XInputSetState,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        CallNextHookEx, ClipCursor, GA_ROOT, GetAncestor, GetCursorPos, GetWindowInfo,
        GetForegroundWindow, GetWindowThreadProcessId, HC_ACTION, IsIconic, MSG, PM_REMOVE, WINDOWINFO,
        SetCursorPos, SetWindowsHookExW, UnhookWindowsHookEx, WH_GETMESSAGE, WM_MOUSEHWHEEL,
        WM_MOUSEWHEEL,
    };

    use super::controls::{Automation, Bounds, CursorAction, MouseFrame, MouseTracker};
    use super::*;

    /// Asking XInput about an empty slot is slow; look again this often.
    const EMPTY_SLOT_RECHECK: Duration = Duration::from_secs(1);

    static TITLE_READING: AtomicBool = AtomicBool::new(false);

    pub(super) fn note_title_reading() {
        if !TITLE_READING.load(Ordering::Relaxed) {
            TITLE_READING.store(true, Ordering::Relaxed);
        }
    }

    const BUTTONS: [(u16, u32); 14] = [
        (XINPUT_GAMEPAD_START, MENU),
        (XINPUT_GAMEPAD_BACK, VIEW),
        (XINPUT_GAMEPAD_A, A),
        (XINPUT_GAMEPAD_B, B),
        (XINPUT_GAMEPAD_X, X),
        (XINPUT_GAMEPAD_Y, Y),
        (XINPUT_GAMEPAD_DPAD_UP, UP),
        (XINPUT_GAMEPAD_DPAD_DOWN, DOWN),
        (XINPUT_GAMEPAD_DPAD_LEFT, LEFT),
        (XINPUT_GAMEPAD_DPAD_RIGHT, RIGHT),
        (XINPUT_GAMEPAD_LEFT_SHOULDER, LEFT_SHOULDER),
        (XINPUT_GAMEPAD_RIGHT_SHOULDER, RIGHT_SHOULDER),
        (XINPUT_GAMEPAD_LEFT_THUMB, LEFT_STICK),
        (XINPUT_GAMEPAD_RIGHT_THUMB, RIGHT_STICK),
    ];

    /// Raw values, no dead zone: titles apply their own.
    pub(super) fn convert(pad: &XINPUT_GAMEPAD) -> PadState {
        let stick = |v: i16| (f32::from(v) / 32767.0).max(-1.0);
        PadState {
            buttons: BUTTONS
                .iter()
                .filter(|(host, _)| pad.wButtons & host != 0)
                .fold(0, |all, (_, bit)| all | bit),
            left_trigger: f32::from(pad.bLeftTrigger) / 255.0,
            right_trigger: f32::from(pad.bRightTrigger) / 255.0,
            left_x: stick(pad.sThumbLX),
            left_y: stick(pad.sThumbLY),
            right_x: stick(pad.sThumbRX),
            right_y: stick(pad.sThumbRY),
        }
    }

    pub(super) struct Host {
        start: Instant,
        empty_until: [Option<Instant>; PADS],
        pad_connections: PadConnections,
        mouse: MouseTracker,
        window_hook: WindowHook,
        sensitivity: Option<f32>,
        automation: Automation,
        handoff: Option<handoff::Files>,
        dual_input: bool,
        capture_allowed: bool,
    }

    impl Default for Host {
        fn default() -> Self {
            let sensitivity = std::env::var("VICTORY_MOUSE_SENS")
                .ok()
                .and_then(|value| value.trim().parse::<f32>().ok())
                .filter(|value| value.is_finite() && *value >= 0.0)
                .unwrap_or(1.0);
            let mouse_enabled = std::env::var_os("VICTORY_GAMEPAD_MOUSE").is_none_or(|v| v != "0");
            Self {
                start: Instant::now(),
                empty_until: [None; PADS],
                pad_connections: PadConnections::default(),
                mouse: MouseTracker::default(),
                window_hook: WindowHook::default(),
                sensitivity: mouse_enabled.then_some(sensitivity),
                automation: Automation::new(
                    &std::env::var("VICTORY_KEYS").unwrap_or_default(),
                    &std::env::var("VICTORY_AUTO_ACCEPT_SECS").unwrap_or_default(),
                    std::env::var_os("VICTORY_AUTO_ACCEPT_IGNORE_HOST").is_some_and(|v| v == "1"),
                ),
                handoff: super::handoff_dir().map(|path| handoff::Files::new(path.into())),
                dual_input: dual_input_enabled(),
                capture_allowed: false,
            }
        }
    }

    impl Host {
        fn pad(&mut self, slot: usize) -> Option<XINPUT_GAMEPAD> {
            if self.empty_until[slot].is_some_and(|until| Instant::now() < until) {
                return None;
            }
            let mut state = XINPUT_STATE::default();
            // SAFETY: room for the state.
            if unsafe { XInputGetState(slot as u32, &mut state) } != 0 {
                self.empty_until[slot] = Some(Instant::now() + EMPTY_SLOT_RECHECK);
                return None;
            }
            self.empty_until[slot] = None;
            Some(state.Gamepad)
        }
    }

    impl Source for Host {
        fn sample(&mut self) -> InputSample {
            let handoff = self.handoff.as_mut().map_or(handoff::Signal::Startup, |handoff| {
                handoff.poll(victory_gpu::metal_3d_frames() != 0)
            });
            if handoff != handoff::Signal::Startup {
                self.automation.stop_auto_accept();
            }
            let raw_pads: [_; PADS] = std::array::from_fn(|slot| self.pad(slot));
            let mut pads = self
                .pad_connections
                .filter(raw_pads.map(|pad| pad.as_ref().map(convert)));
            let window = focused_window();
            let mut held: Vec<u8> = Vec::new();
            if window.is_some() {
                // Left/right modifiers only. Mouse buttons have their own device.
                held.extend((0x08..=0xFE).filter(|vk| !(0x10..=0x12).contains(vk) && down(*vk)));
            }

            let elapsed = self.start.elapsed();
            let mouse_window = window
                .filter(|_| self.sensitivity.is_some() || self.automation.auto_accepting(elapsed));
            let wheel = self.window_hook.poll(mouse_window);
            let allow_capture = if self.dual_input {
                self.capture_allowed
            } else {
                pads.iter().all(Option::is_none)
            };
            let frame = mouse_window.and_then(|(hwnd, _)| {
                let mut frame = mouse_frame(hwnd, wheel, &held, allow_capture)?;
                frame.capture_lost = self.mouse.is_captured() && !cursor::owns(hwnd);
                Some(frame)
            });
            let mouse = self
                .mouse
                .sample(frame, elapsed, self.sensitivity, |action| {
                    cursor_lock(
                        window.map_or(std::ptr::null_mut(), |(hwnd, _)| hwnd),
                        action,
                    )
                });
            let real_input = !held.is_empty()
                || mouse.active
                || wheel != (0, 0)
                || raw_pads.iter().flatten().any(pad_active);
            let scripted = self.automation.keys(
                elapsed,
                real_input,
                TITLE_READING.load(Ordering::Relaxed),
            );
            // With a physical pad present the stand-in is absent. Also send
            // synthetic button presses to the first connected physical pad.
            if let Some(pad) = pads.iter_mut().flatten().next() {
                for &(vk, button) in FALLBACK_BUTTONS {
                    if scripted.contains(&vk) {
                        pad.buttons |= button;
                    }
                }
            }
            let scripted_keys: Vec<u8> = scripted
                .iter()
                .copied()
                .filter(|vk| !held.contains(vk))
                .collect();
            held.extend(scripted.iter().copied());
            held.sort_unstable();
            held.dedup();
            let keys = held
                .into_iter()
                .map(|vk| {
                    let scan_code = if scripted.contains(&vk) {
                        super::letter_position(vk)
                    } else {
                        None
                    };
                    KeyState {
                        scan_code: scan_code.unwrap_or_else(|| {
                            // SAFETY: plain query.
                            unsafe { MapVirtualKeyW(u32::from(vk), MAPVK_VK_TO_VSC_EX) }
                        }),
                        virtual_key: vk,
                        ..Default::default()
                    }
                })
                .collect();
            InputSample {
                pads,
                pad_connected: raw_pads.map(|pad| pad.is_some()),
                pad_families: [InputFamily::Xbox; PADS],
                keys,
                scripted_keys,
                focused: window.is_some(),
                mouse: mouse.state,
                look: mouse.look,
                handoff,
            }
        }

        fn rumble(&mut self, slot: usize, low: u16, high: u16) {
            let speeds = XINPUT_VIBRATION {
                wLeftMotorSpeed: low,
                wRightMotorSpeed: high,
            };
            // SAFETY: a valid vibration; an empty slot just fails.
            unsafe { XInputSetState(slot as u32, &speeds) };
        }

        fn set_capture_allowed(&mut self, allowed: bool) {
            self.capture_allowed = allowed;
            if !allowed && self.mouse.is_captured() {
                self.mouse
                    .release_capture(|action| cursor_lock(std::ptr::null_mut(), action));
            }
        }
    }

    fn pad_active(pad: &XINPUT_GAMEPAD) -> bool {
        let outside_deadzone = |x: i16, y: i16, threshold: u16| {
            f32::from(x).hypot(f32::from(y)) > f32::from(threshold)
        };
        pad.wButtons != 0
            || u16::from(pad.bLeftTrigger.max(pad.bRightTrigger)) > XINPUT_GAMEPAD_TRIGGER_THRESHOLD
            || outside_deadzone(
                pad.sThumbLX,
                pad.sThumbLY,
                XINPUT_GAMEPAD_LEFT_THUMB_DEADZONE,
            )
            || outside_deadzone(
                pad.sThumbRX,
                pad.sThumbRY,
                XINPUT_GAMEPAD_RIGHT_THUMB_DEADZONE,
            )
    }

    fn down(vk: u8) -> bool {
        // SAFETY: the high bit says the virtual key is currently down.
        unsafe { GetAsyncKeyState(i32::from(vk)) < 0 }
    }

    /// The foreground window is one of ours (the title's or the GPU fallback).
    fn focused_window() -> Option<(HWND, u32)> {
        let mut process = 0;
        // SAFETY: plain queries; a null window gives process 0.
        unsafe {
            let window = GetForegroundWindow();
            let thread = GetWindowThreadProcessId(window, &mut process);
            (thread != 0 && process == GetCurrentProcessId() && IsIconic(window) == 0)
                .then_some((window, thread))
        }
    }

    fn mouse_frame(
        hwnd: HWND,
        wheel: (i64, i64),
        held: &[u8],
        allow_capture: bool,
    ) -> Option<MouseFrame> {
        let mut cursor = POINT::default();
        let mut info = WINDOWINFO {
            cbSize: size_of::<WINDOWINFO>() as u32,
            ..Default::default()
        };
        // SAFETY: the outputs are local and hwnd is the sampled foreground window.
        if unsafe { GetWindowInfo(hwnd, &mut info) == 0 || GetCursorPos(&mut cursor) == 0 } {
            return None;
        }
        let rect = info.rcClient;
        if rect.left >= rect.right || rect.top >= rect.bottom {
            return None;
        }
        let bounds = Bounds {
            start: (rect.left, rect.top),
            end: (rect.right, rect.bottom),
        };

        let buttons = [
            (VK_LBUTTON, MOUSE_LEFT),
            (VK_RBUTTON, MOUSE_RIGHT),
            (VK_MBUTTON, MOUSE_MIDDLE),
            (VK_XBUTTON1, MOUSE_X1),
            (VK_XBUTTON2, MOUSE_X2),
        ]
        .into_iter()
        .filter(|&(vk, _)| down(vk as u8))
        .fold(0, |all, (_, flag)| all | flag);
        // SAFETY: recheck foreground after taking the input sample.
        (unsafe { GetForegroundWindow() } == hwnd).then_some(MouseFrame {
            window: hwnd as usize,
            bounds,
            point: (cursor.x, cursor.y),
            buttons,
            wheel,
            toggle: held.contains(&(VK_F1 as u8)) || held.contains(&(VK_RMENU as u8)),
            escape: held.contains(&ESC),
            allow_capture,
            capture_lost: false,
        })
    }

    fn cursor_lock(hwnd: HWND, action: CursorAction) -> bool {
        // SAFETY: ClipCursor copies the local rectangle and a null pointer
        // releases the clip. SetCursorPos takes screen coordinates.
        unsafe {
            if action == CursorAction::Release {
                cursor::release();
                return ClipCursor(std::ptr::null()) != 0;
            }
            if GetForegroundWindow() != hwnd {
                return false;
            }
            let (x, y) = match action {
                CursorAction::Capture(bounds) => {
                    let rect = RECT {
                        left: bounds.start.0,
                        top: bounds.start.1,
                        right: bounds.end.0,
                        bottom: bounds.end.1,
                    };
                    if ClipCursor(&rect) == 0 {
                        return false;
                    }
                    bounds.center()
                }
                CursorAction::Recenter(point) if cursor::owns(hwnd) => point,
                CursorAction::Recenter(_) => return false,
                CursorAction::Release => unreachable!(),
            };
            if SetCursorPos(x, y) == 0 || GetForegroundWindow() != hwnd {
                return false;
            }
            if matches!(action, CursorAction::Capture(_)) {
                cursor::capture(hwnd);
            }
            true
        }
    }

    /// Observe wheel messages and attach the cursor handler on the window thread.
    #[derive(Default)]
    struct WindowHook {
        thread: u32,
        handle: usize,
    }

    struct WheelEvents {
        target: usize,
        delta: (i64, i64),
    }

    static WHEEL: Mutex<WheelEvents> = Mutex::new(WheelEvents {
        target: 0,
        delta: (0, 0),
    });

    impl WindowHook {
        fn poll(&mut self, window: Option<(HWND, u32)>) -> (i64, i64) {
            let (hwnd, thread) = window.unwrap_or((std::ptr::null_mut(), 0));
            let wheel = {
                let mut state = lock(&WHEEL);
                let delta = std::mem::take(&mut state.delta);
                let current = std::mem::replace(&mut state.target, hwnd as usize);
                if current == hwnd as usize {
                    delta
                } else {
                    (0, 0)
                }
            };
            if thread != self.thread {
                // SAFETY: the hook belongs to our module, and is scoped to a
                // thread in this process. The WHEEL lock is free during these calls.
                unsafe {
                    if self.handle != 0 {
                        UnhookWindowsHookEx(self.handle as _);
                    }
                    self.handle = if thread == 0 {
                        0
                    } else {
                        SetWindowsHookExW(
                            WH_GETMESSAGE,
                            Some(window_message),
                            std::ptr::null_mut(),
                            thread,
                        ) as usize
                    };
                }
                self.thread = thread;
                if thread != 0 && self.handle == 0 {
                    tracing::debug!("could not install GameInput window hook");
                }
            }
            wheel
        }
    }

    unsafe extern "system" fn window_message(code: i32, remove: WPARAM, msg: LPARAM) -> LRESULT {
        if code == HC_ACTION as i32 && remove == PM_REMOVE as usize {
            // SAFETY: WH_GETMESSAGE passes a MSG for HC_ACTION.
            let msg = unsafe { &*(msg as *const MSG) };
            if cursor::is_refresh(msg.message) && cursor::owns(msg.hwnd) {
                cursor::attach(msg.hwnd);
            }
            if matches!(msg.message, WM_MOUSEWHEEL | WM_MOUSEHWHEEL) {
                // SAFETY: plain window queries.
                let target = unsafe { GetAncestor(msg.hwnd, GA_ROOT) };
                if !target.is_null() && target == unsafe { GetForegroundWindow() } {
                    let mut wheel = lock(&WHEEL);
                    if wheel.target == target as usize {
                        let delta = i64::from((msg.wParam >> 16) as i16);
                        let axis = if msg.message == WM_MOUSEHWHEEL {
                            &mut wheel.delta.0
                        } else {
                            &mut wheel.delta.1
                        };
                        *axis = axis.saturating_add(delta);
                    }
                }
            }
        }
        // SAFETY: forward the hook arguments unchanged.
        unsafe { CallNextHookEx(std::ptr::null_mut(), code, remove, msg) }
    }

    #[test]
    fn host_pads_convert_to_console_pads() {
        let pad = XINPUT_GAMEPAD {
            wButtons: XINPUT_GAMEPAD_A | XINPUT_GAMEPAD_START | XINPUT_GAMEPAD_DPAD_LEFT,
            bLeftTrigger: 255,
            sThumbLX: -32768,
            sThumbLY: 32767,
            ..Default::default()
        };
        let state = convert(&pad);
        assert_eq!(state.buttons, A | MENU | LEFT);
        assert_eq!(
            (
                state.left_trigger,
                state.left_x,
                state.left_y,
                state.right_x
            ),
            (1.0, -1.0, 1.0, 0.0)
        );
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::HleResolver;
    use crate::HostPolicy;
    use victory_loader::Provenance;
    use victory_pe::ImportSymbol;

    struct FakeHost {
        pads: [Option<PadState>; PADS],
        pad_families: [InputFamily; PADS],
        keys: Vec<KeyState>,
        scripted_keys: Vec<u8>,
        focused: bool,
        mouse: Option<MouseState>,
        look: (f32, f32),
        gameplay_started: bool,
        rumble: Vec<(usize, u16, u16)>,
        capture_allowed: Vec<bool>,
    }

    impl Default for FakeHost {
        fn default() -> Self {
            Self {
                pads: [None; PADS],
                pad_families: [InputFamily::default(); PADS],
                keys: Vec::new(),
                scripted_keys: Vec::new(),
                focused: true,
                mouse: None,
                look: (0.0, 0.0),
                gameplay_started: false,
                rumble: Vec::new(),
                capture_allowed: Vec::new(),
            }
        }
    }

    struct Fake {
        host: Arc<Mutex<FakeHost>>,
        pad_connections: PadConnections,
        handoff: Option<handoff::Files>,
    }

    impl Source for Fake {
        fn sample(&mut self) -> InputSample {
            let host = self.host.lock().unwrap();
            InputSample {
                pads: self.pad_connections.filter(host.pads),
                pad_connected: host.pads.map(|pad| pad.is_some()),
                pad_families: host.pad_families,
                keys: host.keys.clone(),
                scripted_keys: host.scripted_keys.clone(),
                focused: host.focused,
                mouse: host.mouse,
                look: host.look,
                handoff: self.handoff.as_mut().map_or(handoff::Signal::Startup, |handoff| {
                    handoff.poll(host.gameplay_started)
                }),
            }
        }
        fn rumble(&mut self, slot: usize, low: u16, high: u16) {
            self.host.lock().unwrap().rumble.push((slot, low, high));
        }
        fn set_capture_allowed(&mut self, allowed: bool) {
            self.host.lock().unwrap().capture_allowed.push(allowed);
        }
    }

    fn fake() -> (&'static Hub, Arc<Mutex<FakeHost>>) {
        fake_with_handoff(None)
    }

    fn fake_with_handoff(handoff: Option<handoff::Files>) -> (&'static Hub, Arc<Mutex<FakeHost>>) {
        let host = Arc::new(Mutex::new(FakeHost::default()));
        let hub = Hub::new(Box::new(Fake {
            host: Arc::clone(&host),
            pad_connections: PadConnections::default(),
            handoff,
        }));
        hub.poll();
        (hub, host)
    }

    #[test]
    fn the_stand_in_pad_reads_letters_by_their_place() {
        let at = |scan_code, virtual_key| KeyState {
            scan_code,
            virtual_key,
            ..Default::default()
        };
        // On AZERTY, the keys for forward and left are marked Z and Q.
        let pad = fallback(&[at(0x11, b'Z'), at(0x1E, b'Q')], 0, (0.0, 0.0));
        assert_eq!((pad.left_x, pad.left_y, pad.buttons), (-1.0, 1.0, 0));
        let pad = fallback(&[at(0x10, b'A')], 0, (0.0, 0.0));
        assert_eq!(pad.buttons, RIGHT_SHOULDER);
        // Dvorak puts S to the right of the US L position.
        assert_eq!(fallback(&[at(0x27, b'S')], 0, (0.0, 0.0)), PadState::default());
        assert_eq!(fallback(&[at(0x1C, ENTER)], 0, (0.0, 0.0)).buttons, A);
    }

    fn key(virtual_key: u8) -> KeyState {
        KeyState {
            scan_code: letter_position(virtual_key).unwrap_or(u32::from(virtual_key) + 0x100),
            virtual_key,
            ..Default::default()
        }
    }

    fn slot<F: Copy, T>(object: *const T, offset: usize) -> F {
        // SAFETY: our objects start with their table, which has the slot.
        let f = unsafe { *(*(object as *const *const *const ())).add(offset / 8) };
        // SAFETY: the caller names the slot's signature.
        unsafe { std::mem::transmute_copy(&f) }
    }

    /// Device callbacks seen: device index, current and previous status.
    type Log = Mutex<Vec<(usize, u32, u32)>>;

    extern "system" fn record(
        _token: u64,
        context: *mut c_void,
        device: *const Device,
        _timestamp: u64,
        current: u32,
        previous: u32,
    ) {
        // SAFETY: the test passes its log and one of the hub's devices.
        let (log, index) = unsafe { (&*(context as *const Log), (*device).index) };
        log.lock().unwrap().push((index, current, previous));
    }

    fn register(hub: &Hub, kind: u32, enumeration: u32, log: &Log) -> u64 {
        type Register = extern "system" fn(
            This,
            *const Device,
            u32,
            u32,
            u32,
            *mut c_void,
            Option<DeviceCallback>,
            *mut u64,
        ) -> HRESULT;
        let mut token = 0;
        let context = log as *const Log as *mut c_void;
        let register = slot::<Register, _>(&hub.object, 0x48);
        let hr = register(
            &hub.object,
            std::ptr::null(),
            kind,
            1,
            enumeration,
            context,
            Some(record),
            &mut token,
        );
        assert_eq!(hr, S_OK);
        assert_ne!(token, 0);
        token
    }

    fn result(hr: HRESULT, out: *const c_void) -> Result<*const Reading, HRESULT> {
        if hr == S_OK {
            Ok(out.cast())
        } else {
            assert!(out.is_null());
            Err(hr)
        }
    }

    fn current(hub: &Hub, kind: u32, device: usize) -> Result<*const Reading, HRESULT> {
        type Current = extern "system" fn(This, u32, *const Device, Out) -> HRESULT;
        let mut out = std::ptr::null();
        let hr = slot::<Current, _>(&hub.object, 0x20)(
            &hub.object,
            kind,
            &hub.devices[device],
            &mut out,
        );
        result(hr, out)
    }

    fn walk(hub: &Hub, offset: usize, from: *const Reading) -> Result<*const Reading, HRESULT> {
        type Walk = extern "system" fn(This, *const Reading, u32, *const Device, Out) -> HRESULT;
        let mut out = std::ptr::null();
        let device = reading(from).device;
        let hr =
            slot::<Walk, _>(&hub.object, offset)(&hub.object, from, GAMEPAD_KIND, device, &mut out);
        result(hr, out)
    }

    fn pad(reading: *const Reading) -> PadState {
        let mut state = PadState::default();
        let get =
            slot::<extern "system" fn(*const Reading, *mut PadState) -> bool, _>(reading, 0xb0);
        assert!(get(reading, &mut state));
        state
    }

    fn stamp(reading: *const Reading) -> (u64, u64) {
        let time = slot::<extern "system" fn(*const Reading) -> u64, _>(reading, 0x28);
        let sequence = slot::<extern "system" fn(*const Reading, u32) -> u64, _>(reading, 0x20);
        (time(reading), sequence(reading, GAMEPAD_KIND))
    }

    fn release(reading: *const Reading) {
        slot::<extern "system" fn(*const Reading) -> u32, _>(reading, 0x10)(reading);
    }

    #[test]
    fn ordinal_one_resolves_to_create() {
        let r = HleResolver::new(HostPolicy::none());
        assert_eq!(
            r.classify("GameInput.dll", &ImportSymbol::Ordinal(1)),
            Some(Provenance::Hle)
        );
        assert_eq!(r.classify("GameInput.dll", &ImportSymbol::Ordinal(2)), None);
    }

    #[test]
    fn pads_connect_report_and_disconnect() {
        let (hub, host) = fake();
        let log = Log::default();
        register(hub, GAMEPAD_KIND, 2, &log);
        // Blocking enumeration ran before registration returned: with no
        // host pad the keyboard's stand-in is the only one.
        assert_eq!(*log.lock().unwrap(), [(FALLBACK, STATUS_CONNECTED, 0)]);

        host.lock().unwrap().pads[1] = Some(PadState {
            buttons: A,
            left_x: 0.5,
            ..Default::default()
        });
        hub.poll();
        assert_eq!(
            log.lock().unwrap()[1..],
            [(1, STATUS_CONNECTED, 0), (FALLBACK, 0, STATUS_CONNECTED)]
        );

        let first = current(hub, GAMEPAD_KIND, 1).unwrap();
        assert_eq!(pad(first).buttons, A);
        assert_eq!(pad(first).left_x, 0.5);
        // No change, no new reading.
        hub.poll();
        let again = current(hub, GAMEPAD_KIND, 1).unwrap();
        assert_eq!(again, first);
        release(again);

        std::thread::sleep(Duration::from_millis(2));
        host.lock().unwrap().pads[1].as_mut().unwrap().buttons = B;
        hub.poll();
        let second = current(hub, GAMEPAD_KIND, 1).unwrap();
        assert_eq!(pad(second).buttons, B);
        let (t1, s1) = stamp(first);
        let (t2, s2) = stamp(second);
        assert!(t2 > t1 && s2 == s1 + 1);
        assert!(t2 <= now());

        // The title's edge check: previous of current, and back again.
        assert_eq!(walk(hub, 0x30, second), Ok(first));
        assert_eq!(walk(hub, 0x28, first), Ok(second));
        assert_eq!(walk(hub, 0x28, second), Err(READING_NOT_FOUND));
        assert_eq!(walk(hub, 0x30, first), Err(READING_NOT_FOUND));
        for r in [first, first, second, second] {
            release(r);
        }

        host.lock().unwrap().pads[1] = None;
        hub.poll();
        assert_eq!(
            log.lock().unwrap()[3..],
            [(1, 0, STATUS_CONNECTED), (FALLBACK, STATUS_CONNECTED, 0)]
        );
        assert_eq!(current(hub, GAMEPAD_KIND, 1), Err(DEVICE_DISCONNECTED));
        // The stand-in is back, at rest.
        let rest = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(pad(rest), PadState::default());
        release(rest);
    }

    #[test]
    fn keys_feed_the_keyboard_and_the_stand_in_pad() {
        let (hub, host) = fake();
        let log = Log::default();
        register(hub, KEYBOARD_KIND, 2, &log);
        assert_eq!(*log.lock().unwrap(), [(KEYBOARD, STATUS_CONNECTED, 0)]);

        let keys = vec![key(b'W'), key(0x0D), key(b'L'), key(b'C')];
        host.lock().unwrap().keys = keys.clone();
        hub.poll();
        let r = current(hub, KEYBOARD_KIND, KEYBOARD).unwrap();
        let count = slot::<extern "system" fn(*const Reading) -> u32, _>(r, 0x70);
        let state =
            slot::<extern "system" fn(*const Reading, u32, *mut KeyState) -> u32, _>(r, 0x78);
        assert_eq!(count(r), 4);
        let mut got = [KeyState::default(); 8];
        assert_eq!(state(r, 8, got.as_mut_ptr()), 4);
        assert_eq!(got[..4], keys[..]);
        release(r);

        let r = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(
            pad(r),
            PadState {
                buttons: A | LEFT_STICK,
                left_y: 1.0,
                right_x: 1.0,
                ..Default::default()
            }
        );
        release(r);
        // A keyboard reading is no gamepad reading.
        assert_eq!(current(hub, GAMEPAD_KIND, KEYBOARD), Err(READING_NOT_FOUND));
    }

    #[test]
    fn idle_receiver_leaves_keyboard_and_mouse_on_the_stand_in_pad() {
        let (hub, host) = fake();
        {
            let mut host = host.lock().unwrap();
            host.pads[0] = Some(PadState::default());
            host.keys = vec![key(b'W'), key(0x0D)];
            host.mouse = Some(MouseState {
                buttons: MOUSE_LEFT,
                ..Default::default()
            });
            host.look = (0.5, -0.25);
        }
        hub.poll();
        assert_eq!(current(hub, GAMEPAD_KIND, 0), Err(DEVICE_DISCONNECTED));
        let stand_in = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(
            pad(stand_in),
            PadState {
                buttons: A,
                left_y: 1.0,
                right_trigger: 1.0,
                right_x: 0.5,
                right_y: -0.25,
                ..Default::default()
            }
        );
        release(stand_in);

        for physical in [
            PadState {
                buttons: B,
                ..Default::default()
            },
            PadState::default(),
        ] {
            host.lock().unwrap().pads[0] = Some(physical);
            hub.poll();
            assert_eq!(
                current(hub, GAMEPAD_KIND, FALLBACK),
                Err(DEVICE_DISCONNECTED)
            );
            let active = current(hub, GAMEPAD_KIND, 0).unwrap();
            assert_eq!(pad(active), physical);
            release(active);
        }

        host.lock().unwrap().pads[0] = None;
        hub.poll();
        host.lock().unwrap().pads[0] = Some(PadState::default());
        hub.poll();
        assert_eq!(current(hub, GAMEPAD_KIND, 0), Err(DEVICE_DISCONNECTED));
        let restored = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(pad(restored).buttons, A);
        release(restored);
    }

    #[test]
    fn mouse_device_reports_cumulative_state_and_disconnects() {
        let (hub, host) = fake();
        let log = Log::default();
        register(hub, MOUSE_KIND, 2, &log);
        assert!(log.lock().unwrap().is_empty());
        assert_eq!(current(hub, MOUSE_KIND, MOUSE), Err(DEVICE_DISCONNECTED));

        let device = &hub.devices[MOUSE];
        let mut found = std::ptr::null();
        assert_eq!(device.info.supported_input, MOUSE_KIND);
        assert_eq!(
            find_by_id(&hub.object, &device.info.id, &mut found),
            DEVICE_NOT_FOUND
        );
        let keyboard = current(hub, KEYBOARD_KIND, KEYBOARD).unwrap();
        let get =
            slot::<extern "system" fn(*const Reading, *mut MouseState) -> bool, _>(keyboard, 0x80);
        let mut got = MouseState::default();
        assert!(!get(keyboard, &mut got));
        release(keyboard);

        let first = MouseState {
            buttons: MOUSE_LEFT | MOUSE_RIGHT | MOUSE_MIDDLE | MOUSE_X1 | MOUSE_X2,
            position_x: -4,
            position_y: 7,
            wheel_x: -120,
            wheel_y: 240,
        };
        host.lock().unwrap().mouse = Some(first);
        hub.poll();
        assert_eq!(find_by_id(&hub.object, &device.info.id, &mut found), S_OK);
        assert_eq!(found, (device as *const Device).cast());
        let reading = current(hub, MOUSE_KIND, MOUSE).unwrap();
        assert!(!get(reading, std::ptr::null_mut()));
        assert!(get(reading, &mut got));
        assert_eq!(got, first);

        let second = MouseState {
            position_x: 12,
            position_y: 4,
            wheel_y: 120,
            buttons: 0,
            ..first
        };
        host.lock().unwrap().mouse = Some(second);
        hub.poll();
        let next = current(hub, MOUSE_KIND, MOUSE).unwrap();
        assert!(get(next, &mut got));
        assert_eq!(
            (
                got.position_x - first.position_x,
                got.position_y - first.position_y
            ),
            (16, -3)
        );
        assert_eq!(got.wheel_y - first.wheel_y, -120);
        assert_eq!(got.buttons, 0);

        host.lock().unwrap().mouse = None;
        hub.poll();
        assert_eq!(current(hub, MOUSE_KIND, MOUSE), Err(DEVICE_DISCONNECTED));
        assert!(hub.state().slots[MOUSE].history.is_empty());
        assert_eq!(
            find_by_id(&hub.object, &device.info.id, &mut found),
            DEVICE_NOT_FOUND
        );
        // A held reference still describes the old sample.
        assert!(get(reading, &mut got));
        assert_eq!(got, first);

        host.lock().unwrap().mouse = Some(second);
        hub.poll();
        let reconnected = current(hub, MOUSE_KIND, MOUSE).unwrap();
        assert_ne!(reconnected, next);
        assert_eq!(
            *log.lock().unwrap(),
            [(MOUSE, 3, 0), (MOUSE, 0, 3), (MOUSE, 3, 0)]
        );
        for reading in [reading, next, reconnected] {
            release(reading);
        }
    }

    #[test]
    fn pc_bindings_feed_the_fallback_pad() {
        let (hub, host) = fake();
        for (vk, button) in [
            (0x0D, A),
            (0xA0, A),
            (0x20, X),
            (0x08, B),
            (b'R', B),
            (b'E', Y),
            (b'F', Y),
            (0x09, LEFT_SHOULDER),
            (b'Q', RIGHT_SHOULDER),
            (0xA2, LEFT_STICK),
            (b'C', LEFT_STICK),
            (b'G', RIGHT_STICK),
            (0x1B, MENU),
            (b'M', VIEW),
            (b'V', VIEW),
            (0x26, UP),
            (b'1', UP),
            (0x28, DOWN),
            (b'2', DOWN),
            (0x25, LEFT),
            (b'3', LEFT),
            (0x27, RIGHT),
            (b'4', RIGHT),
        ] {
            host.lock().unwrap().keys = vec![key(vk)];
            hub.poll();
            let reading = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
            assert_eq!(
                pad(reading),
                PadState {
                    buttons: button,
                    ..Default::default()
                },
                "vk={vk:#x}"
            );
            release(reading);
        }
        let keys = |keys: &[u8]| keys.iter().copied().map(key).collect::<Vec<_>>();
        for (held, left, right) in [
            (&b"DJ"[..], (1.0, 0.0), (-1.0, 0.0)),
            (b"AL", (-1.0, 0.0), (1.0, 0.0)),
            (b"WK", (0.0, 1.0), (0.0, -1.0)),
            (b"SI", (0.0, -1.0), (0.0, 1.0)),
            (b"WASD", (0.0, 0.0), (0.0, 0.0)),
        ] {
            let pad = fallback(&keys(held), 0, (0.0, 0.0));
            assert_eq!((pad.left_x, pad.left_y), left);
            assert_eq!((pad.right_x, pad.right_y), right);
        }

        {
            let mut host = host.lock().unwrap();
            host.keys = keys(b"ZJL");
            host.mouse = Some(MouseState {
                buttons: MOUSE_LEFT | MOUSE_RIGHT | MOUSE_MIDDLE | MOUSE_X1 | MOUSE_X2,
                ..Default::default()
            });
            host.look = (0.5, -0.25);
        }
        hub.poll();
        let reading = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(
            pad(reading),
            PadState {
                buttons: RIGHT_STICK,
                left_trigger: 1.0,
                right_trigger: 1.0,
                right_x: 0.5,
                right_y: -0.25,
                ..Default::default()
            }
        );
        release(reading);
        let keyboard = current(hub, KEYBOARD_KIND, KEYBOARD).unwrap();
        assert_eq!(key_count(keyboard), 3);
        release(keyboard);

        let left = fallback(&[], MOUSE_LEFT, (0.0, 0.0));
        let right = fallback(&[], MOUSE_RIGHT, (0.0, 0.0));
        assert_eq!((left.left_trigger, left.right_trigger), (0.0, 1.0));
        assert_eq!((right.left_trigger, right.right_trigger), (1.0, 0.0));
    }

    fn mouse_at(point: (i32, i32)) -> controls::MouseFrame {
        controls::MouseFrame {
            window: 1,
            bounds: controls::Bounds {
                start: (10, 10),
                end: (110, 110),
            },
            point,
            buttons: 0,
            wheel: (0, 0),
            toggle: false,
            escape: false,
            allow_capture: true,
            capture_lost: false,
        }
    }

    #[test]
    fn mouse_motion_accumulates_and_camera_decays_to_zero() {
        let mut mouse = controls::MouseTracker::default();
        let mut sample = |frame, millis| {
            mouse.sample(frame, Duration::from_millis(millis), Some(2.0), |_| {
                panic!("no capture")
            })
        };
        let start = mouse_at((40, 40));
        assert_eq!(sample(Some(start), 0).state, Some(MouseState::default()));
        let moved = controls::MouseFrame {
            point: (44, 38),
            buttons: MOUSE_RIGHT | MOUSE_X1,
            wheel: (120, -120),
            ..start
        };
        let result = sample(Some(moved), 8);
        assert!(result.active);
        assert_eq!(
            result.state,
            Some(MouseState {
                position_x: 4,
                position_y: -2,
                buttons: MOUSE_RIGHT | MOUSE_X1,
                wheel_x: 120,
                wheel_y: -120,
            })
        );
        assert_eq!(result.look, (0.5, 0.25));
        let idle = controls::MouseFrame {
            buttons: 0,
            wheel: (0, 0),
            ..moved
        };
        assert_eq!(sample(Some(idle), 28).look, (0.25, 0.125));
        assert_eq!(sample(Some(idle), 48).look, (0.0, 0.0));
        let outside = controls::MouseFrame {
            point: (150, 38),
            buttons: MOUSE_RIGHT,
            ..idle
        };
        let result = sample(Some(outside), 56);
        assert_eq!(result.state.unwrap().position_x, 4);
        assert_eq!(result.state.unwrap().buttons, 0);
        assert_eq!(result.look, (0.0, 0.0));
        assert_eq!(sample(Some(start), 64).state.unwrap().position_x, 4);
        assert!(sample(None, 72).state.is_none());
        let refocused = sample(Some(mouse_at((90, 90))), 80);
        assert_eq!(refocused.state.unwrap().position_x, 4);
        assert_eq!(refocused.look, (0.0, 0.0));
    }

    #[test]
    fn capture_uses_edges_recenters_and_releases_on_escape_or_blur() {
        use controls::CursorAction::{Capture, Recenter, Release};
        let mut mouse = controls::MouseTracker::default();
        let mut sample = |frame| {
            let mut actions = Vec::new();
            let result = mouse.sample(frame, Duration::ZERO, Some(1.0), |action| {
                actions.push(action);
                true
            });
            (result, actions)
        };
        let start = mouse_at((40, 40));
        let center = mouse_at((60, 60));
        assert!(sample(Some(start)).1.is_empty());
        let click = controls::MouseFrame {
            buttons: MOUSE_LEFT,
            ..start
        };
        let (clicked, actions) = sample(Some(click));
        assert_eq!(actions, [Capture(start.bounds)]);
        assert_eq!(clicked.look, (0.0, 0.0));
        let held = controls::MouseFrame {
            buttons: MOUSE_LEFT,
            ..center
        };
        let (rest, actions) = sample(Some(held));
        assert!(actions.is_empty());
        assert_eq!(rest.state.unwrap().position_x, 0);
        let moved = controls::MouseFrame {
            point: (76, 52),
            ..held
        };
        let (result, actions) = sample(Some(moved));
        assert_eq!(actions, [Recenter(center.point)]);
        assert_eq!(result.look, (1.0, 0.5));
        assert_eq!(result.state.unwrap().position_x, 16);
        let escape = controls::MouseFrame {
            escape: true,
            ..held
        };
        let (released, actions) = sample(Some(escape));
        assert_eq!(actions, [Release]);
        assert_eq!(released.look, (0.0, 0.0));
        assert!(
            sample(Some(held)).1.is_empty(),
            "a held click must not recapture"
        );

        let toggle = controls::MouseFrame {
            toggle: true,
            ..center
        };
        assert_eq!(sample(Some(toggle)).1, [Capture(center.bounds)]);
        assert!(sample(Some(toggle)).1.is_empty());
        assert!(sample(Some(center)).1.is_empty());
        assert_eq!(sample(Some(toggle)).1, [Release]);
        assert!(sample(Some(center)).1.is_empty());
        assert_eq!(sample(Some(toggle)).1, [Capture(center.bounds)]);
        let (blur, actions) = sample(None);
        assert_eq!(actions, [Release]);
        assert!(blur.state.is_none());
        assert_eq!(blur.look, (0.0, 0.0));
        assert!(sample(Some(center)).1.is_empty());
    }

    #[test]
    fn focus_loss_between_polls_unlocks_without_replaying_held_input() {
        use controls::CursorAction::{Capture, Recenter, Release};
        let mut mouse = controls::MouseTracker::default();
        let mut sample = |frame, expected: &[controls::CursorAction]| {
            let mut actions = Vec::new();
            let input = mouse.sample(Some(frame), Duration::ZERO, Some(1.0), |action| {
                actions.push(action);
                true
            });
            assert_eq!(actions, expected);
            input
        };
        let center = mouse_at((60, 60));
        let click = controls::MouseFrame {
            buttons: MOUSE_LEFT,
            ..center
        };
        sample(center, &[]);
        sample(click, &[Capture(center.bounds)]);
        let moved = controls::MouseFrame {
            point: (68, 60),
            ..click
        };
        assert_eq!(sample(moved, &[Recenter(center.point)]).look, (0.5, 0.0));

        let refocused = controls::MouseFrame {
            point: (90, 90),
            toggle: true,
            capture_lost: true,
            ..click
        };
        let input = sample(refocused, &[Release]);
        assert_eq!(input.look, (0.0, 0.0));
        let state = input.state.unwrap();
        assert_eq!(
            (state.position_x, state.position_y, state.buttons),
            (8, 0, 0)
        );
        let held = controls::MouseFrame {
            capture_lost: false,
            ..refocused
        };
        sample(held, &[]);
        sample(center, &[]);
        sample(click, &[Capture(center.bounds)]);
    }

    #[test]
    fn failed_recenter_unlocks_and_discards_motion() {
        use controls::CursorAction::{Capture, Recenter, Release};
        let mut mouse = controls::MouseTracker::default();
        let mut sample = |frame, expected: &[controls::CursorAction]| {
            let mut actions = Vec::new();
            let input = mouse.sample(Some(frame), Duration::ZERO, Some(1.0), |action| {
                let succeeded = !matches!(action, Recenter(_));
                actions.push(action);
                succeeded
            });
            assert_eq!(actions, expected);
            input
        };
        let center = mouse_at((60, 60));
        let click = controls::MouseFrame {
            buttons: MOUSE_LEFT,
            ..center
        };
        sample(center, &[]);
        sample(click, &[Capture(center.bounds)]);
        let moved = controls::MouseFrame {
            point: (76, 52),
            ..click
        };
        let input = sample(moved, &[Recenter(center.point), Release]);
        assert_eq!(input.look, (0.0, 0.0));
        let state = input.state.unwrap();
        assert_eq!((state.position_x, state.position_y), (0, 0));
        sample(moved, &[]);
    }

    #[test]
    fn mouse_ignores_clicks_from_outside_and_releases_for_a_controller() {
        use controls::CursorAction::{Capture, Release};
        let mut mouse = controls::MouseTracker::default();
        let mut sample = |frame, expected: &[controls::CursorAction]| {
            let mut actions = Vec::new();
            let result = mouse.sample(Some(frame), Duration::ZERO, Some(1.0), |action| {
                actions.push(action);
                true
            });
            assert_eq!(actions.as_slice(), expected);
            result.state.unwrap().buttons
        };
        let inside = mouse_at((40, 40));
        let held = controls::MouseFrame { buttons: MOUSE_LEFT, ..inside };
        assert_eq!(sample(controls::MouseFrame { point: (0, 0), ..held }, &[]), 0);
        assert_eq!(sample(held, &[]), 0);
        sample(inside, &[]);
        assert_eq!(sample(held, &[Capture(inside.bounds)]), MOUSE_LEFT);
        sample(controls::MouseFrame { allow_capture: false, ..held }, &[Release]);
        sample(held, &[]);
    }

    #[test]
    fn disabled_mouse_and_failed_capture_do_not_lock_or_emit_warp_motion() {
        let mut mouse = controls::MouseTracker::default();
        let click = controls::MouseFrame {
            buttons: MOUSE_LEFT,
            ..mouse_at((40, 40))
        };
        let disabled = mouse.sample(Some(click), Duration::ZERO, None, |_| panic!("disabled"));
        assert!(disabled.active);
        assert!(disabled.state.is_none());
        mouse.sample(None, Duration::ZERO, Some(1.0), |_| {
            panic!("never captured")
        });
        mouse.sample(Some(mouse_at((40, 40))), Duration::ZERO, Some(1.0), |_| {
            panic!("seed with the button up")
        });
        let mut actions = Vec::new();
        let failed = mouse.sample(Some(click), Duration::ZERO, Some(1.0), |action| {
            actions.push(action);
            false
        });
        assert_eq!(
            actions,
            [
                controls::CursorAction::Capture(click.bounds),
                controls::CursorAction::Release
            ]
        );
        assert_eq!(failed.look, (0.0, 0.0));
        assert_eq!(failed.state.unwrap().position_x, 0);
    }

    #[test]
    fn auto_accept_taps_until_the_deadline_or_physical_input() {
        for ignore_host_input in [false, true] {
            let mut automation = controls::Automation::new(
                "0.4:Left,2.4:Tab,bad:Enter,3:unknown",
                "3.0",
                ignore_host_input,
            );
            let mut keys = |ms, real| automation.keys(Duration::from_millis(ms), real, true);
            let after_host_input = if ignore_host_input { &[ENTER][..] } else { &[] };
            assert!(keys(0, false).is_empty());
            assert_eq!(keys(250, false), [ENTER]);
            assert_eq!(keys(369, false), [ENTER]);
            assert!(keys(370, false).is_empty());
            assert_eq!(keys(400, false), [0x25]);
            assert!(keys(1369, false).is_empty());
            assert_eq!(keys(1370, false), [ENTER]);
            assert_eq!(keys(1450, true), after_host_input);
            assert!(keys(2020, false).is_empty());
            assert_eq!(keys(2400, false), [0x09], "explicit scripts still run");
            assert_eq!(keys(3190, false), after_host_input);
            assert_eq!(keys(3249, false), after_host_input);
            assert!(keys(3250, false).is_empty());
        }

        for input in ["", "0", "-2", "NaN", "inf", "invalid"] {
            let mut disabled = controls::Automation::new("", input, false);
            assert!(disabled.keys(Duration::ZERO, false, true).is_empty());
        }
    }

    #[test]
    fn auto_accept_window_starts_at_the_first_title_reading() {
        let mut automation = controls::Automation::new("", "0.05", false);
        let mut keys = |ms, reading| automation.keys(Duration::from_millis(ms), false, reading);
        assert!(keys(0, false).is_empty());
        assert!(keys(1000, false).is_empty());
        assert!(keys(1200, true).is_empty());
        assert!(keys(1449, true).is_empty());
        assert_eq!(keys(1450, true), [ENTER]);
        assert!(keys(1500, true).is_empty());
    }

    #[test]
    fn auto_accept_keeps_its_edges_after_a_delayed_poll() {
        let mut automation = controls::Automation::new("", "10", false);
        let mut keys = |ms| automation.keys(Duration::from_millis(ms), false, true);
        assert!(keys(0).is_empty());
        assert_eq!(keys(500), [ENTER]);
        assert!(keys(1700).is_empty());
        assert!(keys(2699).is_empty());
        assert_eq!(keys(2700), [ENTER]);
    }

    #[test]
    fn stopping_startup_auto_accept_releases_a_and_cancels_future_pulses() {
        let mut automation = controls::Automation::new("2:Tab", "180", true);
        let ms = Duration::from_millis;
        assert!(automation.keys(ms(0), false, true).is_empty());
        assert_eq!(automation.keys(ms(250), false, true), [ENTER]);
        automation.stop_auto_accept();
        assert!(automation.keys(ms(251), false, true).is_empty());
        assert_eq!(automation.keys(ms(2000), false, true), [0x09]);
        assert!(automation.keys(ms(3000), false, true).is_empty());
    }

    #[test]
    fn handoff_holds_each_edge_until_the_guest_reads_it_and_taps_once() {
        let dir = tempfile::tempdir().unwrap();
        let skip = dir.path().join("skip-verified");
        let (hub, host) = fake_with_handoff(Some(handoff::Files::new(dir.path().into())));
        let read = || current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        let buttons = || {
            let reading = read();
            let buttons = pad(reading).buttons;
            reading_release(reading);
            buttons
        };
        let enter = KeyState { virtual_key: ENTER, ..Default::default() };
        host.lock().unwrap().keys.push(enter);
        std::fs::write(&skip, "").unwrap();
        hub.poll();
        assert_eq!(buttons(), A, "the prompt marker alone does not stop startup input");
        std::fs::remove_file(&skip).unwrap();

        host.lock().unwrap().gameplay_started = true;
        hub.poll();
        assert_eq!(buttons(), 0);
        host.lock().unwrap().keys.clear();
        hub.poll();
        assert_eq!(buttons(), 0, "the first 3D present does not request a tap");

        std::fs::write(&skip, "").unwrap();
        hub.poll();
        let pressed = read();
        std::thread::sleep(Duration::from_micros(HISTORY_US + 1));
        hub.poll();
        assert_eq!(buttons(), A, "acquiring a reading does not consume the press");
        hub.poll();
        host.lock().unwrap().keys.push(enter);
        hub.poll();
        assert_eq!(pad(pressed).buttons, A);
        assert_eq!(buttons(), 0, "the release remains visible until the guest reads it");
        reading_release(pressed);
        hub.poll();
        assert_eq!(buttons(), A, "physical input resumes after the release");
        host.lock().unwrap().keys.clear();
        hub.poll();
        assert_eq!(buttons(), 0, "the persistent marker does not repeat the tap");
    }

    #[test]
    fn mouse_click_cancels_boot_taps_even_with_the_device_disabled() {
        let mut automation = controls::Automation::new("", "5", false);
        let mut mouse = controls::MouseTracker::default();
        for (ms, point, buttons, expected) in [
            (0, (40, 40), 0, &[][..]),
            (250, (41, 40), 0, &[ENTER][..]),
            (258, (41, 40), MOUSE_LEFT, &[][..]),
            (1200, (41, 40), 0, &[][..]),
        ] {
            let elapsed = Duration::from_millis(ms);
            let frame = controls::MouseFrame { buttons, ..mouse_at(point) };
            let input = mouse.sample(Some(frame), elapsed, None, |_| panic!("disabled"));
            assert!(input.state.is_none());
            assert_eq!(automation.keys(elapsed, input.active, true), expected);
        }
    }

    #[test]
    fn async_enumeration_waits_for_the_poll_and_unregistering_stops_callbacks() {
        let (hub, host) = fake();
        let log = Log::default();
        let token = register(hub, GAMEPAD_KIND, ASYNC_ENUMERATION, &log);
        assert!(log.lock().unwrap().is_empty());
        hub.poll();
        assert_eq!(*log.lock().unwrap(), [(FALLBACK, STATUS_CONNECTED, 0)]);

        let unregister = slot::<extern "system" fn(This, u64, u64) -> bool, _>(&hub.object, 0x68);
        assert!(unregister(&hub.object, token, 5000));
        host.lock().unwrap().pads[0] = Some(PadState {
            buttons: A,
            ..Default::default()
        });
        hub.poll();
        assert_eq!(log.lock().unwrap().len(), 1);
    }

    #[test]
    fn unregistering_waits_for_a_running_callback() {
        use std::sync::atomic::AtomicBool;
        static INSIDE: AtomicBool = AtomicBool::new(false);
        static LEAVE: AtomicBool = AtomicBool::new(false);
        static FROM_INSIDE: AtomicU32 = AtomicU32::new(0);
        extern "system" fn slow(
            token: u64,
            context: *mut c_void,
            _: *const Device,
            _: u64,
            _: u32,
            _: u32,
        ) {
            // From inside its own callback, unregistering fails at once.
            let unregister = slot::<extern "system" fn(This, u64, u64) -> bool, _>(context, 0x68);
            if !unregister(context.cast(), token, 0) {
                FROM_INSIDE.fetch_add(1, Ordering::SeqCst);
            }
            INSIDE.store(true, Ordering::SeqCst);
            while !LEAVE.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        let (hub, host) = fake();
        type Register = extern "system" fn(
            This,
            *const Device,
            u32,
            u32,
            u32,
            *mut c_void,
            Option<DeviceCallback>,
            *mut u64,
        ) -> HRESULT;
        let register = slot::<Register, _>(&hub.object, 0x48);
        let mut token = 0;
        let context = (&raw const hub.object).cast_mut().cast();
        assert_eq!(
            register(&hub.object, std::ptr::null(), GAMEPAD_KIND, 1, 0, context, Some(slow), &mut token),
            S_OK
        );
        host.lock().unwrap().pads[1] = Some(PadState {
            buttons: A,
            ..Default::default()
        });
        let poller = std::thread::spawn(|| hub.poll());
        while !INSIDE.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(1));
        }
        let unregister = slot::<extern "system" fn(This, u64, u64) -> bool, _>(&hub.object, 0x68);
        assert!(!unregister(&hub.object, token, 5000), "times out while it runs");
        let leave = std::thread::spawn(|| {
            std::thread::sleep(Duration::from_millis(50));
            LEAVE.store(true, Ordering::SeqCst);
        });
        let start = Instant::now();
        assert!(unregister(&hub.object, token, u64::MAX), "waits for it");
        assert!(start.elapsed() >= Duration::from_millis(40));
        assert_eq!(FROM_INSIDE.load(Ordering::SeqCst), 1);
        poller.join().unwrap();
        leave.join().unwrap();
    }

    #[test]
    fn devices_are_found_by_id_and_rumble_reaches_the_host() {
        let (hub, host) = fake();
        host.lock().unwrap().pads[2] = Some(PadState {
            buttons: A,
            ..Default::default()
        });
        hub.poll();
        let device = &hub.devices[2] as *const Device;
        let info = slot::<extern "system" fn(*const Device) -> *const u8, _>(device, 0x18);
        // SAFETY: the info has the id at +0x20.
        let id = unsafe { *(info(device).add(0x20) as *const [u8; 32]) };
        assert_ne!(id, [0; 32]);

        type Find = extern "system" fn(This, *const [u8; 32], Out) -> HRESULT;
        let find = slot::<Find, _>(&hub.object, 0x80);
        let mut out = std::ptr::null();
        assert_eq!(find(&hub.object, &id, &mut out), S_OK);
        assert_eq!(out, device.cast());
        assert_eq!(find(&hub.object, &[1; 32], &mut out), DEVICE_NOT_FOUND);
        assert!(out.is_null());

        type Rumble = extern "system" fn(*const Device, *const [f32; 4]);
        let rumble = slot::<Rumble, _>(device, 0x50);
        rumble(device, &[0.5, 1.0, 1.0, 1.0]);
        rumble(&hub.devices[FALLBACK], &[1.0; 4]);
        rumble(device, std::ptr::null());
        assert_eq!(host.lock().unwrap().rumble, [(2, 32767, 65535), (2, 0, 0)]);
    }

    fn fake_with_prompts(
        mode: active_input::PromptMode,
    ) -> (&'static Hub, Arc<Mutex<FakeHost>>) {
        fake_with_config(mode, false)
    }

    fn fake_with_config(
        mode: active_input::PromptMode,
        dual_input: bool,
    ) -> (&'static Hub, Arc<Mutex<FakeHost>>) {
        let host = Arc::new(Mutex::new(FakeHost::default()));
        let hub = Hub::new_with_config(
            Box::new(Fake {
                host: Arc::clone(&host),
                pad_connections: PadConnections::default(),
                handoff: None,
            }),
            mode,
            dual_input,
            Box::leak(Box::new(active_input::PromptSlot::new(mode.initial_family()))),
        );
        hub.poll_at(0);
        (hub, host)
    }

    fn current_any(hub: &Hub, kind: u32) -> Result<*const Reading, HRESULT> {
        type Current = extern "system" fn(This, u32, *const Device, Out) -> HRESULT;
        let mut out = std::ptr::null();
        let hr = slot::<Current, _>(&hub.object, 0x20)(
            &hub.object,
            kind,
            std::ptr::null(),
            &mut out,
        );
        result(hr, out)
    }

    #[test]
    fn active_input_hub_auto_tracks_transitions_hysteresis_and_lock_free_reads() {
        let (hub, host) = fake_with_prompts(active_input::PromptMode::Auto);
        assert_eq!(hub.active_prompt_family(), Some(InputFamily::Xbox));
        assert_eq!(hub.state().active_input.transition_count(), 0);

        // PlayStation pad connects with A already held: baseline only, no switch.
        {
            let mut h = host.lock().unwrap();
            h.pad_families[0] = InputFamily::PlayStation;
            h.pads[0] = Some(PadState {
                buttons: A,
                ..Default::default()
            });
            h.mouse = Some(MouseState {
                position_x: 50,
                position_y: 50,
                ..Default::default()
            });
        }
        hub.poll_at(50_000);
        assert_eq!(hub.active_prompt_family(), Some(InputFamily::Xbox));
        assert_eq!(hub.state().active_input.transition_count(), 0);

        // New B press on PlayStation pad switches Xbox -> PlayStation.
        host.lock().unwrap().pads[0] = Some(PadState {
            buttons: A | B,
            ..Default::default()
        });
        hub.poll_at(100_000);
        assert_eq!(hub.active_prompt_family(), Some(InputFamily::PlayStation));
        assert_eq!(hub.state().active_input.transition_count(), 1);

        // Polling again with unchanged state emits no extra transition.
        hub.poll_at(120_000);
        assert_eq!(hub.state().active_input.transition_count(), 1);

        // Key press 150 ms later (< 300 ms hysteresis) is blocked.
        host.lock().unwrap().keys = vec![key(b'W')];
        hub.poll_at(250_000);
        assert_eq!(hub.active_prompt_family(), Some(InputFamily::PlayStation));
        assert_eq!(hub.state().active_input.transition_count(), 1);

        // W, tapped inside the hysteresis window, is released by now; 2-count
        // mouse jitter at >= 300 ms is ignored.
        {
            let mut h = host.lock().unwrap();
            h.keys.clear();
            h.mouse = Some(MouseState {
                position_x: 52,
                position_y: 51,
                ..Default::default()
            });
        }
        hub.poll_at(400_000);
        assert_eq!(hub.active_prompt_family(), Some(InputFamily::PlayStation));
        assert_eq!(hub.state().active_input.transition_count(), 1);

        // Intentional mouse motion (>= 3 counts) switches PlayStation -> KeyboardMouse.
        host.lock().unwrap().mouse = Some(MouseState {
            position_x: 56,
            position_y: 51,
            ..Default::default()
        });
        hub.poll_at(410_000);
        assert_eq!(hub.active_prompt_family(), Some(InputFamily::KeyboardMouse));
        assert_eq!(hub.state().active_input.transition_count(), 2);

        // Xbox pad connects on slot 1 (baseline) then pulls trigger > 0.3 at +300 ms.
        {
            let mut h = host.lock().unwrap();
            h.pad_families[1] = InputFamily::Xbox;
            h.pads[1] = Some(PadState {
                left_trigger: 0.1,
                ..Default::default()
            });
        }
        hub.poll_at(700_000);
        assert_eq!(hub.active_prompt_family(), Some(InputFamily::KeyboardMouse));
        assert_eq!(hub.state().active_input.transition_count(), 2);

        host.lock().unwrap().pads[1] = Some(PadState {
            left_trigger: 0.5,
            ..Default::default()
        });
        hub.poll_at(710_000);
        assert_eq!(hub.active_prompt_family(), Some(InputFamily::Xbox));
        assert_eq!(hub.state().active_input.transition_count(), 3);
    }

    #[test]
    fn active_input_hub_off_and_forced_modes_do_not_switch() {
        for (mode, expected) in [
            (active_input::PromptMode::Off, None),
            (
                active_input::PromptMode::Forced(InputFamily::PlayStation),
                Some(InputFamily::PlayStation),
            ),
            (
                active_input::PromptMode::Forced(InputFamily::KeyboardMouse),
                Some(InputFamily::KeyboardMouse),
            ),
        ] {
            let (hub, host) = fake_with_prompts(mode);
            assert_eq!(hub.active_prompt_family(), expected);
            host.lock().unwrap().keys = vec![key(b'W')];
            hub.poll_at(500_000);
            assert_eq!(hub.active_prompt_family(), expected);
            assert_eq!(hub.state().active_input.transition_count(), 0);
        }
    }

    #[test]
    fn connected_at_rest_pad_switches_on_very_first_button_press() {
        let (hub, host) = fake_with_prompts(active_input::PromptMode::Auto);
        // PlayStation pad connects at exact zeros (filtered by PadConnections::filter,
        // but pad_connected[0] = true establishes its rest baseline).
        {
            let mut h = host.lock().unwrap();
            h.pad_families[0] = InputFamily::PlayStation;
            h.pads[0] = Some(PadState::default());
        }
        hub.poll_at(50_000);
        assert_eq!(hub.active_prompt_family(), Some(InputFamily::Xbox));
        assert_eq!(hub.state().active_input.transition_count(), 0);

        // Very first button press switches Xbox -> PlayStation immediately.
        host.lock().unwrap().pads[0] = Some(PadState {
            buttons: A,
            ..Default::default()
        });
        hub.poll_at(100_000);
        assert_eq!(hub.active_prompt_family(), Some(InputFamily::PlayStation));
        assert_eq!(hub.state().active_input.transition_count(), 1);
    }

    #[test]
    fn hub_excludes_scripted_keys_and_baselines_focus_regain() {
        let (hub, host) = fake_with_prompts(active_input::PromptMode::Auto);
        // Scripted ENTER must not switch Xbox -> KeyboardMouse.
        {
            let mut h = host.lock().unwrap();
            h.keys = vec![key(ENTER)];
            h.scripted_keys = vec![ENTER];
        }
        hub.poll_at(50_000);
        assert_eq!(hub.active_prompt_family(), Some(InputFamily::Xbox));

        // Window loses focus.
        {
            let mut h = host.lock().unwrap();
            h.keys.clear();
            h.scripted_keys.clear();
            h.focused = false;
        }
        hub.poll_at(100_000);
        assert_eq!(hub.active_prompt_family(), Some(InputFamily::Xbox));

        // Focus regained while Tab is held (Cmd-Tab): baselines without switching.
        {
            let mut h = host.lock().unwrap();
            h.focused = true;
            h.keys = vec![key(0x09)];
        }
        hub.poll_at(150_000);
        assert_eq!(hub.active_prompt_family(), Some(InputFamily::Xbox));

        // New key W switches Xbox -> KeyboardMouse.
        host.lock().unwrap().keys = vec![key(0x09), key(b'W')];
        hub.poll_at(200_000);
        assert_eq!(hub.active_prompt_family(), Some(InputFamily::KeyboardMouse));
    }

    #[test]
    fn dual_input_keeps_fallback_alive_routes_by_active_device_and_clears_held_state() {
        let (hub, host) = fake_with_config(active_input::PromptMode::Auto, true);
        let log = Log::default();
        register(hub, GAMEPAD_KIND, 2, &log);
        assert_eq!(*log.lock().unwrap(), [(FALLBACK, STATUS_CONNECTED, 0)]);
        // Initial active family is Xbox -> mouse capture disabled.
        assert_eq!(host.lock().unwrap().capture_allowed, [false]);

        // Connect physical PlayStation pad with A and stick held (baseline only; active stays Xbox).
        {
            let mut h = host.lock().unwrap();
            h.pad_families[0] = InputFamily::PlayStation;
            h.pads[0] = Some(PadState {
                buttons: A,
                left_x: 0.9,
                right_trigger: 0.8,
                ..Default::default()
            });
            h.mouse = Some(MouseState {
                position_x: 10,
                position_y: 10,
                ..Default::default()
            });
        }
        hub.poll_at(50_000);
        // FALLBACK stays connected alongside physical pad 0!
        assert_eq!(
            log.lock().unwrap()[1..],
            [(0, STATUS_CONNECTED, 0)],
            "FALLBACK must stay connected when physical pad connects"
        );
        let r0 = current(hub, GAMEPAD_KIND, 0).unwrap();
        assert_eq!(pad(r0).buttons, A);
        assert_eq!(pad(r0).left_x, 0.9);
        release(r0);
        let rfb = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(pad(rfb), PadState::default());
        release(rfb);

        // Press W + Enter + MOUSE_LEFT while physical pad is STILL holding A/stick/trigger:
        // switches to KeyboardMouse, zeros physical pad (0 stuck buttons/axes), enables mouse capture!
        {
            let mut h = host.lock().unwrap();
            h.keys = vec![key(b'W'), key(ENTER)];
            h.mouse = Some(MouseState {
                buttons: MOUSE_LEFT,
                position_x: 10,
                position_y: 10,
                ..Default::default()
            });
        }
        hub.poll_at(100_000);
        assert_eq!(hub.active_prompt_family(), Some(InputFamily::KeyboardMouse));
        assert_eq!(host.lock().unwrap().capture_allowed, [false, true]);

        // Physical pad 0 is immediately zeroed (no stuck A, stick, or trigger).
        let r0 = current(hub, GAMEPAD_KIND, 0).unwrap();
        assert_eq!(pad(r0), PadState::default());
        release(r0);
        // FALLBACK delivers KM bindings, and GetCurrentReading(GAMEPAD_KIND, null) picks FALLBACK.
        let rfb = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(
            pad(rfb),
            PadState {
                buttons: A,
                left_y: 1.0,
                right_trigger: 1.0,
                ..Default::default()
            }
        );
        release(rfb);
        let r_any = current_any(hub, GAMEPAD_KIND).unwrap();
        assert_eq!(pad(r_any).left_y, 1.0);
        assert_eq!(pad(r_any).buttons, A);
        release(r_any);
        let rk = current(hub, KEYBOARD_KIND, KEYBOARD).unwrap();
        assert_eq!(key_count(rk), 2);
        release(rk);

        // 300 ms later, press B on physical PlayStation pad while W + Enter + MOUSE_LEFT are STILL held:
        // switches to PlayStation, zeros FALLBACK, clears KEYBOARD and MOUSE buttons, releases mouse capture!
        host.lock().unwrap().pads[0] = Some(PadState {
            buttons: A | B,
            left_x: -0.75,
            ..Default::default()
        });
        hub.poll_at(400_000);
        assert_eq!(hub.active_prompt_family(), Some(InputFamily::PlayStation));
        assert_eq!(host.lock().unwrap().capture_allowed, [false, true, false]);

        // FALLBACK is immediately neutral (0 stuck buttons/axes/triggers).
        let rfb = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(pad(rfb), PadState::default());
        release(rfb);
        // KEYBOARD has 0 stuck keys.
        let rk = current(hub, KEYBOARD_KIND, KEYBOARD).unwrap();
        assert_eq!(key_count(rk), 0);
        release(rk);
        // MOUSE has 0 stuck buttons.
        let rm = current(hub, MOUSE_KIND, MOUSE).unwrap();
        let get_mouse =
            slot::<extern "system" fn(*const Reading, *mut MouseState) -> bool, _>(rm, 0x80);
        let mut ms = MouseState::default();
        assert!(get_mouse(rm, &mut ms));
        assert_eq!(ms.buttons, 0);
        release(rm);
        // Physical pad 0 drives GetCurrentReading(GAMEPAD_KIND, null) and direct device read.
        let r_any = current_any(hub, GAMEPAD_KIND).unwrap();
        assert_eq!(pad(r_any).buttons, A | B);
        assert_eq!(pad(r_any).left_x, -0.75);
        release(r_any);
    }

    #[test]
    fn dual_input_focus_loss_clears_all_devices_and_regain_baselines_held_keys() {
        let (hub, host) = fake_with_config(active_input::PromptMode::Auto, true);
        // Switch to KeyboardMouse with W held and physical pad connected.
        {
            let mut h = host.lock().unwrap();
            h.pad_families[0] = InputFamily::PlayStation;
            h.pads[0] = Some(PadState {
                buttons: A,
                ..Default::default()
            });
            h.keys = vec![key(b'W')];
            h.mouse = Some(MouseState {
                buttons: MOUSE_LEFT,
                ..Default::default()
            });
        }
        hub.poll_at(100_000);
        assert_eq!(hub.active_prompt_family(), Some(InputFamily::KeyboardMouse));
        assert_eq!(host.lock().unwrap().capture_allowed, [false, true]);

        // Window loses focus while keys and pad buttons are held: zero stuck state everywhere!
        {
            let mut h = host.lock().unwrap();
            h.focused = false;
            h.mouse = None;
        }
        hub.poll_at(150_000);
        assert_eq!(host.lock().unwrap().capture_allowed, [false, true, false]);
        let rfb = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(pad(rfb), PadState::default());
        release(rfb);
        let r0 = current(hub, GAMEPAD_KIND, 0).unwrap();
        assert_eq!(pad(r0), PadState::default());
        release(r0);
        let rk = current(hub, KEYBOARD_KIND, KEYBOARD).unwrap();
        assert_eq!(key_count(rk), 0);
        release(rk);
        assert_eq!(current(hub, MOUSE_KIND, MOUSE), Err(DEVICE_DISCONNECTED));

        // Switch to PlayStation while unfocused, then regain focus with Tab held (Cmd-Tab):
        // must NOT falsely switch back to KeyboardMouse.
        host.lock().unwrap().pads[0] = Some(PadState {
            buttons: A | B,
            ..Default::default()
        });
        hub.poll_at(450_000);
        assert_eq!(hub.active_prompt_family(), Some(InputFamily::PlayStation));

        {
            let mut h = host.lock().unwrap();
            h.focused = true;
            h.keys = vec![key(0x09)];
        }
        hub.poll_at(500_000);
        assert_eq!(hub.active_prompt_family(), Some(InputFamily::PlayStation));
        assert_eq!(host.lock().unwrap().capture_allowed, [false, true, false]);
    }

    #[test]
    fn dual_input_works_with_prompt_mode_off_and_opposing_keys_cancel() {
        let (hub, host) = fake_with_config(active_input::PromptMode::Off, true);
        assert_eq!(hub.active_prompt_family(), None);

        // Connect physical pad and switch to KM via opposing keys W+S and A+D + I+K + J+L.
        {
            let mut h = host.lock().unwrap();
            h.pads[0] = Some(PadState {
                buttons: B,
                ..Default::default()
            });
            h.keys = vec![
                key(b'W'),
                key(b'S'),
                key(b'A'),
                key(b'D'),
                key(b'I'),
                key(b'K'),
                key(b'J'),
                key(b'L'),
            ];
        }
        hub.poll_at(50_000);
        // Active switched to KM for routing/capture, while prompt slot stays None (PromptMode::Off).
        assert_eq!(hub.active_prompt_family(), None);
        assert_eq!(host.lock().unwrap().capture_allowed, [false, true]);
        let rfb = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(pad(rfb), PadState::default());
        release(rfb);
        let r0 = current(hub, GAMEPAD_KIND, 0).unwrap();
        assert_eq!(pad(r0), PadState::default());
        release(r0);
    }

    #[test]
    fn mouse_tracker_release_capture_immediately_unlocks_and_clears_state() {
        use controls::CursorAction::{Capture, Recenter, Release};
        let mut mouse = controls::MouseTracker::default();
        let start = mouse_at((40, 40));
        let click = controls::MouseFrame {
            buttons: MOUSE_LEFT,
            ..start
        };
        let moved = controls::MouseFrame {
            point: (76, 52),
            ..mouse_at((60, 60))
        };
        mouse.sample(Some(start), Duration::ZERO, Some(1.0), |_| true);
        let mut actions = Vec::new();
        mouse.sample(Some(click), Duration::from_millis(8), Some(1.0), |a| {
            actions.push(a);
            true
        });
        assert_eq!(actions, [Capture(start.bounds)]);
        actions.clear();
        let moving = mouse.sample(Some(moved), Duration::from_millis(16), Some(1.0), |a| {
            actions.push(a);
            true
        });
        assert_eq!(actions, [Recenter((60, 60))]);
        assert_ne!(moving.look, (0.0, 0.0));

        // Immediate release on switch to gamepad emits Release and clears look/buttons.
        actions.clear();
        mouse.release_capture(|a| {
            actions.push(a);
            true
        });
        assert_eq!(actions, [Release]);
        // Subsequent release_capture is a no-op.
        actions.clear();
        mouse.release_capture(|a| {
            actions.push(a);
            true
        });
        assert!(actions.is_empty());
    }

    #[test]
    fn source_change_to_game_read_latency_is_well_below_poll_interval() {
        let (hub, host) = fake_with_config(active_input::PromptMode::Auto, true);
        host.lock().unwrap().pads[0] = Some(PadState::default());
        hub.poll();

        let started = Instant::now();
        host.lock().unwrap().pads[0] = Some(PadState {
            buttons: A,
            ..Default::default()
        });
        hub.poll();
        let reading = current_any(hub, GAMEPAD_KIND).unwrap();
        let elapsed = started.elapsed();
        assert_eq!(pad(reading).buttons, A);
        release(reading);
        assert!(
            elapsed < POLL,
            "source->read latency {:?} exceeded poll interval {:?}",
            elapsed,
            POLL
        );
    }

    #[test]
    fn dual_input_pad_press_held_through_hysteresis_reaches_the_game() {
        let (hub, host) = fake_with_config(active_input::PromptMode::Off, true);
        host.lock().unwrap().pads[0] = Some(PadState {
            left_x: 0.01,
            ..Default::default()
        });
        hub.poll_at(10_000);
        host.lock().unwrap().keys = vec![key(b'W')];
        hub.poll_at(100_000);
        assert_eq!(hub.state().active_input.active_family(), InputFamily::KeyboardMouse);

        // A pressed 50 ms after the switch and held: hysteresis holds the
        // switch back, then lets it through instead of dropping the press.
        {
            let mut h = host.lock().unwrap();
            h.keys.clear();
            h.pads[0] = Some(PadState {
                buttons: A,
                left_x: 0.01,
                ..Default::default()
            });
        }
        hub.poll_at(150_000);
        assert_eq!(hub.state().active_input.active_family(), InputFamily::KeyboardMouse);
        hub.poll_at(400_000);
        assert_eq!(hub.state().active_input.active_family(), InputFamily::Xbox);
        let r = current_any(hub, GAMEPAD_KIND).unwrap();
        assert_eq!(pad(r).buttons, A);
        release(r);
    }

    #[test]
    fn dual_input_never_writes_off_or_forced_prompts() {
        for (mode, use_keys) in [
            (active_input::PromptMode::Off, true),
            (active_input::PromptMode::Forced(InputFamily::Xbox), true),
            (active_input::PromptMode::Forced(InputFamily::PlayStation), true),
            (active_input::PromptMode::Forced(InputFamily::KeyboardMouse), false),
        ] {
            let (hub, host) = fake_with_config(mode, true);
            host.lock().unwrap().pads[0] = Some(PadState {
                left_x: 0.01,
                ..Default::default()
            });
            hub.poll_at(10_000);
            if use_keys {
                host.lock().unwrap().keys = vec![key(b'W')];
            } else {
                host.lock().unwrap().pads[0] = Some(PadState {
                    buttons: A,
                    ..Default::default()
                });
            }
            hub.poll_at(500_000);
            assert_eq!(hub.state().active_input.transition_count(), 1);
            assert_eq!(hub.active_prompt_family(), mode.initial_family());
        }
    }

    #[test]
    fn replay_scenario_gamepad_to_keyboard_mouse_to_gamepad_transitions_and_game_reads() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("scenario-pad-kbm-pad.vinput");
        let ps_families = [
            InputFamily::PlayStation,
            InputFamily::Xbox,
            InputFamily::Xbox,
            InputFamily::Xbox,
        ];
        let trace = vec![
            // t=0: PlayStation pad and mouse establish baseline (no switch).
            record_replay::RecordedSample {
                timestamp_us: 0,
                sample: InputSample {
                    pads: [Some(PadState::default()), None, None, None],
                    pad_families: ps_families,
                    mouse: Some(MouseState {
                        position_x: 50,
                        position_y: 50,
                        ..Default::default()
                    }),
                    ..Default::default()
                },
            },
            // t=100ms: PlayStation pad presses A -> Xbox -> PlayStation.
            record_replay::RecordedSample {
                timestamp_us: 100_000,
                sample: InputSample {
                    pads: [
                        Some(PadState {
                            buttons: A,
                            ..Default::default()
                        }),
                        None,
                        None,
                        None,
                    ],
                    pad_families: ps_families,
                    mouse: Some(MouseState {
                        position_x: 50,
                        position_y: 50,
                        ..Default::default()
                    }),
                    ..Default::default()
                },
            },
            // t=450ms (>=300ms hysteresis): keyboard W + mouse click/move -> PlayStation -> KeyboardMouse.
            record_replay::RecordedSample {
                timestamp_us: 450_000,
                sample: InputSample {
                    pads: [Some(PadState::default()), None, None, None],
                    pad_families: ps_families,
                    keys: vec![key(b'W')],
                    mouse: Some(MouseState {
                        buttons: MOUSE_LEFT,
                        position_x: 62,
                        position_y: 50,
                        ..Default::default()
                    }),
                    ..Default::default()
                },
            },
            // t=800ms (>=300ms hysteresis): PlayStation pad presses B -> KeyboardMouse -> PlayStation.
            record_replay::RecordedSample {
                timestamp_us: 800_000,
                sample: InputSample {
                    pads: [
                        Some(PadState {
                            buttons: B,
                            ..Default::default()
                        }),
                        None,
                        None,
                        None,
                    ],
                    pad_families: ps_families,
                    keys: Vec::new(),
                    mouse: Some(MouseState {
                        buttons: 0,
                        position_x: 62,
                        position_y: 50,
                        ..Default::default()
                    }),
                    ..Default::default()
                },
            },
        ];
        record_replay::save_trace_file(&path, &trace).unwrap();
        let loaded = record_replay::load_trace_file(&path).unwrap();

        let clock_us = Arc::new(AtomicU64::new(0));
        let clock_ref = Arc::clone(&clock_us);
        let replay = record_replay::ReplaySource::from_samples(
            loaded,
            Box::new(move || clock_ref.load(Ordering::Relaxed)),
        );
        let hub = Hub::new_with_config(
            Box::new(replay),
            active_input::PromptMode::Auto,
            false,
            Box::leak(Box::new(active_input::PromptSlot::new(
                active_input::PromptMode::Auto.initial_family(),
            ))),
        );

        // Baseline at t=0.
        hub.poll_at(0);
        assert_eq!(hub.active_prompt_family(), Some(InputFamily::Xbox));
        assert_eq!(hub.state().active_input.transition_count(), 0);

        // Phase 1: Gamepad (PlayStation) press A.
        clock_us.store(100_000, Ordering::Relaxed);
        hub.poll_at(100_000);
        assert_eq!(hub.active_prompt_family(), Some(InputFamily::PlayStation));
        assert_eq!(hub.state().active_input.transition_count(), 1);
        let r_pad1 = current(hub, GAMEPAD_KIND, 0).unwrap();
        assert_eq!(pad(r_pad1).buttons, A);
        release(r_pad1);

        // Phase 2: Keyboard + Mouse input.
        clock_us.store(450_000, Ordering::Relaxed);
        hub.poll_at(450_000);
        assert_eq!(hub.active_prompt_family(), Some(InputFamily::KeyboardMouse));
        assert_eq!(hub.state().active_input.transition_count(), 2);
        let r_key = current(hub, KEYBOARD_KIND, KEYBOARD).unwrap();
        let key_count = slot::<extern "system" fn(*const Reading) -> u32, _>(r_key, 0x70);
        let get_keys =
            slot::<extern "system" fn(*const Reading, u32, *mut KeyState) -> u32, _>(r_key, 0x78);
        assert_eq!(key_count(r_key), 1);
        let mut got_keys = [KeyState::default(); 2];
        assert_eq!(get_keys(r_key, 2, got_keys.as_mut_ptr()), 1);
        assert_eq!(got_keys[0].virtual_key, b'W');
        release(r_key);

        let r_mouse = current(hub, MOUSE_KIND, MOUSE).unwrap();
        let get_mouse =
            slot::<extern "system" fn(*const Reading, *mut MouseState) -> bool, _>(r_mouse, 0x80);
        let mut got_mouse = MouseState::default();
        assert!(get_mouse(r_mouse, &mut got_mouse));
        assert_eq!(got_mouse.buttons, MOUSE_LEFT);
        assert_eq!(got_mouse.position_x, 62);
        release(r_mouse);

        // Phase 3: Back to Gamepad (PlayStation) press B.
        clock_us.store(800_000, Ordering::Relaxed);
        hub.poll_at(800_000);
        assert_eq!(hub.active_prompt_family(), Some(InputFamily::PlayStation));
        assert_eq!(hub.state().active_input.transition_count(), 3);
        let r_pad2 = current(hub, GAMEPAD_KIND, 0).unwrap();
        assert_eq!(pad(r_pad2).buttons, B);
        release(r_pad2);

        // End-of-stream: next poll releases B cleanly with zero stuck buttons and no spurious switch.
        clock_us.store(808_000, Ordering::Relaxed);
        hub.poll_at(808_000);
        assert_eq!(hub.active_prompt_family(), Some(InputFamily::PlayStation));
        assert_eq!(hub.state().active_input.transition_count(), 3);
        let r_neutral = current(hub, GAMEPAD_KIND, 0).unwrap();
        assert_eq!(pad(r_neutral), PadState::default());
        release(r_neutral);
    }

    #[test]
    fn replay_end_of_stream_releases_fallback_pad_buttons_cleanly() {
        let clock_us = Arc::new(AtomicU64::new(0));
        let clock_ref = Arc::clone(&clock_us);
        let replay = record_replay::ReplaySource::from_samples(
            vec![record_replay::RecordedSample {
                timestamp_us: 0,
                sample: InputSample {
                    keys: vec![key(ENTER)],
                    ..Default::default()
                },
            }],
            Box::new(move || clock_ref.load(Ordering::Relaxed)),
        );
        let hub = Hub::new(Box::new(replay));

        hub.poll_at(0);
        let held = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(pad(held).buttons, A);
        release(held);

        clock_us.store(8_000, Ordering::Relaxed);
        hub.poll_at(8_000);
        let released = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(pad(released), PadState::default());
        release(released);
    }

    #[test]
    fn record_and_replay_edges_visible_on_next_poll() {
        const ITERATIONS: usize = 200;

        // 1. ReplaySource -> Hub::poll_at -> game read: every scheduled edge is visible
        // immediately on the poll at its timestamp (within 1 poll period).
        let samples: Vec<record_replay::RecordedSample> = (0..ITERATIONS)
            .map(|i| record_replay::RecordedSample {
                timestamp_us: (i as u64) * 8_000,
                sample: InputSample {
                    pads: [
                        Some(PadState {
                            buttons: if i % 2 == 0 { A } else { B },
                            ..Default::default()
                        }),
                        None,
                        None,
                        None,
                    ],
                    ..Default::default()
                },
            })
            .collect();
        let clock_us = Arc::new(AtomicU64::new(0));
        let clock_ref = Arc::clone(&clock_us);
        let replay = record_replay::ReplaySource::from_samples(
            samples,
            Box::new(move || clock_ref.load(Ordering::Relaxed)),
        );
        let hub = Hub::new(Box::new(replay));

        for i in 0..ITERATIONS {
            let ts = (i as u64) * 8_000;
            let expected = if i % 2 == 0 { A } else { B };
            if i > 0 {
                let prev = if (i - 1) % 2 == 0 { A } else { B };
                let before_ts = ts - 1;
                clock_us.store(before_ts, Ordering::Relaxed);
                hub.poll_at(before_ts);
                let reading = current(hub, GAMEPAD_KIND, 0).unwrap();
                assert_eq!(pad(reading).buttons, prev);
                release(reading);
            }
            clock_us.store(ts, Ordering::Relaxed);
            hub.poll_at(ts);
            let reading = current(hub, GAMEPAD_KIND, 0).unwrap();
            let got = pad(reading).buttons;
            release(reading);
            assert_eq!(got, expected);
        }

        // 2. RecordingSource -> Hub::poll_at -> game read: every host edge is visible
        // immediately on the very next poll without buffering delay.
        let dir = tempfile::tempdir().unwrap();
        let rec_path = dir.path().join("edge-visibility-record.vinput");
        let host = Arc::new(Mutex::new(FakeHost::default()));
        let rec_clock = Arc::new(AtomicU64::new(0));
        let rec_clock_ref = Arc::clone(&rec_clock);
        let recorder = record_replay::RecordingSource::to_file_with_clock(
            Box::new(Fake {
                host: Arc::clone(&host),
                pad_connections: PadConnections::default(),
                handoff: None,
            }),
            &rec_path,
            Box::new(move || rec_clock_ref.load(Ordering::Relaxed)),
        )
        .unwrap();
        let rec_hub = Hub::new(Box::new(recorder));

        for i in 0..ITERATIONS {
            let ts = (i as u64) * 8_000;
            let expected = if i % 2 == 0 { A } else { B };
            host.lock().unwrap().pads[0] = Some(PadState {
                buttons: expected,
                ..Default::default()
            });
            rec_clock.store(ts, Ordering::Relaxed);
            rec_hub.poll_at(ts);
            let reading = current(rec_hub, GAMEPAD_KIND, 0).unwrap();
            let got = pad(reading).buttons;
            release(reading);
            assert_eq!(got, expected);
        }
    }

    #[test]
    fn recording_source_forwards_set_capture_allowed_under_dual_input() {
        let dir = tempfile::tempdir().unwrap();
        let rec_path = dir.path().join("dual-capture-forward.vinput");
        let host = Arc::new(Mutex::new(FakeHost::default()));
        let rec_clock = Arc::new(AtomicU64::new(0));
        let rec_clock_ref = Arc::clone(&rec_clock);
        let recorder = record_replay::RecordingSource::to_file_with_clock(
            Box::new(Fake {
                host: Arc::clone(&host),
                pad_connections: PadConnections::default(),
                handoff: None,
            }),
            &rec_path,
            Box::new(move || rec_clock_ref.load(Ordering::Relaxed)),
        )
        .unwrap();
        let hub = Hub::new_with_config(
            Box::new(recorder),
            active_input::PromptMode::Off,
            true,
            Box::leak(Box::new(active_input::PromptSlot::new(None))),
        );

        // Initial poll with pad connected at rest: active family is Xbox -> capture disallowed (false).
        host.lock().unwrap().pads[0] = Some(PadState::default());
        hub.poll_at(0);
        assert_eq!(host.lock().unwrap().capture_allowed, vec![false]);

        // Press W -> switches to KeyboardMouse -> capture allowed (true).
        host.lock().unwrap().keys = vec![key(b'W')];
        rec_clock.store(100_000, Ordering::Relaxed);
        hub.poll_at(100_000);
        assert_eq!(host.lock().unwrap().capture_allowed, vec![false, true]);

        // Press A on pad after hysteresis -> switches back to Xbox -> capture disallowed (false).
        {
            let mut h = host.lock().unwrap();
            h.keys.clear();
            h.pads[0] = Some(PadState {
                buttons: A,
                ..Default::default()
            });
        }
        rec_clock.store(500_000, Ordering::Relaxed);
        hub.poll_at(500_000);
        assert_eq!(
            host.lock().unwrap().capture_allowed,
            vec![false, true, false]
        );
    }
}
