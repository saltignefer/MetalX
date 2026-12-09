//! Drawable sizing and work-area placement for Metal worker windows.
#![allow(dead_code)] // Consumed by the Metal renderer.

const PADDING: i32 = 12;
const MAX_SLOT: usize = 7;
const MIN_OVERFLOW_HEIGHT: i32 = 60;

fn parse_size(value: &str) -> Option<(u32, u32)> {
    let (width, height) = value.split_once(['x', 'X'])?;
    let width: u32 = width.trim().parse().ok()?;
    let height: u32 = height.trim().parse().ok()?;
    Some((width.clamp(320, 8192), height.clamp(180, 8192)))
}

pub(crate) fn drawable_size(default_w: u32, default_h: u32) -> (u32, u32) {
    std::env::var("VICTORY_WINDOW_SIZE")
        .ok()
        .and_then(|value| parse_size(&value))
        .unwrap_or((default_w, default_h))
}

/// The outer size of a window whose client area of `client` pixels, framed by
/// `chrome`, fits a work area of `area`. A client that does not fit shrinks
/// with its aspect ratio kept: the drawable keeps its size, so the window
/// system then scales it the same along both axes.
pub(crate) fn fit_outer(area: (i32, i32), client: (i32, i32), chrome: (i32, i32)) -> (i32, i32) {
    let outer = (client.0.saturating_add(chrome.0), client.1.saturating_add(chrome.1));
    let room = (area.0 - chrome.0, area.1 - chrome.1);
    if client.0 <= 0 || client.1 <= 0 || room.0 <= 0 || room.1 <= 0 || (outer.0 <= area.0 && outer.1 <= area.1) {
        return outer;
    }
    let [cw, ch, rw, rh] = [client.0, client.1, room.0, room.1].map(i64::from);
    let (w, h) = if rw * ch <= rh * cw { (rw, (ch * rw / cw).max(1)) } else { ((cw * rh / ch).max(1), rh) };
    (w as i32 + chrome.0, h as i32 + chrome.1)
}

/// Returns outer bounds (left, top, right, bottom) within the monitor work
/// area. Valid slots fill the first two rows left to right. Extra slots use
/// further rows, with less height if the work area is short.
pub(crate) fn compute_slot_rect(
    mon: (i32, i32, i32, i32),
    win_w: i32,
    win_h: i32,
    slot: Option<usize>,
) -> (i32, i32, i32, i32) {
    let (left, top, right, bottom) = mon;
    let width = right.saturating_sub(left);
    let height = bottom.saturating_sub(top);
    if width <= 0 || height <= 0 {
        return (left, top, left, top);
    }

    let win_w = win_w.max(1);
    let win_h = win_h.max(1);
    let Some(slot) = slot.filter(|&slot| slot <= MAX_SLOT) else {
        let width_used = win_w.min(width);
        let height_used = win_h.min(height);
        let x = left + (width - width_used) / 2;
        let y = top + (height - height_used) / 2;
        return (x, y, x + width_used, y + height_used);
    };

    let columns = if width >= win_w.saturating_mul(3).saturating_add(4 * PADDING) {
        3
    } else {
        2
    };
    let rows = (MAX_SLOT as i32 + columns) / columns;
    if width < columns || height < rows {
        return (left, top, left, top);
    }
    let gap = PADDING
        .min((width - columns) / (columns + 1))
        .min((height - rows) / (rows + 1));
    let cell_w = win_w.min((width - (columns + 1) * gap) / columns);
    let row_space = height - (rows + 1) * gap;
    let overflow_rows = rows - 2;
    let overflow_min = win_h.min(MIN_OVERFLOW_HEIGHT).min(row_space / rows);
    let main_h = win_h.min((row_space - overflow_rows * overflow_min) / 2);
    let overflow_h = win_h.min((row_space - 2 * main_h) / overflow_rows);

    let col = slot as i32 % columns;
    let row = slot as i32 / columns;
    let cell_h = if row < 2 { main_h } else { overflow_h };
    let x = left + gap + col * (cell_w + gap);
    let y = top + gap + row.min(2) * (main_h + gap) + (row - 2).max(0) * (overflow_h + gap);
    (x, y, x + cell_w, y + cell_h)
}

#[cfg(windows)]
#[allow(unused_imports)] // Consumed by the Metal renderer.
pub(crate) use win32::{
    finish_startup_background, initialize_title_window, position_and_title_window, secondary_monitor_rect,
};

#[cfg(windows)]
mod win32 {
    use super::{compute_slot_rect, fit_outer};
    use windows::Win32::Foundation::{HANDLE, HWND, LPARAM, LRESULT, RECT, WPARAM};
    use windows::Win32::Graphics::Gdi::{
        BLACKNESS, EnumDisplayMonitors, GetDC, GetMonitorInfoW, HDC, HMONITOR,
        MONITOR_DEFAULTTOPRIMARY, MONITORINFO, MonitorFromWindow, PatBlt, ReleaseDC,
    };
    use windows::Win32::System::Threading::GetCurrentThreadId;
    use windows::Win32::UI::Shell::{DefSubclassProc, RemoveWindowSubclass, SetWindowSubclass};
    use windows::Win32::UI::WindowsAndMessaging::{
        AdjustWindowRectEx, GWL_EXSTYLE, GWL_STYLE, GetClientRect, GetMenu, GetPropW,
        GetWindowLongW, GetWindowThreadProcessId, IsWindowVisible, MONITORINFOF_PRIMARY, RemovePropW,
        SWP_ASYNCWINDOWPOS, SWP_NOACTIVATE, SWP_NOZORDER, SWP_SHOWWINDOW, SetPropW,
        SetWindowPos, SetWindowTextW, WINDOW_EX_STYLE, WINDOW_STYLE, WM_ERASEBKGND, WM_NCDESTROY,
    };
    use windows::core::{BOOL, PCWSTR, w};

    const STARTUP_BACKGROUND: PCWSTR = w!("victory.metal-startup-background");

    pub(crate) fn initialize_title_window(hwnd: HWND, width: u32, height: u32) {
        install_startup_background(hwnd);
        position_and_title_window(hwnd, width, height);
        // Paint once even if the owner has not started pumping window messages.
        // SAFETY: the window is live and the DC is released on the same thread.
        unsafe {
            let dc = GetDC(Some(hwnd));
            if !dc.is_invalid() {
                black_client(hwnd, dc);
                ReleaseDC(Some(hwnd), dc);
            }
        }
    }

    /// Install on the window's owner thread before the initial placement.
    fn install_startup_background(hwnd: HWND) {
        // SAFETY: the caller owns this live window. The property is a boolean marker.
        unsafe {
            if SetPropW(hwnd, STARTUP_BACKGROUND, Some(HANDLE(std::ptr::dangling_mut()))).is_err() {
                return;
            }
            if !SetWindowSubclass(hwnd, Some(startup_window_proc), 0, 0).as_bool() {
                finish_startup_background(hwnd);
            }
        }
    }

    pub(crate) fn finish_startup_background(hwnd: HWND) {
        // SAFETY: no allocation is stored or freed. The submit thread can clear
        // the marker without sending a synchronous message to the owner thread.
        let _ = unsafe { RemovePropW(hwnd, STARTUP_BACKGROUND) };
    }

    unsafe extern "system" fn startup_window_proc(
        hwnd: HWND,
        message: u32,
        wparam: WPARAM,
        lparam: LPARAM,
        id: usize,
        _: usize,
    ) -> LRESULT {
        // SAFETY: the subclass API supplies a live HWND. WM_ERASEBKGND supplies the DC.
        unsafe {
            if message == WM_ERASEBKGND {
                // BeginPaint also sends this message when the update region needs erasing.
                if GetPropW(hwnd, STARTUP_BACKGROUND).is_invalid() {
                    let _ = RemoveWindowSubclass(hwnd, Some(startup_window_proc), id);
                } else if black_client(hwnd, HDC(wparam.0 as *mut _)) {
                    return LRESULT(1);
                }
            } else if message == WM_NCDESTROY {
                finish_startup_background(hwnd);
                let _ = RemoveWindowSubclass(hwnd, Some(startup_window_proc), id);
            }
            DefSubclassProc(hwnd, message, wparam, lparam)
        }
    }

    unsafe fn black_client(hwnd: HWND, dc: HDC) -> bool {
        let mut client = RECT::default();
        // SAFETY: GetClientRect writes to client. The caller provides a live DC.
        unsafe {
            GetClientRect(hwnd, &mut client).is_ok()
                && PatBlt(dc, 0, 0, client.right, client.bottom, BLACKNESS).as_bool()
        }
    }

    fn monitor_info(monitor: HMONITOR) -> Option<MONITORINFO> {
        let mut info = MONITORINFO {
            cbSize: size_of::<MONITORINFO>() as u32,
            ..Default::default()
        };
        // SAFETY: GetMonitorInfoW receives a writable MONITORINFO.
        unsafe { GetMonitorInfoW(monitor, &mut info) }
            .as_bool()
            .then_some(info)
    }

    /// Secondary monitors are indexed left to right, then top to bottom.
    /// An unavailable index falls back to the first secondary monitor.
    pub(crate) fn secondary_monitor_rect() -> Option<RECT> {
        unsafe extern "system" fn collect(
            monitor: HMONITOR,
            _: HDC,
            _: *mut RECT,
            data: LPARAM,
        ) -> BOOL {
            if let Some(info) = monitor_info(monitor)
                && info.dwFlags & MONITORINFOF_PRIMARY == 0
            {
                // SAFETY: the caller lends us this vector for synchronous enumeration.
                let monitors = unsafe { &mut *(data.0 as *mut Vec<RECT>) };
                monitors.push(info.rcWork);
            }
            true.into()
        }

        let mut monitors = Vec::<RECT>::new();
        // SAFETY: collect receives a live vector and only runs during this call.
        let enumerated = unsafe {
            EnumDisplayMonitors(
                None,
                None,
                Some(collect),
                LPARAM((&mut monitors as *mut Vec<RECT>) as isize),
            )
        };
        if !enumerated.as_bool() {
            return None;
        }
        monitors.sort_by_key(|rect| (rect.left, rect.top, rect.right, rect.bottom));
        let index = std::env::var("VICTORY_WINDOW_MONITOR")
            .ok()
            .and_then(|value| value.trim().parse::<usize>().ok())
            .unwrap_or(0);
        monitors.get(index).or_else(|| monitors.first()).copied()
    }

    /// Places and shows the window without activating it. Call on the owning
    /// thread to also set its title (SetWindowTextW sends WM_SETTEXT).
    pub(crate) fn position_and_title_window(hwnd: HWND, client_w: u32, client_h: u32) {
        // SAFETY: the renderer passes a live HWND. Text is set on its owner.
        unsafe {
            if let Ok(title) = std::env::var("VICTORY_WINDOW_TITLE")
                && GetWindowThreadProcessId(hwnd, None) == GetCurrentThreadId()
            {
                let text: Vec<u16> = title.encode_utf16().chain([0]).collect();
                if let Err(error) = SetWindowTextW(hwnd, PCWSTR(text.as_ptr())) {
                    tracing::warn!(%error, "could not set Metal window title");
                }
            }

            let secondary = secondary_monitor_rect();
            let work = secondary.or_else(|| {
                monitor_info(MonitorFromWindow(hwnd, MONITOR_DEFAULTTOPRIMARY))
                    .map(|info| info.rcWork)
            });
            let mut outer = RECT {
                right: client_w.min(i32::MAX as u32) as i32,
                bottom: client_h.min(i32::MAX as u32) as i32,
                ..Default::default()
            };
            let style = WINDOW_STYLE(GetWindowLongW(hwnd, GWL_STYLE) as u32);
            let ex_style = WINDOW_EX_STYLE(GetWindowLongW(hwnd, GWL_EXSTYLE) as u32);
            let _ = AdjustWindowRectEx(&mut outer, style, !GetMenu(hwnd).is_invalid(), ex_style);
            let slot = std::env::var("VICTORY_WINDOW_SLOT")
                .ok()
                .and_then(|value| value.trim().parse::<usize>().ok());
            let flags = SWP_NOZORDER | SWP_NOACTIVATE | SWP_ASYNCWINDOWPOS | SWP_SHOWWINDOW;
            let result = if let Some(rect) = work {
                let (mut outer_w, mut outer_h) =
                    (outer.right.saturating_sub(outer.left), outer.bottom.saturating_sub(outer.top));
                if slot.is_none() {
                    let client = (client_w.min(i32::MAX as u32) as i32, client_h.min(i32::MAX as u32) as i32);
                    (outer_w, outer_h) = fit_outer(
                        (rect.right.saturating_sub(rect.left), rect.bottom.saturating_sub(rect.top)),
                        client,
                        (outer_w - client.0, outer_h - client.1),
                    );
                }
                let (left, top, right, bottom) = compute_slot_rect(
                    (rect.left, rect.top, rect.right, rect.bottom),
                    outer_w,
                    outer_h,
                    slot,
                );
                let result = SetWindowPos(hwnd, None, left, top, right - left, bottom - top, flags);
                if result.is_ok() {
                    tracing::info!(hwnd = format_args!("{:#x}", hwnd.0 as usize),
                        visible = IsWindowVisible(hwnd).as_bool(),
                        ?slot, secondary = secondary.is_some(), x = left, y = top,
                        outer_width = right - left, outer_height = bottom - top,
                        client_w, client_h, "Metal window placement requested");
                }
                result
            } else {
                use windows::Win32::UI::WindowsAndMessaging::{SWP_NOMOVE, SWP_NOSIZE};
                SetWindowPos(hwnd, None, 0, 0, 0, 0, flags | SWP_NOMOVE | SWP_NOSIZE)
            };
            if let Err(error) = result {
                tracing::warn!(%error, "could not place Metal window");
            }
        }
    }

    #[cfg(test)]
    #[test]
    fn startup_erase_is_black_until_the_presenter_takes_over() {
        use windows::Win32::Graphics::Gdi::{CreateCompatibleDC, DeleteDC, GetPixel, WHITENESS};
        use windows::Win32::UI::WindowsAndMessaging::{
            CreateWindowExW, DefWindowProcW, DestroyWindow, GWLP_WNDPROC, SendMessageW,
            SetWindowLongPtrW,
        };

        extern "system" fn erase_white(hwnd: HWND, message: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
            // SAFETY: the window procedure receives a live window and WM_ERASEBKGND supplies a DC.
            unsafe {
                if message == WM_ERASEBKGND {
                    LRESULT(PatBlt(HDC(wparam.0 as *mut _), 0, 0, 1, 1, WHITENESS).0 as isize)
                } else {
                    DefWindowProcW(hwnd, message, wparam, lparam)
                }
            }
        }

        // SAFETY: the window and the one-pixel memory DC belong to this thread.
        unsafe {
            let hwnd = CreateWindowExW(
                WINDOW_EX_STYLE(0), w!("STATIC"), w!(""), WINDOW_STYLE(0),
                0, 0, 32, 32, None, None, None, None,
            ).unwrap();
            let original = SetWindowLongPtrW(hwnd, GWLP_WNDPROC, erase_white as *const () as isize);
            let dc = CreateCompatibleDC(None);
            assert!(!dc.is_invalid());
            let erase = || {
                SendMessageW(hwnd, WM_ERASEBKGND, Some(WPARAM(dc.0 as usize)), None);
                GetPixel(dc, 0, 0).0
            };
            assert_eq!(erase(), 0xffffff);
            install_startup_background(hwnd);
            assert_eq!(erase(), 0);
            assert_eq!(erase(), 0);
            finish_startup_background(hwnd);
            assert_eq!(erase(), 0xffffff);
            SetWindowLongPtrW(hwnd, GWLP_WNDPROC, original);
            let _ = DeleteDC(dc);
            DestroyWindow(hwnd).unwrap();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_and_clamps_drawable_sizes() {
        for (input, expected) in [
            ("640x360", Some((640, 360))),
            (" 480 X 270 ", Some((480, 270))),
            ("1x0", Some((320, 180))),
            ("99999x99999", Some((8192, 8192))),
            ("no", None),
            ("640x", None),
            ("640x360x2", None),
            ("-2x720", None),
        ] {
            assert_eq!(parse_size(input), expected, "{input}");
        }
    }

    #[test]
    fn fitted_window_keeps_the_client_aspect_ratio() {
        // fits: client plus chrome, unchanged
        assert_eq!(fit_outer((2560, 1415), (1920, 1080), (8, 34)), (1928, 1114));
        // a 1512x944 work area: the client shrinks to 16:9, not 1504x910
        let (w, h) = fit_outer((1512, 944), (1920, 1080), (8, 34));
        assert_eq!((w - 8, h - 34), (1504, 846));
        // limited by height
        let (w, h) = fit_outer((3000, 600), (1920, 1080), (8, 34));
        assert_eq!((w - 8, h - 34), (1006, 566));
        // degenerate sizes are left as asked
        assert_eq!(fit_outer((10, 10), (1920, 1080), (8, 34)), (1928, 1114));
        assert_eq!(fit_outer((1512, 944), (0, 1080), (8, 34)), (8, 1114));
    }

    #[test]
    fn places_four_primary_slots_in_two_columns() {
        let mon = (-1600, 40, 0, 940);
        let rect = |slot| compute_slot_rect(mon, 640, 360, Some(slot));
        assert_eq!(rect(0), (-1588, 52, -948, 412));
        assert_eq!(rect(1), (-936, 52, -296, 412));
        assert_eq!(rect(2), (-1588, 424, -948, 784));
        assert_eq!(rect(3), (-936, 424, -296, 784));
        assert_grid(mon, 640, 360);
    }

    #[test]
    fn places_six_primary_slots_in_three_columns() {
        let mon = (12, -1120, 2060, 0);
        let rect = |slot| compute_slot_rect(mon, 640, 360, Some(slot));
        assert_eq!(rect(0), (24, -1108, 664, -748));
        assert_eq!(rect(2), (1328, -1108, 1968, -748));
        assert_eq!(rect(3), (24, -736, 664, -376));
        assert_eq!(rect(5), (1328, -736, 1968, -376));
        assert_grid(mon, 640, 360);
    }

    #[test]
    fn shrinks_oversized_windows_and_keeps_all_slots_distinct() {
        assert_grid((0, 0, 800, 480), 8192, 8192);
        assert_grid((-900, -600, -20, -90), 320, 180);
        assert_grid((0, 0, 17, 9), 640, 360);
        assert_eq!(
            compute_slot_rect((0, 0, 800, 480), 8192, 8192, None),
            (0, 0, 800, 480)
        );
        assert_eq!(
            compute_slot_rect((-800, 40, 0, 640), 320, 180, Some(8)),
            (-560, 250, -240, 430)
        );
    }

    fn assert_grid(mon: (i32, i32, i32, i32), width: i32, height: i32) {
        let mut placed = Vec::new();
        for slot in 0..=MAX_SLOT {
            let (l, t, r, b) = compute_slot_rect(mon, width, height, Some(slot));
            assert!(mon.0 <= l && l < r && r <= mon.2);
            assert!(mon.1 <= t && t < b && b <= mon.3);
            for &(other_l, other_t, other_r, other_b) in &placed {
                assert!(r <= other_l || other_r <= l || b <= other_t || other_b <= t);
            }
            placed.push((l, t, r, b));
        }
    }
}
