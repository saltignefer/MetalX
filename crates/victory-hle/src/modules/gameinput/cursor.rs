use std::ptr::null_mut;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, POINT, WPARAM};
use windows_sys::Win32::UI::Shell::{
    DefSubclassProc, GetWindowSubclass, RemoveWindowSubclass, SetWindowSubclass,
};
use windows_sys::Win32::UI::WindowsAndMessaging as wm;
use windows_sys::core::w;

static OWNER: AtomicUsize = AtomicUsize::new(0);
static REFRESH: OnceLock<u32> = OnceLock::new();

pub(super) fn owns(hwnd: HWND) -> bool {
    !hwnd.is_null() && OWNER.load(Ordering::Acquire) == hwnd as usize
}

pub(super) fn capture(hwnd: HWND) {
    if OWNER.swap(hwnd as usize, Ordering::AcqRel) != hwnd as usize {
        refresh(hwnd);
    }
}

pub(super) fn release() {
    let hwnd = OWNER.swap(0, Ordering::AcqRel) as HWND;
    if !hwnd.is_null() {
        refresh(hwnd);
    }
}

fn refresh(hwnd: HWND) {
    // SAFETY: the message name is static, and the post carries no pointers.
    unsafe {
        let message =
            *REFRESH.get_or_init(|| wm::RegisterWindowMessageW(w!("Victory.RefreshMouseCursor")));
        if message != 0 {
            wm::PostMessageW(hwnd, message, 0, 0);
        }
    }
}

pub(super) fn is_refresh(message: u32) -> bool {
    message != 0 && REFRESH.get() == Some(&message)
}

pub(super) fn attach(hwnd: HWND) {
    let mut saved = 0;
    // SAFETY: WH_GETMESSAGE calls this on the window's own thread.
    unsafe {
        if GetWindowSubclass(hwnd, Some(window_proc), 0, &mut saved) == 0
            && SetWindowSubclass(hwnd, Some(window_proc), 0, 0) == 0
        {
            tracing::debug!("could not attach mouse cursor handler");
        }
    }
}

extern "system" fn window_proc(
    hwnd: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
    id: usize,
    saved: usize,
) -> LRESULT {
    let refresh = is_refresh(message);
    let destroyed = message == wm::WM_NCDESTROY;
    // SAFETY: the subclass runs on the window's thread and owns its reference data.
    unsafe {
        let lost_focus = (message == wm::WM_ACTIVATE
            && u32::from(wparam as u16) == wm::WA_INACTIVE)
            || (message == wm::WM_ACTIVATEAPP && wparam == 0)
            || (message == wm::WM_KILLFOCUS
                && wm::GetAncestor(wparam as HWND, wm::GA_ROOT) != hwnd);
        if lost_focus || destroyed {
            let _ = OWNER.compare_exchange(hwnd as usize, 0, Ordering::AcqRel, Ordering::Acquire);
        }

        if refresh || message == wm::WM_SETCURSOR || lost_focus || destroyed {
            let client = (message == wm::WM_SETCURSOR && u32::from(lparam as u16) == wm::HTCLIENT)
                || (refresh && owns(hwnd) && pointer_in_client(hwnd));
            if client
                && owns(hwnd)
                && wm::GetForegroundWindow() == hwnd
                && (saved != 0 || save_cursor(hwnd, id))
            {
                wm::SetCursor(null_mut());
                return 1;
            }
            if saved != 0 {
                SetWindowSubclass(hwnd, Some(window_proc), id, 0);
                if wm::GetCursor().is_null() {
                    wm::SetCursor(saved as wm::HCURSOR);
                }
            }
        }

        if refresh {
            return 0;
        }
        if destroyed {
            RemoveWindowSubclass(hwnd, Some(window_proc), id);
        }
        DefSubclassProc(hwnd, message, wparam, lparam)
    }
}

fn save_cursor(hwnd: HWND, id: usize) -> bool {
    // SAFETY: called on the window thread while our subclass is installed.
    unsafe {
        let mut cursor = wm::GetCursor();
        if cursor.is_null() {
            cursor = wm::LoadCursorW(null_mut(), wm::IDC_ARROW);
        }
        !cursor.is_null() && SetWindowSubclass(hwnd, Some(window_proc), id, cursor as usize) != 0
    }
}

fn pointer_in_client(hwnd: HWND) -> bool {
    let mut point = POINT::default();
    let mut info = wm::WINDOWINFO {
        cbSize: size_of::<wm::WINDOWINFO>() as u32,
        ..Default::default()
    };
    // SAFETY: the output buffers are local, and these calls query the current pointer and window.
    unsafe {
        wm::GetCursorPos(&mut point) != 0
            && wm::GetWindowInfo(hwnd, &mut info) != 0
            && (info.rcClient.left..info.rcClient.right).contains(&point.x)
            && (info.rcClient.top..info.rcClient.bottom).contains(&point.y)
            && wm::GetAncestor(wm::WindowFromPoint(point), wm::GA_ROOT) == hwnd
    }
}
