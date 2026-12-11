//! The console window of a start by double-click. amplify is a console program, so Windows
//! opens a console window for it unless it is started from a terminal. The window does not
//! need one.

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetConsoleProcessList(list: *mut u32, count: u32) -> u32;
    fn FreeConsole() -> i32;
}

#[cfg(windows)]
#[link(name = "user32")]
unsafe extern "system" {
    fn MessageBoxW(
        owner: *mut std::ffi::c_void,
        text: *const u16,
        caption: *const u16,
        kind: u32,
    ) -> i32;
}

/// Closes this process's console when no other process shares it: a start by double-click
/// or from a shortcut, not from a terminal. Returns whether it did. Text printed afterwards
/// goes nowhere, so an error needs `show_error` then.
#[cfg(windows)]
pub fn close_own() -> bool {
    let mut ids = [0u32; 4];
    // SAFETY: the buffer holds 4 ids and its length is passed.
    let attached = unsafe { GetConsoleProcessList(ids.as_mut_ptr(), ids.len() as u32) };
    // SAFETY: takes no arguments.
    attached == 1 && unsafe { FreeConsole() } != 0
}

/// Shows an error in a message box and waits until it is closed.
#[cfg(windows)]
pub fn show_error(text: &str) {
    const MB_ICONERROR: u32 = 0x10;
    let wide = |s: &str| -> Vec<u16> { s.encode_utf16().chain([0]).collect() };
    let (text, title) = (wide(text), wide("amplify"));
    // SAFETY: both strings end with a NUL and live until the call returns; a null owner
    // means no owner window. If the box cannot be shown there is no other place to report.
    unsafe {
        MessageBoxW(
            std::ptr::null_mut(),
            text.as_ptr(),
            title.as_ptr(),
            MB_ICONERROR,
        )
    };
}

/// Other systems open no console window for a program.
#[cfg(not(windows))]
pub fn close_own() -> bool {
    false
}

#[cfg(not(windows))]
pub fn show_error(text: &str) {
    eprintln!("error: {text}");
}
