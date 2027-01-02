#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

#[cfg(windows)]
mod instance_mutex {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Foundation::{CloseHandle, GetLastError, ERROR_ALREADY_EXISTS, HANDLE};
    use windows_sys::Win32::System::Threading::{CreateMutexW, ReleaseMutex};

    pub const STUDIO_INSTANCE_MUTEX_NAME: &str = r"Local\NirmalStudioInstance";

    pub struct InstanceMutexGuard {
        handle: HANDLE,
        owned: bool,
    }

    impl InstanceMutexGuard {
        pub fn acquire() -> Option<Self> {
            let wide: Vec<u16> = std::ffi::OsStr::new(STUDIO_INSTANCE_MUTEX_NAME)
                .encode_wide()
                .chain(Some(0))
                .collect();
            let handle = unsafe { CreateMutexW(std::ptr::null(), 1, wide.as_ptr()) };
            if handle.is_null() {
                return None;
            }
            let already_exists = unsafe { GetLastError() } == ERROR_ALREADY_EXISTS;
            Some(Self {
                handle,
                owned: !already_exists,
            })
        }
    }

    impl Drop for InstanceMutexGuard {
        fn drop(&mut self) {
            unsafe {
                if self.owned {
                    let _ = ReleaseMutex(self.handle);
                }
                let _ = CloseHandle(self.handle);
            }
        }
    }
}

fn main() {
    #[cfg(windows)]
    let _instance_mutex = instance_mutex::InstanceMutexGuard::acquire();
    nirmal_studio_lib::run();
}
