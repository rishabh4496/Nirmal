//! Process-tree ownership for local runtime and installer subprocesses.
//!
//! On Windows, children start suspended, enter a kill-on-close Job Object, and
//! only then resume. This closes the race where a short-lived launcher creates
//! workers before its parent is assigned to the job.

use std::io;
use std::process::{Child, Command};

#[cfg(windows)]
pub(crate) struct JobObject(windows_sys::Win32::Foundation::HANDLE);

#[cfg(not(windows))]
pub(crate) struct JobObject;

#[cfg(windows)]
unsafe impl Send for JobObject {}

impl JobObject {
    #[cfg(windows)]
    pub(crate) fn spawn(command: &mut Command, creation_flags: u32) -> io::Result<(Child, Self)> {
        use std::os::windows::process::CommandExt;
        use windows_sys::Win32::System::Threading::CREATE_SUSPENDED;

        command.creation_flags(creation_flags | CREATE_SUSPENDED);
        let mut child = command.spawn()?;
        let job = match Self::new().and_then(|mut job| {
            job.attach(child.as_raw_handle())?;
            Ok(job)
        }) {
            Ok(job) => job,
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(error);
            }
        };

        if let Err(error) = resume_suspended_process(child.id()) {
            // If the child exited concurrently before thread enumeration finished,
            // return it so the caller observes its real exit status.
            if matches!(child.try_wait(), Ok(Some(_))) {
                return Ok((child, job));
            }
            drop(job);
            let _ = child.kill();
            let _ = child.wait();
            return Err(error);
        }
        Ok((child, job))
    }

    #[cfg(not(windows))]
    pub(crate) fn spawn(command: &mut Command, _creation_flags: u32) -> io::Result<(Child, Self)> {
        command.spawn().map(|child| (child, Self))
    }

    #[cfg(windows)]
    fn new() -> io::Result<Self> {
        use std::mem::{size_of, zeroed};
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::JobObjects::{
            CreateJobObjectW, JobObjectExtendedLimitInformation, SetInformationJobObject,
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        };

        // SAFETY: null security/name create a private unnamed job owned by this process.
        let handle = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
        if handle.is_null() {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: the structure is zeroed before setting the documented limit field.
        let mut limits: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = unsafe { zeroed() };
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        // SAFETY: a valid structure pointer and its exact byte size are supplied.
        let configured = unsafe {
            SetInformationJobObject(
                handle,
                JobObjectExtendedLimitInformation,
                (&mut limits as *mut JOBOBJECT_EXTENDED_LIMIT_INFORMATION).cast(),
                size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            )
        };
        if configured == 0 {
            // SAFETY: handle was created above and is not used after this close.
            unsafe { CloseHandle(handle) };
            return Err(io::Error::last_os_error());
        }
        Ok(Self(handle))
    }

    #[cfg(windows)]
    fn attach(&mut self, process: std::os::windows::io::RawHandle) -> io::Result<()> {
        use windows_sys::Win32::System::JobObjects::AssignProcessToJobObject;
        let process = process as windows_sys::Win32::Foundation::HANDLE;
        // SAFETY: Child owns a live process handle while this method is called.
        let assigned = unsafe { AssignProcessToJobObject(self.0, process) };
        if assigned == 0 {
            Err(io::Error::last_os_error())
        } else {
            Ok(())
        }
    }
}

#[cfg(windows)]
impl Drop for JobObject {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: this instance owns the job handle. Termination is followed by
            // exactly one close; kill-on-close is also configured as a fallback.
            unsafe {
                windows_sys::Win32::System::JobObjects::TerminateJobObject(self.0, 1);
                windows_sys::Win32::Foundation::CloseHandle(self.0);
            }
            self.0 = std::ptr::null_mut();
        }
    }
}

#[cfg(windows)]
fn resume_suspended_process(pid: u32) -> io::Result<()> {
    use std::mem::{size_of, zeroed};
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, Thread32First, Thread32Next, TH32CS_SNAPTHREAD, THREADENTRY32,
    };
    use windows_sys::Win32::System::Threading::{OpenThread, ResumeThread, THREAD_SUSPEND_RESUME};

    // SAFETY: TH32CS_SNAPTHREAD ignores the process id and snapshots system threads.
    let snapshot = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0) };
    if snapshot == INVALID_HANDLE_VALUE || snapshot.is_null() {
        return Err(io::Error::last_os_error());
    }

    // SAFETY: structure is zeroed and dwSize is set before Windows reads it.
    let mut entry: THREADENTRY32 = unsafe { zeroed() };
    entry.dwSize = size_of::<THREADENTRY32>() as u32;
    let mut resumed = 0usize;
    let mut first_error = None;
    // SAFETY: snapshot is valid and entry.dwSize is initialized.
    let mut ok = unsafe { Thread32First(snapshot, &mut entry) };
    while ok != 0 {
        if entry.th32OwnerProcessID == pid {
            // SAFETY: opening a thread belonging to the suspended process just spawned.
            let thread = unsafe { OpenThread(THREAD_SUSPEND_RESUME, 0, entry.th32ThreadID) };
            if thread.is_null() {
                first_error.get_or_insert_with(io::Error::last_os_error);
            } else {
                // SAFETY: thread is a valid handle opened with THREAD_SUSPEND_RESUME.
                let previous_suspend_count = unsafe { ResumeThread(thread) };
                // SAFETY: thread handle is owned by this scope and closed once.
                unsafe { CloseHandle(thread) };
                if previous_suspend_count == u32::MAX {
                    first_error.get_or_insert_with(io::Error::last_os_error);
                } else {
                    resumed += 1;
                }
            }
        }
        entry.dwSize = size_of::<THREADENTRY32>() as u32;
        // SAFETY: snapshot is valid and entry.dwSize is reset before each call.
        ok = unsafe { Thread32Next(snapshot, &mut entry) };
    }
    // SAFETY: snapshot handle is owned by this scope and closed once.
    unsafe { CloseHandle(snapshot) };

    evaluate_resume_outcome(resumed, first_error, false)
}

fn evaluate_resume_outcome(
    resumed: usize,
    first_error: Option<io::Error>,
    process_exited: bool,
) -> io::Result<()> {
    if resumed > 0 || process_exited {
        return Ok(());
    }
    Err(first_error.unwrap_or_else(|| {
        io::Error::other("could not find primary thread of suspended subprocess")
    }))
}

#[cfg(windows)]
use std::os::windows::io::AsRawHandle;

#[cfg(test)]
mod tests {
    use super::JobObject;
    use std::process::{Command, Stdio};
    use std::thread;
    use std::time::{Duration, Instant};

    #[test]
    fn resume_outcome_tolerates_concurrent_thread_or_process_exit() {
        assert!(super::evaluate_resume_outcome(1, None, false).is_ok());
        assert!(super::evaluate_resume_outcome(
            1,
            Some(std::io::Error::from_raw_os_error(87)),
            false
        )
        .is_ok());
        assert!(super::evaluate_resume_outcome(
            0,
            Some(std::io::Error::from_raw_os_error(87)),
            true
        )
        .is_ok());
        assert!(super::evaluate_resume_outcome(
            0,
            Some(std::io::Error::from_raw_os_error(5)),
            false
        )
        .is_err());
        assert!(super::evaluate_resume_outcome(0, None, false).is_err());
    }

    #[cfg(windows)]
    #[test]
    fn dropping_job_terminates_a_real_child_process_tree() {
        let root = std::env::temp_dir().join(format!(
            "nirmal-job-object-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&root).expect("create job test directory");
        let pid_path = root.join("grandchild.pid");
        let executable = std::env::current_exe().expect("test executable path");
        let mut command = Command::new(executable);
        command
            .args([
                "--exact",
                "job_object::tests::job_tree_spawner_child",
                "--nocapture",
            ])
            .env("NIRMAL_JOB_TREE_CHILD", "1")
            .env("NIRMAL_JOB_TREE_PID_FILE", &pid_path)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());

        let (mut child, job) = JobObject::spawn(&mut command, 0).expect("spawn child in job");
        let started = Instant::now();
        let grandchild_pid = loop {
            if let Ok(value) = std::fs::read_to_string(&pid_path) {
                if let Ok(pid) = value.trim().parse::<u32>() {
                    break pid;
                }
            }
            assert!(
                started.elapsed() < Duration::from_secs(10),
                "grandchild did not start"
            );
            thread::sleep(Duration::from_millis(25));
        };

        drop(job);
        let child_stopped = wait_for_child_exit(&mut child, Duration::from_secs(5));
        let grandchild_stopped = wait_for_pid_exit(grandchild_pid, Duration::from_secs(5));
        let _ = std::fs::remove_dir_all(root);
        assert!(child_stopped, "direct child survived job close");
        assert!(grandchild_stopped, "grandchild survived job close");
    }

    #[cfg(windows)]
    #[test]
    fn job_tree_spawner_child() {
        if std::env::var_os("NIRMAL_JOB_TREE_CHILD").is_none() {
            return;
        }
        let marker = std::env::var_os("NIRMAL_JOB_TREE_PID_FILE").expect("PID marker path");
        let executable = std::env::current_exe().expect("test executable path");
        let mut grandchild = Command::new(executable)
            .args([
                "--exact",
                "job_object::tests::job_tree_grandchild_keeper",
                "--nocapture",
            ])
            .env("NIRMAL_JOB_TREE_KEEPER", "1")
            .env("NIRMAL_JOB_TREE_PID_FILE", marker)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn grandchild");
        let _ = grandchild.wait();
    }

    #[cfg(windows)]
    #[test]
    fn job_tree_grandchild_keeper() {
        if std::env::var_os("NIRMAL_JOB_TREE_KEEPER").is_none() {
            return;
        }
        let marker = std::env::var_os("NIRMAL_JOB_TREE_PID_FILE").expect("PID marker path");
        std::fs::write(marker, std::process::id().to_string()).expect("write grandchild PID");
        thread::sleep(Duration::from_secs(30));
    }

    #[cfg(windows)]
    fn wait_for_child_exit(child: &mut std::process::Child, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        loop {
            match child.try_wait() {
                Ok(Some(_)) => return true,
                Ok(None) if Instant::now() < deadline => thread::sleep(Duration::from_millis(25)),
                _ => return false,
            }
        }
    }

    #[cfg(windows)]
    fn wait_for_pid_exit(pid: u32, timeout: Duration) -> bool {
        use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
        use windows_sys::Win32::System::Threading::{
            OpenProcess, WaitForSingleObject, PROCESS_QUERY_LIMITED_INFORMATION,
            PROCESS_SYNCHRONIZE,
        };

        // SAFETY: query only the process id written by the child test process.
        let handle = unsafe {
            OpenProcess(
                PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_SYNCHRONIZE,
                0,
                pid,
            )
        };
        if handle.is_null() {
            return true;
        }
        let wait_ms = timeout.as_millis().min(u32::MAX as u128) as u32;
        // SAFETY: handle is a valid process handle owned by this function.
        let stopped = unsafe { WaitForSingleObject(handle, wait_ms) == WAIT_OBJECT_0 };
        // SAFETY: handle is closed exactly once after waiting.
        unsafe { CloseHandle(handle) };
        stopped
    }

    #[cfg(not(windows))]
    #[test]
    fn non_windows_job_spawn_is_a_safe_noop_fallback() {
        let mut command = Command::new("sh");
        command.args(["-c", "exit 0"]);
        let (mut child, job) = JobObject::spawn(&mut command, 0).expect("spawn fallback child");
        assert!(child.wait().expect("wait fallback child").success());
        drop(job);
    }
}
