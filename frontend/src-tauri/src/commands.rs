// src-tauri/src/commands.rs
use crate::backend::{BackendState, ServiceState};
use tauri::State;

#[derive(serde::Serialize)]
pub struct ServiceReport {
    #[serde(flatten)]
    state: ServiceState,
    port: u16,
}

/// Whether this app's own backend is starting, running, stopped or ended, and with which code.
#[tauri::command]
pub async fn get_service_state(state: State<'_, BackendState>) -> Result<ServiceReport, String> {
    let mut backend = state.backend.lock().unwrap();
    Ok(ServiceReport { state: backend.check_state(), port: backend.port() })
}

/// The same for the settings page, in the words it knows.
#[tauri::command]
pub async fn get_backend_status(state: State<'_, BackendState>) -> Result<String, String> {
    let status = match state.backend.lock().unwrap().check_state() {
        ServiceState::Starting => "starting",
        ServiceState::Running => "running",
        ServiceState::Stopped | ServiceState::Ended { .. } => "stopped",
    };
    Ok(status.to_string())
}

#[tauri::command]
pub async fn restart_backend(
    state: State<'_, BackendState>,
) -> Result<(), String> {
    log::info!("Restart backend command received");

    let runtime = state.runtime.clone();
    if runtime.working_dir.as_os_str().is_empty() {
        return Err("Python runtime not configured. Please start backend manually.".to_string());
    }

    let mut backend = state.backend.lock().unwrap();
    backend.restart(&runtime)?;

    log::info!("Backend restart initiated");
    Ok(())
}

#[tauri::command]
pub async fn stop_backend(state: State<'_, BackendState>) -> Result<(), String> {
    log::info!("Stop backend command received");
    
    let mut backend = state.backend.lock().unwrap();
    backend.stop();
    
    log::info!("Backend stopped");
    Ok(())
}

#[tauri::command]
pub async fn start_backend(
    state: State<'_, BackendState>,
) -> Result<(), String> {
    log::info!("Start backend command received");

    let runtime = state.runtime.clone();
    if runtime.working_dir.as_os_str().is_empty() {
        return Err("Python runtime not configured. Please start backend manually.".to_string());
    }

    let mut backend = state.backend.lock().unwrap();
    backend.start(&runtime)?;

    log::info!("Backend start initiated");
    Ok(())
}

#[tauri::command]
pub fn get_logs_dir(state: State<'_, BackendState>) -> Result<String, String> {
    // runtime.data_dir is an empty PathBuf when init_backend() couldn't
    // resolve the Python runtime (see resolve_python_runtime()'s error
    // path in backend.rs) -- joining "logs" onto that would silently
    // return the bare relative path "logs" instead of an absolute one,
    // which open_folder() would then resolve against whatever the
    // process's CWD happens to be: the wrong location, or nonexistent.
    // Surface a real error instead so the frontend can tell the user
    // rather than silently opening the wrong folder.
    if state.runtime.data_dir.as_os_str().is_empty() {
        return Err("App data directory not available (Python runtime failed to resolve at startup).".to_string());
    }
    Ok(state.runtime.data_dir.join("logs").to_string_lossy().to_string())
}

#[tauri::command]
pub fn open_folder(path: String) -> Result<(), String> {
    log::info!("Opening folder: {}", path);
    
    #[cfg(target_os = "windows")]
    {
        std::process::Command::new("explorer")
            .arg(&path)
            .spawn()
            .map_err(|e| e.to_string())?;
    }

    #[cfg(target_os = "macos")]
    {
        std::process::Command::new("open")
            .arg(&path)
            .spawn()
            .map_err(|e| e.to_string())?;
    }

    #[cfg(target_os = "linux")]
    {
        std::process::Command::new("xdg-open")
            .arg(&path)
            .spawn()
            .map_err(|e| e.to_string())?;
    }

    Ok(())
}
