use std::{
    collections::HashMap,
    io::Cursor,
    sync::{
        atomic::{AtomicBool, Ordering},
        Mutex,
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use base64::{engine::general_purpose::STANDARD as BASE64, Engine};
use image::{DynamicImage, ImageOutputFormat};
use screenshots::Screen;
use serde::{Deserialize, Serialize};
use tauri::{
    ipc::Channel, AppHandle, Emitter, LogicalSize, Manager, PhysicalPosition, PhysicalSize, State,
    WebviewUrl, WebviewWindow, WebviewWindowBuilder, Window, WindowEvent,
};
use tauri_plugin_global_shortcut::{GlobalShortcutExt, ShortcutState};
use uuid::Uuid;

const BACKEND_BASE_URL: &str = "http://127.0.0.1:8771";
const DEFAULT_CAPTURE_SHORTCUT: &str = "Ctrl+Shift+Period";

struct DesktopState {
    captures: Mutex<HashMap<String, StoredCapture>>,
    active_capture: Mutex<Option<String>>,
    paused: AtomicBool,
    shortcut: Mutex<String>,
    session_token: Mutex<Option<String>>,
}

impl Default for DesktopState {
    fn default() -> Self {
        Self {
            captures: Mutex::new(HashMap::new()),
            active_capture: Mutex::new(None),
            paused: AtomicBool::new(false),
            shortcut: Mutex::new(DEFAULT_CAPTURE_SHORTCUT.to_string()),
            session_token: Mutex::new(None),
        }
    }
}

#[derive(Clone)]
struct StoredCapture {
    png: Vec<u8>,
    screen: CaptureBounds,
    monitor_id: u32,
    active_app: Option<String>,
    window_title: Option<String>,
    source_window: Option<isize>,
    result: Option<CaptureResult>,
    captured_at_ms: u64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct CaptureBounds {
    x: i32,
    y: i32,
    width: u32,
    height: u32,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct CaptureContext {
    active_app: Option<String>,
    window_title: Option<String>,
    selection_mode: String,
    bounds: CaptureBounds,
    #[serde(default)]
    monitor_id: Option<u32>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct AnalyzePayload {
    request_id: String,
    conversation_id: Option<String>,
    query: Option<String>,
    context: CaptureContext,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    expert_selection: Option<serde_json::Value>,
    #[serde(default)]
    attachment_ids: Vec<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct ChatPayload {
    request_id: String,
    conversation_id: String,
    query: String,
    context: CaptureContext,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    expert_selection: Option<serde_json::Value>,
    #[serde(default)]
    attachment_ids: Vec<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct CaptureFrame {
    capture_id: String,
    image_data_url: String,
    screen: CaptureBounds,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct CaptureResult {
    capture_id: String,
    image_data_url: String,
    payload: AnalyzePayload,
    captured_at_ms: u64,
}

#[derive(Debug, Deserialize, Serialize)]
struct MirSummary {
    primary_modality: String,
    confidence: f64,
}

#[derive(Debug, Deserialize, Serialize)]
struct RouteDetails {
    intent: String,
    expert: String,
    provider: Option<String>,
    reason_code: String,
    sub_expert: Option<String>,
    leaf_route: Option<String>,
    routing_confidence: Option<f64>,
    router_source: Option<String>,
    fallback_used: Option<bool>,
    execution_mode: Option<String>,
    send_pixels: Option<bool>,
    requested_tool: Option<String>,
}

#[derive(Debug, Deserialize, Serialize)]
struct TraceEvent {
    stage: String,
    status: String,
    message: Option<String>,
    confidence: Option<f64>,
    duration_ms: Option<u64>,
}

#[derive(Debug, Deserialize, Serialize)]
struct AnalyzeMetrics {
    latency_ms: u64,
    perception_ms: u64,
    routing_ms: u64,
    provider_ms: u64,
    cloud_image_uploaded: bool,
    api_calls: u64,
}

#[derive(Debug, Deserialize, Serialize)]
struct AnalyzeResponse {
    request_id: String,
    conversation_id: Option<String>,
    message_id: Option<String>,
    answer: Option<String>,
    suggested_actions: Vec<String>,
    mir_summary: MirSummary,
    route: RouteDetails,
    trace: Vec<TraceEvent>,
    metrics: AnalyzeMetrics,
    #[serde(default)]
    region_summaries: Vec<serde_json::Value>,
    #[serde(default)]
    sources: Vec<serde_json::Value>,
}

#[derive(Debug, Serialize)]
struct BackendHealth {
    connected: bool,
    status: Option<u16>,
    message: String,
    provider: Option<String>,
}

#[derive(Debug, Serialize)]
struct CommandError {
    kind: &'static str,
    message: String,
    status: Option<u16>,
}

impl CommandError {
    fn new(kind: &'static str, message: impl Into<String>, status: Option<u16>) -> Self {
        Self {
            kind,
            message: message.into(),
            status,
        }
    }
}

impl DesktopState {
    fn store_capture(&self, capture_id: String, capture: StoredCapture) -> Result<(), String> {
        let mut captures = self
            .captures
            .lock()
            .map_err(|_| "Capture store is unavailable.".to_string())?;
        captures.clear();
        captures.insert(capture_id.clone(), capture);
        *self
            .active_capture
            .lock()
            .map_err(|_| "Capture state is unavailable.".to_string())? = Some(capture_id);
        Ok(())
    }

    fn active_capture_id(&self) -> Result<Option<String>, String> {
        self.active_capture
            .lock()
            .map(|capture_id| capture_id.clone())
            .map_err(|_| "Capture state is unavailable.".to_string())
    }
}

fn png_data_url(bytes: &[u8]) -> String {
    format!("data:image/png;base64,{}", BASE64.encode(bytes))
}

fn unix_time_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

fn encode_png(image: DynamicImage) -> Result<Vec<u8>, String> {
    let mut output = Cursor::new(Vec::new());
    image
        .write_to(&mut output, ImageOutputFormat::Png)
        .map_err(|error| format!("Could not encode screenshot: {error}"))?;
    Ok(output.into_inner())
}

#[derive(Clone, Debug, Serialize)]
struct DisplayInfo {
    id: u32,
    bounds: CaptureBounds,
    primary: bool,
    scale_factor: f32,
}

#[tauri::command]
fn list_displays() -> Result<Vec<DisplayInfo>, String> {
    Ok(Screen::all().map_err(|error| error.to_string())?.into_iter().map(|screen| {
        let info = screen.display_info;
        DisplayInfo { id: info.id, bounds: CaptureBounds { x: info.x, y: info.y,
            width: info.width, height: info.height }, primary: info.is_primary,
            scale_factor: info.scale_factor }
    }).collect())
}

fn choose_display(displays: &[DisplayInfo], selected: Option<u32>) -> Result<u32, String> {
    displays.iter().find(|display| match selected {
        Some(id) => display.id == id,
        None => display.primary,
    }).map(|display| display.id).ok_or_else(|| "Selected display unavailable".to_string())
}

fn capture_screen(selected: Option<u32>) -> Result<(Vec<u8>, CaptureBounds, u32), String> {
    let id = choose_display(&list_displays()?, selected)?;
    let screen = Screen::all().map_err(|error| error.to_string())?.into_iter()
        .find(|screen| screen.display_info.id == id)
        .ok_or_else(|| "Selected display was disconnected".to_string())?;
    let info = screen.display_info;
    let image = screen.capture().map_err(|error| format!("Could not capture display: {error}"))?;
    let bounds = CaptureBounds { x: info.x, y: info.y, width: image.width(), height: image.height() };
    Ok((encode_png(DynamicImage::ImageRgba8(image))?, bounds, id))
}

#[cfg(windows)]
fn active_window_context() -> (Option<String>, Option<String>, Option<isize>) {
    use std::{ffi::OsString, os::windows::ffi::OsStringExt, path::PathBuf};
    use windows::{
        core::PWSTR,
        Win32::{
            Foundation::CloseHandle,
            System::Threading::{
                OpenProcess, QueryFullProcessImageNameW, PROCESS_NAME_FORMAT,
                PROCESS_QUERY_LIMITED_INFORMATION,
            },
            UI::WindowsAndMessaging::{
                GetForegroundWindow, GetWindowTextLengthW, GetWindowTextW, GetWindowThreadProcessId,
            },
        },
    };

    unsafe {
        let window = GetForegroundWindow();
        if window.0.is_null() {
            return (None, None, None);
        }

        let title_length = GetWindowTextLengthW(window);
        let mut title_buffer = vec![0_u16; title_length.max(0) as usize + 1];
        let copied = GetWindowTextW(window, &mut title_buffer);
        let title =
            (copied > 0).then(|| String::from_utf16_lossy(&title_buffer[..copied as usize]));

        let mut process_id = 0_u32;
        GetWindowThreadProcessId(window, Some(&mut process_id));
        let app = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, process_id)
            .ok()
            .and_then(|process| {
                let mut path_buffer = vec![0_u16; 32_768];
                let mut size = path_buffer.len() as u32;
                let result = QueryFullProcessImageNameW(
                    process,
                    PROCESS_NAME_FORMAT(0),
                    PWSTR(path_buffer.as_mut_ptr()),
                    &mut size,
                );
                let _ = CloseHandle(process);
                result.ok().and_then(|_| {
                    PathBuf::from(OsString::from_wide(&path_buffer[..size as usize]))
                        .file_stem()
                        .map(|name| name.to_string_lossy().into_owned())
                })
            });

        (app, title, Some(window.0 as isize))
    }
}

#[cfg(not(windows))]
fn active_window_context() -> (Option<String>, Option<String>, Option<isize>) {
    (None, None, None)
}

fn open_capture_window(
    app: &AppHandle,
    capture_id: &str,
    screen: &CaptureBounds,
) -> Result<(), String> {
    let _ = capture_id;
    let overlay = app
        .get_webview_window("capture")
        .ok_or_else(|| "The capture window is unavailable.".to_string())?;
    overlay.set_fullscreen(false).map_err(|error| error.to_string())?;
    overlay.set_position(PhysicalPosition::new(screen.x, screen.y)).map_err(|error| error.to_string())?;
    overlay.set_size(PhysicalSize::new(screen.width, screen.height)).map_err(|error| error.to_string())?;
    overlay.show().map_err(|error| error.to_string())?;
    overlay.set_focus().map_err(|error| error.to_string())?;
    Ok(())
}

fn configure_chat_window(chat: &WebviewWindow) {
    let window = chat.clone();
    chat.on_window_event(move |event| {
        if let WindowEvent::CloseRequested { api, .. } = event {
            api.prevent_close();
            let _ = window.hide();
        }
    });
}

#[cfg(windows)]
fn tile_source_window(
    source_window: Option<isize>,
    x: i32,
    y: i32,
    width: u32,
    height: u32,
) -> Result<(), String> {
    use windows::Win32::{
        Foundation::HWND,
        UI::WindowsAndMessaging::{
            IsWindow, SetWindowPos, ShowWindow, SWP_NOACTIVATE, SWP_NOZORDER, SW_RESTORE,
        },
    };

    let Some(raw_window) = source_window else {
        return Ok(());
    };
    let window = HWND(raw_window as *mut core::ffi::c_void);
    unsafe {
        if !IsWindow(window).as_bool() {
            return Ok(());
        }
        let _ = ShowWindow(window, SW_RESTORE);
        if let Err(error) = SetWindowPos(
            window,
            HWND::default(),
            x,
            y,
            width as i32,
            height as i32,
            SWP_NOACTIVATE | SWP_NOZORDER,
        ) {
            eprintln!("SOURCE_WINDOW_TILE_FAILED error={error}");
        }
    }
    Ok(())
}

#[cfg(not(windows))]
fn tile_source_window(
    _source_window: Option<isize>,
    _x: i32,
    _y: i32,
    _width: u32,
    _height: u32,
) -> Result<(), String> {
    Ok(())
}

fn position_chat_as_side_panel(
    chat: &WebviewWindow,
    source_window: Option<isize>,
) -> Result<(), String> {
    let Some(monitor) = chat.primary_monitor().map_err(|error| error.to_string())? else {
        return Ok(());
    };
    let work_area = monitor.work_area();
    let gap = 8_u32;
    let minimum_panel = (420.0 * monitor.scale_factor()).round() as u32;
    let maximum_panel = (560.0 * monitor.scale_factor()).round() as u32;
    let proportional_panel = work_area.size.width.saturating_mul(38) / 100;
    let panel_width = proportional_panel
        .max(minimum_panel)
        .min(maximum_panel)
        .min(work_area.size.width);
    let source_width = work_area
        .size
        .width
        .saturating_sub(panel_width.saturating_add(gap));
    let panel_x = work_area.position.x + work_area.size.width as i32 - panel_width as i32;
    chat.set_size(PhysicalSize::new(panel_width, work_area.size.height))
        .map_err(|error| error.to_string())?;
    chat.set_position(PhysicalPosition::new(panel_x, work_area.position.y))
        .map_err(|error| error.to_string())?;
    if source_width >= 400 {
        tile_source_window(
            source_window,
            work_area.position.x,
            work_area.position.y,
            source_width,
            work_area.size.height,
        )?;
    }
    Ok(())
}

fn open_chat_window(
    app: &AppHandle,
    capture_id: &str,
    source_window: Option<isize>,
) -> Result<(), String> {
    let chat = if let Some(existing) = app.get_webview_window("chat") {
        eprintln!("CHAT_WINDOW_REUSED capture_id={capture_id}");
        existing
    } else {
        let created =
            WebviewWindowBuilder::new(app, "chat", WebviewUrl::App("index.html?view=chat".into()))
                .title("Visual Search")
                .inner_size(440.0, 650.0)
                .min_inner_size(360.0, 500.0)
                .resizable(true)
                .visible(false)
                .build()
                .map_err(|error| format!("Could not create the chat window: {error}"))?;
        configure_chat_window(&created);
        eprintln!("CHAT_WINDOW_CREATED capture_id={capture_id}");
        created
    };
    let _ = chat.unminimize();
    chat.show().map_err(|error| error.to_string())?;
    eprintln!("CHAT_WINDOW_SHOWN capture_id={capture_id}");
    if let Err(error) = position_chat_as_side_panel(&chat, source_window) {
        eprintln!("CHAT_LAYOUT_FAILED capture_id={capture_id} error={error}");
    }
    chat.set_focus().map_err(|error| error.to_string())?;
    Ok(())
}

fn start_capture(app: &AppHandle, monitor_id: Option<u32>) -> Result<CaptureFrame, String> {
    if app.state::<DesktopState>().paused.load(Ordering::Relaxed) {
        return Err("Assistant is paused.".to_string());
    }
    eprintln!("CAPTURE_STARTED");
    if let Some(widget) = app.get_webview_window("widget") {
        widget.hide().map_err(|error| error.to_string())?;
    }
    std::thread::sleep(Duration::from_millis(120));
    let (active_app, window_title, source_window) = active_window_context();
    let (png, screen, monitor_id) = capture_screen(monitor_id)?;
    let capture_id = Uuid::new_v4().to_string();
    let frame = CaptureFrame {
        capture_id: capture_id.clone(),
        image_data_url: png_data_url(&png),
        screen: screen.clone(),
    };
    app.state::<DesktopState>().store_capture(
        capture_id.clone(),
        StoredCapture {
            png,
            screen: screen.clone(),
            monitor_id,
            active_app,
            window_title,
            source_window,
            result: None,
            captured_at_ms: unix_time_ms(),
        },
    )?;
    eprintln!("CAPTURE_STORED capture_id={capture_id}");
    open_capture_window(app, &capture_id, &screen)?;
    Ok(frame)
}

#[tauri::command]
fn begin_rectangle_capture(app: AppHandle, monitor_id: Option<u32>) -> Result<CaptureFrame, String> {
    start_capture(&app, monitor_id)
}

fn complete_capture(
    app: &AppHandle,
    capture_id: &str,
    png: Vec<u8>,
    mode: &str,
    bounds: CaptureBounds,
) -> Result<CaptureResult, String> {
    let state = app.state::<DesktopState>();
    let mut captures = state
        .captures
        .lock()
        .map_err(|_| "Capture store is unavailable.".to_string())?;
    let stored = captures
        .get_mut(capture_id)
        .ok_or_else(|| "Capture session was not found.".to_string())?;
    let result = CaptureResult {
        capture_id: capture_id.to_string(),
        image_data_url: png_data_url(&png),
        payload: AnalyzePayload {
            request_id: Uuid::new_v4().to_string(),
            conversation_id: None,
            query: None,
            context: CaptureContext {
                active_app: stored.active_app.clone(),
                window_title: stored.window_title.clone(),
                selection_mode: mode.to_string(),
                bounds,
                monitor_id: Some(stored.monitor_id),
            },
            expert_selection: None,
            attachment_ids: vec![],
        },
        captured_at_ms: stored.captured_at_ms,
    };
    let source_window = stored.source_window;
    stored.png = png;
    stored.result = Some(result.clone());
    drop(captures);
    eprintln!("CAPTURE_COMPLETED capture_id={capture_id} mode={mode}");
    eprintln!("CAPTURE_STORED capture_id={capture_id} completed=true");
    app.emit("capture-stored", capture_id)
        .map_err(|error| format!("Could not notify the chat window: {error}"))?;

    if let Some(overlay) = app.get_webview_window("capture") {
        let _ = overlay.set_fullscreen(false);
        let _ = overlay.hide();
    }
    if let Some(widget) = app.get_webview_window("widget") {
        let _ = widget.show();
    }
    open_chat_window(app, capture_id, source_window)?;
    Ok(result)
}

fn global_bounds(screen: &CaptureBounds, local: &CaptureBounds) -> CaptureBounds {
    CaptureBounds { x: screen.x.saturating_add(local.x), y: screen.y.saturating_add(local.y),
        width: local.width, height: local.height }
}

#[tauri::command]
fn finalize_rectangle_capture(
    app: AppHandle,
    capture_id: String,
    bounds: CaptureBounds,
) -> Result<CaptureResult, String> {
    let state = app.state::<DesktopState>();
    let captures = state
        .captures
        .lock()
        .map_err(|_| "Capture store is unavailable.".to_string())?;
    let stored = captures
        .get(&capture_id)
        .ok_or_else(|| "Capture session was not found.".to_string())?;
    if bounds.width == 0
        || bounds.height == 0
        || bounds.x < 0
        || bounds.y < 0
        || (bounds.x as u32).saturating_add(bounds.width) > stored.screen.width
        || (bounds.y as u32).saturating_add(bounds.height) > stored.screen.height
    {
        return Err("The selected rectangle is outside the captured display.".to_string());
    }
    let image = image::load_from_memory(&stored.png)
        .map_err(|error| format!("Could not read screenshot: {error}"))?;
    let cropped = image.crop_imm(
        bounds.x as u32,
        bounds.y as u32,
        bounds.width,
        bounds.height,
    );
    let png = encode_png(cropped)?;
    let physical = global_bounds(&stored.screen, &bounds);
    drop(captures);
    complete_capture(&app, &capture_id, png, "rectangle", physical)
}

#[tauri::command]
fn finalize_fullscreen_capture(
    app: AppHandle,
    capture_id: String,
) -> Result<CaptureResult, String> {
    let state = app.state::<DesktopState>();
    let captures = state
        .captures
        .lock()
        .map_err(|_| "Capture store is unavailable.".to_string())?;
    let stored = captures
        .get(&capture_id)
        .ok_or_else(|| "Capture session was not found.".to_string())?;
    let png = stored.png.clone();
    let bounds = stored.screen.clone();
    drop(captures);
    complete_capture(&app, &capture_id, png, "fullscreen", bounds)
}

#[tauri::command]
fn get_capture(state: State<DesktopState>, capture_id: String) -> Result<CaptureResult, String> {
    let captures = state
        .captures
        .lock()
        .map_err(|_| "Capture store is unavailable.".to_string())?;
    let stored = captures
        .get(&capture_id)
        .ok_or_else(|| "Capture session was not found.".to_string())?;
    if let Some(result) = &stored.result {
        return Ok(result.clone());
    }
    Ok(CaptureResult {
        capture_id,
        image_data_url: png_data_url(&stored.png),
        payload: AnalyzePayload {
            request_id: Uuid::new_v4().to_string(),
            conversation_id: None,
            query: None,
            context: CaptureContext {
                active_app: stored.active_app.clone(),
                window_title: stored.window_title.clone(),
                selection_mode: "rectangle".to_string(),
                bounds: stored.screen.clone(),
                monitor_id: Some(stored.monitor_id),
            },
            expert_selection: None,
            attachment_ids: vec![],
        },
        captured_at_ms: stored.captured_at_ms,
    })
}

#[tauri::command]
fn get_active_capture_id(state: State<DesktopState>) -> Result<Option<String>, String> {
    state.active_capture_id()
}

#[tauri::command]
fn mark_chat_ready() {
    eprintln!("CHAT_WINDOW_READY");
}

#[tauri::command]
fn mark_capture_delivered(capture_id: String) {
    eprintln!("CAPTURE_DELIVERED capture_id={capture_id}");
}

#[tauri::command]
fn cancel_capture(app: AppHandle, window: Window) -> Result<(), String> {
    if let Some(overlay) = app.get_webview_window("capture") {
        let _ = overlay.set_fullscreen(false);
        overlay.hide().map_err(|error| error.to_string())?;
    } else {
        window.hide().map_err(|error| error.to_string())?;
    }
    *app.state::<DesktopState>()
        .active_capture
        .lock()
        .map_err(|_| "Capture state is unavailable.".to_string())? = None;
    if let Some(widget) = app.get_webview_window("widget") {
        widget.show().map_err(|error| error.to_string())?;
    }
    Ok(())
}

fn with_session(builder: reqwest::RequestBuilder, state: &DesktopState) -> reqwest::RequestBuilder {
    let token = state.session_token.lock().ok().and_then(|token| token.clone());
    match token { Some(value) => builder.bearer_auth(value), None => builder }
}

#[tauri::command]
fn open_text_chat(app: AppHandle) -> Result<(), String> {
    *app.state::<DesktopState>().active_capture.lock().map_err(|_| "Capture state unavailable")? = None;
    open_chat_window(&app, "text-chat", None)?;
    app.emit("text-chat-opened", ()).map_err(|error| error.to_string())
}

fn platform_path_allowed(method: &str, path: &str) -> bool {
    if matches!((method, path),
        ("POST", "/api/auth/login" | "/api/auth/register" | "/api/auth/logout" | "/api/platform/memories") |
        ("GET", "/api/auth/session" | "/api/capabilities" | "/api/platform/settings" |
            "/api/platform/files" | "/api/platform/memories" | "/api/platform/analytics") |
        ("PUT", "/api/platform/settings")) { return true; }
    let parts: Vec<_> = path.split('/').collect();
    if parts.len() < 5 || parts[0] != "" || parts[1] != "api" || parts[2] != "platform"
        || Uuid::parse_str(parts[4]).is_err() { return false; }
    matches!((method, parts[3], parts.len()),
        ("GET" | "DELETE", "files", 5) | ("DELETE", "memories", 5))
        || (method == "POST" && parts[3] == "files" && parts.len() == 6 && parts[5] == "reindex")
}

async fn platform_response(response: reqwest::Response) -> Result<serde_json::Value, CommandError> {
    let status = response.status();
    let body = response.text().await.map_err(|e| CommandError::new("network", e.to_string(), None))?;
    if !status.is_success() {
        return Err(CommandError::new("request", response_detail(&body), Some(status.as_u16())));
    }
    serde_json::from_str(&body).map_err(|e| CommandError::new("invalid_response", e.to_string(), None))
}

#[tauri::command]
async fn platform_request(state: State<'_, DesktopState>, method: String, path: String,
    body: Option<serde_json::Value>) -> Result<serde_json::Value, CommandError> {
    if !platform_path_allowed(&method, &path) {
        return Err(CommandError::new("request", "Unsupported platform operation", None));
    }
    let client = reqwest::Client::builder().timeout(Duration::from_secs(30)).build()
        .map_err(|e| CommandError::new("network", e.to_string(), None))?;
    let mut request = with_session(client.request(method.parse::<reqwest::Method>()
        .map_err(|e| CommandError::new("request", e.to_string(), None))?,
        format!("{BACKEND_BASE_URL}{path}")), &state);
    if let Some(value) = body { request = request.json(&value); }
    let response = request.send().await.map_err(|e| CommandError::new("network", e.to_string(), None))?;
    let result = platform_response(response).await;
    if path == "/api/auth/logout" {
        *state.session_token.lock().map_err(|_| CommandError::new("request", "Session unavailable", None))? = None;
        if let Ok(mut captures) = state.captures.lock() { captures.clear(); }
        if let Ok(mut active) = state.active_capture.lock() { *active = None; }
        return Ok(serde_json::json!({"authenticated": false}));
    }
    let mut value = result?;
    if path == "/api/auth/login" || path == "/api/auth/register" {
        let token = value.get("token").and_then(|v| v.as_str()).ok_or_else(||
            CommandError::new("invalid_response", "Backend omitted session", None))?.to_string();
        *state.session_token.lock().map_err(|_| CommandError::new("request", "Session unavailable", None))? = Some(token);
        value = serde_json::json!({"authenticated": true});
    }
    Ok(value)
}

#[tauri::command]
async fn upload_attachment(state: State<'_, DesktopState>, filename: String, mime: String,
    data_base64: String) -> Result<serde_json::Value, CommandError> {
    if data_base64.len() > (20 * 1024 * 1024 * 4 / 3 + 4) {
        return Err(CommandError::new("request", "Attachment exceeds 20 MiB", Some(413)));
    }
    let bytes = BASE64.decode(data_base64).map_err(|_| CommandError::new("request", "Invalid attachment data", None))?;
    let part = reqwest::multipart::Part::bytes(bytes).file_name(filename)
        .mime_str(if mime.is_empty() { "application/octet-stream" } else { &mime })
        .map_err(|e| CommandError::new("request", e.to_string(), None))?;
    let client = reqwest::Client::builder().timeout(Duration::from_secs(90)).build()
        .map_err(|e| CommandError::new("network", e.to_string(), None))?;
    let response = with_session(client.post(format!("{BACKEND_BASE_URL}/api/platform/files")), &state)
        .multipart(reqwest::multipart::Form::new().part("file", part)).send().await
        .map_err(|e| CommandError::new("network", e.to_string(), None))?;
    platform_response(response).await
}

fn response_detail(body: &str) -> String {
    serde_json::from_str::<serde_json::Value>(body)
        .ok()
        .and_then(|value| {
            value
                .get("detail")
                .and_then(|detail| detail.as_str())
                .map(str::to_owned)
        })
        .unwrap_or_else(|| body.trim().to_string())
}

async fn decode_backend_response(
    response: reqwest::Response,
    request_label: &str,
) -> Result<AnalyzeResponse, CommandError> {
    let status = response.status();
    let body = response.text().await.map_err(|error| {
        CommandError::new("invalid_response", error.to_string(), Some(status.as_u16()))
    })?;
    eprintln!(
        "ANALYZE_RESPONSE_RECEIVED request={request_label} status={}",
        status.as_u16()
    );
    if !status.is_success() {
        let detail = response_detail(&body);
        if status.as_u16() == 503 && detail.contains("No configured, available provider") {
            eprintln!("PROVIDER_UNAVAILABLE request={request_label}");
            return Err(CommandError::new(
                "provider_unavailable",
                "AI provider is not configured. OCR and routing completed successfully, but an AI provider is required to generate the final answer.",
                Some(503),
            ));
        }
        let kind = if status.is_client_error() {
            "request"
        } else {
            "server"
        };
        return Err(CommandError::new(kind, detail, Some(status.as_u16())));
    }
    serde_json::from_str::<AnalyzeResponse>(&body).map_err(|error| {
        CommandError::new(
            "invalid_response",
            format!("Backend returned an invalid response: {error}"),
            Some(status.as_u16()),
        )
    })
}

fn analysis_form(
    png: Vec<u8>,
    payload_json: String,
) -> Result<reqwest::multipart::Form, CommandError> {
    let image_part = reqwest::multipart::Part::bytes(png)
        .file_name("capture.png")
        .mime_str("image/png")
        .map_err(|error| {
            CommandError::new(
                "request",
                format!("Could not prepare screenshot upload: {error}"),
                None,
            )
        })?;
    Ok(reqwest::multipart::Form::new()
        .part("image", image_part)
        .text("payload_json", payload_json))
}

#[tauri::command]
async fn check_backend_health() -> BackendHealth {
    let client = match reqwest::Client::builder()
        .timeout(Duration::from_secs(3))
        .build()
    {
        Ok(client) => client,
        Err(error) => {
            eprintln!("BACKEND_HEALTH_FAILED client={error}");
            return BackendHealth {
                connected: false,
                status: None,
                message: error.to_string(),
                provider: None,
            };
        }
    };
    let waits = [0_u64, 500, 1_000];
    let mut last_message = "Backend did not respond.".to_string();
    for wait_ms in waits {
        if wait_ms > 0 {
            tokio::time::sleep(Duration::from_millis(wait_ms)).await;
        }
        match client
            .get(format!("{BACKEND_BASE_URL}/api/health"))
            .send()
            .await
        {
            Ok(response) if response.status().is_success() => {
                let status = response.status().as_u16();
                let provider = response
                    .json::<serde_json::Value>()
                    .await
                    .ok()
                    .and_then(|body| {
                        body.get("providers")
                            .and_then(|value| value.as_array())
                            .cloned()
                    })
                    .and_then(|providers| {
                        providers.into_iter().find_map(|provider| {
                            provider
                                .get("available")
                                .and_then(|value| value.as_bool())
                                .unwrap_or(false)
                                .then(|| provider.get("name")?.as_str().map(str::to_owned))
                                .flatten()
                        })
                    });
                eprintln!("BACKEND_HEALTH_OK status={status}");
                return BackendHealth {
                    connected: true,
                    status: Some(status),
                    message: "Connected".to_string(),
                    provider,
                };
            }
            Ok(response) => {
                last_message =
                    format!("Health check returned HTTP {}.", response.status().as_u16());
            }
            Err(error) => last_message = error.to_string(),
        }
    }
    eprintln!("BACKEND_HEALTH_FAILED reason={last_message}");
    BackendHealth {
        connected: false,
        status: None,
        message: last_message,
        provider: None,
    }
}

#[tauri::command]
async fn analyze_capture(
    state: State<'_, DesktopState>,
    capture_id: String,
    payload: AnalyzePayload,
    on_event: Channel<serde_json::Value>,
) -> Result<AnalyzeResponse, CommandError> {
    let png = {
        let captures = state
            .captures
            .lock()
            .map_err(|_| CommandError::new("capture", "Capture store is unavailable.", None))?;
        captures
            .get(&capture_id)
            .ok_or_else(|| CommandError::new("capture", "Capture session was not found.", None))?
            .png
            .clone()
    };
    let payload_json = serde_json::to_string(&payload).map_err(|error| {
        CommandError::new(
            "request",
            format!("Could not serialize request metadata: {error}"),
            None,
        )
    })?;
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(180))
        .build()
        .map_err(|error| CommandError::new("network", error.to_string(), None))?;
    let response = with_session(client.post(format!("{BACKEND_BASE_URL}/api/analyze/stream")), &state)
        .multipart(analysis_form(png.clone(), payload_json.clone())?)
        .send()
        .await
        .map_err(|error| {
            let kind = if error.is_timeout() {
                "timeout"
            } else {
                "network"
            };
            CommandError::new(kind, error.to_string(), None)
        })?;
    let status = response.status();
    if status.as_u16() == 404 {
        eprintln!("ANALYZE_STREAM_UNAVAILABLE capture_id={capture_id} fallback=/api/analyze");
        let fallback = with_session(client.post(format!("{BACKEND_BASE_URL}/api/analyze")), &state)
            .multipart(analysis_form(png, payload_json)?)
            .send()
            .await
            .map_err(|error| {
                let kind = if error.is_timeout() { "timeout" } else { "network" };
                CommandError::new(kind, error.to_string(), None)
            })?;
        return decode_backend_response(fallback, &capture_id).await;
    }
    if !status.is_success() {
        return decode_backend_response(response, &capture_id).await;
    }
    eprintln!("ANALYZE_STREAM_STARTED capture_id={capture_id}");
    let mut response = response;
    let mut buffer: Vec<u8> = Vec::new();
    let mut final_response: Option<AnalyzeResponse> = None;
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|error| CommandError::new("network", error.to_string(), None))?
    {
        buffer.extend_from_slice(&chunk);
        while let Some(boundary) = buffer.windows(2).position(|window| window == b"\n\n") {
            let bytes: Vec<u8> = buffer.drain(..boundary + 2).collect();
            let frame = String::from_utf8_lossy(&bytes[..boundary]);
            if let Some(data) = frame.lines().find_map(|line| line.strip_prefix("data: ")) {
                let event: serde_json::Value = serde_json::from_str(data).map_err(|error| {
                    CommandError::new("invalid_response", error.to_string(), Some(status.as_u16()))
                })?;
                let _ = on_event.send(event.clone());
                if event.get("type").and_then(|value| value.as_str()) == Some("done") {
                    if let Some(response_value) = event.get("response") {
                        final_response = Some(serde_json::from_value(response_value.clone()).map_err(|error| {
                            CommandError::new("invalid_response", error.to_string(), Some(status.as_u16()))
                        })?);
                    }
                }
                if event.get("type").and_then(|value| value.as_str()) == Some("error") {
                    return Err(CommandError::new(
                        "server",
                        event.get("message").and_then(|value| value.as_str()).unwrap_or("Stream failed"),
                        Some(status.as_u16()),
                    ));
                }
            }
        }
    }
    final_response.ok_or_else(|| {
        CommandError::new(
            "invalid_response",
            "Backend stream ended without a final response.",
            Some(status.as_u16()),
        )
    })
}

#[tauri::command]
async fn continue_conversation(state: State<'_, DesktopState>, payload: ChatPayload) -> Result<AnalyzeResponse, CommandError> {
    let request_id = payload.request_id.clone();
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(180)).build()
        .map_err(|error| CommandError::new("network", error.to_string(), None))?;
    let response = with_session(client.post(format!("{BACKEND_BASE_URL}/api/chat")), &state)
        .json(&payload)
        .send()
        .await
        .map_err(|error| {
            let kind = if error.is_timeout() {
                "timeout"
            } else {
                "network"
            };
            CommandError::new(kind, error.to_string(), None)
        })?;
    eprintln!("CHAT_REQUEST_SENT request_id={request_id}");
    decode_backend_response(response, &request_id).await
}

#[tauri::command]
async fn stream_conversation(
    state: State<'_, DesktopState>,
    payload: ChatPayload,
    on_event: Channel<serde_json::Value>,
) -> Result<AnalyzeResponse, CommandError> {
    let request_id = payload.request_id.clone();
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(180))
        .build()
        .map_err(|error| CommandError::new("network", error.to_string(), None))?;
    let response = with_session(client.post(format!("{BACKEND_BASE_URL}/api/chat/stream")), &state)
        .json(&payload)
        .send()
        .await
        .map_err(|error| {
            let kind = if error.is_timeout() {
                "timeout"
            } else {
                "network"
            };
            CommandError::new(kind, error.to_string(), None)
        })?;
    let status = response.status();
    if !status.is_success() {
        return decode_backend_response(response, &request_id).await;
    }
    eprintln!("CHAT_STREAM_STARTED request_id={request_id}");
    let mut response = response;
    let mut buffer: Vec<u8> = Vec::new();
    let mut final_response: Option<AnalyzeResponse> = None;
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|error| CommandError::new("network", error.to_string(), None))?
    {
        buffer.extend_from_slice(&chunk);
        while let Some(boundary) = buffer.windows(2).position(|window| window == b"\n\n") {
            let bytes: Vec<u8> = buffer.drain(..boundary + 2).collect();
            let frame = String::from_utf8_lossy(&bytes[..boundary]);
            if let Some(data) = frame.lines().find_map(|line| line.strip_prefix("data: ")) {
                let event: serde_json::Value = serde_json::from_str(data).map_err(|error| {
                    CommandError::new("invalid_response", error.to_string(), Some(status.as_u16()))
                })?;
                let _ = on_event.send(event.clone());
                match event.get("type").and_then(|value| value.as_str()) {
                    Some("done") => {
                        if let Some(response_value) = event.get("response") {
                            final_response = Some(
                                serde_json::from_value(response_value.clone()).map_err(|error| {
                                    CommandError::new(
                                        "invalid_response",
                                        error.to_string(),
                                        Some(status.as_u16()),
                                    )
                                })?,
                            );
                        }
                    }
                    Some("error") => {
                        return Err(CommandError::new(
                            "server",
                            event
                                .get("message")
                                .and_then(|value| value.as_str())
                                .unwrap_or("Stream failed"),
                            Some(status.as_u16()),
                        ));
                    }
                    _ => {}
                }
            }
        }
    }
    final_response.ok_or_else(|| {
        CommandError::new(
            "invalid_response",
            "Backend stream ended without a final response.",
            Some(status.as_u16()),
        )
    })
}

async fn get_backend_json(state: &DesktopState, path: &str) -> Result<serde_json::Value, CommandError> {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(10)).build()
        .map_err(|error| CommandError::new("network", error.to_string(), None))?;
    let response = with_session(client.get(format!("{BACKEND_BASE_URL}{path}")), state)
        .send()
        .await
        .map_err(|error| CommandError::new("network", error.to_string(), None))?;
    let status = response.status();
    let body = response.text().await.map_err(|error| {
        CommandError::new("invalid_response", error.to_string(), Some(status.as_u16()))
    })?;
    if !status.is_success() {
        return Err(CommandError::new(
            "request",
            response_detail(&body),
            Some(status.as_u16()),
        ));
    }
    serde_json::from_str(&body).map_err(|error| {
        CommandError::new("invalid_response", error.to_string(), Some(status.as_u16()))
    })
}

#[tauri::command]
async fn list_conversations(state: State<'_, DesktopState>) -> Result<serde_json::Value, CommandError> {
    get_backend_json(&state, "/api/conversations").await
}

#[tauri::command]
async fn get_conversation(state: State<'_, DesktopState>, conversation_id: String) -> Result<serde_json::Value, CommandError> {
    get_backend_json(&state, &format!("/api/conversations/{conversation_id}")).await
}

#[tauri::command]
async fn get_analysis_progress(state: State<'_, DesktopState>, request_id: String) -> Result<serde_json::Value, CommandError> {
    get_backend_json(&state, &format!("/api/progress/{request_id}")).await
}

#[tauri::command]
fn open_utility_window(app: AppHandle, view: String) -> Result<(), String> {
    if !matches!(view.as_str(), "history" | "settings" | "shortcuts") {
        return Err("Unknown utility page.".to_string());
    }
    let label = format!("utility-{view}");
    if let Some(existing) = app.get_webview_window(&label) {
        existing.set_focus().map_err(|error| error.to_string())?;
        return Ok(());
    }
    WebviewWindowBuilder::new(
        &app,
        label,
        WebviewUrl::App(format!("index.html?view={view}").into()),
    )
    .title("Visual Search")
    .inner_size(430.0, 300.0)
    .resizable(false)
    .build()
    .map_err(|error| error.to_string())?;
    Ok(())
}

#[tauri::command]
fn set_widget_expanded(window: Window, expanded: bool) -> Result<(), String> {
    let size = if expanded {
        LogicalSize::new(224.0, 362.0)
    } else {
        LogicalSize::new(64.0, 64.0)
    };
    window.set_size(size).map_err(|error| error.to_string())
}

#[tauri::command]
fn start_widget_drag(window: Window) -> Result<(), String> {
    window.start_dragging().map_err(|error| error.to_string())
}

#[tauri::command]
fn hide_widget(window: Window) -> Result<(), String> {
    window.hide().map_err(|error| error.to_string())
}

#[tauri::command]
fn quit_app(app: AppHandle) {
    app.exit(0);
}

#[tauri::command]
fn get_capture_shortcut(state: State<DesktopState>) -> Result<String, String> {
    state
        .shortcut
        .lock()
        .map(|value| value.clone())
        .map_err(|_| "Shortcut state is unavailable.".to_string())
}

fn register_capture_shortcut(app: &AppHandle, shortcut: &str) -> Result<(), String> {
    app.global_shortcut()
        .on_shortcut(shortcut, |app, _, event| {
            if event.state == ShortcutState::Pressed {
                let _ = start_capture(app, None);
            }
        })
        .map_err(|error| format!("Invalid or unavailable shortcut: {error}"))
}

#[tauri::command]
fn set_assistant_paused(state: State<DesktopState>, paused: bool) {
    state.paused.store(paused, Ordering::Relaxed);
}

#[tauri::command]
fn set_capture_shortcut(
    app: AppHandle,
    state: State<DesktopState>,
    shortcut: String,
) -> Result<String, String> {
    let shortcut = shortcut.trim();
    if shortcut.is_empty() {
        return Err("Shortcut cannot be empty.".to_string());
    }
    let previous = state
        .shortcut
        .lock()
        .map_err(|_| "Shortcut state is unavailable.".to_string())?
        .clone();
    app.global_shortcut()
        .unregister_all()
        .map_err(|error| error.to_string())?;
    if let Err(error) = register_capture_shortcut(&app, shortcut) {
        let _ = register_capture_shortcut(&app, &previous);
        return Err(error);
    }
    *state
        .shortcut
        .lock()
        .map_err(|_| "Shortcut state is unavailable.".to_string())? = shortcut.to_string();
    Ok(shortcut.to_string())
}

pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_global_shortcut::Builder::new().build())
        .manage(DesktopState::default())
        .setup(|app| {
            if let Err(error) = register_capture_shortcut(app.handle(), DEFAULT_CAPTURE_SHORTCUT) {
                eprintln!("Global capture shortcut is unavailable: {error}");
            }
            if let Some(chat) = app.get_webview_window("chat") {
                configure_chat_window(&chat);
            }
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            begin_rectangle_capture,
            list_displays,
            open_text_chat,
            platform_request,
            upload_attachment,
            finalize_rectangle_capture,
            finalize_fullscreen_capture,
            get_capture,
            get_active_capture_id,
            mark_chat_ready,
            mark_capture_delivered,
            cancel_capture,
            check_backend_health,
            analyze_capture,
            continue_conversation,
            stream_conversation,
            get_analysis_progress,
            list_conversations,
            get_conversation,
            open_utility_window,
            set_widget_expanded,
            start_widget_drag,
            hide_widget,
            quit_app,
            get_capture_shortcut,
            set_capture_shortcut,
            set_assistant_paused
        ])
        .run(tauri::generate_context!())
        .expect("error while running the desktop application");
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stored_capture(byte: u8) -> StoredCapture {
        StoredCapture {
            png: vec![byte],
            screen: CaptureBounds {
                x: 0,
                y: 0,
                width: 10,
                height: 10,
            },
            monitor_id: 1,
            active_app: None,
            window_title: None,
            source_window: None,
            result: None,
            captured_at_ms: 1,
        }
    }

    #[test]
    fn latest_capture_replaces_previous_capture_state() {
        let state = DesktopState::default();
        state
            .store_capture("capture-a".to_string(), stored_capture(1))
            .unwrap();
        state
            .store_capture("capture-b".to_string(), stored_capture(2))
            .unwrap();

        assert_eq!(
            state.active_capture_id().unwrap().as_deref(),
            Some("capture-b")
        );
        let captures = state.captures.lock().unwrap();
        assert!(captures.get("capture-a").is_none());
        assert_eq!(captures.get("capture-b").unwrap().png, vec![2]);
    }

    #[test]
    fn chooses_secondary_display_and_maps_negative_origin() {
        let displays = vec![
            DisplayInfo { id: 1, bounds: CaptureBounds { x: 0, y: 0, width: 1920, height: 1080 },
                primary: true, scale_factor: 1.0 },
            DisplayInfo { id: 2, bounds: CaptureBounds { x: -2560, y: -100, width: 2560, height: 1440 },
                primary: false, scale_factor: 1.5 }
        ];
        assert_eq!(choose_display(&displays, None).unwrap(), 1);
        assert_eq!(choose_display(&displays, Some(2)).unwrap(), 2);
        assert!(choose_display(&displays, Some(99)).is_err());
        let rect = global_bounds(&displays[1].bounds,
            &CaptureBounds { x: 120, y: 200, width: 300, height: 150 });
        assert_eq!((rect.x, rect.y, rect.width, rect.height), (-2440, 100, 300, 150));
    }

    #[test]
    fn extracts_provider_detail_and_uses_canonical_backend_url() {
        assert_eq!(
            response_detail(
                r#"{"detail":"No configured, available provider supports this route"}"#
            ),
            "No configured, available provider supports this route"
        );
        assert_eq!(BACKEND_BASE_URL, "http://127.0.0.1:8771");
    }
}
