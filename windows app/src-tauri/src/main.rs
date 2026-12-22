// VSLM-1 Windows app - Tauri 2 backend.
// Stores .model files in %LOCALAPPDATA%\com.cinis.vslm\models and chats with them through
// the bundled bridge.py (Python + torch + tokenizers), talking JSON lines over stdin/stdout.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant, UNIX_EPOCH};

use serde::Serialize;
use tauri::{AppHandle, Manager, State};

#[cfg(windows)]
use std::os::windows::process::CommandExt;
#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

// ---------------------------------------------------------------------------
// state
// ---------------------------------------------------------------------------
#[derive(Clone, Default)]
struct AppState {
    chat: Arc<Mutex<Option<ChatProc>>>,
}

struct ChatProc {
    name: String,
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    log_path: PathBuf,
}

impl ChatProc {
    fn shutdown(mut self) {
        let _ = writeln!(self.stdin, "{{\"cmd\":\"quit\"}}");
        let _ = self.stdin.flush();
        let deadline = Instant::now() + Duration::from_millis(500);
        while Instant::now() < deadline {
            if matches!(self.child.try_wait(), Ok(Some(_))) {
                return;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn lock_chat(chat: &Arc<Mutex<Option<ChatProc>>>) -> MutexGuard<'_, Option<ChatProc>> {
    chat.lock().unwrap_or_else(|e| e.into_inner())
}

// ---------------------------------------------------------------------------
// small path / file helpers
// ---------------------------------------------------------------------------
fn file_name(p: &Path) -> String {
    p.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default()
}

fn is_model_file(p: &Path) -> bool {
    p.extension().map(|e| e.eq_ignore_ascii_case("model")).unwrap_or(false)
}

fn valid_model_name(name: &str) -> bool {
    !name.is_empty() && name == file_name(Path::new(name)) && is_model_file(Path::new(name))
}

fn app_data_dir(app: &AppHandle) -> Result<PathBuf, String> {
    let dir = app
        .path()
        .app_local_data_dir()
        .map_err(|e| format!("cannot find the app data folder: {e}"))?;
    fs::create_dir_all(&dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    Ok(dir)
}

fn models_dir(app: &AppHandle) -> Result<PathBuf, String> {
    let dir = app_data_dir(app)?.join("models");
    fs::create_dir_all(&dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    Ok(dir)
}

/// Accepts a folder containing .model files or a .model file itself. Returns all .model files found.
fn find_model_files(path_str: &str) -> Result<Vec<PathBuf>, String> {
    let raw = path_str.trim().trim_matches('"').trim_matches('\'').trim();
    if raw.is_empty() {
        return Err("Enter a folder or .model file path first.".to_string());
    }
    let path = PathBuf::from(raw);
    if !path.exists() {
        return Err(format!("Path not found: {}", path.display()));
    }
    if path.is_file() {
        if is_model_file(&path) {
            return Ok(vec![path]);
        }
        return Err(format!("That file is not a .model file: {}", file_name(&path)));
    }
    if path.is_dir() {
        let mut found: Vec<PathBuf> = fs::read_dir(&path)
            .map_err(|e| format!("Cannot read {}: {e}", path.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.is_file() && is_model_file(p))
            .collect();
        found.sort_by_key(|p| file_name(p).to_lowercase());
        if found.is_empty() {
            return Err(format!(
                "No .model file found in {}. Did you download vslm.model from Google Drive (MyDrive/vslm) into it?",
                path.display()
            ));
        }
        return Ok(found);
    }
    Err(format!("Not a folder or file: {}", path.display()))
}

/// If a folder has several .model files, prefer vslm.model; a single candidate is used directly.
fn choose_model(found: &[PathBuf]) -> Option<PathBuf> {
    if let Some(c) = found.iter().find(|p| file_name(p).eq_ignore_ascii_case("vslm.model")) {
        return Some(c.clone());
    }
    if found.len() == 1 {
        return Some(found[0].clone());
    }
    None
}

fn same_file(a: &Path, b: &Path) -> bool {
    match (fs::canonicalize(a), fs::canonicalize(b)) {
        (Ok(x), Ok(y)) => x == y,
        _ => false,
    }
}

fn read_log_tail(path: &Path) -> String {
    let Ok(mut f) = File::open(path) else {
        return String::new();
    };
    let len = f.metadata().map(|m| m.len()).unwrap_or(0);
    if len > 3000 {
        let _ = f.seek(SeekFrom::End(-3000));
    }
    let mut buf = Vec::new();
    let _ = f.read_to_end(&mut buf);
    String::from_utf8_lossy(&buf).trim().to_string()
}

fn mtime_secs(p: &Path) -> u64 {
    fs::metadata(p)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------
// model store commands
// ---------------------------------------------------------------------------
#[derive(Serialize)]
struct ModelInfo {
    name: String,
    size_mb: f64,
    modified: u64,
    path: String,
}

#[derive(Serialize)]
struct ImportResult {
    installed: bool,
    name: String,
    source: String,
    candidates: Vec<String>,
    message: String,
}

fn list_models_sync(app: &AppHandle) -> Result<Vec<ModelInfo>, String> {
    let dir = models_dir(app)?;
    let mut out = Vec::new();
    for entry in fs::read_dir(&dir).map_err(|e| format!("Cannot read {}: {e}", dir.display()))? {
        let Ok(entry) = entry else { continue };
        let p = entry.path();
        if p.is_file() && is_model_file(&p) {
            let size = fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
            out.push(ModelInfo {
                name: file_name(&p),
                size_mb: (size as f64 / 1e6 * 10.0).round() / 10.0,
                modified: mtime_secs(&p),
                path: p.to_string_lossy().to_string(),
            });
        }
    }
    out.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()));
    Ok(out)
}

fn import_model_sync(app: &AppHandle, path: &str) -> Result<ImportResult, String> {
    let found = find_model_files(path)?;
    let Some(chosen) = choose_model(&found) else {
        return Ok(ImportResult {
            installed: false,
            name: String::new(),
            source: String::new(),
            candidates: found.iter().map(|p| p.to_string_lossy().to_string()).collect(),
            message: format!("{} .model files found - choose one:", found.len()),
        });
    };
    let dir = models_dir(app)?;
    let name = file_name(&chosen);
    if !valid_model_name(&name) {
        return Err(format!("Unsupported file name: {name}"));
    }
    let dest = dir.join(&name);
    let already_there = dest.exists() && same_file(&chosen, &dest);
    let message;
    if already_there {
        message = format!("{name} is already in the app folder.");
    } else {
        // copy to a .part file first, then swap in, so a failed copy never leaves a broken model
        let tmp = dir.join(format!("{name}.part"));
        let _ = fs::remove_file(&tmp);
        fs::copy(&chosen, &tmp).map_err(|e| format!("Could not copy {}: {e}", chosen.display()))?;
        if dest.exists() {
            fs::remove_file(&dest).map_err(|e| {
                let _ = fs::remove_file(&tmp);
                format!("Could not replace {}: {e}", dest.display())
            })?;
        }
        fs::rename(&tmp, &dest).map_err(|e| {
            let _ = fs::remove_file(&tmp);
            format!("Could not store the model: {e}")
        })?;
        message = format!("Copied {name} into the app folder.");
    }
    Ok(ImportResult {
        installed: true,
        name,
        source: chosen.to_string_lossy().to_string(),
        candidates: Vec::new(),
        message,
    })
}

fn delete_model_sync(app: &AppHandle, chat: &Arc<Mutex<Option<ChatProc>>>, name: &str) -> Result<String, String> {
    if !valid_model_name(name) {
        return Err("Invalid model name.".to_string());
    }
    let path = models_dir(app)?.join(name);
    if !path.exists() {
        return Err(format!("{name} is not installed."));
    }
    {
        let mut guard = lock_chat(chat);
        if guard.as_ref().map(|c| c.name == name).unwrap_or(false) {
            if let Some(old) = guard.take() {
                old.shutdown();
            }
        }
    }
    fs::remove_file(&path).map_err(|e| format!("Could not delete {name}: {e}"))?;
    Ok(format!("Deleted {name}."))
}

// ---------------------------------------------------------------------------
// chat process
// ---------------------------------------------------------------------------
#[derive(Serialize)]
struct ChatInfo {
    name: String,
    params_m: f64,
    loops: u64,
    block: u64,
    chat_tuned: bool,
    device: String,
    load_seconds: f64,
}

#[derive(Serialize)]
struct Reply {
    text: String,
    tokens: u64,
    seconds: f64,
}

fn find_bridge(app: &AppHandle) -> Result<PathBuf, String> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(dir) = app.path().resource_dir() {
        candidates.push(dir.join("bridge.py"));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("bridge.py"));
            candidates.push(dir.join("resources").join("bridge.py"));
        }
    }
    candidates.push(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("bridge.py"));
    for c in &candidates {
        if c.is_file() {
            return Ok(c.clone());
        }
    }
    Err(format!(
        "bridge.py was not found. Looked in: {}",
        candidates.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(", ")
    ))
}

fn find_python() -> Option<(String, Vec<String>)> {
    let candidates: [(&str, Vec<&str>); 3] = [
        ("python", vec![]),
        ("py", vec!["-3"]),
        ("python3", vec![]),
    ];
    for (prog, pre) in candidates {
        let mut cmd = Command::new(prog);
        cmd.args(&pre)
            .arg("--version")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        #[cfg(windows)]
        cmd.creation_flags(CREATE_NO_WINDOW);
        if matches!(cmd.status(), Ok(s) if s.success()) {
            return Some((prog.to_string(), pre.into_iter().map(|s| s.to_string()).collect()));
        }
    }
    None
}

fn start_chat_sync(app: &AppHandle, chat: &Arc<Mutex<Option<ChatProc>>>, name: &str) -> Result<ChatInfo, String> {
    if !valid_model_name(name) {
        return Err("Invalid model name.".to_string());
    }
    let model_path = models_dir(app)?.join(name);
    if !model_path.is_file() {
        return Err(format!("{name} is not in the app model folder anymore. Add it again."));
    }
    {
        let mut guard = lock_chat(chat);
        if let Some(old) = guard.take() {
            old.shutdown();
        }
    }
    let bridge = find_bridge(app)?;
    let log_path = app_data_dir(app)?.join("bridge.log");
    let log_file = File::create(&log_path).map_err(|e| format!("Cannot create {}: {e}", log_path.display()))?;
    let (prog, pre) = find_python().ok_or_else(|| {
        "Python was not found. Install Python 3.10 or newer from python.org, then run: \
         python -m pip install torch tokenizers"
            .to_string()
    })?;

    let mut cmd = Command::new(&prog);
    cmd.args(&pre)
        .arg("-u")
        .arg(&bridge)
        .arg("--model")
        .arg(&model_path)
        .env("PYTHONIOENCODING", "utf-8")
        .env("PYTHONUTF8", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::from(log_file));
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let mut child = cmd.spawn().map_err(|e| {
        format!(
            "Could not start Python ({prog}): {e}. Install Python 3.10+ and run: python -m pip install torch tokenizers"
        )
    })?;
    let Some(stdin) = child.stdin.take() else {
        let _ = child.kill();
        return Err("Could not open the chat engine input.".to_string());
    };
    let Some(stdout_raw) = child.stdout.take() else {
        let _ = child.kill();
        return Err("Could not open the chat engine output.".to_string());
    };
    let mut stdout = BufReader::new(stdout_raw);
    let mut line = String::new();
    let mut last_error: Option<String> = None;

    loop {
        line.clear();
        match stdout.read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {}
            Err(e) => {
                last_error = Some(format!("Could not read from the chat engine: {e}"));
                break;
            }
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(v) = serde_json::from_str::<serde_json::Value>(trimmed) else {
            continue; // ignore any non-JSON noise
        };
        match v.get("type").and_then(|t| t.as_str()) {
            Some("ready") => {
                let get_u = |k: &str| v.get(k).and_then(|x| x.as_u64()).unwrap_or(0);
                let info = ChatInfo {
                    name: name.to_string(),
                    params_m: v.get("params_m").and_then(|x| x.as_f64()).unwrap_or(0.0),
                    loops: get_u("loops"),
                    block: get_u("block"),
                    chat_tuned: v.get("chat_tuned").and_then(|x| x.as_bool()).unwrap_or(false),
                    device: v.get("device").and_then(|x| x.as_str()).unwrap_or("cpu").to_string(),
                    load_seconds: v.get("load_seconds").and_then(|x| x.as_f64()).unwrap_or(0.0),
                };
                *lock_chat(chat) = Some(ChatProc {
                    name: name.to_string(),
                    child,
                    stdin,
                    stdout,
                    log_path,
                });
                return Ok(info);
            }
            Some("error") => {
                last_error = Some(
                    v.get("error")
                        .and_then(|e| e.as_str())
                        .unwrap_or("unknown error from the chat engine")
                        .to_string(),
                );
                break;
            }
            _ => {}
        }
    }

    let _ = child.kill();
    let _ = child.wait();
    let tail = read_log_tail(&log_path);
    let mut msg = last_error.unwrap_or_else(|| "The chat engine stopped before the model was loaded.".to_string());
    if !tail.is_empty() {
        msg.push('\n');
        msg.push_str(&tail);
    } else if msg.starts_with("The chat engine stopped") {
        msg.push_str(" Make sure Python has torch and tokenizers: python -m pip install torch tokenizers");
    }
    Err(msg)
}

fn send_message_sync(
    chat: &Arc<Mutex<Option<ChatProc>>>,
    text: &str,
    temp: f64,
    top_k: u32,
    top_p: f64,
    rep: f64,
    max_new: u32,
    seed: Option<i64>,
) -> Result<Reply, String> {
    let text = text.trim();
    if text.is_empty() {
        return Err("Type a message first.".to_string());
    }
    let temp = temp.clamp(0.0, 5.0);
    let top_p = top_p.clamp(0.05, 1.0);
    let rep = rep.clamp(0.1, 5.0);
    let max_new = max_new.clamp(1, 2048);
    let top_k = top_k.min(100_000);

    let mut guard = lock_chat(chat);
    let mut dead = false;
    let result = (|| -> Result<Reply, String> {
        let cp = guard
            .as_mut()
            .ok_or_else(|| "No model is loaded. Import or load a .model file first.".to_string())?;
        let req = serde_json::json!({
            "cmd": "chat", "text": text, "temp": temp, "top_k": top_k, "top_p": top_p,
            "rep": rep, "max_new": max_new, "seed": seed
        });
        writeln!(cp.stdin, "{req}").map_err(|e| format!("The chat engine is not running: {e}"))?;
        let _ = cp.stdin.flush();
        let mut line = String::new();
        loop {
            line.clear();
            let n = cp
                .stdout
                .read_line(&mut line)
                .map_err(|e| format!("Lost connection to the chat engine: {e}"))?;
            if n == 0 {
                dead = true;
                let tail = read_log_tail(&cp.log_path);
                return Err(format!(
                    "The chat engine stopped unexpectedly. Load the model again.{}",
                    if tail.is_empty() { String::new() } else { format!("\n{tail}") }
                ));
            }
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Ok(v) = serde_json::from_str::<serde_json::Value>(trimmed) else {
                continue;
            };
            match v.get("type").and_then(|t| t.as_str()) {
                Some("reply") => {
                    return Ok(Reply {
                        text: v.get("text").and_then(|x| x.as_str()).unwrap_or("").to_string(),
                        tokens: v.get("tokens").and_then(|x| x.as_u64()).unwrap_or(0),
                        seconds: v.get("seconds").and_then(|x| x.as_f64()).unwrap_or(0.0),
                    });
                }
                Some("error") => {
                    return Err(v
                        .get("error")
                        .and_then(|e| e.as_str())
                        .unwrap_or("the chat engine reported an error")
                        .to_string());
                }
                _ => {}
            }
        }
    })();
    if dead {
        if let Some(mut cp) = guard.take() {
            let _ = cp.child.kill();
            let _ = cp.child.wait();
        }
    }
    result
}

// ---------------------------------------------------------------------------
// Tauri commands
// ---------------------------------------------------------------------------
fn join_err<E: std::fmt::Display>(e: E) -> String {
    format!("background task failed: {e}")
}

#[tauri::command]
async fn list_models(app: AppHandle) -> Result<Vec<ModelInfo>, String> {
    tauri::async_runtime::spawn_blocking(move || list_models_sync(&app))
        .await
        .map_err(join_err)?
}

#[tauri::command]
async fn import_model(app: AppHandle, path: String) -> Result<ImportResult, String> {
    tauri::async_runtime::spawn_blocking(move || import_model_sync(&app, &path))
        .await
        .map_err(join_err)?
}

#[tauri::command]
async fn delete_model(app: AppHandle, state: State<'_, AppState>, name: String) -> Result<String, String> {
    let chat = state.chat.clone();
    tauri::async_runtime::spawn_blocking(move || delete_model_sync(&app, &chat, &name))
        .await
        .map_err(join_err)?
}

#[tauri::command]
async fn start_chat(app: AppHandle, state: State<'_, AppState>, name: String) -> Result<ChatInfo, String> {
    let chat = state.chat.clone();
    tauri::async_runtime::spawn_blocking(move || start_chat_sync(&app, &chat, &name))
        .await
        .map_err(join_err)?
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
async fn send_message(
    state: State<'_, AppState>,
    text: String,
    temp: f64,
    top_k: u32,
    top_p: f64,
    rep: f64,
    max_new: u32,
    seed: Option<i64>,
) -> Result<Reply, String> {
    let chat = state.chat.clone();
    tauri::async_runtime::spawn_blocking(move || {
        send_message_sync(&chat, &text, temp, top_k, top_p, rep, max_new, seed)
    })
    .await
    .map_err(join_err)?
}

#[tauri::command]
async fn stop_chat(state: State<'_, AppState>) -> Result<(), String> {
    let chat = state.chat.clone();
    tauri::async_runtime::spawn_blocking(move || {
        if let Some(old) = lock_chat(&chat).take() {
            old.shutdown();
        }
    })
    .await
    .map_err(join_err)
}

#[tauri::command]
async fn get_models_dir(app: AppHandle) -> Result<String, String> {
    tauri::async_runtime::spawn_blocking(move || models_dir(&app).map(|p| p.to_string_lossy().to_string()))
        .await
        .map_err(join_err)?
}

#[tauri::command]
async fn open_models_dir(app: AppHandle) -> Result<String, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let dir = models_dir(&app)?;
        #[cfg(windows)]
        {
            Command::new("explorer")
                .arg(&dir)
                .spawn()
                .map_err(|e| format!("Could not open the folder: {e}"))?;
        }
        Ok(dir.to_string_lossy().to_string())
    })
    .await
    .map_err(join_err)?
}

#[tauri::command]
async fn pick_folder() -> Result<Option<String>, String> {
    tauri::async_runtime::spawn_blocking(|| {
        rfd::FileDialog::new()
            .set_title("Choose the folder that contains your .model file")
            .pick_folder()
            .map(|p| p.to_string_lossy().to_string())
    })
    .await
    .map_err(join_err)
}

#[tauri::command]
async fn pick_model_file() -> Result<Option<String>, String> {
    tauri::async_runtime::spawn_blocking(|| {
        rfd::FileDialog::new()
            .set_title("Choose a .model file")
            .add_filter("VSLM-1 model", &["model"])
            .pick_file()
            .map(|p| p.to_string_lossy().to_string())
    })
    .await
    .map_err(join_err)
}

fn main() {
    tauri::Builder::default()
        .manage(AppState::default())
        .invoke_handler(tauri::generate_handler![
            list_models,
            import_model,
            delete_model,
            start_chat,
            send_message,
            stop_chat,
            get_models_dir,
            open_models_dir,
            pick_folder,
            pick_model_file
        ])
        .build(tauri::generate_context!())
        .expect("error while building the VSLM-1 app")
        .run(|app, event| {
            if let tauri::RunEvent::Exit = event {
                let chat = app.state::<AppState>().chat.clone();
                let old = lock_chat(&chat).take();
                if let Some(cp) = old {
                    cp.shutdown();
                }
            }
        });
}

// ---------------------------------------------------------------------------
// tests (pure helpers)
// ---------------------------------------------------------------------------
#[cfg(test)]
mod tests {
    use super::*;
    use std::time::SystemTime;

    fn tmp_dir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!(
            "vslm_app_test_{}_{}_{}",
            tag,
            std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn finds_models_in_folder_and_file() {
        let d = tmp_dir("find");
        fs::write(d.join("vslm.model"), b"a").unwrap();
        fs::write(d.join("other.MODEL"), b"b").unwrap();
        fs::write(d.join("readme.txt"), b"c").unwrap();
        fs::create_dir(d.join("sub.model")).unwrap();
        let found = find_model_files(d.to_str().unwrap()).unwrap();
        let names: Vec<String> = found.iter().map(|p| file_name(p)).collect();
        assert_eq!(names, vec!["other.MODEL", "vslm.model"]);
        assert_eq!(find_model_files(d.join("vslm.model").to_str().unwrap()).unwrap().len(), 1);
        assert!(find_model_files(d.join("readme.txt").to_str().unwrap()).is_err());
        let empty = tmp_dir("empty");
        assert!(find_model_files(empty.to_str().unwrap()).is_err());
        assert!(find_model_files("Z:\\definitely\\not\\here").is_err());
        assert!(find_model_files("   ").is_err());
        fs::remove_dir_all(&d).unwrap();
        fs::remove_dir_all(&empty).unwrap();
    }

    #[test]
    fn chooses_vslm_model_or_single_candidate() {
        let a = vec![PathBuf::from("/x/one.model"), PathBuf::from("/x/vslm.model")];
        assert_eq!(choose_model(&a).unwrap(), PathBuf::from("/x/vslm.model"));
        let b = vec![PathBuf::from("/x/one.model"), PathBuf::from("/x/two.model")];
        assert!(choose_model(&b).is_none());
        let c = vec![PathBuf::from("/x/one.model")];
        assert_eq!(choose_model(&c).unwrap(), PathBuf::from("/x/one.model"));
        assert!(choose_model(&[]).is_none());
    }

    #[test]
    fn validates_model_names() {
        assert!(valid_model_name("vslm.model"));
        assert!(valid_model_name("my_model.MODEL"));
        assert!(!valid_model_name(""));
        assert!(!valid_model_name("..\\vslm.model"));
        assert!(!valid_model_name("sub/vslm.model"));
        assert!(!valid_model_name("vslm.checkpoint"));
        assert!(!valid_model_name("vslm.model.part"));
    }
}
