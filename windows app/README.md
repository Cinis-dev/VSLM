# VSLM-1 Windows app

A very simple Windows desktop app for VSLM-1 `.model` files, built with **Tauri 2** (Rust backend +
plain HTML/CSS/JS UI, no framework, no bundler).

What it does:

1. **Add a model** - drag & drop the folder that contains your `.model` file onto the window, or use
   **Choose folder…**, **Choose .model file…**, or paste the folder / file path and press **Use path**.
   - If the folder contains `vslm.model` it picks that one; if it contains several `.model` files you
     get one-click buttons to choose between them.
2. **It copies the `.model` file into its own folder** (`%LOCALAPPDATA%\com.cinis.vslm\models\`).
   Your original file stays where it was. Installed models are remembered between app restarts.
3. **It runs the model** - the model loads automatically and the chat opens. Type a message, press
   Enter (or **Send**) and VSLM-1 answers in the window. Temperature and max tokens can be changed
   under the chat. Use **Installed** to load or delete models and **Open model folder** to open the
   app's model folder in Explorer.

## Run it

- **Installed:** open **VSLM-1** from the Start Menu (or run
  `%LOCALAPPDATA%\VSLM-1\vslm-app.exe`).
- **Installer:** `src-tauri\target\release\bundle\nsis\VSLM-1_0.1.0_x64-setup.exe` (per-user install,
  no admin needed). The installer is unsigned, so Windows SmartScreen may say "Windows protected your
  PC" -> **More info** -> **Run anyway**.
- **Portable exe:** `src-tauri\target\release\vslm-app.exe` (keep the `bridge.py` next to it; it is
  already there in `target\release`).

## Requirements

- Windows 10/11 (WebView2 runtime, preinstalled on Windows 11).
- **Python 3.10+ with `torch` and `tokenizers`** - the same requirement as `running engine`. The app
  runs the model through Python. If they are missing, run once:
  `python -m pip install torch tokenizers` (or run `running engine\run_chat.bat` once).

No internet connection is needed to chat.

## Where things are stored

| Path | What |
|---|---|
| `%LOCALAPPDATA%\com.cinis.vslm\models\` | Copied `.model` files (what the app chats with) |
| `%LOCALAPPDATA%\com.cinis.vslm\bridge.log` | Last Python/bridge log (shown in the app on errors) |
| `%LOCALAPPDATA%\VSLM-1\` | Installed app (`vslm-app.exe`, `bridge.py`, `uninstall.exe`) |

The `.model` format is the same as before: export it from a `.checkpoint` with Colab Cell 5 (or use
`vslm.model` written by Cell 2), then drop its folder into this app.

## Build from source

Needs Rust (MSVC toolchain), MSVC C++ Build Tools and Node.js 20+.

```powershell
cd "windows app"
npm install
npm run tauri dev      # development window
npm run tauri build    # release exe + NSIS installer
```

Outputs:

- `src-tauri\target\release\vslm-app.exe` (with `bridge.py` beside it)
- `src-tauri\target\release\bundle\nsis\VSLM-1_0.1.0_x64-setup.exe`

## How it works (files)

| File | What it is |
|---|---|
| `ui/index.html`, `ui/style.css`, `ui/app.js` | The whole UI (drop zone, model picker, chat, temperature/max tokens) |
| `src-tauri/src/main.rs` | Rust backend: copies models into the app folder, lists/deletes them, picks folders/files, starts `bridge.py`, sends messages, stops it on exit |
| `src-tauri/bridge.py` | Python chat bridge started as `python -u bridge.py --model <path>`; loads the `.model`, then answers JSON lines on stdin/stdout (same model + sampling code as `running engine/chat.py`) |
| `src-tauri/tauri.conf.json`, `capabilities/`, `icons/` | Tauri 2 config, permissions, app icons |
| `src-tauri/Cargo.toml`, `Cargo.lock`, `package.json`, `package-lock.json` | Dependencies / lockfiles |
| `app-icon.png` | Source for the app icon (`npx tauri icon app-icon.png` regenerates `src-tauri/icons/`) |

## Notes and limits

- One message at a time, no memory of earlier turns (same as VSLM-1 was trained and same as `running engine`).
- Inference runs on the CPU (CUDA is used automatically if PyTorch finds a GPU). The 250M model
  answers slowly on CPU (a few tokens per second); a tiny test model is fast.
- Drag & drop uses Tauri's native Windows file-drop event (works with folders and files). The other
  three ways (folder picker, file picker, typed path) do exactly the same thing.
- The app is unsigned, so the installer/ exe can trigger a SmartScreen warning.
