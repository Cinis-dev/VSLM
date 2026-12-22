/* VSLM-1 Windows app - UI logic (plain JS, no framework, no build step). */
"use strict";

const $ = (id) => document.getElementById(id);

let invoke = null;
let models = [];        // installed models from the Rust backend
let loadedName = null;  // currently loaded model name
let busy = false;       // loading a model or generating a reply
let importing = false;  // scanning / copying a .model file

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------
function setImportMessage(text, kind) {
  const el = $("importMessage");
  if (!text) { el.classList.add("hidden"); el.textContent = ""; return; }
  el.className = "msg " + (kind || "info");
  el.textContent = text;
}

function setStatus(kind, text) {
  $("chatStatus").className = "chat-status" + (kind ? " " + kind : "");
  $("chatStatusText").textContent = text;
}

function updateControls() {
  const idle = !busy && !importing;
  const hasModels = models.length > 0;
  $("pickFolderBtn").disabled = !idle;
  $("pickFileBtn").disabled = !idle;
  $("usePathBtn").disabled = !idle;
  $("pathInput").disabled = !idle;
  $("modelSelect").disabled = !idle || !hasModels;
  $("loadBtn").disabled = !idle || !hasModels;
  $("deleteBtn").disabled = !idle || !hasModels;
  const canChat = idle && !!loadedName;
  $("chatInput").disabled = !canChat;
  $("sendBtn").disabled = !canChat;
  $("chatInput").placeholder = loadedName ? "Type a message…" : "Load a model to start chatting…";
}

function scrollToBottom() {
  const m = $("messages");
  m.scrollTop = m.scrollHeight;
}

function clearMessages() {
  $("messages").innerHTML = "";
}

function addNote(text, kind) {
  const el = document.createElement("div");
  el.className = "note" + (kind ? " " + kind : "");
  el.textContent = text;
  $("messages").appendChild(el);
  scrollToBottom();
}

function appendBubble(role, text, metaText) {
  const row = document.createElement("div");
  row.className = "row " + role;
  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.textContent = text;
  row.appendChild(bubble);
  if (metaText) {
    const meta = document.createElement("div");
    meta.className = "bubble-meta";
    meta.textContent = metaText;
    row.appendChild(meta);
  }
  $("messages").appendChild(row);
  scrollToBottom();
  return row;
}

function formatSize(mb) {
  return mb >= 1024 ? (mb / 1024).toFixed(1) + " GB" : Math.round(mb) + " MB";
}

function formatParams(p) {
  return p >= 99.5 ? Math.round(p) + "M" : p.toFixed(1) + "M";
}

function readNumber(id, fallback, lo, hi, integer) {
  let v = parseFloat($(id).value);
  if (!isFinite(v)) v = fallback;
  v = Math.min(hi, Math.max(lo, v));
  return integer ? Math.round(v) : v;
}

// ---------------------------------------------------------------------------
// installed models list
// ---------------------------------------------------------------------------
async function refreshModels(selectName) {
  const sel = $("modelSelect");
  const keep = selectName || sel.value || loadedName;
  try {
    models = await invoke("list_models");
  } catch (err) {
    models = [];
    setImportMessage(String(err), "error");
  }
  sel.innerHTML = "";
  if (!models.length) {
    const o = document.createElement("option");
    o.value = "";
    o.textContent = "No models installed yet";
    sel.appendChild(o);
    updateControls();
    return;
  }
  for (const m of models) {
    const o = document.createElement("option");
    o.value = m.name;
    o.textContent = `${m.name} (${formatSize(m.size_mb)})`;
    sel.appendChild(o);
  }
  if (keep && models.some((m) => m.name === keep)) sel.value = keep;
  updateControls();
}

// ---------------------------------------------------------------------------
// import + load
// ---------------------------------------------------------------------------
async function importModel(rawPath) {
  if (busy || importing) return;
  const path = (rawPath || "").trim();
  if (!path) {
    setImportMessage("Enter a folder or .model file path first.", "error");
    $("pathInput").focus();
    return;
  }
  importing = true;
  hideCandidates();
  updateControls();
  setImportMessage("Looking for a .model file…", "info");
  let res;
  try {
    res = await invoke("import_model", { path });
  } catch (err) {
    importing = false;
    updateControls();
    setImportMessage(String(err), "error");
    return;
  }
  importing = false;
  if (!res.installed) {
    updateControls();
    setImportMessage(res.message || "Choose a .model file:", "info");
    showCandidates(res.candidates || [], "Choose one:");
    return;
  }
  $("pathInput").value = res.source || path;
  setImportMessage(res.message || `Installed ${res.name}.`, "ok");
  await refreshModels(res.name);
  await loadModel(res.name);
}

function showCandidates(paths, message) {
  const box = $("candidates");
  box.innerHTML = "";
  if (!paths.length) { box.classList.add("hidden"); return; }
  const label = document.createElement("span");
  label.className = "muted";
  label.textContent = message || "Choose one:";
  box.appendChild(label);
  for (const p of paths) {
    const b = document.createElement("button");
    b.className = "btn small";
    b.textContent = p.split(/[\\/]/).pop();
    b.title = p;
    b.addEventListener("click", () => {
      hideCandidates();
      importModel(p);
    });
    box.appendChild(b);
  }
  box.classList.remove("hidden");
}

function hideCandidates() {
  const box = $("candidates");
  box.innerHTML = "";
  box.classList.add("hidden");
}

async function loadModel(name) {
  if (!name || busy || importing) return;
  busy = true;
  loadedName = null;
  clearMessages();
  setStatus("loading", `Loading ${name}… (first load can take a few seconds)`);
  updateControls();
  try {
    const info = await invoke("start_chat", { name });
    loadedName = info.name;
    clearMessages();
    const kind = info.chat_tuned ? "chat-tuned" : "raw pretrained (not fine-tuned yet)";
    setStatus(
      "ready",
      `${info.name} · ${kind} · ~${formatParams(info.params_m)} params · ${String(info.device).toUpperCase()}`
    );
    addNote(`Loaded ${info.name} in ${info.load_seconds}s. Say hello!`);
    $("modelSelect").value = info.name;
  } catch (err) {
    loadedName = null;
    setStatus("error", `Could not load ${name}`);
    addNote(String(err), "error");
  }
  busy = false;
  updateControls();
  $("chatInput").focus();
}

// ---------------------------------------------------------------------------
// chat
// ---------------------------------------------------------------------------
async function sendMessage() {
  if (!loadedName || busy || importing) return;
  const input = $("chatInput");
  const text = input.value.trim();
  if (!text) return;
  input.value = "";
  appendBubble("user", text);

  const thinking = document.createElement("div");
  thinking.className = "row bot thinking";
  const tb = document.createElement("div");
  tb.className = "bubble";
  tb.textContent = "thinking…";
  thinking.appendChild(tb);
  $("messages").appendChild(thinking);
  scrollToBottom();

  busy = true;
  updateControls();
  try {
    const temp = readNumber("tempInput", 0.7, 0, 5, false);
    const maxNew = readNumber("maxInput", 160, 1, 2048, true);
    $("tempInput").value = temp;
    $("maxInput").value = maxNew;
    const r = await invoke("send_message", {
      text,
      temp,
      topK: 40,
      topP: 0.95,
      rep: 1.1,
      maxNew,
      seed: null,
    });
    thinking.remove();
    const answer = (r.text || "").trim() || "(empty answer)";
    const secs = Number(r.seconds || 0);
    const tps = secs > 0 ? r.tokens / secs : 0;
    appendBubble("bot", answer, `${r.tokens} tokens · ${secs.toFixed(1)}s · ${tps.toFixed(1)} tok/s`);
  } catch (err) {
    thinking.remove();
    appendBubble("bot error", String(err));
  }
  busy = false;
  updateControls();
  input.focus();
}

async function deleteSelected() {
  const name = $("modelSelect").value;
  if (!name || busy || importing) return;
  if (!confirm(`Delete ${name} from the app model folder?`)) return;
  try {
    await invoke("delete_model", { name });
    const wasLoaded = loadedName === name;
    if (wasLoaded) {
      loadedName = null;
      setStatus("", "No model loaded");
      clearMessages();
    }
    await refreshModels();
    if (wasLoaded) addNote(`Deleted ${name}.`);
    if (!models.length) {
      addNote("No models installed. Drop the folder with a .model file above to add one.");
    }
  } catch (err) {
    setImportMessage(String(err), "error");
  }
  updateControls();
}

// ---------------------------------------------------------------------------
// drag & drop
// ---------------------------------------------------------------------------
function setupDragDrop() {
  const overlay = $("dropOverlay");
  const zone = $("dropZone");
  const show = () => { overlay.classList.add("active"); zone.classList.add("over"); };
  const hide = () => { overlay.classList.remove("active"); zone.classList.remove("over"); };
  const onDrop = (paths) => {
    hide();
    if (paths && paths.length) importModel(paths[0]);
  };
  try {
    const wv =
      window.__TAURI__.webview && typeof window.__TAURI__.webview.getCurrentWebview === "function"
        ? window.__TAURI__.webview.getCurrentWebview()
        : null;
    if (wv && typeof wv.onDragDropEvent === "function") {
      const maybe = wv.onDragDropEvent((event) => {
        const p = event.payload || {};
        if (p.type === "enter" || p.type === "over") show();
        else if (p.type === "leave") hide();
        else if (p.type === "drop") onDrop(p.paths);
      });
      if (maybe && typeof maybe.catch === "function") {
        maybe.catch((err) => console.error("drag-drop listener failed:", err));
      }
      return;
    }
    // Fallback: raw Tauri drag events
    if (window.__TAURI__.event && typeof window.__TAURI__.event.listen === "function") {
      const listen = window.__TAURI__.event.listen;
      listen("tauri://drag-enter", show);
      listen("tauri://drag-over", show);
      listen("tauri://drag-leave", hide);
      listen("tauri://drag-drop", (e) => onDrop((e.payload || {}).paths));
    }
  } catch (err) {
    console.error("drag-drop setup failed:", err);
  }
}

// ---------------------------------------------------------------------------
// events + init
// ---------------------------------------------------------------------------
function bindEvents() {
  $("pickFolderBtn").addEventListener("click", async () => {
    if (busy || importing) return;
    try {
      const p = await invoke("pick_folder");
      if (p) { $("pathInput").value = p; await importModel(p); }
    } catch (err) {
      setImportMessage(String(err), "error");
    }
  });
  $("pickFileBtn").addEventListener("click", async () => {
    if (busy || importing) return;
    try {
      const p = await invoke("pick_model_file");
      if (p) { $("pathInput").value = p; await importModel(p); }
    } catch (err) {
      setImportMessage(String(err), "error");
    }
  });
  $("usePathBtn").addEventListener("click", () => importModel($("pathInput").value));
  $("pathInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter") { e.preventDefault(); importModel($("pathInput").value); }
  });
  $("dropZone").addEventListener("click", () => $("pathInput").focus());

  $("loadBtn").addEventListener("click", () => loadModel($("modelSelect").value));
  $("deleteBtn").addEventListener("click", deleteSelected);
  $("modelSelect").addEventListener("change", updateControls);

  $("sendBtn").addEventListener("click", sendMessage);
  $("chatInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter") { e.preventDefault(); sendMessage(); }
  });
  $("clearBtn").addEventListener("click", () => {
    clearMessages();
    if (loadedName) addNote("Chat cleared.");
  });

  $("openDirBtn").addEventListener("click", async () => {
    try {
      const d = await invoke("open_models_dir");
      if (d) $("modelsDir").textContent = d;
    } catch (err) {
      setImportMessage(String(err), "error");
    }
  });
}

async function init() {
  if (!window.__TAURI__ || !window.__TAURI__.core) {
    addNote("Tauri API not available. Start the app with `npm run tauri dev` or the built exe.", "error");
    return;
  }
  invoke = window.__TAURI__.core.invoke;
  bindEvents();
  setupDragDrop();
  try {
    $("modelsDir").textContent = await invoke("get_models_dir");
  } catch (err) {
    $("modelsDir").textContent = "(unknown)";
  }
  await refreshModels();
  if (!models.length) {
    addNote(
      "Drop the folder that contains your .model file above (for example vslm.model), or choose it.\n" +
      "The app copies the .model into its own folder and runs it."
    );
  } else {
    addNote('Pick an installed model above and press "Load & chat", or drop a new folder to add one.');
  }
  updateControls();
}

document.addEventListener("DOMContentLoaded", init);
