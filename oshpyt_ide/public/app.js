const state = {
  files: [],
  activePath: null,
  savedContent: "",
  dirty: false,
  errorLine: null,
  lastAiCode: "",
  lastInteractionId: null,
  authToken: sessionStorage.getItem("oshpyt_token") ?? "",
  generatedItems: [],
  previewFilter: "all",
  selectedPreviewId: null,
  previewVisible: false,
};

const el = {
  fileTree: document.getElementById("file-tree"),
  activePill: document.getElementById("active-file-pill"),
  editor: document.getElementById("code-editor"),
  highlight: document.getElementById("highlight-layer"),
  gutter: document.getElementById("gutter"),
  cursorPos: document.getElementById("cursor-pos"),
  syntaxStatus: document.getElementById("syntax-status"),
  tokenCount: document.getElementById("token-count"),
  consoleOut: document.getElementById("console-output"),
  problemsList: document.getElementById("problems-list"),
  problemBadge: document.getElementById("problem-badge"),
  tokensView: document.getElementById("tokens-view"),
  astView: document.getElementById("ast-view"),
  preloadInput: document.getElementById("preload-input"),
  stdinInput: document.getElementById("stdin-input"),
  llmPanel: document.getElementById("llm-panel"),
  modelMeta: document.getElementById("model-meta"),
  aiMeta: document.getElementById("ai-meta"),
  aiProvider: document.getElementById("ai-provider"),
  aiMode: document.getElementById("ai-mode"),
  aiPrompt: document.getElementById("ai-prompt"),
  aiOutput: document.getElementById("ai-output"),
  aiMediaPreview: document.getElementById("ai-media-preview"),
  aiSessionMeta: document.getElementById("ai-session-meta"),
  btnAiReset: document.getElementById("btn-ai-reset"),
  btnAiInsert: document.getElementById("btn-ai-insert"),
  editorWorkspace: document.getElementById("editor-workspace"),
  previewWorkspace: document.getElementById("preview-workspace"),
  previewCountBadge: document.getElementById("preview-count-badge"),
  previewList: document.getElementById("preview-list"),
  previewStageTitle: document.getElementById("preview-stage-title"),
  previewStageActions: document.getElementById("preview-stage-actions"),
  previewFileTabs: document.getElementById("preview-file-tabs"),
  previewStage: document.getElementById("preview-stage"),
  btnPreviewStudio: document.getElementById("btn-preview-studio"),
  llmPrompt: document.getElementById("llm-prompt"),
  llmTemp: document.getElementById("llm-temp"),
  llmTopK: document.getElementById("llm-topk"),
  llmTopP: document.getElementById("llm-topp"),
  llmRepPen: document.getElementById("llm-reppen"),
  llmMaxTokens: document.getElementById("llm-maxtokens"),
  llmOutput: document.getElementById("llm-output"),
  trainCorpus: document.getElementById("train-corpus"),
  trainVocab: document.getElementById("train-vocab"),
  trainCtx: document.getElementById("train-ctx"),
  trainWidth: document.getElementById("train-width"),
  trainHeads: document.getElementById("train-heads"),
  trainLayers: document.getElementById("train-layers"),
  trainFfn: document.getElementById("train-ffn"),
  trainAct: document.getElementById("train-act"),
  trainValSplit: document.getElementById("train-valsplit"),
  trainDropout: document.getElementById("train-dropout"),
  trainCosineLr: document.getElementById("train-cosinelr"),
  trainEpochs: document.getElementById("train-epochs"),
  trainLr: document.getElementById("train-lr"),
  trainSftMask: document.getElementById("train-sftmask"),
  trainInitExisting: document.getElementById("train-initexisting"),
  trainLog: document.getElementById("train-log"),
  lossChart: document.getElementById("loss-chart"),
  refModal: document.getElementById("ref-modal"),
  authModal: document.getElementById("auth-modal"),
  authForm: document.getElementById("auth-form"),
  authTokenInput: document.getElementById("auth-token-input"),
  authErrorMsg: document.getElementById("auth-error-msg"),
};

const KEYWORDS = new Set([
  "Import", "Constant", "Global", "Create", "Set", "Define", "Returns",
  "Call", "When", "then", "Otherwise", "While", "Repeat", "times",
  "Break", "Continue", "Return", "Fail", "Log", "as", "to", "is",
  "and", "or", "not", "true", "false"
]);

const TYPES = new Set([
  "Number", "String", "Boolean", "List", "Dict", "Map", "Tensor",
  "Matrix", "NDArray", "Tokenizer", "Optimizer", "Model", "DataLoader",
  "Batch", "Device", "Stream"
]);

const BUILTINS = new Set([
  "Print", "Push", "Length", "Get", "Pop", "ToString", "ToNumber", "TypeOf",
  "Input", "Exp", "Sqrt", "Pow", "Abs", "Floor", "Sin", "Cos", "Slice",
  "Split", "Join", "Contains", "CharCode", "Keys", "ReadFile", "WriteFile",
  "FileExists", "TensorAllocate", "TensorFromList", "TensorToList",
  "TensorMatmul", "TensorAdd", "TensorSub", "TensorMul", "TensorScale",
  "TensorRelu", "TensorGelu", "TensorSoftmax", "TensorDestroy", "LoadModel",
  "TrainModel", "GenerateText", "TokenizeText", "DecodeTokens", "TopKSample",
  "ModelInfo", "DestroyModel", "IO", "Tokenizer", "DataLoader", "Transformer",
  "Loss", "Grad", "Optimizer"
]);

function escapeHtml(text) {
  return text
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

function highlightOshpyt(source) {
  const tokenRegex = /(--[^\n]*)|("(?:\\.|[^"\\\n])*")|(\b\d+(?:\.\d+)?\b)|(\b[A-Za-z_][A-Za-z0-9_]*\b)/g;
  let result = "";
  let lastIndex = 0;

  for (const match of source.matchAll(tokenRegex)) {
    const idx = match.index ?? 0;
    if (idx > lastIndex) {
      result += escapeHtml(source.slice(lastIndex, idx));
    }

    const [full, comment, str, num, ident] = match;
    if (comment) {
      result += `<span class="tok-comment">${escapeHtml(comment)}</span>`;
    } else if (str) {
      result += `<span class="tok-string">${escapeHtml(str)}</span>`;
    } else if (num) {
      result += `<span class="tok-number">${escapeHtml(num)}</span>`;
    } else if (ident) {
      if (KEYWORDS.has(ident)) {
        result += `<span class="tok-kw">${escapeHtml(ident)}</span>`;
      } else if (TYPES.has(ident)) {
        result += `<span class="tok-type">${escapeHtml(ident)}</span>`;
      } else if (BUILTINS.has(ident)) {
        result += `<span class="tok-builtin">${escapeHtml(ident)}</span>`;
      } else {
        result += escapeHtml(ident);
      }
    }

    lastIndex = idx + full.length;
  }

  if (lastIndex < source.length) {
    result += escapeHtml(source.slice(lastIndex));
  }

  // Trailing newline keeps highlight-layer height aligned with textarea
  return result + (source.endsWith("\n") ? " " : "");
}

function renderEditorChrome() {
  const text = el.editor.value;
  el.highlight.innerHTML = highlightOshpyt(text);

  const lineCount = text.split("\n").length;
  const linesHtml = [];
  for (let i = 1; i <= lineCount; i++) {
    if (state.errorLine === i) {
      linesHtml.push(`<span class="err-ln">${i}</span>`);
    } else {
      linesHtml.push(String(i));
    }
  }
  el.gutter.innerHTML = linesHtml.join("\n");
  updateCursorStatus();
  updateActivePill();
}

function updateCursorStatus() {
  const upToCaret = el.editor.value.slice(0, el.editor.selectionStart);
  const lines = upToCaret.split("\n");
  el.cursorPos.textContent = `Ln ${lines.length}, Col ${lines[lines.length - 1].length + 1}`;
}

function updateActivePill() {
  const name = state.activePath ?? "scratch.oshpyt";
  el.activePill.textContent = state.dirty ? `${name} ●` : name;
}

function switchTab(tabName) {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.tab === tabName);
  });
  document.querySelectorAll(".tab-panel").forEach((panel) => {
    panel.classList.toggle("active", panel.id === `tab-${tabName}`);
  });
}

async function apiJson(url, options = {}) {
  const authHeaders = state.authToken
    ? { Authorization: `Bearer ${state.authToken}` }
    : {};
  const res = await fetch(url, {
    credentials: "same-origin",
    headers: {
      "Content-Type": "application/json",
      ...authHeaders,
      ...(options.headers ?? {}),
    },
    ...options,
  });
  if (res.status === 401 && el.authModal && !el.authModal.open) {
    el.authModal.showModal();
  }
  const data = await res.json();
  if (!res.ok && !data.error) {
    throw new Error(`HTTP ${res.status}`);
  }
  return data;
}

async function loadFileTree() {
  const data = await apiJson("/api/files");
  state.files = data.files ?? [];
  renderFileTree();
}

function renderFileTree() {
  const groups = {
    examples: "Examples",
    modules: "Modules",
    tests: "Tests",
    data: "Data",
  };
  el.fileTree.innerHTML = "";

  for (const [cat, label] of Object.entries(groups)) {
    const items = state.files.filter((f) => f.category === cat);
    if (items.length === 0) continue;

    const header = document.createElement("div");
    header.className = "tree-group";
    header.textContent = label;
    el.fileTree.appendChild(header);

    for (const file of items) {
      const row = document.createElement("div");
      row.className = `tree-item${state.activePath === file.path ? " active" : ""}`;

      const nameSpan = document.createElement("span");
      nameSpan.textContent = file.name;
      row.appendChild(nameSpan);

      if (file.path.startsWith("oshpyt_language/") && file.path.endsWith(".oshpyt")) {
        const del = document.createElement("button");
        del.className = "tree-delete";
        del.textContent = "×";
        del.title = "Delete file";
        del.addEventListener("click", async (ev) => {
          ev.stopPropagation();
          if (!confirm(`Delete ${file.path}?`)) return;
          await apiJson(`/api/file?path=${encodeURIComponent(file.path)}`, {
            method: "DELETE",
          });
          if (state.activePath === file.path) {
            state.activePath = null;
          }
          await loadFileTree();
        });
        row.appendChild(del);
      }

      row.addEventListener("click", () => openFile(file.path));
      el.fileTree.appendChild(row);
    }
  }
}

async function openFile(relPath) {
  const data = await apiJson(`/api/file?path=${encodeURIComponent(relPath)}`);
  state.activePath = relPath;
  state.savedContent = data.content;
  state.dirty = false;
  state.errorLine = null;
  el.editor.value = data.content;

  if (relPath.endsWith("tokenizer_tests.oshpyt")) {
    el.preloadInput.value = "oshpyt_language/tokenizer.oshpyt";
  } else if (el.preloadInput.value === "oshpyt_language/tokenizer.oshpyt") {
    el.preloadInput.value = "";
  }

  renderFileTree();
  renderEditorChrome();

  if (relPath.endsWith(".oshpyt")) {
    await checkSyntax();
  } else {
    el.syntaxStatus.textContent = "Text file";
    el.syntaxStatus.className = "";
  }
}

async function saveActiveFile() {
  let targetPath = state.activePath;
  if (!targetPath) {
    targetPath = prompt("Save as (under oshpyt_language/):", "oshpyt_language/examples/my_script.oshpyt");
    if (!targetPath) return false;
  }

  const res = await apiJson("/api/file", {
    method: "PUT",
    body: JSON.stringify({ path: targetPath, content: el.editor.value }),
  });

  if (res.error) {
    el.consoleOut.textContent = `Save error: ${res.error}`;
    return false;
  }

  state.activePath = res.file.path;
  state.savedContent = el.editor.value;
  state.dirty = false;
  await loadFileTree();
  renderEditorChrome();
  return true;
}

async function checkSyntax() {
  if (state.activePath && !state.activePath.endsWith(".oshpyt")) {
    return;
  }

  const res = await apiJson("/api/check", {
    method: "POST",
    body: JSON.stringify({ source: el.editor.value }),
  });

  el.tokenCount.textContent = `${res.tokenCount ?? 0} tokens`;

  if (res.ok) {
    state.errorLine = null;
    el.syntaxStatus.textContent = "Syntax OK";
    el.syntaxStatus.className = "status-ok";
    el.problemBadge.classList.add("hidden");
    el.problemsList.textContent = "No syntax or runtime problems.";
    el.tokensView.textContent = (res.tokens ?? [])
      .slice(0, 250)
      .map((t) => `${t.line}:${t.col}  ${t.type.padEnd(10)} ${JSON.stringify(t.value)}`)
      .join("\n");
    el.astView.textContent = JSON.stringify(res.ast, null, 2);
  } else {
    showDiagnostic(res.error);
  }

  renderEditorChrome();
  return res.ok;
}

function showDiagnostic(err) {
  state.errorLine = err.line ?? 1;
  el.syntaxStatus.textContent = `${err.phase} error @ ${err.line}:${err.col}`;
  el.syntaxStatus.className = "status-err";
  el.problemBadge.textContent = "1";
  el.problemBadge.classList.remove("hidden");

  el.problemsList.innerHTML = "";
  const row = document.createElement("div");
  row.className = "problem-row";
  row.textContent = `[${err.phase}] Line ${err.line}:${err.col} — ${err.message}`;
  row.addEventListener("click", () => jumpToLine(err.line));
  el.problemsList.appendChild(row);
}

function jumpToLine(lineNum) {
  const lines = el.editor.value.split("\n");
  let offset = 0;
  for (let i = 0; i < Math.min(lineNum - 1, lines.length); i++) {
    offset += lines[i].length + 1;
  }
  el.editor.focus();
  el.editor.setSelectionRange(offset, offset);
  updateCursorStatus();
}

async function runCurrentProgram() {
  switchTab("console");
  el.consoleOut.textContent = "Running...";

  const preloadFiles = el.preloadInput.value
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);

  const stdinLines = el.stdinInput.value
    ? el.stdinInput.value.split("|")
    : [];

  const res = await apiJson("/api/run", {
    method: "POST",
    body: JSON.stringify({
      source: el.editor.value,
      filePath: state.activePath ?? undefined,
      preloadFiles,
      stdinLines,
    }),
  });

  if (res.ok) {
    state.errorLine = null;
    el.syntaxStatus.textContent = `Ran in ${res.durationMs}ms`;
    el.syntaxStatus.className = "status-ok";
    el.problemBadge.classList.add("hidden");
    const lines = res.output.length > 0 ? res.output.join("\n") : "(no output)";
    el.consoleOut.textContent = `${lines}\n\n[Finished in ${res.durationMs}ms]`;
  } else {
    showDiagnostic(res.error);
    const prior = res.output?.length ? res.output.join("\n") + "\n\n" : "";
    el.consoleOut.textContent = `${prior}ERROR (${res.error.phase} ${res.error.line}:${res.error.col}): ${res.error.message}`;
  }
  renderEditorChrome();
  await refreshGeneratedGallery();
}

async function refreshModelStatus() {
  const status = await apiJson("/api/model/status");

  if (Array.isArray(status.corpora) && status.corpora.length > 0) {
    const prev = el.trainCorpus.value;
    el.trainCorpus.innerHTML = "";
    for (const cPath of status.corpora) {
      const opt = document.createElement("option");
      opt.value = cPath;
      opt.textContent = cPath;
      el.trainCorpus.appendChild(opt);
    }
    if (status.corpora.includes(prev)) {
      el.trainCorpus.value = prev;
    } else if (status.corpora.includes("data/train.txt")) {
      el.trainCorpus.value = "data/train.txt";
    }
  }

  if (!status.available) {
    el.modelMeta.textContent = "No checkpoint found. Click Start Training to train on the selected corpus.";
    return;
  }
  const c = status.config;
  const t = status.tokenizer;
  el.modelMeta.innerHTML = [
    `vocabSize: <b>${c.vocabSize}</b> (${t.mode}, ${t.merges} merges)`,
    `contextLength: <b>${c.contextLength}</b> | width: <b>${c.embeddingWidth}</b>`,
    `layers: <b>${c.layerCount}</b> | heads: <b>${c.attentionHeads}</b> | ffn: <b>${c.feedForwardWidth}</b> | act: <b>${c.activation}</b>`,
  ].join("<br/>");
}

async function refreshAiStatus() {
  const st = await apiJson("/api/ai/status");
  if (st.error) {
    el.aiMeta.textContent = `AI status error: ${st.error}`;
    return;
  }
  el.aiMeta.innerHTML = [
    `active: <b>${st.activeProvider}</b> | gemini: <b>${st.geminiConfigured ? "ready" : "unset"}</b> | openai: <b>${st.openaiConfigured ? "ready" : "unset"}</b>`,
    `local checkpoint: <b>${st.localModelReady ? "ready" : "missing"}</b> | ollama: <b>${st.ollamaUrl}</b>`,
  ].join("<br/>");
}

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function setPreviewMode(visible) {
  state.previewVisible = visible;
  el.editorWorkspace.classList.toggle("hidden", visible);
  el.previewWorkspace.classList.toggle("hidden", !visible);
  el.btnPreviewStudio.classList.toggle("active", visible);
  if (visible) {
    renderPreviewStage();
  }
}

async function renderAppFileSource(baseUrl, relFile) {
  el.previewStage.innerHTML = "";
  const pre = document.createElement("pre");
  pre.className = "preview-code-view";
  pre.textContent = "Loading file...";
  el.previewStage.appendChild(pre);
  const res = await fetch(`${baseUrl}/${relFile}`);
  pre.textContent = res.ok ? await res.text() : `Failed to load ${relFile} (${res.status})`;
}

async function renderPreviewStage() {
  el.previewStage.innerHTML = "";
  el.previewStageActions.innerHTML = "";
  el.previewFileTabs.innerHTML = "";
  el.previewFileTabs.classList.add("hidden");

  const item = state.generatedItems.find((x) => x.id === state.selectedPreviewId);
  if (!item) {
    el.previewStageTitle.textContent = "Select an item on the left to preview";
    const empty = document.createElement("div");
    empty.className = "preview-empty";
    empty.textContent =
      "Create an app, image, or video via AI Assistant (or run an .oshpyt script writing to generated/) to preview it here.";
    el.previewStage.appendChild(empty);
    return;
  }

  el.previewStageTitle.textContent = `${item.name} (${item.kind.toUpperCase()}, ${formatBytes(item.size)})`;

  const openLink = document.createElement("a");
  openLink.href = item.entryUrl || item.url;
  openLink.target = "_blank";
  openLink.rel = "noopener";
  openLink.className = "btn btn-secondary";
  openLink.textContent = "Open in New Tab";
  el.previewStageActions.appendChild(openLink);

  if (item.kind === "app") {
    const dlZip = document.createElement("a");
    dlZip.href = `/api/generated/download?path=${encodeURIComponent(item.path)}&format=zip`;
    dlZip.download = `${item.name}.zip`;
    dlZip.className = "btn btn-primary";
    dlZip.textContent = "Download .zip";
    el.previewStageActions.appendChild(dlZip);

    if (item.entryUrl) {
      const dlHtml = document.createElement("a");
      dlHtml.href = `/api/generated/download?path=${encodeURIComponent(item.path)}&format=html`;
      dlHtml.download = `${item.name}-standalone.html`;
      dlHtml.className = "btn btn-secondary";
      dlHtml.textContent = "Download .html";
      el.previewStageActions.appendChild(dlHtml);
    }
  } else {
    const dlFile = document.createElement("a");
    dlFile.href = `/api/generated/download?path=${encodeURIComponent(item.path)}`;
    dlFile.download = item.name;
    dlFile.className = "btn btn-primary";
    dlFile.textContent = "Download File";
    el.previewStageActions.appendChild(dlFile);
  }

  if (item.kind === "app") {
    const showLiveApp = () => {
      el.previewStage.innerHTML = "";
      if (!item.entryUrl) {
        const empty = document.createElement("div");
        empty.className = "preview-empty";
        empty.textContent = "This app folder does not have an HTML entrypoint.";
        el.previewStage.appendChild(empty);
        return;
      }
      const frame = document.createElement("iframe");
      frame.src = item.entryUrl;
      frame.title = `Live preview of ${item.name}`;
      frame.setAttribute("sandbox", "allow-scripts allow-forms");
      el.previewStage.appendChild(frame);
    };

    if (Array.isArray(item.files) && item.files.length > 0) {
      el.previewFileTabs.classList.remove("hidden");
      const liveBtn = document.createElement("button");
      liveBtn.type = "button";
      liveBtn.className = "preview-file-tab active";
      liveBtn.textContent = "Live App";
      liveBtn.addEventListener("click", () => {
        el.previewFileTabs.querySelectorAll(".preview-file-tab").forEach((b) => b.classList.remove("active"));
        liveBtn.classList.add("active");
        showLiveApp();
      });
      el.previewFileTabs.appendChild(liveBtn);

      for (const fileRel of item.files) {
        const fBtn = document.createElement("button");
        fBtn.type = "button";
        fBtn.className = "preview-file-tab";
        fBtn.textContent = fileRel;
        fBtn.addEventListener("click", async () => {
          el.previewFileTabs.querySelectorAll(".preview-file-tab").forEach((b) => b.classList.remove("active"));
          fBtn.classList.add("active");
          await renderAppFileSource(item.url, fileRel);
        });
        el.previewFileTabs.appendChild(fBtn);
      }
    }

    showLiveApp();
    return;
  }

  if (item.kind === "image") {
    const img = document.createElement("img");
    img.src = item.url;
    img.alt = `Generated image ${item.name}`;
    el.previewStage.appendChild(img);
    return;
  }

  if (item.kind === "video") {
    const video = document.createElement("video");
    video.src = item.url;
    video.controls = true;
    video.playsInline = true;
    video.preload = "metadata";
    el.previewStage.appendChild(video);
    return;
  }

  if (item.kind === "oshpyt" || item.kind === "file") {
    const res = await fetch(item.url);
    const codeText = res.ok ? await res.text() : `Failed to load ${item.name}`;
    if (item.kind === "oshpyt") {
      const loadBtn = document.createElement("button");
      loadBtn.type = "button";
      loadBtn.className = "btn btn-primary";
      loadBtn.textContent = "Copy to Editor";
      loadBtn.addEventListener("click", async () => {
        el.editor.value = codeText;
        state.dirty = el.editor.value !== state.savedContent;
        renderEditorChrome();
        setPreviewMode(false);
        await checkSyntax();
      });
      el.previewStageActions.appendChild(loadBtn);
    }
    const pre = document.createElement("pre");
    pre.className = "preview-code-view";
    pre.textContent = codeText;
    el.previewStage.appendChild(pre);
  }
}

function renderPreviewList() {
  el.previewList.innerHTML = "";
  const filtered = state.generatedItems.filter(
    (item) => state.previewFilter === "all" || item.kind === state.previewFilter
  );

  if (filtered.length === 0) {
    const empty = document.createElement("div");
    empty.className = "preview-empty";
    empty.textContent =
      state.generatedItems.length === 0
        ? "No created apps, images, or videos yet."
        : `No items match "${state.previewFilter}".`;
    el.previewList.appendChild(empty);
    renderPreviewStage();
    return;
  }

  if (!filtered.some((x) => x.id === state.selectedPreviewId)) {
    state.selectedPreviewId = filtered[0].id;
  }

  for (const item of filtered) {
    const row = document.createElement("div");
    row.className = `preview-item${item.id === state.selectedPreviewId ? " active" : ""}`;

    const selectBtn = document.createElement("button");
    selectBtn.type = "button";
    selectBtn.className = "preview-item-btn";

    const topRow = document.createElement("div");
    topRow.className = "preview-item-row";

    const badge = document.createElement("span");
    badge.className = `preview-kind ${item.kind}`;
    badge.textContent = item.kind;

    const nameSpan = document.createElement("span");
    nameSpan.className = "preview-name";
    nameSpan.textContent = item.name;

    topRow.appendChild(badge);
    topRow.appendChild(nameSpan);

    const meta = document.createElement("span");
    meta.className = "preview-meta";
    const fileInfo = item.files ? `${item.files.length} files · ` : "";
    meta.textContent = `${fileInfo}${formatBytes(item.size)}`;

    selectBtn.appendChild(topRow);
    selectBtn.appendChild(meta);
    selectBtn.addEventListener("click", () => {
      state.selectedPreviewId = item.id;
      renderPreviewList();
      renderPreviewStage();
    });

    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.className = "preview-del-btn";
    delBtn.setAttribute("aria-label", `Delete ${item.name}`);
    delBtn.textContent = "×";
    delBtn.addEventListener("click", async (e) => {
      e.stopPropagation();
      await apiJson(`/api/generated?path=${encodeURIComponent(item.path)}`, {
        method: "DELETE",
      });
      await refreshGeneratedGallery();
    });

    row.appendChild(selectBtn);
    row.appendChild(delBtn);
    el.previewList.appendChild(row);
  }

  renderPreviewStage();
}

async function refreshGeneratedGallery(selectWebPath) {
  const res = await apiJson("/api/generated");
  const items = Array.isArray(res.items) ? res.items : [];
  state.generatedItems = items;

  el.previewCountBadge.textContent = String(items.length);
  el.previewCountBadge.classList.toggle("hidden", items.length === 0);

  if (selectWebPath) {
    const match = items.find((i) => i.url === selectWebPath || i.entryUrl === selectWebPath);
    if (match) {
      state.selectedPreviewId = match.id;
    }
  }
  renderPreviewList();
}

async function runAiAssistant() {
  el.aiOutput.textContent = "Running AI Assistant...";
  el.aiMediaPreview.classList.add("hidden");
  el.aiMediaPreview.innerHTML = "";
  state.lastAiCode = "";
  el.btnAiInsert.disabled = true;

  const res = await apiJson("/api/ai/ask", {
    method: "POST",
    body: JSON.stringify({
      provider: el.aiProvider.value,
      mode: el.aiMode.value,
      prompt: el.aiPrompt.value,
      previousInteractionId:
        el.aiMode.value === "chat" ? state.lastInteractionId ?? undefined : undefined,
    }),
  });

  if (res.error) {
    el.aiOutput.textContent = `Error: ${res.error}`;
    return;
  }

  if (res.mode === "oshpyt") {
    state.lastAiCode = res.code;
    el.btnAiInsert.disabled = false;
    el.aiOutput.textContent =
      `[Verified OSHPYT v3.1 (${res.statements} stmts, attempt ${res.attempts}, ${res.provider}/${res.model})]\n\n${res.code}`;
    return;
  }

  if (res.mode === "image") {
    el.aiOutput.textContent = `Saved image (${res.bytes} bytes) via ${res.provider}/${res.model}\n${res.webPath}`;
    const img = document.createElement("img");
    img.src = res.webPath;
    img.alt = "Generated AI image";
    el.aiMediaPreview.appendChild(img);
    el.aiMediaPreview.classList.remove("hidden");
    await refreshGeneratedGallery(res.webPath);
    setPreviewMode(true);
    return;
  }

  if (res.mode === "video") {
    el.aiOutput.textContent = `Saved video (${res.bytes} bytes) via ${res.provider}/${res.model}\n${res.webPath}`;
    const vid = document.createElement("video");
    vid.src = res.webPath;
    vid.controls = true;
    el.aiMediaPreview.appendChild(vid);
    el.aiMediaPreview.classList.remove("hidden");
    await refreshGeneratedGallery(res.webPath);
    setPreviewMode(true);
    return;
  }

  if (res.mode === "app") {
    el.aiOutput.textContent = `${res.summary}\nFiles: ${res.files.join(", ")}`;
    const openBtn = document.createElement("button");
    openBtn.type = "button";
    openBtn.className = "btn btn-secondary";
    openBtn.textContent = "Open in Preview Studio";
    openBtn.addEventListener("click", async () => {
      await refreshGeneratedGallery(res.webPath);
      setPreviewMode(true);
    });
    el.aiMediaPreview.appendChild(openBtn);
    el.aiMediaPreview.classList.remove("hidden");
    await refreshGeneratedGallery(res.webPath);
    setPreviewMode(true);
    return;
  }

  if (res.interactionId) {
    state.lastInteractionId = res.interactionId;
    el.aiSessionMeta.textContent = `Turn ID: ${res.interactionId}`;
  }
  el.aiOutput.textContent = `[${res.provider}/${res.model}]\n${res.text}`;
}

async function generateText() {
  el.llmOutput.textContent = "Generating...";
  const res = await apiJson("/api/model/generate", {
    method: "POST",
    body: JSON.stringify({
      prompt: el.llmPrompt.value,
      temperature: Number(el.llmTemp.value),
      topK: Number(el.llmTopK.value),
      topP: el.llmTopP ? Number(el.llmTopP.value) : 0.9,
      repetitionPenalty: el.llmRepPen ? Number(el.llmRepPen.value) : 1.15,
      maxTokens: Number(el.llmMaxTokens.value),
    }),
  });

  if (res.error) {
    el.llmOutput.textContent = `Error: ${res.error}`;
    return;
  }
  el.llmOutput.textContent = `${res.fullText}\n\n[${res.durationMs}ms]`;
}

function renderLossChart(points) {
  if (points.length === 0) {
    el.lossChart.innerHTML = "";
    return;
  }
  const w = 260;
  const h = 72;
  const pad = 6;
  const allVals = points.flatMap((p) =>
    p.valLoss !== null && p.valLoss !== undefined ? [p.trainLoss, p.valLoss] : [p.trainLoss]
  );
  const minL = Math.min(...allVals);
  const maxL = Math.max(...allVals, minL + 0.01);

  const toCoords = (getter) =>
    points
      .map((p, idx) => {
        const val = getter(p);
        if (val === null || val === undefined) return null;
        const x = pad + (idx / Math.max(1, points.length - 1)) * (w - pad * 2);
        const y = h - pad - ((val - minL) / (maxL - minL)) * (h - pad * 2);
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .filter(Boolean);

  const trainCoords = toCoords((p) => p.trainLoss);
  const valCoords = toCoords((p) => p.valLoss);

  let svg = `<polyline fill="none" stroke="#4f8cff" stroke-width="2" points="${trainCoords.join(" ")}" />`;
  if (valCoords.length > 0) {
    svg += `<polyline fill="none" stroke="#3ddc97" stroke-width="2" points="${valCoords.join(" ")}" />`;
  }
  el.lossChart.innerHTML = svg;
}

async function startTraining() {
  const embeddingWidth = Number(el.trainWidth.value);
  const attentionHeads = Number(el.trainHeads.value);
  if (embeddingWidth % attentionHeads !== 0) {
    el.trainLog.textContent = `Error: Width (${embeddingWidth}) must be divisible by Heads (${attentionHeads}).`;
    return;
  }

  const payloadBody = {
    corpusPath: el.trainCorpus.value,
    sftMasking: el.trainSftMask ? Boolean(el.trainSftMask.checked) : false,
    continueFromCheckpoint: el.trainInitExisting ? Boolean(el.trainInitExisting.checked) : false,
    vocabSize: Number(el.trainVocab.value),
    contextLength: Number(el.trainCtx.value),
    embeddingWidth,
    attentionHeads,
    layerCount: Number(el.trainLayers.value),
    feedForwardWidth: Number(el.trainFfn.value),
    activation: el.trainAct.value,
    validationSplit: Number(el.trainValSplit.value),
    dropout: el.trainDropout ? Number(el.trainDropout.value) : 0.1,
    cosineLr: el.trainCosineLr ? Boolean(el.trainCosineLr.checked) : true,
    epochs: Number(el.trainEpochs.value),
    learningRate: Number(el.trainLr.value),
  };

  el.trainLog.textContent = `Starting training on ${payloadBody.corpusPath}...\n`;
  el.lossChart.innerHTML = "";

  const points = [];
  const res = await fetch("/api/model/train", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "text/event-stream",
    },
    body: JSON.stringify(payloadBody),
  });

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const chunks = buffer.split("\n\n");
    buffer = chunks.pop() ?? "";

    for (const chunk of chunks) {
      const lines = chunk.split("\n");
      const evLine = lines.find((l) => l.startsWith("event: "));
      const dataLine = lines.find((l) => l.startsWith("data: "));
      if (!evLine || !dataLine) continue;

      const evName = evLine.slice(7).trim();
      const payload = JSON.parse(dataLine.slice(6));

      if (evName === "start") {
        el.trainLog.textContent +=
          `Vocab=${payload.config.vocabSize} (${payload.merges} merges) | ` +
          `seq train=${payload.trainSequences} / val=${payload.valSequences}\n`;
      } else if (evName === "epoch") {
        points.push(payload);
        renderLossChart(points);
        const valText =
          payload.valLoss !== null
            ? ` | val: ${payload.valLoss.toFixed(4)} (ppl ${payload.valPerplexity.toFixed(2)})${payload.isBest ? " *" : ""}`
            : "";
        el.trainLog.textContent +=
          `Ep ${payload.epoch}/${payload.totalEpochs} — train: ${payload.trainLoss.toFixed(4)} (ppl ${payload.trainPerplexity.toFixed(2)})${valText}\n`;
        el.trainLog.scrollTop = el.trainLog.scrollHeight;
      } else if (evName === "done") {
        const bestText =
          payload.bestValLoss !== null
            ? ` | best val: ${payload.bestValLoss.toFixed(4)} (ppl ${payload.bestValPerplexity.toFixed(2)})`
            : "";
        el.trainLog.textContent +=
          `\nDone in ${(payload.durationMs / 1000).toFixed(1)}s — final train ppl: ${payload.finalPerplexity.toFixed(2)}${bestText}`;
        await refreshModelStatus();
      } else if (evName === "error") {
        el.trainLog.textContent += `\nError: ${payload.error}`;
      }
    }
  }
}

// Event Listeners
el.editor.addEventListener("input", () => {
  state.dirty = el.editor.value !== state.savedContent;
  renderEditorChrome();
});

el.editor.addEventListener("scroll", () => {
  el.highlight.scrollTop = el.editor.scrollTop;
  el.highlight.scrollLeft = el.editor.scrollLeft;
  el.gutter.scrollTop = el.editor.scrollTop;
});

el.editor.addEventListener("click", updateCursorStatus);
el.editor.addEventListener("keyup", updateCursorStatus);

el.editor.addEventListener("keydown", async (e) => {
  if (e.key === "Tab") {
    e.preventDefault();
    const start = el.editor.selectionStart;
    const end = el.editor.selectionEnd;
    el.editor.value = el.editor.value.slice(0, start) + "  " + el.editor.value.slice(end);
    el.editor.selectionStart = el.editor.selectionEnd = start + 2;
    state.dirty = el.editor.value !== state.savedContent;
    renderEditorChrome();
    return;
  }

  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s") {
    e.preventDefault();
    await saveActiveFile();
  } else if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
    e.preventDefault();
    await runCurrentProgram();
  } else if ((e.ctrlKey || e.metaKey) && e.shiftKey && e.key.toLowerCase() === "c") {
    e.preventDefault();
    await checkSyntax();
  }
});

document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => switchTab(btn.dataset.tab));
});

document.getElementById("btn-check").addEventListener("click", checkSyntax);
document.getElementById("btn-save").addEventListener("click", saveActiveFile);
document.getElementById("btn-run").addEventListener("click", runCurrentProgram);
document.getElementById("btn-clear-console").addEventListener("click", () => {
  el.consoleOut.textContent = "";
});
document.getElementById("btn-refresh-model").addEventListener("click", async () => {
  await refreshModelStatus();
  await refreshAiStatus();
});
document.getElementById("btn-ai-run").addEventListener("click", runAiAssistant);
el.btnAiInsert.addEventListener("click", async () => {
  if (!state.lastAiCode) return;
  el.editor.value = state.lastAiCode;
  state.dirty = el.editor.value !== state.savedContent;
  renderEditorChrome();
  await checkSyntax();
});
document.getElementById("btn-generate").addEventListener("click", generateText);
document.getElementById("btn-train").addEventListener("click", startTraining);

document.getElementById("btn-new-file").addEventListener("click", async () => {
  const rel = prompt("New file path:", "oshpyt_language/examples/untitled.oshpyt");
  if (!rel) return;
  const starter = `-- New OSHPYT v3.1 Program\n\nLog "Hello from OSHPYT Studio!";\n`;
  await apiJson("/api/file", {
    method: "PUT",
    body: JSON.stringify({ path: rel, content: starter }),
  });
  await loadFileTree();
  await openFile(rel);
});

el.btnAiReset.addEventListener("click", () => {
  state.lastInteractionId = null;
  el.aiSessionMeta.textContent = "Turn: new session";
});

el.aiProvider.addEventListener("change", () => {
  state.lastInteractionId = null;
  el.aiSessionMeta.textContent = "Turn: new session";
});

const toggleLlmBtn = document.getElementById("btn-toggle-llm");
toggleLlmBtn.addEventListener("click", () => {
  el.llmPanel.classList.toggle("hidden");
  toggleLlmBtn.classList.toggle("active");
});

el.btnPreviewStudio.addEventListener("click", async () => {
  const nextVisible = !state.previewVisible;
  if (nextVisible) {
    await refreshGeneratedGallery();
  }
  setPreviewMode(nextVisible);
});

document.getElementById("btn-back-code").addEventListener("click", () => {
  setPreviewMode(false);
});

document.getElementById("btn-refresh-preview").addEventListener("click", async () => {
  await refreshGeneratedGallery();
});

document.querySelectorAll(".filter-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".filter-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.previewFilter = btn.dataset.filter || "all";
    renderPreviewList();
  });
});

document.getElementById("btn-toggle-ref").addEventListener("click", () => {
  el.refModal.classList.remove("hidden");
});
document.getElementById("btn-close-ref").addEventListener("click", () => {
  el.refModal.classList.add("hidden");
});
el.refModal.addEventListener("click", (e) => {
  if (e.target === el.refModal) el.refModal.classList.add("hidden");
});

el.authForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  el.authErrorMsg.classList.add("hidden");
  const candidate = el.authTokenInput.value.trim();
  if (!candidate) return;

  const res = await fetch("/api/auth/login", {
    method: "POST",
    credentials: "same-origin",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ token: candidate }),
  });

  if (!res.ok) {
    el.authErrorMsg.textContent = "Invalid access token.";
    el.authErrorMsg.classList.remove("hidden");
    return;
  }

  state.authToken = candidate;
  sessionStorage.setItem("oshpyt_token", candidate);
  el.authTokenInput.value = "";
  el.authModal.close();
  await boot();
});

// Boot
async function boot() {
  const health = await apiJson("/api/health");
  if (health.publicMode === "api-only") {
    el.consoleOut.textContent =
      "Running in public API-only mode (OSHPYT_PUBLIC_MODE=api-only): workspace editing and code execution are locked, while AI Assistant, Interactions API, and Preview Studio remain active.";
    await refreshModelStatus();
    await refreshAiStatus();
    await refreshGeneratedGallery();
    renderEditorChrome();
    return;
  }

  await loadFileTree();
  await refreshModelStatus();
  await refreshAiStatus();
  await refreshGeneratedGallery();

  const preferred =
    state.files.find((f) => f.path.endsWith("v31_llm_demo.oshpyt")) ??
    state.files.find((f) => f.path.endsWith(".oshpyt"));

  if (preferred) {
    await openFile(preferred.path);
  } else {
    renderEditorChrome();
  }
}

void boot();
