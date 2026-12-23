const form = document.querySelector("#inference-form");
const fileInput = document.querySelector("#subtitle-file");
const fileLabel = document.querySelector("#file-label");
const dropZone = document.querySelector("#drop-zone");
const fileModeButton = document.querySelector("#file-mode-button");
const pasteModeButton = document.querySelector("#paste-mode-button");
const fileSourcePanel = document.querySelector("#file-source-panel");
const pasteSourcePanel = document.querySelector("#paste-source-panel");
const subtitleText = document.querySelector("#subtitle-text");
const pasteCount = document.querySelector("#paste-count");
const loadSampleButton = document.querySelector("#load-sample-button");
const runtimeStatus = document.querySelector("#runtime-status");
const runtimePulse = document.querySelector(".pulse");
const progressPanel = document.querySelector("#progress-panel");
const progressTitle = document.querySelector("#progress-title");
const progressMessage = document.querySelector("#progress-message");
const progressCount = document.querySelector("#progress-count");
const progressBar = document.querySelector("#progress-bar");
const errorMessage = document.querySelector("#error-message");
const resultPanel = document.querySelector("#result-panel");
const resultText = document.querySelector("#result-text");
const submitButton = document.querySelector("#submit-button");
const cancelButton = document.querySelector("#cancel-button");
let activeJobId = null;
let eventSource = null;
let inputMode = "file";

function setInputMode(mode) {
  inputMode = mode;
  const pasteMode = mode === "paste";
  fileSourcePanel.classList.toggle("hidden", pasteMode);
  pasteSourcePanel.classList.toggle("hidden", !pasteMode);
  fileInput.disabled = pasteMode;
  fileInput.required = !pasteMode;
  subtitleText.disabled = !pasteMode;
  subtitleText.required = pasteMode;
  fileModeButton.classList.toggle("active", !pasteMode);
  pasteModeButton.classList.toggle("active", pasteMode);
  fileModeButton.setAttribute("aria-selected", String(!pasteMode));
  pasteModeButton.setAttribute("aria-selected", String(pasteMode));
}

function updatePasteCount() {
  const characters = subtitleText.value.length;
  const byteCount = new TextEncoder().encode(subtitleText.value).length;
  pasteCount.textContent = `${characters.toLocaleString()} 字元 · ${byteCount.toLocaleString()} / 10 MiB`;
}

async function checkRuntime() {
  try {
    const response = await fetch("/health");
    const state = await response.json();
    if (response.ok && state.llama === "ok") {
      runtimeStatus.textContent = "推論服務就緒";
      runtimePulse.classList.add("ready");
    } else {
      runtimeStatus.textContent = "等待模型服務啟動";
    }
  } catch {
    runtimeStatus.textContent = "無法連線到服務";
  }
}

fileInput.addEventListener("change", () => {
  fileLabel.textContent = fileInput.files?.[0]?.name || "選擇或拖曳字幕檔到這裡";
});
fileModeButton.addEventListener("click", () => setInputMode("file"));
pasteModeButton.addEventListener("click", () => setInputMode("paste"));
subtitleText.addEventListener("input", updatePasteCount);
loadSampleButton.addEventListener("click", async () => {
  loadSampleButton.disabled = true;
  try {
    const response = await fetch("/static/test.txt");
    if (!response.ok) throw new Error("無法載入測試字幕");
    subtitleText.value = await response.text();
    updatePasteCount();
    setInputMode("paste");
    subtitleText.focus();
  } catch (error) {
    pasteCount.textContent = error.message;
  } finally {
    loadSampleButton.disabled = false;
  }
});

for (const eventName of ["dragenter", "dragover"]) {
  dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.add("dragging");
  });
}
for (const eventName of ["dragleave", "drop"]) {
  dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.remove("dragging");
  });
}
dropZone.addEventListener("drop", (event) => {
  const file = event.dataTransfer?.files?.[0];
  if (!file) return;
  const transfer = new DataTransfer();
  transfer.items.add(file);
  fileInput.files = transfer.files;
  fileInput.dispatchEvent(new Event("change"));
});

function showError(message) {
  errorMessage.textContent = message;
  errorMessage.classList.remove("hidden");
  progressTitle.textContent = "推論失敗";
  cancelButton.classList.add("hidden");
  submitButton.disabled = false;
}

function finishTracking() {
  eventSource?.close();
  eventSource = null;
  activeJobId = null;
  submitButton.disabled = false;
  cancelButton.classList.add("hidden");
}

function connectToJob(jobId) {
  activeJobId = jobId;
  eventSource = new EventSource(`/api/jobs/${jobId}/events`);
  eventSource.addEventListener("started", (event) => {
    const data = JSON.parse(event.data);
    progressTitle.textContent = "正在推論";
    progressMessage.textContent = data.message;
    progressCount.textContent = `0 / ${data.total}`;
  });
  eventSource.addEventListener("progress", (event) => {
    const data = JSON.parse(event.data);
    progressMessage.textContent = data.message;
    progressCount.textContent = `${data.step} / ${data.total}`;
    progressBar.style.width = `${Math.round((data.step / Math.max(data.total, 1)) * 100)}%`;
  });
  eventSource.addEventListener("completed", (event) => {
    const data = JSON.parse(event.data);
    const result = data.result;
    progressTitle.textContent = "章節產生完成";
    progressMessage.textContent = "結果已準備好下載";
    progressCount.textContent = `${result.chapters.length} 個章節`;
    resultText.value = result.text;
    document.querySelector("#result-summary").textContent =
      `來源：${result.filename} · ${result.subtitle_count} 行字幕 · ${result.chapters.length} 個章節`;
    document.querySelector("#download-txt").href = `/api/jobs/${jobId}/result.txt`;
    document.querySelector("#download-json").href = `/api/jobs/${jobId}/result.json`;
    document.querySelector("#download-txt").classList.remove("disabled");
    document.querySelector("#download-json").classList.remove("disabled");
    resultPanel.classList.remove("hidden");
    finishTracking();
  });
  eventSource.addEventListener("failed", (event) => {
    const data = JSON.parse(event.data);
    showError(data.error || data.message || "推論工作失敗");
    finishTracking();
  });
  eventSource.addEventListener("cancelled", (event) => {
    const data = JSON.parse(event.data);
    progressTitle.textContent = "已中止";
    progressMessage.textContent = data.message;
    finishTracking();
  });
  eventSource.onerror = () => {
    if (eventSource?.readyState === EventSource.CLOSED && activeJobId) {
      showError("與推論工作連線中斷。請重新整理頁面確認服務狀態。");
      finishTracking();
    }
  };
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!form.reportValidity()) return;
  if (inputMode === "file" && !fileInput.files?.length) return;
  if (inputMode === "paste" && !subtitleText.value.trim()) return;
  errorMessage.classList.add("hidden");
  resultPanel.classList.add("hidden");
  progressPanel.classList.remove("hidden");
  progressTitle.textContent = "排入推論佇列";
  progressMessage.textContent = inputMode === "paste" ? "檢查貼上的字幕…" : "上傳字幕並檢查格式…";
  progressCount.textContent = "0 / 0";
  progressBar.style.width = "0%";
  cancelButton.classList.remove("hidden");
  submitButton.disabled = true;

  try {
    const response = await fetch("/api/inference", { method: "POST", body: new FormData(form) });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "無法啟動推論");
    progressMessage.textContent = `已解析 ${data.subtitle_count} 行字幕`;
    connectToJob(data.job_id);
  } catch (error) {
    showError(error.message);
    finishTracking();
  }
});

cancelButton.addEventListener("click", async () => {
  if (!activeJobId) return;
  cancelButton.disabled = true;
  try {
    await fetch(`/api/jobs/${activeJobId}/cancel`, { method: "POST" });
    progressMessage.textContent = "正在中止推論…";
  } catch {
    progressMessage.textContent = "無法送出中止要求";
  } finally {
    cancelButton.disabled = false;
  }
});

document.querySelector("#copy-button").addEventListener("click", async () => {
  if (!resultText.value) return;
  await navigator.clipboard.writeText(resultText.value);
  document.querySelector("#copy-button").textContent = "已複製";
  setTimeout(() => { document.querySelector("#copy-button").textContent = "複製文字"; }, 1400);
});

checkRuntime();
setInterval(checkRuntime, 15000);
