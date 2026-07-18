/**
 * app.js — ThermoVision AI frontend logic
 * =======================================
 * Upload -> POST /api/generate -> display result.
 *
 * API contract is unchanged: multipart/form-data POST with the same field
 * names, reading the same X-* response headers.
 *
 * Image fidelity: the response blob is handed straight to <img> via
 * URL.createObjectURL and to the download link as-is. There is no canvas,
 * no resize, and no re-encode anywhere in this file — what the model returns
 * is exactly what is displayed and downloaded.
 */

"use strict";

// ── Configuration ────────────────────────────────────────────────────────────
const CONFIG = {
  API_BASE:        "http://localhost:5000",
  GENERATE_PATH:   "/api/generate",
  HEALTH_PATH:     "/api/health",
  HEALTH_INTERVAL: 30000,
  MAX_FILE_MB:     50,
  ALLOWED_TYPES:   ["image/png", "image/jpeg", "image/bmp", "image/tiff", "image/webp"],
};

// Prompts sent to the backend. "" lets the backend apply its own default
// (see backend/pipeline/inference.py DEFAULT_POSITIVE_PROMPT).
const SUBJECT_PROMPTS = {
  auto:    "",
  desert:  "a color photo of a desert landscape, golden sand dunes, clear sky, soft diffuse lighting, photorealistic",
  car:     "a photorealistic RGB color photograph of a car, natural vehicle colors, sharp focus, high detail, DSLR photography",
  flower:  "a photorealistic RGB color photograph of a flower, vivid natural petals, vibrant colors, sharp focus, high detail, DSLR photography, macro photography",
  thermal: "a photorealistic RGB color photograph of an outdoor urban scene, natural street lighting, vivid and realistic colors, sharp focus, high detail, DSLR photography",
};

const PRESETS = {
  fast:     { steps: 20, guidance: 7.5, controlnet: 0.8, label: "Fast" },
  balanced: { steps: 50, guidance: 7.5, controlnet: 0.9, label: "Balanced" },
  best:     { steps: 80, guidance: 7.5, controlnet: 0.9, label: "Best" },
};

// ── State ────────────────────────────────────────────────────────────────────
const state = {
  file:       null,
  inputUrl:   null,   // object URL for the uploaded file
  resultUrl:  null,   // object URL for the model output blob
  isLoading:  false,
  apiOnline:  false,
  subject:    "auto",
};

// ── DOM ──────────────────────────────────────────────────────────────────────
const $ = id => document.getElementById(id);

const dom = {
  fileInput:      $("fileInput"),
  dropZone:       $("dropZone"),
  dropIdle:       $("dropIdle"),
  dropPreview:    $("dropPreview"),
  previewImg:     $("previewImg"),
  fileMeta:       $("fileMeta"),
  previewName:    $("previewName"),
  previewSize:    $("previewSize"),
  browseBtn:      $("browseBtn"),
  replaceBtn:     $("replaceBtn"),
  convertBtn:     $("convertBtn"),
  convertBtnLabel:$("convertBtnLabel"),
  downloadBtn:    $("downloadBtn"),

  guidanceScale:      $("guidanceScale"),
  guidanceScaleVal:   $("guidanceScaleVal"),
  inferenceSteps:     $("inferenceSteps"),
  inferenceStepsVal:  $("inferenceStepsVal"),
  controlnetScale:    $("controlnetScale"),
  controlnetScaleVal: $("controlnetScaleVal"),
  seedInput:          $("seedInput"),
  autoBestToggle:     $("autoBestToggle"),

  presetFast:     $("presetFast"),
  presetBalanced: $("presetBalanced"),
  presetBest:     $("presetBest"),
  subjectBtns:    document.querySelectorAll("[data-subject]"),

  resultIdle:      $("resultIdle"),
  resultProgress:  $("resultProgress"),
  resultImageWrap: $("resultImageWrap"),
  resultError:     $("resultError"),
  resultImg:       $("resultImg"),
  progressDetail:  $("progressDetail"),
  progressTimer:   $("progressTimer"),
  errorMsg:        $("errorMsg"),
  retryBtn:        $("retryBtn"),

  metaCard:     $("metaCard"),
  metaRes:      $("metaRes"),
  metaSteps:    $("metaSteps"),
  metaGuidance: $("metaGuidance"),
  metaSeed:     $("metaSeed"),
  metaTime:     $("metaTime"),

  compareSection:  $("compareSection"),
  compareBtn:      $("compareBtn"),
  closeCompareBtn: $("closeCompareBtn"),
  comparePair:     $("comparePair"),
  pairInput:       $("pairInput"),
  pairOutput:      $("pairOutput"),
  modeSideBySide:  $("modeSideBySide"),
  modeSlider:      $("modeSlider"),
  compareWrapper:  $("compareWrapper"),
  compareIR:       $("compareIR"),
  compareRGB:      $("compareRGB"),
  sliderHandle:    $("sliderHandle"),

  fullscreenBtn:    $("fullscreenBtn"),
  lightbox:         $("lightbox"),
  lightboxBackdrop: $("lightboxBackdrop"),
  lightboxClose:    $("lightboxClose"),
  lightboxImg:      $("lightboxImg"),
  lightboxInfo:     $("lightboxInfo"),

  apiStatusDot:   $("apiStatusDot"),
  apiStatusText:  $("apiStatusText"),
  toastContainer: $("toastContainer"),
};

// ── Utilities ────────────────────────────────────────────────────────────────
function formatSize(bytes) {
  if (bytes < 1024)    return `${bytes} B`;
  if (bytes < 1024**2) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / 1024**2).toFixed(2)} MB`;
}

function showToast(message, type = "info", duration = 4000) {
  const icons = { success: "✔", error: "✕", info: "i" };
  const toast = document.createElement("div");
  toast.className = `toast toast-${type}`;
  // textContent (not innerHTML) — message may contain a server error string.
  const icon = document.createElement("span");
  icon.textContent = icons[type] || icons.info;
  const text = document.createElement("span");
  text.textContent = message;
  toast.append(icon, text);
  dom.toastContainer.appendChild(toast);

  setTimeout(() => {
    toast.classList.add("toast-out");
    toast.addEventListener("animationend", () => toast.remove());
  }, duration);
}

// ── Sliders ──────────────────────────────────────────────────────────────────
function updateSliderFill(input) {
  const min = parseFloat(input.min);
  const max = parseFloat(input.max);
  const pct = ((parseFloat(input.value) - min) / (max - min)) * 100;
  input.style.setProperty("--pct", `${pct}%`);
}

function initSliders() {
  [
    { el: dom.guidanceScale,   label: dom.guidanceScaleVal   },
    { el: dom.inferenceSteps,  label: dom.inferenceStepsVal  },
    { el: dom.controlnetScale, label: dom.controlnetScaleVal },
  ].forEach(({ el, label }) => {
    updateSliderFill(el);
    el.addEventListener("input", () => {
      label.textContent = el.value;
      updateSliderFill(el);
      // Manual adjustment means no preset is active any more.
      [dom.presetFast, dom.presetBalanced, dom.presetBest]
        .forEach(b => b.classList.remove("chip-active"));
    });
  });
}

function applyPreset(key) {
  const p = PRESETS[key];
  dom.inferenceSteps.value  = p.steps;
  dom.guidanceScale.value   = p.guidance;
  dom.controlnetScale.value = p.controlnet;
  dom.inferenceStepsVal.textContent  = p.steps;
  dom.guidanceScaleVal.textContent   = p.guidance;
  dom.controlnetScaleVal.textContent = p.controlnet;
  [dom.inferenceSteps, dom.guidanceScale, dom.controlnetScale].forEach(updateSliderFill);

  [dom.presetFast, dom.presetBalanced, dom.presetBest]
    .forEach(b => b.classList.remove("chip-active"));
  ({ fast: dom.presetFast, balanced: dom.presetBalanced, best: dom.presetBest })[key]
    .classList.add("chip-active");
}

function initPresets() {
  dom.presetFast.addEventListener("click",     () => applyPreset("fast"));
  dom.presetBalanced.addEventListener("click", () => applyPreset("balanced"));
  dom.presetBest.addEventListener("click",     () => applyPreset("best"));
}

// ── File handling ────────────────────────────────────────────────────────────
function validateFile(file) {
  if (!CONFIG.ALLOWED_TYPES.includes(file.type)) {
    showToast("Unsupported file type. Use PNG, JPG, BMP, or TIFF.", "error");
    return false;
  }
  if (file.size > CONFIG.MAX_FILE_MB * 1024 * 1024) {
    showToast(`File too large. Maximum is ${CONFIG.MAX_FILE_MB} MB.`, "error");
    return false;
  }
  return true;
}

function loadFile(file) {
  if (!validateFile(file)) return;

  state.file = file;
  if (state.inputUrl) URL.revokeObjectURL(state.inputUrl);
  state.inputUrl = URL.createObjectURL(file);

  dom.previewImg.src = state.inputUrl;
  dom.previewName.textContent = file.name;
  dom.previewSize.textContent = formatSize(file.size);

  dom.dropIdle.classList.add("hidden");
  dom.dropPreview.classList.remove("hidden");
  dom.fileMeta.classList.remove("hidden");
  dom.replaceBtn.classList.remove("hidden");
  dom.convertBtn.disabled = false;

  // Reset the output side — the previous result no longer matches this input.
  showResultState("idle");
  [dom.downloadBtn, dom.compareBtn, dom.fullscreenBtn, dom.metaCard, dom.compareSection]
    .forEach(el => el.classList.add("hidden"));
  if (state.resultUrl) URL.revokeObjectURL(state.resultUrl);
  state.resultUrl = null;
}

function initDragDrop() {
  const zone = dom.dropZone;

  zone.addEventListener("click", (e) => {
    if (!dom.dropIdle.classList.contains("hidden") && !e.target.closest("button")) {
      dom.fileInput.click();
    }
  });
  dom.browseBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    dom.fileInput.click();
  });
  dom.replaceBtn.addEventListener("click", () => dom.fileInput.click());

  zone.addEventListener("dragover", (e) => {
    e.preventDefault();
    zone.classList.add("drag-over");
  });
  zone.addEventListener("dragleave", () => zone.classList.remove("drag-over"));
  zone.addEventListener("drop", (e) => {
    e.preventDefault();
    zone.classList.remove("drag-over");
    if (e.dataTransfer.files[0]) loadFile(e.dataTransfer.files[0]);
  });

  dom.fileInput.addEventListener("change", () => {
    if (dom.fileInput.files[0]) loadFile(dom.fileInput.files[0]);
  });
}

// ── Result states ────────────────────────────────────────────────────────────
function showResultState(name) {
  dom.resultIdle.classList.add("hidden");
  dom.resultProgress.classList.add("hidden");
  dom.resultImageWrap.classList.add("hidden");
  dom.resultError.classList.add("hidden");

  ({
    idle:     dom.resultIdle,
    progress: dom.resultProgress,
    result:   dom.resultImageWrap,
    error:    dom.resultError,
  })[name]?.classList.remove("hidden");
}

// Honest elapsed-time readout. The backend does not stream progress, so this
// reports real elapsed seconds rather than inventing a percentage.
let timerInterval = null;

function startTimer() {
  const t0 = Date.now();
  dom.progressTimer.textContent = "0.0s";
  dom.progressDetail.textContent = dom.autoBestToggle.checked
    ? "Generating 3 candidates, then picking the sharpest"
    : "Running the diffusion pipeline";

  timerInterval = setInterval(() => {
    dom.progressTimer.textContent = `${((Date.now() - t0) / 1000).toFixed(1)}s`;
  }, 100);
}

function stopTimer() {
  clearInterval(timerInterval);
  timerInterval = null;
}

// ── Generate ─────────────────────────────────────────────────────────────────
async function generateImage() {
  if (!state.file || state.isLoading) return;

  state.isLoading = true;
  dom.convertBtn.disabled = true;
  dom.convertBtnLabel.textContent = "Generating…";
  showResultState("progress");
  startTimer();

  const startTime = Date.now();

  const formData = new FormData();
  formData.append("image",            state.file);
  formData.append("prompt",           SUBJECT_PROMPTS[state.subject] || "");
  formData.append("negative_prompt",  "");
  formData.append("guidance_scale",   dom.guidanceScale.value);
  formData.append("num_steps",        dom.inferenceSteps.value);
  formData.append("controlnet_scale", dom.controlnetScale.value);
  formData.append("seed",             dom.seedInput.value);
  formData.append("auto_best",        dom.autoBestToggle.checked ? "true" : "false");
  formData.append("num_candidates",   "3");

  try {
    const response = await fetch(`${CONFIG.API_BASE}${CONFIG.GENERATE_PATH}`, {
      method: "POST",
      body:   formData,
    });

    if (!response.ok) {
      let errMsg = `Server error ${response.status}: ${response.statusText}`;
      try {
        const errBody = await response.json();
        errMsg = errBody.detail || errBody.error || errBody.message || errMsg;
      } catch { /* non-JSON error body — keep the status text */ }
      throw new Error(errMsg);
    }

    const meta = {
      seed:     response.headers.get("X-Generation-Seed") || dom.seedInput.value,
      steps:    response.headers.get("X-Inference-Steps") || dom.inferenceSteps.value,
      guidance: response.headers.get("X-Guidance-Scale")  || dom.guidanceScale.value,
      elapsed:  response.headers.get("X-Elapsed-Seconds"),
    };

    const contentType = response.headers.get("Content-Type") || "";
    let resultBlob;

    if (contentType.includes("image")) {
      resultBlob = await response.blob();
    } else {
      // Fallback for a JSON response shape (kept from the original client).
      const data = await response.json();
      if (data.image_base64) {
        const bytes = Uint8Array.from(atob(data.image_base64), c => c.charCodeAt(0));
        resultBlob = new Blob([bytes], { type: "image/png" });
      } else if (data.image_url) {
        showResult(data.image_url, meta.elapsed || ((Date.now() - startTime) / 1000).toFixed(2), meta);
        return;
      } else {
        throw new Error("Unexpected response format from server.");
      }
    }

    if (state.resultUrl) URL.revokeObjectURL(state.resultUrl);
    const objectUrl = URL.createObjectURL(resultBlob);
    showResult(objectUrl, meta.elapsed || ((Date.now() - startTime) / 1000).toFixed(2), meta);

  } catch (err) {
    showResultState("error");
    const msg = err instanceof TypeError
      ? "Could not reach the backend. Is the server running on port 5000?"
      : (err.message || "Unknown error.");
    dom.errorMsg.textContent = msg;
    showToast(msg, "error");
    console.error("[ThermoVision] Generation error:", err);
  } finally {
    stopTimer();
    state.isLoading = false;
    dom.convertBtn.disabled = false;
    dom.convertBtnLabel.textContent = "Generate RGB image";
  }
}

function showResult(url, elapsedSec, meta) {
  state.resultUrl = url;

  // Report the model's true output resolution once the blob has decoded.
  dom.resultImg.onload = () => {
    dom.metaRes.textContent =
      `${dom.resultImg.naturalWidth} × ${dom.resultImg.naturalHeight}`;
  };
  dom.resultImg.src = url;
  showResultState("result");

  [dom.downloadBtn, dom.compareBtn, dom.fullscreenBtn, dom.metaCard]
    .forEach(el => el.classList.remove("hidden"));

  // Downloads the original bytes straight from the blob — no re-encode.
  dom.downloadBtn.onclick = () => {
    const a = document.createElement("a");
    a.href = url;
    a.download = `rgb_output_${Date.now()}.png`;
    a.click();
  };

  dom.metaSteps.textContent    = meta?.steps    ?? dom.inferenceSteps.value;
  dom.metaGuidance.textContent = meta?.guidance ?? dom.guidanceScale.value;
  dom.metaSeed.textContent     = meta?.seed     ?? dom.seedInput.value;
  dom.metaTime.textContent     = elapsedSec ? `${elapsedSec}s` : "—";

  showToast("RGB image generated.", "success");
}

// ── Comparison ───────────────────────────────────────────────────────────────
let isDraggingSlider = false;

function setCompareMode(mode) {
  const slider = mode === "slider";
  dom.comparePair.classList.toggle("hidden", slider);
  dom.compareWrapper.classList.toggle("hidden", !slider);
  dom.modeSlider.classList.toggle("chip-active", slider);
  dom.modeSideBySide.classList.toggle("chip-active", !slider);
  if (slider) resetSlider();
}

function initCompare() {
  dom.compareBtn.addEventListener("click", () => {
    if (!state.resultUrl || !state.inputUrl) return;
    dom.pairInput.src  = state.inputUrl;
    dom.pairOutput.src = state.resultUrl;
    dom.compareIR.src  = state.inputUrl;
    dom.compareRGB.src = state.resultUrl;
    dom.compareSection.classList.remove("hidden");
    setCompareMode("side");
    dom.compareSection.scrollIntoView({ behavior: "smooth", block: "start" });
  });

  dom.closeCompareBtn.addEventListener("click", () => {
    dom.compareSection.classList.add("hidden");
  });
  dom.modeSideBySide.addEventListener("click", () => setCompareMode("side"));
  dom.modeSlider.addEventListener("click",     () => setCompareMode("slider"));

  const wrapper = dom.compareWrapper;
  const before  = wrapper.querySelector(".compare-before");

  function moveSlider(clientX) {
    const rect = wrapper.getBoundingClientRect();
    const pct  = Math.max(0.02, Math.min(0.98, (clientX - rect.left) / rect.width));
    before.style.clipPath      = `inset(0 ${(1 - pct) * 100}% 0 0)`;
    dom.sliderHandle.style.left = `${pct * 100}%`;
  }

  wrapper.addEventListener("mousedown", (e) => { isDraggingSlider = true; moveSlider(e.clientX); });
  window.addEventListener("mousemove", (e) => { if (isDraggingSlider) moveSlider(e.clientX); });
  window.addEventListener("mouseup",   () => { isDraggingSlider = false; });

  wrapper.addEventListener("touchstart", (e) => {
    isDraggingSlider = true;
    moveSlider(e.touches[0].clientX);
  }, { passive: true });
  window.addEventListener("touchmove", (e) => {
    if (isDraggingSlider) moveSlider(e.touches[0].clientX);
  }, { passive: true });
  window.addEventListener("touchend", () => { isDraggingSlider = false; });
}

function resetSlider() {
  dom.compareWrapper.querySelector(".compare-before").style.clipPath = "inset(0 50% 0 0)";
  dom.sliderHandle.style.left = "50%";
}

// ── Lightbox ─────────────────────────────────────────────────────────────────
function closeLightbox() {
  dom.lightbox.classList.add("hidden");
  document.body.style.overflow = "";
}

function initLightbox() {
  dom.fullscreenBtn.addEventListener("click", () => {
    if (!state.resultUrl) return;
    dom.lightboxImg.src = state.resultUrl;
    dom.lightboxInfo.textContent =
      `${dom.resultImg.naturalWidth} × ${dom.resultImg.naturalHeight} · actual size`;
    dom.lightbox.classList.remove("hidden");
    document.body.style.overflow = "hidden";
  });

  [dom.lightboxClose, dom.lightboxBackdrop]
    .forEach(el => el.addEventListener("click", closeLightbox));

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !dom.lightbox.classList.contains("hidden")) closeLightbox();
  });
}

// ── Health check ─────────────────────────────────────────────────────────────
async function checkApiHealth() {
  try {
    const ctrl = new AbortController();
    const timeout = setTimeout(() => ctrl.abort(), 4000);
    const res = await fetch(`${CONFIG.API_BASE}${CONFIG.HEALTH_PATH}`, {
      signal: ctrl.signal,
      cache:  "no-store",
    });
    clearTimeout(timeout);

    // 200 = pipeline ready; 503 = server up but model still loading.
    if (res.ok) {
      setApiStatus("online");
    } else if (res.status === 503) {
      setApiStatus("loading");
    } else {
      setApiStatus("offline");
    }
  } catch {
    setApiStatus("offline");
  }
}

function setApiStatus(status) {
  state.apiOnline = status === "online";
  const label = { online: "Model ready", loading: "Model loading…", offline: "Backend offline" }[status];
  dom.apiStatusDot.className = `status-dot ${status === "online" ? "online" : status === "offline" ? "offline" : ""}`;
  dom.apiStatusText.textContent = label;
}

// ── Init ─────────────────────────────────────────────────────────────────────
function init() {
  initSliders();
  initPresets();
  initDragDrop();
  initCompare();
  initLightbox();

  dom.convertBtn.addEventListener("click", generateImage);
  dom.retryBtn.addEventListener("click", generateImage);

  dom.subjectBtns.forEach(btn => {
    btn.addEventListener("click", () => {
      dom.subjectBtns.forEach(b => b.classList.remove("chip-active"));
      btn.classList.add("chip-active");
      state.subject = btn.dataset.subject || "auto";
    });
  });

  document.addEventListener("paste", (e) => {
    for (const item of e.clipboardData?.items || []) {
      if (item.type.startsWith("image/")) {
        const file = item.getAsFile();
        if (file) { loadFile(file); showToast("Image pasted from clipboard.", "info"); }
        break;
      }
    }
  });

  document.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && e.ctrlKey && state.file && !state.isLoading) generateImage();
  });

  checkApiHealth();
  setInterval(checkApiHealth, CONFIG.HEALTH_INTERVAL);
}

document.addEventListener("DOMContentLoaded", init);
