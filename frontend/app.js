/**
 * app.js — ThermoVision AI Frontend Logic
 * =========================================
 * Handles: file upload, drag-and-drop, settings sliders,
 * API call to backend, progress simulation, comparison slider,
 * lightbox, toasts, and API health-check polling.
 */

"use strict";

// ── Configuration ────────────────────────────────────────────────────────────
const CONFIG = {
  API_BASE:       "http://localhost:5000",   // Backend Flask/FastAPI server
  GENERATE_PATH:  "/api/generate",           // POST endpoint
  HEALTH_PATH:    "/api/health",             // GET health-check endpoint
  HEALTH_INTERVAL: 30000,                    // 30s poll (was 8s — too frequent during load)
  MAX_FILE_MB:    50,                        // Max upload size in MB
  ALLOWED_TYPES:  ["image/png", "image/jpeg", "image/bmp", "image/tiff", "image/webp"],
};

// ── State ─────────────────────────────────────────────────────────────────────
const state = {
  file:       null,
  resultUrl:  null,
  isLoading:  false,
  apiOnline:  false,
  subject:    "auto",   // "auto" | "car" | "flower" | "thermal"
};

// ── DOM Refs ─────────────────────────────────────────────────────────────────
const $ = id => document.getElementById(id);

const dom = {
  fileInput:         $("fileInput"),
  dropZone:          $("dropZone"),
  dropIdle:          $("dropIdle"),
  dropPreview:       $("dropPreview"),
  previewImg:        $("previewImg"),
  previewName:       $("previewName"),
  previewSize:       $("previewSize"),
  replaceBtn:        $("replaceBtn"),
  convertBtn:        $("convertBtn"),
  downloadBtn:       $("downloadBtn"),

  guidanceScale:     $("guidanceScale"),
  guidanceScaleVal:  $("guidanceScaleVal"),
  inferenceSteps:    $("inferenceSteps"),
  inferenceStepsVal: $("inferenceStepsVal"),
  controlnetScale:   $("controlnetScale"),
  controlnetScaleVal:$("controlnetScaleVal"),
  seedInput:         $("seedInput"),

  resultIdle:        $("resultIdle"),
  resultProgress:    $("resultProgress"),
  resultImageWrap:   $("resultImageWrap"),
  resultError:       $("resultError"),
  resultImg:         $("resultImg"),
  progressBar:       $("progressBar"),
  progressStep:      $("progressStep"),
  progressPct:       $("progressPct"),
  errorMsg:          $("errorMsg"),
  retryBtn:          $("retryBtn"),

  metaCard:          $("metaCard"),
  metaSteps:         $("metaSteps"),
  metaGuidance:      $("metaGuidance"),
  metaSeed:          $("metaSeed"),
  metaTime:          $("metaTime"),

  compareSection:    $("compareSection"),
  compareWrapper:    $("compareWrapper"),
  compareBtn:        $("compareBtn"),
  compareIR:         $("compareIR"),
  compareRGB:        $("compareRGB"),
  closeCompareBtn:   $("closeCompareBtn"),
  sliderHandle:      $("sliderHandle"),

  fullscreenBtn:     $("fullscreenBtn"),
  lightbox:          $("lightbox"),
  lightboxBackdrop:  $("lightboxBackdrop"),
  lightboxClose:     $("lightboxClose"),
  lightboxImg:       $("lightboxImg"),

  apiStatusDot:      $("apiStatusDot"),
  apiStatusText:     $("apiStatusText"),
  apiBadge:          $("apiBadge"),
  toastContainer:    $("toastContainer"),

  // Presets + Auto-Best + Subject
  presetFast:        $("presetFast"),
  presetBalanced:    $("presetBalanced"),
  presetBest:        $("presetBest"),
  autoBestToggle:    $("autoBestToggle"),
  subjectBtns:       document.querySelectorAll(".subject-btn"),
};

// ── Utility: Format file size ─────────────────────────────────────────────────
function formatSize(bytes) {
  if (bytes < 1024)       return `${bytes} B`;
  if (bytes < 1024**2)    return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / 1024**2).toFixed(2)} MB`;
}

// ── Toast Notifications ───────────────────────────────────────────────────────
function showToast(message, type = "info", duration = 4000) {
  const icons = {
    success: "✔",
    error:   "✘",
    info:    "ℹ",
  };
  const toast = document.createElement("div");
  toast.className = `toast toast-${type}`;
  toast.innerHTML = `<span>${icons[type] || "ℹ"}</span><span>${message}</span>`;
  dom.toastContainer.appendChild(toast);

  setTimeout(() => {
    toast.classList.add("toast-out");
    toast.addEventListener("animationend", () => toast.remove());
  }, duration);
}

// ── Range Slider: Update fill percentage ──────────────────────────────────────
function updateSliderFill(input) {
  const min = parseFloat(input.min);
  const max = parseFloat(input.max);
  const val = parseFloat(input.value);
  const pct = ((val - min) / (max - min)) * 100;
  input.style.setProperty("--pct", `${pct}%`);
}

function initSliders() {
  const sliders = [
    { el: dom.guidanceScale,    label: dom.guidanceScaleVal    },
    { el: dom.inferenceSteps,   label: dom.inferenceStepsVal   },
    { el: dom.controlnetScale,  label: dom.controlnetScaleVal  },
  ];
  sliders.forEach(({ el, label }) => {
    updateSliderFill(el);
    el.addEventListener("input", () => {
      label.textContent = el.value;
      updateSliderFill(el);
      // Deactivate all presets when user manually adjusts
      [dom.presetFast, dom.presetBalanced, dom.presetBest].forEach(b => b.classList.remove("preset-active"));
    });
  });
}

// ── Preset Buttons ────────────────────────────────────────────────────────────
const PRESETS = {
  fast:     { steps: 20,  guidance: 7.5, controlnet: 0.8, label: "Fast" },
  balanced: { steps: 50,  guidance: 7.5, controlnet: 0.9, label: "Balanced" },
  best:     { steps: 80,  guidance: 7.5, controlnet: 0.9, label: "Best Quality" },
};

function applyPreset(key) {
  const p = PRESETS[key];
  // Update sliders
  dom.inferenceSteps.value   = p.steps;
  dom.guidanceScale.value    = p.guidance;
  dom.controlnetScale.value  = p.controlnet;
  // Update labels
  dom.inferenceStepsVal.textContent   = p.steps;
  dom.guidanceScaleVal.textContent    = p.guidance;
  dom.controlnetScaleVal.textContent  = p.controlnet;
  // Update fills
  [dom.inferenceSteps, dom.guidanceScale, dom.controlnetScale].forEach(updateSliderFill);
  // Highlight active button
  [dom.presetFast, dom.presetBalanced, dom.presetBest].forEach(b => b.classList.remove("preset-active"));
  const btnMap = { fast: dom.presetFast, balanced: dom.presetBalanced, best: dom.presetBest };
  btnMap[key].classList.add("preset-active");
  showToast(`Preset applied: ${p.label}`, "info", 2000);
}

function initPresets() {
  dom.presetFast.addEventListener("click",     () => applyPreset("fast"));
  dom.presetBalanced.addEventListener("click", () => applyPreset("balanced"));
  dom.presetBest.addEventListener("click",     () => applyPreset("best"));
}

// ── File Validation ───────────────────────────────────────────────────────────
function validateFile(file) {
  if (!CONFIG.ALLOWED_TYPES.includes(file.type)) {
    showToast("Unsupported file type. Please upload PNG, JPG, BMP, or TIFF.", "error");
    return false;
  }
  const maxBytes = CONFIG.MAX_FILE_MB * 1024 * 1024;
  if (file.size > maxBytes) {
    showToast(`File too large. Maximum size is ${CONFIG.MAX_FILE_MB} MB.`, "error");
    return false;
  }
  return true;
}

// ── Load File into Preview ────────────────────────────────────────────────────
function loadFile(file) {
  if (!validateFile(file)) return;

  state.file = file;

  const reader = new FileReader();
  reader.onload = (e) => {
    dom.previewImg.src = e.target.result;
    dom.previewName.textContent = file.name;
    dom.previewSize.textContent = formatSize(file.size);

    dom.dropIdle.classList.add("hidden");
    dom.dropPreview.classList.remove("hidden");
    dom.convertBtn.disabled = false;

    // Reset result area
    showResultState("idle");
    dom.downloadBtn.classList.add("hidden");
    dom.metaCard.classList.add("hidden");
    dom.compareSection.classList.add("hidden");
    state.resultUrl = null;
  };
  reader.readAsDataURL(file);
  showToast("Image loaded. Ready to generate.", "success");
}

// ── Drag & Drop ───────────────────────────────────────────────────────────────
function initDragDrop() {
  const zone = dom.dropZone;

  zone.addEventListener("click", (e) => {
    if (e.target === zone || e.target.closest(".drop-zone-idle")) {
      dom.fileInput.click();
    }
  });

  zone.addEventListener("dragover", (e) => {
    e.preventDefault();
    zone.classList.add("drag-over");
  });

  zone.addEventListener("dragleave", () => {
    zone.classList.remove("drag-over");
  });

  zone.addEventListener("drop", (e) => {
    e.preventDefault();
    zone.classList.remove("drag-over");
    const file = e.dataTransfer.files[0];
    if (file) loadFile(file);
  });

  dom.fileInput.addEventListener("change", () => {
    if (dom.fileInput.files[0]) loadFile(dom.fileInput.files[0]);
  });

  dom.replaceBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    dom.fileInput.click();
  });
}

// ── Result State Manager ──────────────────────────────────────────────────────
function showResultState(state) {
  dom.resultIdle.classList.add("hidden");
  dom.resultProgress.classList.add("hidden");
  dom.resultImageWrap.classList.add("hidden");
  dom.resultError.classList.add("hidden");

  switch (state) {
    case "idle":     dom.resultIdle.classList.remove("hidden");     break;
    case "progress": dom.resultProgress.classList.remove("hidden"); break;
    case "result":   dom.resultImageWrap.classList.remove("hidden");break;
    case "error":    dom.resultError.classList.remove("hidden");    break;
  }
}

// ── Progress Simulation ───────────────────────────────────────────────────────
// Simulates progress bar while waiting for the API response.
const PROGRESS_STEPS = [
  { pct: 5,   msg: "Loading model pipeline..." },
  { pct: 15,  msg: "Encoding thermal image..." },
  { pct: 25,  msg: "Initializing ControlNet..." },
  { pct: 40,  msg: "Running diffusion steps..." },
  { pct: 60,  msg: "Applying LoRA weights..." },
  { pct: 75,  msg: "Denoising latent space..." },
  { pct: 88,  msg: "Decoding VAE output..." },
  { pct: 95,  msg: "Post-processing image..." },
];

let progressInterval = null;
let progressIdx = 0;

function startProgressSimulation() {
  progressIdx = 0;
  dom.progressBar.style.width = "0%";
  dom.progressPct.textContent = "0%";
  dom.progressStep.textContent = "Initializing...";

  progressInterval = setInterval(() => {
    if (progressIdx < PROGRESS_STEPS.length) {
      const step = PROGRESS_STEPS[progressIdx];
      dom.progressBar.style.width = `${step.pct}%`;
      dom.progressPct.textContent = `${step.pct}%`;
      dom.progressStep.textContent = step.msg;
      progressIdx++;
    }
  }, 800);
}

function stopProgressSimulation(finalPct = 100, finalMsg = "Complete!") {
  clearInterval(progressInterval);
  progressInterval = null;
  dom.progressBar.style.width = `${finalPct}%`;
  dom.progressPct.textContent = `${finalPct}%`;
  dom.progressStep.textContent = finalMsg;
}

// ── Generate: Call Backend API ────────────────────────────────────────────────
async function generateImage() {
  if (!state.file || state.isLoading) return;

  state.isLoading = true;
  dom.convertBtn.disabled = true;
  dom.convertBtn.querySelector(".btn-convert-idle").classList.add("hidden");
  dom.convertBtn.querySelector(".btn-convert-loading").classList.remove("hidden");

  showResultState("progress");
  startProgressSimulation();

  const startTime = Date.now();

  // Subject-specific prompts — must match backend PROMPT_PRESETS keys
  const SUBJECT_PROMPTS = {
    auto:    "",   // empty = backend uses generic default
    car:     "a photorealistic RGB color photograph of a car, natural vehicle colors, sharp focus, high detail, DSLR photography",
    flower:  "a photorealistic RGB color photograph of a flower, vivid natural petals, vibrant colors, sharp focus, high detail, DSLR photography, macro photography",
    thermal: "a photorealistic RGB color photograph of an outdoor urban scene, natural street lighting, vivid and realistic colors, sharp focus, high detail, DSLR photography",
  };
  const selectedPrompt = SUBJECT_PROMPTS[state.subject] || "";

  // Build form data
  const isAutoBest = dom.autoBestToggle?.checked || false;
  const formData = new FormData();
  formData.append("image",            state.file);
  formData.append("prompt",           selectedPrompt);
  formData.append("negative_prompt",  "");
  formData.append("guidance_scale",   dom.guidanceScale.value);
  formData.append("num_steps",        dom.inferenceSteps.value);
  formData.append("controlnet_scale", dom.controlnetScale.value);
  formData.append("seed",             dom.seedInput.value);
  formData.append("auto_best",        isAutoBest ? "true" : "false");
  formData.append("num_candidates",   "3");

  // Update button label for auto-best
  if (isAutoBest) {
    dom.convertBtn.querySelector(".btn-convert-loading").innerHTML = `<span class="spinner"></span> Finding Best...`;
  }

  try {
    const response = await fetch(`${CONFIG.API_BASE}${CONFIG.GENERATE_PATH}`, {
      method: "POST",
      body:   formData,
    });

    stopProgressSimulation(100, "Finalizing...");

    if (!response.ok) {
      let errMsg = `Server error: ${response.status} ${response.statusText}`;
      try {
        const errBody = await response.json();
        errMsg = errBody.error || errBody.message || errMsg;
      } catch {}
      throw new Error(errMsg);
    }

    // Check content type — FastAPI backend returns image/png directly
    const contentType = response.headers.get("Content-Type") || "";
    let resultBlob;

    // Read metadata from custom response headers sent by FastAPI
    const headerMeta = {
      seed:     response.headers.get("X-Generation-Seed")  || dom.seedInput.value,
      steps:    response.headers.get("X-Inference-Steps")  || dom.inferenceSteps.value,
      guidance: response.headers.get("X-Guidance-Scale")   || dom.guidanceScale.value,
      elapsed:  response.headers.get("X-Elapsed-Seconds")  || null,
      reqId:    response.headers.get("X-Request-ID")       || null,
    };

    if (contentType.includes("image")) {
      resultBlob = await response.blob();
    } else {
      // Backend might return JSON with base64
      const data = await response.json();
      if (data.image_base64) {
        const byteChars = atob(data.image_base64);
        const byteArr   = new Uint8Array(byteChars.length);
        for (let i = 0; i < byteChars.length; i++) {
          byteArr[i] = byteChars.charCodeAt(i);
        }
        resultBlob = new Blob([byteArr], { type: "image/png" });
      } else if (data.image_url) {
        state.resultUrl = data.image_url;
        showResult(data.image_url, headerMeta.elapsed || ((Date.now() - startTime) / 1000).toFixed(2), headerMeta);
        return;
      } else {
        throw new Error("Unexpected response format from server.");
      }
    }

    const objectUrl = URL.createObjectURL(resultBlob);
    state.resultUrl = objectUrl;

    const elapsedSec = headerMeta.elapsed || ((Date.now() - startTime) / 1000).toFixed(2);
    showResult(objectUrl, elapsedSec, headerMeta);

  } catch (err) {
    stopProgressSimulation(0, "Failed.");
    showResultState("error");
    dom.errorMsg.textContent = err.message || "Unknown error.";
    showToast(`Generation failed: ${err.message}`, "error");
    console.error("[ThermoVision] Generation error:", err);
  } finally {
    state.isLoading = false;
    dom.convertBtn.disabled = false;
    dom.convertBtn.querySelector(".btn-convert-idle").classList.remove("hidden");
    dom.convertBtn.querySelector(".btn-convert-loading").classList.add("hidden");
  }
}

function showResult(url, elapsedSec, meta) {
  dom.resultImg.src = url;
  showResultState("result");

  // Update download button
  dom.downloadBtn.classList.remove("hidden");
  dom.downloadBtn.onclick = () => {
    const a = document.createElement("a");
    a.href = url;
    a.download = `rgb_output_${Date.now()}.png`;
    a.click();
  };

  // Update metadata card — prefer values from backend headers
  dom.metaCard.classList.remove("hidden");
  dom.metaSteps.textContent    = meta?.steps    ?? dom.inferenceSteps.value;
  dom.metaGuidance.textContent = meta?.guidance ?? dom.guidanceScale.value;
  dom.metaSeed.textContent     = meta?.seed     ?? dom.seedInput.value;
  dom.metaTime.textContent     = elapsedSec ? `${elapsedSec}s` : "—";

  showToast("RGB image generated successfully!", "success");
}

// ── Compare Slider ────────────────────────────────────────────────────────────
let isDraggingSlider = false;

function initCompareSlider() {
  dom.compareBtn.addEventListener("click", () => {
    if (!state.resultUrl || !state.file) return;

    // Set images
    const reader = new FileReader();
    reader.onload = (e) => { dom.compareIR.src = e.target.result; };
    reader.readAsDataURL(state.file);
    dom.compareRGB.src = state.resultUrl;

    dom.compareSection.classList.remove("hidden");
    dom.compareSection.scrollIntoView({ behavior: "smooth", block: "start" });
    resetSlider();
  });

  dom.closeCompareBtn.addEventListener("click", () => {
    dom.compareSection.classList.add("hidden");
  });

  // Drag logic
  const wrapper = dom.compareWrapper;
  const handle  = dom.sliderHandle;
  const before  = wrapper.querySelector(".compare-before");

  function moveSlider(clientX) {
    const rect = wrapper.getBoundingClientRect();
    let pct    = (clientX - rect.left) / rect.width;
    pct        = Math.max(0.02, Math.min(0.98, pct));
    before.style.clipPath = `inset(0 ${(1 - pct) * 100}% 0 0)`;
    handle.style.left     = `${pct * 100}%`;
  }

  wrapper.addEventListener("mousedown", (e) => {
    isDraggingSlider = true;
    moveSlider(e.clientX);
  });
  window.addEventListener("mousemove", (e) => {
    if (isDraggingSlider) moveSlider(e.clientX);
  });
  window.addEventListener("mouseup", () => { isDraggingSlider = false; });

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
  const before = dom.compareWrapper.querySelector(".compare-before");
  before.style.clipPath = "inset(0 50% 0 0)";
  dom.sliderHandle.style.left = "50%";
}

// ── Lightbox ──────────────────────────────────────────────────────────────────
function initLightbox() {
  dom.fullscreenBtn.addEventListener("click", () => {
    if (!state.resultUrl) return;
    dom.lightboxImg.src = state.resultUrl;
    dom.lightbox.classList.remove("hidden");
    document.body.style.overflow = "hidden";
  });

  [dom.lightboxClose, dom.lightboxBackdrop].forEach(el => {
    el.addEventListener("click", () => {
      dom.lightbox.classList.add("hidden");
      document.body.style.overflow = "";
    });
  });

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      dom.lightbox.classList.add("hidden");
      document.body.style.overflow = "";
    }
  });
}

// ── Retry Button ──────────────────────────────────────────────────────────────
function initRetry() {
  dom.retryBtn.addEventListener("click", () => {
    showResultState("idle");
    generateImage();
  });
}

// ── API Health Check ──────────────────────────────────────────────────────────
async function checkApiHealth() {
  try {
    const ctrl = new AbortController();
    const timeout = setTimeout(() => ctrl.abort(), 4000);
    const res = await fetch(`${CONFIG.API_BASE}${CONFIG.HEALTH_PATH}`, {
      signal: ctrl.signal,
      cache:  "no-store",
    });
    clearTimeout(timeout);

    if (res.ok) {
      setApiStatus(true);
    } else {
      setApiStatus(false);
    }
  } catch {
    setApiStatus(false);
  }
}

function setApiStatus(online) {
  state.apiOnline = online;
  const dot  = dom.apiStatusDot;
  const text = dom.apiStatusText;
  const badge= dom.apiBadge;

  if (online) {
    dot.className   = "status-dot online";
    text.textContent= "API Online";
    badge.textContent = "Online";
    badge.className   = "api-badge online";
  } else {
    dot.className   = "status-dot offline";
    text.textContent= "API Offline";
    badge.textContent = "Offline";
    badge.className   = "api-badge";
  }
}

// ── Clipboard paste support ───────────────────────────────────────────────────
document.addEventListener("paste", (e) => {
  const items = e.clipboardData?.items;
  if (!items) return;
  for (const item of items) {
    if (item.type.startsWith("image/")) {
      const file = item.getAsFile();
      if (file) {
        loadFile(file);
        showToast("Image pasted from clipboard!", "info");
        break;
      }
    }
  }
});

// ── Convert button ────────────────────────────────────────────────────────────
dom.convertBtn.addEventListener("click", generateImage);

// ── Keyboard: Enter to convert ────────────────────────────────────────────────
document.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && e.ctrlKey && state.file && !state.isLoading) {
    generateImage();
  }
});

// ── Smooth Nav ────────────────────────────────────────────────────────────────
document.querySelectorAll(".nav-pill").forEach(link => {
  link.addEventListener("click", function () {
    document.querySelectorAll(".nav-pill").forEach(l => l.classList.remove("active"));
    this.classList.add("active");
  });
});

// ── Init ──────────────────────────────────────────────────────────────────────
function init() {
  initSliders();
  initPresets();
  initDragDrop();
  initCompareSlider();
  initLightbox();
  initRetry();

  // Subject selector — updates which prompt is sent with the request
  dom.subjectBtns.forEach(btn => {
    btn.addEventListener("click", () => {
      dom.subjectBtns.forEach(b => b.classList.remove("subject-active"));
      btn.classList.add("subject-active");
      state.subject = btn.dataset.subject || "auto";
    });
  });

  // Initial API check + polling
  checkApiHealth();
  setInterval(checkApiHealth, CONFIG.HEALTH_INTERVAL);

  // Tooltip on Ctrl+Enter
  dom.convertBtn.title = "Tip: Press Ctrl+Enter to generate";

  console.log(
    "%c ThermoVision AI ",
    "background: linear-gradient(135deg, #f97316, #a855f7); color: white; font-size: 14px; font-weight: bold; padding: 4px 12px; border-radius: 6px;"
  );
  console.log("%c Frontend initialized. Backend: " + CONFIG.API_BASE, "color: #8899bb; font-size: 11px;");
}

document.addEventListener("DOMContentLoaded", init);
