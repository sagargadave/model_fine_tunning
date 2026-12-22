(() => {
  const state = {
    task: "unified",
    imageFile: null,
    imageEl: null,
    lastResponse: null,
    maskImageEl: null,
  };

  const els = {
    healthBadge: document.getElementById("healthBadge"),
    modeBadge: document.getElementById("modeBadge"),
    dropZone: document.getElementById("dropZone"),
    dropHint: document.getElementById("dropHint"),
    fileInput: document.getElementById("fileInput"),
    sampleBtn: document.getElementById("sampleBtn"),
    canvas: document.getElementById("previewCanvas"),
    confSlider: document.getElementById("confSlider"),
    confVal: document.getElementById("confVal"),
    opacitySlider: document.getElementById("opacitySlider"),
    opacityVal: document.getElementById("opacityVal"),
    topkSlider: document.getElementById("topkSlider"),
    topkVal: document.getElementById("topkVal"),
    analyzeBtn: document.getElementById("analyzeBtn"),
    latencySummary: document.getElementById("latencySummary"),
    errorBanner: document.getElementById("errorBanner"),
    demoBanner: document.getElementById("demoBanner"),
    resultsContainer: document.getElementById("resultsContainer"),
    jsonViewer: document.getElementById("jsonViewer"),
    toggleJsonBtn: document.getElementById("toggleJsonBtn"),
    modelsGrid: document.getElementById("modelsGrid"),
    refreshModelsBtn: document.getElementById("refreshModelsBtn"),
    galleryForm: document.getElementById("galleryForm"),
    galleryStatus: document.getElementById("galleryStatus"),
    galleryItemsList: document.getElementById("galleryItemsList"),
    refreshGalleryBtn: document.getElementById("refreshGalleryBtn"),
  };

  const ctx = els.canvas.getContext("2d");

  async function checkHealth() {
    try {
      const res = await fetch("/health");
      const data = await res.json();
      els.healthBadge.textContent = `API v${data.version} · OK`;
      els.healthBadge.className = "badge badge-ok";
      if (data.demo_mode) {
        els.modeBadge.textContent = "Demo Preview Mode";
        els.modeBadge.className = "badge badge-warn";
        els.demoBanner.classList.remove("hidden");
      } else {
        els.modeBadge.textContent = `Serving: ${data.backend}`;
        els.modeBadge.className = "badge badge-ok";
      }
    } catch {
      els.healthBadge.textContent = "API Unreachable";
      els.healthBadge.className = "badge badge-err";
    }
  }

  function renderCanvas() {
    if (!state.imageEl) {
      ctx.clearRect(0, 0, els.canvas.width, els.canvas.height);
      return;
    }
    const iw = state.imageEl.naturalWidth || state.imageEl.width;
    const ih = state.imageEl.naturalHeight || state.imageEl.height;
    els.canvas.width = iw;
    els.canvas.height = ih;
    ctx.drawImage(state.imageEl, 0, 0, iw, ih);

    // Optional segmentation mask overlay
    const opacity = parseFloat(els.opacitySlider.value);
    if (state.maskImageEl && opacity > 0) {
      ctx.save();
      ctx.globalAlpha = opacity;
      ctx.drawImage(state.maskImageEl, 0, 0, iw, ih);
      ctx.restore();
    }

    // Optional bounding boxes overlay
    const det = state.lastResponse?.detection || (state.lastResponse?.task === "detection" ? state.lastResponse : null);
    if (det && Array.isArray(det.detections)) {
      const colors = ["#38bdf8", "#34d399", "#fbbf24", "#f472b6", "#a78bfa", "#fb923c"];
      det.detections.forEach((d, idx) => {
        const color = colors[idx % colors.length];
        const { x1, y1, x2, y2 } = d.bbox;
        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = Math.max(2, Math.round(Math.min(iw, ih) / 220));
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
        const label = `${d.label} ${(d.confidence * 100).toFixed(1)}%`;
        const fontSize = Math.max(12, Math.round(Math.min(iw, ih) / 38));
        ctx.font = `600 ${fontSize}px system-ui, sans-serif`;
        const tw = ctx.measureText(label).width + 12;
        const th = fontSize + 8;
        ctx.fillStyle = color;
        ctx.fillRect(x1, Math.max(0, y1 - th), tw, th);
        ctx.fillStyle = "#08101c";
        ctx.fillText(label, x1 + 6, Math.max(fontSize, y1 - 6));
        ctx.restore();
      });
    }
  }

  function loadImageFile(file) {
    state.imageFile = file;
    state.lastResponse = null;
    state.maskImageEl = null;
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      state.imageEl = img;
      els.dropHint.classList.add("hidden");
      els.analyzeBtn.disabled = false;
      els.errorBanner.classList.add("hidden");
      renderCanvas();
    };
    img.src = url;
  }

  function generateSampleScene() {
    const off = document.createElement("canvas");
    off.width = 720;
    off.height = 480;
    const c = off.getContext("2d");
    const grad = c.createLinearGradient(0, 0, 0, 480);
    grad.addColorStop(0, "#1e3a5f");
    grad.addColorStop(1, "#0f172a");
    c.fillStyle = grad;
    c.fillRect(0, 0, 720, 480);

    // Distinct high-contrast geometric objects for detection/segmentation smoke testing
    c.fillStyle = "#38bdf8";
    c.fillRect(85, 160, 170, 210);
    c.fillStyle = "#fbbf24";
    c.beginPath();
    c.arc(410, 250, 95, 0, Math.PI * 2);
    c.fill();
    c.fillStyle = "#34d399";
    c.beginPath();
    c.moveTo(560, 380);
    c.lineTo(665, 380);
    c.lineTo(612, 165);
    c.closePath();
    c.fill();
    c.fillStyle = "#e2e8f0";
    c.font = "700 22px system-ui, sans-serif";
    c.fillText("VisionForge Synthetic Test Scene", 24, 42);

    off.toBlob((blob) => {
      if (blob) {
        const file = new File([blob], "sample_scene.png", { type: "image/png" });
        loadImageFile(file);
      }
    }, "image/png");
  }

  function renderClassificationBlock(cls) {
    const rows = cls.predictions
      .map(
        (p) => `
      <div class="bar-row">
        <span>${p.label}</span>
        <div class="bar-track"><div class="bar-fill" style="width:${(p.confidence * 100).toFixed(1)}%"></div></div>
        <strong>${(p.confidence * 100).toFixed(1)}%</strong>
      </div>`
      )
      .join("");
    return `
      <div class="result-block">
        <div class="result-block-head">
          <h3>Classification (${cls.architecture})</h3>
          <span class="meta-text">v${cls.model_version} · ${cls.latency_ms} ms</span>
        </div>
        ${rows}
      </div>`;
  }

  function renderDetectionBlock(det) {
    const items = det.detections.length
      ? det.detections
          .map(
            (d) =>
              `<div class="chip">${d.label} <strong>${(d.confidence * 100).toFixed(1)}%</strong> [${Math.round(d.bbox.x1)},${Math.round(d.bbox.y1)}-${Math.round(d.bbox.x2)},${Math.round(d.bbox.y2)}]</div>`
          )
          .join("")
      : `<span class="meta-text">No objects above confidence threshold.</span>`;
    return `
      <div class="result-block">
        <div class="result-block-head">
          <h3>Object Detection (${det.count} found)</h3>
          <span class="meta-text">v${det.model_version} · ${det.latency_ms} ms</span>
        </div>
        <div class="chip-list">${items}</div>
      </div>`;
  }

  function renderSegmentationBlock(seg) {
    const chips = seg.classes
      .map(
        (c) => `
      <div class="chip">
        <span class="swatch" style="background:${c.color_hex}"></span>
        ${c.label}: <strong>${c.area_pct}%</strong>
      </div>`
      )
      .join("");
    return `
      <div class="result-block">
        <div class="result-block-head">
          <h3>Segmentation (${seg.architecture})</h3>
          <span class="meta-text">v${seg.model_version} · ${seg.latency_ms} ms</span>
        </div>
        <div class="chip-list">${chips}</div>
      </div>`;
  }

  function renderRecognitionBlock(rec) {
    const matches = rec.matches.length
      ? rec.matches
          .map(
            (m) => `
        <div class="bar-row">
          <span>${m.label}</span>
          <div class="bar-track"><div class="bar-fill" style="width:${Math.max(0, Math.min(100, m.similarity * 100)).toFixed(1)}%"></div></div>
          <strong>${m.similarity.toFixed(3)}</strong>
        </div>`
          )
          .join("")
      : `<span class="meta-text">Gallery empty — add items in the Visual Recognition Gallery tab.</span>`;
    return `
      <div class="result-block">
        <div class="result-block-head">
          <h3>Visual Recognition (${rec.embedding_dim}-d)</h3>
          <span class="meta-text">v${rec.model_version} · ${rec.latency_ms} ms</span>
        </div>
        ${matches}
      </div>`;
  }

  async function runAnalysis() {
    if (!state.imageFile) return;
    els.errorBanner.classList.add("hidden");
    els.analyzeBtn.disabled = true;
    els.analyzeBtn.textContent = "Analyzing...";

    const conf = parseFloat(els.confSlider.value);
    const topk = parseInt(els.topkSlider.value, 10);
    const form = new FormData();
    form.append("file", state.imageFile);

    let url = "/api/v1/analyze";
    if (state.task === "unified") {
      form.append("tasks", "classification,detection,segmentation,visual_recognition");
      form.append("top_k", String(topk));
      form.append("conf", String(conf));
    } else if (state.task === "classification") {
      url = `/api/v1/classify?top_k=${topk}`;
    } else if (state.task === "detection") {
      url = `/api/v1/detect?conf=${conf}`;
    } else if (state.task === "segmentation") {
      url = "/api/v1/segment";
    } else if (state.task === "visual_recognition") {
      url = `/api/v1/recognize?top_k=${topk}`;
    }

    try {
      const res = await fetch(url, { method: "POST", body: form });
      const payload = await res.json();
      if (!res.ok) {
        throw new Error(payload.detail || `HTTP ${res.status}`);
      }
      state.lastResponse = payload;
      els.jsonViewer.textContent = JSON.stringify(payload, null, 2);

      const cls = payload.classification || (payload.task === "classification" ? payload : null);
      const det = payload.detection || (payload.task === "detection" ? payload : null);
      const seg = payload.segmentation || (payload.task === "segmentation" ? payload : null);
      const rec = payload.visual_recognition || (payload.task === "visual_recognition" ? payload : null);

      const html = [];
      if (cls) html.push(renderClassificationBlock(cls));
      if (det) html.push(renderDetectionBlock(det));
      if (seg) html.push(renderSegmentationBlock(seg));
      if (rec) html.push(renderRecognitionBlock(rec));
      els.resultsContainer.innerHTML = html.join("");

      const totalMs = payload.total_latency_ms ?? payload.latency_ms ?? 0;
      els.latencySummary.textContent = `Completed in ${totalMs} ms${payload.demo_mode ? " (demo mode)" : ""}`;

      if (payload.demo_mode) {
        els.demoBanner.classList.remove("hidden");
      }

      if (seg && seg.mask_png_base64) {
        const maskImg = new Image();
        maskImg.onload = () => {
          state.maskImageEl = maskImg;
          renderCanvas();
        };
        maskImg.src = `data:image/png;base64,${seg.mask_png_base64}`;
      } else {
        state.maskImageEl = null;
        renderCanvas();
      }
    } catch (err) {
      els.errorBanner.textContent = `Inference error: ${err.message}`;
      els.errorBanner.classList.remove("hidden");
    } finally {
      els.analyzeBtn.disabled = false;
      els.analyzeBtn.textContent = "Run Analysis";
    }
  }

  async function loadModelsRegistry() {
    try {
      const res = await fetch("/api/v1/models");
      const models = await res.json();
      els.modelsGrid.innerHTML = models
        .map(
          (m) => `
        <div class="model-card">
          <div class="card-header" style="margin-bottom:0.25rem">
            <h3 style="text-transform:capitalize">${m.task.replace("_", " ")}</h3>
            <span class="badge ${m.loaded ? "badge-ok" : m.demo_mode ? "badge-warn" : "badge-muted"}">
              ${m.loaded ? "ONNX Loaded" : m.demo_mode ? "Demo Preview" : "Awaiting Weights"}
            </span>
          </div>
          <div class="model-kv"><span>Version</span><strong>v${m.active_version || "-"}</strong></div>
          <div class="model-kv"><span>Stage</span><strong>${m.stage || "-"}</strong></div>
          <div class="model-kv"><span>Architecture</span><strong>${m.architecture || "-"}</strong></div>
          <div class="model-kv"><span>Dataset</span><strong>${m.dataset || "-"}</strong></div>
          <div class="model-kv"><span>License</span><strong>${m.license || "-"}</strong></div>
          <div class="model-kv"><span>Artifact on Disk</span><strong>${m.artifact_present ? "Yes" : "No"}</strong></div>
        </div>`
        )
        .join("");
    } catch (err) {
      els.modelsGrid.innerHTML = `<div class="empty-state">Failed loading registry: ${err.message}</div>`;
    }
  }

  async function loadGallery() {
    try {
      const res = await fetch("/api/v1/index/items");
      const data = await res.json();
      if (!data.items.length) {
        els.galleryItemsList.innerHTML = `<div class="empty-state">No images indexed yet. Add a reference image on the left to test similarity retrieval.</div>`;
        return;
      }
      els.galleryItemsList.innerHTML = data.items
        .map((it) => `<div class="gallery-row"><strong>${it.id}</strong><span>${it.label}</span></div>`)
        .join("");
    } catch (err) {
      els.galleryItemsList.innerHTML = `<div class="empty-state">Error: ${err.message}</div>`;
    }
  }

  // Event wiring
  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".nav-tab").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".view").forEach((v) => v.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(`view-${btn.dataset.view}`).classList.add("active");
      if (btn.dataset.view === "registry") loadModelsRegistry();
      if (btn.dataset.view === "gallery") loadGallery();
    });
  });

  document.querySelectorAll(".task-pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".task-pill").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.task = btn.dataset.task;
    });
  });

  els.fileInput.addEventListener("change", (e) => {
    if (e.target.files?.[0]) loadImageFile(e.target.files[0]);
  });
  els.sampleBtn.addEventListener("click", generateSampleScene);
  els.analyzeBtn.addEventListener("click", runAnalysis);
  els.toggleJsonBtn.addEventListener("click", () => els.jsonViewer.classList.toggle("hidden"));
  els.refreshModelsBtn.addEventListener("click", loadModelsRegistry);
  els.refreshGalleryBtn.addEventListener("click", loadGallery);

  els.confSlider.addEventListener("input", () => (els.confVal.textContent = els.confSlider.value));
  els.topkSlider.addEventListener("input", () => (els.topkVal.textContent = els.topkSlider.value));
  els.opacitySlider.addEventListener("input", () => {
    els.opacityVal.textContent = els.opacitySlider.value;
    renderCanvas();
  });

  ["dragenter", "dragover"].forEach((evt) => {
    els.dropZone.addEventListener(evt, (e) => {
      e.preventDefault();
      els.dropZone.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((evt) => {
    els.dropZone.addEventListener(evt, (e) => {
      e.preventDefault();
      els.dropZone.classList.remove("dragover");
    });
  });
  els.dropZone.addEventListener("drop", (e) => {
    const file = e.dataTransfer?.files?.[0];
    if (file) loadImageFile(file);
  });

  els.galleryForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const file = document.getElementById("galleryFile").files?.[0];
    const itemId = document.getElementById("galleryId").value.trim();
    const label = document.getElementById("galleryLabel").value.trim();
    if (!file || !itemId || !label) return;
    const fd = new FormData();
    fd.append("file", file);
    fd.append("item_id", itemId);
    fd.append("label", label);
    els.galleryStatus.textContent = "Indexing...";
    try {
      const res = await fetch("/api/v1/index/add", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
      els.galleryStatus.textContent = `Indexed '${data.id}' (${data.label}). Gallery size: ${data.gallery_size}`;
      els.galleryForm.reset();
      loadGallery();
    } catch (err) {
      els.galleryStatus.textContent = `Error: ${err.message}`;
    }
  });

  checkHealth();
})();
