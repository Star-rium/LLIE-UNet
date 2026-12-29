(() => {
  const METRICS = ["MLI", "CI", "E", "AG", "PSNR", "SSIM"];

  const state = {
    meta: null,
    modelsById: {},
    images: [],
    filtered: [],
    modelId: "",
    splitId: "",
    imageId: "",
    clahe: true,
    clipLimit: 2.0,
    tileSize: 8,
    leftView: "restored", // "restored" | "input"
    mode: "compare",      // "compare" | "explainer"
    lastResponse: null,
    activeController: null,
    debounceTimer: null,
  };

  const el = {
    workspace: document.getElementById("workspace"),
    tabCompare: document.getElementById("tab-compare"),
    tabExplainer: document.getElementById("tab-explainer"),
    compareStage: document.getElementById("compare-stage"),
    compareSidebar: document.getElementById("compare-sidebar"),
    explainerStage: document.getElementById("explainer-stage"),
    openExplainerBtn: document.getElementById("open-explainer-btn"),
    expBackBtn: document.getElementById("exp-back-btn"),
    expSwitchZdce: document.getElementById("exp-switch-zdce"),
    modelSelect: document.getElementById("model-select"),
    splitSelect: document.getElementById("split-select"),
    deviceBadge: document.getElementById("device-badge"),
    latencyBadge: document.getElementById("latency-badge"),
    imageCount: document.getElementById("image-count"),
    searchInput: document.getElementById("search-input"),
    imageList: document.getElementById("image-list"),
    errorBanner: document.getElementById("error-banner"),
    restoredTitle: document.getElementById("restored-title"),
    restoredSubtitle: document.getElementById("restored-subtitle"),
    gtSubtitle: document.getElementById("gt-subtitle"),
    viewRestored: document.getElementById("view-restored"),
    viewInput: document.getElementById("view-input"),
    imgLeft: document.getElementById("img-left"),
    imgRight: document.getElementById("img-right"),
    loading: document.getElementById("loading-overlay"),
    metricsLeft: document.getElementById("metrics-left"),
    metricsRight: document.getElementById("metrics-right"),
    claheToggle: document.getElementById("clahe-toggle"),
    claheParams: document.getElementById("clahe-params"),
    clipRange: document.getElementById("clip-range"),
    clipValue: document.getElementById("clip-value"),
    tileGroup: document.getElementById("tile-group"),
    resetBtn: document.getElementById("reset-btn"),
    infoParadigm: document.getElementById("info-paradigm"),
    infoParams: document.getElementById("info-params"),
    infoVal: document.getElementById("info-val"),
    infoSize: document.getElementById("info-size"),
    tModel: document.getElementById("t-model"),
    tClahe: document.getElementById("t-clahe"),
    tTotal: document.getElementById("t-total"),
  };

  function showError(msg) {
    if (!msg) {
      el.errorBanner.hidden = true;
      el.errorBanner.textContent = "";
      return;
    }
    el.errorBanner.hidden = false;
    el.errorBanner.textContent = msg;
  }

  function formatMetric(key, val) {
    if (val === null || val === undefined || Number.isNaN(val)) return "—";
    if (key === "PSNR") return `${val.toFixed(2)} dB`;
    return val.toFixed(4);
  }

  function renderMetrics(container, data) {
    METRICS.forEach((key) => {
      const node = container.querySelector(`[data-m="${key}"]`);
      if (node) node.textContent = data ? formatMetric(key, data[key]) : "—";
    });
  }

  function syncLeftPane() {
    const resp = state.lastResponse;
    if (!resp) return;
    if (state.leftView === "input") {
      el.imgLeft.src = `/api/image?split=${encodeURIComponent(state.splitId)}&image_id=${encodeURIComponent(state.imageId)}&kind=low`;
      el.restoredTitle.textContent = "Input (thiếu sáng)";
      el.restoredSubtitle.textContent = resp.image.low_name;
      renderMetrics(el.metricsLeft, resp.metrics_input);
    } else {
      el.imgLeft.src = resp.restored_png;
      const suffix = resp.clahe.enabled ? ` + CLAHE (${resp.clahe.clip_limit.toFixed(1)}, ${resp.clahe.tile_size}×${resp.clahe.tile_size})` : "";
      el.restoredTitle.textContent = `${resp.model.label}${suffix}`;
      el.restoredSubtitle.textContent = `${resp.image.low_name} → khôi phục`;
      renderMetrics(el.metricsLeft, resp.metrics_restored);
    }
    el.viewRestored.classList.toggle("active", state.leftView === "restored");
    el.viewInput.classList.toggle("active", state.leftView === "input");
  }

  function updateModelInfo(model) {
    if (!model) return;
    el.infoParadigm.textContent = model.paradigm;
    el.infoParams.textContent = model.params.toLocaleString("vi-VN");
    el.infoVal.textContent = model.best_val_loss !== null ? model.best_val_loss.toFixed(6) : "—";
  }

  function syncClaheControls() {
    el.claheToggle.checked = state.clahe;
    el.claheParams.classList.toggle("disabled", !state.clahe);
    el.clipRange.value = String(state.clipLimit);
    el.clipValue.textContent = state.clipLimit.toFixed(1);
    el.tileGroup.querySelectorAll(".tile-btn").forEach((btn) => {
      btn.classList.toggle("active", Number(btn.dataset.tile) === state.tileSize);
    });
  }

  function renderImageList() {
    const q = el.searchInput.value.trim().toLowerCase();
    state.filtered = q
      ? state.images.filter((im) => im.id.includes(q) || im.low_name.toLowerCase().includes(q))
      : state.images;

    el.imageCount.textContent = String(state.filtered.length);
    const frag = document.createDocumentFragment();
    state.filtered.forEach((im) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `image-item${im.id === state.imageId ? " active" : ""}`;
      btn.setAttribute("role", "option");
      btn.setAttribute("aria-selected", im.id === state.imageId ? "true" : "false");
      btn.dataset.id = im.id;

      const thumb = document.createElement("img");
      thumb.loading = "lazy";
      thumb.alt = im.normal_name;
      thumb.src = `/api/thumb?split=${encodeURIComponent(state.splitId)}&image_id=${encodeURIComponent(im.id)}`;

      const meta = document.createElement("div");
      meta.className = "item-meta";
      const idEl = document.createElement("span");
      idEl.className = "item-id";
      idEl.textContent = `#${im.id}`;
      const nmEl = document.createElement("span");
      nmEl.className = "item-name";
      nmEl.textContent = im.low_name;
      meta.append(idEl, nmEl);

      btn.append(thumb, meta);
      btn.addEventListener("click", () => selectImage(im.id));
      frag.appendChild(btn);
    });

    el.imageList.innerHTML = "";
    el.imageList.appendChild(frag);
  }

  function markActiveItem() {
    el.imageList.querySelectorAll(".image-item").forEach((btn) => {
      const active = btn.dataset.id === state.imageId;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
      if (active) {
        btn.scrollIntoView({ block: "nearest" });
      }
    });
  }

  async function runEnhance() {
    if (!state.modelId || !state.splitId || !state.imageId) return;

    if (state.activeController) {
      state.activeController.abort();
    }
    const controller = new AbortController();
    state.activeController = controller;
    el.loading.hidden = false;
    showError("");

    const gtUrl = `/api/image?split=${encodeURIComponent(state.splitId)}&image_id=${encodeURIComponent(state.imageId)}&kind=normal`;
    if (el.imgRight.dataset.src !== gtUrl) {
      el.imgRight.src = gtUrl;
      el.imgRight.dataset.src = gtUrl;
    }

    try {
      const res = await fetch("/api/enhance", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: controller.signal,
        body: JSON.stringify({
          model_id: state.modelId,
          split: state.splitId,
          image_id: state.imageId,
          clahe: state.clahe,
          clip_limit: state.clipLimit,
          tile_size: state.tileSize,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || `HTTP ${res.status}`);
      }
      state.lastResponse = data;
      const sizeLabel = data.image.resized
        ? `${data.image.width}×${data.image.height} (gốc ${data.image.orig_width}×${data.image.orig_height})`
        : `${data.image.width}×${data.image.height}`;
      el.gtSubtitle.textContent = `${data.image.normal_name} (${sizeLabel})`;
      el.infoSize.textContent = sizeLabel;
      updateModelInfo(data.model);
      renderMetrics(el.metricsRight, data.metrics_gt);
      syncLeftPane();

      const hit = data.cache_hit ? " (cache)" : "";
      el.latencyBadge.textContent = `${data.timings_ms.total.toFixed(0)} ms${hit}`;
      el.tModel.textContent = `${data.timings_ms.model.toFixed(1)} ms${hit}`;
      el.tClahe.textContent = data.clahe.enabled ? `${data.timings_ms.clahe.toFixed(1)} ms` : "Tắt";
      el.tTotal.textContent = `${data.timings_ms.total.toFixed(1)} ms`;
    } catch (err) {
      if (err.name === "AbortError") return;
      showError(`Không thể xử lý ảnh: ${err.message}`);
    } finally {
      if (state.activeController === controller) {
        el.loading.hidden = true;
      }
    }
  }

  function scheduleEnhance(delay = 120) {
    clearTimeout(state.debounceTimer);
    state.debounceTimer = setTimeout(runEnhance, delay);
  }

  function setMode(nextMode) {
    state.mode = nextMode;
    const isExp = nextMode === "explainer";
    el.tabCompare.classList.toggle("active", !isExp);
    el.tabCompare.setAttribute("aria-selected", String(!isExp));
    el.tabExplainer.classList.toggle("active", isExp);
    el.tabExplainer.setAttribute("aria-selected", String(isExp));
    el.workspace.classList.toggle("mode-explainer", isExp);
    el.compareStage.hidden = isExp;
    el.compareSidebar.hidden = isExp;
    el.explainerStage.hidden = !isExp;
    if (isExp && window.ZDCEExplainer) {
      refreshExplainer();
    } else if (window.ZDCEExplainer) {
      window.ZDCEExplainer.closeModal();
    }
  }

  function refreshExplainer() {
    if (!window.ZDCEExplainer) return;
    window.ZDCEExplainer.refresh({
      modelId: state.modelId,
      splitId: state.splitId,
      imageId: state.imageId,
      clahe: state.clahe,
      clipLimit: state.clipLimit,
      tileSize: state.tileSize,
    });
  }

  function selectImage(id) {
    if (id === state.imageId) return;
    state.imageId = id;
    markActiveItem();
    runEnhance();
    if (state.mode === "explainer") refreshExplainer();
  }

  async function loadSplit(splitId) {
    state.splitId = splitId;
    const res = await fetch(`/api/images?split=${encodeURIComponent(splitId)}`);
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    state.images = data.images;
    state.imageId = state.images.length ? state.images[0].id : "";
    el.searchInput.value = "";
    renderImageList();
    if (state.imageId) {
      await runEnhance();
    }
  }

  async function init() {
    try {
      const res = await fetch("/api/meta");
      const meta = await res.json();
      if (!res.ok) throw new Error(meta.error || `HTTP ${res.status}`);
      state.meta = meta;
      el.deviceBadge.textContent = meta.device.toUpperCase();

      meta.models.forEach((m) => {
        state.modelsById[m.id] = m;
        const opt = document.createElement("option");
        opt.value = m.id;
        opt.textContent = `${m.label}`;
        el.modelSelect.appendChild(opt);
      });
      state.modelId = meta.default_model;
      el.modelSelect.value = state.modelId;
      updateModelInfo(state.modelsById[state.modelId]);

      meta.splits.forEach((s) => {
        const opt = document.createElement("option");
        opt.value = s.id;
        opt.textContent = `${s.label} (${s.count})`;
        el.splitSelect.appendChild(opt);
      });
      el.splitSelect.value = meta.default_split;

      syncClaheControls();
      await loadSplit(meta.default_split);
    } catch (err) {
      showError(`Lỗi khởi tạo giao diện: ${err.message}`);
    }
  }

  // Event bindings
  el.tabCompare.addEventListener("click", () => setMode("compare"));
  el.tabExplainer.addEventListener("click", () => setMode("explainer"));
  el.openExplainerBtn.addEventListener("click", () => setMode("explainer"));
  el.expBackBtn.addEventListener("click", () => setMode("compare"));
  if (el.expSwitchZdce) {
    el.expSwitchZdce.addEventListener("click", () => {
      state.modelId = "zero_dce_all";
      el.modelSelect.value = state.modelId;
      updateModelInfo(state.modelsById[state.modelId]);
      runEnhance();
      refreshExplainer();
    });
  }

  el.modelSelect.addEventListener("change", () => {
    state.modelId = el.modelSelect.value;
    updateModelInfo(state.modelsById[state.modelId]);
    runEnhance();
    if (state.mode === "explainer") refreshExplainer();
  });

  el.splitSelect.addEventListener("change", () => {
    loadSplit(el.splitSelect.value)
      .then(() => { if (state.mode === "explainer") refreshExplainer(); })
      .catch((err) => showError(err.message));
  });

  el.searchInput.addEventListener("input", renderImageList);

  el.viewRestored.addEventListener("click", () => {
    state.leftView = "restored";
    syncLeftPane();
  });
  el.viewInput.addEventListener("click", () => {
    state.leftView = "input";
    syncLeftPane();
  });

  el.claheToggle.addEventListener("change", () => {
    state.clahe = el.claheToggle.checked;
    syncClaheControls();
    runEnhance();
  });

  el.clipRange.addEventListener("input", () => {
    state.clipLimit = Number(el.clipRange.value);
    el.clipValue.textContent = state.clipLimit.toFixed(1);
    if (state.clahe) scheduleEnhance(120);
  });

  el.tileGroup.addEventListener("click", (e) => {
    const btn = e.target.closest(".tile-btn");
    if (!btn) return;
    state.tileSize = Number(btn.dataset.tile);
    syncClaheControls();
    if (state.clahe) runEnhance();
  });

  el.resetBtn.addEventListener("click", () => {
    state.clahe = true;
    state.clipLimit = 2.0;
    state.tileSize = 8;
    state.leftView = "restored";
    syncClaheControls();
    runEnhance();
  });

  // Keyboard ↑ / ↓ image navigation
  document.addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
    if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
    if (!state.filtered.length) return;
    e.preventDefault();
    const idx = state.filtered.findIndex((im) => im.id === state.imageId);
    const nextIdx = e.key === "ArrowDown"
      ? Math.min(state.filtered.length - 1, idx + 1)
      : Math.max(0, idx - 1);
    if (nextIdx !== idx) selectImage(state.filtered[nextIdx].id);
  });

  init();
})();
