(() => {
  const DEFAULT_SHOW = 8;

  const state = {
    overview: null,
    expanded: {},         // layerName -> boolean (show all channels)
    activeContext: null,  // { modelId, splitId, imageId, clahe, clipLimit, tileSize }
    overviewCtrl: null,
    neuronCtrl: null,
    pixelCtrl: null,
    modal: {
      open: false,
      kind: "conv",       // "conv" | "le_curve"
      layer: "",
      channel: 0,
      maxChannels: 1,
      y: 0,
      x: 0,
      width: 1,
      height: 1,
      locked: true,
      detail: null,
    },
    hoverTimer: null,
  };

  const el = {
    expTitle: document.getElementById("exp-title"),
    expSubtitle: document.getElementById("exp-subtitle"),
    expVerify: document.getElementById("exp-verify"),
    expError: document.getElementById("exp-error"),
    expContent: document.getElementById("exp-content"),
    expLoading: document.getElementById("exp-loading"),
    graphInner: document.getElementById("zdce-graph"),
    linksSvg: document.getElementById("zdce-links"),
    columns: document.getElementById("zdce-columns"),
    leSection: document.getElementById("le-section"),
    leSectionTitle: document.getElementById("le-section-title"),
    leStrip: document.getElementById("zdce-le-strip"),

    modal: document.getElementById("neuron-modal"),
    modalTitle: document.getElementById("modal-title"),
    modalSubtitle: document.getElementById("modal-subtitle"),
    modalPrev: document.getElementById("modal-prev"),
    modalNext: document.getElementById("modal-next"),
    modalClose: document.getElementById("modal-close"),
    modalLoading: document.getElementById("modal-loading"),

    convDetail: document.getElementById("conv-detail"),
    convInNote: document.getElementById("conv-in-note"),
    convInputsGrid: document.getElementById("conv-inputs-grid"),
    convPreImg: document.getElementById("conv-pre-img"),
    convPostImg: document.getElementById("conv-post-img"),
    convPreStats: document.getElementById("conv-pre-stats"),
    convPostStats: document.getElementById("conv-post-stats"),
    convPostCaption: document.getElementById("conv-post-caption"),
    pxKsize: document.getElementById("px-ksize"),
    pxCoord: document.getElementById("px-coord"),
    pxLockPill: document.getElementById("px-lock-pill"),
    pxTerms: document.getElementById("px-terms"),
    pxEquation: document.getElementById("px-equation"),

    leDetail: document.getElementById("le-detail"),
    leI0Img: document.getElementById("le-i0-img"),
    leAlphaImg: document.getElementById("le-alpha-img"),
    leCurrImg: document.getElementById("le-curr-img"),
    leAlphaCap: document.getElementById("le-alpha-cap"),
    leCurrCap: document.getElementById("le-curr-cap"),
    lePxCoord: document.getElementById("le-px-coord"),
    leSvg: document.getElementById("le-svg"),
    leRgbSummary: document.getElementById("le-rgb-summary"),
    leTbody: document.getElementById("le-tbody"),
  };

  function showErr(msg) {
    if (!msg) {
      el.expError.hidden = true;
      el.expError.textContent = "";
      return;
    }
    el.expError.hidden = false;
    el.expError.textContent = msg;
  }

  function fmt(n, dec = 4) {
    if (n === null || n === undefined || Number.isNaN(n)) return "—";
    return Number(n).toFixed(dec);
  }

  function fmtSigned(n, dec = 4) {
    if (n === null || n === undefined || Number.isNaN(n)) return "—";
    const v = Number(n);
    return (v >= 0 ? "+" : "") + v.toFixed(dec);
  }

  function fmtMetric(key, val) {
    if (val === null || val === undefined || Number.isNaN(val)) return "—";
    if (key === "PSNR") return `${Number(val).toFixed(2)} dB`;
    return Number(val).toFixed(4);
  }

  function drawDynamicLinks() {
    const ov = state.overview;
    if (!ov || !el.columns.children.length) {
      el.linksSvg.innerHTML = "";
      return;
    }
    const innerRect = el.graphInner.getBoundingClientRect();
    const w = Math.max(el.graphInner.scrollWidth, el.columns.scrollWidth + 24, innerRect.width);
    const h = Math.max(el.graphInner.scrollHeight, innerRect.height);
    el.linksSvg.setAttribute("viewBox", `0 0 ${w} ${h}`);
    el.linksSvg.setAttribute("width", String(w));
    el.linksSvg.setAttribute("height", String(h));

    const getBox = (name) => el.columns.querySelector(`[data-layer-col="${name}"]`);
    const parts = [];
    const order = ["input", ...ov.layers.map((l) => l.name), "output"];
    const orderIdx = Object.fromEntries(order.map((nm, i) => [nm, i]));

    // Draw main flow lines between adjacent columns (always crisp!)
    for (let i = 0; i < order.length - 1; i++) {
      const a = getBox(order[i]);
      const b = getBox(order[i + 1]);
      if (!a || !b) continue;
      const ra = a.getBoundingClientRect();
      const rb = b.getBoundingClientRect();
      const x1 = ra.right - innerRect.left;
      const x2 = rb.left - innerRect.left;
      const y = (ra.top - innerRect.top) + 48;
      parts.push(`<line x1="${x1}" y1="${y}" x2="${x2}" y2="${y}" class="link-main" />`);
      parts.push(`<polygon points="${x2 - 6},${y - 3.5} ${x2 - 6},${y + 3.5} ${x2},${y}" class="link-dot" />`);
    }

    // Draw dynamically discovered skip concatenation arcs (sorted by span so they never collide)
    const skips = (ov.links || [])
      .filter((lk) => lk.kind === "skip" && getBox(lk.from) && getBox(lk.to))
      .sort((a, b) => {
        const sa = Math.abs((orderIdx[a.to] ?? 0) - (orderIdx[a.from] ?? 0));
        const sb = Math.abs((orderIdx[b.to] ?? 0) - (orderIdx[b.from] ?? 0));
        return sa - sb;
      });

    skips.forEach((sk, si) => {
      const a = getBox(sk.from);
      const b = getBox(sk.to);
      const ra = a.getBoundingClientRect();
      const rb = b.getBoundingClientRect();
      const x1 = ra.left + ra.width / 2 - innerRect.left;
      const y1 = ra.top - innerRect.top;
      const x2 = rb.left + rb.width / 2 - innerRect.left;
      const y2 = rb.top - innerRect.top;
      const arch = 24 + si * 22;
      const cy = Math.max(8, Math.min(y1, y2) - arch);
      parts.push(
        `<path d="M ${x1} ${y1} C ${x1} ${cy}, ${x2} ${cy}, ${x2} ${y2}" class="link-skip" />` +
        `<circle cx="${x1}" cy="${y1}" r="3" class="link-dot" />` +
        `<polygon points="${x2 - 4},${y2 - 7} ${x2 + 4},${y2 - 7} ${x2},${y2}" class="link-dot" />` +
        `<text x="${(x1 + x2) / 2}" y="${cy + 10}" text-anchor="middle" class="link-label">${sk.label || `cat ${sk.from}`}</text>`
      );
    });

    // Dynamic top padding to keep skip arcs completely visible
    const neededTop = Math.max(20, skips.length * 24 + 28);
    el.graphInner.style.paddingTop = `${neededTop}px`;
    el.linksSvg.innerHTML = parts.join("");
  }

  function renderOverview(ov) {
    state.overview = ov;
    const skipCount = (ov.links || []).filter((l) => l.kind === "skip").length;
    el.expTitle.textContent = `${ov.model.label} — ${ov.layers.length} lớp Conv2d${skipCount ? ` · ${skipCount} skip` : ""}${ov.le_steps.length ? ` · LE-curve ×${ov.le_steps.length - 1}` : ""}`;
    const sizeText = ov.image.resized
      ? `${ov.image.width}×${ov.image.height} (gốc ${ov.image.orig_width}×${ov.image.orig_height})`
      : `${ov.image.width}×${ov.image.height}`;
    el.expSubtitle.textContent = `Ảnh #${ov.image.id} (${ov.image.low_name}) · ${sizeText} · ${ov.elapsed_ms.toFixed(0)} ms${ov.cache_hit ? " (cache)" : ""}`;
    el.expVerify.textContent = ov.le_steps.length
      ? `LE-curve Δ = ${ov.verify_diff.toExponential(1)}`
      : `${ov.model.params.toLocaleString("vi-VN")} tham số`;

    const frag = document.createDocumentFragment();

    // Column 0: Input (RGB + R/G/B grayscale channels)
    const inpCol = document.createElement("div");
    inpCol.className = "layer-col";
    inpCol.dataset.layerCol = "input";
    inpCol.innerHTML = `
      <div class="col-head">
        <span class="col-name">Input</span>
        <span class="col-meta">(1, 3, ${ov.image.height}, ${ov.image.width})</span>
      </div>
      <div class="input-preview-wrap">
        <img src="${ov.input.thumb}" alt="Input RGB" />
      </div>
      <div class="fmap-list"></div>
    `;
    const inpList = inpCol.querySelector(".fmap-list");
    ov.input.channels.forEach((ch) => {
      const tile = document.createElement("button");
      tile.type = "button";
      tile.className = "fmap-tile static";
      tile.title = `Kênh ${ch.label} | min=${ch.stats.min}, mean=${ch.stats.mean}, max=${ch.stats.max}`;
      tile.innerHTML = `<img src="${ch.thumb}" alt="${ch.label}" /><span>${ch.label}</span>`;
      tile.addEventListener("click", () => {
        if (ov.layers.length) openNeuronModal(ov.layers[0].name, 0);
      });
      inpList.appendChild(tile);
    });
    frag.appendChild(inpCol);

    // Dynamic Conv2d layer columns
    ov.layers.forEach((layer) => {
      const col = document.createElement("div");
      col.className = "layer-col";
      col.dataset.layerCol = layer.name;
      const isExpanded = !!state.expanded[layer.name];
      const showCount = isExpanded ? layer.out_channels : Math.min(DEFAULT_SHOW, layer.out_channels);
      const visibleIndices = layer.top_order.slice(0, showCount);
      const [kh, kw] = layer.kernel_size;
      const [sh, sw] = layer.spatial_shape;
      const grpTag = layer.groups > 1 ? ` · g=${layer.groups}` : "";

      col.innerHTML = `
        <div class="col-head">
          <span class="col-name" title="${layer.name}">${layer.label}${layer.has_skip ? ' <em class="tag-cat">+cat</em>' : ""}</span>
          <span class="col-meta">${layer.in_channels}→${layer.out_channels} · ${kh}×${kw}${grpTag} · ${layer.activation}</span>
          <span class="col-stats">${sh}×${sw} · μ=${fmt(layer.stats.mean, 3)}</span>
        </div>
        <div class="fmap-list ${isExpanded ? "expanded" : ""}"></div>
      `;
      const list = col.querySelector(".fmap-list");
      visibleIndices.forEach((idx) => {
        const ch = layer.channels[idx];
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "fmap-tile";
        btn.title = `${layer.name}[${ch.index}] (${ch.label}) | min=${ch.stats.min}, mean=${ch.stats.mean}, max=${ch.stats.max}, zero=${ch.stats.zero_pct}%`;
        btn.innerHTML = `<img src="${ch.thumb}" alt="${layer.name} ${ch.label}" /><span>${ch.label}</span>`;
        btn.addEventListener("click", () => openNeuronModal(layer.name, ch.index));
        list.appendChild(btn);
      });

      if (layer.out_channels > DEFAULT_SHOW) {
        const tog = document.createElement("button");
        tog.type = "button";
        tog.className = "col-toggle";
        tog.textContent = isExpanded
          ? `Thu gọn (${DEFAULT_SHOW}/${layer.out_channels})`
          : `Xem đủ ${layer.out_channels} kênh`;
        tog.addEventListener("click", () => {
          state.expanded[layer.name] = !state.expanded[layer.name];
          renderOverview(state.overview);
        });
        col.appendChild(tog);
      }

      frag.appendChild(col);
    });

    // Final Column: Dedicated Model Output right after the last layer!
    const out = ov.output;
    const outCol = document.createElement("div");
    outCol.className = "layer-col col-output";
    outCol.dataset.layerCol = "output";
    const m = out.metrics || {};
    const refClaheHtml = out.clahe_thumb
      ? `<div class="out-ref-item"><img src="${out.clahe_thumb}" alt="CLAHE" /><span>${out.clahe_label}</span></div>`
      : "";

    outCol.innerHTML = `
      <div class="col-head">
        <span class="col-name">Output (mô hình)</span>
        <span class="col-meta">${out.stage_label}</span>
        <span class="col-stats">(${out.shape.join(", ")}) · μ=${fmt(out.stats.mean, 3)}</span>
      </div>
      <button type="button" class="output-hero-btn" title="${out.has_le_curve ? "Bấm để soi đường cong LE-curve" : "Đầu ra trực tiếp của mô hình"}">
        <img src="${out.thumb}" alt="Model Output RGB" />
      </button>
      <div class="out-stats-line">min=${out.stats.min} · max=${out.stats.max}</div>
      <div class="out-mini-metrics">
        <div><span>MLI</span><strong>${fmtMetric("MLI", m.MLI)}</strong></div>
        <div><span>CI</span><strong>${fmtMetric("CI", m.CI)}</strong></div>
        <div><span>E</span><strong>${fmtMetric("E", m.E)}</strong></div>
        <div><span>AG</span><strong>${fmtMetric("AG", m.AG)}</strong></div>
        <div><span>PSNR</span><strong>${fmtMetric("PSNR", m.PSNR)}</strong></div>
        <div><span>SSIM</span><strong>${fmtMetric("SSIM", m.SSIM)}</strong></div>
      </div>
      <div class="out-ref-label">Tham chiếu</div>
      <div class="out-ref-grid">
        ${refClaheHtml}
        <div class="out-ref-item"><img src="${out.gt_thumb}" alt="Ground Truth" /><span>Ground Truth</span></div>
      </div>
    `;
    const heroBtn = outCol.querySelector(".output-hero-btn");
    heroBtn.addEventListener("click", () => {
      if (out.has_le_curve) {
        openLeModal(ov.le_steps.length - 1);
      }
    });
    frag.appendChild(outCol);

    el.columns.innerHTML = "";
    el.columns.appendChild(frag);

    // Optional LE-curve progression strip (shown only when model has LE-curve)
    if (ov.le_steps && ov.le_steps.length > 0) {
      el.leSection.hidden = false;
      el.leSectionTitle.textContent = `Chuỗi đường cong tăng cường ánh sáng LE-curve (${ov.le_steps.length - 1} vòng lặp)`;
      const leFrag = document.createDocumentFragment();
      ov.le_steps.forEach((st, idx) => {
        const card = document.createElement("button");
        card.type = "button";
        card.className = "le-card";
        const alphaHtml = idx > 0
          ? `<div class="le-alpha-mini"><img src="${ov.alpha_maps[idx - 1].thumb}" alt="alpha ${idx}" /><span>α<sub>${idx}</sub></span></div>`
          : `<div class="le-alpha-mini placeholder"><span>Gốc</span></div>`;
        card.innerHTML = `
          <img class="le-main-img" src="${st.thumb}" alt="${st.label}" />
          <div class="le-card-foot">
            <div>
              <strong>${st.label}</strong>
              <span class="meta-text">mean=${fmt(st.mean, 3)}</span>
            </div>
            ${alphaHtml}
          </div>
        `;
        card.addEventListener("click", () => openLeModal(idx));
        leFrag.appendChild(card);

        if (idx < ov.le_steps.length - 1 || ov.final_clahe) {
          const arr = document.createElement("span");
          arr.className = "le-arrow";
          arr.textContent = "→";
          leFrag.appendChild(arr);
        }
      });

      if (ov.final_clahe) {
        const cCard = document.createElement("div");
        cCard.className = "le-card final";
        cCard.innerHTML = `
          <img class="le-main-img" src="${ov.final_clahe.thumb}" alt="CLAHE output" />
          <div class="le-card-foot">
            <div>
              <strong>${ov.final_clahe.label}</strong>
              <span class="meta-text">mean=${fmt(ov.final_clahe.mean, 3)}</span>
            </div>
            <div class="le-alpha-mini placeholder"><span>L*</span></div>
          </div>
        `;
        leFrag.appendChild(cCard);
      }
      el.leStrip.innerHTML = "";
      el.leStrip.appendChild(leFrag);
    } else {
      el.leSection.hidden = true;
      el.leStrip.innerHTML = "";
    }

    requestAnimationFrame(() => requestAnimationFrame(drawDynamicLinks));
  }

  async function refresh(ctx) {
    state.activeContext = ctx;
    if (!ctx || !ctx.modelId || !ctx.imageId) return;
    el.expContent.hidden = false;
    showErr("");

    if (state.overviewCtrl) state.overviewCtrl.abort();
    const ctrl = new AbortController();
    state.overviewCtrl = ctrl;
    el.expLoading.hidden = false;

    try {
      const res = await fetch("/api/inspect/overview", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: ctrl.signal,
        body: JSON.stringify({
          model_id: ctx.modelId,
          split: ctx.splitId,
          image_id: ctx.imageId,
          clahe: ctx.clahe,
          clip_limit: ctx.clipLimit,
          tile_size: ctx.tileSize,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      renderOverview(data);
    } catch (err) {
      if (err.name === "AbortError") return;
      showErr(`Không thể trích xuất lớp mô hình: ${err.message}`);
    } finally {
      if (state.overviewCtrl === ctrl) {
        el.expLoading.hidden = true;
      }
    }
  }

  // ---- Modal helpers ----
  function syncPixelCursors() {
    const { y, x, width, height } = state.modal;
    const px = ((x + 0.5) / Math.max(1, width)) * 100;
    const py = ((y + 0.5) / Math.max(1, height)) * 100;
    el.modal.querySelectorAll(".pixel-cursor").forEach((cur) => {
      cur.hidden = false;
      cur.style.left = `${px}%`;
      cur.style.top = `${py}%`;
    });
  }

  function renderKernelGrid(kernel, patch) {
    const kh = kernel.length;
    const kw = kh ? kernel[0].length : 1;
    const wrap = document.createElement("div");
    wrap.className = "k3x3";
    wrap.style.gridTemplateColumns = `repeat(${kw}, minmax(0, 1fr))`;
    const maxAbs = Math.max(1e-4, ...kernel.flat().map((v) => Math.abs(v)));
    for (let r = 0; r < kh; r++) {
      for (let c = 0; c < kw; c++) {
        const kv = kernel[r][c];
        const cell = document.createElement("div");
        cell.className = `kcell ${kv >= 0 ? "pos" : "neg"}`;
        const t = Math.max(0, Math.min(1, (kv / maxAbs + 1) * 0.5));
        const g = Math.round(t * 255);
        cell.style.background = `rgb(${g}, ${g}, ${g})`;
        cell.style.color = g < 130 ? "#ffffff" : "#111111";
        cell.style.borderStyle = "solid";
        cell.style.borderColor = "#cbd5e1";
        cell.innerHTML = `<span class="kv">${fmtSigned(kv, 3)}</span>` + (patch ? `<span class="pv">${fmt(patch[r][c], 2)}</span>` : "");
        wrap.appendChild(cell);
      }
    }
    return wrap;
  }

  function renderConvPixelMath(pm) {
    const [kh, kw] = pm.kernel_size || [3, 3];
    el.pxKsize.textContent = `${kh}×${kw}`;
    el.pxCoord.textContent = `(y=${pm.y}, x=${pm.x})${pm.is_border ? " · biên pad" : ""}`;
    el.pxLockPill.textContent = state.modal.locked ? "Đang khóa · bấm để đổi" : "Đang rê chuột";
    syncPixelCursors();

    const frag = document.createDocumentFragment();
    pm.terms.forEach((tm) => {
      const card = document.createElement("div");
      card.className = "term-card";
      card.innerHTML = `
        <div class="term-head">
          <span class="term-name">${tm.label}</span>
          <span class="branch-pill ${tm.branch}">${tm.branch}</span>
        </div>
        <div class="term-grids"></div>
        <div class="term-sum">Σ(P⊙W) = <strong>${fmtSigned(tm.partial_sum, 5)}</strong></div>
      `;
      card.querySelector(".term-grids").appendChild(renderKernelGrid(tm.kernel, tm.patch));
      frag.appendChild(card);
    });
    el.pxTerms.innerHTML = "";
    el.pxTerms.appendChild(frag);

    const restText = pm.total_channels > pm.shown_channels
      ? ` + (${pm.total_channels - pm.shown_channels} kênh còn lại trong nhóm: ${fmtSigned(pm.rest_sum, 5)})`
      : "";
    el.pxEquation.innerHTML =
      `Top-${pm.shown_channels}: <strong>${fmtSigned(pm.shown_sum, 5)}</strong>${restText}` +
      ` + bias <strong>${fmtSigned(pm.bias, 5)}</strong>` +
      ` = z (<strong>${fmtSigned(pm.pre_act, 5)}</strong>)` +
      ` → ${pm.activation}(z) = <strong>${fmtSigned(pm.post_act, 5)}</strong>` +
      ` <span class="verify-tag">(PyTorch: ${fmtSigned(pm.post_torch, 5)}, sai lệch ${pm.abs_error.toExponential(1)})</span>`;
  }

  function renderLePixelMath(pm) {
    const nIters = pm.n_iters || pm.steps.length;
    el.lePxCoord.textContent = `(y=${pm.y}, x=${pm.x})`;
    syncPixelCursors();
    el.leRgbSummary.textContent =
      `RGB: (${pm.input_u8.join(", ")}) → (${pm.output_u8.join(", ")})  |  ` +
      `[${pm.input_rgb.map((v) => v.toFixed(3)).join(", ")}] → [${pm.output_rgb.map((v) => v.toFixed(3)).join(", ")}]`;

    el.leTbody.innerHTML = pm.steps.map((s) => `
      <tr>
        <td><strong>${s.n}</strong></td>
        <td>${fmt(s.R.prev, 3)} → <strong>${fmt(s.R.next, 3)}</strong> <span class="meta-inline">(α=${fmtSigned(s.R.alpha, 3)})</span></td>
        <td>${fmt(s.G.prev, 3)} → <strong>${fmt(s.G.next, 3)}</strong> <span class="meta-inline">(α=${fmtSigned(s.G.alpha, 3)})</span></td>
        <td>${fmt(s.B.prev, 3)} → <strong>${fmt(s.B.next, 3)}</strong> <span class="meta-inline">(α=${fmtSigned(s.B.alpha, 3)})</span></td>
      </tr>
    `).join("");

    const W = 420, H = 220, padL = 42, padR = 16, padT = 16, padB = 30;
    const pw = W - padL - padR, ph = H - padT - padB;
    const sx = (n) => padL + (n / Math.max(1, nIters)) * pw;
    const sy = (v) => padT + (1 - Math.max(0, Math.min(1, v))) * ph;

    const grid = [0, 0.25, 0.5, 0.75, 1.0].map((v) =>
      `<line x1="${padL}" y1="${sy(v)}" x2="${W - padR}" y2="${sy(v)}" class="le-grid" />` +
      `<text x="${padL - 6}" y="${sy(v) + 4}" text-anchor="end" class="le-axis-txt">${v.toFixed(2)}</text>`
    ).join("");
    const xTicks = Array.from({ length: nIters + 1 }, (_, n) =>
      `<text x="${sx(n)}" y="${H - 10}" text-anchor="middle" class="le-axis-txt">${n}</text>`
    ).join("");

    const series = [
      { key: "R", dash: "", width: 2.5, opacity: 1.0, label: "R (nét liền)" },
      { key: "G", dash: "6,3", width: 2.1, opacity: 0.78, label: "G (nét đứt)" },
      { key: "B", dash: "2,3", width: 2.1, opacity: 0.62, label: "B (nét chấm)" },
    ];
    const paths = series.map((sr, ci) => {
      const pts = [[0, pm.input_rgb[ci]]].concat(pm.steps.map((s) => [s.n, s[sr.key].next]));
      const d = pts.map(([n, v], i) => `${i === 0 ? "M" : "L"}${sx(n).toFixed(1)},${sy(v).toFixed(1)}`).join(" ");
      const dots = pts.map(([n, v]) => `<circle cx="${sx(n).toFixed(1)}" cy="${sy(v).toFixed(1)}" r="2.6" fill="#0E7C7B" fill-opacity="${sr.opacity}" />`).join("");
      return `<path d="${d}" fill="none" stroke="#0E7C7B" stroke-width="${sr.width}" stroke-opacity="${sr.opacity}" stroke-dasharray="${sr.dash}" />${dots}`;
    }).join("");

    const legend = series.map((sr, i) => {
      const lx = padL + 8 + i * 112;
      return `<line x1="${lx}" y1="${padT + 8}" x2="${lx + 20}" y2="${padT + 8}" stroke="#0E7C7B" stroke-width="${sr.width}" stroke-opacity="${sr.opacity}" stroke-dasharray="${sr.dash}" />` +
        `<text x="${lx + 24}" y="${padT + 12}" class="le-axis-txt">${sr.label}</text>`;
    }).join("");

    el.leSvg.innerHTML = grid + xTicks + paths + legend;
  }

  async function fetchPixelMath() {
    const ctx = state.activeContext;
    if (!ctx || !state.modal.open) return;
    if (state.pixelCtrl) state.pixelCtrl.abort();
    const ctrl = new AbortController();
    state.pixelCtrl = ctrl;

    try {
      const res = await fetch("/api/inspect/pixel", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: ctrl.signal,
        body: JSON.stringify({
          model_id: ctx.modelId,
          split: ctx.splitId,
          image_id: ctx.imageId,
          layer: state.modal.kind === "le_curve" ? "le_curve" : state.modal.layer,
          channel: state.modal.channel,
          y: state.modal.y,
          x: state.modal.x,
          top_k: 6,
        }),
      });
      const pm = await res.json();
      if (!res.ok) throw new Error(pm.error || `HTTP ${res.status}`);
      if (pm.kind === "le_curve") renderLePixelMath(pm);
      else renderConvPixelMath(pm);
    } catch (err) {
      if (err.name === "AbortError") return;
      el.pxEquation.textContent = `Lỗi tính pixel: ${err.message}`;
    }
  }

  function renderConvDetail(d) {
    el.convDetail.hidden = false;
    el.leDetail.hidden = true;
    const [kh, kw] = d.kernel_size;
    const [sh, sw] = d.stride;
    const [ph, pw] = d.padding;
    el.modalTitle.textContent = `${d.layer} · ${d.channel_label} (${d.activation})`;
    el.modalSubtitle.textContent =
      `in=${d.in_channels}${d.skip_src ? ` (skip: ${d.skip_src})` : ""} · kernel=${kh}×${kw} · s=${sh}×${sw} · p=${ph}×${pw}` +
      `${d.groups > 1 ? ` · groups=${d.groups}` : ""} · out=${d.height}×${d.width} · bias=${fmtSigned(d.bias, 6)}`;
    el.convInNote.textContent = d.in_per_group <= 3
      ? `(đủ ${d.in_per_group} kênh đầu vào trong nhóm)`
      : `(top-${d.inputs.length}/${d.in_per_group} theo độ lớn ‖W‖₂)`;
    el.convPostCaption.textContent = `Sau ${d.activation}`;
    el.convPreImg.src = d.pre_png;
    el.convPostImg.src = d.post_png;
    el.convPreStats.textContent = `min=${d.pre_stats.min} · μ=${d.pre_stats.mean} · max=${d.pre_stats.max}`;
    el.convPostStats.textContent = `min=${d.post_stats.min} · μ=${d.post_stats.mean} · max=${d.post_stats.max} · 0%=${d.post_stats.zero_pct}%`;

    const frag = document.createDocumentFragment();
    d.inputs.forEach((inp) => {
      const card = document.createElement("div");
      card.className = "in-card";
      card.innerHTML = `
        <div class="in-card-head">
          <span class="term-name">${inp.label}</span>
          <span class="branch-pill ${inp.branch}">${inp.branch}</span>
        </div>
        <img class="in-thumb" src="${inp.thumb}" alt="${inp.label}" />
        <div class="in-kernel-wrap"></div>
        <div class="meta-text">‖W‖₂ = ${inp.kernel_norm.toFixed(4)}</div>
      `;
      card.querySelector(".in-kernel-wrap").appendChild(renderKernelGrid(inp.kernel, null));
      frag.appendChild(card);
    });
    el.convInputsGrid.innerHTML = "";
    el.convInputsGrid.appendChild(frag);
  }

  function renderLeDetail(d) {
    el.convDetail.hidden = true;
    el.leDetail.hidden = false;
    el.modalTitle.textContent = `LE-curve · Bước I${d.step} / ${d.n_iters}`;
    el.modalSubtitle.textContent = `Iₙ = Iₙ₋₁ + αₙ ⊙ (Iₙ₋₁² − Iₙ₋₁) · bấm lên bất kỳ ảnh nào để xem đường cong RGB tại pixel đó`;
    el.leI0Img.src = d.i0_png;
    el.leAlphaImg.src = d.alpha_png;
    el.leCurrImg.src = d.i_curr_png;
    el.leAlphaCap.innerHTML = `Bản đồ α<sub>${d.alpha_step}</sub> (μ=${d.alpha_stats.mean})`;
    el.leCurrCap.innerHTML = `Sau vòng I<sub>${d.step}</sub> (μ=${d.curr_stats.mean})`;
  }

  async function openNeuronModal(layerName, channel) {
    const ctx = state.activeContext;
    if (!ctx) return;
    if (state.neuronCtrl) state.neuronCtrl.abort();
    const ctrl = new AbortController();
    state.neuronCtrl = ctrl;

    state.modal.open = true;
    state.modal.kind = "conv";
    state.modal.layer = layerName;
    state.modal.channel = channel;
    state.modal.locked = true;
    el.modal.hidden = false;
    el.modalLoading.hidden = false;

    try {
      const res = await fetch("/api/inspect/neuron", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: ctrl.signal,
        body: JSON.stringify({
          model_id: ctx.modelId,
          split: ctx.splitId,
          image_id: ctx.imageId,
          layer: layerName,
          channel,
          top_k: 6,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      state.modal.maxChannels = data.out_channels;
      state.modal.width = data.width;
      state.modal.height = data.height;
      state.modal.y = Math.floor(data.height / 2);
      state.modal.x = Math.floor(data.width / 2);
      state.modal.detail = data;
      renderConvDetail(data);
      await fetchPixelMath();
    } catch (err) {
      if (err.name === "AbortError") return;
      el.modalSubtitle.textContent = `Lỗi: ${err.message}`;
    } finally {
      if (state.neuronCtrl === ctrl) {
        el.modalLoading.hidden = true;
      }
    }
  }

  async function openLeModal(step) {
    const ctx = state.activeContext;
    if (!ctx) return;
    if (state.neuronCtrl) state.neuronCtrl.abort();
    const ctrl = new AbortController();
    state.neuronCtrl = ctrl;

    state.modal.open = true;
    state.modal.kind = "le_curve";
    state.modal.layer = "le_curve";
    state.modal.channel = step;
    state.modal.locked = true;
    el.modal.hidden = false;
    el.modalLoading.hidden = false;

    try {
      const res = await fetch("/api/inspect/neuron", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: ctrl.signal,
        body: JSON.stringify({
          model_id: ctx.modelId,
          split: ctx.splitId,
          image_id: ctx.imageId,
          layer: "le_curve",
          channel: step,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      state.modal.maxChannels = data.n_iters + 1;
      state.modal.width = data.width;
      state.modal.height = data.height;
      state.modal.y = Math.floor(data.height / 2);
      state.modal.x = Math.floor(data.width / 2);
      state.modal.detail = data;
      renderLeDetail(data);
      await fetchPixelMath();
    } catch (err) {
      if (err.name === "AbortError") return;
      el.modalSubtitle.textContent = `Lỗi: ${err.message}`;
    } finally {
      if (state.neuronCtrl === ctrl) {
        el.modalLoading.hidden = true;
      }
    }
  }

  function closeModal() {
    state.modal.open = false;
    el.modal.hidden = true;
    if (state.neuronCtrl) state.neuronCtrl.abort();
    if (state.pixelCtrl) state.pixelCtrl.abort();
  }

  function stepChannel(delta) {
    if (!state.modal.open) return;
    const n = Math.max(1, state.modal.maxChannels);
    const next = (state.modal.channel + delta + n) % n;
    if (state.modal.kind === "le_curve") openLeModal(next);
    else openNeuronModal(state.modal.layer, next);
  }

  el.modal.querySelectorAll(".interactive-map").forEach((box) => {
    const computeCoords = (evt) => {
      const img = box.querySelector("img");
      if (!img) return null;
      const rect = img.getBoundingClientRect();
      if (!rect.width || !rect.height) return null;
      const fx = Math.max(0, Math.min(0.9999, (evt.clientX - rect.left) / rect.width));
      const fy = Math.max(0, Math.min(0.9999, (evt.clientY - rect.top) / rect.height));
      return {
        x: Math.floor(fx * state.modal.width),
        y: Math.floor(fy * state.modal.height),
      };
    };
    box.addEventListener("click", (evt) => {
      const pt = computeCoords(evt);
      if (!pt) return;
      state.modal.x = pt.x;
      state.modal.y = pt.y;
      state.modal.locked = true;
      fetchPixelMath();
    });
    box.addEventListener("mousemove", (evt) => {
      if (state.modal.locked) return;
      const pt = computeCoords(evt);
      if (!pt) return;
      state.modal.x = pt.x;
      state.modal.y = pt.y;
      clearTimeout(state.hoverTimer);
      state.hoverTimer = setTimeout(fetchPixelMath, 60);
    });
  });

  el.modalPrev.addEventListener("click", () => stepChannel(-1));
  el.modalNext.addEventListener("click", () => stepChannel(1));
  el.modalClose.addEventListener("click", closeModal);
  el.modal.addEventListener("click", (evt) => {
    if (evt.target === el.modal) closeModal();
  });
  document.addEventListener("keydown", (evt) => {
    if (!state.modal.open) return;
    if (evt.key === "Escape") closeModal();
    if (evt.key === "ArrowLeft") stepChannel(-1);
    if (evt.key === "ArrowRight") stepChannel(1);
  });

  window.addEventListener("resize", () => {
    if (state.overview) requestAnimationFrame(drawDynamicLinks);
  });

  window.ZDCEExplainer = {
    refresh,
    drawSkipConnections: drawDynamicLinks,
    closeModal,
    isZeroDCE: () => true,
  };
})();
