/* RH-H3 Studio V2 — Clean Live & Video Generation Console */
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);

  // ===== Global App State =====
  const state = {
    ws: localStorage.getItem("rh_v2_ws") === "video" ? "video" : "live",
    caps: {},
    liveStatus: {},
    hosts: [],
    selectedHostId: "",
    liveEpochAttached: -1,
    liveStartingLocal: false,
    liveStartingAt: 0,
    liveStartTimer: null,
    switching: null, // { targetHostId, targetName, fromSessionVersion, startedAt, timer }
    lastLiveErrorShown: "",
    mseAbort: null,
    mseObjUrl: "",
    mseGovTimer: null,
    streamAttached: false,
    lastSyncedWindow: null,
    lastSyncedHost: "",
    recording: false,
    localChatFeed: [],

    // Quick-cast new host draft
    qc: {
      imagePath: "",
      imagePreviewUrl: "",
      rawImageUrl: "",
      rawFileName: "portrait.jpg",
      audioPath: "",
      audioName: "",
      uploading: false,
      aspect: "768x1344",
    },

    // Minimal Live UI Controls: Reference Image 2 hot-swap & optional emotion sliders
    liveControls: {
      ref2_path: "",
      ref2_url: "",
      ref2_role: "auto",
      ref2_desc: "",
      ref2_short_edge: 256,
      emotion_sliders: { gentle: 0, shy: 0, jealous: 0, dark: 0, cute: 0 },
    },
    ref2Presets: [],
    ref2Draft: null, // { path, url, role } — staged locally until director clicks ⚡ 触发
    ref2Uploading: false,
    lcBusy: false,

    // Video composer state
    vMode: "omni", // t2v | i2v | omni
    refs: {
      images: [], // { path, url, name }
      videos: [], // { path, url, name, includeAudio }
      audios: [], // { path, url, name }
    },
    atMenuOpen: false,
    atItems: [],
    atActiveIdx: 0,
    atStartPos: -1,

    // Active video render / history
    activeJob: null, // { type: 'quick'|'cinema', id, startedAt, es?, timer? }
    history: [], // merged quick clips + cinema projects
    selectedHistoryKey: "",
    playingAudioUrl: "",
  };

  // ===== Helpers =====
  function toast(msg, kind = "") {
    const wrap = $("toastWrap");
    if (!wrap) return;
    const el = document.createElement("div");
    el.className = `toast ${kind}`;
    el.textContent = msg;
    wrap.appendChild(el);
    setTimeout(() => {
      el.style.opacity = "0";
      el.style.transition = "opacity 0.25s";
      setTimeout(() => el.remove(), 260);
    }, 3200);
  }

  async function api(url, opts = {}) {
    const res = await fetch(url, opts);
    let data = {};
    try {
      data = await res.json();
    } catch (_) {
      data = { ok: false, error: `HTTP ${res.status}` };
    }
    if (!res.ok || data.ok === false) {
      throw new Error(data.error || `请求失败 (HTTP ${res.status})`);
    }
    return data;
  }

  function esc(str) {
    return String(str || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function hostById(hid) {
    return state.hosts.find((h) => h.host_id === hid) || null;
  }

  // ===== Workspace Switcher =====
  function setWorkspace(ws) {
    state.ws = ws === "video" ? "video" : "live";
    localStorage.setItem("rh_v2_ws", state.ws);
    $("tabLive").classList.toggle("active", state.ws === "live");
    $("tabVideo").classList.toggle("active", state.ws === "video");
    $("wsLive").classList.toggle("active", state.ws === "live");
    $("wsVideo").classList.toggle("active", state.ws === "video");
    if (state.ws === "video") {
      detachLiveStream();
      loadVideoHistory();
    } else if (state.liveStatus.live_alive) {
      attachLiveStream(state.liveStatus.stream_epoch || 0);
    }
  }

  // ===== Capabilities & Engine Pill =====
  function renderEnginePill() {
    const pill = $("enginePill");
    const txt = $("enginePillText");
    const st = state.liveStatus;
    const c = state.caps;

    pill.classList.remove("ok", "live", "warn");
    if (state.switching) {
      pill.classList.add("warn");
      txt.textContent = `热切中 · ${state.switching.targetName}`;
    } else if (st.live_alive) {
      pill.classList.add("live");
      txt.textContent = `直播中 · ${st.host_name || st.host_id || "在线"}`;
    } else if (st.live_starting || state.liveStartingLocal) {
      pill.classList.add("warn");
      txt.textContent = "直播启动中...";
    } else if (state.activeJob) {
      pill.classList.add("warn");
      txt.textContent = "视频生成中...";
    } else if (c.serve_ready) {
      pill.classList.add("ok");
      const g = c.gpus || 8;
      txt.textContent = `${g}×5090 就绪`;
    } else if (c.serve_online) {
      pill.classList.add("warn");
      txt.textContent = "模型预热中...";
    } else {
      txt.textContent = "引擎未连接";
    }
  }

  async function refreshCapabilities() {
    try {
      const c = await api("/api/v1/capabilities");
      state.caps = c;
      renderEnginePill();
    } catch (_) {
      renderEnginePill();
    }
  }

  // ===== Hosts Loader =====
  async function loadHosts() {
    try {
      const data = await api("/api/v1/hosts");
      const raw = data.hosts || [];
      // Put installed/valid hosts first, custom hosts near top for immediate visibility
      raw.sort((a, b) => {
        const ai = a.assets_installed && a.valid ? 1 : 0;
        const bi = b.assets_installed && b.valid ? 1 : 0;
        if (ai !== bi) return bi - ai;
        const ac = String(a.host_id || "").startsWith("custom_") ? 1 : 0;
        const bc = String(b.host_id || "").startsWith("custom_") ? 1 : 0;
        if (ac !== bc) return bc - ac;
        return String(a.host_id || "").localeCompare(String(b.host_id || ""));
      });
      state.hosts = raw;

      if (!state.selectedHostId && raw.length) {
        const pref =
          raw.find((h) => h.host_id === state.liveStatus.host_id) ||
          raw.find((h) => h.assets_installed && String(h.host_id).includes("linxi")) ||
          raw.find((h) => h.assets_installed) ||
          raw[0];
        if (pref) state.selectedHostId = pref.host_id;
      }

      renderHostGrid();
      renderHostRefDropdown();
      renderLiveStage();
    } catch (err) {
      toast(`加载角色失败：${err.message}`, "err");
    }
  }

  function renderHostGrid() {
    const grid = $("hostGrid");
    const installed = state.hosts.filter((h) => h.assets_installed !== false);
    $("hostCount").textContent = String(installed.length);
    const liveHid = state.liveStatus.live_alive ? state.liveStatus.host_id : "";
    const swHid = state.switching ? state.switching.targetHostId : "";

    grid.innerHTML = installed
      .map((h) => {
        const isSw = swHid && h.host_id === swHid;
        const isLive = !isSw && liveHid && h.host_id === liveHid;
        const isSel = h.host_id === state.selectedHostId;
        const name = h.name || h.display_title || h.host_id;
        const sub = h.scene_tag || (h.language === "en" ? "EN" : "中文");
        const imgHtml = h.avatar_url
          ? `<img class="host-thumb" src="${esc(h.avatar_url)}" alt="${esc(name)}" loading="lazy" />`
          : `<div class="host-thumb"></div>`;
        const cls = isSw ? "switching" : isLive ? "on-air" : isSel ? "selected" : "";
        const badgeHtml = isSw
          ? `<span class="host-switch-tag">切换中...</span>`
          : isLive
          ? `<span class="host-live-tag">LIVE</span>`
          : "";
        return `
          <div class="host-card ${cls}" data-hid="${esc(h.host_id)}">
            <div class="host-thumb-wrap">
              ${imgHtml}
              ${badgeHtml}
              <span class="host-aspect">${esc(h.aspect || "9:16")}</span>
            </div>
            <div class="host-info">
              <div class="host-name">${esc(name)}</div>
              <div class="host-sub">${esc(sub)}</div>
            </div>
          </div>`;
      })
      .join("");

    grid.querySelectorAll(".host-card").forEach((card) => {
      card.addEventListener("click", () => onSelectHostCard(card.dataset.hid));
    });
  }

  function startSwitching(targetHostId, targetName) {
    clearSwitching();
    const startedAt = Date.now();
    const fromSessionVersion = Number(state.liveStatus.session_version || 0);
    $("switchTitle").textContent = `正在热切角色：${targetName}`;
    $("switchSub").textContent = "正在重新编码人像前缀与人设 · 0.0s";
    $("liveSwitchOverlay").classList.remove("hidden");

    const timer = setInterval(() => {
      if (!state.switching) return;
      const sec = (Date.now() - startedAt) / 1000;
      $("switchSub").textContent = `正在重新编码人像前缀与人设 · ${sec.toFixed(1)}s`;
      if (sec >= 35) {
        clearSwitching();
        toast("切换等待超时，请检查当前画面状态", "err");
      }
    }, 200);

    state.switching = { targetHostId, targetName, fromSessionVersion, startedAt, timer };
    renderHostGrid();
    renderEnginePill();
  }

  function clearSwitching(doneLabel = "") {
    if (state.switching) {
      if (state.switching.timer) clearInterval(state.switching.timer);
      state.switching = null;
    }
    const ov = $("liveSwitchOverlay");
    if (ov) ov.classList.add("hidden");
    renderHostGrid();
    renderEnginePill();
    if (doneLabel) {
      toast(`已切换至「${doneLabel}」`, "ok");
    }
  }

  function startLiveWaitTimer() {
    stopLiveWaitTimer();
    state.liveStartingAt = Date.now();
    state.liveStartTimer = setInterval(() => {
      if (!state.liveStartingLocal && !state.liveStatus.live_starting) {
        stopLiveWaitTimer();
        return;
      }
      const sec = ((Date.now() - state.liveStartingAt) / 1000).toFixed(1);
      const sub = $("offlineSub");
      if (sub && !state.liveStatus.live_alive) {
        sub.textContent = `正在编码人像前缀与启动音画流 · 已等待 ${sec}s`;
      }
    }, 200);
  }

  function stopLiveWaitTimer() {
    if (state.liveStartTimer) {
      clearInterval(state.liveStartTimer);
      state.liveStartTimer = null;
    }
  }

  async function onSelectHostCard(hid) {
    if (!hid) return;
    const h = hostById(hid);
    const label = h ? h.name || h.host_id : hid;

    if (state.liveStatus.live_alive) {
      if (state.switching) {
        toast("正在热切角色中，请稍候...", "err");
        return;
      }
      if (hid === state.liveStatus.host_id) {
        return;
      }
      state.selectedHostId = hid;
      startSwitching(hid, label);
      try {
        await api("/api/v1/session/switch", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            host: hid,
            width: h ? h.width || 0 : 0,
            height: h ? h.height || 0 : 0,
          }),
        });
      } catch (err) {
        clearSwitching();
        toast(`切换失败：${err.message}`, "err");
      }
      return;
    }

    state.selectedHostId = hid;
    renderHostGrid();
    renderLiveStage();
  }

  // ===== Quick Cast New Persona (Image + Resolution + Cropper + Persona Text) =====
  const QC_ASPECT_OPTIONS = [
    { val: "768x1344", w: 768, h: 1344, ratio: 768 / 1344 },
    { val: "768x1024", w: 768, h: 1024, ratio: 768 / 1024 },
    { val: "768x1152", w: 768, h: 1152, ratio: 768 / 1152 },
    { val: "768x768", w: 768, h: 768, ratio: 1.0 },
    { val: "1024x768", w: 1024, h: 768, ratio: 1024 / 768 },
    { val: "1152x768", w: 1152, h: 768, ratio: 1152 / 768 },
    { val: "1344x768", w: 1344, h: 768, ratio: 1344 / 768 },
    { val: "1536x672", w: 1536, h: 672, ratio: 1536 / 672 },
  ];

  function parseQcAspect(val) {
    return QC_ASPECT_OPTIONS.find((o) => o.val === val) || QC_ASPECT_OPTIONS[0];
  }

  function nearestQcAspect(natW, natH) {
    if (!natW || !natH) return "768x1344";
    const r = natW / natH;
    let best = QC_ASPECT_OPTIONS[0];
    let bestDiff = Infinity;
    for (const o of QC_ASPECT_OPTIONS) {
      const diff = Math.abs(Math.log(r / o.ratio));
      if (diff < bestDiff) {
        bestDiff = diff;
        best = o;
      }
    }
    return best.val;
  }

  function setQcAspectValue(val) {
    const opt = parseQcAspect(val);
    state.qc.aspect = opt.val;
    if ($("qcAspectSelect")) $("qcAspectSelect").value = opt.val;
    if ($("qcCropAspectSelect")) $("qcCropAspectSelect").value = opt.val;
  }

  const qcCrop = {
    img: null,
    aspectVal: "768x1344",
    zoom: 1,
    cx: 0.5, // normalized center in source image
    cy: 0.5,
    dragging: false,
    lastX: 0,
    lastY: 0,
    rect: null,
  };

  function _computeCropBox(stageW, stageH, targetRatio) {
    const pad = 22;
    const availW = Math.max(80, stageW - pad * 2);
    const availH = Math.max(80, stageH - pad * 2);
    let bw = availW;
    let bh = bw / targetRatio;
    if (bh > availH) {
      bh = availH;
      bw = bh * targetRatio;
    }
    return { x: (stageW - bw) / 2, y: (stageH - bh) / 2, w: bw, h: bh };
  }

  function _clampCropCenter(img, targetRatio, zoom, cx, cy) {
    const iw = img.naturalWidth || img.width || 1;
    const ih = img.naturalHeight || img.height || 1;
    const srcRatio = iw / ih;
    // Cover-fit crop dimensions in normalized [0..1] image coords at zoom
    let normW, normH;
    if (srcRatio > targetRatio) {
      normH = 1 / zoom;
      normW = (ih * normH * targetRatio) / iw;
    } else {
      normW = 1 / zoom;
      normH = (iw * normW) / (ih * targetRatio);
    }
    const halfW = normW / 2;
    const halfH = normH / 2;
    return {
      normW,
      normH,
      cx: Math.max(halfW, Math.min(1 - halfW, cx)),
      cy: Math.max(halfH, Math.min(1 - halfH, cy)),
    };
  }

  function renderQcCropCanvas() {
    const canvas = $("qcCropCanvas");
    const stage = $("qcCropStage");
    if (!canvas || !stage || !qcCrop.img) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const sw = Math.max(200, stage.clientWidth || 560);
    const sh = Math.max(200, stage.clientHeight || 400);
    if (canvas.width !== Math.round(sw * dpr) || canvas.height !== Math.round(sh * dpr)) {
      canvas.width = Math.round(sw * dpr);
      canvas.height = Math.round(sh * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, sw, sh);

    const opt = parseQcAspect(qcCrop.aspectVal);
    const box = _computeCropBox(sw, sh, opt.ratio);
    const cl = _clampCropCenter(qcCrop.img, opt.ratio, qcCrop.zoom, qcCrop.cx, qcCrop.cy);
    qcCrop.cx = cl.cx;
    qcCrop.cy = cl.cy;
    qcCrop.rect = { box, cl };

    const iw = qcCrop.img.naturalWidth;
    const ih = qcCrop.img.naturalHeight;
    // Map normalized crop window (cl.cx, cl.cy, cl.normW, cl.normH) onto box
    const drawScaleX = box.w / (cl.normW * iw);
    const drawScaleY = box.h / (cl.normH * ih);
    const dx = box.x - (cl.cx - cl.normW / 2) * iw * drawScaleX;
    const dy = box.y - (cl.cy - cl.normH / 2) * ih * drawScaleY;
    const dw = iw * drawScaleX;
    const dh = ih * drawScaleY;

    ctx.drawImage(qcCrop.img, dx, dy, dw, dh);

    // Dim outside crop area
    ctx.save();
    ctx.fillStyle = "rgba(4, 7, 13, 0.68)";
    ctx.beginPath();
    ctx.rect(0, 0, sw, sh);
    ctx.rect(box.x, box.y, box.w, box.h);
    ctx.fill("evenodd");
    ctx.restore();

    // Crop frame & rule-of-thirds grid
    ctx.strokeStyle = "rgba(147, 197, 253, 0.9)";
    ctx.lineWidth = 1.5;
    ctx.strokeRect(box.x, box.y, box.w, box.h);
    ctx.strokeStyle = "rgba(255, 255, 255, 0.24)";
    ctx.lineWidth = 1;
    for (let k = 1; k <= 2; k++) {
      const gx = box.x + (box.w * k) / 3;
      const gy = box.y + (box.h * k) / 3;
      ctx.beginPath();
      ctx.moveTo(gx, box.y);
      ctx.lineTo(gx, box.y + box.h);
      ctx.moveTo(box.x, gy);
      ctx.lineTo(box.x + box.w, gy);
      ctx.stroke();
    }
  }

  function resetQcCropView(focusTop = true) {
    qcCrop.zoom = 1;
    qcCrop.cx = 0.5;
    qcCrop.cy = focusTop ? 0.35 : 0.5;
    if ($("qcCropZoom")) $("qcCropZoom").value = "1";
    if ($("qcCropZoomVal")) $("qcCropZoomVal").textContent = "1.00×";
    renderQcCropCanvas();
  }

  function openQcCropper(autoFitAspect = false) {
    const srcUrl = state.qc.rawImageUrl || state.qc.imagePreviewUrl;
    if (!srcUrl) {
      toast("请先上传一张角色图片", "err");
      return;
    }
    const img = new Image();
    img.onload = () => {
      qcCrop.img = img;
      if (autoFitAspect) {
        setQcAspectValue(nearestQcAspect(img.naturalWidth, img.naturalHeight));
      }
      qcCrop.aspectVal = state.qc.aspect || "768x1344";
      if ($("qcCropAspectSelect")) $("qcCropAspectSelect").value = qcCrop.aspectVal;
      $("qcCropModal").classList.remove("hidden");
      requestAnimationFrame(() => resetQcCropView(true));
    };
    img.onerror = () => toast("无法读取图片进行裁切", "err");
    img.src = srcUrl;
  }

  function closeQcCropper() {
    $("qcCropModal").classList.add("hidden");
    qcCrop.dragging = false;
  }

  async function applyQcCrop() {
    if (!qcCrop.img || !qcCrop.rect) return;
    const opt = parseQcAspect(qcCrop.aspectVal);
    setQcAspectValue(opt.val);
    const { cl } = qcCrop.rect;
    const iw = qcCrop.img.naturalWidth;
    const ih = qcCrop.img.naturalHeight;
    const sx = Math.max(0, (cl.cx - cl.normW / 2) * iw);
    const sy = Math.max(0, (cl.cy - cl.normH / 2) * ih);
    const sWidth = Math.min(iw - sx, cl.normW * iw);
    const sHeight = Math.min(ih - sy, cl.normH * ih);

    const out = document.createElement("canvas");
    out.width = opt.w;
    out.height = opt.h;
    const ctx = out.getContext("2d");
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(qcCrop.img, sx, sy, sWidth, sHeight, 0, 0, opt.w, opt.h);

    const applyBtn = $("qcCropApplyBtn");
    applyBtn.disabled = true;
    try {
      const blob = await new Promise((resolve) => out.toBlob(resolve, "image/jpeg", 0.94));
      if (!blob) throw new Error("canvas export failed");
      if (state.qc.imagePreviewUrl && state.qc.imagePreviewUrl !== state.qc.rawImageUrl) {
        URL.revokeObjectURL(state.qc.imagePreviewUrl);
      }
      const prevUrl = URL.createObjectURL(blob);
      state.qc.imagePreviewUrl = prevUrl;
      $("qcImgPreview").src = prevUrl;
      $("qcImgPreview").classList.remove("hidden");
      $("qcImgEmpty").classList.add("hidden");
      $("qcCropBtn").classList.remove("hidden");
      $("qcClearBtn").classList.remove("hidden");

      const baseName = (state.qc.rawFileName || "portrait").replace(/\.[^.]+$/, "");
      const croppedFile = new File([blob], `${baseName}_crop_${opt.w}x${opt.h}.jpg`, { type: "image/jpeg" });
      const fd = new FormData();
      fd.append("file", croppedFile);
      state.qc.uploading = true;
      const up = await api("/api/v1/session/upload?kind=image", { method: "POST", body: fd });
      state.qc.imagePath = up.path;
      closeQcCropper();
      toast(`已裁切为 ${opt.w}×${opt.h}，输入人设即可上播`, "ok");
    } catch (err) {
      toast(`裁切上传失败：${err.message}`, "err");
    } finally {
      state.qc.uploading = false;
      applyBtn.disabled = false;
    }
  }

  async function handleQuickCastImageFile(file) {
    if (!file) return;
    const ext = (file.name || "").toLowerCase();
    if (!/\.(png|jpg|jpeg|webp)$/.test(ext)) {
      toast("请上传 PNG / JPG / WEBP 图片", "err");
      return;
    }
    if (state.qc.rawImageUrl) URL.revokeObjectURL(state.qc.rawImageUrl);
    if (state.qc.imagePreviewUrl && state.qc.imagePreviewUrl !== state.qc.rawImageUrl) {
      URL.revokeObjectURL(state.qc.imagePreviewUrl);
    }
    const localUrl = URL.createObjectURL(file);
    state.qc.rawImageUrl = localUrl;
    state.qc.rawFileName = file.name || "portrait.jpg";
    state.qc.imagePreviewUrl = localUrl;
    $("qcImgPreview").src = localUrl;
    $("qcImgPreview").classList.remove("hidden");
    $("qcImgEmpty").classList.add("hidden");
    $("qcCropBtn").classList.remove("hidden");
    $("qcClearBtn").classList.remove("hidden");

    const fd = new FormData();
    fd.append("file", file);
    state.qc.uploading = true;
    try {
      const up = await api("/api/v1/session/upload?kind=image", { method: "POST", body: fd });
      state.qc.imagePath = up.path;
      openQcCropper(true);
    } catch (err) {
      state.qc.imagePath = "";
      toast(`图片上传失败：${err.message}`, "err");
    } finally {
      state.qc.uploading = false;
    }
  }

  async function handleQuickCastAudioFile(file) {
    if (!file) return;
    const fd = new FormData();
    fd.append("file", file);
    try {
      const up = await api("/api/v1/session/upload?kind=audio", { method: "POST", body: fd });
      state.qc.audioPath = up.path;
      state.qc.audioName = file.name;
      $("qcAudioLabel").textContent = `🎙 ${file.name}`;
      $("qcAudioInput").closest(".qc-audio-btn").classList.add("has-file");
      $("qcClearBtn").classList.remove("hidden");
      toast("参考音色已上传", "ok");
    } catch (err) {
      toast(`音色上传失败：${err.message}`, "err");
    }
  }

  function clearQuickCastDraft() {
    if (state.qc.imagePreviewUrl && state.qc.imagePreviewUrl !== state.qc.rawImageUrl) {
      URL.revokeObjectURL(state.qc.imagePreviewUrl);
    }
    if (state.qc.rawImageUrl) URL.revokeObjectURL(state.qc.rawImageUrl);
    const keepAspect = state.qc.aspect || "768x1344";
    state.qc = {
      imagePath: "",
      imagePreviewUrl: "",
      rawImageUrl: "",
      rawFileName: "portrait.jpg",
      audioPath: "",
      audioName: "",
      uploading: false,
      aspect: keepAspect,
    };
    $("qcImgInput").value = "";
    $("qcAudioInput").value = "";
    $("qcImgPreview").src = "";
    $("qcImgPreview").classList.add("hidden");
    $("qcImgEmpty").classList.remove("hidden");
    $("qcCropBtn").classList.add("hidden");
    $("qcAudioLabel").textContent = "🎙 音色（可选/默认）";
    $("qcAudioInput").closest(".qc-audio-btn").classList.remove("has-file");
    $("qcNameInput").value = "";
    $("qcPersonaInput").value = "";
    $("qcClearBtn").classList.add("hidden");
    closeQcCropper();
  }

  async function submitQuickCast(goLive) {
    if (state.qc.uploading) {
      toast("图片正在上传，请稍等 1 秒", "err");
      return;
    }
    if (!state.qc.imagePath) {
      toast("请先上传一张角色人像图片", "err");
      return;
    }
    const name = $("qcNameInput").value.trim();
    const personaText = $("qcPersonaInput").value.trim();
    const opt = parseQcAspect(state.qc.aspect || ($("qcAspectSelect") && $("qcAspectSelect").value));

    const btn1 = $("qcGoLiveBtn");
    const btn2 = $("qcSaveOnlyBtn");
    btn1.disabled = true;
    btn2.disabled = true;
    try {
      const res = await api("/api/v1/hosts/quick_cast", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          ref_image: state.qc.imagePath,
          name,
          persona_text: personaText,
          ref_audio: state.qc.audioPath || null,
          width: opt.w,
          height: opt.h,
          go_live: Boolean(goLive),
        }),
      });
      state.selectedHostId = res.host_id;
      clearQuickCastDraft();
      await loadHosts();
      const aiTag = res.inferred_by === "vlm_llm" ? "（AI 已补全完整人设）" : "（模板兜底）";
      if (res.action_taken === "started_live") {
        state.liveStartingLocal = true;
        startLiveWaitTimer();
        toast(`新人设「${res.name}」已创建${aiTag}，正在开播...`, "ok");
      } else if (res.action_taken === "hot_switched") {
        startSwitching(res.host_id, res.name);
        toast(`已 AI 推理「${res.name}」人设并热切中`, "ok");
      } else {
        toast(`已保存角色「${res.name}」${aiTag}`, "ok");
      }
      renderLiveStage();
      renderEnginePill();
    } catch (err) {
      toast(`上新角色失败：${err.message}`, "err");
    } finally {
      btn1.disabled = false;
      btn2.disabled = false;
    }
  }

  // ===== Live Stage Rendering & MSE fMP4 Stream Attachment =====
  function detachLiveStream() {
    if (state.mseGovTimer) {
      clearInterval(state.mseGovTimer);
      state.mseGovTimer = null;
    }
    if (state.mseAbort) {
      try {
        state.mseAbort.abort();
      } catch (_) {}
      state.mseAbort = null;
    }
    const vid = $("liveVideo");
    if (vid) {
      try {
        vid.pause();
        vid.removeAttribute("src");
        vid.load();
      } catch (_) {}
    }
    if (state.mseObjUrl) {
      try {
        URL.revokeObjectURL(state.mseObjUrl);
      } catch (_) {}
      state.mseObjUrl = "";
    }
    state.streamAttached = false;
    state.liveEpochAttached = -1;
    state.lastSyncedWindow = null;
    state.lastSyncedHost = "";
  }

  // Exact video-frame timeline lookup (`vid.currentTime` <-> `live_log.jsonl` `media_t_start..media_t_end`)
  function getPlayingMediaTime() {
    const vid = $("liveVideo");
    if (!vid || vid.readyState < 2 || !vid.buffered || vid.buffered.length === 0) return null;
    const t = Number(vid.currentTime);
    if (!Number.isFinite(t)) return null;
    const bEnd = Number(vid.buffered.end(vid.buffered.length - 1));
    const st = state.liveStatus || {};
    const latest = st.latest || {};
    // Guard for non-MSE players whose currentTime starts at 0 instead of fMP4 tfdt
    if (
      typeof latest.media_t_end === "number" &&
      Number.isFinite(bEnd) &&
      latest.media_t_end - bEnd > 20.0
    ) {
      return Math.max(0, t + (latest.media_t_end - bEnd));
    }
    return t;
  }

  function findPlayingWindow() {
    const st = state.liveStatus || {};
    const recent = st.recent || [];
    if (!recent.length) return null;
    const curEpoch = Number(st.stream_epoch || 0);
    const mediaT = getPlayingMediaTime();
    if (mediaT === null) return null;

    const timed = recent.filter(
      (r) =>
        typeof r.media_t_start === "number" &&
        typeof r.media_t_end === "number" &&
        Number(r.stream_epoch ?? curEpoch) === curEpoch
    );
    if (!timed.length) return null;

    // 1. Exact playback-window match (with 50ms boundary tolerance)
    for (let i = timed.length - 1; i >= 0; i -= 1) {
      const r = timed[i];
      if (mediaT >= r.media_t_start - 0.05 && mediaT < r.media_t_end + 0.05) {
        return r;
      }
    }
    // 2. If playback is slightly past the latest logged window (e.g. during active generation), clamp within 0.8s
    const last = timed[timed.length - 1];
    if (mediaT >= last.media_t_end && mediaT <= last.media_t_end + 0.8) {
      return last;
    }
    // 3. If playback is still catching up from older buffered segment, pick closest preceding window
    const first = timed[0];
    if (mediaT < first.media_t_start) {
      return first;
    }
    for (let i = timed.length - 1; i >= 0; i -= 1) {
      if (mediaT >= timed[i].media_t_start) return timed[i];
    }
    return null;
  }

  function syncPlaybackOverlay() {
    const st = state.liveStatus || {};
    const subBar = $("subtitleBar");
    if (!st.live_alive) {
      if (subBar) subBar.classList.add("hidden");
      return;
    }
    const playing = findPlayingWindow();
    const activeRec = playing || (getPlayingMediaTime() === null ? null : st.latest) || null;
    const spoken = activeRec ? activeRec.say || activeRec.spoken_line || activeRec.dialogue || "" : "";

    if (subBar) {
      const txt = String(spoken || "").trim();
      if (txt) {
        if (subBar.textContent !== txt) subBar.textContent = txt;
        subBar.classList.remove("hidden");
      } else {
        subBar.classList.add("hidden");
      }
    }

    const activeHostName =
      (activeRec && activeRec.host_name) ||
      (activeRec && activeRec.host_id && (hostById(activeRec.host_id) || {}).name) ||
      st.host_name ||
      st.host_id ||
      "主播";
    const badgeTxt = `LIVE · ${activeHostName}`;
    if ($("liveBadgeText") && $("liveBadgeText").textContent !== badgeTxt) {
      $("liveBadgeText").textContent = badgeTxt;
    }

    const wNum =
      activeRec && activeRec.window != null
        ? `W${activeRec.window}`
        : st.latest && st.latest.window != null
          ? `W${st.latest.window}`
          : "";
    const resTxt = st.width && st.height ? `${st.width}×${st.height}` : "";
    const chipTxt = [activeHostName, resTxt, wNum].filter(Boolean).join(" · ");
    if ($("liveMetaChip") && $("liveMetaChip").textContent !== chipTxt) {
      $("liveMetaChip").textContent = chipTxt;
    }

    const curWinId = activeRec && activeRec.window != null ? Number(activeRec.window) : null;
    if (curWinId !== state.lastSyncedWindow || activeHostName !== state.lastSyncedHost) {
      state.lastSyncedWindow = curWinId;
      state.lastSyncedHost = activeHostName;
      renderChatFeed();
    }
  }

  function attachLiveStream(epoch) {
    if (state.ws !== "live") return;
    if (state.streamAttached && state.liveEpochAttached === epoch) return;
    detachLiveStream();

    const vid = $("liveVideo");
    if (!("MediaSource" in window)) {
      state.streamAttached = true;
      state.liveEpochAttached = epoch;
      vid.src = `/api/v1/stream.mp4?ep=${encodeURIComponent(epoch)}&t=${Date.now()}`;
      vid.play().catch(() => {});
      return;
    }

    state.streamAttached = true;
    state.liveEpochAttached = epoch;
    const ac = new AbortController();
    state.mseAbort = ac;
    const ms = new MediaSource();
    const objUrl = URL.createObjectURL(ms);
    state.mseObjUrl = objUrl;
    vid.src = objUrl;

    ms.addEventListener(
      "sourceopen",
      async () => {
        try {
          const resp = await fetch(`/api/v1/stream.mp4?ep=${encodeURIComponent(epoch)}&t=${Date.now()}`, {
            cache: "no-store",
            signal: ac.signal,
          });
          if (!resp.ok || !resp.body) throw new Error(`HTTP ${resp.status}`);
          const mime = resp.headers.get("X-Stream-Codec") || 'video/mp4; codecs="avc1.640028, mp4a.40.2"';
          if (!MediaSource.isTypeSupported(mime)) throw new Error(`Unsupported MIME ${mime}`);

          const sb = ms.addSourceBuffer(mime);
          sb.mode = "segments";
          const q = [];
          let appending = false;
          let startedPlayback = false;
          let lastPlayPos = -1;
          let stallTicks = 0;

          const pump = () => {
            if (appending || sb.updating || ms.readyState !== "open") return;
            if (sb.buffered.length > 0 && vid.currentTime - sb.buffered.start(0) > 26) {
              appending = true;
              try {
                sb.remove(sb.buffered.start(0), vid.currentTime - 14);
                return;
              } catch (_) {
                appending = false;
              }
            }
            if (!q.length) return;
            const chunk = q.shift();
            appending = true;
            try {
              sb.appendBuffer(chunk);
            } catch (err) {
              appending = false;
              if (err && err.name === "QuotaExceededError" && sb.buffered.length > 0) {
                q.unshift(chunk);
                const bStart = sb.buffered.start(0);
                const bEnd = sb.buffered.end(sb.buffered.length - 1);
                if (bEnd - bStart > 6) {
                  appending = true;
                  try {
                    sb.remove(bStart, bEnd - 4);
                    return;
                  } catch (_) {
                    appending = false;
                  }
                }
              }
              if (!ac.signal.aborted && state.liveStatus.live_alive) {
                state.streamAttached = false;
                setTimeout(() => attachLiveStream(state.liveStatus.stream_epoch || 0), 400);
              }
            }
          };

          sb.addEventListener("updateend", () => {
            appending = false;
            if (!startedPlayback && sb.buffered.length > 0) {
              const bStart = sb.buffered.start(0);
              const bEnd = sb.buffered.end(sb.buffered.length - 1);
              if (bEnd - bStart >= 0.9) {
                startedPlayback = true;
                vid.currentTime = Math.max(bStart + 0.02, bEnd - Math.min(2.6, Math.max(0.7, bEnd - bStart - 0.15)));
                vid.playbackRate = 1.0;
                vid.play().catch(() => {});
              }
            }
            pump();
          });

          state.mseGovTimer = setInterval(() => {
            if (state.ws !== "live" || !vid.buffered || vid.buffered.length === 0) return;
            const bStart = vid.buffered.start(0);
            const bEnd = vid.buffered.end(vid.buffered.length - 1);
            if (vid.currentTime < bStart) vid.currentTime = bStart + 0.02;
            const ahead = Math.max(0, bEnd - vid.currentTime);
            const wDur = Number(state.liveStatus.window_s || 4.25);

            if (ahead > wDur + 6.5) {
              vid.currentTime = Math.max(vid.currentTime, bEnd - 2.2);
              vid.playbackRate = 1.0;
            } else if (ahead > wDur + 3.5) {
              vid.playbackRate = 1.03;
            } else if (ahead < 0.45 && !vid.paused) {
              vid.playbackRate = 0.97;
            } else if (vid.playbackRate !== 1.0) {
              vid.playbackRate = 1.0;
            }

            if (startedPlayback && !vid.paused) {
              if (Math.abs(vid.currentTime - lastPlayPos) < 0.01 && ahead < 0.25) {
                stallTicks += 1;
                if (stallTicks >= 80 && !ac.signal.aborted && state.liveStatus.live_alive) {
                  stallTicks = 0;
                  state.streamAttached = false;
                  attachLiveStream(state.liveStatus.stream_epoch || 0);
                }
              } else {
                stallTicks = 0;
                lastPlayPos = vid.currentTime;
              }
            }
            syncPlaybackOverlay();
          }, 120);

          const reader = resp.body.getReader();
          while (true) {
            const { done, value } = await reader.read();
            if (done) break;
            if (value && value.byteLength > 0) {
              q.push(value);
              pump();
            }
          }
          if (!ac.signal.aborted && state.liveStatus.live_alive) {
            state.streamAttached = false;
            setTimeout(() => attachLiveStream(state.liveStatus.stream_epoch || 0), 600);
          }
        } catch (_) {
          if (ac.signal.aborted) return;
          state.streamAttached = false;
          if (state.liveStatus.live_alive) {
            setTimeout(() => attachLiveStream(state.liveStatus.stream_epoch || 0), 1200);
          }
        }
      },
      { once: true }
    );
  }

  function renderLiveStage() {
    const st = state.liveStatus;
    const isAlive = Boolean(st.live_alive);
    const isStarting = Boolean(st.live_starting || state.liveStartingLocal) && !isAlive;

    $("btnStartLive").classList.toggle("hidden", isAlive || isStarting);
    $("btnStopLive").classList.toggle("hidden", !isAlive && !isStarting);
    $("qcGoLiveBtn").textContent = isAlive ? "⚡ 立即热切上播" : "⚡ 上新角色并开播";

    if (isAlive) {
      state.liveStartingLocal = false;
      stopLiveWaitTimer();
      $("liveOverlay").classList.add("hidden");
      $("liveVideo").classList.remove("hidden");
      $("liveBadge").classList.remove("hidden");
      attachLiveStream(st.stream_epoch || 0);
      syncPlaybackOverlay();
    } else {
      detachLiveStream();
      $("liveVideo").classList.add("hidden");
      $("liveBadge").classList.add("hidden");
      $("subtitleBar").classList.add("hidden");
      $("liveOverlay").classList.remove("hidden");

      const sel = hostById(state.selectedHostId);
      const av = $("offlineAvatar");
      if (sel && sel.avatar_url) {
        av.src = sel.avatar_url;
        av.classList.remove("hidden");
      } else {
        av.classList.add("hidden");
      }

      if (isStarting) {
        const phaseTxt =
          st.live_starting_phase === "warming"
            ? "正在编译推理画布与首帧预热（冷启动约 1~2 分钟，热启动仅 5 秒）..."
            : "正在加载角色前缀与音画管道，请稍候...";
        $("offlineTitle").textContent = `正在启动直播：${(sel && sel.name) || st.live_starting_host || ""}`;
        $("offlineSub").textContent = phaseTxt;
        $("liveSpinner").classList.remove("hidden");
        $("stageStartBtn").classList.add("hidden");
        $("liveMetaChip").textContent = "启动中...";
      } else {
        $("offlineTitle").textContent = sel ? `已选角色：${sel.name || sel.host_id}` : "选择左侧角色或上传新人设";
        $("offlineSub").textContent =
          (sel && (sel.role_summary || sel.scene_tag)) || "点击开始直播即可出画，或把照片拖到这里快速上新人设";
        $("liveSpinner").classList.add("hidden");
        $("stageStartBtn").classList.remove("hidden");
        $("liveMetaChip").textContent = "未开播";
      }
    }
  }

  async function startLive() {
    const sel = hostById(state.selectedHostId);
    state.liveStartingLocal = true;
    startLiveWaitTimer();
    renderLiveStage();
    renderEnginePill();
    try {
      await api("/api/v1/live/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          host: sel ? sel.host_id : null,
          width: sel ? sel.width || 0 : 0,
          height: sel ? sel.height || 0 : 0,
          governance_preset: $("govSelect").value || "douyin_live",
        }),
      });
      toast("已发送开播指令，正在启动画面...", "ok");
    } catch (err) {
      state.liveStartingLocal = false;
      stopLiveWaitTimer();
      renderLiveStage();
      renderEnginePill();
      toast(`开播失败：${err.message}`, "err");
    }
  }

  async function stopLive() {
    try {
      await api("/api/v1/live/stop", { method: "POST" });
      state.liveStartingLocal = false;
      stopLiveWaitTimer();
      clearSwitching();
      state.liveStatus.live_alive = false;
      state.liveStatus.live_starting = false;
      renderLiveStage();
      renderHostGrid();
      renderEnginePill();
      toast("直播已停止", "ok");
    } catch (err) {
      toast(`停播失败：${err.message}`, "err");
    }
  }

  // ===== Live Danmaku & Broadcast Mode =====
  function _normChatTxt(str) {
    return String(str || "")
      .replace(/^@\S+[:：]\s*/, "")
      .replace(/^场控\[[^\]]+\][:：]\s*/, "")
      .replace(/^Stage\[[^\]]+\]:\s*/, "")
      .trim()
      .toLowerCase();
  }

  function estimateDanmakuAirDelayS() {
    const st = state.liveStatus || {};
    const recent = (st.recent || []).slice(-12);
    const airSamples = recent
      .map((r) => Number(r && r.air_latency_s))
      .filter((v) => Number.isFinite(v) && v > 0.2 && v < 30.0);
    if (airSamples.length) {
      const tail = airSamples.slice(-3);
      return Math.max(2.0, Math.min(18.0, tail.reduce((a, b) => a + b, 0) / tail.length));
    }
    const e2eSamples = recent
      .map((r) => Number(r && r.e2e_s))
      .filter((v) => Number.isFinite(v) && v > 0.2 && v < 20.0);
    const genS = e2eSamples.length
      ? e2eSamples.slice(-6).reduce((a, b) => a + b, 0) / Math.min(6, e2eSamples.length)
      : Math.max(1.8, Number(st.window_s || 2.83) * 0.9);
    const vid = $("liveVideo");
    let bufS = 0.8;
    if (vid && vid.readyState >= 2 && vid.buffered && vid.buffered.length > 0) {
      const bEnd = Number(vid.buffered.end(vid.buffered.length - 1));
      const cur = Number(vid.currentTime);
      if (Number.isFinite(bEnd) && Number.isFinite(cur)) {
        bufS = Math.max(0.2, Math.min(6.0, bEnd - cur));
      }
    }
    return Math.max(2.2, Math.min(16.0, genS + 0.75 + bufS));
  }

  function _formatCdState(mode, remS, overS) {
    if (mode === "scheduled") return { cls: "is-scheduled", txt: `🎬 ${Math.max(0, remS).toFixed(1)}s 后播出` };
    if (mode === "airing") return { cls: "is-airing", txt: "▶ 正在播出" };
    if (mode === "aired") return { cls: "is-aired", txt: "✓ 已播" };
    if (mode === "offline") return { cls: "is-aired", txt: "待开播" };
    if (overS > 0.05) return { cls: "is-pending", txt: `⏳ 生成中 +${overS.toFixed(1)}s` };
    return { cls: "is-pending", txt: `⏳ 预计 ${Math.max(0.1, remS).toFixed(1)}s` };
  }

  function _renderCdBadge(cd) {
    if (!cd) return "";
    const fmt = _formatCdState(cd.mode, cd.remS || 0, cd.overS || 0);
    const attrs =
      cd.mode === "pending"
        ? `data-cd-mode="pending" data-cd-est-at="${cd.estAirAt || 0}" data-cd-sent-at="${cd.sentAt || 0}"`
        : cd.mode === "scheduled" || cd.mode === "airing"
          ? `data-cd-mode="${cd.mode}" data-cd-start="${cd.start}" data-cd-end="${cd.end}"`
          : `data-cd-mode="${cd.mode}"`;
    return `<span class="chat-cd ${fmt.cls}" ${attrs}>${fmt.txt}</span>`;
  }

  function updateDanmakuCountdowns() {
    const badges = document.querySelectorAll(
      '#chatFeed .chat-cd[data-cd-mode="pending"], #chatFeed .chat-cd[data-cd-mode="scheduled"], #chatFeed .chat-cd[data-cd-mode="airing"]'
    );
    if (!badges.length) return;
    const nowMs = Date.now();
    const mediaT = getPlayingMediaTime();
    let needFeedSync = false;
    for (const el of badges) {
      const mode = el.dataset.cdMode;
      if (mode === "pending") {
        const estAt = Number(el.dataset.cdEstAt || 0);
        if (!estAt) continue;
        const diffS = (estAt - nowMs) / 1000;
        const fmt = _formatCdState("pending", Math.max(0, diffS), Math.max(0, -diffS));
        el.className = `chat-cd ${fmt.cls}`;
        el.textContent = fmt.txt;
      } else if (mediaT !== null) {
        const start = Number(el.dataset.cdStart);
        const end = Number(el.dataset.cdEnd);
        if (!Number.isFinite(start) || !Number.isFinite(end)) continue;
        let nextMode = "aired";
        let remS = 0;
        if (mediaT < start - 0.15) {
          nextMode = "scheduled";
          remS = start - mediaT;
        } else if (mediaT < end + 0.05) {
          nextMode = "airing";
        }
        if (nextMode !== mode) {
          el.dataset.cdMode = nextMode;
          if (nextMode === "airing") needFeedSync = true;
        }
        const fmt = _formatCdState(nextMode, remS, 0);
        el.className = `chat-cd ${fmt.cls}`;
        el.textContent = fmt.txt;
      }
    }
    if (needFeedSync) renderChatFeed();
  }

  function _cdForRecord(r, mediaT, curEpoch) {
    if (!r || typeof r.media_t_start !== "number" || typeof r.media_t_end !== "number") return null;
    if (Number(r.stream_epoch ?? curEpoch) !== curEpoch || mediaT === null) return null;
    if (mediaT < r.media_t_start - 0.15) {
      return { mode: "scheduled", start: r.media_t_start, end: r.media_t_end, remS: r.media_t_start - mediaT };
    }
    if (mediaT < r.media_t_end + 0.05) {
      return { mode: "airing", start: r.media_t_start, end: r.media_t_end, remS: 0 };
    }
    return { mode: "aired", start: r.media_t_start, end: r.media_t_end, remS: 0 };
  }

  function renderChatFeed() {
    const feed = $("chatFeed");
    const items = [];
    const seenServerNorms = new Set();
    const recent = state.liveStatus.recent || [];
    const curEpoch = Number(state.liveStatus.stream_epoch || 0);
    const mediaT = getPlayingMediaTime();
    const playingRec = findPlayingWindow();
    const playingWinId = playingRec && playingRec.window != null ? Number(playingRec.window) : null;

    for (const r of recent.slice(-36)) {
      const spoken = r.say || r.spoken_line || r.dialogue || "";
      const ev = r.event;
      const evCd = _cdForRecord(r, mediaT, curEpoch);
      if (ev && typeof ev === "object") {
        const txt = ev.text || (ev.gift_name ? `送出 ${ev.gift_name}` : "");
        if (txt) {
          const isDir = ev.type === "stage_cmd" || ev.user_id === "director" || ev.nickname === "导播";
          const cleanTxt = isDir
            ? txt.replace(/^场控\[[^\]]+\][:：]\s*/, "").replace(/^Stage\[[^\]]+\]:\s*/, "")
            : txt;
          items.push({
            kind: isDir ? "director" : "viewer",
            who: isDir ? "🎬 画面切换" : ev.nickname || "观众",
            text: cleanTxt,
            cd: evCd,
          });
          seenServerNorms.add(_normChatTxt(cleanTxt));
          seenServerNorms.add(_normChatTxt(txt));
        }
      } else if (typeof ev === "string" && ev.trim()) {
        items.push({ kind: "viewer", who: "观众", text: ev.trim(), cd: evCd });
        seenServerNorms.add(_normChatTxt(ev));
      } else if (r.trigger_text) {
        items.push({ kind: "viewer", who: r.trigger_user || "观众", text: r.trigger_text, cd: evCd });
        seenServerNorms.add(_normChatTxt(r.trigger_text));
      }
      if (spoken) {
        // Hold future GPU-buffered host speech bubbles until video playback reaches that window!
        const hasTiming =
          typeof r.media_t_start === "number" && Number(r.stream_epoch ?? curEpoch) === curEpoch;
        const alreadyAired = mediaT === null || !hasTiming || r.media_t_start <= mediaT + 0.35;
        if (alreadyAired) {
          const hLabel =
            r.host_name ||
            (r.host_id && (hostById(r.host_id) || {}).name) ||
            state.liveStatus.host_name ||
            "主播";
          const isNow = playingWinId !== null && Number(r.window) === playingWinId;
          items.push({
            kind: isNow ? "host is-speaking" : "host",
            who: `${hLabel} · W${r.window ?? ""}`,
            text: spoken,
          });
        }
      }
    }

    // Prune optimistic local bubbles once server `recent` has echoed them (fixes out-of-order pile-up at bottom!)
    const nowMs = Date.now();
    state.localChatFeed = state.localChatFeed.filter((loc) => {
      if (nowMs - (loc.sentAt || 0) > 45000) return false;
      const nt = _normChatTxt(loc.text);
      if (!nt) return false;
      for (const sv of seenServerNorms) {
        if (sv === nt || sv.includes(nt) || nt.includes(sv)) return false;
      }
      return true;
    });

    for (const loc of state.localChatFeed.slice(-6)) {
      const estAt = Number(loc.estAirAt || 0);
      let cd = { mode: "offline" };
      if (state.liveStatus.live_alive) {
        const effEst = estAt || (loc.sentAt || nowMs) + estimateDanmakuAirDelayS() * 1000;
        const diffS = (effEst - nowMs) / 1000;
        cd = {
          mode: "pending",
          estAirAt: effEst,
          sentAt: loc.sentAt || nowMs,
          remS: Math.max(0, diffS),
          overS: Math.max(0, -diffS),
        };
      }
      items.push({ ...loc, kind: `${loc.kind} pending`, cd });
    }

    if (!items.length) {
      feed.innerHTML = `<div class="chat-empty">直接发自然语言弹幕即可：换装、换舞台、切法语/日语、放慢语速、ASMR 捏物品、试色，均由 Agent 自主调度</div>`;
      return;
    }
    feed.innerHTML = items
      .slice(-26)
      .map(
        (it) => `
        <div class="chat-item ${it.kind}">
          <div class="chat-who"><span>${esc(it.who)}</span>${_renderCdBadge(it.cd)}</div>
          <div>${esc(it.text)}</div>
        </div>`
      )
      .join("");
    feed.scrollTop = feed.scrollHeight;
  }

  async function sendDanmaku(payload) {
    try {
      await api("/api/v1/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const label =
        payload.type === "gift" ? `送出 ${payload.gift_name || "礼物"} ×${payload.count || 1}` : payload.text;
      const nowMs = Date.now();
      const estAirAt = state.liveStatus.live_alive ? nowMs + estimateDanmakuAirDelayS() * 1000 : 0;
      state.localChatFeed.push({
        kind: "viewer",
        who: payload.nickname || "观众",
        text: label,
        sentAt: nowMs,
        estAirAt,
      });
      if (state.localChatFeed.length > 12) state.localChatFeed.shift();
      renderChatFeed();
      if (!state.liveStatus.live_alive) {
        toast("弹幕已发送（开播后主播会实时回应）");
      }
    } catch (err) {
      toast(`发送失败：${err.message}`, "err");
    }
  }

  function renderEgress(egress) {
    const rec = (egress && egress.recording) || {};
    state.recording = Boolean(rec.active);
    $("btnRecordToggle").textContent = state.recording ? "⏹ 停止录屏" : "⏺ 开始录屏";

    const sinks = (egress && egress.sinks) || [];
    const box = $("egressSinks");
    if (!sinks.length) {
      box.innerHTML = "";
      return;
    }
    box.innerHTML = sinks
      .map(
        (s) => `
        <div class="ops-between" style="display:flex;align-items:center;justify-content:space-between;gap:6px;">
          <span>${esc(s.protocol || "rtmp")}: ${esc(s.target || s.sink_id)}</span>
          <button type="button" class="link-clear" data-rm-sink="${esc(s.sink_id)}">断开</button>
        </div>`
      )
      .join("");
    box.querySelectorAll("[data-rm-sink]").forEach((b) => {
      b.addEventListener("click", async () => {
        try {
          await api(`/api/v1/egress/sinks/${encodeURIComponent(b.dataset.rmSink)}`, { method: "DELETE" });
          toast("已断开推流", "ok");
        } catch (err) {
          toast(err.message, "err");
        }
      });
    });
  }

  function connectLiveSSE() {
    let es = null;
    const open = () => {
      if (es) es.close();
      es = new EventSource("/api/v1/events");
      es.addEventListener("status", (ev) => {
        try {
          const data = JSON.parse(ev.data);
          const prevHost = state.liveStatus.host_id;
          const prevAlive = state.liveStatus.live_alive;
          state.liveStatus = data;

          if (data.live_error && !data.live_alive && !data.live_starting) {
            state.liveStartingLocal = false;
            stopLiveWaitTimer();
            clearSwitching();
            if (state.lastLiveErrorShown !== data.live_error) {
              state.lastLiveErrorShown = data.live_error;
              toast(`直播启动失败：${data.live_error}`, "err");
            }
          } else if (data.live_alive || data.live_starting) {
            state.lastLiveErrorShown = "";
          }

          // Clear switching loading overlay once the new host's first video window has actually been emitted
          if (state.switching) {
            const sw = state.switching;
            const latestHid = (data.latest && data.latest.host_id) || "";
            const arrived =
              data.live_alive &&
              (latestHid === sw.targetHostId ||
                (data.host_id === sw.targetHostId &&
                  Number(data.session_version || 0) > sw.fromSessionVersion &&
                  Date.now() - sw.startedAt > 6500));
            if (arrived) {
              const sec = ((Date.now() - sw.startedAt) / 1000).toFixed(1);
              clearSwitching(`${data.host_name || sw.targetName} (${sec}s)`);
            } else if (!data.live_alive && !data.live_starting) {
              clearSwitching();
            }
          }

          // Update broadcast mode pills
          const bmode = (data.latest && data.latest.broadcast_mode) || data.broadcast_mode || "passive";
          $("broadcastModeSeg")
            .querySelectorAll(".seg-btn")
            .forEach((b) => b.classList.toggle("active", b.dataset.bmode === bmode));

          // Update governance select
          const govId = data.governance && data.governance.preset_id;
          if (govId && $("govSelect").value !== govId) {
            $("govSelect").value = govId;
          }

          // Sync real-time live controls from server snapshot (without clobbering focused inputs)
          if (data.live_controls && typeof data.live_controls === "object" && !state.lcBusy) {
            state.liveControls = { ...state.liveControls, ...data.live_controls };
            syncLiveControlsUI(state.liveControls, { skipFocused: true });
          }

          renderLiveStage();
          renderEnginePill();
          renderChatFeed();
          renderEgress(data.egress);
          if (prevHost !== data.host_id || prevAlive !== data.live_alive) {
            renderHostGrid();
          }
        } catch (_) {}
      });
      es.onerror = () => {
        es.close();
        setTimeout(open, 2500);
      };
    };
    open();
  }

  // ===== Minimal Live Controls: Reference Image 2 Hot-Swap & Emotion Sliders =====
  const EMO_MAP = [
    ["gentle", "slGentle", "valGentle"],
    ["shy", "slShy", "valShy"],
    ["jealous", "slJealous", "valJealous"],
    ["dark", "slDark", "valDark"],
    ["cute", "slCute", "valCute"],
  ];

  function renderRef2Presets() {
    const row = $("ref2PresetsRow");
    if (!row) return;
    if (!state.ref2Presets.length) {
      row.innerHTML = "";
      return;
    }
    const activePath = state.liveControls.ref2_path || "";
    row.innerHTML = state.ref2Presets
      .map((p) => {
        const isAct = activePath && activePath === p.path;
        return `
          <button type="button" class="ref2-preset-btn ${isAct ? "active" : ""}" data-r2p="${esc(p.id)}" title="点击立即热切参考图 2：${esc(p.label)}">
            <img src="${esc(p.url)}" alt="${esc(p.label)}" loading="lazy" />
            <span>${esc(p.label)}</span>
          </button>`;
      })
      .join("");
    row.querySelectorAll(".ref2-preset-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const p = state.ref2Presets.find((x) => x.id === btn.dataset.r2p);
        if (!p) return;
        const prevDraft = state.ref2Draft;
        if ($("lcRef2Desc")) $("lcRef2Desc").value = p.desc || p.label;
        pushLiveControls(
          {
            ref2_path: p.path,
            ref2_url: p.url,
            ref2_role: p.role || "auto",
            ref2_desc: p.desc || p.label,
            ref2_short_edge: 256,
            trigger_agent: true,
          },
          `⚡ 已触发参考图 2：${p.label}`
        ).then((ok) => {
          if (ok !== false) {
            state.ref2Draft = null;
            state.localChatFeed.push({ kind: "director", who: "🎬 导播台", text: `导播触发参考图2：${p.label}`, sentAt: Date.now() });
            renderChatFeed();
          } else {
            state.ref2Draft = prevDraft;
          }
        });
      });
    });
  }

  function syncLiveControlsUI(lc, opts = {}) {
    if (!lc) return;
    const activeEl = document.activeElement;
    const descEl = $("lcRef2Desc");
    // Never overwrite user's draft description while a Ref2 draft is staged or focused!
    if (descEl && !state.ref2Draft && !(opts.skipFocused && activeEl === descEl)) {
      const s = lc.ref2_desc || "";
      if (descEl.value !== s) descEl.value = s;
    }

    const sl = lc.emotion_sliders || {};
    const zhLbl = { gentle: "温柔", shy: "羞涩", jealous: "醋意", dark: "黑化", cute: "反差萌" };
    const activeEmos = [];
    for (const [key, slId, valId] of EMO_MAP) {
      const v = Math.max(0, Math.min(100, Number(sl[key] || 0)));
      const inp = $(slId);
      if (inp && !(opts.skipFocused && activeEl === inp)) {
        inp.value = String(v);
      }
      const lbl = $(valId);
      if (lbl) lbl.textContent = `${v}%`;
      if (v >= 25) activeEmos.push([key, v]);
    }
    activeEmos.sort((a, b) => b[1] - a[1]);
    const activeEmoText = activeEmos.slice(0, 2).map(([k, v]) => `${zhLbl[k]}${v}%`).join("·");

    // Ref2 preview + status pill + trigger/clear buttons (Draft takes visual priority until triggered!)
    const pill = $("ref2StatusPill");
    const prev = $("ref2Preview");
    const emp = $("ref2Empty");
    const clr = $("btnClearRef2");
    const trig = $("btnTriggerRef2");
    const draft = state.ref2Draft;
    if (pill && prev && emp) {
      pill.classList.remove("on", "busy", "draft");
      if (state.ref2Uploading) {
        pill.classList.add("busy");
        pill.textContent = "适配中...";
        if (trig) trig.disabled = true;
      } else if (draft && draft.path) {
        pill.classList.add("draft");
        pill.textContent = "待触发";
        if (clr) {
          clr.textContent = "取消";
          clr.classList.remove("hidden");
        }
        if (trig) trig.disabled = false;
        if (draft.url) {
          prev.src = draft.url;
          prev.classList.remove("hidden");
          emp.classList.add("hidden");
        }
      } else if (lc.ref2_path) {
        pill.classList.add("on");
        pill.textContent = "已触发";
        if (clr) {
          clr.textContent = "移除";
          clr.classList.remove("hidden");
        }
        if (trig) trig.disabled = false;
        if (lc.ref2_url) {
          prev.src = lc.ref2_url;
          prev.classList.remove("hidden");
          emp.classList.add("hidden");
        }
      } else {
        pill.textContent = "未挂载";
        if (clr) clr.classList.add("hidden");
        if (trig) trig.disabled = true;
        prev.classList.add("hidden");
        prev.removeAttribute("src");
        emp.classList.remove("hidden");
      }
    }

    const badge = $("lcActiveBadge");
    if (badge) {
      badge.textContent = activeEmoText;
      badge.classList.toggle("hidden", !activeEmoText);
    }

    document.querySelectorAll(".ref2-preset-btn").forEach((b) => {
      const p = state.ref2Presets.find((x) => x.id === b.dataset.r2p);
      b.classList.toggle("active", Boolean(!draft && p && lc.ref2_path && p.path === lc.ref2_path));
    });
  }

  async function loadLiveControls() {
    try {
      const data = await api("/api/v1/session/live_controls");
      if (Array.isArray(data.ref2_presets)) {
        state.ref2Presets = data.ref2_presets;
      }
      if (data.active && typeof data.active === "object") {
        state.liveControls = { ...state.liveControls, ...data.active };
      }
      renderRef2Presets();
      syncLiveControlsUI(state.liveControls);
    } catch (_) {}
  }

  async function pushLiveControls(patch, okMsg = "") {
    state.lcBusy = true;
    try {
      const resp = await api("/api/v1/session/live_controls", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(patch),
      });
      if (resp.active && typeof resp.active === "object") {
        state.liveControls = { ...state.liveControls, ...resp.active };
        syncLiveControlsUI(state.liveControls);
      }
      const suffix = resp.live_applied ? "（已通知 Agent，下窗生效）" : "（已保存）";
      toast(okMsg ? `${okMsg} ${suffix}` : `✨ 已同步给 Agent ${suffix}`, "ok");
    } catch (err) {
      toast(`同步失败：${err.message}`, "err");
    } finally {
      state.lcBusy = false;
    }
  }

  async function uploadRef2File(file) {
    if (!file) return;
    state.ref2Uploading = true;
    syncLiveControlsUI(state.liveControls);
    try {
      const fd = new FormData();
      fd.append("file", file);
      const up = await api("/api/v1/session/ref2_upload", { method: "POST", body: fd });
      state.ref2Uploading = false;
      // Stage draft locally — NEVER auto-fire before director finishes typing instruction & clicks ⚡ 触发!
      state.ref2Draft = { path: up.path, url: up.url, role: "auto" };
      const descEl = $("lcRef2Desc");
      if (descEl) {
        // Clear any stale description from a previous preset / previous mounted Ref2!
        const curTxt = descEl.value.trim();
        const wasStale =
          (state.liveControls.ref2_desc && curTxt === state.liveControls.ref2_desc.trim()) ||
          state.ref2Presets.some((p) => curTxt === (p.desc || "").trim() || curTxt === (p.label || "").trim());
        if (wasStale) descEl.value = "";
        descEl.focus();
      }
      syncLiveControlsUI(state.liveControls);
      toast("图片已暂存，填好导播指令后点击「⚡ 触发」上屏", "ok");
    } catch (err) {
      state.ref2Uploading = false;
      syncLiveControlsUI(state.liveControls);
      toast(`参考图 2 上传失败：${err.message}`, "err");
    }
  }

  async function triggerRef2Live() {
    const target = state.ref2Draft || (state.liveControls.ref2_path ? state.liveControls : null);
    if (!target || !(target.path || target.ref2_path)) {
      toast("请先拖入参考图 2 或点击下方预设", "err");
      return;
    }
    const desc = $("lcRef2Desc") ? $("lcRef2Desc").value.trim() : "";
    const rPath = target.path || target.ref2_path;
    const rUrl = target.url || target.ref2_url || "";
    const rRole = target.role || target.ref2_role || "auto";
    state.ref2Draft = null;
    await pushLiveControls(
      {
        ref2_path: rPath,
        ref2_url: rUrl,
        ref2_role: rRole,
        ref2_desc: desc,
        ref2_short_edge: 256,
        trigger_agent: true,
      },
      desc ? `⚡ 已触发参考图 2：${desc}` : "⚡ 已触发参考图 2 上屏"
    );
    state.localChatFeed.push({
      kind: "director",
      who: "🎬 导播台",
      text: desc ? `导播触发参考图2：${desc}` : "导播触发参考图2上屏",
      sentAt: Date.now(),
    });
    renderChatFeed();
  }

  async function resetToOrigin() {
    state.ref2Draft = null;
    if ($("lcRef2Desc")) $("lcRef2Desc").value = "";
    await pushLiveControls(
      { reset_all: true, clear_ref2: true, revert_to_origin: true },
      "↺ 正在丝滑回到主播初始状态"
    );
    state.localChatFeed.push({
      kind: "director",
      who: "🎬 导播台",
      text: "已一键丝滑回到主播初始状态",
      sentAt: Date.now(),
    });
    renderChatFeed();
  }

  // ===================================================================
  // WORKSPACE 2: 视频生成 (模式 + 快速上传 9+3 + Prompt + @引用)
  // ===================================================================
  function setVideoMode(mode) {
    state.vMode = mode;
    $("videoModeSeg")
      .querySelectorAll(".mode-btn")
      .forEach((b) => b.classList.toggle("active", b.dataset.vmode === mode));

    const refDock = $("refDock");
    const hint = $("composerModeHint");
    const promptEl = $("videoPrompt");

    if (mode === "t2v") {
      refDock.classList.add("hidden");
      hint.textContent = "纯文字直接生成音画，无需上传参考素材";
      promptEl.placeholder = "输入画面描述、运镜、声音与台词（例：大雪纷飞的林间，一只白虎缓步穿过松林，风雪呼啸） · Ctrl+Enter 生成";
    } else if (mode === "i2v") {
      refDock.classList.remove("hidden");
      $("btnAddVid").classList.add("hidden");
      $("btnAddFirstFrame")?.classList.add("hidden");
      $("btnAddLastFrame")?.classList.add("hidden");
      hint.textContent = "上传 1 张参考图（+ 可选 1 段声音），保持人物/主体一致";
      promptEl.placeholder = "输入动作与镜头描述，可用 @图1 引用参考图（例：@图1 微笑抬头看向镜头，笑着说：“晚上好呀”）";
    } else {
      refDock.classList.remove("hidden");
      $("btnAddVid").classList.remove("hidden");
      $("btnAddFirstFrame")?.classList.remove("hidden");
      $("btnAddLastFrame")?.classList.remove("hidden");
      hint.textContent = "共最多 9张图（含首尾帧） + 3视频 + 3音频，点卡片标签或敲 @ 直接引用";
      promptEl.placeholder = "输入画面描述、动作与台词（例：@图1 在 @图2 中微笑转身，动作参考 @视频1，用 @音频1 说话：“欢迎来到这里”） · Ctrl+Enter 生成";
    }
    renderRefDock();
    closeAtMenu();
  }

  function renderHostRefDropdown() {
    const sel = $("pickHostRefSelect");
    const installed = state.hosts.filter((h) => h.assets_installed !== false);
    sel.innerHTML =
      `<option value="">＋ 从角色库选...</option>` +
      installed
        .map((h) => `<option value="${esc(h.host_id)}">${esc(h.name || h.host_id)} (${esc(h.aspect || "9:16")})</option>`)
        .join("");
  }

  function renderRefDock() {
    const isI2V = state.vMode === "i2v";
    const maxImg = isI2V ? 1 : 9;
    const maxVid = isI2V ? 0 : 3;
    const maxAud = isI2V ? 1 : 3;

    const imgs = state.refs.images.slice(0, maxImg);
    const vids = state.refs.videos.slice(0, maxVid);
    const auds = state.refs.audios.slice(0, maxAud);

    $("cntImg").textContent = `${imgs.length}/${maxImg}`;
    $("cntVid").textContent = `${vids.length}/${maxVid}`;
    $("cntAud").textContent = `${auds.length}/${maxAud}`;

    const hasFF = !isI2V && imgs.some((x) => x.role === "first_frame");
    const hasLF = !isI2V && imgs.some((x) => x.role === "last_frame");
    $("btnAddFirstFrame")?.classList.toggle("has-kf", hasFF);
    $("btnAddLastFrame")?.classList.toggle("has-kf", hasLF);
    if ($("lblFirstFrame")) $("lblFirstFrame").textContent = hasFF ? "✓ 首帧" : "＋ 首帧";
    if ($("lblLastFrame")) $("lblLastFrame").textContent = hasLF ? "✓ 尾帧" : "＋ 尾帧";

    const total = imgs.length + vids.length + auds.length;
    $("btnClearRefs").classList.toggle("hidden", total === 0);

    const cards = [];
    imgs.forEach((item, i) => {
      const tag = `@图${i + 1}`;
      const rVal = item.role === "first_frame" || item.role === "last_frame" ? item.role : "subject";
      const rLbl = rVal === "first_frame" ? "首帧" : rVal === "last_frame" ? "尾帧" : "参考";
      cards.push(`
        <div class="ref-card">
          ${item.url ? `<img class="ref-card-thumb" src="${esc(item.url)}" alt="${esc(tag)}" />` : `<span class="ref-card-icon">🖼</span>`}
          <div class="ref-card-body">
            <button type="button" class="ref-tag-btn img" data-insert-tag="${tag}" title="点击插入到 Prompt">${tag}</button>
            <span class="ref-card-name">${esc(item.name)}</span>
          </div>
          ${!isI2V ? `<button type="button" class="ref-mini-btn ${rVal !== "subject" ? "on" : ""}" data-cycle-role="${i}" title="点击切换图片作用：参考 / 首帧 / 尾帧">${rLbl}</button>` : ""}
          <button type="button" class="ref-remove" data-rm-kind="images" data-rm-idx="${i}" title="移除">×</button>
        </div>`);
    });

    vids.forEach((item, i) => {
      const tag = `@视频${i + 1}`;
      cards.push(`
        <div class="ref-card">
          <span class="ref-card-icon">🎞</span>
          <div class="ref-card-body">
            <button type="button" class="ref-tag-btn vid" data-insert-tag="${tag}" title="点击插入到 Prompt">${tag}</button>
            <span class="ref-card-name">${esc(item.name)}</span>
          </div>
          <button type="button" class="ref-mini-btn ${item.includeAudio ? "on" : ""}" data-toggle-va="${i}" title="是否参考该视频原声">
            ${item.includeAudio ? "🔊原声" : "🔇静音"}
          </button>
          <button type="button" class="ref-remove" data-rm-kind="videos" data-rm-idx="${i}" title="移除">×</button>
        </div>`);
    });

    auds.forEach((item, i) => {
      const tag = `@音频${i + 1}`;
      const isPlay = state.playingAudioUrl && state.playingAudioUrl === item.url;
      cards.push(`
        <div class="ref-card">
          <span class="ref-card-icon">🎵</span>
          <div class="ref-card-body">
            <button type="button" class="ref-tag-btn aud" data-insert-tag="${tag}" title="点击插入到 Prompt">${tag}</button>
            <span class="ref-card-name">${esc(item.name)}</span>
          </div>
          ${item.url ? `<button type="button" class="ref-mini-btn ${isPlay ? "on" : ""}" data-play-aud="${esc(item.url)}" title="试听">${isPlay ? "⏹" : "▶"}</button>` : ""}
          <button type="button" class="ref-remove" data-rm-kind="audios" data-rm-idx="${i}" title="移除">×</button>
        </div>`);
    });

    const box = $("refCards");
    box.innerHTML = cards.join("");

    box.querySelectorAll("[data-insert-tag]").forEach((b) => {
      b.addEventListener("click", () => insertTagAtCursor(b.dataset.insertTag));
    });
    box.querySelectorAll("[data-rm-kind]").forEach((b) => {
      b.addEventListener("click", () => {
        const kind = b.dataset.rmKind;
        const idx = Number(b.dataset.rmIdx);
        state.refs[kind].splice(idx, 1);
        renderRefDock();
      });
    });
    box.querySelectorAll("[data-cycle-role]").forEach((b) => {
      b.addEventListener("click", () => {
        const idx = Number(b.dataset.cycleRole);
        const curItem = state.refs.images[idx];
        if (!curItem) return;
        const order = ["subject", "first_frame", "last_frame"];
        const cur = order.includes(curItem.role) ? curItem.role : "subject";
        const nxt = order[(order.indexOf(cur) + 1) % order.length];
        if (nxt === "first_frame" || nxt === "last_frame") {
          state.refs.images.forEach((x, j) => {
            if (j !== idx && x.role === nxt) x.role = "subject";
          });
        }
        curItem.role = nxt;
        renderRefDock();
      });
    });
    box.querySelectorAll("[data-toggle-va]").forEach((b) => {
      b.addEventListener("click", () => {
        const idx = Number(b.dataset.toggleVa);
        if (state.refs.videos[idx]) {
          state.refs.videos[idx].includeAudio = !state.refs.videos[idx].includeAudio;
          renderRefDock();
        }
      });
    });
    box.querySelectorAll("[data-play-aud]").forEach((b) => {
      b.addEventListener("click", () => togglePreviewAudio(b.dataset.playAud));
    });
  }

  function togglePreviewAudio(url) {
    const audio = $("previewAudio");
    if (state.playingAudioUrl === url && !audio.paused) {
      audio.pause();
      state.playingAudioUrl = "";
      renderRefDock();
      return;
    }
    state.playingAudioUrl = url;
    audio.src = url;
    audio.play().catch(() => {});
    audio.onended = () => {
      state.playingAudioUrl = "";
      renderRefDock();
    };
    renderRefDock();
  }

  async function uploadRefFiles(fileList, forcedKind = "", forcedRole = "") {
    const files = Array.from(fileList || []);
    if (!files.length) return;
    if (forcedRole && state.vMode !== "omni") {
      setVideoMode("omni");
    } else if (state.vMode === "t2v") {
      setVideoMode(files.length > 1 ? "omni" : "i2v");
    }

    for (const file of files) {
      const lower = (file.name || "").toLowerCase();
      let kind = forcedKind;
      if (!kind) {
        if (/\.(png|jpg|jpeg|webp)$/.test(lower)) kind = "image";
        else if (/\.(mp4|mov|mkv|webm)$/.test(lower)) kind = "video";
        else if (/\.(wav|mp3|flac|m4a)$/.test(lower)) kind = "audio";
      }
      if (!kind) {
        toast(`不支持的文件格式：${file.name}`, "err");
        continue;
      }
      if (kind === "video" && state.vMode === "i2v") {
        setVideoMode("omni");
      }

      const bucket = kind === "image" ? "images" : kind === "video" ? "videos" : "audios";
      const cap = state.vMode === "i2v" ? 1 : kind === "image" ? 9 : 3;
      const replaceIdx =
        kind === "image" && (forcedRole === "first_frame" || forcedRole === "last_frame")
          ? state.refs.images.findIndex((x) => x.role === forcedRole)
          : -1;
      if (replaceIdx < 0 && state.refs[bucket].length >= cap) {
        if (state.vMode === "i2v" && kind === "image") {
          state.refs.images = [];
        } else {
          toast(
            kind === "image"
              ? `图片已达上限（含首尾帧共 ${cap} 张）`
              : `${kind === "video" ? "视频" : "音频"}已达上限 (${cap})`,
            "err"
          );
          continue;
        }
      }

      const fd = new FormData();
      fd.append("file", file);
      try {
        const up = await api(`/api/v1/cinema/upload?kind=${kind}`, { method: "POST", body: fd });
        const item = { path: up.path, url: up.url, name: file.name };
        if (kind === "video") item.includeAudio = state.refs.audios.length === 0;
        if (kind === "image" && (forcedRole === "first_frame" || forcedRole === "last_frame")) {
          item.role = forcedRole;
        }
        if (replaceIdx >= 0) {
          state.refs.images[replaceIdx] = item;
        } else {
          state.refs[bucket].push(item);
        }
        renderRefDock();
      } catch (err) {
        toast(`上传 ${file.name} 失败：${err.message}`, "err");
      }
    }
  }

  function addHostToRefs(hid) {
    const h = hostById(hid);
    if (!h) return;
    if (state.vMode === "t2v") setVideoMode("i2v");
    const maxImg = state.vMode === "i2v" ? 1 : 9;
    const maxAud = state.vMode === "i2v" ? 1 : 3;
    const tok = `host:${h.host_id}`;

    if (h.avatar_url && !state.refs.images.some((x) => x.path === tok)) {
      if (state.vMode === "i2v") state.refs.images = [];
      if (state.refs.images.length < maxImg) {
        state.refs.images.push({ path: tok, url: h.avatar_url, name: h.name || h.host_id });
      }
    }
    if (h.audio_url && !state.refs.audios.some((x) => x.path === tok)) {
      if (state.vMode === "i2v") state.refs.audios = [];
      if (state.refs.audios.length < maxAud) {
        state.refs.audios.push({ path: tok, url: h.audio_url, name: `${h.name || h.host_id} 声纹` });
      }
    }
    renderRefDock();
    toast(`已加入角色「${h.name || h.host_id}」到参考槽`, "ok");
  }

  // ===== @mention Autocomplete in Prompt Box =====
  function getActiveRefTags() {
    if (state.vMode === "t2v") return [];
    const isI2V = state.vMode === "i2v";
    const items = [];
    state.refs.images.slice(0, isI2V ? 1 : 9).forEach((x, i) => {
      items.push({ tag: `@图${i + 1}`, name: x.name, thumb: x.url });
    });
    if (!isI2V) {
      state.refs.videos.slice(0, 3).forEach((x, i) => {
        items.push({ tag: `@视频${i + 1}`, name: x.name, thumb: "" });
      });
    }
    state.refs.audios.slice(0, isI2V ? 1 : 3).forEach((x, i) => {
      items.push({ tag: `@音频${i + 1}`, name: x.name, thumb: "" });
    });
    return items;
  }

  function insertTagAtCursor(tag, replaceFrom = -1) {
    const el = $("videoPrompt");
    const val = el.value;
    const end = el.selectionEnd ?? val.length;
    const start = replaceFrom >= 0 ? replaceFrom : el.selectionStart ?? val.length;
    const prefix = val.slice(0, start);
    const suffix = val.slice(end);
    const needSpace = suffix && !/^\s/.test(suffix) ? " " : "";
    el.value = prefix + tag + needSpace + suffix;
    const pos = prefix.length + tag.length + needSpace.length;
    el.focus();
    el.setSelectionRange(pos, pos);
    closeAtMenu();
  }

  function openAtMenu(startPos) {
    const items = getActiveRefTags();
    if (!items.length) {
      closeAtMenu();
      return;
    }
    state.atMenuOpen = true;
    state.atItems = items;
    state.atActiveIdx = 0;
    state.atStartPos = startPos;
    renderAtPopup();
  }

  function closeAtMenu() {
    state.atMenuOpen = false;
    state.atStartPos = -1;
    $("atPopup").classList.add("hidden");
  }

  function renderAtPopup() {
    const pop = $("atPopup");
    if (!state.atMenuOpen || !state.atItems.length) {
      pop.classList.add("hidden");
      return;
    }
    pop.innerHTML = state.atItems
      .map(
        (it, i) => `
        <button type="button" class="at-opt ${i === state.atActiveIdx ? "active" : ""}" data-at-idx="${i}">
          ${it.thumb ? `<img src="${esc(it.thumb)}" alt="" />` : ""}
          <b>${esc(it.tag)}</b>
          <span style="color:var(--text-dim);font-size:11px;">${esc(it.name)}</span>
        </button>`
      )
      .join("");
    pop.classList.remove("hidden");
    pop.querySelectorAll("[data-at-idx]").forEach((b) => {
      b.addEventListener("mousedown", (e) => {
        e.preventDefault();
        const item = state.atItems[Number(b.dataset.atIdx)];
        if (item) insertTagAtCursor(item.tag, state.atStartPos);
      });
    });
  }

  // ===== Video Generation & History =====
  function showVideoView(mode) {
    // mode: 'empty' | 'progress' | 'player'
    $("vEmptyState").classList.toggle("hidden", mode !== "empty");
    $("vProgressState").classList.toggle("hidden", mode !== "progress");
    $("vPlayerWrap").classList.toggle("hidden", mode !== "player");
  }

  function showResultItem(item) {
    if (!item || !item.mp4_url) return;
    state.selectedHistoryKey = item.key;
    const vid = $("resultVideo");
    vid.src = item.mp4_url;
    vid.play().catch(() => {});

    $("vResultBadge").textContent = item.badge || "视频";
    $("vResultPrompt").textContent = item.prompt || "";
    $("vDownloadBtn").href = item.mp4_url;
    $("vDownloadBtn").setAttribute("download", `${item.id}.mp4`);
    $("vRemixBtn").dataset.itemKey = item.key;

    showVideoView("player");
    renderHistoryStrip();
  }

  async function loadVideoHistory() {
    try {
      const [qRes, cRes] = await Promise.all([
        api("/api/v1/video/quick/jobs").catch(() => ({ jobs: [] })),
        api("/api/v1/cinema/projects").catch(() => ({ projects: [] })),
      ]);

      const merged = [];
      let hasBackendRunning = false;
      for (const j of qRes.jobs || []) {
        const isGen = j.status === "queued" || j.status === "running";
        if (!isGen && (j.status !== "done" || !j.mp4_url)) continue;
        if (isGen) hasBackendRunning = true;
        const mLabel = j.mode === "t2v" ? "纯文生" : j.mode === "i2v" ? "单图参考" : j.ref_summary || "全能参考";
        merged.push({
          key: `q:${j.job_id}`,
          type: "quick",
          id: j.job_id,
          prompt: j.prompt || "",
          mode: j.mode || "omni",
          aspect_bucket: j.aspect_bucket || "768p_16x9",
          quality_tier: j.quality_tier || "3+3",
          duration: 5,
          images: j.images || [],
          videos: j.videos || [],
          video_include_audio: j.video_include_audio || [],
          audios: j.audios || [],
          badge: `5s · ${mLabel} · ${j.quality_tier || "3+3"} · ${j.elapsed_s || 0}s`,
          mp4_url: j.mp4_url || "",
          thumb_url: j.thumb_url || "",
          generating: isGen,
          progress: Number(j.progress || (isGen ? 12 : 100)),
          stage: j.stage || (isGen ? "生成中..." : ""),
          ts: Number(j.created_at || 0),
        });
      }
      for (const p of cRes.projects || []) {
        const isGen = Boolean(p.running);
        if (!isGen && !p.final_mp4_url) continue;
        if (isGen) hasBackendRunning = true;
        const dur = Math.round(p.estimated_duration_s || Math.max(5, Number(p.total_windows || 1) * 5));
        const w = Number(p.width || 1344);
        const h = Number(p.height || 768);
        const r = w / Math.max(1, h);
        const bucket =
          r >= 2.0 ? "768p_21x9"
          : r >= 1.6 ? "768p_16x9"
          : r >= 1.42 ? "768p_3x2"
          : r >= 1.15 ? "768p_4x3"
          : r >= 0.9 ? "768p_1x1"
          : r >= 0.7 ? "768p_3x4"
          : r >= 0.62 ? "768p_2x3"
          : "768p_9x16";
        const doneN = Number(p.done_windows || 0);
        const totN = Number(p.total_windows || 0);
        merged.push({
          key: `c:${p.project_id}`,
          type: "cinema",
          id: p.project_id,
          prompt: p.prompt || p.title || "",
          mode: "omni",
          aspect_bucket: bucket,
          quality_tier: p.quality_tier || "3+3",
          duration: dur,
          badge: `${dur}s 长片 · ${p.quality_tier || "3+3"}`,
          mp4_url: p.final_mp4_url || "",
          thumb_url: p.thumbnail_url || (doneN > 0 ? `/api/v1/cinema/projects/${encodeURIComponent(p.project_id)}/media/shots/w000_thumb.png` : ""),
          generating: isGen,
          progress: Number(p.progress || (isGen ? Math.round((doneN / Math.max(1, totN)) * 90) : 100)),
          stage: isGen ? `生成中 ${doneN}/${totN} 镜` : "",
          done_windows: doneN,
          total_windows: totN,
          ts: Number(p.updated_at || 0),
        });
      }
      merged.sort((a, b) => (b.generating ? 1 : 0) - (a.generating ? 1 : 0) || b.ts - a.ts);
      state.history = merged.slice(0, 20);
      renderHistoryStrip();

      if (!state.activeJob && !state.selectedHistoryKey && state.history.length) {
        const firstDone = state.history.find((x) => !x.generating && x.mp4_url);
        if (firstDone) showResultItem(firstDone);
      }
      if (hasBackendRunning && !state._bgHistTimer) {
        state._bgHistTimer = setTimeout(() => {
          state._bgHistTimer = null;
          if (!document.hidden) loadVideoHistory();
        }, 3000);
      }
    } catch (_) {}
  }

  function renderHistoryStrip() {
    const strip = $("historyStrip");
    const list = $("historyList");
    const cards = [...state.history];
    if (state.activeJob) {
      const aKey = state.activeJob.id
        ? `${state.activeJob.type === "quick" ? "q" : "c"}:${state.activeJob.id}`
        : "__active__";
      const existingIdx = cards.findIndex((x) => x.key === aKey);
      const liveCard = {
        key: aKey,
        type: state.activeJob.type || "cinema",
        id: state.activeJob.id || "",
        prompt: state.activeJob.prompt || $("videoPrompt")?.value.trim() || "新生成任务",
        duration: state.activeJob.duration || 5,
        thumb_url: state.activeJob.thumb_url || (existingIdx >= 0 ? cards[existingIdx].thumb_url : ""),
        generating: true,
        progress: Number(state.activeJob.livePct || state.activeJob.basePct || 4),
        stage: state.activeJob.liveStage || "生成中...",
        done_windows: Number(state.activeJob.doneWins || 0),
        total_windows: Number(state.activeJob.totalWins || 0),
        isLocalActive: true,
      };
      if (existingIdx >= 0) cards.splice(existingIdx, 1);
      cards.unshift(liveCard);
    }
    if (!cards.length) {
      strip.classList.add("hidden");
      return;
    }
    strip.classList.remove("hidden");
    list.innerHTML = cards
      .map((it) => {
        if (it.generating) {
          const pct = Math.max(0, Math.min(100, Math.round(Number(it.progress || 0))));
          const lbl = it.total_windows ? `生成中 ${it.done_windows || 0}/${it.total_windows}` : `生成中 ${pct}%`;
          return `
          <div class="hist-card generating ${it.isLocalActive ? "active" : ""}" data-hkey="${esc(it.key)}" data-is-gen="1" data-gen-type="${esc(it.type)}" data-gen-id="${esc(it.id || "")}">
            <div class="hist-thumb-gen">
              ${it.thumb_url ? `<img class="hist-thumb" src="${esc(it.thumb_url)}" alt="" />` : ""}
              <div class="hist-gen-overlay">
                <span class="spinner spinner-sm" style="width:11px;height:11px;border-width:1.5px;"></span>
                <span class="hist-gen-pct">${esc(lbl)}</span>
              </div>
              <div class="hist-gen-bar"><i style="width:${pct}%"></i></div>
            </div>
            <div class="hist-meta" title="${esc(it.prompt)}">${esc(it.prompt || it.id || "生成中...")}</div>
          </div>`;
        }
        return `
        <div class="hist-card ${it.key === state.selectedHistoryKey ? "active" : ""}" data-hkey="${esc(it.key)}">
          ${
            it.thumb_url
              ? `<img class="hist-thumb" src="${esc(it.thumb_url)}" alt="" loading="lazy" />`
              : `<div class="hist-thumb-ph">🎬 ${it.duration}s</div>`
          }
          <div class="hist-meta" title="${esc(it.prompt)}">${esc(it.prompt || it.id)}</div>
          <button type="button" class="hist-del" data-del-key="${esc(it.key)}" title="删除">×</button>
        </div>`;
      })
      .join("");

    list.querySelectorAll(".hist-card").forEach((card) => {
      card.addEventListener("click", (e) => {
        if (e.target.closest(".hist-del")) return;
        if (card.dataset.isGen === "1") {
          showVideoView("progress");
          return;
        }
        const item = state.history.find((x) => x.key === card.dataset.hkey);
        if (item) showResultItem(item);
      });
    });
    list.querySelectorAll(".hist-del").forEach((btn) => {
      btn.addEventListener("click", async (e) => {
        e.stopPropagation();
        const item = state.history.find((x) => x.key === btn.dataset.delKey);
        if (!item) return;
        try {
          const url =
            item.type === "quick"
              ? `/api/v1/video/quick/jobs/${encodeURIComponent(item.id)}`
              : `/api/v1/cinema/projects/${encodeURIComponent(item.id)}`;
          await api(url, { method: "DELETE" });
          if (state.selectedHistoryKey === item.key) {
            state.selectedHistoryKey = "";
            showVideoView("empty");
          }
          await loadVideoHistory();
          toast("已删除记录", "ok");
        } catch (err) {
          toast(`删除失败：${err.message}`, "err");
        }
      });
    });
  }

  function getSelectedDuration() {
    const selVal = $("selDuration").value;
    if (selVal === "custom") {
      const raw = Number($("customDurInput").value || 0);
      return Number.isFinite(raw) && raw >= 5 ? Math.round(raw) : 60;
    }
    return Number(selVal || 5);
  }

  function setSelectedDuration(sec) {
    const s = Math.max(5, Math.round(Number(sec || 5)));
    const presets = ["5", "15", "30", "60", "120", "300"];
    if (presets.includes(String(s))) {
      $("selDuration").value = String(s);
      $("customDurWrap").classList.add("hidden");
    } else {
      $("selDuration").value = "custom";
      $("customDurInput").value = String(s);
      $("customDurWrap").classList.remove("hidden");
    }
  }

  function setVideoProgress({ pct = null, stage = "", etaText = null, shots = null } = {}) {
    if (stage) {
      $("vProgStage").textContent = stage;
      if (state.activeJob) state.activeJob.liveStage = stage;
    }
    if (pct !== null && Number.isFinite(pct)) {
      const clamped = Math.max(0, Math.min(100, Math.round(pct)));
      $("vProgFill").style.width = `${clamped}%`;
      $("vProgPct").textContent = `${clamped}%`;
      if (state.activeJob) state.activeJob.livePct = clamped;
      const bar = document.querySelector(".hist-card.generating.active .hist-gen-bar > i");
      const plbl = document.querySelector(".hist-card.generating.active .hist-gen-pct");
      if (bar) bar.style.width = `${clamped}%`;
      if (plbl && !state.activeJob?.totalWins) plbl.textContent = `生成中 ${clamped}%`;
    }
    if (etaText !== null) {
      $("vProgEta").textContent = etaText;
    }
    if (shots !== null) {
      const box = $("vShotPills");
      if (!shots.length) {
        box.classList.add("hidden");
        box.innerHTML = "";
      } else {
        box.classList.remove("hidden");
        box.innerHTML = shots
          .map((sh, i) => {
            const label = sh.status === "done" ? `✓ 镜${i + 1}` : sh.status === "active" ? `⟳ 镜${i + 1}` : `镜${i + 1}`;
            if (sh.status === "done" && sh.url) {
              return `<a class="shot-pill done" href="${esc(sh.url)}" target="_blank" title="点击预览第 ${i + 1} 镜">${label}</a>`;
            }
            return `<span class="shot-pill ${sh.status}">${label}</span>`;
          })
          .join("");
      }
    }
  }

  function remixHistoryItem(key) {
    const item = state.history.find((x) => x.key === key);
    if (!item) return;
    setVideoMode(item.mode || "omni");
    $("videoPrompt").value = item.prompt || "";
    if (item.aspect_bucket && Array.from($("selAspect").options).some((o) => o.value === item.aspect_bucket)) {
      $("selAspect").value = item.aspect_bucket;
    }
    if (item.quality_tier) $("selTier").value = item.quality_tier;
    if (item.duration) setSelectedDuration(item.duration);

    if (item.type === "quick") {
      const mapPath = (p, kind) => {
        if (String(p).startsWith("host:")) {
          const hid = p.slice(5);
          const h = hostById(hid);
          return {
            path: p,
            url: kind === "image" ? (h && h.avatar_url) || "" : (h && h.audio_url) || "",
            name: (h && h.name) || hid,
          };
        }
        const fname = String(p).split("/").pop() || p;
        return { path: p, url: `/api/v1/cinema/uploads/${encodeURIComponent(fname)}`, name: fname };
      };
      state.refs.images = (item.images || []).map((p) => mapPath(p, "image"));
      state.refs.videos = (item.videos || []).map((p, i) => ({
        ...mapPath(p, "video"),
        includeAudio: item.video_include_audio && i < item.video_include_audio.length ? Boolean(item.video_include_audio[i]) : true,
      }));
      state.refs.audios = (item.audios || []).map((p) => mapPath(p, "audio"));
      renderRefDock();
    }
    $("videoPrompt").focus();
    toast("已回填 Prompt 与参考素材，可直接修改再生成", "ok");
  }

  function finishActiveJob() {
    if (state.activeJob) {
      if (state.activeJob.timer) clearInterval(state.activeJob.timer);
      if (state.activeJob.es) state.activeJob.es.close();
      state.activeJob = null;
    }
    $("btnGenerateVideo").disabled = false;
    $("btnGenerateVideo").textContent = "▶ 开始生成";
    $("vCancelBtn").classList.add("hidden");
    renderEnginePill();
    renderHistoryStrip();
  }

  async function startVideoGeneration() {
    if (state.activeJob) return;
    const prompt = $("videoPrompt").value.trim();
    if (!prompt) {
      toast("请先输入 Prompt 画面描述", "err");
      $("videoPrompt").focus();
      return;
    }

    const mode = state.vMode;
    const aspect_bucket = $("selAspect").value;
    const duration = getSelectedDuration();
    const quality_tier = $("selTier").value || "3+3";
    if (duration < 5) {
      toast("时长不能少于 5 秒", "err");
      return;
    }

    const images = mode === "t2v" ? [] : state.refs.images.slice(0, mode === "i2v" ? 1 : 9).map((x) => x.path);
    const image_roles =
      mode === "omni"
        ? state.refs.images.slice(0, 9).map((x) => (x.role === "first_frame" || x.role === "last_frame" ? x.role : "subject"))
        : [];
    const videos = mode === "omni" ? state.refs.videos.slice(0, 3).map((x) => x.path) : [];
    const video_include_audio = mode === "omni" ? state.refs.videos.slice(0, 3).map((x) => Boolean(x.includeAudio)) : [];
    const audios = mode === "t2v" ? [] : state.refs.audios.slice(0, mode === "i2v" ? 1 : 3).map((x) => x.path);

    if (mode === "i2v" && !images.length) {
      toast("单图参考模式请先上传 1 张图片（或切换到纯文生视频）", "err");
      return;
    }

    $("btnGenerateVideo").disabled = true;
    $("btnGenerateVideo").textContent = "生成中...";
    showVideoView("progress");
    const estShots = Math.max(1, Math.round(duration / 5));
    setVideoProgress({
      pct: 4,
      stage: duration === 5 ? "正在提交生成任务..." : `正在拆解分镜脚本（目标 ${duration}s · 约 ${estShots} 镜）...`,
      etaText: duration === 5 ? "预计 ~12s" : `预计 ~${estShots * 11}s`,
      shots: [],
    });
    $("vProgSub").textContent = "已用时 0.0s";

    const startedAt = Date.now();
    state.activeJob = {
      type: duration === 5 ? "quick" : "cinema",
      id: "",
      prompt,
      duration,
      startedAt,
      timer: null,
      basePct: 4,
      livePct: 4,
      liveStage: duration === 5 ? "正在提交任务..." : "拆解分镜中...",
      thumb_url: "",
    };
    renderHistoryStrip();
    const timer = setInterval(() => {
      const sec = (Date.now() - startedAt) / 1000;
      $("vProgSub").textContent = `已用时 ${sec.toFixed(1)}s`;
      const job = state.activeJob;
      if (job && job.type === "quick" && job.genStartedLocalAt > 0 && job.basePct < 92) {
        const gSec = Math.max(0, (Date.now() - job.genStartedLocalAt) / 1000);
        const est = Math.max(4, job.estGenS || 10);
        const smooth = Math.min(91, 55 + Math.round((gSec / est) * 36));
        const rem = Math.max(1, Math.round(est - gSec));
        setVideoProgress({ pct: Math.max(job.basePct, smooth), etaText: `预计剩余 ~${rem}s` });
      } else if ((!job || !job.id) && duration > 5) {
        // Planning phase gentle progress up to 11%
        setVideoProgress({ pct: Math.min(11, 4 + Math.floor(sec / 2.2)) });
      }
    }, 250);
    state.activeJob.timer = timer;

    try {
      if (duration === 5) {
        const res = await api("/api/v1/video/quick", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            prompt,
            mode,
            aspect_bucket,
            quality_tier,
            images,
            image_roles,
            videos,
            video_include_audio,
            audios,
          }),
        });
        const jid = res.job.job_id;
        state.activeJob = {
          type: "quick",
          id: jid,
          prompt,
          duration: 5,
          startedAt,
          timer,
          basePct: Number(res.job.progress || 8),
          livePct: Number(res.job.progress || 8),
          liveStage: res.job.stage || "准备参考素材",
          genStartedLocalAt: 0,
          estGenS: Number(res.job.est_gen_s || 10),
        };
        setVideoProgress({ pct: state.activeJob.basePct, stage: res.job.stage || "准备参考素材" });
        renderEnginePill();
        renderHistoryStrip();
        pollQuickJob(jid);
      } else {
        // Multi-shot arbitrary-length cinema: 1-click Plan -> Render
        const user_assets = [];
        images.forEach((p, i) => {
          const role = mode === "omni" && (state.refs.images[i]?.role === "first_frame" || state.refs.images[i]?.role === "last_frame")
            ? state.refs.images[i].role
            : "";
          user_assets.push({
            asset_id: `u_img_${i + 1}`,
            kind: "image",
            category: role || (i === 0 ? "character" : "location"),
            role: role || undefined,
            name: state.refs.images[i]?.name || `RefImg${i + 1}`,
            path: p,
            priority: role || i < 2 ? "hero" : "aux",
          });
        });
        videos.forEach((p, i) =>
          user_assets.push({
            asset_id: `u_vid_${i + 1}`,
            kind: "video",
            category: "motion",
            name: state.refs.videos[i]?.name || `RefVid${i + 1}`,
            path: p,
            include_audio: Boolean(state.refs.videos[i]?.includeAudio),
            priority: "hero",
          })
        );
        audios.forEach((p, i) =>
          user_assets.push({
            asset_id: `u_aud_${i + 1}`,
            kind: "audio",
            category: "voice",
            name: state.refs.audios[i]?.name || `RefAud${i + 1}`,
            path: p,
            priority: "hero",
          })
        );

        const planRes = await api("/api/v1/cinema/plan", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            prompt,
            mode,
            aspect_bucket,
            target_duration_s: duration,
            quality_tier,
            user_assets,
            backend: "auto",
          }),
        });
        const sb = planRes.storyboard;
        const pid = sb.project_id;
        const totalWins = (sb.windows || []).length || estShots;
        const shots = Array.from({ length: totalWins }, () => ({ status: "pending", url: "" }));
        const renderStartAt = Date.now();
        let doneCount = 0;

        setVideoProgress({
          pct: 12,
          stage: `分镜完成（共 ${totalWins} 镜），开始 8 卡渲染...`,
          etaText: `0 / ${totalWins} 镜`,
          shots,
        });
        $("vCancelBtn").classList.remove("hidden");

        await api(`/api/v1/cinema/projects/${encodeURIComponent(pid)}/render`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ backend: "auto", tier: quality_tier }),
        });

        const es = new EventSource(`/api/v1/cinema/projects/${encodeURIComponent(pid)}/events`);
        state.activeJob = {
          type: "cinema",
          id: pid,
          prompt,
          duration,
          startedAt,
          timer,
          es,
          totalWins,
          livePct: 12,
          liveStage: `开始渲染 0/${totalWins} 镜`,
          thumb_url: "",
        };
        renderEnginePill();
        renderHistoryStrip();

        es.addEventListener("cinema", async (ev) => {
          try {
            const msg = JSON.parse(ev.data);
            if (msg.type === "window_start") {
              const idx = Number(msg.index ?? msg.window_id ?? 0);
              const tot = Number(msg.total || totalWins);
              if (idx >= 0 && idx < shots.length) shots[idx].status = "active";
              const pct = msg.progress ?? Math.round(12 + (doneCount / Math.max(1, tot)) * 80);
              const eta =
                doneCount > 0
                  ? `第 ${idx + 1} / ${tot} 镜 · 预计剩余 ~${Math.max(3, Math.round(((Date.now() - renderStartAt) / 1000 / doneCount) * (tot - doneCount)))}s`
                  : `第 ${idx + 1} / ${tot} 镜`;
              setVideoProgress({
                pct,
                stage: `正在渲染 第 ${idx + 1} / ${tot} 镜（${quality_tier}）...`,
                etaText: eta,
                shots,
              });
            } else if (msg.type === "window_done") {
              const idx = Number(msg.index ?? msg.window_id ?? doneCount);
              const tot = Number(msg.total || totalWins);
              doneCount = Number(msg.done_count || doneCount + 1);
              if (idx >= 0 && idx < shots.length) {
                shots[idx].status = "done";
                if (msg.preview_mp4_url) shots[idx].url = msg.preview_mp4_url;
              }
              if (state.activeJob) {
                state.activeJob.doneWins = doneCount;
                if (msg.thumbnail_url && !state.activeJob.thumb_url) {
                  state.activeJob.thumb_url = msg.thumbnail_url;
                }
                renderHistoryStrip();
              }
              const pct = msg.progress ?? Math.round(12 + (doneCount / Math.max(1, tot)) * 80);
              const avgS = (Date.now() - renderStartAt) / 1000 / Math.max(1, doneCount);
              const remS = Math.max(0, Math.round(avgS * (tot - doneCount)));
              setVideoProgress({
                pct,
                stage: `已完成 ${doneCount} / ${tot} 镜`,
                etaText: remS > 0 ? `预计剩余 ~${remS}s` : "即将拼接成片...",
                shots,
              });
            } else if (msg.type === "status" && msg.stage) {
              const stageMap = {
                acquiring_lease: "连接 8 卡推理引擎...",
                loading_1gpu_engine: "加载单卡推理引擎...",
                mastering: "正在无缝拼接母带与封装 MP4...",
                cancelling: "正在取消生成...",
              };
              setVideoProgress({
                pct: msg.progress ?? (msg.stage === "mastering" ? 95 : null),
                stage: stageMap[msg.stage] || `阶段：${msg.stage}`,
              });
            } else if (msg.type === "cancelled") {
              finishActiveJob();
              showVideoView(state.selectedHistoryKey ? "player" : "empty");
              toast(`已取消生成（已完成 ${msg.done_windows || 0} 镜）`);
            } else if (msg.type === "complete") {
              setVideoProgress({ pct: 100, stage: "生成完成！", etaText: "100%" });
              finishActiveJob();
              await loadVideoHistory();
              const found = state.history.find((x) => x.id === pid);
              if (found) showResultItem(found);
              toast(`长片生成完成（共 ${totalWins} 镜）！`, "ok");
            } else if (msg.type === "error") {
              finishActiveJob();
              showVideoView(state.history.length ? "player" : "empty");
              toast(`生成失败：${msg.error || "未知错误"}`, "err");
            }
          } catch (_) {}
        });
        es.onerror = () => {
          checkCinemaFallback(pid);
        };
      }
    } catch (err) {
      clearInterval(timer);
      finishActiveJob();
      showVideoView(state.selectedHistoryKey ? "player" : "empty");
      toast(`生成失败：${err.message}`, "err");
    }
  }

  async function pollQuickJob(jid, failCount = 0) {
    if (!state.activeJob || state.activeJob.id !== jid) return;
    try {
      const res = await api(`/api/v1/video/quick/jobs/${encodeURIComponent(jid)}`);
      const j = res.job;
      if (!j) throw new Error("missing job payload");
      if (state.activeJob && state.activeJob.id === jid) {
        const jp = Number(j.progress || 0);
        state.activeJob.basePct = Math.max(state.activeJob.basePct || 0, jp);
        if ((j.gen_started_at || jp >= 55) && !state.activeJob.genStartedLocalAt) {
          state.activeJob.genStartedLocalAt = Date.now();
        }
        if (j.est_gen_s) state.activeJob.estGenS = Number(j.est_gen_s);
      }
      setVideoProgress({
        pct: state.activeJob ? state.activeJob.basePct : Number(j.progress || 0),
        stage: j.stage || "正在生成...",
      });
      if (j.status === "done") {
        setVideoProgress({ pct: 100, stage: "已完成", etaText: `${j.elapsed_s || 0}s` });
        finishActiveJob();
        await loadVideoHistory();
        const found = state.history.find((x) => x.id === jid);
        if (found) showResultItem(found);
        toast(`视频生成完成 (${j.elapsed_s || 0}s)`, "ok");
        return;
      }
      if (j.status === "error") {
        finishActiveJob();
        showVideoView(state.selectedHistoryKey ? "player" : "empty");
        toast(`生成失败：${j.error || "引擎返回错误"}`, "err");
        return;
      }
      setTimeout(() => pollQuickJob(jid, 0), 900);
    } catch (_) {
      if (failCount >= 8) {
        finishActiveJob();
        showVideoView(state.selectedHistoryKey ? "player" : "empty");
        toast("任务状态轮询超时，请刷新历史记录确认", "err");
        return;
      }
      setTimeout(() => pollQuickJob(jid, failCount + 1), 1800);
    }
  }

  async function checkCinemaFallback(pid) {
    if (!state.activeJob || state.activeJob.id !== pid) return;
    try {
      const res = await api(`/api/v1/cinema/projects/${encodeURIComponent(pid)}`);
      if (!res.running) {
        finishActiveJob();
        await loadVideoHistory();
        const found = state.history.find((x) => x.id === pid);
        if (found) {
          showResultItem(found);
          toast("长片生成完成！", "ok");
        } else if (res.error) {
          showVideoView(state.selectedHistoryKey ? "player" : "empty");
          toast(`生成失败：${res.error}`, "err");
        }
      }
    } catch (_) {}
  }

  // ===== Drag & Drop Helper =====
  function bindDropZone(el, onFiles) {
    ["dragenter", "dragover"].forEach((ev) => {
      el.addEventListener(ev, (e) => {
        e.preventDefault();
        el.classList.add("drag-over");
      });
    });
    ["dragleave", "drop"].forEach((ev) => {
      el.addEventListener(ev, (e) => {
        e.preventDefault();
        el.classList.remove("drag-over");
      });
    });
    el.addEventListener("drop", (e) => {
      const files = e.dataTransfer && e.dataTransfer.files;
      if (files && files.length) onFiles(files);
    });
  }

  // ===== Event Wiring =====
  function bindEvents() {
    // Workspace switch
    $("tabLive").addEventListener("click", () => setWorkspace("live"));
    $("tabVideo").addEventListener("click", () => setWorkspace("video"));

    // Live Quick-Cast
    $("qcImgInput").addEventListener("change", (e) => handleQuickCastImageFile(e.target.files[0]));
    $("qcAudioInput").addEventListener("change", (e) => handleQuickCastAudioFile(e.target.files[0]));
    $("qcClearBtn").addEventListener("click", clearQuickCastDraft);
    $("qcCropBtn").addEventListener("click", () => openQcCropper(false));
    $("qcAspectSelect").addEventListener("change", (e) => setQcAspectValue(e.target.value));
    $("qcCropAspectSelect").addEventListener("change", (e) => {
      setQcAspectValue(e.target.value);
      qcCrop.aspectVal = e.target.value;
      renderQcCropCanvas();
    });
    $("qcCropZoom").addEventListener("input", (e) => {
      qcCrop.zoom = Math.max(1, Math.min(4, Number(e.target.value) || 1));
      $("qcCropZoomVal").textContent = `${qcCrop.zoom.toFixed(2)}×`;
      renderQcCropCanvas();
    });
    $("qcCropResetBtn").addEventListener("click", () => resetQcCropView(true));
    $("qcCropCloseBtn").addEventListener("click", closeQcCropper);
    $("qcCropCancelBtn").addEventListener("click", closeQcCropper);
    $("qcCropApplyBtn").addEventListener("click", applyQcCrop);
    $("qcCropModal").addEventListener("click", (e) => {
      if (e.target === $("qcCropModal")) closeQcCropper();
    });
    const cropStage = $("qcCropStage");
    cropStage.addEventListener("pointerdown", (e) => {
      if (!qcCrop.img || !qcCrop.rect) return;
      qcCrop.dragging = true;
      qcCrop.lastX = e.clientX;
      qcCrop.lastY = e.clientY;
      cropStage.classList.add("dragging");
      try {
        cropStage.setPointerCapture(e.pointerId);
      } catch (_) {}
    });
    cropStage.addEventListener("pointermove", (e) => {
      if (!qcCrop.dragging || !qcCrop.img || !qcCrop.rect) return;
      const dx = e.clientX - qcCrop.lastX;
      const dy = e.clientY - qcCrop.lastY;
      qcCrop.lastX = e.clientX;
      qcCrop.lastY = e.clientY;
      const { box, cl } = qcCrop.rect;
      qcCrop.cx -= (dx / Math.max(1, box.w)) * cl.normW;
      qcCrop.cy -= (dy / Math.max(1, box.h)) * cl.normH;
      renderQcCropCanvas();
    });
    const endCropDrag = () => {
      qcCrop.dragging = false;
      cropStage.classList.remove("dragging");
    };
    cropStage.addEventListener("pointerup", endCropDrag);
    cropStage.addEventListener("pointercancel", endCropDrag);
    cropStage.addEventListener(
      "wheel",
      (e) => {
        if (!qcCrop.img) return;
        e.preventDefault();
        const delta = e.deltaY < 0 ? 0.12 : -0.12;
        qcCrop.zoom = Math.max(1, Math.min(4, qcCrop.zoom + delta));
        $("qcCropZoom").value = String(qcCrop.zoom);
        $("qcCropZoomVal").textContent = `${qcCrop.zoom.toFixed(2)}×`;
        renderQcCropCanvas();
      },
      { passive: false }
    );
    $("qcGoLiveBtn").addEventListener("click", () => submitQuickCast(true));
    $("qcSaveOnlyBtn").addEventListener("click", () => submitQuickCast(false));

    bindDropZone($("quickCastCard"), (files) => {
      for (const f of files) {
        if (/\.(png|jpg|jpeg|webp)$/i.test(f.name)) handleQuickCastImageFile(f);
        else if (/\.(wav|mp3|flac|m4a)$/i.test(f.name)) handleQuickCastAudioFile(f);
      }
    });
    bindDropZone($("liveStageBox"), (files) => {
      const img = Array.from(files).find((f) => /\.(png|jpg|jpeg|webp)$/i.test(f.name));
      if (img) handleQuickCastImageFile(img);
    });

    // Live stage controls
    $("btnStartLive").addEventListener("click", startLive);
    $("stageStartBtn").addEventListener("click", startLive);
    $("btnStopLive").addEventListener("click", stopLive);
    if ($("btnResetOrigin")) {
      $("btnResetOrigin").addEventListener("click", resetToOrigin);
    }

    $("btnMuteToggle").addEventListener("click", () => {
      const v = $("liveVideo");
      v.muted = !v.muted;
      $("btnMuteToggle").textContent = v.muted ? "🔇 静音" : "🔊 声音";
    });
    $("btnFullscreen").addEventListener("click", () => {
      const box = $("liveStageBox");
      if (document.fullscreenElement) document.exitFullscreen().catch(() => {});
      else box.requestFullscreen && box.requestFullscreen().catch(() => {});
    });

    // Broadcast mode
    $("broadcastModeSeg")
      .querySelectorAll(".seg-btn")
      .forEach((b) => {
        b.addEventListener("click", async () => {
          try {
            await api("/api/v1/mode", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ mode: b.dataset.bmode }),
            });
            $("broadcastModeSeg")
              .querySelectorAll(".seg-btn")
              .forEach((x) => x.classList.toggle("active", x === b));
          } catch (err) {
            toast(err.message, "err");
          }
        });
      });

    // Chat form & quick chips
    $("chatForm").addEventListener("submit", (e) => {
      e.preventDefault();
      const text = $("chatInput").value.trim();
      if (!text) return;
      const nickname = $("chatNick").value.trim() || "观众";
      $("chatInput").value = "";
      sendDanmaku({ type: "chat", text, nickname });
    });
    document.querySelectorAll("[data-quick-chat]").forEach((b) => {
      b.addEventListener("click", () => {
        sendDanmaku({ type: "chat", text: b.dataset.quickChat, nickname: $("chatNick").value.trim() || "观众" });
      });
    });
    document.querySelectorAll("[data-quick-gift]").forEach((b) => {
      b.addEventListener("click", () => {
        sendDanmaku({
          type: "gift",
          gift_name: b.dataset.quickGift,
          count: 1,
          nickname: $("chatNick").value.trim() || "观众",
        });
      });
    });

    // Secondary live ops
    $("govSelect").addEventListener("change", async () => {
      try {
        await api("/api/v1/session/governance", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ preset: $("govSelect").value }),
        });
        toast("已切换合规策略", "ok");
      } catch (err) {
        toast(err.message, "err");
      }
    });

    // Reference Image 2: stage draft -> director clicks ⚡ 触发 (or Enter) -> remove smoothly reverts to origin!
    $("ref2Input").addEventListener("change", (e) => {
      if (e.target.files && e.target.files[0]) uploadRef2File(e.target.files[0]);
      e.target.value = "";
    });
    bindDropZone($("ref2Card"), (files) => {
      const f = Array.from(files).find((x) => /\.(png|jpe?g|webp)$/i.test(x.name) || (x.type || "").startsWith("image/"));
      if (f) uploadRef2File(f);
    });
    document.querySelectorAll("[data-ref2-chip]").forEach((b) => {
      b.addEventListener("click", () => {
        const inp = $("lcRef2Desc");
        if (!inp) return;
        inp.value = b.dataset.ref2Chip || "";
        inp.focus();
      });
    });
    if ($("btnTriggerRef2")) {
      $("btnTriggerRef2").addEventListener("click", triggerRef2Live);
    }
    $("lcRef2Desc").addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        triggerRef2Live();
      }
    });
    $("btnClearRef2").addEventListener("click", () => {
      if (state.ref2Draft && !state.liveControls.ref2_path) {
        state.ref2Draft = null;
        if ($("lcRef2Desc")) $("lcRef2Desc").value = "";
        syncLiveControlsUI(state.liveControls);
        toast("已取消暂存的参考图 2");
        return;
      }
      state.ref2Draft = null;
      if ($("lcRef2Desc")) $("lcRef2Desc").value = "";
      pushLiveControls(
        { clear_ref2: true, revert_to_origin: true },
        "↺ 已移除参考图 2，正在丝滑回到主播源状态"
      );
      state.localChatFeed.push({
        kind: "director",
        who: "🎬 导播台",
        text: "已移除参考图2，丝滑回到主播初始状态",
        sentAt: Date.now(),
      });
      renderChatFeed();
    });

    // Optional Emotion Sliders (notify Agent via StageCmdEvent)
    const EMO_PRESETS = {
      gentle: { gentle: 100, shy: 0, jealous: 0, dark: 0, cute: 0 },
      shy: { gentle: 0, shy: 80, jealous: 0, dark: 0, cute: 0 },
      jealous: { gentle: 0, shy: 0, jealous: 90, dark: 0, cute: 0 },
      dark: { gentle: 0, shy: 0, jealous: 0, dark: 100, cute: 0 },
      cute: { gentle: 0, shy: 0, jealous: 0, dark: 0, cute: 100 },
    };
    document.querySelectorAll("[data-emo-preset]").forEach((b) => {
      b.addEventListener("click", () => {
        const preset = EMO_PRESETS[b.dataset.emoPreset];
        if (!preset) return;
        pushLiveControls({ emotion_sliders: preset }, `💓 已触发情绪：${b.textContent}`);
      });
    });
    $("btnZeroEmotions").addEventListener("click", () => {
      pushLiveControls(
        { emotion_sliders: { gentle: 0, shy: 0, jealous: 0, dark: 0, cute: 0 } },
        "已将情绪滑块归零"
      );
    });
    for (const [key, slId, valId] of EMO_MAP) {
      const inp = $(slId);
      if (!inp) continue;
      inp.addEventListener("input", () => {
        const lbl = $(valId);
        if (lbl) lbl.textContent = `${inp.value}%`;
      });
      inp.addEventListener("change", () => {
        pushLiveControls({ emotion_sliders: { [key]: Number(inp.value || 0) } });
      });
    }
    $("btnAddRtmp").addEventListener("click", async () => {
      const url = $("rtmpUrlInput").value.trim();
      if (!url) return;
      try {
        await api("/api/v1/egress/sinks", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ protocol: url.startsWith("rtmps://") ? "rtmps" : "rtmp", url }),
        });
        $("rtmpUrlInput").value = "";
        toast("已添加推流目标", "ok");
      } catch (err) {
        toast(err.message, "err");
      }
    });
    $("btnRecordToggle").addEventListener("click", async () => {
      try {
        await api("/api/v1/egress/record", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ action: state.recording ? "stop" : "start" }),
        });
        toast(state.recording ? "正在停止录屏..." : "已开始录屏 MP4", "ok");
      } catch (err) {
        toast(err.message, "err");
      }
    });

    // Video mode & ref uploads
    $("videoModeSeg")
      .querySelectorAll(".mode-btn")
      .forEach((b) => {
        b.addEventListener("click", () => setVideoMode(b.dataset.vmode));
      });
    $("refImgInput").addEventListener("change", (e) => {
      uploadRefFiles(e.target.files, "image");
      e.target.value = "";
    });
    $("refFirstFrameInput")?.addEventListener("change", (e) => {
      uploadRefFiles(e.target.files, "image", "first_frame");
      e.target.value = "";
    });
    $("refLastFrameInput")?.addEventListener("change", (e) => {
      uploadRefFiles(e.target.files, "image", "last_frame");
      e.target.value = "";
    });
    $("refVidInput").addEventListener("change", (e) => {
      uploadRefFiles(e.target.files, "video");
      e.target.value = "";
    });
    $("refAudInput").addEventListener("change", (e) => {
      uploadRefFiles(e.target.files, "audio");
      e.target.value = "";
    });
    $("pickHostRefSelect").addEventListener("change", (e) => {
      if (e.target.value) addHostToRefs(e.target.value);
      e.target.value = "";
    });
    $("btnClearRefs").addEventListener("click", () => {
      state.refs = { images: [], videos: [], audios: [] };
      renderRefDock();
    });
    bindDropZone($("composerDock"), (files) => uploadRefFiles(files));

    // Prompt @mention popup + Ctrl+Enter
    const promptEl = $("videoPrompt");
    promptEl.addEventListener("input", () => {
      const pos = promptEl.selectionStart ?? 0;
      const before = promptEl.value.slice(0, pos);
      const m = before.match(/@([^\s@]*)$/);
      if (m) {
        openAtMenu(pos - m[0].length);
      } else {
        closeAtMenu();
      }
    });
    promptEl.addEventListener("keydown", (e) => {
      if (state.atMenuOpen) {
        if (e.key === "ArrowRight" || e.key === "ArrowDown") {
          e.preventDefault();
          state.atActiveIdx = (state.atActiveIdx + 1) % state.atItems.length;
          renderAtPopup();
          return;
        }
        if (e.key === "ArrowLeft" || e.key === "ArrowUp") {
          e.preventDefault();
          state.atActiveIdx = (state.atActiveIdx - 1 + state.atItems.length) % state.atItems.length;
          renderAtPopup();
          return;
        }
        if (e.key === "Enter" || e.key === "Tab") {
          e.preventDefault();
          const item = state.atItems[state.atActiveIdx];
          if (item) insertTagAtCursor(item.tag, state.atStartPos);
          return;
        }
        if (e.key === "Escape") {
          e.preventDefault();
          closeAtMenu();
          return;
        }
      }
      if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
        e.preventDefault();
        startVideoGeneration();
      }
    });
    promptEl.addEventListener("blur", () => setTimeout(closeAtMenu, 150));

    // Custom unlimited duration toggle
    $("selDuration").addEventListener("change", () => {
      const isCustom = $("selDuration").value === "custom";
      $("customDurWrap").classList.toggle("hidden", !isCustom);
      if (isCustom) {
        $("customDurInput").focus();
        $("customDurInput").select();
      }
    });

    // Video generate / remix / cancel
    $("btnGenerateVideo").addEventListener("click", startVideoGeneration);
    $("vRemixBtn").addEventListener("click", () => remixHistoryItem($("vRemixBtn").dataset.itemKey));
    $("vCancelBtn").addEventListener("click", async () => {
      if (state.activeJob && state.activeJob.type === "cinema") {
        try {
          await api(`/api/v1/cinema/projects/${encodeURIComponent(state.activeJob.id)}/cancel`, { method: "POST" });
          toast("已发送取消指令");
        } catch (_) {}
      }
    });
  }

  // ===== Init =====
  async function init() {
    bindEvents();
    const lv = $("liveVideo");
    if (lv) {
      lv.addEventListener("timeupdate", syncPlaybackOverlay);
      lv.addEventListener("playing", syncPlaybackOverlay);
      lv.addEventListener("loadeddata", syncPlaybackOverlay);
    }
    setWorkspace(state.ws);
    setVideoMode("omni");
    await Promise.all([refreshCapabilities(), loadHosts(), loadLiveControls(), loadVideoHistory()]);
    connectLiveSSE();
    setInterval(() => {
      if (!document.hidden) refreshCapabilities();
    }, 5000);
    setInterval(() => {
      if (!document.hidden) updateDanmakuCountdowns();
    }, 100);
  }

  window.addEventListener("DOMContentLoaded", init);
})();
