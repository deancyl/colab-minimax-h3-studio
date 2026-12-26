/* H3 Workbench Compact-Flow UX & Unified 0-CCU CPU AI Drawer Module (IIFE) */
(function (global) {
  "use strict";

  function $(id) {
    return document.getElementById(id);
  }

  function collectActEnvs() {
    const grid = $("actsGrid");
    if (!grid) return [];
    const fields = Array.from(grid.querySelectorAll(".act-field")).filter((el) => !el.hidden);
    const envs = fields.map((el) => {
      const inp = el.querySelector(".act-env-input");
      return inp ? String(inp.value || "").trim() : "";
    });
    return envs.some(Boolean) ? envs : [];
  }

  function clearActEnvs() {
    const grid = $("actsGrid");
    if (!grid) return;
    grid.querySelectorAll(".act-env-input").forEach((inp) => {
      inp.value = "";
    });
  }

  function collectVisibleActs() {
    const grid = $("actsGrid");
    if (!grid) return [];
    return Array.from(grid.querySelectorAll(".act-field"))
      .filter((el) => !el.hidden)
      .map((el) => {
        const ta = el.querySelector(".act-raw-ta");
        return ta ? String(ta.value || "").trim() : "";
      });
  }

  function getSelectedDurationSafe() {
    const checked = document.querySelector('input[name="duration_sec"]:checked');
    return checked ? parseInt(checked.value, 10) || 15 : 15;
  }

  function getSelectedModeSafe() {
    const checked = document.querySelector('input[name="compute_mode"]:checked');
    return checked ? String(checked.value || "free") : "free";
  }

  let _selectedRefFiles = [];
  let _thumbUrls = [];
  let _defaultStartBtnText = "";

  function _clearThumbUrls() {
    _thumbUrls.forEach((u) => {
      try { URL.revokeObjectURL(u); } catch (_) {}
    });
    _thumbUrls = [];
  }

  function getRefFiles() {
    if (_selectedRefFiles.length > 0) return _selectedRefFiles.slice();
    const inp = $("refImageInput");
    return inp && inp.files ? Array.from(inp.files) : [];
  }

  function getMultiRefConfig() {
    const modeSel = $("multiRefModeSelect");
    const aspSel = $("multiRefAspectSelect");
    return {
      mode: modeSel ? String(modeSel.value || "chain") : "chain",
      aspect: aspSel ? String(aspSel.value || "auto") : "auto",
    };
  }

  function _renderMultiRefThumbs() {
    const wrap = $("multiRefThumbs");
    if (!wrap) return;
    _clearThumbUrls();
    wrap.replaceChildren();
    _selectedRefFiles.forEach((file, idx) => {
      const card = document.createElement("div");
      card.className = "multi-ref-thumb";
      const img = document.createElement("img");
      const url = URL.createObjectURL(file);
      _thumbUrls.push(url);
      img.src = url;
      img.alt = file.name || `图 ${idx + 1}`;
      const lbl = document.createElement("div");
      lbl.className = "multi-ref-thumb-label";
      lbl.textContent = `${idx + 1}. ${file.name || "image"}`;
      const acts = document.createElement("div");
      acts.className = "multi-ref-thumb-actions";

      const btnL = document.createElement("button");
      btnL.type = "button";
      btnL.className = "btn xs";
      btnL.textContent = "←";
      btnL.disabled = idx === 0;
      btnL.addEventListener("click", () => {
        if (idx > 0) {
          const tmp = _selectedRefFiles[idx - 1];
          _selectedRefFiles[idx - 1] = _selectedRefFiles[idx];
          _selectedRefFiles[idx] = tmp;
          refreshFlowUi();
        }
      });

      const btnR = document.createElement("button");
      btnR.type = "button";
      btnR.className = "btn xs";
      btnR.textContent = "→";
      btnR.disabled = idx === _selectedRefFiles.length - 1;
      btnR.addEventListener("click", () => {
        if (idx < _selectedRefFiles.length - 1) {
          const tmp = _selectedRefFiles[idx + 1];
          _selectedRefFiles[idx + 1] = _selectedRefFiles[idx];
          _selectedRefFiles[idx] = tmp;
          refreshFlowUi();
        }
      });

      const btnX = document.createElement("button");
      btnX.type = "button";
      btnX.className = "btn xs";
      btnX.textContent = "×";
      btnX.addEventListener("click", () => {
        _selectedRefFiles.splice(idx, 1);
        if (_selectedRefFiles.length === 0 && $("refImageInput")) {
          $("refImageInput").value = "";
        }
        refreshFlowUi();
      });

      acts.appendChild(btnL);
      acts.appendChild(btnR);
      acts.appendChild(btnX);
      card.appendChild(img);
      card.appendChild(lbl);
      card.appendChild(acts);
      wrap.appendChild(card);
    });
  }

  function refreshFlowUi() {
    const refFiles = getRefFiles();
    const refCount = refFiles.length;
    const isMulti = refCount >= 2;
    const bgmFile = $("bgmAudioInput") && $("bgmAudioInput").files && $("bgmAudioInput").files[0];
    const totalCount = refCount + (bgmFile ? 1 : 0);

    const refChip = $("refImageChip");
    if (refChip) refChip.classList.toggle("has-file", refCount > 0);
    const bgmChip = $("bgmAudioChip");
    if (bgmChip) bgmChip.classList.toggle("has-file", Boolean(bgmFile));

    const badge = $("assetStepBadge");
    if (badge) {
      badge.textContent = isMulti ? `${refCount} 张分镜图` : `已选 ${totalCount} 项`;
      badge.className = totalCount > 0 ? "pill ok nowrap-pill" : "pill nowrap-pill";
      badge.hidden = totalCount === 0;
    }
    const tray = $("assetSelectedTray");
    if (tray) tray.hidden = totalCount === 0;

    const refRow = $("refSelectedRow");
    if (refRow) refRow.hidden = refCount !== 1;
    const freeTip = $("freeRefTip");
    if (freeTip) freeTip.hidden = !(refCount === 1 && getSelectedModeSafe() !== "pro");

    const multiBar = $("multiRefBar");
    if (multiBar) {
      multiBar.hidden = !isMulti;
      if (isMulti) {
        const cfg = getMultiRefConfig();
        const actCnt = Math.min(12, cfg.mode === "pairs" ? Math.floor(refCount / 2) : (refCount - 1));
        const modeText = cfg.mode === "pairs" ? "成对硬切" : "串联连拍";
        const sumEl = $("multiRefSummary");
        if (sumEl) {
          sumEl.textContent = `已选 ${refCount} 张 · ${modeText} ${actCnt} 幕 (${actCnt * 5}s) · 自动跳过定妆`;
        }
        _renderMultiRefThumbs();
      } else {
        _clearThumbUrls();
      }
    }

    const visionBar = $("visionDirectorBar");
    if (visionBar) visionBar.hidden = refCount === 0;
    const btnQuickGo = $("btnQuickIdeaGo");
    if (btnQuickGo && !btnQuickGo.disabled) {
      btnQuickGo.textContent = refCount > 0 ? `👁️ 结合 ${refCount} 张图帮写` : "✨ 从零帮写";
    }

    const bgmRow = $("bgmSelectedRow");
    if (bgmRow) bgmRow.hidden = !bgmFile;

    const startBtn = $("btnStartAudition");
    if (startBtn) {
      if (!_defaultStartBtnText) _defaultStartBtnText = startBtn.textContent.trim();
      const dur = getSelectedDurationSafe();
      const modeKey = getSelectedModeSafe();
      const modeBadge = modeKey === "pro" ? "Pro" : modeKey === "hybrid" ? "Free→Pro" : "Free";
      const isSimple = document.body && document.body.classList.contains("ui-simple");
      const autoEl = isSimple ? $("simpleAutoFinishCheck") : $("goalModeCheck");
      const isAutoGoal = isSimple
        ? Boolean(autoEl && autoEl.checked)
        : Boolean(autoEl && autoEl.checked && (!$("goalAutoAnchorCheck") || $("goalAutoAnchorCheck").checked));
      if (isMulti) {
        const cfg = getMultiRefConfig();
        const actCnt = Math.min(12, cfg.mode === "pairs" ? Math.floor(refCount / 2) : (refCount - 1));
        const modeText = cfg.mode === "pairs" ? "成对" : "串联";
        startBtn.textContent = `开始多图直出（${modeText} ${actCnt} 幕 · ${actCnt * 5}s）`;
      } else if (isAutoGoal) {
        startBtn.textContent = `开始全自动生成（${modeBadge} · ${dur}s）`;
      } else {
        startBtn.textContent = `先拍 5s 样片（确认后出 ${dur}s）`;
      }
    }
    _updateSimpleConfigSummary();

    const skipBtn = $("btnSkipAudition");
    if (skipBtn) {
      skipBtn.hidden = refCount !== 1;
    }
  }

  async function apiJsonSafe(url, opts) {
    const { timeoutMs = 120000, signal: userSignal, ...fetchOpts } = opts || {};
    const controller = !userSignal && typeof AbortController !== "undefined" ? new AbortController() : null;
    const timer = controller && timeoutMs > 0 ? setTimeout(() => controller.abort(), timeoutMs) : null;
    let res;
    try {
      res = await fetch(url, {
        ...fetchOpts,
        signal: userSignal || (controller ? controller.signal : undefined),
      });
    } finally {
      if (timer) clearTimeout(timer);
    }
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.detail || data.error || `HTTP ${res.status}`);
    }
    return data;
  }

  let _lastOptimizedPayload = null;
  let _pollTimer = null;
  const _VISION_BACKEND_STORAGE_KEY = "h3_vision_backend";
  let _visionModelsRegistry = {
    cpu_3b: {
      key: "qwen25_vl_3b",
      backend: "cpu_3b",
      label: "Qwen2.5-VL-3B-Instruct 视觉导演（0-CCU CPU）",
      short_label: "CPU 3B（免抢卡）",
      use_gpu: false,
      is_custom: false,
      handler_type: "qwen25_vl",
    },
    gpu_t4_7b: {
      key: "qwen25_vl_7b",
      backend: "gpu_t4_7b",
      label: "Qwen2.5-VL-7B-Instruct 视觉导演（Free T4 精准 · 0 Pro CCU）",
      short_label: "Free T4 7B（精准看图）",
      use_gpu: true,
      is_custom: false,
      handler_type: "qwen25_vl",
    },
  };

  function _getVisionBackendMeta(backendKey) {
    const key = String(backendKey || "cpu_3b").trim() || "cpu_3b";
    if (_visionModelsRegistry && _visionModelsRegistry[key]) {
      return _visionModelsRegistry[key];
    }
    return {
      key,
      backend: key,
      label: key,
      short_label: key,
      use_gpu: key === "gpu_t4_7b",
      is_custom: key === "custom_local",
    };
  }

  function _getVisionBackendTag(backendKey) {
    const meta = _getVisionBackendMeta(backendKey);
    return String(meta.short_label || meta.label || backendKey || "CPU 3B");
  }

  function _readSavedVisionBackend() {
    try {
      return String(global.localStorage.getItem(_VISION_BACKEND_STORAGE_KEY) || "").trim();
    } catch (_) {
      return "";
    }
  }

  function _saveVisionBackendChoice(val) {
    try {
      if (val) {
        global.localStorage.setItem(_VISION_BACKEND_STORAGE_KEY, String(val));
      }
    } catch (_) {}
  }

  function _renderVisionBackendSelect(modelsMap, preferredVal) {
    if (modelsMap && typeof modelsMap === "object" && Object.keys(modelsMap).length > 0) {
      _visionModelsRegistry = Object.assign({}, modelsMap);
    }
    const sel = $("visionBackendSelect");
    if (!sel) return;
    const keys = Object.keys(_visionModelsRegistry);
    const currentVal = String(preferredVal || sel.value || _readSavedVisionBackend() || "cpu_3b");
    const builtinOpts = [];
    const customOpts = [];
    keys.forEach((k) => {
      const item = _visionModelsRegistry[k] || {};
      const opt = document.createElement("option");
      opt.value = k;
      opt.textContent = String(item.short_label || item.label || k);
      if (item.is_custom) {
        customOpts.push(opt);
      } else {
        builtinOpts.push(opt);
      }
    });
    if (customOpts.length > 0) {
      const grpB = document.createElement("optgroup");
      grpB.label = `内置 ${builtinOpts.length} 档位`;
      grpB.replaceChildren(...builtinOpts);
      const grpC = document.createElement("optgroup");
      grpC.label = `本地自定义槽位 (${customOpts.length})`;
      grpC.replaceChildren(...customOpts);
      sel.replaceChildren(grpB, grpC);
    } else {
      sel.replaceChildren(...builtinOpts);
    }
    const chosen = keys.includes(currentVal) ? currentVal : (keys.includes("cpu_3b") ? "cpu_3b" : (keys[0] || "cpu_3b"));
    sel.value = chosen;
    _saveVisionBackendChoice(chosen);
  }

  function _syncVisionCustomEngineFields() {
    const engSel = $("visionCustomEngine");
    const ggufBox = $("visionCustomGgufFields");
    const hfBox = $("visionCustomHfFields");
    const isHf = engSel && String(engSel.value || "gguf") === "transformers_4bit";
    if (ggufBox) ggufBox.hidden = Boolean(isHf);
    if (hfBox) hfBox.hidden = !isHf;
  }

  function _applyVisionCustomTemplate(tplKey) {
    const engSel = $("visionCustomEngine");
    const archSel = $("visionCustomArch");
    const maxPx = $("visionCustomMaxPixels");
    const devSel = $("visionCustomDevice");
    const hdlSel = $("visionCustomHandler");
    const thkChk = $("visionCustomThinking");
    const statusEl = $("visionCustomStatus");
    if (tplKey === "gguf") {
      if (engSel) engSel.value = "gguf";
      if (devSel) devSel.value = "gpu_t4";
      if (hdlSel) hdlSel.value = "qwen25_vl";
      if (thkChk) thkChk.checked = false;
    } else if (tplKey === "thinking") {
      if (engSel) engSel.value = "transformers_4bit";
      if (archSel) archSel.value = "qwen3_vl";
      if (maxPx) maxPx.value = "602112";
      if (thkChk) thkChk.checked = true;
    } else if (tplKey === "llava") {
      if (engSel) engSel.value = "transformers_4bit";
      if (archSel) archSel.value = "llava";
      if (maxPx) maxPx.value = "602112";
      if (thkChk) thkChk.checked = false;
    } else if (tplKey === "qwen2vl") {
      if (engSel) engSel.value = "transformers_4bit";
      if (archSel) archSel.value = "qwen2_vl";
      if (maxPx) maxPx.value = "501760";
      if (thkChk) thkChk.checked = false;
    }
    _syncVisionCustomEngineFields();
    if (statusEl) {
      statusEl.textContent = "已套用 T4 安全参数模板，请填写模型仓库 ID 或 GGUF/mmproj 链接后保存。";
      statusEl.hidden = false;
    }
  }

  function _renderVisionCustomSlotList(slots) {
    const listEl = $("visionCustomSlotList");
    if (!listEl) return;
    const arr = Array.isArray(slots) ? slots : [];
    if (arr.length === 0) {
      listEl.replaceChildren();
      return;
    }
    const rows = arr.map((slot) => {
      const row = document.createElement("div");
      row.style.cssText = "display:flex;align-items:center;justify-content:space-between;gap:8px;padding:4px 8px;border:1px solid var(--border);border-radius:6px;font-size:0.78rem;";
      const info = document.createElement("span");
      const engTag = slot.engine === "transformers_4bit"
        ? `HF 4-bit · ${slot.hf_repo_id || ""}`
        : `GGUF · ${slot.filename || ""}`;
      info.textContent = `${slot.label || slot.id} (${engTag})`;
      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "btn xs";
      delBtn.textContent = "删除";
      delBtn.addEventListener("click", async () => {
        delBtn.disabled = true;
        try {
          const data = await apiJsonSafe("/api/director/vision-custom-models", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ action: "delete", id: slot.id }),
          });
          if (data && data.vision_director_models) {
            _renderVisionBackendSelect(data.vision_director_models, _readSavedVisionBackend());
          }
          _renderVisionCustomSlotList(data.vision_director_custom_models || []);
        } catch (_) {
          delBtn.disabled = false;
        }
      });
      row.appendChild(info);
      row.appendChild(delBtn);
      return row;
    });
    listEl.replaceChildren(...rows);
  }

  function _prefillVisionCustomForm(customCfg) {
    const cfg = customCfg && typeof customCfg === "object" ? customCfg : {};
    const en = $("visionCustomEnabled");
    const lbl = $("visionCustomLabel");
    const dev = $("visionCustomDevice");
    const hdl = $("visionCustomHandler");
    const gguf = $("visionCustomGgufUrl");
    const mmproj = $("visionCustomMmprojUrl");
    if (en) en.checked = cfg.enabled !== false;
    if (lbl) lbl.value = String(cfg.label || "");
    if (dev) dev.value = cfg.device === "cpu" ? "cpu" : "gpu_t4";
    if (hdl) {
      const hv = String(cfg.handler_type || "qwen25_vl");
      hdl.value = ["qwen25_vl", "qwen3_vl", "llava15", "llava16", "minicpm_v"].includes(hv) ? hv : "qwen25_vl";
    }
    if (gguf) gguf.value = String(cfg.gguf_url || "");
    if (mmproj) mmproj.value = String(cfg.mmproj_url || "");
    _syncVisionCustomEngineFields();
  }

  async function _loadVisionDirectorConfig() {
    const engSel = $("visionCustomEngine");
    if (engSel && !engSel.dataset.bound) {
      engSel.dataset.bound = "1";
      engSel.addEventListener("change", _syncVisionCustomEngineFields);
    }
    _syncVisionCustomEngineFields();
    try {
      const data = await apiJsonSafe("/api/config");
      if (data && data.vision_director_models) {
        _renderVisionBackendSelect(data.vision_director_models, _readSavedVisionBackend());
      }
      if (data && data.vision_director_custom) {
        _prefillVisionCustomForm(data.vision_director_custom);
      }
      if (data && Array.isArray(data.vision_director_custom_models)) {
        _renderVisionCustomSlotList(data.vision_director_custom_models);
      }
    } catch (_) {
      _renderVisionBackendSelect(_visionModelsRegistry, _readSavedVisionBackend());
    }
  }

  async function _submitVisionCustomConfig(clearMode) {
    const statusEl = $("visionCustomStatus");
    const btnSave = $("btnSaveVisionCustom");
    const btnClear = $("btnClearVisionCustom");
    if (clearMode) {
      ["visionCustomLabel", "visionCustomGgufUrl", "visionCustomMmprojUrl", "visionCustomHfRepo"].forEach((id) => {
        const el = $(id);
        if (el) el.value = "";
      });
      if (statusEl) {
        statusEl.textContent = "已清空输入框（已保存的模型可在下方列表单独删除）。";
        statusEl.hidden = false;
      }
      return;
    }

    const engSel = $("visionCustomEngine");
    const engine = engSel ? String(engSel.value || "gguf") : "gguf";
    const slotPayload =
      engine === "transformers_4bit"
        ? {
            enabled: true,
            engine: "transformers_4bit",
            label: $("visionCustomLabel") ? String($("visionCustomLabel").value || "").trim() : "",
            hf_repo_id: $("visionCustomHfRepo") ? String($("visionCustomHfRepo").value || "").trim() : "",
            arch_family: $("visionCustomArch") ? String($("visionCustomArch").value || "auto") : "auto",
            max_pixels: $("visionCustomMaxPixels") ? parseInt($("visionCustomMaxPixels").value || "602112", 10) : 602112,
            thinking_mode: Boolean($("visionCustomThinking") && $("visionCustomThinking").checked),
          }
        : {
            enabled: Boolean($("visionCustomEnabled") ? $("visionCustomEnabled").checked : true),
            engine: "gguf",
            label: $("visionCustomLabel") ? String($("visionCustomLabel").value || "").trim() : "",
            device: $("visionCustomDevice") ? String($("visionCustomDevice").value || "gpu_t4") : "gpu_t4",
            handler_type: $("visionCustomHandler") ? String($("visionCustomHandler").value || "qwen25_vl") : "qwen25_vl",
            gguf_url: $("visionCustomGgufUrl") ? String($("visionCustomGgufUrl").value || "").trim() : "",
            mmproj_url: $("visionCustomMmprojUrl") ? String($("visionCustomMmprojUrl").value || "").trim() : "",
          };

    if (btnSave) btnSave.disabled = true;
    if (btnClear) btnClear.disabled = true;
    if (statusEl) {
      statusEl.textContent = "正在校验并保存到本地模型库（data/local_config.json）...";
      statusEl.hidden = false;
    }
    try {
      const data = await apiJsonSafe("/api/director/vision-custom-models", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action: "upsert", slot: slotPayload }),
      });
      if (data && Array.isArray(data.vision_director_custom_models)) {
        _renderVisionCustomSlotList(data.vision_director_custom_models);
      }
      if (data && data.vision_director_models) {
        const keys = Object.keys(data.vision_director_models);
        const latestKey = keys[keys.length - 1];
        _renderVisionBackendSelect(data.vision_director_models, latestKey);
      }
      if (statusEl) {
        statusEl.textContent = "✅ 已添加到本地自定义视觉模型库，可直接在看图下拉框切换。";
        statusEl.hidden = false;
      }
    } catch (err) {
      if (statusEl) {
        statusEl.textContent = `❌ 保存失败：${err.message}`;
        statusEl.hidden = false;
      }
    } finally {
      if (btnSave) btnSave.disabled = false;
      if (btnClear) btnClear.disabled = false;
    }
  }

  function _renderInlineOptimizeResult(resObj) {
    const card = $("inlineOptimizeCard");
    const body = $("inlineOptimizeBody");
    const meta = $("inlineOptimizeMeta");
    if (!card || !body) return;
    _lastOptimizedPayload = resObj;
    const isCached = Boolean(resObj.cached);
    const isVision = String(resObj.director_mode || "") === "vision";
    const lintScore = resObj.lint && typeof resObj.lint.score === "number" ? `${resObj.lint.score}/100` : "-";
    const acts = Array.isArray(resObj.acts) ? resObj.acts : [];
    const actEnvs = Array.isArray(resObj.act_envs) ? resObj.act_envs : [];
    const degraded = Array.isArray(resObj.degraded_acts) ? resObj.degraded_acts : [];
    const bpa = Number(resObj.beats_per_act) || 0;
    const fallbackPerAct = bpa >= 4 ? 15 : bpa === 2 ? 10 : 5;
    const durSec = Number(resObj.duration_sec) || (acts.length * fallbackPerAct);
    const secPerAct = acts.length > 0 ? Math.max(5, Math.round(durSec / acts.length)) : fallbackPerAct;
    const unitName = secPerAct <= 5 ? "镜" : "幕";
    const durSummary = `${durSec}s · ${acts.length} ${unitName}`;
    if (meta) {
      if (isVision) {
        const imgTag = resObj.image_count ? `${resObj.image_count} 图 → ` : "";
        const backendTag = _getVisionBackendTag(resObj.vision_backend);
        meta.textContent = isCached
          ? `⚡ ${backendTag} 看图缓存命中（${imgTag}${durSummary} · 0 秒 · 0 算力）· 体检分 ${lintScore}`
          : `👁️ ${backendTag} 看图构思完成（${imgTag}${durSummary} · ${resObj.elapsed_sec || 0}s）· 体检分 ${lintScore}`;
      } else {
        meta.textContent = isCached
          ? `⚡ 命中本地缓存（${durSummary} · 0 秒 · 0 算力）· 体检分 ${lintScore}`
          : `🧠 0-CCU CPU 推理完成（${durSummary} · ${resObj.elapsed_sec || 0}s）· 体检分 ${lintScore}`;
      }
    }
    const transitions = Array.isArray(resObj.story_transitions) ? resObj.story_transitions.filter(Boolean) : [];
    const lines = [
      degraded.length > 0 ? `⚠️ 提示：第 ${degraded.join("、")} ${unitName}为模型缺幕兜底补齐，采纳后建议微调细节。` : "",
      `【全局角色与画风锁定 · 总时长 ${durSec}s（共 ${acts.length} ${unitName}）】\n${resObj.scene_lock || ""}`,
      transitions.length > 0 ? `【图间剧情与转场分析】\n${transitions.map((t, i) => `${i + 1}. ${t}`).join("\n")}` : "",
      ...acts.map((a, idx) => {
        const tStart = idx * secPerAct;
        const tEnd = (idx + 1) * secPerAct;
        const envTxt = actEnvs[idx] ? `\n  [分幕环境] ${actEnvs[idx]}` : "";
        return `【第 ${idx + 1} ${unitName} · ${tStart}–${tEnd}s】${a}${envTxt}`;
      }),
      resObj.soundscape ? `【音效】${resObj.soundscape}` : "",
    ].filter(Boolean);
    body.textContent = lines.join("\n\n");
    card.hidden = false;
  }

  function _applyOptimizedToEditor() {
    if (!_lastOptimizedPayload) return;
    const lockEl = $("sceneLockInput");
    if (lockEl && _lastOptimizedPayload.scene_lock) {
      lockEl.value = _lastOptimizedPayload.scene_lock;
      lockEl.dispatchEvent(new Event("input", { bubbles: true }));
    }
    const acts = Array.isArray(_lastOptimizedPayload.acts) ? _lastOptimizedPayload.acts : [];
    const actEnvs = Array.isArray(_lastOptimizedPayload.act_envs) ? _lastOptimizedPayload.act_envs : [];
    const meta = {
      duration_sec: _lastOptimizedPayload.duration_sec,
      pacing_mode: _lastOptimizedPayload.pacing_mode,
      num_acts: _lastOptimizedPayload.num_acts || acts.length,
      beats_per_act: _lastOptimizedPayload.beats_per_act,
    };
    if (global.H3AppBridge && typeof global.H3AppBridge.applyActsAndSyncTimeline === "function") {
      global.H3AppBridge.applyActsAndSyncTimeline(acts, actEnvs, meta);
    } else {
      const grid = $("actsGrid");
      if (grid && acts.length > 0) {
        const tas = Array.from(grid.querySelectorAll(".act-raw-ta"));
        acts.forEach((txt, idx) => {
          if (tas[idx]) {
            tas[idx].value = txt;
            tas[idx].dispatchEvent(new Event("input", { bubbles: true }));
          }
        });
      }
    }
    const soundEl = $("soundscapeInput");
    if (soundEl && _lastOptimizedPayload.soundscape) {
      soundEl.value = _lastOptimizedPayload.soundscape;
    }
    refreshFlowUi();
    const statusEl = $("cpuOptimizeStatus");
    if (statusEl) {
      const durTag = meta.duration_sec ? `${meta.duration_sec}s · ` : "";
      const envNote = actEnvs.some(Boolean) ? "（已保留逐幕环境）" : "";
      statusEl.textContent = `✅ 已回填 ${durTag}${acts.length} 幕剧本到下方编辑区（时长、节奏与分幕已同步）${envNote}。`;
      statusEl.hidden = false;
    }
    const card = $("inlineOptimizeCard");
    if (card) card.hidden = true;
  }

  function _setActiveDirectorJob(jid) {
    const clean = String(jid || "").trim();
    global.__H3_INLINE_DIRECTOR_JOB_ID = clean;
    const stopBtn = $("btnStopInlineDirector");
    if (stopBtn) {
      stopBtn.hidden = !clean;
      stopBtn.disabled = false;
      stopBtn.textContent = "🛑 停止导演任务";
    }
  }

  function _maybeAttachExistingDirectorStop(errMsg) {
    const m = String(errMsg || "").match(/[（(](v?director_[0-9_a-zA-Z]+)[)）]/);
    if (m && m[1]) {
      _setActiveDirectorJob(m[1]);
    }
  }

  async function _stopInlineDirector() {
    const jid = String(global.__H3_INLINE_DIRECTOR_JOB_ID || "").trim();
    const stopBtn = $("btnStopInlineDirector");
    const statusEl = $("cpuOptimizeStatus");
    if (!jid) {
      _setActiveDirectorJob("");
      return;
    }
    if (stopBtn) {
      stopBtn.disabled = true;
      stopBtn.textContent = "正在停止...";
    }
    try {
      await apiJsonSafe(`/api/jobs/${encodeURIComponent(jid)}/cancel`, { method: "POST" });
      if (_pollTimer) {
        clearInterval(_pollTimer);
        _pollTimer = null;
      }
      _setActiveDirectorJob("");
      ["btnVisionSuggest", "btnCpuOptimizeScript", "btnQuickIdeaGo"].forEach((id) => {
        const b = $(id);
        if (b) b.disabled = false;
      });
      if (statusEl) {
        statusEl.textContent = `🛑 已停止导演任务（${jid}），现在可以重新发起构思。`;
        statusEl.hidden = false;
      }
    } catch (err) {
      if (stopBtn) {
        stopBtn.disabled = false;
        stopBtn.textContent = "🛑 停止导演任务";
      }
      if (statusEl) {
        statusEl.textContent = `⚠️ 停止导演任务失败：${err.message}`;
        statusEl.hidden = false;
      }
    }
  }

  async function _startVisionDirector(hintOverride) {
    const refFiles = getRefFiles();
    const statusEl = $("cpuOptimizeStatus");
    const card = $("inlineOptimizeCard");
    const btnVis = $("btnVisionSuggest");
    const btnOpt = $("btnCpuOptimizeScript");
    const btnGen = $("btnQuickIdeaGo");
    if (!refFiles || refFiles.length === 0) {
      if (statusEl) {
        statusEl.textContent = "⚠️ 请先在上方上传 1 张或多张参考图，再点击「👁️ 看图构思剧本」。";
        statusEl.hidden = false;
      }
      return;
    }
    const cfg = getMultiRefConfig();
    const hintEl = $("visionDirectorHint");
    const rawHint = hintEl ? String(hintEl.value || "").trim() : "";
    const fallbackHint = typeof hintOverride === "string" ? hintOverride.trim() : "";
    const hintTxt = rawHint || fallbackHint;
    const pmSel = $("pacingModeSelect");
    const vbSel = $("visionBackendSelect");
    const visionBackend = vbSel ? String(vbSel.value || "cpu_3b") : "cpu_3b";
    const bypassCache = Boolean($("directorBypassCacheCheck") && $("directorBypassCacheCheck").checked);

    const fd = new FormData();
    refFiles.slice(0, 24).forEach((f) => fd.append("ref_images", f, f.name || "ref.jpg"));
    fd.append("multi_ref_mode", cfg.mode || "chain");
    fd.append("duration_sec", String(getSelectedDurationSafe()));
    fd.append("pacing_mode", pmSel ? String(pmSel.value || "fast_cut") : "fast_cut");
    fd.append("compute_mode", getSelectedModeSafe());
    fd.append("user_hint", hintTxt);
    fd.append("vision_backend", visionBackend);
    fd.append("bypass_cache", bypassCache ? "true" : "false");

    if (btnVis) btnVis.disabled = true;
    if (btnOpt) btnOpt.disabled = true;
    if (btnGen) btnGen.disabled = true;
    if (card) card.hidden = true;
    if (statusEl) {
      const backendMeta = _getVisionBackendMeta(visionBackend);
      const backendTag = _getVisionBackendTag(visionBackend);
      statusEl.textContent = backendMeta.use_gpu
        ? `👁️ 正在分析 ${refFiles.length} 张参考图并调度 ${backendTag} 视觉导演（0 Pro CCU，用完即释放，同图命中缓存秒出）...`
        : `👁️ 正在分析 ${refFiles.length} 张参考图并调度 ${backendTag} 视觉导演（首次约 2-3 分钟，同图命中本地缓存秒出）...`;
      statusEl.hidden = false;
      try { statusEl.scrollIntoView({ behavior: "smooth", block: "nearest" }); } catch (_) {}
    }

    const _unlock = () => {
      if (btnVis) btnVis.disabled = false;
      if (btnOpt) btnOpt.disabled = false;
      if (btnGen) btnGen.disabled = false;
    };

    try {
      const data = await apiJsonSafe("/api/director/vision-suggest", {
        method: "POST",
        body: fd,
      });
      const job = data.job;
      if (!job) throw new Error("服务端未返回视觉导演任务");
      if (job.state === "completed" && job.director_result) {
        _renderInlineOptimizeResult(job.director_result);
        if (statusEl) statusEl.textContent = job.status_text || "⚡ 已完成看图构思（缓存命中）";
        _unlock();
        return;
      }
      const jid = job.job_id;
      _setActiveDirectorJob(jid);
      if (_pollTimer) clearInterval(_pollTimer);
      _pollTimer = setInterval(async () => {
        try {
          const st = await apiJsonSafe(`/api/jobs/${encodeURIComponent(jid)}`);
          const cur = st.job || st;
          if (statusEl && cur.status_text) {
            statusEl.textContent = `${cur.status_text} (${Math.round(cur.progress_pct || 0)}%)`;
          }
          if (cur.state === "completed" && cur.director_result) {
            clearInterval(_pollTimer);
            _pollTimer = null;
            _setActiveDirectorJob("");
            _renderInlineOptimizeResult(cur.director_result);
            _unlock();
          } else if (cur.state === "failed" || cur.state === "cancelled") {
            clearInterval(_pollTimer);
            _pollTimer = null;
            _setActiveDirectorJob("");
            if (statusEl) statusEl.textContent = `❌ 视觉导演未完成：${cur.error || cur.status_text || cur.state}`;
            _unlock();
          }
        } catch (pollErr) {
          clearInterval(_pollTimer);
          _pollTimer = null;
          _setActiveDirectorJob("");
          if (statusEl) statusEl.textContent = `⚠️ 视觉导演轮询异常：${pollErr.message}`;
          _unlock();
        }
      }, 3000);
    } catch (err) {
      if (statusEl) statusEl.textContent = `❌ 发起看图构思失败：${err.message}`;
      _maybeAttachExistingDirectorStop(err.message);
      _unlock();
    }
  }

  async function _startCpuDirector(modeOverride) {
    const btnVis = $("btnVisionSuggest");
    const btnOpt = $("btnCpuOptimizeScript");
    const btnGen = $("btnQuickIdeaGo");
    const statusEl = $("cpuOptimizeStatus");
    const card = $("inlineOptimizeCard");
    const sceneLock = $("sceneLockInput") ? String($("sceneLockInput").value || "").trim() : "";
    const acts = collectVisibleActs().filter(Boolean);
    const ideaInput = $("quickIdeaInput") ? String($("quickIdeaInput").value || "").trim() : "";
    const targetMode = modeOverride || (acts.length > 0 || sceneLock ? "optimize" : "generate");

    if (targetMode === "generate" && getRefFiles().length > 0) {
      return _startVisionDirector(ideaInput);
    }

    if (targetMode === "generate" && !ideaInput) {
      if (statusEl) {
        statusEl.textContent = "⚠️ 请先输入一句话创意想法，或点「🧠 优化当前草稿」直接优化下方剧本。";
        statusEl.hidden = false;
      }
      return;
    }
    if (targetMode === "optimize" && !sceneLock && acts.length === 0 && !ideaInput) {
      if (statusEl) {
        statusEl.textContent = "⚠️ 请先在下方填写主角锁定/分幕草稿，或在上方输入一句话创意。";
        statusEl.hidden = false;
      }
      return;
    }

    const lintEl = $("promptLintWarn");
    const lintTxt =
      lintEl && !lintEl.hidden && lintEl.classList.contains("warn")
        ? lintEl.textContent.trim()
        : "";
    const bypassCache = Boolean($("directorBypassCacheCheck") && $("directorBypassCacheCheck").checked);
    const pmSel = $("pacingModeSelect");
    const modelSel = $("directorModelSelect");
    const sbCheck = $("useStoryboardCheck");

    if (btnVis) btnVis.disabled = true;
    if (btnOpt) btnOpt.disabled = true;
    if (btnGen) btnGen.disabled = true;
    if (card) card.hidden = true;
    if (statusEl) {
      statusEl.textContent = "⏳ 正在检查本地缓存 / 调度 0-CCU Free CPU（绝不消耗 GPU/Pro CCU）...";
      statusEl.hidden = false;
    }
    const _unlockCpu = () => {
      if (btnVis) btnVis.disabled = false;
      if (btnOpt) btnOpt.disabled = false;
      if (btnGen) btnGen.disabled = false;
    };
    try {
      const data = await apiJsonSafe("/api/director/suggest", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          idea: ideaInput || "优化当前剧本的动作连贯性、运镜表达与防冻结质量",
          duration_sec: getSelectedDurationSafe(),
          pacing_mode: pmSel ? String(pmSel.value || "fast_cut") : "fast_cut",
          model_key: modelSel ? String(modelSel.value || "qwen3_4b_abliterated") : "qwen3_4b_abliterated",
          existing_scene_lock: targetMode === "optimize" ? sceneLock : "",
          existing_acts: targetMode === "optimize" ? acts : [],
          lint_issues: targetMode === "optimize" && lintTxt ? [lintTxt] : [],
          compute_mode: getSelectedModeSafe(),
          use_storyboard: Boolean(sbCheck && sbCheck.checked),
          director_mode: targetMode,
          bypass_cache: bypassCache,
        }),
      });
      const job = data.job;
      if (!job) throw new Error("服务端未返回任务对象");
      if (job.state === "completed" && job.director_result) {
        _renderInlineOptimizeResult(job.director_result);
        if (statusEl) statusEl.textContent = job.status_text || "⚡ 已完成剧本生成/优化";
        _unlockCpu();
        return;
      }
      const jid = job.job_id;
      _setActiveDirectorJob(jid);
      if (_pollTimer) clearInterval(_pollTimer);
      _pollTimer = setInterval(async () => {
        try {
          const st = await apiJsonSafe(`/api/jobs/${encodeURIComponent(jid)}`);
          const cur = st.job || st;
          if (statusEl && cur.status_text) {
            statusEl.textContent = `${cur.status_text} (${Math.round(cur.progress_pct || 0)}%)`;
          }
          if (cur.state === "completed" && cur.director_result) {
            clearInterval(_pollTimer);
            _pollTimer = null;
            _setActiveDirectorJob("");
            _renderInlineOptimizeResult(cur.director_result);
            _unlockCpu();
          } else if (cur.state === "failed" || cur.state === "cancelled") {
            clearInterval(_pollTimer);
            _pollTimer = null;
            _setActiveDirectorJob("");
            if (statusEl) statusEl.textContent = `❌ CPU AI 未完成：${cur.error || cur.status_text || cur.state}`;
            _unlockCpu();
          }
        } catch (pollErr) {
          clearInterval(_pollTimer);
          _pollTimer = null;
          _setActiveDirectorJob("");
          if (statusEl) statusEl.textContent = `⚠️ 轮询异常：${pollErr.message}`;
          _unlockCpu();
        }
      }, 3000);
    } catch (err) {
      if (statusEl) statusEl.textContent = `❌ 发起 CPU AI 失败：${err.message}`;
      _maybeAttachExistingDirectorStop(err.message);
      _unlockCpu();
    }
  }

  async function _applyLanTopbarGuards() {
    try {
      const h = await apiJsonSafe("/api/health");
      if (h && h.os_name && h.os_name !== "nt") {
        const openBtn = $("btnOpenOutputs");
        if (openBtn) openBtn.hidden = true;
      }
      if (h && h.is_local_client === false) {
        const shutBtn = $("btnShutdown");
        if (shutBtn) shutBtn.hidden = true;
      }
    } catch (_) {
      // Ignore health guard fetch failure
    }
  }

  function _updateSimpleConfigSummary() {
    const el = $("simpleConfigSummary");
    if (!el) return;
    const modeKey = getSelectedModeSafe();
    const modeTxt = modeKey === "pro" ? "Pro 稳出" : modeKey === "hybrid" ? "Free→Pro 混合" : "Free 零成本";
    const acctChecks = document.querySelectorAll('#accountList input[type="checkbox"]:checked');
    const acctTxt = acctChecks.length > 0 ? ` (${acctChecks.length}号)` : "";
    const dur = getSelectedDurationSafe();
    const presetSel = $("presetSelect");
    const presetMap = {
      speed: "极速验证",
      balanced: "均衡画质",
      director_cut: "导演正反打",
      quality_480p: "精细480p",
      quality: "720p电影级",
    };
    const presetTxt = presetSel && presetSel.value ? (presetMap[presetSel.value] || presetSel.value) : "均衡画质";
    const driveOn = Boolean($("driveCacheCheck") && $("driveCacheCheck").checked);
    el.textContent = `${modeTxt}${acctTxt} · ${dur}s · ${presetTxt} · 网盘缓存${driveOn ? "开" : "关"}`;
    document.querySelectorAll("#quickDurationBar .quick-dur-btn").forEach((btn) => {
      btn.classList.toggle("active", String(btn.getAttribute("data-quick-dur")) === String(dur));
    });
  }

  function _initInfoPopovers() {
    const pop = $("h3InfoPopover");
    const popTitle = $("h3InfoPopTitle");
    const popList = $("h3InfoPopList");
    if (!pop || !popTitle || !popList) return;
    let activeBtn = null;
    let pinned = false;

    const hidePop = () => {
      pop.hidden = true;
      if (activeBtn) activeBtn.classList.remove("active");
      activeBtn = null;
      pinned = false;
    };

    const showPop = (btn, isPinned) => {
      const title = btn.getAttribute("data-info-title") || "说明";
      const body = btn.getAttribute("data-info-body") || "";
      popTitle.textContent = title;
      popList.replaceChildren();
      body.split("|").map((s) => s.trim()).filter(Boolean).forEach((line) => {
        const li = document.createElement("li");
        li.textContent = line;
        popList.appendChild(li);
      });
      if (activeBtn && activeBtn !== btn) activeBtn.classList.remove("active");
      activeBtn = btn;
      activeBtn.classList.add("active");
      pinned = Boolean(isPinned);
      pop.hidden = false;

      const rect = btn.getBoundingClientRect();
      const pw = pop.offsetWidth || 280;
      const ph = pop.offsetHeight || 110;
      let left = rect.left + rect.width / 2 - pw / 2;
      left = Math.max(12, Math.min(left, window.innerWidth - pw - 12));
      let top = rect.bottom + 8;
      if (top + ph > window.innerHeight - 12) {
        top = Math.max(12, rect.top - ph - 8);
      }
      pop.style.left = `${Math.round(left)}px`;
      pop.style.top = `${Math.round(top)}px`;
    };

    document.querySelectorAll(".info-i-btn").forEach((btn) => {
      btn.addEventListener("click", (ev) => {
        ev.preventDefault();
        ev.stopPropagation();
        if (activeBtn === btn && pinned && !pop.hidden) {
          hidePop();
        } else {
          showPop(btn, true);
        }
      });
      btn.addEventListener("mouseenter", () => {
        if (!pinned) showPop(btn, false);
      });
      btn.addEventListener("mouseleave", () => {
        if (!pinned) hidePop();
      });
    });

    document.addEventListener("click", (ev) => {
      if (!pop.hidden && !pop.contains(ev.target) && (!activeBtn || !activeBtn.contains(ev.target))) {
        hidePop();
      }
    });
    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape" && !pop.hidden) hidePop();
    });
  }

  async function _handleCleanupJobs() {
    const btn = $("btnCleanupJobs");
    if (!global.confirm("将清理已失败/已取消及历史 AI 导演辅助记录（绝不删除已完成视频与暂停断点任务），确认继续？")) {
      return;
    }
    if (btn) btn.disabled = true;
    try {
      const res = await apiJsonSafe("/api/jobs/cleanup", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ scope: "failed_and_aux" }),
      });
      if (global.H3AppBridge && typeof global.H3AppBridge.reloadJobs === "function") {
        await global.H3AppBridge.reloadJobs();
      }
      const msg = `🧹 已清理 ${res.deleted || 0} 条失败/辅助历史记录，当前保留 ${res.remaining || 0} 条任务。`;
      if (typeof global.showH3Toast === "function") {
        global.showH3Toast(msg, "ok");
      } else {
        const stEl = $("cpuOptimizeStatus");
        if (stEl) {
          stEl.textContent = msg;
          stEl.hidden = false;
        }
      }
    } catch (err) {
      const errMsg = `❌ 清理失败：${err.message}`;
      if (typeof global.showH3Toast === "function") {
        global.showH3Toast(errMsg, "error");
      } else {
        const stEl = $("cpuOptimizeStatus");
        if (stEl) {
          stEl.textContent = errMsg;
          stEl.hidden = false;
        }
      }
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  function _setMobileView(view) {
    const showTasks = view === "tasks";
    document.body.classList.toggle("mob-view-tasks", showTasks);
    const tCreate = $("mobTabCreate");
    const tTasks = $("mobTabTasks");
    if (tCreate) {
      tCreate.classList.toggle("active", !showTasks);
      tCreate.setAttribute("aria-selected", !showTasks ? "true" : "false");
    }
    if (tTasks) {
      tTasks.classList.toggle("active", showTasks);
      tTasks.setAttribute("aria-selected", showTasks ? "true" : "false");
    }
  }

  function _syncProTelemetryPill() {
    const pill = $("proTelemetryPill");
    if (!pill) return;
    const netTxt = ($("readyNetText") && $("readyNetText").textContent) || "";
    const cacheTxt = ($("readyCacheText") && $("readyCacheText").textContent) || "";
    const msMatch = netTxt.match(/(\d+\s*ms)/i);
    const gbMatch = cacheTxt.match(/([\d.]+\s*(?:GB|TB))/i);
    const parts = [];
    if (msMatch) parts.push(`通道 ${msMatch[1]}`);
    if (gbMatch) parts.push(`缓存 ${gbMatch[1]}`);
    if (parts.length > 0) {
      pill.textContent = parts.join(" · ");
      pill.className = "pill ok pro-only-control";
      pill.hidden = false;
    }
  }

  function _syncMobTasksBadge() {
    const src = $("histCountVideo");
    const dst = $("mobTasksBadge");
    if (src && dst) dst.textContent = src.textContent || "0";
  }

  function init() {
    const mobCreate = $("mobTabCreate");
    const mobTasks = $("mobTabTasks");
    if (mobCreate) mobCreate.addEventListener("click", () => _setMobileView("create"));
    if (mobTasks) mobTasks.addEventListener("click", () => _setMobileView("tasks"));
    const cntV = $("histCountVideo");
    if (cntV && typeof MutationObserver !== "undefined") {
      new MutationObserver(_syncMobTasksBadge).observe(cntV, { childList: true, characterData: true, subtree: true });
    }
    _syncMobTasksBadge();
    ["readyNetText", "readyCacheText"].forEach((id) => {
      const node = $(id);
      if (node && typeof MutationObserver !== "undefined") {
        new MutationObserver(_syncProTelemetryPill).observe(node, { childList: true, characterData: true, subtree: true });
      }
    });
    _syncProTelemetryPill();
    const toggleCfgBtn = $("btnToggleSimpleConfig");
    if (toggleCfgBtn) {
      toggleCfgBtn.addEventListener("click", () => {
        const opened = document.body.classList.toggle("simple-config-open");
        toggleCfgBtn.setAttribute("aria-expanded", opened ? "true" : "false");
        toggleCfgBtn.textContent = opened ? "收起配置" : "配置";
      });
    }
    _initInfoPopovers();
    document.querySelectorAll("#quickDurationBar .quick-dur-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const v = String(btn.getAttribute("data-quick-dur") || "15");
        const radio = document.querySelector(`input[name="duration_sec"][value="${v}"]`);
        if (radio) {
          radio.checked = true;
          radio.dispatchEvent(new Event("change", { bubbles: true }));
        }
        refreshFlowUi();
      });
    });
    const tabV = $("histTabVideo");
    const tabA = $("histTabAux");
    if (tabV) {
      tabV.addEventListener("click", () => {
        if (global.H3AppBridge && typeof global.H3AppBridge.setHistoryFilter === "function") {
          global.H3AppBridge.setHistoryFilter("video");
        }
      });
    }
    if (tabA) {
      tabA.addEventListener("click", () => {
        if (global.H3AppBridge && typeof global.H3AppBridge.setHistoryFilter === "function") {
          global.H3AppBridge.setHistoryFilter("aux");
        }
      });
    }
    const btnClean = $("btnCleanupJobs");
    if (btnClean) btnClean.addEventListener("click", _handleCleanupJobs);

    document.querySelectorAll('input[name="compute_mode"], input[name="duration_sec"], #presetSelect, #driveCacheCheck, #goalModeCheck, #goalAutoAnchorCheck, #simpleAutoFinishCheck').forEach((inp) => {
      inp.addEventListener("change", refreshFlowUi);
    });
    const acctList = $("accountList");
    if (acctList) {
      acctList.addEventListener("change", _updateSimpleConfigSummary);
      setTimeout(_updateSimpleConfigSummary, 1500);
    }

    const toggleBtn = $("btnToggleAiDrawer");
    const drawer = $("aiDirectorDrawer");
    const syncDrawerBtn = () => {
      if (!toggleBtn || !drawer) return;
      toggleBtn.setAttribute("aria-expanded", drawer.hidden ? "false" : "true");
      toggleBtn.textContent = drawer.hidden ? "🧠 展开 AI 帮写" : "🧠 收起 AI 帮写";
    };
    if (toggleBtn && drawer) {
      syncDrawerBtn();
      toggleBtn.addEventListener("click", () => {
        drawer.hidden = !drawer.hidden;
        syncDrawerBtn();
      });
    }
    const simpleWp = $("simpleWaitPolicySelect");
    const mainWp = $("waitPolicySelect");
    if (simpleWp && mainWp) {
      simpleWp.value = mainWp.value || "balanced_15m";
      simpleWp.addEventListener("change", () => {
        mainWp.value = simpleWp.value;
        mainWp.dispatchEvent(new Event("change", { bubbles: true }));
      });
      mainWp.addEventListener("change", () => {
        if (simpleWp.value !== mainWp.value) simpleWp.value = mainWp.value;
      });
    }
    const btnOpt = $("btnCpuOptimizeScript");
    if (btnOpt) btnOpt.addEventListener("click", () => _startCpuDirector("optimize"));
    const btnVis = $("btnVisionSuggest");
    if (btnVis) btnVis.addEventListener("click", () => _startVisionDirector());
    const btnStopDir = $("btnStopInlineDirector");
    if (btnStopDir) btnStopDir.addEventListener("click", _stopInlineDirector);
    const vbSel = $("visionBackendSelect");
    if (vbSel) {
      vbSel.addEventListener("change", () => {
        _saveVisionBackendChoice(vbSel.value);
      });
    }
    const btnSaveVisionCustom = $("btnSaveVisionCustom");
    if (btnSaveVisionCustom) {
      btnSaveVisionCustom.addEventListener("click", () => _submitVisionCustomConfig(false));
    }
    const btnClearVisionCustom = $("btnClearVisionCustom");
    if (btnClearVisionCustom) {
      btnClearVisionCustom.addEventListener("click", () => _submitVisionCustomConfig(true));
    }
    document.querySelectorAll("[data-vision-tpl]").forEach((btn) => {
      btn.addEventListener("click", () => {
        _applyVisionCustomTemplate(String(btn.getAttribute("data-vision-tpl") || ""));
      });
    });
    _loadVisionDirectorConfig();
    const btnGen = $("btnQuickIdeaGo");
    if (btnGen) {
      btnGen.addEventListener("click", (ev) => {
        ev.stopImmediatePropagation();
        _startCpuDirector("generate");
      }, true);
    }
    const btnApply = $("btnApplyInlineOptimize");
    if (btnApply) btnApply.addEventListener("click", _applyOptimizedToEditor);
    const btnDismiss = $("btnDismissInlineOptimize");
    if (btnDismiss) {
      btnDismiss.addEventListener("click", () => {
        const card = $("inlineOptimizeCard");
        if (card) card.hidden = true;
      });
    }
    const refInp = $("refImageInput");
    if (refInp) {
      refInp.addEventListener("change", () => {
        const picked = refInp.files ? Array.from(refInp.files) : [];
        if (picked.length > 0) {
          if (_selectedRefFiles.length >= 1) {
            _selectedRefFiles = _selectedRefFiles.concat(picked).slice(0, 24);
          } else {
            _selectedRefFiles = picked.slice(0, 24);
          }
        }
        refreshFlowUi();
      });
    }
    const bgmInp = $("bgmAudioInput");
    if (bgmInp) bgmInp.addEventListener("change", refreshFlowUi);
    ["multiRefModeSelect", "multiRefAspectSelect"].forEach((id) => {
      const el = $(id);
      if (el) el.addEventListener("change", refreshFlowUi);
    });
    const clearRefAll = () => {
      _selectedRefFiles = [];
      if ($("refImageInput")) $("refImageInput").value = "";
      refreshFlowUi();
    };
    if ($("btnClearRef")) $("btnClearRef").addEventListener("click", clearRefAll);
    if ($("btnClearAllRefs")) $("btnClearAllRefs").addEventListener("click", clearRefAll);
    refreshFlowUi();
    _applyLanTopbarGuards();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }

  function openAiDrawer(ideaText) {
    const drawer = $("aiDirectorDrawer");
    const toggleBtn = $("btnToggleAiDrawer");
    if (drawer) {
      drawer.hidden = false;
      if (toggleBtn) {
        toggleBtn.setAttribute("aria-expanded", "true");
        toggleBtn.textContent = "🧠 收起 AI 帮写";
      }
      try { drawer.scrollIntoView({ behavior: "smooth", block: "nearest" }); } catch (_) {}
    }
    if (ideaText && $("quickIdeaInput")) {
      $("quickIdeaInput").value = String(ideaText);
    }
  }

  global.H3WorkbenchUx = {
    collectActEnvs,
    clearActEnvs,
    getRefFiles,
    getMultiRefConfig,
    refreshFlowUi,
    openAiDrawer,
    startCpuDirector: _startCpuDirector,
  };
})(window);
