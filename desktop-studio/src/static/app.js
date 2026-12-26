"use strict";

const state = {
  presets: {},
  durations: { "5": { acts: 1 }, "15": { acts: 1 }, "30": { acts: 2 }, "60": { acts: 4 } },
  pacingModes: {
    narrative: {
      key: "narrative",
      label: "电影叙事（15s/幕 · PW 4拍递进）",
      desc: "60s=4幕×15s(16拍) / 30s=2幕×15s(8拍)，长镜头连贯叙事",
      plans: {
        "5": { acts: 1, frames_per_act: 124, beats_per_act: 1 },
        "15": { acts: 1, frames_per_act: 360, beats_per_act: 4 },
        "30": { acts: 2, frames_per_act: 360, beats_per_act: 4 },
        "60": { acts: 4, frames_per_act: 360, beats_per_act: 4 },
      },
    },
    film_6: {
      key: "film_6",
      label: "高密电影分镜（10s/镜 · PW 2拍）",
      desc: "60s=6镜×10s(12拍) / 30s=3镜×10s(6拍)，信息密度更高",
      plans: {
        "5": { acts: 1, frames_per_act: 124, beats_per_act: 1 },
        "15": { acts: 1, frames_per_act: 360, beats_per_act: 4 },
        "30": { acts: 3, frames_per_act: 240, beats_per_act: 2 },
        "60": { acts: 6, frames_per_act: 240, beats_per_act: 2 },
      },
    },
    fast_cut: {
      key: "fast_cut",
      label: "MV 快切（5s/镜 · FG 独立动作）",
      desc: "60s=12镜×5s / 30s=6镜×5s，每5秒独立单窗零动作重复",
      plans: {
        "5": { acts: 1, frames_per_act: 124, beats_per_act: 1 },
        "15": { acts: 1, frames_per_act: 360, beats_per_act: 4 },
        "30": { acts: 6, frames_per_act: 124, beats_per_act: 1 },
        "60": { acts: 12, frames_per_act: 124, beats_per_act: 1 },
      },
    },
  },
  templates: {},
  accounts: [],
  mode: "free",
  refreshingAccounts: false,
  selectedAccounts: new Set(),
  pendingSkipAudition: false,
  activeJobId: null,
  activeJob: null,
  jobs: [],
  loginFlowId: "",
  pollTimer: null,
  drivePrefs: null,
  driveAccountDirty: false,
  logPlainMode: true,
  logAutoScrollPaused: false,
  renderedLogJobId: "",
  renderedLogMode: true,
  renderedLogCount: 0,
  renderedLastRawLine: "",
  hasSyncedInitialJob: false,
  specSyncedJobId: "",
  pendingResumeJobId: "",
  reuseWarmJobId: "",
  remixStagingId: "",
  remixExtractedFrames: [],
  directorModels: {},
  directorJobId: "",
  directorAppliedJobId: "",
  directorScriptDirty: false,
  pendingDirectorResult: null,
  activeTab: "script",
  activeTemplateKey: "",
  directorAspect: "auto",
  driveSettingsOpen: false,
  actRawMode: new Set(),
  specFormEdited: false,
  prevWaitPolicyBeforeGoal: "balanced_15m",
};

const HALLUCINATION_WORDS = ["骑马", "horse", "riding", "reins", "gallop", "马匹"];
const GPU_SPEED_MULT = { T4: 1.0, L4: 0.48, G4: 0.42, A100: 0.25, H100: 0.16 };
const HIGH_MEM_ONLY_PRO_GPUS = new Set(["L4", "G4", "H100"]);
const GPU_CCU_RATE_PER_HR = {
  T4: [1.2, 1.8],
  L4: [2.0, 4.8],
  G4: [4.5, 10.0],
  A100_40G: [5.5, 8.5],
  A100_80G: [10.0, 14.5],
  H100: [10.0, 18.0],
};

function resolveProCcuRate(gpu, highMem) {
  const g = String(gpu || "").trim().toUpperCase();
  if (g === "A100") {
    return highMem
      ? { label: "A100 80GB", rates: GPU_CCU_RATE_PER_HR.A100_80G }
      : { label: "A100 40GB", rates: GPU_CCU_RATE_PER_HR.A100_40G };
  }
  const rates = GPU_CCU_RATE_PER_HR[g] || null;
  return { label: g || "Pro GPU", rates };
}

function syncProHighMemHint() {
  const chk = $("highMemCheck");
  const gpuSel = $("gpuSelect");
  if (!chk || !gpuSel) return;
  const label = chk.closest("label");
  if (!label) return;
  const gpu = String(gpuSel.value || "").trim().toUpperCase();
  if (state.mode === "pro" && HIGH_MEM_ONLY_PRO_GPUS.has(gpu)) {
    label.title = `${gpu} 自带高内存，启动时自动省略多余 High-RAM 参数（避免 Colab 开卡失败）`;
  } else if (state.mode === "pro" && gpu === "A100") {
    label.title = "A100 勾选高内存通常分配 80GB High-RAM（消耗速率高于 40GB）";
  } else {
    label.title = "启用 High-RAM 高系统内存，Pro GPU 加速模型常驻";
  }
}
const A100_CLASS_REL_MULT = { A100: 1.0, G4: 1.35, H100: 0.68 };

const GPU_PRESET_MATRIX = {
  free_t4: [
    {
      key: "speed",
      title: "极速验证",
      badge: "480p · 4步",
      meta: "832×480 · 4步 · 单模型锁定 · ~5–6m/5s",
      label: "极速验证（480p · 4步 · Euler · CFG 1）",
      defaultSelected: false,
    },
    {
      key: "balanced",
      title: "均衡稳拍",
      badge: "推荐 · 480p 6步",
      meta: "832×480 · 6步 · 单模型锁定 · ~8–10m/5s",
      label: "均衡稳拍（480p · 6步 · Euler · CFG 1）",
      defaultSelected: true,
    },
    {
      key: "quality_480p",
      title: "高清快出",
      badge: "480p→960p · 8步",
      meta: "832×480 + 2×超分 · 8步 · 单模型锁定 · ~11–14m/5s",
      label: "高清快出（480p 8步 + 2×超分至960p）",
      defaultSelected: false,
    },
  ],
  l4: [
    {
      key: "speed",
      title: "L4 极速草稿",
      badge: "480p · 4步",
      meta: "832×480 · 14B HyperFlow · 4步 · ~2–3m/5s",
      label: "L4 极速草稿（480p · 4步 · Euler）",
      defaultSelected: false,
    },
    {
      key: "quality_480p",
      title: "L4 高清快出",
      badge: "推荐 · 原生 X2 VAE",
      meta: "832×480 原生 X2 VAE→960p · 8步 · ~4–5m/5s",
      label: "L4 高清快出（480p 8步 + 原生 X2 VAE 至 960p）",
      defaultSelected: true,
    },
    {
      key: "quality",
      title: "L4 原生 720p",
      badge: "720p · 6+3步",
      meta: "1280×720 · 14B · 6+3步 · ~7–9m/5s",
      label: "L4 原生 720p（1280×720 · 6+3步 · CFG 1）",
      defaultSelected: false,
    },
  ],
  a100_40g: [
    {
      key: "balanced",
      title: "A100 40G 均衡稳拍",
      badge: "Profile 3 · 480p",
      meta: "832×480 · 8步 · Profile 3 · ~2–3m/5s",
      label: "A100 40G 均衡稳拍（480p · 8步 · Profile 3）",
      defaultSelected: false,
    },
    {
      key: "quality_480p",
      title: "A100 40G 高清 X2",
      badge: "480p→960p · 原生 X2 VAE",
      meta: "832×480 原生 X2 VAE · 8步 · ~3–4m/5s",
      label: "A100 40G 高清（480p 8步 + 原生 X2 VAE）",
      defaultSelected: false,
    },
    {
      key: "quality",
      title: "A100 40G 原生 720p",
      badge: "推荐 · 8+3 两阶段",
      meta: "1280×720 · 8+3 两阶段 · ~5–6m/5s",
      label: "A100 40G 原生 720p（1280×720 · 8+3 两阶段）",
      defaultSelected: true,
    },
  ],
  a100_80g: [
    {
      key: "speed",
      title: "80G 极速预览",
      badge: "Profile 1 · 4步",
      meta: "832×480 · 4步 · Profile 1 全常驻 · ~1m/5s",
      label: "80G 极速预览（480p · 4步 · Profile 1）",
      defaultSelected: false,
    },
    {
      key: "quality_480p",
      title: "80G 高清 X2",
      badge: "480p→960p · 原生 X2 VAE",
      meta: "832×480 原生 X2 VAE · 8步 · Profile 1 · ~2m/5s",
      label: "80G 高清（480p 8步 + 原生 X2 VAE · Profile 1）",
      defaultSelected: false,
    },
    {
      key: "quality",
      title: "80G 原生 720p 无损",
      badge: "推荐 · 18步零LoRA",
      meta: "1280×720 · 18步 · res_multistep · 零LoRA · Profile 1 · ~3–4m/5s",
      label: "80G 原生 720p 无损（res_multistep · 18步 · 零LoRA）",
      defaultSelected: true,
    },
  ],
};

function _normalizeServerPresetMatrix(rawMatrix) {
  if (!rawMatrix || typeof rawMatrix !== "object") return null;
  const keyMap = {
    free_t4: "free_t4",
    pro_l4: "l4",
    l4: "l4",
    pro_a100_40g: "a100_40g",
    a100_40g: "a100_40g",
    pro_a100_80g: "a100_80g",
    a100_80g: "a100_80g",
  };
  const fallbackMap = GPU_PRESET_MATRIX;
  const out = {};
  for (const [srvKey, bucket] of Object.entries(rawMatrix)) {
    const normKey = keyMap[srvKey];
    if (!normKey || !bucket || !Array.isArray(bucket.tiers) || bucket.tiers.length === 0) continue;
    const fbList = fallbackMap[normKey] || [];
    out[normKey] = bucket.tiers.map((t) => {
      const pk = String(t.preset_key || t.key || "balanced");
      const fb = fbList.find((x) => x.key === pk) || {};
      const dims = t.resolution || (t.width && t.height ? `${t.width}×${t.height}` : "");
      const stepsTxt = t.steps
        ? (t.guidance_phases >= 2 && t.steps2 ? `${t.steps}+${t.steps2}步` : `${t.steps}步`)
        : "";
      const badgeParts = [];
      if (t.recommended) badgeParts.push("推荐");
      if (t.upscale_mode === "native_x2_vae") badgeParts.push("原生 X2 VAE");
      else if (t.upscale_mode === "post_2x") badgeParts.push("480p→960p");
      else if (dims && pk === "quality") badgeParts.push("720p");
      if (stepsTxt) badgeParts.push(stepsTxt);
      const rawLabel = String(t.label || fb.label || pk);
      const metaParts = [];
      if (t.strategy_summary) metaParts.push(String(t.strategy_summary));
      else if (t.description) metaParts.push(String(t.description));
      else {
        if (dims) metaParts.push(dims);
        if (stepsTxt) metaParts.push(stepsTxt);
        if (t.profile != null) metaParts.push(`Profile ${t.profile}`);
      }
      if (t.est_min_per_5s) metaParts.push(`~${t.est_min_per_5s}m/5s`);
      return {
        key: pk,
        title: fb.title || rawLabel.split(/[（(]/)[0].trim() || pk,
        badge: badgeParts.join(" · ") || fb.badge || "",
        meta: metaParts.join(" · ") || fb.meta || rawLabel,
        label: rawLabel,
        defaultSelected: Boolean(t.recommended),
        upscaleMode: t.upscale_mode || "",
        estMinPer5s: t.est_min_per_5s || null,
      };
    });
  }
  return Object.keys(out).length > 0 ? out : null;
}

function getEffectiveGpuPresetMatrix() {
  return state.gpuPresetMatrix || GPU_PRESET_MATRIX;
}

function getActiveGpuTierKey() {
  const keyMap = {
    free_t4: "free_t4",
    pro_l4: "l4",
    pro_a100_40g: "a100_40g",
    pro_a100_80g: "a100_80g",
  };
  const routing = state.gpuTierRouting;
  if (routing && typeof routing === "object") {
    if (state.mode !== "pro") {
      const rKey = routing[state.mode] || routing.free || "free_t4";
      return keyMap[rKey] || "free_t4";
    }
    const gpu = String(($("gpuSelect") && $("gpuSelect").value) || "L4").toUpperCase();
    const highMem = Boolean($("highMemCheck") && $("highMemCheck").checked);
    const lookup = highMem && routing[`${gpu}:high_mem`] ? `${gpu}:high_mem` : gpu;
    if (routing[lookup] && keyMap[routing[lookup]]) {
      return keyMap[routing[lookup]];
    }
  }
  if (state.mode !== "pro") return "free_t4";
  const gpu = String(($("gpuSelect") && $("gpuSelect").value) || "L4").toUpperCase();
  const highMem = Boolean($("highMemCheck") && $("highMemCheck").checked);
  if (gpu === "T4") return "free_t4";
  if (gpu === "L4") return "l4";
  if (gpu === "H100" || gpu === "G4" || (gpu === "A100" && highMem)) return "a100_80g";
  return "a100_40g";
}

function isA100ClassSelection() {
  if (state.mode !== "pro") return false;
  const gpu = ($("gpuSelect") && $("gpuSelect").value) || "L4";
  return gpu === "A100" || gpu === "H100" || gpu === "G4";
}

function isL4Selection() {
  if (state.mode !== "pro") return false;
  const gpu = ($("gpuSelect") && $("gpuSelect").value) || "L4";
  return gpu === "L4";
}

function renderPresetTierCards() {
  const host = $("presetTierCards");
  const sel = $("presetSelect");
  if (!host || !sel) return;
  const matrix = getEffectiveGpuPresetMatrix();
  const tierKey = getActiveGpuTierKey();
  const tiers = matrix[tierKey] || matrix.free_t4 || GPU_PRESET_MATRIX.free_t4;
  const currentVal = sel.value || (tiers.find((t) => t.defaultSelected) || tiers[0]).key;
  host.replaceChildren();
  for (const item of tiers) {
    const btn = document.createElement("button");
    btn.type = "button";
    const isActive = item.key === currentVal;
    btn.className = isActive ? "preset-tier-card active" : "preset-tier-card";
    btn.setAttribute("role", "radio");
    btn.setAttribute("aria-checked", isActive ? "true" : "false");
    btn.setAttribute("data-preset-key", item.key);
    btn.setAttribute("data-gpu-tier", tierKey);

    const head = document.createElement("div");
    head.className = "preset-tier-head";
    const titleSpan = document.createElement("span");
    titleSpan.textContent = item.title;
    const badgeSpan = document.createElement("span");
    badgeSpan.className = "preset-tier-badge";
    badgeSpan.textContent = item.badge;
    head.appendChild(titleSpan);
    head.appendChild(badgeSpan);

    const meta = document.createElement("div");
    meta.className = "preset-tier-meta";
    meta.textContent = item.meta;

    btn.appendChild(head);
    btn.appendChild(meta);
    btn.addEventListener("click", () => {
      if (sel.value !== item.key) {
        sel.value = item.key;
        sel.dispatchEvent(new Event("change", { bubbles: true }));
      } else {
        renderPresetTierCards();
      }
    });
    host.appendChild(btn);
  }
}

function syncPresetOptionLabels() {
  const sel = $("presetSelect");
  if (!sel) return;
  const matrix = getEffectiveGpuPresetMatrix();
  const tierKey = getActiveGpuTierKey();
  const tiers = matrix[tierKey] || matrix.free_t4 || GPU_PRESET_MATRIX.free_t4;
  const prevVal = sel.value || "";
  sel.replaceChildren();
  for (const item of tiers) {
    const opt = document.createElement("option");
    opt.value = item.key;
    opt.textContent = item.label;
    sel.appendChild(opt);
  }
  const hasPrev = tiers.some((t) => t.key === prevVal);
  const defItem = tiers.find((t) => t.defaultSelected) || tiers[0];
  sel.value = hasPrev ? prevVal : defItem.key;
  renderPresetTierCards();
}

function $(id) {
  return document.getElementById(id);
}

async function apiJson(url, options = {}) {
  const { timeoutMs = 120000, signal: userSignal, ...fetchOpts } = options || {};
  const controller = !userSignal && typeof AbortController !== "undefined" ? new AbortController() : null;
  const timer = controller && timeoutMs > 0 ? setTimeout(() => controller.abort(), timeoutMs) : null;
  let res;
  try {
    res = await fetch(url, {
      cache: "no-store",
      ...fetchOpts,
      signal: userSignal || (controller ? controller.signal : undefined),
    });
  } finally {
    if (timer) clearTimeout(timer);
  }
  let data = null;
  try {
    data = await res.json();
  } catch {
    data = null;
  }
  if (!res.ok) {
    const msg = (data && (data.detail || data.error)) || `请求失败 (${res.status})`;
    const err = new Error(msg);
    err.status = res.status;
    err.data = data;
    throw err;
  }
  return data;
}

function showH3Toast(msg, kind = "info", durationMs = 4200) {
  const host = $("h3ToastHost");
  if (!host || !msg) return;
  const el = document.createElement("div");
  el.className = `h3-toast is-${kind}`;
  el.setAttribute("role", kind === "error" ? "alert" : "status");
  el.textContent = String(msg);
  host.appendChild(el);
  requestAnimationFrame(() => el.classList.add("is-show"));
  window.setTimeout(() => {
    el.classList.remove("is-show");
    window.setTimeout(() => el.remove(), 220);
  }, durationMs);
}
window.showH3Toast = showH3Toast;

function getSelectedRefFilesSSOT() {
  if (window.H3WorkbenchUx && typeof window.H3WorkbenchUx.getRefFiles === "function") {
    return window.H3WorkbenchUx.getRefFiles();
  }
  const inp = $("refImageInput");
  return inp && inp.files ? Array.from(inp.files) : [];
}

function showFormError(msg) {
  const el = $("formError");
  if (!msg) {
    if (el) {
      el.hidden = true;
      el.textContent = "";
    }
    return;
  }
  if (el) {
    el.textContent = msg;
    el.hidden = false;
  }
  showH3Toast(msg, "error", 5200);
}

function getSelectedDuration() {
  const checked = document.querySelector('input[name="duration_sec"]:checked');
  return checked ? parseInt(checked.value, 10) : 15;
}

function getSelectedPacingMode() {
  const sel = $("pacingModeSelect");
  const val = (sel && sel.value) || "narrative";
  return state.pacingModes[val] ? val : "narrative";
}

function getEffectiveActPlan() {
  const dur = getSelectedDuration();
  const durKey = String(dur);
  const pacingKey = getSelectedPacingMode();
  const pmObj = state.pacingModes[pacingKey] || state.pacingModes.narrative;
  const plan = (pmObj && pmObj.plans && pmObj.plans[durKey]) || {
    acts: (state.durations[durKey] && state.durations[durKey].acts) || 1,
    frames_per_act: dur === 5 ? 124 : 360,
    beats_per_act: dur === 5 ? 1 : 4,
  };
  return {
    dur,
    pacingKey,
    actsCount: Math.max(1, Math.min(12, Number(plan.acts) || 1)),
    framesPerAct: Number(plan.frames_per_act) || 360,
    beatsPerAct: Number(plan.beats_per_act) || 1,
  };
}

function autoResizeTextarea(ta) {
  if (!ta) return;
  ta.style.height = "auto";
  const nextH = Math.max(ta.scrollHeight || 0, ta.classList.contains("beat-input") ? 34 : 52);
  ta.style.height = `${nextH}px`;
}

function autoResizeAllVisibleTextareas() {
  document.querySelectorAll(".auto-resize-ta, .beat-input").forEach((ta) => {
    if (!ta.hidden && ta.offsetParent !== null) {
      autoResizeTextarea(ta);
    }
  });
}

function switchWorkbenchTab(tabKey) {
  const valid = tabKey === "director" || tabKey === "remix" ? tabKey : "script";
  state.activeTab = valid;
  const tabMap = {
    script: { btn: "tabBtnScript", panel: "tabPanelScript" },
    director: { btn: "tabBtnDirector", panel: "tabPanelDirector" },
    remix: { btn: "tabBtnRemix", panel: "tabPanelRemix" },
  };
  for (const [k, ids] of Object.entries(tabMap)) {
    const isActive = k === valid;
    const btn = $(ids.btn);
    const panel = $(ids.panel);
    if (btn) {
      btn.classList.toggle("active", isActive);
      btn.setAttribute("aria-selected", isActive ? "true" : "false");
    }
    if (panel) {
      panel.hidden = !isActive;
    }
  }
  window.requestAnimationFrame(autoResizeAllVisibleTextareas);
}

function getBeatTimeTags(beatsPerAct) {
  if (beatsPerAct >= 4) return ["[0-4s]", "[4-8s]", "[8-12s]", "[12-15s]"];
  if (beatsPerAct === 2) return ["[0-5s]", "[5-10s]"];
  return ["[0-5s]"];
}

function parseActToBeats(rawText, beatsPerAct) {
  const count = Math.max(1, Number(beatsPerAct) || 1);
  const out = new Array(count).fill("");
  const text = String(rawText || "").trim();
  if (!text) return out;

  const tags = getBeatTimeTags(count).map((t) => t.toLowerCase());
  const tagRe = /^\[\s*(?:拍\s*\d+|beat\s*\d+|\d+(?:\.\d+)?\s*[-~～至]\s*\d+(?:\.\d+)?\s*s?)\s*\]\s*/i;
  const stripTag = (s) => String(s || "").trim().replace(tagRe, "").trim();

  let rawParts = [];
  if (text.includes("||")) {
    rawParts = text.split("||").map((s) => s.trim()).filter(Boolean);
  } else {
    const markerRe = /\[\s*(?:拍\s*\d+|beat\s*\d+|\d+(?:\.\d+)?\s*[-~～至]\s*\d+(?:\.\d+)?\s*s?)\s*\]/gi;
    const matches = [...text.matchAll(markerRe)];
    if (matches.length >= 2) {
      for (let i = 0; i < matches.length; i += 1) {
        const seg = text.slice(matches[i].index, i + 1 < matches.length ? matches[i + 1].index : text.length).replace(/^\s*\|+\s*|\s*\|+\s*$/g, "").trim();
        if (seg) rawParts.push(seg);
      }
    } else if (text.includes("\n")) {
      rawParts = text.split(/\r?\n/).map((s) => s.trim()).filter(Boolean);
    } else if (count > 1) {
      const sents = text
        .split(/(?<=[。！？；.!?;])\s*|\s*;\s*/)
        .map((s) => s.trim())
        .filter(Boolean);
      if (sents.length >= 2) {
        const grouped = new Array(count).fill("");
        sents.forEach((seg, sIdx) => {
          const bucket = Math.min(count - 1, Math.floor((sIdx * count) / sents.length));
          grouped[bucket] = grouped[bucket] ? `${grouped[bucket]} ${seg}` : seg;
        });
        rawParts = grouped.filter(Boolean);
      } else {
        rawParts = [text];
      }
    } else {
      rawParts = [text];
    }
  }

  let nextSlot = 0;
  for (const part of rawParts) {
    const m = part.match(tagRe);
    const body = stripTag(part);
    if (!body) continue;
    let slotIdx = -1;
    if (m) {
      const normalizedTag = m[0].replace(/\s+/g, "").toLowerCase();
      slotIdx = tags.indexOf(normalizedTag);
    }
    if (slotIdx >= 0 && slotIdx < count && !out[slotIdx]) {
      out[slotIdx] = body;
      nextSlot = Math.max(nextSlot, slotIdx + 1);
    } else if (nextSlot < count) {
      while (nextSlot < count && out[nextSlot]) nextSlot += 1;
      if (nextSlot < count) {
        out[nextSlot] = body;
        nextSlot += 1;
      } else {
        out[count - 1] = [out[count - 1], body].filter(Boolean).join("；");
      }
    } else {
      out[count - 1] = [out[count - 1], body].filter(Boolean).join("；");
    }
  }
  return out;
}

function assembleBeatsToAct(beatValues, beatsPerAct) {
  const tags = getBeatTimeTags(beatsPerAct);
  const nonEmpty = [];
  for (let i = 0; i < tags.length; i += 1) {
    const val = String((beatValues && beatValues[i]) || "").trim();
    if (val) {
      nonEmpty.push(`${tags[i]} ${val}`);
    }
  }
  return nonEmpty.join(" || ");
}

function renderBeatTimelineForAct(box, idx, beatsPerAct) {
  const timeline = box.querySelector(".beat-timeline");
  const ta = $(`act${idx}Input`);
  if (!timeline || !ta) return;
  const tags = getBeatTimeTags(beatsPerAct);
  const parsed = parseActToBeats(ta.value, beatsPerAct);
  timeline.replaceChildren();

  const beatInputs = [];
  tags.forEach((tag, bIdx) => {
    const row = document.createElement("div");
    row.className = "beat-row";

    const badge = document.createElement("span");
    badge.className = "beat-tag";
    badge.textContent = tag;

    const inp = document.createElement("textarea");
    inp.className = "beat-input";
    inp.rows = 1;
    inp.setAttribute("aria-label", `第 ${idx} 幕 ${tag} 节拍动作`);
    inp.placeholder =
      bIdx === 0
        ? `填写第 ${idx} 幕 ${tag} 起始动作与景别...`
        : `填写 ${tag} 递进变化（留空则提交时自动拆拍）...`;
    inp.value = parsed[bIdx] || "";
    beatInputs.push(inp);

    inp.addEventListener("input", () => {
      autoResizeTextarea(inp);
      ta.value = assembleBeatsToAct(
        beatInputs.map((el) => el.value),
        beatsPerAct
      );
      markDirectorScriptDirtyIfWaiting();
      checkHallucinationWarning();
      checkSingleBeatGuard();
    });

    row.appendChild(badge);
    row.appendChild(inp);
    timeline.appendChild(row);
  });
}

function ensureActFields(minCount) {
  const grid = $("actsGrid");
  if (!grid) return;
  const target = Math.max(4, Math.min(12, Number(minCount) || 4));
  for (let idx = 1; idx <= target; idx += 1) {
    let box = grid.querySelector(`.act-field[data-act="${idx}"]`);
    if (!box) {
      box = document.createElement("div");
      box.className = "act-field";
      box.setAttribute("data-act", String(idx));
      box.hidden = true;

      const head = document.createElement("div");
      head.className = "act-card-head";
      const lbl = document.createElement("label");
      lbl.setAttribute("for", `act${idx}Input`);
      lbl.textContent = `第 ${idx} 镜动作`;
      const rawBtn = document.createElement("button");
      rawBtn.type = "button";
      rawBtn.className = "btn xs act-raw-toggle";
      rawBtn.setAttribute("data-act", String(idx));
      rawBtn.textContent = "单框源码";
      rawBtn.hidden = true;
      head.appendChild(lbl);
      head.appendChild(rawBtn);

      const envInp = document.createElement("input");
      envInp.type = "text";
      envInp.className = "act-env-input pro-only-control";
      envInp.setAttribute("data-act", String(idx));
      envInp.placeholder = `可选：第 ${idx} 幕独立环境（留空则沿用全局锁）`;

      const ta = document.createElement("textarea");
      ta.id = `act${idx}Input`;
      ta.name = `act_${idx}`;
      ta.className = "act-raw-ta auto-resize-ta";
      ta.rows = 2;
      ta.placeholder = `描述第 ${idx} 镜的核心动作与镜头变化...`;
      ta.addEventListener("input", () => {
        autoResizeTextarea(ta);
        markDirectorScriptDirtyIfWaiting();
        checkHallucinationWarning();
      });

      const timeline = document.createElement("div");
      timeline.className = "beat-timeline";
      timeline.setAttribute("data-act", String(idx));
      timeline.hidden = true;

      box.appendChild(head);
      box.appendChild(envInp);
      box.appendChild(ta);
      box.appendChild(timeline);
      grid.appendChild(box);
    }
  }
}

window.H3AppBridge = {
  applyActsAndSyncTimeline(actsArr, actEnvsArr, metaObj) {
    const arr = Array.isArray(actsArr) ? actsArr : [];
    const envArr = Array.isArray(actEnvsArr) ? actEnvsArr : [];
    const meta = metaObj && typeof metaObj === "object" ? metaObj : {};

    // 1. Sync pacing_mode first so duration -> actsCount mapping matches the generated script
    const pmSel = $("pacingModeSelect");
    let targetPm = String(meta.pacing_mode || "").trim().toLowerCase();
    if (!targetPm && arr.length > 0) {
      const hasBeats = arr.some((s) => String(s || "").includes("||"));
      if (Number(meta.beats_per_act) === 1 || (!hasBeats && arr.length >= 2)) {
        targetPm = "fast_cut";
      }
    }
    if (pmSel && targetPm && ["narrative", "film_6", "fast_cut"].includes(targetPm)) {
      pmSel.value = targetPm;
      document.querySelectorAll("#scenarioCards .scenario-card").forEach((card) => {
        const sc = card.getAttribute("data-scenario");
        const isFast = targetPm === "fast_cut";
        card.classList.toggle("active", isFast ? sc === "drama_fast" : sc === "continuous");
      });
    }

    // 2. Sync duration_sec radio so updateActVisibility() exposes every backfilled act (up to 60s / 12 acts)
    let targetDur = Number(meta.duration_sec) || 0;
    const curPm = pmSel ? pmSel.value : "fast_cut";
    if (![5, 15, 30, 60].includes(targetDur) && arr.length > 0) {
      const perActSec = curPm === "fast_cut" ? 5 : curPm === "film_6" ? 10 : 15;
      const neededSec = arr.length * perActSec;
      targetDur = neededSec <= 5 ? 5 : neededSec <= 15 ? 15 : neededSec <= 30 ? 30 : 60;
    }
    if ([5, 15, 30, 60].includes(targetDur)) {
      const durRadio = document.querySelector(`input[name="duration_sec"][value="${targetDur}"]`);
      if (durRadio && !durRadio.checked) {
        durRadio.checked = true;
        durRadio.dispatchEvent(new Event("change", { bubbles: true }));
      }
    }

    const { actsCount } = getEffectiveActPlan();
    const targetCnt = Math.min(12, Math.max(actsCount, arr.length, 4));
    ensureActFields(targetCnt);
    const grid = $("actsGrid");
    for (let idx = 0; idx < 12; idx += 1) {
      const ta = $(`act${idx + 1}Input`);
      if (ta) ta.value = arr[idx] || "";
      if (grid && envArr.length > 0) {
        const box = grid.querySelector(`.act-field[data-act="${idx + 1}"]`);
        const envInp = box ? box.querySelector(".act-env-input") : null;
        if (envInp) envInp.value = envArr[idx] || "";
      }
    }
    updateActVisibility();
    checkHallucinationWarning();
    window.requestAnimationFrame(autoResizeAllVisibleTextareas);
  },
  setHistoryFilter(filterKey) {
    state.historyFilter = filterKey === "aux" ? "aux" : "video";
    renderJobHistory();
  },
  reloadJobs() {
    return loadJobs();
  },
};

function getVisibleActInputs() {
  const { actsCount } = getEffectiveActPlan();
  ensureActFields(actsCount);
  const list = [];
  for (let idx = 1; idx <= actsCount; idx += 1) {
    const ta = $(`act${idx}Input`);
    if (ta) list.push(ta);
  }
  return list;
}

function updateActVisibility() {
  const { dur, pacingKey, actsCount, beatsPerAct } = getEffectiveActPlan();
  ensureActFields(actsCount);
  const grid = $("actsGrid");
  if (grid) {
    grid.classList.toggle("single-col", beatsPerAct > 1);
  }
  const secPerAct = Math.max(5, Math.round(dur / Math.max(1, actsCount)));

  document.querySelectorAll("#actsGrid .act-field").forEach((box) => {
    const idx = parseInt(box.getAttribute("data-act") || "1", 10);
    const visible = idx <= actsCount;
    box.hidden = !visible;
    const lbl = box.querySelector("label");
    if (lbl && visible) {
      const tStart = (idx - 1) * secPerAct;
      const tEnd = idx * secPerAct;
      lbl.textContent =
        beatsPerAct === 1
          ? `第 ${idx} 镜（${tStart}–${tEnd}s · 独立动作）`
          : beatsPerAct === 2
            ? `第 ${idx} 镜（${tStart}–${tEnd}s · PW 2拍时间轴）`
            : `第 ${idx} 幕（${tStart}–${tEnd}s · PW 4拍时间轴）`;
    }
    const ta = $(`act${idx}Input`);
    const timeline = box.querySelector(".beat-timeline");
    const rawToggle = box.querySelector(".act-raw-toggle");
    const useTimeline = visible && beatsPerAct > 1 && !state.actRawMode.has(idx);

    if (rawToggle) {
      rawToggle.hidden = !(visible && beatsPerAct > 1);
      rawToggle.textContent = state.actRawMode.has(idx) ? "分拍视图" : "单框源码";
    }
    if (ta) {
      ta.required = visible && idx === 1 && !useTimeline;
      ta.hidden = useTimeline;
      if (visible) {
        ta.placeholder =
          beatsPerAct >= 4
            ? "支持用 || 或 [0-4s]...[4-8s]...[8-12s]...[12-15s] 写 4 拍递进动作（单句也会自动拆拍）..."
            : beatsPerAct === 2
              ? "支持用 || 或 [0-5s]...[5-10s]... 写 2 拍递进动作..."
              : `描述第 ${idx} 镜 5 秒内的独立核心动作与景别变化...`;
      }
    }
    if (timeline) {
      timeline.hidden = !useTimeline;
      if (useTimeline) {
        renderBeatTimelineForAct(box, idx, beatsPerAct);
      }
    }
  });

  const pmObj = state.pacingModes[pacingKey];
  const tipText = pmObj
    ? dur <= 15
      ? `当前 ${dur}s 固定单幕（${dur === 15 ? "自动走 PW 4 拍防重复" : "5s FG 单窗"}）；切到 30s/60s 可体验 ${pmObj.desc}。`
      : `${pmObj.desc} · 当前将生成 ${actsCount} 段（共 ${actsCount * beatsPerAct} 个动作节拍）。`
    : "";
  const hintEl = $("pacingModeHint");
  if (hintEl && tipText) hintEl.textContent = tipText;
  const tipEl = $("pacingModeTip");
  if (tipEl && tipText) tipEl.title = tipText;

  const splitBtn = $("btnSplitBeats");
  if (splitBtn) {
    splitBtn.hidden = beatsPerAct <= 1;
  }
  updateEtaBadge();
  checkSingleBeatGuard();
  syncScenarioCards();
  window.requestAnimationFrame(autoResizeAllVisibleTextareas);
}

function activeCooldownText(cooldowns) {
  if (!cooldowns || typeof cooldowns !== "object") return "";
  const now = Date.now();
  const parts = [];
  for (const [hw, rawIso] of Object.entries(cooldowns)) {
    const ms = Date.parse(rawIso);
    if (!Number.isNaN(ms) && ms > now) {
      const hhmm = new Date(ms).toTimeString().slice(0, 5);
      parts.push(`${hw}冷却至${hhmm}`);
    }
  }
  return parts.length > 0 ? ` · ${parts.join("/")}` : "";
}

function updateEtaBadge() {
  const { dur, actsCount, beatsPerAct } = getEffectiveActPlan();
  const presetKey = $("presetSelect").value || "balanced";
  const audPreset = ($("auditionPresetSelect") && $("auditionPresetSelect").value) || "balanced";
  const fallbackMinPer5s = presetKey === "speed" ? 5.5 : (presetKey === "director_cut" ? 10.0 : 9.0);
  const preset = state.presets[presetKey] || { label: presetKey, t4_min_per_5s: fallbackMinPer5s };
  const audPresetObj = state.presets[audPreset] || { t4_min_per_5s: audPreset === "speed" ? 5.5 : 9.0 };
  const gpu = state.mode === "pro" ? ($("gpuSelect").value || "L4") : "T4";
  const isA100Class = isA100ClassSelection();
  const isL4Pro = isL4Selection();
  const isMicroSliced = state.mode === "free" && (presetKey === "quality" || presetKey === "quality_480p") && dur > 5;
  const effActs = isMicroSliced ? Math.max(1, Math.round(dur / 5)) : actsCount;
  // 360f=4 PW windows, 240f=2 PW windows, 124f=1 FG window
  const windowsPerAct = isMicroSliced || dur === 5 ? 1 : Math.max(1, beatsPerAct);

  let minPerAct;
  let audMin;
  if (isA100Class && typeof preset.a100_min_per_5s === "number") {
    const rel = A100_CLASS_REL_MULT[gpu] || 1.0;
    minPerAct = preset.a100_min_per_5s * windowsPerAct * rel;
    const is20bTarget = presetKey === "quality_480p" || presetKey === "quality";
    const audBase = is20bTarget && audPreset !== "quality_480p" && audPreset !== "quality"
      ? 2.8
      : (typeof audPresetObj.a100_min_per_5s === "number" ? audPresetObj.a100_min_per_5s : 2.3);
    audMin = Math.max(1, Math.round(audBase * rel));
  } else if (isL4Pro && typeof preset.l4_min_per_5s === "number") {
    minPerAct = preset.l4_min_per_5s * windowsPerAct;
    const audBaseL4 = typeof audPresetObj.l4_min_per_5s === "number" ? audPresetObj.l4_min_per_5s : 4.2;
    audMin = Math.max(1, Math.round(audBaseL4));
  } else {
    const mult = GPU_SPEED_MULT[gpu] || 1.0;
    minPerAct = preset.t4_min_per_5s * windowsPerAct * mult;
    audMin = Math.max(1, Math.round(audPresetObj.t4_min_per_5s * mult));
  }

  const totalMin = Math.max(1, Math.round(minPerAct * effActs));
  const maxMin = Math.max(totalMin + 2, Math.round(totalMin * 1.2));
  const reuseTip =
    dur === 5 && presetKey === audPreset
      ? "（5 秒成片与试镜同档，选帧后直接复用零重拍）"
      : (isA100Class && (presetKey === "quality_480p" || presetKey === "quality") && audPreset !== "quality_480p" && audPreset !== "quality")
        ? `（第 1 步试镜约 ${audMin} 分钟 · 自动复用 20B 骨干零双倍下载）`
        : `（第 1 步试镜约 ${audMin} 分钟）`;

  let ccuTip = "";
  let gpuDisplayLabel = gpu;
  if (state.mode === "pro") {
    const isHighMem = Boolean($("highMemCheck") && $("highMemCheck").checked);
    const rateInfo = resolveProCcuRate(gpu, isHighMem);
    gpuDisplayLabel = rateInfo.label;
    if (Array.isArray(rateInfo.rates) && rateInfo.rates.length === 2) {
      const ccuLo = Math.max(0.2, (totalMin / 60.0) * rateInfo.rates[0]);
      const ccuHi = Math.max(ccuLo + 0.3, (maxMin / 60.0) * rateInfo.rates[1]);
      ccuTip = ` · 预计热机消耗约 ${ccuLo.toFixed(1)}–${ccuHi.toFixed(1)} CCU（${rateInfo.rates[0]}–${rateInfo.rates[1]} CCU/h）`;
    } else {
      ccuTip = " · 消耗速率未知（以 Colab 实时扣费为准）";
    }
  }

  const coldTip = state.mode === "pro"
    ? "；建议开启 5TB 网盘缓存省冷启下载烧费"
    : "；首次开机拉模型约 +4–6 分钟（有网盘缓存可省去）";

  const segLabel = isMicroSliced
    ? `${effActs}×5s 微幕保护`
    : `${effActs} 幕×${Math.round(dur / effActs)}s`;
  const scopePrefix =
    state.specSyncedJobId && !state.specFormEdited && state.activeJob && state.activeJob.job_id === state.specSyncedJobId
      ? `历史任务配置「${state.activeJob.title || state.specSyncedJobId}」：`
      : "当前表单新配置：";

  let modeExtraTip = "";
  if (isA100Class && preset.a100_desc) {
    modeExtraTip = ` · ${preset.a100_desc}`;
  } else if (isL4Pro && preset.l4_desc) {
    modeExtraTip = ` · ${preset.l4_desc}`;
  } else if (state.mode === "free" && presetKey === "quality") {
    modeExtraTip = ` · 6+2步防超时（每段 ~${Math.round(minPerAct)}m）`;
  } else if (presetKey === "quality_480p") {
    modeExtraTip = ` · 每段 ~${Math.round(minPerAct)}m + 2x超分`;
  }

  const badgeEl = $("etaBadge");
  if (badgeEl) {
    badgeEl.textContent = `${scopePrefix}${dur}s (${segLabel}) · ${gpuDisplayLabel} 约 ${totalMin}–${maxMin}m${ccuTip}${reuseTip}`;
    badgeEl.title = `${scopePrefix}${dur} 秒 (${segLabel}) · ${gpuDisplayLabel} 预计 ${totalMin}–${maxMin} 分钟${ccuTip}${reuseTip}${coldTip}${modeExtraTip}`;
  }
  const simpleEtaEl = $("simpleEtaHint");
  if (simpleEtaEl) {
    simpleEtaEl.textContent = `约 ${totalMin}–${maxMin} 分钟${ccuTip || " · 免费"}`;
    simpleEtaEl.title = badgeEl ? badgeEl.title : simpleEtaEl.textContent;
  }
  syncTopScenarioCards();
}

function syncTopScenarioCards() {
  const box = $("quickScenarioCards");
  if (!box) return;
  const dur = typeof getSelectedDuration === "function" ? getSelectedDuration() : 15;
  const preset = ($("presetSelect") && $("presetSelect").value) || "balanced";
  let activeKey = "";
  if (state.mode === "pro" && (preset === "quality" || preset === "quality_480p")) {
    activeKey = "pro_cinema";
  } else if (state.mode === "free" && dur >= 60) {
    activeKey = "free_story";
  } else if (state.mode === "free" && dur <= 15 && (preset === "speed" || preset === "balanced")) {
    activeKey = "free_fast";
  }
  box.querySelectorAll(".scenario-card[data-scenario]").forEach((el) => {
    el.classList.toggle("is-active", Boolean(activeKey) && el.getAttribute("data-scenario") === activeKey);
  });
}

function renderModeControls() {
  const isPro = state.mode === "pro";
  const isHybrid = state.mode === "hybrid";
  $("freeGpuBox").hidden = isPro;
  $("proGpuBox").hidden = !isPro;
  syncProHighMemHint();

  const notice = $("modeNotice");
  const noticeText = $("modeNoticeText");
  const fullDesc = isPro
    ? "警告：Pro 模式下将消耗所选账号的 CCU 算力单元！停留在试镜选帧超过 3 分钟或全部连拍结束时，系统会自动 stop_runtime 止损。"
    : isHybrid
      ? "Free→Pro 混合省钱模式：Free 抢卡限 2 轮/3 分钟硬熔断，超时可一键切 Pro 补图或复用历史定妆图，兼顾零成本试水与稳定出片。"
      : "免费模式已隔离保护：仅使用 Free 账号并锁定 T4；遇到 503 时自动轮流+分级退避重试抢卡并 150s 保活，绝不误扣 Pro 账号。";
  const shortDesc = isPro
    ? "Pro 消耗 CCU · 试镜闲置 3m/完片自动止损"
    : isHybrid
      ? "Free 抢卡限 2 轮/3 分钟硬熔断，超时可一键切 Pro 补图或复用历史定妆图"
      : "Free 隔离锁定 T4 · 自动多号接力 0 扣费";

  if (notice) {
    notice.className = isPro ? "info-capsule pro" : (isHybrid ? "info-capsule hybrid" : "info-capsule free");
    notice.title = fullDesc;
    const tip = notice.querySelector(".help-tip");
    if (tip) tip.title = fullDesc;
  }
  if (noticeText) {
    noticeText.textContent = shortDesc;
  } else if (notice) {
    notice.textContent = shortDesc;
  }
  const freeBanner = $("freeWorkflowBanner");
  if (freeBanner) freeBanner.hidden = isPro;
  const freeRefTip = $("freeRefTip");
  if (freeRefTip) {
    freeRefTip.hidden = !(getSelectedRefFilesSSOT().length === 1 && !isPro);
  }
  syncPresetOptionLabels();
  renderAccountList();
  updateEtaBadge();
  if (typeof checkHallucinationWarning === "function") checkHallucinationWarning();
}

function renderAccountList() {
  const container = $("accountList");
  container.replaceChildren();
  const filtered = state.accounts.filter((a) => {
    const t = String(a.tier || "free").toLowerCase();
    return state.mode === "pro" ? t === "pro" : t !== "pro";
  });

  if (filtered.length === 0) {
    const empty = document.createElement("div");
    empty.className = "hint account-row is-empty";
    const msg = document.createElement("span");
    msg.textContent =
      state.mode === "pro"
        ? "暂无 Pro 账号，可切回免费模式或绑定新账号。"
        : "暂无 Free 账号，请先绑定 Google 账号。";
    const bindBtn = document.createElement("button");
    bindBtn.type = "button";
    bindBtn.className = "btn xs primary account-empty-bind";
    bindBtn.textContent = "+ 绑定账号";
    bindBtn.addEventListener("click", () => {
      if ($("btnAddAccount")) $("btnAddAccount").click();
    });
    empty.appendChild(msg);
    empty.appendChild(bindBtn);
    container.appendChild(empty);
    return;
  }

  const validNames = new Set(filtered.map((a) => a.account));
  for (const name of [...state.selectedAccounts]) {
    if (!validNames.has(name)) {
      state.selectedAccounts.delete(name);
    }
  }
  if (state.selectedAccounts.size === 0) {
    if (state.mode === "free") {
      filtered.forEach((a) => state.selectedAccounts.add(a.account));
    } else {
      state.selectedAccounts.add(filtered[0].account);
    }
  }

  for (const acc of filtered) {
    const rts = Array.isArray(acc.active_runtimes) ? acc.active_runtimes : [];
    const cdTxt = activeCooldownText(acc.cooldowns);
    const tierTxt = String(acc.tier || "free").toUpperCase();
    const ccuVal = acc.tier === "pro" && acc.ccu_balance != null ? Number(acc.ccu_balance).toFixed(1) : "";
    const hwList = rts.map((r) => r.hardware || "GPU").join("/");
    const showLabel = acc.label && acc.label !== acc.account ? ` (${acc.label})` : "";
    const shortName = String(acc.account || "").replace(/@gmail\.com$/i, "");

    const row = document.createElement("div");
    row.className = "account-row";
    row.title = `${acc.account}${showLabel} · ${tierTxt}${ccuVal ? ` · CCU ${ccuVal}` : ""}${rts.length > 0 ? ` · 运行中 ${hwList}` : " · 空闲"}${cdTxt}`;

    const label = document.createElement("label");
    label.className = "account-check";
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.checked = state.selectedAccounts.has(acc.account);
    cb.addEventListener("change", () => {
      if (cb.checked) {
        state.selectedAccounts.add(acc.account);
      } else {
        state.selectedAccounts.delete(acc.account);
      }
    });

    const info = document.createElement("div");
    info.className = "account-info";

    const emailEl = document.createElement("div");
    emailEl.className = "account-email";
    emailEl.textContent = shortName || acc.account;

    const badges = document.createElement("div");
    badges.className = "account-badges";

    const statusBadge = document.createElement("span");
    if (rts.length > 0) {
      statusBadge.className = "acc-status-badge running";
      statusBadge.textContent = hwList ? `运行 ${hwList}` : "运行中";
    } else if (cdTxt) {
      statusBadge.className = "acc-status-badge cooldown";
      statusBadge.textContent = "冷却";
    } else {
      statusBadge.className = "acc-status-badge idle";
      statusBadge.textContent = "空闲";
    }
    badges.appendChild(statusBadge);

    if (ccuVal) {
      const ccuEl = document.createElement("span");
      ccuEl.className = "acc-ccu-tag";
      ccuEl.textContent = `${ccuVal} CCU`;
      badges.appendChild(ccuEl);
    }

    info.appendChild(emailEl);
    info.appendChild(badges);
    label.appendChild(cb);
    label.appendChild(info);
    row.appendChild(label);

    if (rts.length > 0) {
      const stopBtn = document.createElement("button");
      stopBtn.type = "button";
      stopBtn.className = "btn xs danger acc-stop-btn";
      stopBtn.textContent = "停机";
      stopBtn.title = `立即停止 ${acc.account} 上的活跃运行时`;
      stopBtn.addEventListener("click", async () => {
        stopBtn.disabled = true;
        try {
          await apiJson("/api/runtimes/stop", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ account: acc.account, stop_all_for_account: true }),
          });
          await loadAccounts(true);
        } catch (err) {
          showFormError(`停止运行时失败: ${err.message}`);
        } finally {
          stopBtn.disabled = false;
        }
      });
      row.appendChild(stopBtn);
    }

    const rmBtn = document.createElement("button");
    rmBtn.type = "button";
    rmBtn.className = "btn xs acc-remove-btn";
    rmBtn.textContent = "解绑";
    rmBtn.title = `从本地算力池解绑 ${acc.account}`;
    rmBtn.addEventListener("click", async () => {
      if (!window.confirm(`确认解绑 Google 账号「${acc.account}」吗？\n（仅清除本地授权凭据，不会删除你的 Google 账号）`)) {
        return;
      }
      rmBtn.disabled = true;
      try {
        await apiJson("/api/accounts/remove", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ account: acc.account }),
        });
        state.selectedAccounts.delete(acc.account);
        await loadAccounts(true);
      } catch (err) {
        showFormError(`解绑账号失败: ${err.message}`);
      } finally {
        rmBtn.disabled = false;
      }
    });
    row.appendChild(rmBtn);

    container.appendChild(row);
  }
}

function updateSpecSyncHint(text, isDirty = false) {
  const el = $("specSyncHint");
  if (!el) return;
  if (!text) {
    el.hidden = true;
    el.textContent = "";
    el.title = "";
    el.classList.remove("is-dirty");
    return;
  }
  el.textContent = text;
  el.title = text;
  el.classList.toggle("is-dirty", Boolean(isDirty));
  el.hidden = false;
}

function markSpecFormEditedByUser() {
  state.specFormEdited = true;
  if (state.activeJob && state.specSyncedJobId === state.activeJob.job_id) {
    const live = state.activeJob.state === "running" || state.activeJob.state === "waiting_gpu" || (state.activeJob.state === "awaiting_anchor" || state.activeJob.state === "awaiting_storyboard");
    if (live) {
      updateSpecSyncHint("新任务草稿（不改运行中）", true);
    } else {
      updateSpecSyncHint("");
    }
  }
  updateEtaBadge();
}

function syncGoalWaitPolicyLink(checked, preserveExisting = false) {
  const wpSel = $("waitPolicySelect");
  const linkHint = $("waitPolicyLinkHint");
  if ($("goalModeOptions")) {
    $("goalModeOptions").hidden = !checked;
  }
  if (!wpSel) return;
  if (checked) {
    if (!preserveExisting && wpSel.value && wpSel.value !== "persistent") {
      state.prevWaitPolicyBeforeGoal = wpSel.value;
    }
    if ([...wpSel.options].some((o) => o.value === "persistent")) {
      wpSel.value = "persistent";
    }
    wpSel.classList.add("linked-highlight");
    if (linkHint) linkHint.hidden = false;
  } else {
    wpSel.classList.remove("linked-highlight");
    if (linkHint) linkHint.hidden = true;
    if (!preserveExisting && wpSel.value === "persistent") {
      const target =
        state.prevWaitPolicyBeforeGoal && [...wpSel.options].some((o) => o.value === state.prevWaitPolicyBeforeGoal)
          ? state.prevWaitPolicyBeforeGoal
          : "balanced_15m";
      wpSel.value = target;
    }
  }
}

function markDirectorScriptDirtyIfWaiting() {
  if (state.directorJobId && state.directorAppliedJobId !== state.directorJobId) {
    state.directorScriptDirty = true;
  }
}

function renderDirectorPreview(result, jobId = "") {
  const card = $("directorPreviewCard");
  const body = $("directorPreviewBody");
  const titleEl = $("directorPreviewTitle");
  if (!card || !body) return;
  if (!result || typeof result !== "object") {
    card.hidden = true;
    body.replaceChildren();
    return;
  }
  state.lastDirectorPreview = { jobId, result };
  const label = result.model_label || result.model_key || "AI 导演";
  const secStr = result.elapsed_sec != null ? ` · ${result.elapsed_sec}s` : "";
  const acts = Array.isArray(result.acts) ? result.acts : [];
  if (titleEl) {
    titleEl.textContent = `✨ AI 分镜预览（${acts.length} 段 · ${label}${secStr}）`;
  }
  body.replaceChildren();

  const addBlock = (heading, text) => {
    if (!text) return;
    const block = document.createElement("div");
    block.className = "director-preview-block";
    const lbl = document.createElement("div");
    lbl.className = "director-preview-label";
    lbl.textContent = heading;
    const txt = document.createElement("div");
    txt.className = "director-preview-text";
    txt.textContent = text;
    block.appendChild(lbl);
    block.appendChild(txt);
    body.appendChild(block);
  };

  addBlock("主角与固定场景（scene_lock）", String(result.scene_lock || "").trim());
  acts.forEach((actText, i) => {
    addBlock(`第 ${i + 1} 幕 / 镜`, String(actText || "").trim());
  });
  addBlock("原生音效氛围（soundscape）", String(result.soundscape || "").trim());
  card.hidden = false;
}

function applyDirectorResultToForm(result, jobId = "") {
  if (!result || typeof result !== "object") return;
  state.activeTemplateKey = "";
  if ($("sceneLockInput") && typeof result.scene_lock === "string") {
    $("sceneLockInput").value = result.scene_lock;
  }
  const acts = Array.isArray(result.acts) ? result.acts : [];
  const { actsCount } = getEffectiveActPlan();
  ensureActFields(Math.max(4, acts.length, actsCount));
  for (let idx = 0; idx < 12; idx += 1) {
    const ta = $(`act${idx + 1}Input`);
    if (ta) ta.value = acts[idx] || "";
  }
  if ($("soundscapeInput") && typeof result.soundscape === "string" && result.soundscape.trim()) {
    $("soundscapeInput").value = result.soundscape.trim();
  }
  if (jobId) {
    state.directorAppliedJobId = jobId;
  }
  state.directorScriptDirty = false;
  state.pendingDirectorResult = null;
  if ($("btnApplyDirectorResult")) {
    $("btnApplyDirectorResult").hidden = true;
  }
  renderDirectorPreview(result, jobId);
  updateActVisibility();
  checkHallucinationWarning();
  markSpecFormEditedByUser();
  const hintEl = $("directorHint");
  if (hintEl) {
    const label = result.model_label || result.model_key || "AI 导演";
    const secStr = result.elapsed_sec != null ? ` · 用时 ${result.elapsed_sec}s` : "";
    hintEl.textContent = `✅ 已回填 ${acts.length} 段分镜剧本（${label}${secStr}），可点击下方「回填剧本并切到编辑页」直接微调。`;
  }
}

function syncDirectorJobState(job) {
  if (!job || job.job_type !== "director_suggest") return;
  if (state.directorJobId && job.job_id !== state.directorJobId) return;
  const btn = $("btnDirectorSuggest");
  const cancelBtn = $("btnCancelDirector");
  const applyBtn = $("btnApplyDirectorResult");
  const hintEl = $("directorHint");

  if (job.state === "running" || job.state === "waiting_gpu") {
    state.directorJobId = job.job_id;
    if (btn) btn.disabled = true;
    if (cancelBtn) cancelBtn.hidden = false;
    if (hintEl) {
      const pct = Math.round(Number(job.progress_pct || 0));
      hintEl.textContent = job.status_text
        ? `${job.status_text}（${pct}%）`
        : `🎬 0-CCU CPU 导演推理中（${pct}%）...`;
    }
    return;
  }

  if (btn) btn.disabled = false;
  if (cancelBtn) cancelBtn.hidden = true;
  if (job.state === "completed" && job.director_result && typeof job.director_result === "object") {
    renderDirectorPreview(job.director_result, job.job_id);
    if (state.directorAppliedJobId === job.job_id) return;
    if (!state.directorScriptDirty) {
      applyDirectorResultToForm(job.director_result, job.job_id);
    } else {
      state.pendingDirectorResult = { jobId: job.job_id, result: job.director_result };
      if (applyBtn) applyBtn.hidden = false;
      if (hintEl) {
        hintEl.textContent = "✨ AI 分镜已生成；检测到你在等待期间手动修改过剧本，未强行覆盖，请点击「采纳 AI 分镜结果」或下方预览按钮应用。";
      }
    }
    return;
  }

  if (job.state === "failed" || job.state === "cancelled") {
    if (hintEl) {
      hintEl.textContent = job.error ? `❌ AI 导演失败：${job.error}` : (job.status_text || "AI 导演任务已结束");
    }
  }
}

function findMatchingTemplateKey() {
  const curScene = (($("sceneLockInput") && $("sceneLockInput").value) || "").trim();
  if (!curScene) return "";
  if (
    state.activeTemplateKey &&
    state.activeTemplateKey !== "custom" &&
    state.templates[state.activeTemplateKey] &&
    String(state.templates[state.activeTemplateKey].scene_lock || "").trim() === curScene
  ) {
    return state.activeTemplateKey;
  }
  for (const [k, tpl] of Object.entries(state.templates || {})) {
    if (k === "custom" || !tpl) continue;
    if (String(tpl.scene_lock || "").trim() === curScene) {
      return k;
    }
  }
  return "";
}

function buildTemplateActsForPlan(tpl, actsCount, beatsPerAct) {
  const rawActs = Array.isArray(tpl && tpl.acts) ? tpl.acts : [];
  const allBeats = rawActs
    .flatMap((a) => String(a || "").split("||").map((s) => s.replace(/^\[\s*\d+[-~～]\d+s?\s*\]\s*/i, "").trim()))
    .filter(Boolean);
  const res = [];
  for (let idx = 0; idx < 12; idx += 1) {
    if (allBeats.length === 0) {
      res.push("");
    } else if (actsCount <= 4) {
      res.push(rawActs[idx] || "");
    } else if (beatsPerAct === 2) {
      const b1 = allBeats[(idx * 2) % allBeats.length];
      const b2 = allBeats[(idx * 2 + 1) % allBeats.length];
      res.push(`[0-5s] ${b1} || [5-10s] ${b2}`);
    } else {
      res.push(allBeats[idx % allBeats.length] || "");
    }
  }
  return res;
}

function maybeBackfillTemplateActsOnExpand() {
  const { actsCount, beatsPerAct } = getEffectiveActPlan();
  if (actsCount <= 1) return;
  const tplKey = findMatchingTemplateKey();
  if (!tplKey || !state.templates[tplKey]) return;
  const tplActs = buildTemplateActsForPlan(state.templates[tplKey], actsCount, beatsPerAct);
  ensureActFields(actsCount);
  for (let idx = 1; idx < actsCount; idx += 1) {
    const ta = $(`act${idx + 1}Input`);
    if (ta && !ta.value.trim() && tplActs[idx]) {
      ta.value = tplActs[idx];
    }
  }
}

function restoreJobPrompts(job) {
  if (!job) return;
  if (job.job_type === "director_suggest" || job.job_type === "drive_prewarm") return;
  const restoredMode = String(job.compute_mode || job.mode || "").toLowerCase();
  if (restoredMode === "free" || restoredMode === "pro" || restoredMode === "hybrid") {
    const modeRadio = document.querySelector(`input[name="compute_mode"][value="${restoredMode}"]`);
    if (modeRadio) {
      modeRadio.checked = true;
      state.mode = restoredMode;
      renderModeControls();
    }
  }
  if (job.gpu && $("gpuSelect") && [...$("gpuSelect").options].some((o) => o.value === job.gpu)) {
    $("gpuSelect").value = job.gpu;
    syncPresetOptionLabels();
  }
  if (job.wait_policy && $("waitPolicySelect") && [...$("waitPolicySelect").options].some((o) => o.value === job.wait_policy)) {
    $("waitPolicySelect").value = job.wait_policy;
  }
  if (job.duration_sec != null) {
    const durRadio = document.querySelector(`input[name="duration_sec"][value="${job.duration_sec}"]`);
    if (durRadio) durRadio.checked = true;
  }
  const pmSel = $("pacingModeSelect");
  if (pmSel) {
    const pmVal = job.pacing_mode && [...pmSel.options].some((o) => o.value === job.pacing_mode) ? job.pacing_mode : "narrative";
    pmSel.value = pmVal;
  }
  const audSel = $("auditionPresetSelect");
  if (audSel && job.audition_preset && [...audSel.options].some((o) => o.value === job.audition_preset)) {
    audSel.value = job.audition_preset;
  }
  const presetSel = $("presetSelect");
  if (presetSel && job.preset_key && [...presetSel.options].some((o) => o.value === job.preset_key)) {
    presetSel.value = job.preset_key;
  }
  $("sceneLockInput").value = job.scene_lock || "";
  state.activeTemplateKey = findMatchingTemplateKey();

  const rawActs = Array.isArray(job.acts_prompt) ? job.acts_prompt : [];
  const targetActsCount = getEffectiveActPlan().actsCount;
  // Detect & ignore legacy 4x-cloned trailing entries on 1-act/short jobs, and only update
  // the first restoreCount inputs so opening a 15s job never wipes or clones into acts 2..4.
  let restoreCount = rawActs.length;
  if (
    targetActsCount < rawActs.length &&
    rawActs.length > 1 &&
    rawActs
      .slice(targetActsCount)
      .every((v) => String(v || "").trim() === String(rawActs[targetActsCount - 1] || "").trim())
  ) {
    restoreCount = targetActsCount;
  }
  ensureActFields(Math.max(4, restoreCount, targetActsCount));
  for (let idx = 0; idx < Math.min(12, restoreCount); idx += 1) {
    const ta = $(`act${idx + 1}Input`);
    if (ta) ta.value = rawActs[idx] || "";
  }

  $("soundscapeInput").value = job.soundscape || "";
  $("titleInput").value = job.title || "";
  if (job.seed != null) {
    $("seedInput").value = String(job.seed);
  }
  if ($("refImageInput") && getSelectedRefFilesSSOT().length === 0 && $("refImageName")) {
    $("refImageName").textContent = job.user_ref_path
      ? `历史任务曾使用定妆照：${String(job.user_ref_path).split(/[\\/]/).pop()}（重跑需重新上传）`
      : "未选择定妆图";
  }
  if ($("bgmAudioInput") && !$("bgmAudioInput").files[0] && $("bgmAudioName")) {
    $("bgmAudioName").textContent = job.bgm_wav_path
      ? "历史任务曾外挂 BGM 配乐（重跑需重新上传）"
      : "不上传则由模型自动生成背景音";
  }
  if ($("goalModeCheck")) {
    const gm = Boolean(job.goal_mode);
    $("goalModeCheck").checked = gm;
    syncGoalWaitPolicyLink(gm, true);
  }
  if ($("goalAutoAnchorCheck") && job.goal_auto_anchor !== undefined) {
    $("goalAutoAnchorCheck").checked = Boolean(job.goal_auto_anchor);
  }
  syncSimpleAutoFinishFromGoal();
  if ($("goalMaxHoursSelect") && job.goal_max_hours !== undefined) {
    const mh = String(job.goal_max_hours);
    if ([...$("goalMaxHoursSelect").options].some((o) => o.value === mh)) {
      $("goalMaxHoursSelect").value = mh;
    }
  }
  if ($("goalMinCcuInput") && job.goal_min_ccu_guard !== undefined) {
    $("goalMinCcuInput").value = String(job.goal_min_ccu_guard);
  }
  state.specSyncedJobId = job.job_id || "";
  state.specFormEdited = false;
  const presetObj = state.presets[job.preset_key];
  const pLabel = (presetObj && presetObj.label) || job.preset_label || job.preset_key || "-";
  updateSpecSyncHint(`已同步：${job.duration_sec}s · ${pLabel}`, false);
  updateActVisibility();
  checkHallucinationWarning();
}

function applyTemplate(key) {
  if ($("blueprintSelect")) $("blueprintSelect").value = "";
  if (window.H3WorkbenchUx && typeof window.H3WorkbenchUx.clearActEnvs === "function") {
    window.H3WorkbenchUx.clearActEnvs();
  }
  const pmCur = $("pacingModeSelect") ? String($("pacingModeSelect").value || "") : "";
  const fastCutMap = {
    drama_rain: "rain_reunion_fastcut",
    drama_chase: "cyber_chase_fastcut",
  };
  const mappedBpKey = pmCur === "fast_cut" ? fastCutMap[key] : "";
  const bp = mappedBpKey && state.h3Blueprints ? state.h3Blueprints[mappedBpKey] : null;
  if (bp) {
    state.activeTemplateKey = key;
    $("sceneLockInput").value = bp.scene_lock || "";
    const actsArr = Array.isArray(bp.acts) ? bp.acts : [];
    const { actsCount } = getEffectiveActPlan();
    const targetCnt = Math.max(actsCount, actsArr.length);
    ensureActFields(targetCnt);
    for (let idx = 0; idx < 12; idx += 1) {
      const ta = $(`act${idx + 1}Input`);
      if (ta) ta.value = actsArr[idx] || "";
    }
    $("soundscapeInput").value = bp.soundscape || "";
    updateActVisibility();
    checkHallucinationWarning();
    return;
  }
  const tpl = state.templates[key];
  if (!tpl) return;
  state.activeTemplateKey = key;
  $("sceneLockInput").value = tpl.scene_lock || "";
  const { actsCount, beatsPerAct } = getEffectiveActPlan();
  ensureActFields(actsCount);
  const mapped = key === "custom" ? new Array(12).fill("") : buildTemplateActsForPlan(tpl, actsCount, beatsPerAct);
  for (let idx = 0; idx < 12; idx += 1) {
    const ta = $(`act${idx + 1}Input`);
    if (ta) ta.value = mapped[idx] || "";
  }
  $("soundscapeInput").value = tpl.soundscape || "";
  updateActVisibility();
  checkHallucinationWarning();
}

function autoSplitBeatsForVisibleActs() {
  const { beatsPerAct } = getEffectiveActPlan();
  if (beatsPerAct <= 1) return;
  const inputs = getVisibleActInputs();
  let expandedCount = 0;
  for (const ta of inputs) {
    const raw = (ta.value || "").trim();
    if (!raw) continue;
    const hasExplicit =
      raw.includes("||") ||
      raw.includes("\n") ||
      /\[\s*(?:拍\s*\d+|beat\s*\d+|\d+(?:\.\d+)?\s*[-~～至]\s*\d+(?:\.\d+)?\s*s?)\s*\]/i.test(raw);
    if (hasExplicit) continue;
    if (beatsPerAct === 2) {
      ta.value =
        `[0-5s] 起手建置并自然展开动作：${raw} || ` +
        `[5-10s] 动作推向表情近景高潮并保持衣摆与光影持续流动：${raw}`;
    } else {
      ta.value =
        `[0-4s] 起手建置，交代中景与起始姿态并启动连续动作：${raw} || ` +
        `[4-8s] 动作顺畅推进，加大肢体幅度与镜头平滑跟移：${raw} || ` +
        `[8-12s] 镜头缓推至中近景，呈现表情与动作高潮：${raw} || ` +
        `[12-15s] 镜头持续缓拉保持呼吸与光影流动自然收束：${raw}`;
    }
    expandedCount += 1;
  }
  if (expandedCount === 0 && inputs[0] && !inputs[0].value.trim()) {
    inputs[0].value =
      beatsPerAct === 2
        ? "[0-5s] 起手建置并展开核心动作 || [5-10s] 推近近景高潮并保持衣摆与光影持续流动"
        : "[0-4s] 起手建置并启动动作 || [4-8s] 动作幅度推进与镜头跟移 || [8-12s] 中近景特写高潮表现 || [12-15s] 镜头缓拉保持光影流动自然收束";
  }
  updateActVisibility();
  checkHallucinationWarning();
}

function checkHallucinationWarning() {
  const sceneVal = ($("sceneLockInput") && $("sceneLockInput").value) || "";
  const visibleInputs = getVisibleActInputs();
  const actTexts = visibleInputs.map((ta) => (ta.value || "").trim());
  const combined = [sceneVal, ...actTexts].join(" ").toLowerCase();
  const hit = HALLUCINATION_WORDS.some((w) => combined.includes(w.toLowerCase()));
  $("hallucinationWarn").hidden = !hit;

  const lintEl = $("promptLintWarn");
  if (lintEl) {
    const tips = [];
    if (sceneVal.trim().length > 420) {
      tips.push(`主角/场景描述偏长（当前 ${sceneVal.trim().length} 字），建议精简至 150~300 字以内，以免稀释后面的动作词导致多幕雷同`);
    }
    if (/generate\s+a\b[^.\n]{0,40}photograph|editorial\s+photograph|static\s+pose|leans\s+her\s+back|still\s+photo/i.test(sceneVal)) {
      tips.push("检测到静态生图/摆拍词汇（如 photograph / leans her back），容易让视频人物站在原地不动，建议删除并把动态动作写进下方各幕输入框");
    }
    const { beatsPerAct } = getEffectiveActPlan();
    const pmCur = $("pacingModeSelect") ? String($("pacingModeSelect").value || "narrative") : "narrative";
    const pkCur = $("presetSelect") ? String($("presetSelect").value || "balanced") : "balanced";
    const freezeWordRe = /(定格|收力停住|停住不动|戛然而止|并肩站立|原地站立|原地不动|平稳收尾|平静收尾|对峙|freeze\s+frame|hold\s+still|standing\s+still)/i;
    const hitFreezeIdx = actTexts.findIndex((t) => t && freezeWordRe.test(t));
    if (hitFreezeIdx >= 0) {
      tips.push(`第 ${hitFreezeIdx + 1} 幕含易触发 PPT 静止的冻结词（如「定格/停住/对峙/平稳收尾」），请点击上方「🧹 一键去冻结/浮空词」替换`);
    }
    const antiGravRe = /(腾空|半空连招|空中翻转|倒悬|悬浮打斗|mid-air\s+combo|floating\s+in\s+mid-air|aerial\s+flip)/i;
    const hitAntiIdx = actTexts.findIndex((t) => t && antiGravRe.test(t));
    if (hitAntiIdx >= 0) {
      tips.push(`第 ${hitAntiIdx + 1} 幕含反重力浮空词（如「腾空/半空连招」），在 4~6 步模型上易出现漂浮穿模，建议改为贴地连贯动作`);
    }
    if (pmCur !== "fast_cut" && pkCur === "speed") {
      tips.push("多滑窗长镜（15s）叠加 4 步极速档（speed）极易触发尾窗冻结，动作/剧情戏强烈建议切至「MV 快切（5s/镜）」+「标准清晰（6步）」");
    }
    const repeatWordRe = /(一直|不断重复|反复|原地踏步|循环|continuously|repeatedly|looping|same pose|stay still)/i;
    const hitRepeatIdx = actTexts.findIndex((t) => t && repeatWordRe.test(t));
    if (hitRepeatIdx >= 0) {
      tips.push(`第 ${hitRepeatIdx + 1} 幕包含易引发动作死循环的词（如「一直/反复/原地/loop」），建议改写为分段递进的具体动作`);
    }
    const nonEmptyActs = actTexts.filter(Boolean);
    const uniqueActs = new Set(nonEmptyActs.map((t) => t.toLowerCase().replace(/\s+/g, "")));
    if (nonEmptyActs.length >= 2 && uniqueActs.size < nonEmptyActs.length) {
      tips.push("检测到多幕动作描述完全相同，容易导致不同分幕画面雷同，建议为每幕写出不同的动作变化与景别推进");
    }
    const shortVerbRe = /(\b(?:raises?\s+(?:her|his|their|a|the)\s+(?:hand|arm|cross|sword|blade|weapon)|opens?\s+(?:her|his|their)\s+eyes|blinks?|nods?|smiles?\s+briefly|holds?\s+up)\b|抬起手|举起|睁开眼|点点头|微微一笑)/i;
    const contCueRe = /(\b(?:walk|walks|walking|run|runs|running|sprint|sprints|stride|strides|track|tracks|tracking|orbit|orbits|arc|arcs|push|pushes|pull|pulls|pan|pans|dolly|sway|sways|drift|drifts|flow|flows|sweep|sweeps|across|along|throughout|steadily|surge|surges|pivot|pivots|slide|slides)\b|向前走|奔跑|迈步|跟拍|推进|拉远|环绕|摇镜|缓移|飘动|挥舞)/i;
    const hitShortIdx = actTexts.findIndex((t) => t && shortVerbRe.test(t) && !contCueRe.test(t));
    if (hitShortIdx >= 0) {
      tips.push(`第 ${hitShortIdx + 1} 幕仅含约 1 秒瞬时姿势词且缺少持续位移或运镜，5 秒后半段易进入静态定格，建议补充连续走位或平滑运镜`);
    }
    const isFreeLike = state.mode !== "pro";
    const useSb = Boolean($("useStoryboardCheck") && $("useStoryboardCheck").checked);
    if (isFreeLike && !useSb && actTexts.length >= 2) {
      const shotMatchers = [
        ["远/全景", /(\b(?:wide\s+shot|long\s+shot|establishing\s+shot|full\s+shot)\b|全景|远景|大远景)/i],
        ["中景", /(\bmedium\s+(?:full\s+|two-?)?shot\b|中景|中全景)/i],
        ["特写", /(\b(?:tight\s+|extreme\s+)?close-?up\b|特写|近景)/i],
        ["过肩", /(\bover-?the-?shoulder\b|过肩)/i],
      ];
      const actShots = actTexts.map((t) => {
        const hitM = shotMatchers.find(([, re]) => t && re.test(t));
        return hitM ? hitM[0] : "";
      });
      for (let si = 1; si < actShots.length; si += 1) {
        if (actShots[si - 1] && actShots[si] && actShots[si - 1] !== actShots[si]) {
          tips.push(`Free 尾帧连拍模式下，第 ${si}→${si + 1} 幕景别跳变（${actShots[si - 1]}→${actShots[si]}）易引发首秒闪切后定格；建议保持相邻幕相近景别，或改用分镜/起止帧切镜`);
          break;
        }
      }
    }
    if (beatsPerAct >= 2) {
      const singleLineActs = actTexts.filter(
        (t) =>
          t.length > 0 &&
          !t.includes("||") &&
          !t.includes("\n") &&
          !/\[\s*(?:拍\s*\d+|beat\s*\d+|\d+(?:\.\d+)?\s*[-~～至]\s*\d+(?:\.\d+)?\s*s?)\s*\]/i.test(t)
      );
      if (singleLineActs.length > 0) {
        tips.push(`当前为 ${beatsPerAct} 拍 PW 滑窗模式，有 ${singleLineActs.length} 幕为单句描述；可点击「✨ 一键按节拍拆拍」细化每拍变化（直接提交也会自动拆拍）`);
      }
    }
    if (tips.length > 0) {
      lintEl.className = "alert-box warn";
      lintEl.textContent = `💡 防雷同提示：${tips.join("；")}。`;
      lintEl.hidden = false;
    } else {
      lintEl.hidden = true;
    }
  }
}

function updateUploadControls() {
  const refFiles = getSelectedRefFilesSSOT();
  const refFile = refFiles.length === 1 ? refFiles[0] : null;
  $("refImageName").textContent = refFile ? `已选定妆图：${refFile.name}` : "未选择定妆图";
  $("btnClearRef").hidden = !refFile;
  const skipBtn = $("btnSkipAudition");
  if (skipBtn) {
    skipBtn.disabled = refFiles.length !== 1;
    skipBtn.hidden = refFiles.length !== 1;
  }
  const freeRefTip = $("freeRefTip");
  if (freeRefTip) freeRefTip.hidden = !(refFile && state.mode !== "pro");
  if (window.H3WorkbenchUx && typeof window.H3WorkbenchUx.refreshFlowUi === "function") {
    window.H3WorkbenchUx.refreshFlowUi();
  }

  const bgmFile = $("bgmAudioInput").files[0] || null;
  $("bgmAudioName").textContent = bgmFile ? `已选配乐：${bgmFile.name}` : "不上传则由模型自动生成背景音";
  $("btnClearBgm").hidden = !bgmFile;
}

function stateLabel(st) {
  const map = {
    running: ["运行中", "pill ok"],
    waiting_gpu: ["排队抢 T4 中", "pill warn"],
    awaiting_anchor: ["等待选定妆照", "pill warn"],
    awaiting_storyboard: ["等待确认分镜", "pill warn"],
    completed: ["已完成", "pill ok"],
    failed: ["失败", "pill err"],
    cancelled: ["已停止", "pill"],
    paused: ["断点待续", "pill warn"],
  };
  return map[st] || [st || "-", "pill"];
}

function formatMmSsZh(raw) {
  const s = String(raw || "").trim();
  const m1 = s.match(/^(\d+):(\d{2})$/);
  if (m1) {
    const mm = parseInt(m1[1], 10);
    const ss = parseInt(m1[2], 10);
    if (mm > 0) return ss > 0 ? `${mm} 分 ${ss} 秒` : `${mm} 分钟`;
    return `${ss} 秒`;
  }
  const m2 = s.match(/^(\d+)m\s*(\d+)s$/i);
  if (m2) {
    const mm = parseInt(m2[1], 10);
    const ss = parseInt(m2[2], 10);
    return mm > 0 ? `${mm} 分 ${ss} 秒` : `${ss} 秒`;
  }
  return s;
}

function humanizeStatusBody(rawText, winHint = "") {
  const txt = String(rawText || "").trim();
  if (!txt) return "";

  const winM = txt.match(/Sliding Window\s+(\d+)\s*\/\s*(\d+)/i);
  const winTag = winM ? `第 ${winM[1]}/${winM[2]} 段 · ` : (winHint ? `${winHint} · ` : "");

  // Never let progress regexes swallow fatal error/failure lines (e.g. WGP_FAILED logs containing Triton Compiled)
  if (/❌|WGP_FAILED|\[ERROR\]|失败：/.test(txt)) {
    const errM = txt.match(/\[ERROR\]\s*([^\r\n]+)/);
    const prefixM = txt.match(/^(❌[^：:]+[：:])/);
    if (errM) {
      const prefix = prefixM ? `${prefixM[1]} ` : "❌ 云端生成报错：";
      return `${prefix}${errM[1].trim()}`;
    }
    return txt.replace(/\s*\r?\n\s*/g, " | ");
  }

  // Model download line simplified
  let m = txt.match(/首次冷启动下载云端模型中：已下载\s*([\d.]+\s*GB).*?([\d.]+\s*MB\/s)/);
  if (m) {
    return `⬇️ 正在下载视频模型：已下 ${m[1]}（网速 ${m[2]}）`;
  }
  if (/首次冷启动下载云端模型中：已下载\s*0\.0\s*GB/.test(txt)) {
    return "⬇️ 刚开始下载视频模型（首次开机需几分钟，有网盘缓存后可复用）...";
  }
  if (/正在安装云端推理依赖/.test(txt)) {
    return "🔧 正在准备云端运行环境（约 30 秒）...";
  }
  if (/云端生成已后台启动/.test(txt)) {
    return "🚀 云端显卡已开工，每 25 秒自动更新一次进度...";
  }
  if (/\[WanGP\]\[Triton\]\s*Compiled/i.test(txt)) {
    return `⚙️ ${winTag}显卡热身完成，马上开始画画...`;
  }
  if (/Preparing _modulate|Compiling/i.test(txt)) {
    return `⚙️ ${winTag}正在编译显卡加速算子，马上开始画画...`;
  }
  if (/(?:^|[\]\-:\s])(?:Downloading|Fetching)\b/i.test(txt)) {
    const pm = txt.match(/(\d+)%/);
    return `⬇️ 正在下载云端模型权重（${pm ? `${pm[1]}%` : "拉取中"}）...`;
  }
  if (/\bLoading Model\b/i.test(txt)) {
    if (/FL2VA/i.test(txt)) return `📦 ${winTag}正在把试镜模型搬进显卡，马上开工...`;
    if (/Ref2VA/i.test(txt)) return `📦 ${winTag}正在把连拍锁脸模型搬进显卡，马上开工...`;
    return `📦 ${winTag}正在把视频模型搬进显卡，马上开工...`;
  }
  if (/VAE Encoding:/i.test(txt)) {
    const pm = txt.match(/(\d+)%/);
    return `🖼️ ${winTag}正在准备清晰画布底图（${pm ? `${pm[1]}%` : "马上好"}）...`;
  }
  if (/Encoding Text Prompt/i.test(txt)) {
    return `📝 ${winTag}正在读懂你的剧本要求...`;
  }
  if (/Preparing Conditioning/i.test(txt)) {
    return `🖼️ ${winTag}对照定妆照和上一秒画面，准备续画...`;
  }
  if (/Latent Upscaling|Upscaling H3 latent|Upsampling\s*-\s*Starting|\bUpsampling\b/i.test(txt)) {
    const pm = txt.match(/(\d+)%/);
    return `🔍 ${winTag}初稿画好了，正在高清放大（${pm ? `${pm[1]}%` : "准备中"}）...`;
  }

  // Phase 2 tqdm: H3 phase 2 denoising:  67%|...| 2/3 [11:45<05:53, 353.87s/it]
  m = txt.match(/H3\s+phase\s*2\s+denoising:.*?(\d+)\/(\d+)\s*\[([^<\]]+)<([^,\]]+)/i);
  if (m) {
    const stepCur = parseInt(m[1], 10);
    const remRaw = String(m[4] || "").trim();
    if (stepCur === 0 || remRaw === "?") {
      return `✨ ${winTag}开始高清精修（共 ${m[2]} 步，最慢的环节，每步约 6~7 分钟，正在起跑...）`;
    }
    return `✨ ${winTag}高清精修 第 ${m[1]}/${m[2]} 步（已修 ${formatMmSsZh(m[3])}，本段精修还剩约 ${formatMmSsZh(remRaw)}）`;
  }
  m = txt.match(/\[(\d+)\/(\d+)\].*Denoising Second Phase/i);
  if (m) {
    return `✨ ${winTag}高清精修 第 ${m[1]}/${m[2]} 步（最慢的环节，每步约 6~7 分钟，请耐心等）`;
  }
  if (/Phase 2\/2 High Resolution/i.test(txt)) {
    return `✨ ${winTag}进入高清精修阶段（最慢的环节，请耐心等）...`;
  }

  // Phase 1 tqdm: H3 phase 1 denoising:  67%|...| 4/6 [04:32<02:15, 67.82s/it]
  m = txt.match(/H3\s+phase\s*1\s+denoising:.*?(\d+)\/(\d+)\s*\[([^<\]]+)<([^,\]]+)/i);
  if (m) {
    const stepCur = parseInt(m[1], 10);
    const remRaw = String(m[4] || "").trim();
    if (stepCur === 0 || remRaw === "?") {
      return `🎨 ${winTag}开始画初稿（共 ${m[2]} 步，每步约 1 分钟）...`;
    }
    return `🎨 ${winTag}画初稿 第 ${m[1]}/${m[2]} 步（已画 ${formatMmSsZh(m[3])}，初稿还剩约 ${formatMmSsZh(remRaw)}）`;
  }
  m = txt.match(/\[(\d+)\/(\d+)\].*Denoising First Phase/i);
  if (m) {
    return `🎨 ${winTag}画初稿 第 ${m[1]}/${m[2]} 步（每步约 1 分钟）...`;
  }
  if (/Phase 1\/2 Low Resolution/i.test(txt)) {
    return `🎨 ${winTag}开始画本段初稿...`;
  }

  // Single-phase denoising tqdm or bracket format
  m = txt.match(/H3\s+denoising:.*?(\d+)\/(\d+)\s*\[([^<\]]+)<([^,\]]+)/i);
  if (m) {
    const stepCur = parseInt(m[1], 10);
    const remRaw = String(m[4] || "").trim();
    if (stepCur === 0 || remRaw === "?") {
      return `🎨 ${winTag}开始画画面（共 ${m[2]} 步）...`;
    }
    return `🎨 ${winTag}正在画画面 第 ${m[1]}/${m[2]} 步（已画 ${formatMmSsZh(m[3])}，还剩约 ${formatMmSsZh(remRaw)}）`;
  }
  m = txt.match(/\[(\d+)\/(\d+)\]\s*Denoising\s*\|\s*([^/]+)\/\s*(.+)$/i);
  if (m) {
    return `🎨 ${winTag}正在画画面 第 ${m[1]}/${m[2]} 步（已画 ${formatMmSsZh(m[3])} / 预计共 ${formatMmSsZh(m[4])}）`;
  }
  if (/Sliding Window\s+\d+\s*\/\s*\d+\s*-\s*Denoising|Denoising\s*-\s*Starting/i.test(txt)) {
    return `🎨 ${winTag}正在进入本段画面去噪绘制...`;
  }
  if (/Sliding Window\s+\d+\s*\/\s*\d+\s*-\s*Starting/i.test(txt)) {
    return `🎬 ${winTag}准备开始绘制本段画面...`;
  }
  if (/Queue completed/i.test(txt)) {
    return "🏁 云端画面已全部绘制完毕，正在封装成片...";
  }

  // VAE Decoding & Audio
  m = txt.match(/\[(\d+)\/(\d+)\].*VAE Decoding/i);
  if (m) {
    const cur = parseInt(m[1], 10);
    const tot = Math.max(1, parseInt(m[2], 10));
    const pct = Math.min(100, Math.round((cur * 100) / tot));
    return `🎞️ ${winTag}画面画好了，正在导出成视频（${pct}%，约 2~3 分钟）`;
  }
  if (/VAE Decoding/i.test(txt)) {
    return `🎞️ ${winTag}画面画好了，开始导出成视频...`;
  }
  if (/Decoding H3 Stereo Audio/i.test(txt)) {
    return `🔊 ${winTag}正在配音乐和声音，这一段马上就好！`;
  }

  // Common Colab network/recycle errors simplified
  if (/404 Client Error: Not Found.*\/api\/kernels/i.test(txt)) {
    if (/原地探活/.test(txt)) return "🩺 显卡突然失联，正在确认是不是被 Google 收回去了...";
    return "⚠️ 这台云端显卡已被 Google 回收下线，正在尝试恢复或换号接力...";
  }
  if (/Connection was lost\.|RPC_TIMEOUT/i.test(txt)) {
    return txt.replace(/Connection was lost\.|RPC_TIMEOUT/gi, "与 Colab 机房瞬断/超时（后台自动重试）");
  }
  if (/HTTPSConnectionPool.*Read timed out/i.test(txt)) {
    return txt.replace(/HTTPSConnectionPool\([^)]+\):\s*Read timed out[^）)]*/i, "连 Google 机房超时没响应");
  }
  if (/Failed to issue request POST\s+https?:\/\/[^\s:）)]+/i.test(txt)) {
    const accMatch = txt.match(/[?&]accelerator=([A-Z0-9_]+)/i);
    const accName = accMatch ? accMatch[1].toUpperCase() : "";
    let friendlyAssign = "Google 机房显卡暂时没空位或分配超时 (503)";
    if (["A100", "H100", "L4", "G4"].includes(accName)) {
      friendlyAssign = `Google 机房 ${accName} 暂时缺货或分配超时 (503)`;
    } else if (accName) {
      friendlyAssign = `Google 机房 ${accName} 显卡暂时没空位 (503)`;
    }
    return txt.replace(/Failed to issue request POST\s+https?:\/\/[^\s:）)]+(?::\s*Service Unavailable)?/i, friendlyAssign);
  }
  return txt;
}

function humanizeLogLine(rawLine, winHint = "") {
  const s = String(rawLine || "");
  const m = s.match(/^(\[\d{2}:\d{2}:\d{2}\])\s*(?:\[([^\]]+)\]\s*)?([\s\S]*)$/);
  if (!m) return humanizeStatusBody(s, winHint);
  const ts = m[1];
  const acct = m[2] ? `[${m[2]}] ` : "";
  const body = humanizeStatusBody(m[3], winHint);
  return `${ts} ${acct}${body}`;
}

function computeActiveStage(job, latestWindowHint = "") {
  const st = String(job.state || "");
  const txt = `${job.status_text || ""} ${(job.logs || []).slice(-3).join(" ")}`;
  if (st === "completed") return 5;
  if (st === "waiting_gpu" || /探测 Free T4|排队抢占|抢卡|连接.*运行时/.test(txt)) return 0;
  if (/正在安装云端推理依赖|冷启动下载|Google Drive.*恢复|Loading Model|载入显存|上传并启动/.test(txt)) return 1;
  if (/备份.*Google Drive|无缝去重拼接|正在下载|已提取 4 张候选帧|已保存|awaiting_anchor/.test(txt) || st === "awaiting_anchor") return 4;
  if (/VAE Decoding|Stereo Audio|视频帧|立体声|AI 2x 超分|RealESRGAN/.test(txt)) return 3;
  if (/Denoising|Encoding Text Prompt|Preparing Conditioning|Latent Upscaling|Triton|Sliding Window|正在拍摄第/.test(txt) || latestWindowHint) return 2;
  return st === "running" ? 1 : 0;
}

function actStatusZh(status) {
  const s = String(status || "");
  if (s === "done" || s === "completed") return "已完成 ✓";
  if (s === "running") return "拍摄中...";
  if (s === "failed") return "已中断";
  return "排队中";
}

function isSelectionInside(el) {
  if (!el || !window.getSelection) return false;
  const sel = window.getSelection();
  if (!sel || sel.isCollapsed || !sel.toString()) return false;
  try {
    return el.contains(sel.anchorNode) || el.contains(sel.focusNode);
  } catch {
    return false;
  }
}

function renderJobLogsIncremental(job) {
  const logEl = $("jobLogsPre");
  if (!logEl) return;
  const rawLogs = Array.isArray(job.logs) ? job.logs : [];
  const plainMode = Boolean(state.logPlainMode);
  const lastRaw = rawLogs.length > 0 ? String(rawLogs[rawLogs.length - 1]) : "";

  // Never nuke the user's active text selection!
  const userSelecting = isSelectionInside(logEl);
  const sameJobAndMode =
    state.renderedLogJobId === job.job_id && state.renderedLogMode === plainMode;

  if (sameJobAndMode && rawLogs.length === state.renderedLogCount && lastRaw === state.renderedLastRawLine) {
    return;
  }

  const nearBottom = logEl.scrollHeight - logEl.scrollTop - logEl.clientHeight < 48;

  // Compute running Sliding Window hint across logs so tqdm lines carry "第 X/Y 片段"
  const winHints = [];
  let curWin = "";
  for (const line of rawLogs) {
    const wm = String(line || "").match(/Sliding Window\s+(\d+)\s*\/\s*(\d+)/i);
    if (wm) {
      curWin = `第 ${wm[1]}/${wm[2]} 段`;
    } else if (/云端生成已后台启动|正在安装云端推理依赖|抢占免费 T4 成功/.test(String(line || ""))) {
      curWin = "";
    }
    winHints.push(curWin);
  }

  const formatLine = (idx) => (plainMode ? humanizeLogLine(rawLogs[idx], winHints[idx]) : String(rawLogs[idx] || ""));

  if (sameJobAndMode && rawLogs.length > state.renderedLogCount) {
    // Pure append: existing DOM lines untouched -> user text selection is 100% preserved!
    const frag = document.createDocumentFragment();
    for (let i = state.renderedLogCount; i < rawLogs.length; i += 1) {
      const div = document.createElement("div");
      div.className = "log-line";
      div.textContent = formatLine(i);
      frag.appendChild(div);
    }
    logEl.appendChild(frag);
    state.renderedLogCount = rawLogs.length;
    state.renderedLastRawLine = lastRaw;
  } else {
    if (userSelecting && sameJobAndMode) {
      return;
    }
    const frag = document.createDocumentFragment();
    for (let i = 0; i < rawLogs.length; i += 1) {
      const div = document.createElement("div");
      div.className = "log-line";
      div.textContent = formatLine(i);
      frag.appendChild(div);
    }
    logEl.replaceChildren(frag);
    state.renderedLogJobId = job.job_id;
    state.renderedLogMode = plainMode;
    state.renderedLogCount = rawLogs.length;
    state.renderedLastRawLine = lastRaw;
  }

  if (!state.logAutoScrollPaused && !userSelecting && nearBottom) {
    logEl.scrollTop = logEl.scrollHeight;
  }
}

function hasAnchorRef(job) {
  if (!job) return false;
  if (job.anchor_ref) return true;
  const aud = job.audition || {};
  return Boolean(aud.anchor_ref || aud.anchor_path || aud.selected_anchor || aud.anchor_url);
}

function getAnchorCandidateJobs(currentJobId = "") {
  const out = [];
  const seen = new Set();
  for (const j of state.jobs || []) {
    if (!j || !j.job_id || seen.has(j.job_id)) continue;
    if (hasAnchorRef(j)) {
      seen.add(j.job_id);
      out.push(j);
    }
  }
  if (currentJobId && !seen.has(currentJobId) && state.activeJob && state.activeJob.job_id === currentJobId && hasAnchorRef(state.activeJob)) {
    out.unshift(state.activeJob);
  }
  return out;
}

async function triggerHybridHandoffPro(jobId, opts = {}) {
  if (!jobId) return;
  showFormError("");
  const payload = {
    target_gpu: opts.targetGpu || "l4",
    auto_start: opts.autoStart !== false,
  };
  if (opts.reuseAnchorJobId) {
    payload.reuse_anchor_job_id = opts.reuseAnchorJobId;
  }
  const btn = opts.triggerBtn || null;
  if (btn) btn.disabled = true;
  try {
    const res = await apiJson(`/api/jobs/${encodeURIComponent(jobId)}/handoff-pro`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const nextJob = (res && (res.job || res.pro_job)) || res;
    if (nextJob && nextJob.job_id) {
      renderActiveJob(nextJob);
    }
    await Promise.all([loadJobs(), loadAccounts(false)]);
  } catch (err) {
    showFormError(`混合流切换 Pro 失败: ${err.message}`);
  } finally {
    if (btn) btn.disabled = false;
  }
}

function renderHybridFallbackBar(job) {
  const bar = $("hybridFallbackBar");
  if (!bar) return;
  const fb = job && job.hybrid_fallback;
  const triggered = Boolean(fb && fb.triggered);
  bar.hidden = !triggered;
  if (!triggered) return;

  const reasonEl = $("hybridFallbackReason");
  if (reasonEl) {
    const reasonTxt = fb.reason || fb.message || "Free 抢卡已达 2 轮/3 分钟硬熔断上限，可直接切 Pro L4 继续出片。";
    reasonEl.textContent = reasonTxt;
  }
  const sel = $("hybridReuseAnchorSelect");
  if (sel) {
    const prev = sel.value;
    const candidates = getAnchorCandidateJobs(job.job_id);
    sel.replaceChildren();
    const defOpt = document.createElement("option");
    defOpt.value = job.job_id;
    defOpt.textContent = hasAnchorRef(job)
      ? `当前任务定妆图 (${job.title || job.job_id})`
      : `当前任务 (${job.title || job.job_id})`;
    sel.appendChild(defOpt);
    for (const cj of candidates) {
      if (cj.job_id === job.job_id) continue;
      const opt = document.createElement("option");
      opt.value = cj.job_id;
      opt.textContent = `历史定妆：${cj.title || cj.job_id}`;
      sel.appendChild(opt);
    }
    if ([...sel.options].some((o) => o.value === prev)) {
      sel.value = prev;
    }
  }
}

function renderActiveJob(job) {
  const card = $("activeJobCard");
  if (!job) {
    card.hidden = true;
    return;
  }
  card.hidden = false;
  state.activeJob = job;
  state.activeJobId = job.job_id;

  $("jobTitleText").textContent = `${job.title || job.job_id} (${job.duration_sec}s)`;
  $("jobMetaText").textContent =
    `模式: ${String(job.mode || "free").toUpperCase()} · GPU: ${job.gpu || "T4"} · 画质: ${job.preset_label || job.preset_key} · 账号: ${(job.accounts || []).join(", ")}`;

  const [lbl, cls] = stateLabel(job.state);
  const pill = $("jobStatePill");
  pill.textContent = lbl;
  pill.className = cls;

  const pct = Math.max(0, Math.min(100, Number(job.progress_pct || 0)));
  $("jobProgressBar").value = pct;
  $("jobProgressPct").textContent = `${pct}%`;

  // Extract latest Sliding Window context from logs for plain-Chinese status card
  let latestWin = "";
  for (const line of job.logs || []) {
    const wm = String(line || "").match(/Sliding Window\s+(\d+)\s*\/\s*(\d+)/i);
    if (wm) latestWin = `第 ${wm[1]}/${wm[2]} 段`;
    else if (/云端生成已后台启动|抢占免费 T4 成功/.test(String(line || ""))) latestWin = "";
  }
  const rawStatus = job.status_text || (job.error ? `失败：${job.error}` : "-");
  const mAcct = rawStatus.match(/^\[([^\]]+)\]\s*(.*)$/);
  const humanStatus = mAcct
    ? `当前由 ${mAcct[1]} 执行：${humanizeStatusBody(mAcct[2], latestWin)}`
    : humanizeStatusBody(rawStatus, latestWin);
  $("jobStatusText").textContent = humanStatus;

  const stageIdx = computeActiveStage(job, latestWin);
  document.querySelectorAll("#jobStageStepper .stage-step").forEach((el) => {
    const idx = parseInt(el.getAttribute("data-stage") || "0", 10);
    el.classList.toggle("done", idx < stageIdx);
    el.classList.toggle("active", idx === stageIdx && stageIdx < 5);
  });

  const isRunningOrWaiting =
    job.state === "running" || job.state === "waiting_gpu" || (job.state === "awaiting_anchor" || job.state === "awaiting_storyboard");
  $("btnCancelJob").hidden = !isRunningOrWaiting;
  $("btnReleaseRuntime").hidden = !(job.active_runtime && job.active_runtime.account);

  const goalBar = $("goalStatusBar");
  if (goalBar) {
    const showGoal = Boolean(job.goal_mode) && isRunningOrWaiting;
    goalBar.hidden = !showGoal;
    if (showGoal) {
      const gs = job.goal_stats || {};
      const recCnt = Number(gs.recoveries || 0);
      const waitR = Number(gs.gpu_wait_rounds || 0);
      const ccuTxt = job.mode === "pro" ? ` · CCU止损线 ${job.goal_min_ccu_guard ?? 15}` : " · Free多号断电续传";
      $("goalStatusText").textContent =
        `🎯 挂机模式运行中（已守望 ${waitR} 轮 · 自动自愈 ${recCnt} 次${ccuTxt} · 可随时手动打断）`;
    }
  }

  const gwBar = $("gpuWaitBar");
  const btnInt412 = $("btnInterrupt412Retry");
  if (job.state === "waiting_gpu") {
    const gw = job.gpu_wait || {};
    const b412 = Array.isArray(gw.blocked_412_accounts) ? gw.blocked_412_accounts : [];
    const totalAccts = (job.accounts || []).length;
    if (b412.length > 0) {
      const allBlocked = totalAccts > 0 && (job.accounts || []).every((a) => b412.includes(a));
      const otherCnt = Math.max(0, totalAccts - b412.length);
      $("gpuWaitText").textContent = allBlocked
        ? `账号 ${b412.join(", ")} 已有运行中的 Colab 实例 (HTTP 412)，${gw.next_retry_sec || 0}s 后再试；是否同意打断已有实例并立即接管？`
        : `第 ${gw.round || 1} 轮抢卡暂满（${otherCnt} 个账号暂无卡，另 ${b412.join(", ")} 有已有实例 412），${gw.next_retry_sec || 0}s 后自动再抢`;
      if (btnInt412) btnInt412.hidden = false;
      if (allBlocked && state.prompted412JobId !== job.job_id && $("conflictDialog") && !$("conflictDialog").open) {
        state.prompted412JobId = job.job_id;
        openInterrupt412Dialog(b412);
      }
    } else {
      $("gpuWaitText").textContent =
        `第 ${gw.round || 1} 轮抢占 Free T4 暂满（已探测 ${gw.attempts || 1} 次），${gw.next_retry_sec || 0}s 后自动再抢` +
        `${gw.last_reason ? ` · 上次：${gw.last_reason}` : ""}`;
      if (btnInt412) btnInt412.hidden = true;
    }
    gwBar.hidden = false;
  } else {
    gwBar.hidden = true;
    if (btnInt412) btnInt412.hidden = true;
  }

  renderHybridFallbackBar(job);

  const wlBanner = $("warmLeaseBanner");
  if (wlBanner) {
    const wl = job.warm_lease;
    const showWarm = Boolean(job.state === "completed" && wl && wl.active && Number(wl.remaining_sec || 0) > 0);
    wlBanner.hidden = !showWarm;
    if (showWarm) {
      const remSec = Math.max(0, Math.round(Number(wl.remaining_sec || 0)));
      const mm = Math.floor(remSec / 60);
      const ss = remSec % 60;
      $("warmLeaseText").textContent =
        `🔥 Pro 热机宽限期中（${wl.account} · ${wl.gpu}${wl.high_mem ? "+高RAM" : ""} · 剩余 ${mm} 分 ${ss} 秒自动停机）：可直接复用跳过模型下载！`;
    }
  }

  const kaBar = $("keepaliveBar");
  if ((job.state === "awaiting_anchor" || job.state === "awaiting_storyboard")) {
    if (job.mode === "free") {
      const ka = job.keepalive || {};
      if (ka.active) {
        kaBar.className = "alert-box free";
        kaBar.textContent =
          `Free T4 防断联心跳运行中：每 150 秒自动续命（已保活 ${ka.count || 0} 次` +
          `${ka.last_at ? `，最近 ${ka.last_at}` : ""}），可直接慢慢挑帧。`;
        kaBar.hidden = false;
      } else {
        kaBar.className = "alert-box warn";
        kaBar.textContent = "当前 T4 保活未激活或已被回收；选择定妆帧点击下一步时将自动重连运行。";
        kaBar.hidden = false;
      }
    } else {
      const rem = Number(job.pro_countdown_sec || 0);
      if (rem > 0) {
        kaBar.className = "alert-box pro";
        kaBar.textContent = `Pro 算力止损倒计时：若 ${rem} 秒内未点击「锁定选中帧继续」，系统将自动关闭 Pro 运行时停止计费！`;
        kaBar.hidden = false;
      } else {
        kaBar.className = "alert-box free";
        kaBar.textContent = "Pro 运行时已自动释放（当前 0 计费）；点选定妆帧后再点下一步即可重新开机连拍。";
        kaBar.hidden = false;
      }
    }
  } else {
    kaBar.hidden = true;
  }

  // Live Preview Box (4-frame independent carousel + manual switch; active only during GPU running)
  const lpBox = $("livePreviewBox");
  if (lpBox) {
    const isCpuAuxJob = job.job_type === "director_suggest" || job.job_type === "drive_prewarm";
    const hasLiveRuntime = Boolean(job.active_runtime && job.active_runtime.account);
    if (job.state === "running" && hasLiveRuntime && !isCpuAuxJob) {
      lpBox.hidden = false;
      const autoChk = $("autoPreviewCheck");
      if (autoChk) autoChk.checked = job.auto_preview !== false;
      const lpFrames = Array.isArray(job.live_preview_frames) && job.live_preview_frames.length > 0
        ? job.live_preview_frames
        : (job.live_preview_url ? [job.live_preview_url] : []);
      renderLivePreviewCarousel(lpFrames, job.live_preview_at || "刚刚");
    } else {
      stopLivePreviewAutoplay();
      lpBox.hidden = true;
    }
  }

  // Audition Panel
  const audPanel = $("auditionPanel");
  const aud = job.audition || {};
  const frames = Array.isArray(aud.frames) ? aud.frames : [];
  if (job.state === "awaiting_anchor" && frames.length > 0) {
    audPanel.hidden = false;
    const audVid = $("auditionVideo");
    const dlAud = $("btnDownloadAudition");
    if (aud.video_url) {
      if (audVid) {
        audVid.hidden = false;
        if (audVid.getAttribute("data-src") !== aud.video_url) {
          audVid.src = aud.video_url;
          audVid.setAttribute("data-src", aud.video_url);
        }
      }
      if (dlAud) {
        dlAud.href = `${aud.video_url}?download=1`;
        dlAud.hidden = false;
      }
    } else {
      if (audVid) audVid.hidden = true;
      if (dlAud) dlAud.hidden = true;
    }
    const reuseHint = $("auditionReuseHint");
    if (reuseHint) {
      const audPresetUsed = job.audition_preset || "speed";
      if (Number(job.duration_sec) === 5 && job.preset_key === audPresetUsed) {
        reuseHint.textContent = "⚡ 当前 5 秒成片档位与试镜一致，点击锁定后将直接复用试镜成片无需二次渲染。";
      } else {
        reuseHint.textContent = `提示：点击锁定后将以选定帧为 4D 锚点，按「${job.preset_label || job.preset_key}」正式连拍 ${job.duration_sec} 秒成片。`;
      }
    }

    const existingSig = frames.map((f) => `${f.key}:${f.url}`).join("|") + `|ref:${Boolean(job.user_ref_path)}`;
    const grid = $("anchorGrid");
    if (grid.getAttribute("data-sig") !== existingSig) {
      grid.setAttribute("data-sig", existingSig);
      grid.replaceChildren();
      for (const f of frames) {
        const cardEl = document.createElement("div");
        cardEl.className = "anchor-card";
        const radio = document.createElement("input");
        radio.type = "radio";
        radio.name = "anchor_choice";
        radio.id = `anchor_${f.key}`;
        radio.value = f.key;
        radio.className = "visually-hidden";
        if (f.key === "cand_2") radio.checked = true;

        const lblEl = document.createElement("label");
        lblEl.htmlFor = radio.id;
        const img = document.createElement("img");
        img.src = f.url;
        img.alt = `候选第 ${f.index} 帧`;
        const title = document.createElement("span");
        title.style.fontWeight = "700";
        title.style.fontSize = "0.82rem";
        title.textContent = `第 ${f.index} 帧 (${f.timestamp || ""})` + (f.key === "cand_2" ? " · 推荐" : "");
        lblEl.appendChild(img);
        lblEl.appendChild(title);
        cardEl.appendChild(radio);
        cardEl.appendChild(lblEl);
        grid.appendChild(cardEl);
      }

      if (job.user_ref_path) {
        const refName = job.user_ref_path.split(/[\\/]/).pop();
        const cardEl = document.createElement("div");
        cardEl.className = "anchor-card";
        const radio = document.createElement("input");
        radio.type = "radio";
        radio.name = "anchor_choice";
        radio.id = "anchor_user_ref";
        radio.value = "user_ref";
        radio.className = "visually-hidden";
        const lblEl = document.createElement("label");
        lblEl.htmlFor = radio.id;
        const img = document.createElement("img");
        img.src = `/api/jobs/${encodeURIComponent(job.job_id)}/files/input/${encodeURIComponent(refName)}`;
        img.alt = "用户上传原始定妆照";
        const title = document.createElement("span");
        title.style.fontWeight = "700";
        title.style.fontSize = "0.82rem";
        title.textContent = "使用我上传的原定妆图";
        lblEl.appendChild(img);
        lblEl.appendChild(title);
        cardEl.appendChild(radio);
        cardEl.appendChild(lblEl);
        grid.appendChild(cardEl);
      }
    }
  } else {
    audPanel.hidden = true;
  }

  // Storyboard Panel (Stage 2: Per-Act Chained Start/End Keyframes)
  const sbPanel = $("storyboardPanel");
  const sbData = job.storyboard || {};
  const sbKfs = Array.isArray(sbData.keyframes) ? sbData.keyframes : [];
  if (sbPanel) {
    if (job.state === "awaiting_storyboard" && sbKfs.length > 0) {
      sbPanel.hidden = false;
      renderStoryboardGrid(job.job_id, sbKfs);
    } else {
      sbPanel.hidden = true;
    }
  }

  // Acts strips
  const actsList = $("actsProgressList");
  actsList.replaceChildren();
  for (const act of job.acts || []) {
    const item = document.createElement("div");
    item.className = "act-status-card";
    const head = document.createElement("strong");
    const actTitle =
      act.macro_act_index && Number(act.sub_act_total || 1) > 1
        ? `第 ${act.macro_act_index} 大幕 (${act.sub_act_index}/${act.sub_act_total})`
        : `第 ${act.act_index} 幕`;
    head.textContent = `${actTitle} · ${actStatusZh(act.status)}`;
    const body = document.createElement("div");
    body.className = "hint";
    const actMsg = act.status === "done" && act.duration_sec
      ? `已拍完（${Number(act.duration_sec).toFixed(1)}s）`
      : (act.status === "running" ? "正在云端拍摄中..." : (act.message || "等待排期"));
    body.textContent = `${act.account ? `[${act.account}] ` : ""}${actMsg}`;
    item.appendChild(head);
    item.appendChild(body);
    actsList.appendChild(item);
  }

  // Final Result
  const finalPanel = $("finalResultPanel");
  const finalOut = job.final_output;
  if (finalOut && finalOut.url) {
    finalPanel.hidden = false;
    if ($("finalVideo").getAttribute("data-src") !== finalOut.url) {
      $("finalVideo").src = finalOut.url;
      $("finalVideo").setAttribute("data-src", finalOut.url);
    }
    $("btnDownloadFinal").href = `${finalOut.url}?download=1`;
  } else {
    finalPanel.hidden = true;
  }

  renderJobLogsIncremental(job);
}

function renderJobHistory() {
  const list = $("historyList");
  list.replaceChildren();
  if (state.jobs.length === 0) {
    const empty = document.createElement("div");
    empty.className = "hint";
    empty.textContent = "暂无任务记录。";
    list.appendChild(empty);
    return;
  }

  const isAuxJob = (j) => Boolean(j && (j.job_type === "drive_prewarm" || j.job_type === "director_suggest"));
  const videoJobs = state.jobs.filter((j) => !isAuxJob(j));
  const auxJobs = state.jobs.filter((j) => isAuxJob(j));
  const cntV = $("histCountVideo");
  const cntA = $("histCountAux");
  if (cntV) cntV.textContent = String(videoJobs.length);
  if (cntA) cntA.textContent = String(auxJobs.length);
  const activeFilter = state.historyFilter === "aux" ? "aux" : "video";
  const tabV = $("histTabVideo");
  const tabA = $("histTabAux");
  if (tabV) {
    tabV.classList.toggle("active", activeFilter === "video");
    tabV.setAttribute("aria-selected", activeFilter === "video" ? "true" : "false");
  }
  if (tabA) {
    tabA.classList.toggle("active", activeFilter === "aux");
    tabA.setAttribute("aria-selected", activeFilter === "aux" ? "true" : "false");
  }

  const paused = videoJobs.find((j) => j.state === "paused");
  const visibleJobs = activeFilter === "aux" ? auxJobs : videoJobs;
  const pausedAlreadyTop = Boolean(paused && visibleJobs.length > 0 && visibleJobs[0].job_id === paused.job_id);
  if (paused && !pausedAlreadyTop) {
    $("resumeBanner").hidden = false;
    $("resumeBannerText").textContent = `${paused.title} (${paused.duration_sec}s · ${paused.progress_pct}%)`;
    $("btnResumeBanner").setAttribute("data-job-id", paused.job_id);
  } else {
    $("resumeBanner").hidden = true;
  }

  if (visibleJobs.length === 0) {
    const empty = document.createElement("div");
    empty.className = "hint";
    empty.textContent = activeFilter === "aux" ? "暂无 AI 导演或网盘预热记录。" : "暂无视频生成任务，请在左侧创建。";
    list.appendChild(empty);
    return;
  }

  for (const j of visibleJobs) {
    const row = document.createElement("div");
    row.className = "history-item";
    const left = document.createElement("div");
    const title = document.createElement("strong");
    title.textContent = `${j.title || j.job_id} (${j.duration_sec}s · ${String(j.mode || "free").toUpperCase()} · ${j.gpu})`;
    const sub = document.createElement("div");
    sub.className = "hint history-item-sub";
    let statusBrief = String(j.status_text || "").trim();
    if (statusBrief.includes("冷却期") || statusBrief.includes("暂不盲打 /assign")) {
      statusBrief = "免费算力池冷却中，断点已保留，稍后可续拍（点「查看」看日志）";
    } else if (statusBrief.length > 90) {
      statusBrief = statusBrief.slice(0, 88) + "…";
    }
    sub.textContent = `${j.created_at || ""} · ${statusBrief}`;
    left.appendChild(title);
    left.appendChild(sub);

    if (j.hybrid_fallback && j.hybrid_fallback.triggered) {
      const fbRow = document.createElement("div");
      fbRow.className = "history-hybrid-bar";
      const fbLabel = document.createElement("span");
      fbLabel.className = "hint";
      fbLabel.style.margin = "0";
      fbLabel.textContent = "⚡ 混合流已触发 2轮/3m 熔断：";
      fbRow.appendChild(fbLabel);

      const btnL4 = document.createElement("button");
      btnL4.type = "button";
      btnL4.className = "btn xs primary";
      btnL4.textContent = "一键切 Pro L4 补图并出片";
      btnL4.addEventListener("click", () => {
        triggerHybridHandoffPro(j.job_id, { targetGpu: "l4", autoStart: true, triggerBtn: btnL4 });
      });
      fbRow.appendChild(btnL4);

      const anchorJobs = getAnchorCandidateJobs(j.job_id);
      const reuseSel = document.createElement("select");
      reuseSel.className = "hybrid-anchor-select";
      reuseSel.setAttribute("aria-label", "选择复用定妆图的任务");
      const curOpt = document.createElement("option");
      curOpt.value = j.job_id;
      curOpt.textContent = "当前任务定妆图";
      reuseSel.appendChild(curOpt);
      for (const aj of anchorJobs) {
        if (aj.job_id === j.job_id) continue;
        const opt = document.createElement("option");
        opt.value = aj.job_id;
        opt.textContent = `复用：${aj.title || aj.job_id}`;
        reuseSel.appendChild(opt);
      }
      fbRow.appendChild(reuseSel);

      const btnReuse = document.createElement("button");
      btnReuse.type = "button";
      btnReuse.className = "btn xs";
      btnReuse.textContent = "复用已有定妆图直进 Pro";
      btnReuse.addEventListener("click", () => {
        triggerHybridHandoffPro(j.job_id, {
          targetGpu: "l4",
          reuseAnchorJobId: reuseSel.value || j.job_id,
          autoStart: true,
          triggerBtn: btnReuse,
        });
      });
      fbRow.appendChild(btnReuse);
      left.appendChild(fbRow);
    }

    const right = document.createElement("div");
    right.style.display = "flex";
    right.style.gap = "8px";
    right.style.alignItems = "center";

    const [lbl, cls] = stateLabel(j.state);
    const pill = document.createElement("span");
    pill.className = cls;
    pill.textContent = lbl;
    right.appendChild(pill);

    const viewBtn = document.createElement("button");
    viewBtn.type = "button";
    viewBtn.className = "btn small";
    viewBtn.textContent = "查看";
    viewBtn.title = "仅切换右侧任务详情与成品，不覆盖当前表单草稿";
    viewBtn.addEventListener("click", () => {
      renderActiveJob(j);
    });
    right.appendChild(viewBtn);

    if (!isAuxJob(j)) {
      const loadCfgBtn = document.createElement("button");
      loadCfgBtn.type = "button";
      loadCfgBtn.className = "btn small";
      loadCfgBtn.textContent = "载入配置";
      loadCfgBtn.title = "将该任务的剧本、时长与画质载入当前编辑表单";
      loadCfgBtn.addEventListener("click", () => {
        restoreJobPrompts(j);
        showH3Toast(`已载入「${j.title || j.job_id}」的配置到编辑区`, "ok");
      });
      right.appendChild(loadCfgBtn);
    }

    if (!isAuxJob(j) && (j.state === "paused" || j.state === "failed" || j.state === "cancelled")) {
      const hasCompletedAct =
        Array.isArray(j.acts) && j.acts.some((a) => a.status === "done" || a.status === "completed");
      if (hasCompletedAct || j.phase === "production" || j.drive_cache || (j.audition && j.audition.mp4_path)) {
        const resBtn = document.createElement("button");
        resBtn.type = "button";
        resBtn.className = "btn small";
        resBtn.textContent = "断点续拍";
        resBtn.addEventListener("click", () => {
          const crossMode = j.mode && j.mode !== state.mode;
          resumeJobById(j.job_id, false, false, { preserveJobConfig: Boolean(crossMode) });
        });
        right.appendChild(resBtn);
      }
    }

    row.appendChild(left);
    row.appendChild(right);
    list.appendChild(row);
  }
}

function updateGlobalActiveGuardBanner() {
  const banner = $("activeJobGuardBanner");
  if (!banner) return;
  const activeList = (state.jobs || []).filter(
    (j) => j.state === "running" || j.state === "waiting_gpu" || (j.state === "awaiting_anchor" || j.state === "awaiting_storyboard")
  );
  if (activeList.length === 0) {
    banner.hidden = true;
    banner.textContent = "";
    return;
  }
  const j0 = activeList[0];
  const stTxt = j0.state === "awaiting_anchor" ? "等待选帧锁定" : (j0.state === "waiting_gpu" ? "排队抢卡中" : "运行中");
  const extra = activeList.length > 1 ? ` 等 ${activeList.length} 个任务` : "";
  banner.textContent = `⚠️ 当前已有任务「${j0.title || j0.job_id}」${extra}正在处理（${stTxt}）—— 再次点击生成或续拍将弹出防冲突二次确认，避免新老任务互抢资源。`;
  banner.hidden = false;
}

function openGlobalConflictDialog({ mode, summary, conflicts, hasAccountOverlap, canParallelAfterRemoteStop = false, skipAudition = false, resumeJobId = "" }) {
  const cDlg = $("conflictDialog");
  if (!cDlg) return;
  state.conflictMode = mode;
  state.pendingSkipAudition = Boolean(skipAudition);
  state.pendingResumeJobId = String(resumeJobId || "");
  state.conflictParallelNeedsRemoteStop = Boolean(hasAccountOverlap && canParallelAfterRemoteStop);
  if ($("conflictDialogTitle")) {
    $("conflictDialogTitle").textContent = hasAccountOverlap
      ? "⚠️ 账号算力冲突 — 请二次确认"
      : "⚠️ 全局防冲突提醒：已有任务正在处理中";
  }
  if ($("conflictDialogSummary")) {
    $("conflictDialogSummary").textContent = summary || "检测到当前已有正在处理的任务。";
  }
  const listEl = $("conflictDialogList");
  if (listEl) {
    listEl.replaceChildren();
    for (const c of (conflicts || [])) {
      const line = document.createElement("div");
      const stTxt = c.state === "awaiting_anchor" ? "等待选帧锁定" : (c.state === "waiting_gpu" ? "排队抢卡中" : "运行中");
      const tag = c.account_overlap === false ? "账号不重叠 · 共用本机/网盘资源" : "账号重叠 · 会互抢算力/触发412";
      line.textContent = `• [${c.account}] ${c.title || c.job_id || "在线实例"}（${stTxt} · ${c.hardware || "GPU"} · ${tag}）`;
      listEl.appendChild(line);
    }
  }
  const parBtn = $("btnConflictParallel");
  if (parBtn) {
    const canPar = !hasAccountOverlap || Boolean(canParallelAfterRemoteStop);
    parBtn.hidden = !canPar;
    parBtn.textContent = state.conflictParallelNeedsRemoteStop
      ? "仅释放重叠网页端实例，并与现有任务并行启动"
      : "不打断旧任务，仍并行启动";
  }
  if ($("btnConflictConfirm")) {
    $("btnConflictConfirm").textContent = mode === "resume" ? "停止旧任务并续拍该任务" : "停止旧任务并启动新任务";
  }
  cDlg.showModal();
}

async function resumeJobById(jobId, forceInterrupt = false, allowParallel = false, opts = {}) {
  showFormError("");
  const preserveJobConfig = Boolean(opts && opts.preserveJobConfig);
  state.pendingResumePreserveConfig = preserveJobConfig;
  try {
    const tiers = {};
    for (const acc of state.accounts) {
      tiers[acc.account] = acc.tier || "free";
    }
    const payload = preserveJobConfig
      ? {
          force_interrupt: Boolean(forceInterrupt),
          allow_parallel: Boolean(allowParallel),
        }
      : {
          accounts: [...state.selectedAccounts],
          account_tiers: tiers,
          drive_cache: $("driveCacheCheck") ? Boolean($("driveCacheCheck").checked) : true,
          drive_cache_account: ($("driveCacheAccountSelect") && $("driveCacheAccountSelect").value) || "auto",
          drive_check_updates: $("driveCheckUpdatesCheck") ? Boolean($("driveCheckUpdatesCheck").checked) : true,
          wait_policy: ($("waitPolicySelect") && $("waitPolicySelect").value) || "balanced_15m",
          force_interrupt: Boolean(forceInterrupt),
          allow_parallel: Boolean(allowParallel),
          goal_mode: $("goalModeCheck") ? Boolean($("goalModeCheck").checked) : undefined,
          goal_auto_anchor: $("goalAutoAnchorCheck") ? Boolean($("goalAutoAnchorCheck").checked) : undefined,
          goal_max_hours: $("goalMaxHoursSelect") ? Number($("goalMaxHoursSelect").value) : undefined,
          goal_min_ccu_guard: $("goalMinCcuInput") ? Number($("goalMinCcuInput").value || 15) : undefined,
        };
    const data = await apiJson(`/api/jobs/${encodeURIComponent(jobId)}/resume`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    renderActiveJob(data.job);
    restoreJobPrompts(data.job);
    await loadJobs();
  } catch (err) {
    if (err.status === 409 && err.data && err.data.code === "ACCOUNT_BUSY" && $("conflictDialog")) {
      openGlobalConflictDialog({
        mode: "resume",
        summary: err.message,
        conflicts: err.data.conflicts || [],
        hasAccountOverlap: err.data.has_account_overlap !== false,
        canParallelAfterRemoteStop: Boolean(err.data.can_parallel_after_remote_stop),
        resumeJobId: jobId,
      });
      return;
    }
    showFormError(`断点续拍失败: ${err.message}`);
  }
}

async function loadHealth() {
  try {
    const data = await apiJson("/api/health");
    const bridgePill = $("bridgePill");
    if (data.bridge && data.bridge.ok) {
      bridgePill.className = "pill ok";
      bridgePill.textContent =
        data.bridge.mode === "workspace_shared" ? "工作区多号直连就绪" : "独立便携账号引擎就绪";
    } else {
      bridgePill.className = "pill err";
      bridgePill.textContent = "Bridge 未就绪";
    }
    const ffPill = $("ffmpegPill");
    if (data.ffmpeg && data.ffmpeg.ok) {
      ffPill.className = "pill ok";
      ffPill.textContent = "FFmpeg 就绪";
    } else {
      ffPill.className = "pill err";
      ffPill.textContent = "缺少 FFmpeg";
    }
    const rb = $("restartBanner");
    if (rb) {
      const staleBuild = Boolean(
        data.buildStale ||
        data.build_stale ||
        data.needs_restart ||
        (data.build_id && data.disk_build_id && data.build_id !== data.disk_build_id)
      );
      const staleApi = Number(data.api_version || 1) < 2;
      rb.hidden = !(staleBuild || staleApi);
    }
    const cliBanner = $("cliOutdatedBanner");
    if (cliBanner) {
      const b = data.bridge || {};
      const outdated = Boolean(b.colab_cli_outdated);
      cliBanner.hidden = !outdated;
      const cliTxt = $("cliOutdatedText");
      if (outdated && cliTxt) {
        const curV = b.colab_cli_version || "未知";
        const minV = b.colab_cli_min_version || "0.8.1";
        cliTxt.textContent = `⚠️ 检测到底层 google-colab-cli 版本为 ${curV}（低于 ${minV}），建议升级以兼容最新 Colab 协议（pip install -U "google-colab-cli>=${minV}"）。`;
      }
    }
  } catch {
    $("bridgePill").className = "pill err";
    $("bridgePill").textContent = "本地服务断开";
  }
}

async function loadPresets() {
  const data = await apiJson("/api/presets");
  state.presets = data.presets || {};
  state.durations = data.durations || state.durations;
  if (data.gpu_tier_routing && typeof data.gpu_tier_routing === "object") {
    state.gpuTierRouting = data.gpu_tier_routing;
  }
  const serverMatrix = _normalizeServerPresetMatrix(data.gpu_preset_matrix);
  if (serverMatrix) {
    state.gpuPresetMatrix = serverMatrix;
    syncPresetOptionLabels();
  }
  if (data.pacing_modes && typeof data.pacing_modes === "object") {
    state.pacingModes = data.pacing_modes;
    const pmSel = $("pacingModeSelect");
    if (pmSel) {
      const curPm = pmSel.value || "narrative";
      pmSel.replaceChildren();
      for (const [k, v] of Object.entries(state.pacingModes)) {
        const opt = document.createElement("option");
        opt.value = k;
        opt.textContent = v.label || k;
        pmSel.appendChild(opt);
      }
      pmSel.value = state.pacingModes[curPm] ? curPm : "narrative";
    }
  }
  state.templates = data.templates || {};
  state.h3Blueprints = data.h3_blueprints || {};
  const bpSelInit = $("blueprintSelect");
  if (bpSelInit) {
    const curBp = bpSelInit.value || "";
    bpSelInit.replaceChildren();
    const defOpt = document.createElement("option");
    defOpt.value = "";
    defOpt.textContent = "⚡ 载入 H3 实测快切蓝图（0 AI 直出）";
    bpSelInit.appendChild(defOpt);
    for (const bp of Object.values(state.h3Blueprints)) {
      if (!bp || !bp.key) continue;
      const opt = document.createElement("option");
      opt.value = bp.key;
      opt.textContent = bp.name || bp.key;
      bpSelInit.appendChild(opt);
    }
    if (curBp && state.h3Blueprints[curBp]) bpSelInit.value = curBp;
  }
  if (data.director_models && typeof data.director_models === "object") {
    state.directorModels = data.director_models;
    const dSel = $("directorModelSelect");
    if (dSel) {
      const curDm = dSel.value || "qwen3_4b_abliterated";
      dSel.replaceChildren();
      for (const [k, v] of Object.entries(state.directorModels)) {
        const opt = document.createElement("option");
        opt.value = k;
        opt.textContent = (v && v.label) || k;
        dSel.appendChild(opt);
      }
      dSel.value = state.directorModels[curDm] ? curDm : "qwen3_4b_abliterated";
    }
  }

  const sel = $("presetSelect");
  const curVal = sel.value || "balanced";
  sel.replaceChildren();
  for (const [k, v] of Object.entries(state.presets)) {
    const opt = document.createElement("option");
    opt.value = k;
    opt.textContent = v.label || k;
    sel.appendChild(opt);
  }
  sel.value = state.presets[curVal] ? curVal : "balanced";
  syncPresetOptionLabels();

  if (data.wait_policies) {
    const wpSel = $("waitPolicySelect");
    const curWp = wpSel.value || "balanced_15m";
    wpSel.replaceChildren();
    for (const [k, v] of Object.entries(data.wait_policies)) {
      const opt = document.createElement("option");
      opt.value = k;
      opt.textContent = v.label || k;
      wpSel.appendChild(opt);
    }
    wpSel.value = data.wait_policies[curWp] ? curWp : "balanced_15m";
  }

  if (data.drive_preferences) {
    applyDrivePreferences(data.drive_preferences);
  }

  if (!$("sceneLockInput").value.trim()) {
    if (state.templates.drama_rain) {
      applyTemplate("drama_rain");
    } else if (state.templates.dance) {
      applyTemplate("dance");
    }
  }
  updateActVisibility();
}

async function loadAccounts(refresh = false) {
  if (state.refreshingAccounts) return;
  state.refreshingAccounts = true;
  const topBtn = $("btnRefreshAccounts");
  const poolBtn = $("btnPoolRefresh");
  const syncEl = $("accountSyncStatus");
  if (topBtn) {
    topBtn.disabled = true;
    topBtn.textContent = refresh ? "刷新中..." : "刷新账号";
  }
  if (poolBtn) {
    poolBtn.disabled = true;
    poolBtn.textContent = refresh ? "同步中..." : "刷新";
  }
  if (syncEl && refresh) {
    syncEl.style.color = "";
    syncEl.textContent = "正在同步账号额度、冷却与活跃运行时...";
  }
  try {
    const data = await apiJson(`/api/accounts?refresh=${refresh ? "true" : "false"}`);
    state.accounts = Array.isArray(data.accounts) ? data.accounts : [];
    renderAccountList();
    syncDriveAccountOptions();
    if (syncEl) {
      const freeCnt = state.accounts.filter((a) => String(a.tier || "free").toLowerCase() !== "pro").length;
      const proCnt = state.accounts.length - freeCnt;
      const ts = data.refreshed_at || new Date().toTimeString().slice(0, 8);
      syncEl.style.color = data.warning ? "var(--pro-fg)" : "var(--free-fg)";
      syncEl.textContent = data.warning
        ? `已刷新账号（${ts}）· 部分状态未同步: ${data.warning}`
        : `已同步 ${freeCnt} 个 Free / ${proCnt} 个 Pro 账号（${ts}）`;
    }
  } catch (err) {
    if (syncEl) {
      syncEl.style.color = "var(--danger-fg)";
      syncEl.textContent = `刷新失败: ${err.message}`;
    } else {
      showFormError(`读取账号列表失败: ${err.message}`);
    }
  } finally {
    state.refreshingAccounts = false;
    if (topBtn) {
      topBtn.disabled = false;
      topBtn.textContent = "刷新账号";
    }
    if (poolBtn) {
      poolBtn.disabled = false;
      poolBtn.textContent = "刷新";
    }
  }
}

async function loadJobs() {
  try {
    const data = await apiJson("/api/jobs?limit=25");
    state.jobs = Array.isArray(data.jobs) ? data.jobs : [];
    renderJobHistory();
    updateGlobalActiveGuardBanner();
    checkAutoResumeBanner();
    const liveDirector = state.jobs.find(
      (j) =>
        j.job_type === "director_suggest" &&
        (j.state === "running" || j.state === "waiting_gpu") &&
        j.job_id !== window.__H3_INLINE_DIRECTOR_JOB_ID
    );
    if (!state.directorJobId && liveDirector) {
      state.directorJobId = liveDirector.job_id;
    }
    if (state.directorJobId) {
      const dJob = state.jobs.find((j) => j.job_id === state.directorJobId);
      if (dJob) syncDirectorJobState(dJob);
    }
    if (state.activeJobId) {
      const updated = state.jobs.find((j) => j.job_id === state.activeJobId);
      if (updated) renderActiveJob(updated);
    } else if (state.jobs.length > 0) {
      const live = state.jobs.find(
        (j) =>
          j.job_type !== "director_suggest" &&
          (j.state === "running" || j.state === "waiting_gpu" || (j.state === "awaiting_anchor" || j.state === "awaiting_storyboard"))
      );
      if (live) {
        renderActiveJob(live);
        if (!state.hasSyncedInitialJob) {
          state.hasSyncedInitialJob = true;
          restoreJobPrompts(live);
        }
      }
    }
  } catch {
    // Ignore transient poll errors
  }
}

async function submitJob(skipAudition, forceInterrupt = false, allowParallel = false) {
  showFormError("");
  const accounts = [...state.selectedAccounts];
  if (accounts.length === 0) {
    showFormError(`请先在左侧选择至少 1 个 ${state.mode === "pro" ? "Pro" : "Free"} 账号。`);
    return;
  }
  const sceneLock = $("sceneLockInput").value.trim();
  if (!sceneLock) {
    showFormError("请填写「主角外观与固定场景描述」，或先点击右上角示例模板。");
    $("sceneLockInput").focus();
    return;
  }

  const multiRefFiles = getSelectedRefFilesSSOT();
  const refFile = multiRefFiles.length === 1 ? multiRefFiles[0] : null;
  if (skipAudition && multiRefFiles.length !== 1) {
    showFormError("必须先选择 1 张主角定妆参考图，才能跳过试镜直接连拍全片。");
    return;
  }

  // Pre-flight check: if user selected a specific Drive account that requires manual browser action, block & guide upfront
  if (
    $("driveCacheCheck") &&
    $("driveCacheCheck").checked &&
    state.driveStatus &&
    !state.driveStatus.enabled &&
    state.driveStatus.action_required
  ) {
    const act = state.driveStatus.action_required;
    showFormError(
      `所选 Google Drive 缓存账号「${act.account}」尚未完成前置授权：${act.message}（请先在左侧点击「${act.button_label}」，或切换其他缓存账号 / 取消勾选网盘缓存）。`
    );
    if ($("driveActionBox")) $("driveActionBox").scrollIntoView({ behavior: "smooth", block: "center" });
    return;
  }

  const tiers = {};
  for (const acc of state.accounts) {
    tiers[acc.account] = acc.tier || "free";
  }

  const acts = getVisibleActInputs().map((ta) => ta.value.trim());

  const fd = new FormData();
  const compatMode = state.mode === "pro" ? "pro" : "free";
  fd.append("mode", compatMode);
  fd.append("compute_mode", state.mode);
  fd.append("accounts_json", JSON.stringify(accounts));
  fd.append("account_tiers_json", JSON.stringify(tiers));
  fd.append("gpu", state.mode === "pro" ? ($("gpuSelect").value || "L4") : "T4");
  fd.append("high_mem", state.mode === "pro" && $("highMemCheck").checked ? "true" : "false");
  fd.append("duration_sec", String(getSelectedDuration()));
  fd.append("pacing_mode", getSelectedPacingMode());
  fd.append("preset_key", $("presetSelect").value || "balanced");
  fd.append("scene_lock", sceneLock);
  fd.append("acts_json", JSON.stringify(acts));
  if (window.H3WorkbenchUx && typeof window.H3WorkbenchUx.collectActEnvs === "function") {
    const actEnvs = window.H3WorkbenchUx.collectActEnvs();
    if (actEnvs.length > 0) fd.append("act_envs_json", JSON.stringify(actEnvs));
  }
  fd.append("soundscape", $("soundscapeInput").value.trim());
  fd.append("seed", String(parseInt($("seedInput").value || "2028", 10) || 2028));
  fd.append("title", $("titleInput").value.trim());
  const isMultiRefSubmit = multiRefFiles.length >= 2;
  fd.append("skip_audition", (skipAudition || isMultiRefSubmit) ? "true" : "false");
  fd.append("wait_policy", $("waitPolicySelect").value || "balanced_15m");
  fd.append("audition_preset", ($("auditionPresetSelect") && $("auditionPresetSelect").value) || "balanced");
  fd.append("audition_mode", ($("auditionModeSelect") && $("auditionModeSelect").value) || "t2i");
  fd.append("audition_candidates", ($("auditionCandidatesSelect") && $("auditionCandidatesSelect").value) || "2");
  fd.append("use_storyboard", $("useStoryboardCheck") ? ($("useStoryboardCheck").checked ? "true" : "false") : "true");
  fd.append("auto_preview", $("autoPreviewCheck") ? ($("autoPreviewCheck").checked ? "true" : "false") : "true");
  fd.append("drive_cache", $("driveCacheCheck") ? ($("driveCacheCheck").checked ? "true" : "false") : "true");
  fd.append("drive_cache_account", ($("driveCacheAccountSelect") && $("driveCacheAccountSelect").value) || "auto");
  fd.append("drive_check_updates", $("driveCheckUpdatesCheck") ? ($("driveCheckUpdatesCheck").checked ? "true" : "false") : "true");
  if (forceInterrupt) fd.append("force_interrupt", "true");
  if (allowParallel) fd.append("allow_parallel", "true");
  if ($("goalModeCheck")) fd.append("goal_mode", $("goalModeCheck").checked ? "true" : "false");
  if ($("goalAutoAnchorCheck")) fd.append("goal_auto_anchor", $("goalAutoAnchorCheck").checked ? "true" : "false");
  if ($("goalMaxHoursSelect")) fd.append("goal_max_hours", $("goalMaxHoursSelect").value || "6");
  if ($("goalMinCcuInput")) fd.append("goal_min_ccu_guard", $("goalMinCcuInput").value || "15");
  if (state.reuseWarmJobId) fd.append("reuse_warm_job_id", state.reuseWarmJobId);
  if (isMultiRefSubmit) {
    const mrCfg =
      window.H3WorkbenchUx && typeof window.H3WorkbenchUx.getMultiRefConfig === "function"
        ? window.H3WorkbenchUx.getMultiRefConfig()
        : { mode: "chain", aspect: "auto" };
    fd.append("multi_ref_mode", mrCfg.mode || "chain");
    fd.append("multi_ref_aspect", mrCfg.aspect || "auto");
    multiRefFiles.forEach((f) => fd.append("ref_images", f));
  } else if (multiRefFiles.length === 1) {
    fd.append("ref_image", multiRefFiles[0]);
  } else if (refFile) {
    fd.append("ref_image", refFile);
  }
  const bgmFile = $("bgmAudioInput").files[0] || null;
  if (bgmFile) fd.append("bgm_audio", bgmFile);

  requestNotificationPermissionIfNeeded();
  const btnStart = $("btnStartAudition");
  const btnSkip = $("btnSkipAudition");
  btnStart.disabled = true;
  btnSkip.disabled = true;
  try {
    const res = await apiJson("/api/jobs", { method: "POST", body: fd });
    state.reuseWarmJobId = "";
    if ($("warmReuseHintBanner")) $("warmReuseHintBanner").hidden = true;
    renderActiveJob(res.job);
    await Promise.all([loadJobs(), loadAccounts(false)]);
  } catch (err) {
    if (err.status === 409 && err.data && err.data.code === "ACCOUNT_BUSY" && $("conflictDialog")) {
      openGlobalConflictDialog({
        mode: "submit",
        summary: err.message,
        conflicts: err.data.conflicts || [],
        hasAccountOverlap: err.data.has_account_overlap !== false,
        canParallelAfterRemoteStop: Boolean(err.data.can_parallel_after_remote_stop),
        skipAudition: Boolean(skipAudition),
      });
      return;
    }
    showFormError(err.message);
  } finally {
    btnStart.disabled = false;
    btnSkip.disabled = getSelectedRefFilesSSOT().length !== 1;
  }
}

function applyDrivePreferences(prefs) {
  if (!prefs || typeof prefs !== "object") return;
  state.drivePrefs = {
    drive_cache_enabled: prefs.drive_cache_enabled !== false,
    drive_cache_account: String(prefs.drive_cache_account || "auto").trim() || "auto",
    drive_cache_preferred: String(prefs.drive_cache_preferred || "auto").trim() || "auto",
    drive_check_updates: prefs.drive_check_updates !== false,
  };
  if ($("driveCacheCheck")) {
    $("driveCacheCheck").checked = state.drivePrefs.drive_cache_enabled;
    if ($("driveCacheOptions")) {
      $("driveCacheOptions").hidden = !(state.drivePrefs.drive_cache_enabled && state.driveSettingsOpen);
    }
    if ($("btnDriveSettingsToggle")) {
      $("btnDriveSettingsToggle").disabled = !state.drivePrefs.drive_cache_enabled;
      $("btnDriveSettingsToggle").setAttribute(
        "aria-expanded",
        state.drivePrefs.drive_cache_enabled && state.driveSettingsOpen ? "true" : "false"
      );
    }
  }
  if ($("driveCheckUpdatesCheck")) {
    $("driveCheckUpdatesCheck").checked = state.drivePrefs.drive_check_updates;
  }
  syncDriveAccountOptions();
}

async function saveDrivePreferences() {
  const payload = {
    drive_cache_enabled: $("driveCacheCheck") ? Boolean($("driveCacheCheck").checked) : true,
    drive_cache_account: ($("driveCacheAccountSelect") && $("driveCacheAccountSelect").value) || "auto",
    drive_check_updates: $("driveCheckUpdatesCheck") ? Boolean($("driveCheckUpdatesCheck").checked) : true,
  };
  try {
    const res = await apiJson("/api/drive/preferences", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (res && res.drive_preferences) {
      state.drivePrefs = res.drive_preferences;
    }
  } catch {
    // Non-fatal persistence retry on next change or job submit
  }
}

function syncDriveAccountOptions() {
  const sel = $("driveCacheAccountSelect");
  if (!sel) return;
  const savedAcct = state.drivePrefs && state.drivePrefs.drive_cache_account ? state.drivePrefs.drive_cache_account : "";
  const prev = (!state.driveAccountDirty && savedAcct) ? savedAcct : (sel.value || savedAcct || "auto");
  sel.replaceChildren();
  const autoOpt = document.createElement("option");
  autoOpt.value = "auto";
  autoOpt.textContent = "自动选择已就绪的大空间网盘账号";
  sel.appendChild(autoOpt);
  for (const acc of state.accounts) {
    const opt = document.createElement("option");
    opt.value = acc.account;
    opt.textContent = `${acc.account} (${String(acc.tier || "free").toUpperCase()})`;
    sel.appendChild(opt);
  }
  const hasPrev = [...sel.options].some((o) => o.value === prev);
  sel.value = hasPrev ? prev : "auto";
}

async function openGoogleConsoleUrl(url) {
  if (!url) return;
  try {
    await apiJson("/api/system/open-url", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url }),
    });
  } catch {
    window.open(url, "_blank", "noopener,noreferrer");
  }
}

async function loadDriveStatus(autoEnable = false) {
  const hint = $("driveCacheStatusHint");
  const sel = $("driveCacheAccountSelect");
  const actBox = $("driveActionBox");
  const actText = $("driveActionText");
  const btnOpen = $("btnDriveOpenUrl");
  const btnEn = $("btnDriveEnableUrl");
  const btnRecheck = $("btnDriveRecheck");
  if (!hint) return;
  const acct = (sel && sel.value) || "auto";
  hint.style.color = "";
  hint.textContent = autoEnable ? "正在尝试启用 Google Drive API 并检测..." : "正在检测网盘缓存状态...";
  if (btnRecheck) btnRecheck.disabled = true;
  try {
    const res = await apiJson(
      `/api/drive/status?account=${encodeURIComponent(acct)}&auto_enable=${autoEnable ? "true" : "false"}`
    );
    state.driveStatus = res || null;
    const action = (res && (res.action_required || res.preferred_action)) || null;
    if (res && res.enabled) {
      const shortAcct = String(res.account || "").replace(/@gmail\.com$/i, "");
      const freeTxt = res.storage_free_gb ? ` ${res.storage_free_gb}GB` : "";
      const tier = res.storage_tier || (res.allow_ckpt_cache === false ? "checkpoint_only" : "full_cache");
      if (tier === "checkpoint_only") {
        hint.style.color = "var(--pro-fg)";
        hint.textContent = `☁️ 断点:${shortAcct}${freeTxt}`;
        hint.title = `轻量断点模式：${res.account}（剩余 ${res.storage_free_gb || "?"} GB，<60GB 仅备份分幕断点）`;
      } else {
        hint.style.color = "var(--free-fg)";
        hint.textContent = `☁️ 缓存:${shortAcct}${freeTxt}`;
        hint.title = `完整缓存就绪：${res.account}（剩余 ${res.storage_free_gb || "?"} GB · 模型缓存 + 分幕断点）`;
      }
    } else {
      hint.style.color = "var(--pro-fg)";
      hint.textContent = "⚠️ 网盘未就绪";
      hint.title = `当前未就绪：${(res && res.reason) || "请按下方引导完成启用"}`;
    }
    if (actBox && action && action.url) {
      const prefix = res && res.enabled ? `当前暂由 ${res.account} 兜底；优先账号提示：` : "";
      if (actText) actText.textContent = `${prefix}${action.message || ""}`;
      if (btnOpen) {
        btnOpen.textContent = action.button_label || "打开浏览器完成授权";
        btnOpen.setAttribute("data-url", action.url);
      }
      if (btnEn) {
        if (action.enable_url) {
          btnEn.hidden = false;
          btnEn.setAttribute("data-url", action.enable_url);
        } else {
          btnEn.hidden = true;
          btnEn.removeAttribute("data-url");
        }
      }
      actBox.hidden = false;
    } else if (actBox) {
      actBox.hidden = true;
    }
  } catch (err) {
    hint.textContent = `Drive 状态检测跳过：${err.message}`;
    if (actBox) actBox.hidden = true;
  } finally {
    if (btnRecheck) btnRecheck.disabled = false;
  }
}

function openInterrupt412Dialog(accounts412) {
  const cDlg = $("conflictDialog");
  if (!cDlg || !accounts412 || accounts412.length === 0) return;
  state.conflictMode = "interrupt_412";
  if ($("conflictDialogTitle")) {
    $("conflictDialogTitle").textContent = "检测到远端 Colab 实例上限 (HTTP 412)";
  }
  if ($("btnConflictParallel")) $("btnConflictParallel").hidden = true;
  if ($("btnConflictConfirm")) $("btnConflictConfirm").textContent = "打断已有实例并立即重试";
  $("conflictDialogSummary").textContent =
    `账号 ${accounts412.join(", ")} 触发 HTTP 412（已达同时活跃 Colab 运行时上限），继续盲等不会释放。是否同意打断这些账号的已有实例并立即重试？`;
  const listEl = $("conflictDialogList");
  listEl.replaceChildren();
  for (const a of accounts412) {
    const line = document.createElement("div");
    line.textContent = `• [${a}] 已有运行中的远端 Colab 实例（HTTP 412）`;
    listEl.appendChild(line);
  }
  cDlg.showModal();
}

function requestNotificationPermissionIfNeeded() {
  if ("Notification" in window && Notification.permission === "default") {
    try {
      const p = Notification.requestPermission();
      if (p && typeof p.catch === "function") p.catch(() => {});
    } catch {}
  }
}

function checkSingleBeatGuard() {
  const warnEl = $("singleBeatWarn");
  if (!warnEl) return;
  const pacing = ($("pacingModeSelect") && $("pacingModeSelect").value) || "narrative";
  const dur = typeof getSelectedDuration === "function" ? getSelectedDuration() : 15;
  if (pacing !== "narrative" || dur < 15) {
    warnEl.hidden = true;
    return;
  }
  let hasSingle = false;
  for (let i = 1; i <= 4; i++) {
    const box = document.querySelector(`.act-field[data-act="${i}"]`);
    const ta = $(`act${i}Input`);
    if (box && !box.hidden && ta) {
      const v = (ta.value || "").trim();
      if (v.length >= 6 && !v.includes("||")) {
        hasSingle = true;
        break;
      }
    }
  }
  warnEl.hidden = !hasSingle;
}

function syncSimpleAutoFinishFromGoal() {
  const simpleAuto = $("simpleAutoFinishCheck");
  const autoOn = Boolean(
    $("goalModeCheck") && $("goalModeCheck").checked &&
    $("goalAutoAnchorCheck") && $("goalAutoAnchorCheck").checked
  );
  if (simpleAuto) {
    simpleAuto.checked = autoOn;
  }
  if (typeof window._syncStartLabel === "function") window._syncStartLabel();
}

function syncScenarioCards() {
  const cards = document.querySelectorAll("#scenarioCards .scenario-card");
  if (!cards.length) return;
  const isRemixActive = Boolean(document.querySelector('.workbench-tab.active[data-tab="remix"]'));
  const dur = typeof getSelectedDuration === "function" ? getSelectedDuration() : 15;
  const pacing = ($("pacingModeSelect") && $("pacingModeSelect").value) || "narrative";
  let activeSc = "";
  if (isRemixActive) {
    activeSc = "remix";
  } else if (dur >= 30 && pacing === "fast_cut") {
    activeSc = "drama_fast";
  } else if (pacing === "narrative" || dur <= 15) {
    activeSc = "continuous";
  }
  cards.forEach((c) => {
    c.classList.toggle("active", c.getAttribute("data-scenario") === activeSc);
  });
}

function renderRemixFrames(frames) {
  const list = Array.isArray(frames) ? frames : (state.remixExtractedFrames || []);
  const grid = $("remixFramesGrid");
  const submitRow = $("remixSubmitRow");
  if (grid) {
    grid.replaceChildren();
    list.forEach((fr, idx) => {
      const card = document.createElement("div");
      card.className = "remix-frame-card";

      const title = document.createElement("div");
      title.className = "remix-frame-title";
      title.textContent = `关键帧 #${fr.index}（${fr.timestamp}s）`;

      const img = document.createElement("img");
      img.className = "remix-frame-img";
      img.src = String(fr.url || "");
      img.alt = `关键帧 ${fr.index}`;

      const actions = document.createElement("div");
      actions.className = "remix-frame-actions";

      const dlLink = document.createElement("a");
      dlLink.className = "btn xs";
      dlLink.href = `${String(fr.url || "")}?download=1`;
      dlLink.setAttribute("download", "");
      dlLink.textContent = "下载原帧";

      const replaceLbl = document.createElement("label");
      replaceLbl.className = "hint";
      replaceLbl.style.margin = "0";
      replaceLbl.textContent = "替换新主角图：";

      const replaceInput = document.createElement("input");
      replaceInput.type = "file";
      replaceInput.id = `remixReplace${idx + 1}`;
      replaceInput.accept = "image/png,image/jpeg,image/webp";
      replaceLbl.appendChild(replaceInput);

      actions.appendChild(dlLink);
      actions.appendChild(replaceLbl);

      card.appendChild(title);
      card.appendChild(img);
      card.appendChild(actions);
      grid.appendChild(card);
    });
    grid.hidden = list.length === 0;
  }
  if ($("remixFramesEmpty")) $("remixFramesEmpty").hidden = list.length > 0;
  if (submitRow) submitRow.hidden = list.length < 2;
}

function wireEvents() {
  document.querySelectorAll('input[name="compute_mode"]').forEach((r) => {
    r.addEventListener("change", () => {
      if (r.checked) {
        state.mode = r.value;
        renderModeControls();
      }
    });
  });

  $("gpuSelect").addEventListener("change", () => {
    syncProHighMemHint();
    syncPresetOptionLabels();
    updateEtaBadge();
    markSpecFormEditedByUser();
  });
  if ($("highMemCheck")) {
    $("highMemCheck").addEventListener("change", () => {
      syncProHighMemHint();
      syncPresetOptionLabels();
      updateEtaBadge();
      markSpecFormEditedByUser();
    });
  }
  $("presetSelect").addEventListener("change", () => {
    renderPresetTierCards();
    updateEtaBadge();
    markSpecFormEditedByUser();
    checkHallucinationWarning();
  });
  if ($("btnHybridHandoffL4")) {
    $("btnHybridHandoffL4").addEventListener("click", () => {
      if (!state.activeJobId) return;
      triggerHybridHandoffPro(state.activeJobId, {
        targetGpu: "l4",
        autoStart: true,
        triggerBtn: $("btnHybridHandoffL4"),
      });
    });
  }
  if ($("btnHybridReuseAnchorPro")) {
    $("btnHybridReuseAnchorPro").addEventListener("click", () => {
      if (!state.activeJobId) return;
      const reuseId = ($("hybridReuseAnchorSelect") && $("hybridReuseAnchorSelect").value) || state.activeJobId;
      triggerHybridHandoffPro(state.activeJobId, {
        targetGpu: "l4",
        reuseAnchorJobId: reuseId,
        autoStart: true,
        triggerBtn: $("btnHybridReuseAnchorPro"),
      });
    });
  }
  if ($("auditionPresetSelect")) {
    $("auditionPresetSelect").addEventListener("change", () => {
      updateEtaBadge();
      markSpecFormEditedByUser();
    });
  }
  if ($("driveCacheCheck") && $("driveCacheOptions")) {
    $("driveCacheCheck").addEventListener("change", () => {
      const enabled = $("driveCacheCheck").checked;
      if (!enabled) state.driveSettingsOpen = false;
      $("driveCacheOptions").hidden = !(enabled && state.driveSettingsOpen);
      if ($("btnDriveSettingsToggle")) {
        $("btnDriveSettingsToggle").disabled = !enabled;
        $("btnDriveSettingsToggle").setAttribute("aria-expanded", enabled && state.driveSettingsOpen ? "true" : "false");
      }
      saveDrivePreferences();
    });
  }
  if ($("btnDriveSettingsToggle") && $("driveCacheOptions")) {
    $("btnDriveSettingsToggle").addEventListener("click", () => {
      if ($("driveCacheCheck") && !$("driveCacheCheck").checked) return;
      state.driveSettingsOpen = !state.driveSettingsOpen;
      $("driveCacheOptions").hidden = !state.driveSettingsOpen;
      $("btnDriveSettingsToggle").setAttribute("aria-expanded", state.driveSettingsOpen ? "true" : "false");
    });
  }
  if ($("driveCacheAccountSelect")) {
    $("driveCacheAccountSelect").addEventListener("change", () => {
      state.driveAccountDirty = true;
      saveDrivePreferences();
      loadDriveStatus(false);
    });
  }
  if ($("driveCheckUpdatesCheck")) {
    $("driveCheckUpdatesCheck").addEventListener("change", () => {
      saveDrivePreferences();
    });
  }
  if ($("btnDriveOpenUrl")) {
    $("btnDriveOpenUrl").addEventListener("click", () => {
      openGoogleConsoleUrl($("btnDriveOpenUrl").getAttribute("data-url"));
    });
  }
  if ($("btnDriveEnableUrl")) {
    $("btnDriveEnableUrl").addEventListener("click", () => {
      openGoogleConsoleUrl($("btnDriveEnableUrl").getAttribute("data-url"));
    });
  }
  if ($("btnDriveRecheck")) {
    $("btnDriveRecheck").addEventListener("click", () => {
      const sel = $("driveCacheAccountSelect");
      const act = state.driveStatus && (state.driveStatus.action_required || state.driveStatus.preferred_action);
      if (sel && act && act.account && sel.value === "auto") {
        // Re-check with auto_enable=true so preferred account is enabled and promoted immediately
        loadDriveStatus(true);
      } else {
        loadDriveStatus(true);
      }
    });
  }
  document.querySelectorAll(".workbench-tab").forEach((tabBtn) => {
    tabBtn.addEventListener("click", () => {
      switchWorkbenchTab(tabBtn.getAttribute("data-tab") || "script");
      syncScenarioCards();
    });
  });

  document.querySelectorAll(".aspect-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.directorAspect = btn.getAttribute("data-aspect") || "auto";
      document.querySelectorAll(".aspect-btn").forEach((b) => {
        b.classList.toggle("active", b === btn);
      });
    });
  });

  if ($("actsGrid")) {
    $("actsGrid").addEventListener("click", (e) => {
      const btn = e.target && e.target.closest ? e.target.closest(".act-raw-toggle") : null;
      if (!btn) return;
      const idx = parseInt(btn.getAttribute("data-act") || "0", 10);
      if (!idx) return;
      if (state.actRawMode.has(idx)) {
        state.actRawMode.delete(idx);
      } else {
        state.actRawMode.add(idx);
      }
      updateActVisibility();
    });
  }

  document.querySelectorAll('input[name="duration_sec"]').forEach((r) => {
    r.addEventListener("change", () => {
      maybeBackfillTemplateActsOnExpand();
      updateActVisibility();
      checkHallucinationWarning();
      markSpecFormEditedByUser();
    });
  });

  if ($("pacingModeSelect")) {
    $("pacingModeSelect").addEventListener("change", () => {
      maybeBackfillTemplateActsOnExpand();
      updateActVisibility();
      checkHallucinationWarning();
      markSpecFormEditedByUser();
    });
  }

  document.querySelectorAll(".tpl-btn").forEach((btn) => {
    btn.addEventListener("click", () => applyTemplate(btn.getAttribute("data-tpl")));
  });

  if ($("btnSplitBeats")) {
    $("btnSplitBeats").addEventListener("click", autoSplitBeatsForVisibleActs);
  }

  ["sceneLockInput", "act1Input", "act2Input", "act3Input", "act4Input"].forEach((id) => {
    const el = $(id);
    if (!el) return;
    el.addEventListener("input", () => {
      autoResizeTextarea(el);
      markDirectorScriptDirtyIfWaiting();
      checkHallucinationWarning();
    });
  });
  ["directorIdeaInput", "remixAct1Input", "remixAct2Input"].forEach((id) => {
    const el = $(id);
    if (!el) return;
    el.addEventListener("input", () => autoResizeTextarea(el));
  });
  if ($("soundscapeInput")) {
    $("soundscapeInput").addEventListener("input", markDirectorScriptDirtyIfWaiting);
  }
  if ($("btnApplyDirectorResult")) {
    $("btnApplyDirectorResult").addEventListener("click", () => {
      if (state.pendingDirectorResult && state.pendingDirectorResult.result) {
        applyDirectorResultToForm(state.pendingDirectorResult.result, state.pendingDirectorResult.jobId);
        switchWorkbenchTab("script");
      }
    });
  }
  if ($("btnDirectorApplyAndEdit")) {
    $("btnDirectorApplyAndEdit").addEventListener("click", () => {
      const src = state.pendingDirectorResult || state.lastDirectorPreview;
      if (src && src.result) {
        applyDirectorResultToForm(src.result, src.jobId || "");
      }
      switchWorkbenchTab("script");
    });
  }
  if ($("btnCancelDirector")) {
    $("btnCancelDirector").addEventListener("click", async () => {
      if (!state.directorJobId) return;
      const cancelBtn = $("btnCancelDirector");
      cancelBtn.disabled = true;
      try {
        await apiJson(`/api/jobs/${encodeURIComponent(state.directorJobId)}/cancel`, { method: "POST" });
        await loadJobs();
      } catch (err) {
        showFormError(`停止 AI 导演任务失败：${err.message}`);
      } finally {
        cancelBtn.disabled = false;
      }
    });
  }
  if ($("btnDirectorSuggest")) {
    $("btnDirectorSuggest").addEventListener("click", async () => {
      const btn = $("btnDirectorSuggest");
      if (btn.disabled) return;
      const hintEl = $("directorHint");
      const applyBtn = $("btnApplyDirectorResult");
      const rawIdea = (($("directorIdeaInput") && $("directorIdeaInput").value) || "").trim();
      if (!rawIdea) {
        showFormError("请先在「0-CCU AI 导演」中输入创意梗概或剧情想法。");
        if ($("directorIdeaInput")) $("directorIdeaInput").focus();
        return;
      }
      const aspectPrefix =
        state.directorAspect === "9:16"
          ? "[画幅方向: 9:16 竖屏构图，优先居中竖向景别] "
          : state.directorAspect === "16:9"
            ? "[画幅方向: 16:9 横屏电影构图，宽银幕景别] "
            : "";
      const idea =
        aspectPrefix && !rawIdea.includes(state.directorAspect)
          ? `${aspectPrefix}${rawIdea}`
          : rawIdea;
      showFormError("");
      const dur = getSelectedDuration();
      const pacingMode = getSelectedPacingMode();
      const modelKey = ($("directorModelSelect") && $("directorModelSelect").value) || "qwen3_4b_abliterated";
      const existingSceneLock = (($("sceneLockInput") && $("sceneLockInput").value) || "").trim();
      const driveCache = $("driveCacheCheck") ? $("driveCacheCheck").checked : true;
      const driveAcct = ($("driveCacheAccountSelect") && $("driveCacheAccountSelect").value) || "auto";
      const driveCheckUpd = $("driveCheckUpdatesCheck") ? $("driveCheckUpdatesCheck").checked : true;

      state.directorScriptDirty = false;
      state.pendingDirectorResult = null;
      if (applyBtn) applyBtn.hidden = true;
      btn.disabled = true;
      if (hintEl) hintEl.textContent = `正在调度闲置 Free CPU（0-CCU）生成 ${dur}s / ${pacingMode} 分镜剧本...`;
      try {
        const res = await apiJson("/api/director/suggest", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            idea,
            duration_sec: dur,
            pacing_mode: pacingMode,
            model_key: modelKey,
            free_account: "auto",
            existing_scene_lock: existingSceneLock,
            drive_cache: Boolean(driveCache),
            drive_cache_account: driveAcct,
            drive_check_updates: Boolean(driveCheckUpd),
          }),
        });
        state.directorJobId = (res.job && res.job.job_id) || "";
        state.directorAppliedJobId = "";
        if (hintEl) hintEl.textContent = `已启动 0-CCU CPU 导演任务：${state.directorJobId}，推理完成后将自动回填（不干扰主任务预览区）...`;
        if (res.job) {
          syncDirectorJobState(res.job);
        }
        await loadJobs();
      } catch (err) {
        btn.disabled = false;
        if (hintEl) hintEl.textContent = `AI 导演启动失败：${err.message}`;
        showFormError(`0-CCU AI 导演启动失败：${err.message}`);
      }
    });
  }

  $("refImageInput").addEventListener("change", updateUploadControls);
  $("bgmAudioInput").addEventListener("change", updateUploadControls);
  $("btnClearRef").addEventListener("click", () => {
    $("refImageInput").value = "";
    updateUploadControls();
  });
  $("btnClearBgm").addEventListener("click", () => {
    $("bgmAudioInput").value = "";
    updateUploadControls();
  });

  $("jobForm").addEventListener("submit", (e) => {
    e.preventDefault();
    submitJob(false);
  });
  $("btnSkipAudition").addEventListener("click", () => submitJob(true));

  $("btnContinueProduction").addEventListener("click", async () => {
    if (!state.activeJobId) return;
    const picked = document.querySelector('input[name="anchor_choice"]:checked');
    const choice = picked ? picked.value : "cand_2";
    const btn = $("btnContinueProduction");
    btn.disabled = true;
    try {
      const res = await apiJson(`/api/jobs/${encodeURIComponent(state.activeJobId)}/continue`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ anchor_choice: choice, generate_storyboard: false }),
      });
      renderActiveJob(res.job);
    } catch (err) {
      showFormError(`启动第 2 步连拍失败: ${err.message}`);
    } finally {
      btn.disabled = false;
    }
  });

  $("btnCancelJob").addEventListener("click", async () => {
    if (!state.activeJobId) return;
    await apiJson(`/api/jobs/${encodeURIComponent(state.activeJobId)}/cancel`, { method: "POST" });
    await loadJobs();
  });

  $("btnRetryGpuNow").addEventListener("click", async () => {
    if (!state.activeJobId) return;
    const btn = $("btnRetryGpuNow");
    btn.disabled = true;
    try {
      await apiJson(`/api/jobs/${encodeURIComponent(state.activeJobId)}/retry-now`, { method: "POST" });
    } catch (err) {
      showFormError(err.message);
    } finally {
      window.setTimeout(() => { btn.disabled = false; }, 1000);
    }
  });

  if ($("btnInterrupt412Retry")) {
    $("btnInterrupt412Retry").addEventListener("click", () => {
      const b412 = (state.activeJob && state.activeJob.gpu_wait && state.activeJob.gpu_wait.blocked_412_accounts) || [];
      if (b412.length > 0) openInterrupt412Dialog(b412);
    });
  }

  if ($("autoPreviewCheck")) {
    $("autoPreviewCheck").addEventListener("change", async () => {
      if (!state.activeJobId) return;
      try {
        await apiJson(`/api/jobs/${encodeURIComponent(state.activeJobId)}/preview-mode`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ auto_preview: $("autoPreviewCheck").checked }),
        });
      } catch (err) {
        showFormError(err.message);
      }
    });
  }

  if ($("btnPreviewNow")) {
    $("btnPreviewNow").addEventListener("click", async () => {
      if (!state.activeJobId) return;
      const btn = $("btnPreviewNow");
      const hint = $("livePreviewHint");
      btn.disabled = true;
      if (hint) hint.textContent = "正在从云端拉取最新去噪预览帧...";
      try {
        const res = await apiJson(`/api/jobs/${encodeURIComponent(state.activeJobId)}/preview-now`, { method: "POST" });
        if (res.ok && (res.url || (Array.isArray(res.frames) && res.frames.length))) {
          const fetchedFrames = Array.isArray(res.frames) && res.frames.length ? res.frames : [res.url];
          renderLivePreviewCarousel(fetchedFrames, res.updated_at || "刚刚");
        } else if (hint) {
          hint.textContent = res.message || "暂无可预览画面";
        }
      } catch (err) {
        if (hint) hint.textContent = `抓取失败：${err.message}`;
      } finally {
        window.setTimeout(() => { btn.disabled = false; }, 1500);
      }
    });
  }

  $("btnReleaseRuntime").addEventListener("click", async () => {
    if (!state.activeJobId) return;
    await apiJson(`/api/jobs/${encodeURIComponent(state.activeJobId)}/release`, { method: "POST" });
    await loadJobs();
    await loadAccounts(true);
  });

  if ($("btnReleaseWarmLease")) {
    $("btnReleaseWarmLease").addEventListener("click", async () => {
      if (!state.activeJobId) return;
      const btn = $("btnReleaseWarmLease");
      btn.disabled = true;
      try {
        await apiJson(`/api/jobs/${encodeURIComponent(state.activeJobId)}/release`, { method: "POST" });
        if (state.reuseWarmJobId === state.activeJobId) {
          state.reuseWarmJobId = "";
          if ($("warmReuseHintBanner")) $("warmReuseHintBanner").hidden = true;
        }
        await loadJobs();
        await loadAccounts(true);
      } catch (err) {
        showFormError(`释放热机失败：${err.message}`);
      } finally {
        btn.disabled = false;
      }
    });
  }

  if ($("btnReuseWarmLease")) {
    $("btnReuseWarmLease").addEventListener("click", () => {
      const job = state.activeJob;
      if (!job || !job.warm_lease || !job.warm_lease.active) return;
      const wl = job.warm_lease;
      state.reuseWarmJobId = job.job_id;
      if ($("modePro")) {
        $("modePro").checked = true;
        state.mode = "pro";
        renderModeControls();
      }
      if ($("gpuSelect") && wl.gpu) $("gpuSelect").value = wl.gpu;
      if ($("highMemCheck")) $("highMemCheck").checked = Boolean(wl.high_mem);
      if (wl.account) {
        state.selectedAccounts = new Set([wl.account]);
        renderAccountList();
      }
      const hint = $("warmReuseHintBanner");
      if (hint) {
        hint.hidden = false;
        hint.textContent = `🔥 已锁定复用 Pro 热机（${wl.account} · ${wl.gpu} · 来自任务 ${job.job_id}），修改剧本后提交将跳过冷启动与模型下载！`;
      }
      if ($("sceneLockInput")) {
        $("sceneLockInput").scrollIntoView({ behavior: "smooth", block: "center" });
        $("sceneLockInput").focus();
      }
    });
  }

  if ($("btnDrivePrewarm")) {
    $("btnDrivePrewarm").addEventListener("click", async () => {
      const btn = $("btnDrivePrewarm");
      const stEl = $("drivePrewarmStatus");
      const targetGpu = state.mode === "pro" ? (($("gpuSelect") && $("gpuSelect").value) || "A100") : "T4";
      const targetPreset = ($("presetSelect") && $("presetSelect").value) || "quality_480p";
      const auditionPreset = ($("auditionPresetSelect") && $("auditionPresetSelect").value) || "balanced";
      const targetHm = state.mode === "pro" && $("highMemCheck") && $("highMemCheck").checked;
      const driveAcct = ($("driveCacheAccountSelect") && $("driveCacheAccountSelect").value) || "auto";
      const checkUpd = $("driveCheckUpdatesCheck") ? $("driveCheckUpdatesCheck").checked : true;
      btn.disabled = true;
      if (stEl) {
        stEl.hidden = false;
        stEl.textContent = `正在调度空闲 Free CPU 预热 ${targetGpu} / ${targetPreset}（含试镜 + 正片完整权重）...`;
      }
      try {
        const res = await apiJson("/api/drive/prewarm", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            target_preset: targetPreset,
            target_gpu: targetGpu,
            audition_preset: auditionPreset,
            high_mem: Boolean(targetHm),
            drive_cache_account: driveAcct,
            drive_check_updates: Boolean(checkUpd),
          }),
        });
        if (stEl) stEl.textContent = `已启动 0-CCU 预热任务：${res.job.job_id}`;
        renderActiveJob(res.job);
        await loadJobs();
      } catch (err) {
        if (stEl) stEl.textContent = `预热启动失败：${err.message}`;
        showFormError(`0-CCU 预热启动失败：${err.message}`);
      } finally {
        btn.disabled = false;
      }
    });
  }

  if ($("btnRemixExtract")) {
    $("btnRemixExtract").addEventListener("click", async () => {
      const fileInput = $("remixVideoInput");
      const stEl = $("remixExtractStatus");
      const vid = fileInput && fileInput.files && fileInput.files[0];
      if (!vid) {
        showFormError("请先选择要二创的源视频文件（MP4/WebM/MOV）。");
        return;
      }
      const btn = $("btnRemixExtract");
      btn.disabled = true;
      if (stEl) stEl.textContent = "正在提取 3 张关键帧...";
      try {
        const fd = new FormData();
        fd.append("source_video", vid);
        fd.append("count", "3");
        const res = await apiJson("/api/remix/extract-frames", { method: "POST", body: fd });
        state.remixStagingId = res.staging_id || "";
        state.remixExtractedFrames = Array.isArray(res.frames) ? res.frames : [];
        if (stEl) stEl.textContent = `已提取 ${state.remixExtractedFrames.length} 帧（源时长 ${res.duration_sec}s），可按需替换任意主角帧`;
        renderRemixFrames(state.remixExtractedFrames);
      } catch (err) {
        if (stEl) stEl.textContent = `提取失败：${err.message}`;
        showFormError(`提取关键帧失败：${err.message}`);
      } finally {
        btn.disabled = false;
      }
    });
  }

  async function submitRemixJob(forceInterrupt = false, allowParallel = false) {
    showFormError("");
    const accounts = [...state.selectedAccounts];
    if (accounts.length === 0) {
      showFormError(`请先在左侧选择至少 1 个 ${state.mode === "pro" ? "Pro" : "Free"} 账号。`);
      return;
    }
    if (!state.remixStagingId) {
      showFormError("请先完成第 1 步：上传源视频并提取 3 张原始关键帧。");
      return;
    }
    const sceneLock = ($("sceneLockInput").value || "").trim() || "Smooth cinematic remix transition preserving character identity and lighting.";
    const tiers = {};
    for (const acc of state.accounts) tiers[acc.account] = acc.tier || "free";
    const rAct1 = ($("remixAct1Input") && $("remixAct1Input").value.trim()) || $("act1Input").value.trim();
    const rAct2 = ($("remixAct2Input") && $("remixAct2Input").value.trim()) || $("act2Input").value.trim();
    const rSound = ($("remixSoundscapeInput") && $("remixSoundscapeInput").value.trim()) || $("soundscapeInput").value.trim();
    const acts = [
      rAct1 || "Smoothly bridge from keyframe 1 to keyframe 2 with natural motion.",
      rAct2 || "Smoothly bridge from keyframe 2 to keyframe 3 with coherent staging.",
    ];
    const fd = new FormData();
    const compatMode = state.mode === "pro" ? "pro" : "free";
    fd.append("job_type", "remix");
    fd.append("remix_staging_id", state.remixStagingId);
    fd.append("mode", compatMode);
    fd.append("compute_mode", state.mode);
    fd.append("accounts_json", JSON.stringify(accounts));
    fd.append("account_tiers_json", JSON.stringify(tiers));
    fd.append("gpu", state.mode === "pro" ? ($("gpuSelect").value || "L4") : "T4");
    fd.append("high_mem", state.mode === "pro" && $("highMemCheck").checked ? "true" : "false");
    fd.append("duration_sec", "15");
    fd.append("preset_key", $("presetSelect").value || "balanced");
    fd.append("scene_lock", sceneLock);
    fd.append("acts_json", JSON.stringify(acts));
    fd.append("soundscape", rSound);
    fd.append("seed", String(parseInt($("seedInput").value || "2028", 10) || 2028));
    fd.append("title", ($("titleInput").value || "").trim() || "remix_bridge");
    fd.append("skip_audition", "true");
    fd.append("wait_policy", ($("waitPolicySelect") && $("waitPolicySelect").value) || "balanced_15m");
    fd.append("auto_preview", $("autoPreviewCheck") ? ($("autoPreviewCheck").checked ? "true" : "false") : "true");
    fd.append("drive_cache", $("driveCacheCheck") ? ($("driveCacheCheck").checked ? "true" : "false") : "true");
    fd.append("drive_cache_account", ($("driveCacheAccountSelect") && $("driveCacheAccountSelect").value) || "auto");
    fd.append("drive_check_updates", $("driveCheckUpdatesCheck") ? ($("driveCheckUpdatesCheck").checked ? "true" : "false") : "true");
    if (forceInterrupt) fd.append("force_interrupt", "true");
    if (allowParallel) fd.append("allow_parallel", "true");
    if ($("goalModeCheck")) fd.append("goal_mode", $("goalModeCheck").checked ? "true" : "false");
    if ($("goalAutoAnchorCheck")) fd.append("goal_auto_anchor", $("goalAutoAnchorCheck").checked ? "true" : "false");
    if ($("goalMaxHoursSelect")) fd.append("goal_max_hours", $("goalMaxHoursSelect").value || "6");
    if ($("goalMinCcuInput")) fd.append("goal_min_ccu_guard", $("goalMinCcuInput").value || "15");
    if (state.reuseWarmJobId) fd.append("reuse_warm_job_id", state.reuseWarmJobId);
    const bgmFile = $("bgmAudioInput").files[0] || null;
    if (bgmFile) fd.append("bgm_audio", bgmFile);
    for (let i = 1; i <= 3; i++) {
      const inp = $(`remixReplace${i}`);
      if (inp && inp.files && inp.files[0]) {
        fd.append(`remix_frame_${i}`, inp.files[0]);
      }
    }
    requestNotificationPermissionIfNeeded();
    const btn = $("btnStartRemix");
    btn.disabled = true;
    try {
      const res = await apiJson("/api/jobs", { method: "POST", body: fd });
      state.reuseWarmJobId = "";
      if ($("warmReuseHintBanner")) $("warmReuseHintBanner").hidden = true;
      renderActiveJob(res.job);
      await Promise.all([loadJobs(), loadAccounts(false)]);
    } catch (err) {
      if (err.status === 409 && err.data && err.data.code === "ACCOUNT_BUSY" && $("conflictDialog")) {
        openGlobalConflictDialog({
          mode: "remix",
          summary: err.message,
          conflicts: err.data.conflicts || [],
          hasAccountOverlap: err.data.has_account_overlap !== false,
          canParallelAfterRemoteStop: Boolean(err.data.can_parallel_after_remote_stop),
        });
        return;
      }
      showFormError(`启动 Remix 任务失败：${err.message}`);
    } finally {
      btn.disabled = false;
    }
  }
  if ($("btnStartRemix")) {
    $("btnStartRemix").addEventListener("click", () => submitRemixJob(false, false));
  }

  $("btnResumeBanner").addEventListener("click", () => {
    const jid = $("btnResumeBanner").getAttribute("data-job-id");
    if (jid) resumeJobById(jid);
  });

  $("btnOpenOutputs").addEventListener("click", () => {
    apiJson("/api/system/open-folder", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({}),
    }).catch((err) => showFormError(err.message));
  });

  $("btnOpenJobFolder").addEventListener("click", () => {
    if (!state.activeJob || !state.activeJob.final_output) return;
    apiJson("/api/system/open-folder", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path: state.activeJob.final_output.path }),
    }).catch((err) => showFormError(err.message));
  });

  $("btnRefreshAccounts").addEventListener("click", () => loadAccounts(true));
  if ($("btnPoolRefresh")) {
    $("btnPoolRefresh").addEventListener("click", () => loadAccounts(true));
  }
  $("btnRefreshJobs").addEventListener("click", loadJobs);

  $("btnShutdown").addEventListener("click", async () => {
    try {
      await apiJson("/api/system/shutdown", { method: "POST" });
    } catch {
      // Server exits cleanly
    }
    window.close();
  });

  // Account Login Dialog
  const dlg = $("loginDialog");
  dlg.addEventListener("close", () => {
    dlg.returnValue = "";
  });

  const cDlg = $("conflictDialog");
  if (cDlg) {
    cDlg.addEventListener("close", () => {
      cDlg.returnValue = "";
    });
    $("btnConflictCancel").addEventListener("click", () => {
      cDlg.close("cancel");
    });
    if ($("btnConflictParallel")) {
      $("btnConflictParallel").addEventListener("click", async () => {
        cDlg.close("parallel");
        const stopRemoteOnly = Boolean(state.conflictParallelNeedsRemoteStop);
        if (state.conflictMode === "resume" && state.pendingResumeJobId) {
          await resumeJobById(state.pendingResumeJobId, stopRemoteOnly, true, {
            preserveJobConfig: Boolean(state.pendingResumePreserveConfig),
          });
          return;
        }
        if (state.conflictMode === "remix") {
          await submitRemixJob(stopRemoteOnly, true);
          return;
        }
        await submitJob(state.pendingSkipAudition, stopRemoteOnly, true);
      });
    }
    $("btnConflictConfirm").addEventListener("click", async () => {
      cDlg.close("confirm");
      if (state.conflictMode === "interrupt_412") {
        if (!state.activeJobId) return;
        try {
          await apiJson(`/api/jobs/${encodeURIComponent(state.activeJobId)}/retry-now`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ force_interrupt_412: true }),
          });
          await Promise.all([loadJobs(), loadAccounts(false)]);
        } catch (err) {
          showFormError(`打断已有实例失败: ${err.message}`);
        }
        return;
      }
      if (state.conflictMode === "resume" && state.pendingResumeJobId) {
        await resumeJobById(state.pendingResumeJobId, true, false, {
          preserveJobConfig: Boolean(state.pendingResumePreserveConfig),
        });
        return;
      }
      if (state.conflictMode === "remix") {
        await submitRemixJob(true, false);
        return;
      }
      await submitJob(state.pendingSkipAudition, true, false);
    });
  }

  if ($("btnToggleLogMode")) {
    $("btnToggleLogMode").addEventListener("click", () => {
      state.logPlainMode = !state.logPlainMode;
      $("btnToggleLogMode").textContent = state.logPlainMode
        ? "当前：大白话（切原始日志）"
        : "当前：原始技术日志（切大白话）";
      state.renderedLogCount = -1;
      if (state.activeJob) renderJobLogsIncremental(state.activeJob);
    });
  }
  if ($("btnToggleLogScroll")) {
    $("btnToggleLogScroll").addEventListener("click", () => {
      state.logAutoScrollPaused = !state.logAutoScrollPaused;
      $("btnToggleLogScroll").textContent = state.logAutoScrollPaused ? "恢复自动滚底" : "暂停自动滚底";
      if ($("logScrollHint")) {
        $("logScrollHint").textContent = state.logAutoScrollPaused ? "已锁定视图，可安心拖选复制" : "";
      }
      const logEl = $("jobLogsPre");
      if (!state.logAutoScrollPaused && logEl) {
        logEl.scrollTop = logEl.scrollHeight;
      }
    });
  }
  if ($("btnCopyLogs")) {
    $("btnCopyLogs").addEventListener("click", async () => {
      const logEl = $("jobLogsPre");
      const btn = $("btnCopyLogs");
      const text = logEl ? Array.from(logEl.querySelectorAll(".log-line")).map((d) => d.textContent).join("\n") : "";
      if (!text) return;
      try {
        if (navigator.clipboard && navigator.clipboard.writeText) {
          await navigator.clipboard.writeText(text);
        } else {
          const ta = document.createElement("textarea");
          ta.value = text;
          ta.style.position = "fixed";
          ta.style.opacity = "0";
          document.body.appendChild(ta);
          ta.select();
          document.execCommand("copy");
          ta.remove();
        }
        btn.textContent = "已复制全部日志 ✓";
        window.setTimeout(() => { btn.textContent = "一键复制全部日志"; }, 1800);
      } catch {
        btn.textContent = "请按 Ctrl+C 复制";
        window.setTimeout(() => { btn.textContent = "一键复制全部日志"; }, 1800);
      }
    });
  }

  $("btnAddAccount").addEventListener("click", () => {
    state.loginFlowId = "";
    $("loginUrlBox").hidden = true;
    $("loginStatus").hidden = true;
    $("loginCodeInput").value = "";
    dlg.showModal();
  });

  $("btnLoginClose").addEventListener("click", () => {
    dlg.close("cancel");
  });

  const btnCopyOAuth = $("btnCopyOAuthUrl");
  if (btnCopyOAuth) {
    btnCopyOAuth.addEventListener("click", async () => {
      const url = ($("loginAuthUrl") && $("loginAuthUrl").href) || "";
      if (!url || url === "#") return;
      try {
        await navigator.clipboard.writeText(url);
        const orig = btnCopyOAuth.textContent;
        btnCopyOAuth.textContent = "✅ 已复制";
        setTimeout(() => {
          btnCopyOAuth.textContent = orig;
        }, 1600);
      } catch {
        window.prompt("请手动复制下方授权链接：", url);
      }
    });
  }

  const scenarioBox = $("quickScenarioCards");
  if (scenarioBox) {
    const _selectDurationRadio = (val) => {
      const radio = document.querySelector(`input[name="duration_sec"][value="${val}"]`);
      if (radio) {
        radio.checked = true;
        radio.dispatchEvent(new Event("change", { bubbles: true }));
      }
    };
    const _selectPresetOption = (preferredValues) => {
      const p = $("presetSelect");
      if (!p) return;
      const optVals = new Set([...p.options].map((o) => o.value));
      for (const candidate of preferredValues) {
        if (optVals.has(candidate)) {
          p.value = candidate;
          p.dispatchEvent(new Event("change", { bubbles: true }));
          return;
        }
      }
    };
    scenarioBox.addEventListener("click", (ev) => {
      const card = ev.target && ev.target.closest ? ev.target.closest(".scenario-card[data-scenario]") : null;
      if (!card) return;
      const key = card.getAttribute("data-scenario") || "";
      scenarioBox.querySelectorAll(".scenario-card").forEach((el) => {
        el.classList.toggle("is-active", el === card);
      });
      if (key === "free_fast") {
        const r = $("modeFree");
        if (r) { r.checked = true; r.dispatchEvent(new Event("change", { bubbles: true })); }
        _selectDurationRadio("15");
        _selectPresetOption(["speed", "balanced"]);
      } else if (key === "free_story") {
        const r = $("modeFree");
        if (r) { r.checked = true; r.dispatchEvent(new Event("change", { bubbles: true })); }
        _selectDurationRadio("60");
        _selectPresetOption(["balanced", "speed"]);
        const dc = $("driveCacheCheck");
        if (dc && !dc.checked) { dc.checked = true; dc.dispatchEvent(new Event("change", { bubbles: true })); }
      } else if (key === "pro_cinema") {
        const hasProAcct = (state.accounts || []).some((a) => String(a.tier || "free").toLowerCase() === "pro");
        const r = $("modePro");
        if (r) { r.checked = true; r.dispatchEvent(new Event("change", { bubbles: true })); }
        _selectPresetOption(["quality", "quality_480p", "balanced"]);
        if (!hasProAcct) {
          document.body.classList.add("simple-config-open");
          const cfgBtn = $("btnToggleSimpleConfig");
          if (cfgBtn) {
            cfgBtn.setAttribute("aria-expanded", "true");
            cfgBtn.textContent = "收起配置";
          }
          showH3Toast("当前尚未绑定 Pro 账号，已为你展开配置区，请先绑定 Pro 账号或切回免费模式。", "warn", 5600);
        }
      }
      if (window.H3WorkbenchUx && typeof window.H3WorkbenchUx.refreshFlowUi === "function") {
        window.H3WorkbenchUx.refreshFlowUi();
      }
    });
  }

  $("btnLoginStart").addEventListener("click", async () => {
    const status = $("loginStatus");
    status.hidden = true;
    const hint = $("loginHintInput").value.trim();
    try {
      const res = await apiJson("/api/accounts/login/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ account_hint: hint, label: hint }),
      });
      const d = res.data || {};
      state.loginFlowId = d.flow_id || "";
      if (d.auth_url) {
        $("loginAuthUrl").href = d.auth_url;
        $("loginAuthUrl").textContent = d.auth_url;
        $("loginUrlBox").hidden = false;
      }
    } catch (err) {
      status.className = "alert-box pro";
      status.textContent = err.message;
      status.hidden = false;
    }
  });

  $("btnLoginFinish").addEventListener("click", async () => {
    const status = $("loginStatus");
    const code = $("loginCodeInput").value.trim();
    if (!state.loginFlowId || !code) {
      status.className = "alert-box warn";
      status.textContent = "请先生成授权链接，并粘贴授权码或回调 URL。";
      status.hidden = false;
      return;
    }
    try {
      const hint = $("loginHintInput").value.trim();
      await apiJson("/api/accounts/login/finish", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ flow_id: state.loginFlowId, code, account: hint, label: hint }),
      });
      await loadAccounts(true);
      dlg.close("done");
    } catch (err) {
      status.className = "alert-box pro";
      status.textContent = err.message;
      status.hidden = false;
    }
  });
  if ($("btnBannerShutdown")) {
    $("btnBannerShutdown").addEventListener("click", () => {
      if ($("btnShutdown")) $("btnShutdown").click();
    });
  }
  if ($("goalModeCheck")) {
    $("goalModeCheck").addEventListener("change", () => {
      syncGoalWaitPolicyLink($("goalModeCheck").checked, false);
      syncSimpleAutoFinishFromGoal();
    });
  }
  if ($("goalAutoAnchorCheck")) {
    $("goalAutoAnchorCheck").addEventListener("change", () => {
      syncSimpleAutoFinishFromGoal();
    });
  }
  if ($("btnGoalManualStop")) {
    $("btnGoalManualStop").addEventListener("click", async () => {
      if (!state.activeJobId) return;
      try {
        await apiJson(`/api/jobs/${encodeURIComponent(state.activeJobId)}/goal-stop`, { method: "POST" });
        await Promise.all([loadJobs(), loadAccounts(false)]);
      } catch (err) {
        showFormError(`中止挂机失败: ${err.message}`);
      }
    });
  }
  if ($("btnAutoResumeNow")) {
    $("btnAutoResumeNow").addEventListener("click", async () => {
      const jid = state.autoResumeJobId;
      clearAutoResumeTimer();
      if ($("autoResumeBanner")) $("autoResumeBanner").hidden = true;
      if (jid) await resumeJobById(jid, false, false, { preserveJobConfig: true });
    });
  }
  if ($("btnAutoResumeCancel")) {
    $("btnAutoResumeCancel").addEventListener("click", async () => {
      const jid = state.autoResumeJobId;
      clearAutoResumeTimer();
      state.autoResumeDismissed.add(jid);
      if ($("autoResumeBanner")) $("autoResumeBanner").hidden = true;
      if (jid) {
        try {
          await apiJson(`/api/jobs/${encodeURIComponent(jid)}/dismiss-auto-resume`, { method: "POST" });
        } catch {
          // Non-fatal
        }
      }
    });
  }
}

function clearAutoResumeTimer() {
  if (state.autoResumeTimer) {
    window.clearInterval(state.autoResumeTimer);
    state.autoResumeTimer = null;
  }
}

function checkAutoResumeBanner() {
  const banner = $("autoResumeBanner");
  if (!banner) return;
  if (!state.autoResumeDismissed) state.autoResumeDismissed = new Set();
  const hasLive = (state.jobs || []).some(
    (j) => j.state === "running" || j.state === "waiting_gpu" || (j.state === "awaiting_anchor" || j.state === "awaiting_storyboard")
  );
  const pending = (state.jobs || []).find(
    (j) =>
      j.auto_resume_pending &&
      j.state === "paused" &&
      j.job_type !== "drive_prewarm" &&
      j.job_type !== "director_suggest" &&
      !state.autoResumeDismissed.has(j.job_id)
  );
  if (!pending || hasLive) {
    clearAutoResumeTimer();
    banner.hidden = true;
    return;
  }
  if (state.autoResumeJobId === pending.job_id && state.autoResumeTimer) return;
  clearAutoResumeTimer();
  state.autoResumeJobId = pending.job_id;
  let secs = 10;
  const updateTxt = () => {
    $("autoResumeText").textContent =
      `🎯 检测到上次未完成的挂机任务「${pending.title || pending.job_id}」(${String(pending.mode || "free").toUpperCase()})，将在 ${secs} 秒后自动断点续拍...`;
  };
  updateTxt();
  banner.hidden = false;
  state.autoResumeTimer = window.setInterval(async () => {
    secs -= 1;
    if (secs <= 0) {
      const jid = state.autoResumeJobId;
      clearAutoResumeTimer();
      banner.hidden = true;
      state.autoResumeDismissed.add(jid);
      if (jid) await resumeJobById(jid, false, false, { preserveJobConfig: true });
    } else {
      updateTxt();
    }
  }, 1000);
}

async function boot() {
  wireEvents();
  renderModeControls();
  updateUploadControls();
  await Promise.all([loadHealth(), loadPresets(), loadAccounts(false)]);
  await loadJobs();
  syncDriveAccountOptions();
  loadDriveStatus();
  window.setInterval(loadHealth, 60000);

  state.pollInFlight = false;
  state.lastNotifiedCompletedId = "";
  state.pollTimer = window.setInterval(async () => {
    if (state.pollInFlight) return;
    state.pollInFlight = true;
    try {
      const prevJobId = state.activeJob ? state.activeJob.job_id : "";
      const prevState = state.activeJob ? state.activeJob.state : "";
      const prevWarm = Boolean(state.activeJob && state.activeJob.warm_lease && state.activeJob.warm_lease.active);
      let newState = prevState;
      let newWarm = prevWarm;
      if (state.activeJobId) {
        try {
          const res = await apiJson(`/api/jobs/${encodeURIComponent(state.activeJobId)}`);
          if (res && res.job) {
            renderActiveJob(res.job);
            newState = res.job.state;
            newWarm = Boolean(res.job.warm_lease && res.job.warm_lease.active);
            if (
              prevJobId === res.job.job_id &&
              prevState &&
              prevState !== "completed" &&
              newState === "completed" &&
              state.lastNotifiedCompletedId !== res.job.job_id
            ) {
              state.lastNotifiedCompletedId = res.job.job_id;
              if ("Notification" in window && Notification.permission === "granted") {
                try {
                  new Notification("Colab MiniMax-H3 Studio", { body: "🎉 你的视频已生成完毕，点击查看并下载！" });
                } catch {}
              }
            }
          }
        } catch {
          // Ignore transient poll error
        }
      }
      let directorLive = false;
      if (state.directorJobId && state.directorJobId !== state.activeJobId) {
        try {
          const dRes = await apiJson(`/api/jobs/${encodeURIComponent(state.directorJobId)}`);
          if (dRes && dRes.job) {
            syncDirectorJobState(dRes.job);
            directorLive = dRes.job.state === "running" || dRes.job.state === "waiting_gpu";
          }
        } catch {
          // Ignore transient poll error
        }
      }
      const isLive =
        newState === "running" || newState === "waiting_gpu" || (newState === "awaiting_anchor" || newState === "awaiting_storyboard") || directorLive;
      if (isLive || newState !== prevState || newWarm !== prevWarm) {
        await loadJobs();
      }
    } finally {
      state.pollInFlight = false;
    }
  }, 2500);
}

boot();

// =========================================================
// 4-Frame Live Preview Carousel & Storyboard Keyframes UI
// =========================================================
const _livePrevState = {
  frames: [],
  idx: 0,
  autoplay: true,
  timer: null,
  sig: "",
};

function stopLivePreviewAutoplay() {
  if (_livePrevState.timer) {
    window.clearInterval(_livePrevState.timer);
    _livePrevState.timer = null;
  }
}

function _applyLivePreviewFrame(idx) {
  const lpImg = $("livePreviewImg");
  const tabsEl = $("livePreviewTabs");
  if (!lpImg || !_livePrevState.frames.length) return;
  const safeIdx = ((idx % _livePrevState.frames.length) + _livePrevState.frames.length) % _livePrevState.frames.length;
  _livePrevState.idx = safeIdx;
  const url = _livePrevState.frames[safeIdx];
  if (lpImg.getAttribute("data-src") !== url) {
    lpImg.src = url;
    lpImg.setAttribute("data-src", url);
  }
  lpImg.hidden = false;
  if (tabsEl) {
    tabsEl.querySelectorAll(".preview-frame-btn").forEach((btn, i) => {
      btn.classList.toggle("active", i === safeIdx);
    });
  }
}

function _syncLivePreviewTimer() {
  stopLivePreviewAutoplay();
  const lpImg = $("livePreviewImg");
  if (lpImg && !lpImg.dataset.uxBound) {
    lpImg.dataset.uxBound = "1";
    lpImg.style.cursor = "zoom-in";
    lpImg.title = "点击查看大图（悬停暂停轮播）";
    lpImg.addEventListener("mouseenter", () => {
      if (_livePrevState.timer) stopLivePreviewAutoplay();
    });
    lpImg.addEventListener("mouseleave", () => {
      if (_livePrevState.autoplay && _livePrevState.frames.length > 1) _syncLivePreviewTimer();
    });
    lpImg.addEventListener("error", () => {
      const lpHint = $("livePreviewHint");
      if (lpHint) lpHint.textContent = "⚠️ 预览帧暂不可用，等待下次心跳刷新...";
    });
    lpImg.addEventListener("click", () => {
      const dlg = $("previewLightboxDialog");
      const lbImg = $("previewLightboxImg");
      const lbTitle = $("previewLightboxTitle");
      if (!dlg || !lbImg || !lpImg.src) return;
      lbImg.src = lpImg.src;
      if (lbTitle) lbTitle.textContent = `去噪实时预览大图（第 ${_livePrevState.idx + 1}/${Math.max(1, _livePrevState.frames.length)} 帧）`;
      if (typeof dlg.showModal === "function") dlg.showModal();
    });
    const closeLb = $("btnClosePreviewLightbox");
    if (closeLb) {
      closeLb.addEventListener("click", () => {
        const dlg = $("previewLightboxDialog");
        if (dlg && typeof dlg.close === "function") dlg.close();
      });
    }
  }
  const autoBtn = $("btnPreviewAutoplay");
  if (autoBtn) {
    autoBtn.textContent = _livePrevState.autoplay ? "⏸ 自动轮播中" : "▶ 自动轮播";
  }
  if (_livePrevState.autoplay && _livePrevState.frames.length > 1) {
    _livePrevState.timer = window.setInterval(() => {
      if (_livePrevState.frames.length > 1) {
        _applyLivePreviewFrame(_livePrevState.idx + 1);
      }
    }, 1200);
  }
}

function renderLivePreviewCarousel(frames, updatedAt) {
  const lpImg = $("livePreviewImg");
  const lpHint = $("livePreviewHint");
  const ctrls = $("livePreviewControls");
  const tabsEl = $("livePreviewTabs");
  if (!Array.isArray(frames) || frames.length === 0) {
    stopLivePreviewAutoplay();
    if (lpImg) lpImg.hidden = true;
    if (ctrls) ctrls.hidden = true;
    if (lpHint) lpHint.textContent = "等待进入去噪阶段后自动显示实时预览帧（也可点右侧按钮手动抓取）...";
    return;
  }
  const sig = frames.join("|");
  const changed = sig !== _livePrevState.sig;
  _livePrevState.frames = frames;
  if (changed) {
    _livePrevState.sig = sig;
    if (_livePrevState.idx >= frames.length) _livePrevState.idx = 0;
    if (tabsEl) {
      tabsEl.replaceChildren();
      frames.forEach((_, i) => {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "btn xs preview-frame-btn" + (i === _livePrevState.idx ? " active" : "");
        b.textContent = `第 ${i + 1} 帧`;
        b.addEventListener("click", () => {
          _livePrevState.autoplay = false;
          _applyLivePreviewFrame(i);
          _syncLivePreviewTimer();
        });
        tabsEl.appendChild(b);
      });
    }
    _applyLivePreviewFrame(_livePrevState.idx);
    _syncLivePreviewTimer();
  }
  if (ctrls) ctrls.hidden = frames.length <= 1;
  if (lpHint) {
    lpHint.textContent = frames.length > 1
      ? `最近预览更新：${updatedAt || "刚刚"}（已拆分为 ${frames.length} 张独立高清帧，支持轮播与点选切换）`
      : `最近预览更新：${updatedAt || "刚刚"}（去噪中间帧，仅供构图/人物实时确认）`;
  }
}

document.addEventListener("DOMContentLoaded", () => {
  const lpImg = $("livePreviewImg");
  if (lpImg && !lpImg.dataset.uxBound) {
    lpImg.dataset.uxBound = "1";
    lpImg.style.cursor = "zoom-in";
    lpImg.title = "点击查看大图（悬停暂停轮播）";
    lpImg.addEventListener("mouseenter", () => {
      if (_livePrevState.timer) stopLivePreviewAutoplay();
    });
    lpImg.addEventListener("mouseleave", () => {
      if (_livePrevState.autoplay && _livePrevState.frames.length > 1) _syncLivePreviewTimer();
    });
    lpImg.addEventListener("error", () => {
      const lpHint = $("livePreviewHint");
      if (lpHint) lpHint.textContent = "⚠️ 预览帧暂不可用，等待下次心跳刷新...";
    });
    lpImg.addEventListener("click", () => {
      const dlg = $("previewLightboxDialog");
      const lbImg = $("previewLightboxImg");
      const lbTitle = $("previewLightboxTitle");
      if (!dlg || !lbImg || !lpImg.src) return;
      lbImg.src = lpImg.src;
      if (lbTitle) lbTitle.textContent = `去噪实时预览大图（第 ${_livePrevState.idx + 1}/${Math.max(1, _livePrevState.frames.length)} 帧）`;
      if (typeof dlg.showModal === "function") dlg.showModal();
    });
    const closeLb = $("btnClosePreviewLightbox");
    if (closeLb) {
      closeLb.addEventListener("click", () => {
        const dlg = $("previewLightboxDialog");
        if (dlg && typeof dlg.close === "function") dlg.close();
      });
    }
  }
  const autoBtn = $("btnPreviewAutoplay");
  if (autoBtn) {
    autoBtn.addEventListener("click", () => {
      _livePrevState.autoplay = !_livePrevState.autoplay;
      _syncLivePreviewTimer();
    });
  }
  const audModeSel = $("auditionModeSelect");
  const audCandSel = $("auditionCandidatesSelect");
  const btnStart = $("btnStartAudition");
  if (audModeSel && btnStart) {
    const syncStartLabel = () => {
      if (window.H3WorkbenchUx && typeof window.H3WorkbenchUx.refreshFlowUi === "function") {
        window.H3WorkbenchUx.refreshFlowUi();
        return;
      }
      const autoOn = Boolean(
        ($("simpleAutoFinishCheck") && $("simpleAutoFinishCheck").checked) ||
        ($("goalModeCheck") && $("goalModeCheck").checked && $("goalAutoAnchorCheck") && $("goalAutoAnchorCheck").checked)
      );
      btnStart.textContent = autoOn ? "开始全自动生成" : "先拍 5s 样片（确认后出全片）";
    };
    audModeSel.addEventListener("change", syncStartLabel);
    if (audCandSel) audCandSel.addEventListener("change", syncStartLabel);
    window._syncStartLabel = syncStartLabel;
    syncStartLabel();
  }

  // --- Novice Simple Mode vs Pro Mode Toggle ---
  const btnUiMode = $("btnUiModeToggle");
  const applyUiMode = (mode) => {
    const isSimple = mode !== "pro";
    document.body.classList.toggle("ui-simple", isSimple);
    try { localStorage.setItem("h3_ui_mode", isSimple ? "simple" : "pro"); } catch {}
    if (btnUiMode) {
      btnUiMode.textContent = isSimple ? "极简模式 · 切专业" : "专业模式 · 切极简";
    }
    if (typeof window._syncStartLabel === "function") window._syncStartLabel();
  };
  let savedUiMode = "simple";
  try { savedUiMode = localStorage.getItem("h3_ui_mode") || "simple"; } catch {}
  applyUiMode(savedUiMode);
  if (btnUiMode) {
    btnUiMode.addEventListener("click", () => {
      applyUiMode(document.body.classList.contains("ui-simple") ? "pro" : "simple");
    });
  }

  // --- 3-Light Readiness Bar ---
  const setReadyLight = (dotId, textId, level, text) => {
    const dot = $(dotId);
    const lbl = $(textId);
    if (dot) dot.className = `ready-dot ${level}`;
    if (lbl) lbl.textContent = text;
  };
  const syncReadinessFromState = () => {
    const modeAccts = (state.accounts || []).filter((a) => {
      const t = String(a.tier || "free").toLowerCase();
      return state.mode === "pro" ? t === "pro" : t !== "pro";
    });
    if (modeAccts.length > 0) {
      setReadyLight("readyAccountDot", "readyAccountText", "ok", `① Google 账号就绪（${modeAccts.length} 个）`);
    } else {
      setReadyLight("readyAccountDot", "readyAccountText", "err", "① 未绑定可用账号（请点右上角登录）");
    }
    if (state.driveStatus && state.driveStatus.enabled) {
      setReadyLight("readyCacheDot", "readyCacheText", "ok", `③ 加速缓存就绪（剩余 ${state.driveStatus.storage_free_gb || "?"}GB）`);
    } else if (state.driveStatus) {
      setReadyLight("readyCacheDot", "readyCacheText", "warn", "③ 加速缓存未启用（可直连拍片，稍慢）");
    }
  };
  const probeCloudReadiness = async () => {
    try {
      const res = await apiJson("/api/colab-mcp/status");
      if (res && res.reachable) {
        setReadyLight("readyNetDot", "readyNetText", "ok", `② 云端通道通畅（${res.elapsed_ms || 0}ms）`);
      } else {
        setReadyLight("readyNetDot", "readyNetText", "warn", "② 云端通道受限（请检查代理或网络）");
      }
    } catch {
      setReadyLight("readyNetDot", "readyNetText", "warn", "② 云端通道探测超时（请检查代理）");
    }
  };
  probeCloudReadiness();
  window._syncReadinessFromState = syncReadinessFromState;
  setTimeout(syncReadinessFromState, 1200);

  // --- 3 Scenario Cards Auto-Linkage ---
  document.querySelectorAll("#scenarioCards .scenario-card").forEach((card) => {
    card.addEventListener("click", () => {
      const sc = card.getAttribute("data-scenario") || "drama_fast";
      document.querySelectorAll("#scenarioCards .scenario-card").forEach((c) => c.classList.toggle("active", c === card));
      if (sc === "remix") {
        if ($("pacingModeSelect")) $("pacingModeSelect").value = "fast_cut";
        switchWorkbenchTab("remix");
        return;
      }
      if (sc === "drama_fast") {
        if ($("pacingModeSelect")) {
          $("pacingModeSelect").value = "fast_cut";
          $("pacingModeSelect").dispatchEvent(new Event("change", { bubbles: true }));
        }
        if ($("auditionModeSelect")) $("auditionModeSelect").value = "t2i";
        if ($("auditionCandidatesSelect")) $("auditionCandidatesSelect").value = "2";
        if ($("useStoryboardCheck")) $("useStoryboardCheck").checked = false;
      } else if (sc === "continuous") {
        if ($("pacingModeSelect")) {
          $("pacingModeSelect").value = "narrative";
          $("pacingModeSelect").dispatchEvent(new Event("change", { bubbles: true }));
        }
        if ($("auditionModeSelect")) $("auditionModeSelect").value = "t2i";
        if ($("auditionCandidatesSelect")) $("auditionCandidatesSelect").value = "2";
        if ($("useStoryboardCheck")) $("useStoryboardCheck").checked = false;
      }
      if (typeof window._syncStartLabel === "function") window._syncStartLabel();
      checkSingleBeatGuard();
    });
  });

  // --- Quick One-Sentence Idea Bar & Single-Beat Guard ---
  const triggerDirectorWithIdea = (ideaText) => {
    const clean = String(ideaText || "").trim();
    if (!clean) return;
    switchWorkbenchTab("director");
    if ($("directorIdeaInput")) $("directorIdeaInput").value = clean;
    if ($("btnDirectorSuggest") && !$("btnDirectorSuggest").disabled) {
      $("btnDirectorSuggest").click();
    }
  };
  if ($("btnQuickIdeaGo") && $("quickIdeaInput")) {
    $("btnQuickIdeaGo").addEventListener("click", () => {
      triggerDirectorWithIdea($("quickIdeaInput").value);
    });
  }
  syncScenarioCards();
  for (let i = 1; i <= 4; i++) {
    const ta = $(`act${i}Input`);
    if (ta) ta.addEventListener("input", checkSingleBeatGuard);
  }
  if ($("pacingModeSelect")) $("pacingModeSelect").addEventListener("change", checkSingleBeatGuard);
  if ($("btnSingleBeatExpand")) {
    $("btnSingleBeatExpand").addEventListener("click", () => {
      const parts = [];
      const lock = ($("sceneLockInput") && $("sceneLockInput").value.trim()) || "";
      if (lock) parts.push(`场景与主角：${lock}`);
      for (let i = 1; i <= 4; i++) {
        const ta = $(`act${i}Input`);
        if (ta && ta.value.trim()) parts.push(`第${i}幕：${ta.value.trim()}`);
      }
      const combined = parts.join("\n");
      if (window.H3WorkbenchUx && typeof window.H3WorkbenchUx.openAiDrawer === "function") {
        window.H3WorkbenchUx.openAiDrawer(combined);
        if (typeof window.H3WorkbenchUx.startCpuDirector === "function") {
          window.H3WorkbenchUx.startCpuDirector("optimize");
        }
      } else {
        const drawer = $("aiDirectorDrawer");
        if (drawer) drawer.hidden = false;
        if ($("btnCpuOptimizeScript")) $("btnCpuOptimizeScript").click();
      }
    });
  }

  // --- Simple Auto-Finish Switch Sync (decoupled from persistent wait policy) ---
  const simpleAuto = $("simpleAutoFinishCheck");
  const syncAutoFinish = () => {
    if (!simpleAuto) return;
    const on = Boolean(simpleAuto.checked);
    if ($("goalModeCheck")) {
      $("goalModeCheck").checked = on;
    }
    if ($("goalAutoAnchorCheck")) {
      $("goalAutoAnchorCheck").checked = on;
    }
    if ($("goalModeOptions")) {
      $("goalModeOptions").hidden = !on;
    }
    if (typeof window._syncStartLabel === "function") window._syncStartLabel();
  };
  if (simpleAuto) {
    simpleAuto.addEventListener("change", syncAutoFinish);
    if (document.body.classList.contains("ui-simple")) {
      syncAutoFinish();
    } else {
      syncSimpleAutoFinishFromGoal();
    }
  }

  // --- Final Output Closed-Loop Buttons ---
  if ($("btnFinalToRemix")) {
    $("btnFinalToRemix").addEventListener("click", async () => {
      if (!state.activeJobId) return;
      const btn = $("btnFinalToRemix");
      btn.disabled = true;
      try {
        const fd = new FormData();
        fd.append("source_job_id", state.activeJobId);
        fd.append("count", "3");
        const res = await apiJson("/api/remix/extract-frames", { method: "POST", body: fd });
        state.remixStagingId = res.staging_id || "";
        state.remixExtractedFrames = Array.isArray(res.frames) ? res.frames : [];
        renderRemixFrames(state.remixExtractedFrames);
        switchWorkbenchTab("remix");
        syncScenarioCards();
        if ($("remixExtractStatus")) {
          $("remixExtractStatus").textContent = `✅ 已直接从当前成片提取 ${state.remixExtractedFrames.length} 张关键帧，替换主角帧即可开拍！`;
        }
      } catch (err) {
        showFormError(`导入成片到二创失败: ${err.message}`);
      } finally {
        btn.disabled = false;
      }
    });
  }
  if ($("btnFinalUpgradeHq")) {
    $("btnFinalUpgradeHq").addEventListener("click", () => {
      const pSel = $("presetSelect");
      const hasHq = pSel && [...pSel.options].some((o) => o.value === "quality_480p");
      if (!hasHq) {
        showH3Toast("当前显卡档位不支持「高清 960p (quality_480p)」，请先切换至 Pro L4/A100 后再重试。", "warn", 5600);
        document.body.classList.add("simple-config-open");
        const cfgBtn = $("btnToggleSimpleConfig");
        if (cfgBtn) {
          cfgBtn.setAttribute("aria-expanded", "true");
          cfgBtn.textContent = "收起配置";
        }
        return;
      }
      pSel.value = "quality_480p";
      pSel.dispatchEvent(new Event("change", { bubbles: true }));
      switchWorkbenchTab("script");
      syncScenarioCards();
      showH3Toast("已切换至「高清 960p」档位，点击开始即可重拍", "ok");
      window.scrollTo({ top: 0, behavior: "smooth" });
    });
  }
  const btnContSb = $("btnContinueStoryboard");
  if (btnContSb) {
    btnContSb.addEventListener("click", async () => {
      if (!state.activeJobId) return;
      const picked = document.querySelector('input[name="anchor_choice"]:checked');
      const choice = picked ? picked.value : "cand_1";
      btnContSb.disabled = true;
      try {
        const res = await apiJson(`/api/jobs/${encodeURIComponent(state.activeJobId)}/continue`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ anchor_choice: choice, generate_storyboard: true }),
        });
        renderActiveJob(res.job);
      } catch (err) {
        showFormError(`生成分镜关键帧失败: ${err.message}`);
      } finally {
        btnContSb.disabled = false;
      }
    });
  }
  const btnConfSb = $("btnConfirmStoryboard");
  if (btnConfSb) {
    btnConfSb.addEventListener("click", async () => {
      if (!state.activeJobId) return;
      btnConfSb.disabled = true;
      try {
        const res = await apiJson(`/api/jobs/${encodeURIComponent(state.activeJobId)}/storyboard/confirm`, {
          method: "POST",
        });
        renderActiveJob(res.job);
      } catch (err) {
        showFormError(`启动 FL2VA 连拍失败: ${err.message}`);
      } finally {
        btnConfSb.disabled = false;
      }
    });
  }

  // Prompt quality toolbar: H3 blueprints, deterministic autofix & BYO-Chat copy/import
  function _getActiveDurationSec() {
    const chk = document.querySelector('input[name="duration_sec"]:checked');
    return chk ? parseInt(chk.value, 10) || 30 : 30;
  }
  function _collectActInputs() {
    return Array.from(document.querySelectorAll("#actsGrid .act-raw-ta")).filter((el) => {
      const box = el.closest(".act-field");
      return !box || !box.hidden;
    });
  }
  function _applyScriptPayload(data) {
    if (!data) return;
    if (data.duration_sec) {
      const rad = document.querySelector(`input[name="duration_sec"][value="${data.duration_sec}"]`);
      if (rad) {
        rad.checked = true;
        rad.dispatchEvent(new Event("change", { bubbles: true }));
      }
    }
    if (data.pacing_mode && $("pacingModeSelect")) {
      $("pacingModeSelect").value = data.pacing_mode;
      $("pacingModeSelect").dispatchEvent(new Event("change", { bubbles: true }));
    }
    if (data.preset_key && $("presetSelect")) {
      $("presetSelect").value = data.preset_key;
      $("presetSelect").dispatchEvent(new Event("change", { bubbles: true }));
    }
    if (typeof data.scene_lock === "string" && $("sceneLockInput")) {
      $("sceneLockInput").value = data.scene_lock;
    }
    if (typeof data.soundscape === "string" && $("soundscapeInput")) {
      $("soundscapeInput").value = data.soundscape;
    }
    if (Array.isArray(data.acts)) {
      if (typeof ensureActFields === "function") {
        ensureActFields(data.acts.length);
        updateActVisibility();
      }
      const inputs = _collectActInputs();
      inputs.forEach((ta, i) => {
        if (i < data.acts.length) {
          ta.value = String(data.acts[i] || "");
          ta.dispatchEvent(new Event("input", { bubbles: true }));
        }
      });
      if (typeof updateActVisibility === "function") {
        updateActVisibility();
      }
    }
    checkHallucinationWarning();
  }
  function _showPromptQualityInfo(msg) {
    const el = $("promptLintWarn");
    if (el) {
      el.className = "alert-box free";
      el.textContent = msg;
      el.hidden = false;
    }
  }
  const bpSel = $("blueprintSelect");
  if (bpSel) {
    bpSel.addEventListener("change", () => {
      const key = bpSel.value;
      const bps = state.h3Blueprints || {};
      if (key && bps[key]) {
        _applyScriptPayload(bps[key]);
        if ($("titleInput") && !$("titleInput").value.trim()) {
          $("titleInput").value = key;
        }
        _showPromptQualityInfo(`✅ 已载入实测快切蓝图「${bps[key].name || key}」（已自动切至 ${bps[key].pacing_mode || "fast_cut"} + ${bps[key].preset_key || "balanced"}）。`);
      }
    });
  }
  const btnAutofix = $("btnPromptAutofix");
  if (btnAutofix) {
    btnAutofix.addEventListener("click", async () => {
      const actEls = _collectActInputs();
      btnAutofix.disabled = true;
      try {
        const res = await apiJson("/api/prompt/autofix", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            scene_lock: $("sceneLockInput") ? $("sceneLockInput").value : "",
            acts: actEls.map((el) => el.value || ""),
            pacing_mode: $("pacingModeSelect") ? $("pacingModeSelect").value : "fast_cut",
            preset_key: $("presetSelect") ? $("presetSelect").value : "balanced",
          }),
        });
        _applyScriptPayload({ scene_lock: res.scene_lock, acts: res.acts });
        _showPromptQualityInfo(`✅ 已自动清洗冻结/浮空词，当前提示词健康评分：${(res.lint && res.lint.score) || 100}/100`);
      } catch (err) {
        showFormError(`自动清洗失败: ${err.message}`);
      } finally {
        btnAutofix.disabled = false;
      }
    });
  }
  const btnCopyByo = $("btnCopyByoPack");
  if (btnCopyByo) {
    btnCopyByo.addEventListener("click", async () => {
      const idea = ($("directorIdeaInput") && $("directorIdeaInput").value.trim()) ||
        ($("sceneLockInput") && $("sceneLockInput").value.trim()) ||
        "30秒高燃电影动作短片";
      btnCopyByo.disabled = true;
      try {
        const res = await apiJson("/api/prompt/byo-pack", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            idea,
            duration_sec: _getActiveDurationSec(),
            pacing_mode: $("pacingModeSelect") ? $("pacingModeSelect").value : "fast_cut",
            existing_scene_lock: $("sceneLockInput") ? $("sceneLockInput").value : "",
          }),
        });
        if (navigator.clipboard && navigator.clipboard.writeText) {
          await navigator.clipboard.writeText(res.pack || "");
          _showPromptQualityInfo("✅ 已复制「免费网页 AI 导演指令包」到剪贴板！粘贴给 Gemini/DeepSeek 后，点右侧「📥 粘贴 AI 分镜 JSON」即可回填。");
        } else {
          window.prompt("请手动复制以下导演指令包发给网页 AI：", res.pack || "");
        }
      } catch (err) {
        showFormError(`生成指令包失败: ${err.message}`);
      } finally {
        btnCopyByo.disabled = false;
      }
    });
  }
  const btnImportByo = $("btnImportByoJson");
  const byoDlg = $("byoJsonDialog");
  const byoTa = $("byoJsonTextarea");
  const btnByoCancel = $("btnByoJsonCancel");
  const btnByoConfirm = $("btnByoJsonConfirm");
  if (btnImportByo) {
    btnImportByo.addEventListener("click", () => {
      if (byoDlg && typeof byoDlg.showModal === "function") {
        if (byoTa) byoTa.value = "";
        byoDlg.showModal();
        if (byoTa) byoTa.focus();
      }
    });
  }
  if (btnByoCancel && byoDlg) {
    btnByoCancel.addEventListener("click", () => byoDlg.close());
  }
  if (btnByoConfirm && byoDlg) {
    btnByoConfirm.addEventListener("click", async () => {
      const raw = byoTa ? byoTa.value : "";
      if (!raw || !raw.trim()) {
        showH3Toast("请先粘贴 AI 分镜 JSON 内容", "warn");
        return;
      }
      btnByoConfirm.disabled = true;
      try {
        const res = await apiJson("/api/prompt/import-json", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            raw_text: raw,
            duration_sec: _getActiveDurationSec(),
            pacing_mode: $("pacingModeSelect") ? $("pacingModeSelect").value : "fast_cut",
            preset_key: $("presetSelect") ? $("presetSelect").value : "balanced",
          }),
        });
        _applyScriptPayload(res);
        byoDlg.close();
        _showPromptQualityInfo(`✅ 已成功解析并回填 AI 分镜 JSON（健康分 ${(res.lint && res.lint.score) || 100}/100）！`);
        showH3Toast("已成功解析并回填 AI 分镜 JSON", "ok");
      } catch (err) {
        showFormError(`解析 JSON 失败: ${err.message}`);
      } finally {
        btnByoConfirm.disabled = false;
      }
    });
  }
});
