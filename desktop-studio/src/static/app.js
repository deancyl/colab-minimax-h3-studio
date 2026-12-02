"use strict";

const state = {
  presets: {},
  durations: { "5": { acts: 1 }, "15": { acts: 1 }, "30": { acts: 2 }, "60": { acts: 4 } },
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
};

const HALLUCINATION_WORDS = ["骑马", "horse", "riding", "reins", "gallop", "马匹"];
const GPU_SPEED_MULT = { T4: 1.0, L4: 0.48, G4: 0.42, A100: 0.25, H100: 0.16 };
const GPU_CCU_RATE_PER_HR = {
  T4: [1.2, 1.8],
  L4: [2.0, 4.8],
  G4: [4.5, 10.0],
  A100: [5.5, 13.0],
  H100: [10.0, 18.0],
};
const A100_CLASS_REL_MULT = { A100: 1.0, G4: 1.35, H100: 0.68 };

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

function syncPresetOptionLabels() {
  const sel = $("presetSelect");
  if (!sel || !state.presets || Object.keys(state.presets).length === 0) return;
  const useA100 = isA100ClassSelection();
  const useL4 = isL4Selection();
  for (const opt of sel.options) {
    const info = state.presets[opt.value];
    if (!info) continue;
    if (useA100 && info.a100_label) {
      opt.textContent = info.a100_label;
    } else if (useL4 && info.l4_label) {
      opt.textContent = info.l4_label;
    } else {
      opt.textContent = info.label || opt.value;
    }
  }
}

function $(id) {
  return document.getElementById(id);
}

async function apiJson(url, options = {}) {
  const res = await fetch(url, { cache: "no-store", ...options });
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

function showFormError(msg) {
  const el = $("formError");
  if (!msg) {
    el.hidden = true;
    el.textContent = "";
    return;
  }
  el.textContent = msg;
  el.hidden = false;
}

function getSelectedDuration() {
  const checked = document.querySelector('input[name="duration_sec"]:checked');
  return checked ? parseInt(checked.value, 10) : 15;
}

function updateActVisibility() {
  const dur = String(getSelectedDuration());
  const actsCount = (state.durations[dur] && state.durations[dur].acts) || 1;
  document.querySelectorAll("#actsGrid .act-field").forEach((box) => {
    const idx = parseInt(box.getAttribute("data-act") || "1", 10);
    const visible = idx <= actsCount;
    box.hidden = !visible;
    const ta = box.querySelector("textarea");
    if (ta) {
      ta.required = visible && idx === 1;
    }
  });
  updateEtaBadge();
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
  const dur = getSelectedDuration();
  const durInfo = state.durations[String(dur)] || { acts: 1 };
  const presetKey = $("presetSelect").value || "balanced";
  const audPreset = ($("auditionPresetSelect") && $("auditionPresetSelect").value) || "balanced";
  const preset = state.presets[presetKey] || { label: presetKey, t4_min_per_5s: 9.0 };
  const audPresetObj = state.presets[audPreset] || { t4_min_per_5s: audPreset === "speed" ? 5.5 : 9.0 };
  const gpu = state.mode === "free" ? "T4" : ($("gpuSelect").value || "L4");
  const isA100Class = isA100ClassSelection();
  const isL4Pro = isL4Selection();
  const isMicroSliced = state.mode === "free" && (presetKey === "quality" || presetKey === "quality_480p") && dur > 5;
  const effActs = isMicroSliced ? Math.max(1, Math.round(dur / 5)) : durInfo.acts;
  // 360-frame (15s) act runs 4 sliding windows (124f window, 18f overlap, 5f discard -> net 101f/window), not 3!
  const windowsPerAct = isMicroSliced || dur === 5 ? 1 : 4;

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
  if (state.mode === "pro") {
    const rates = GPU_CCU_RATE_PER_HR[gpu] || [2.0, 5.0];
    const ccuLo = Math.max(0.2, (totalMin / 60.0) * rates[0]);
    const ccuHi = Math.max(ccuLo + 0.3, (maxMin / 60.0) * rates[1]);
    ccuTip = ` · 预计热机消耗约 ${ccuLo.toFixed(1)}–${ccuHi.toFixed(1)} CCU`;
  }

  const coldTip = state.mode === "pro"
    ? "；建议开启 5TB 网盘缓存省冷启下载烧费"
    : "；首次开机拉模型约 +4–6 分钟（有网盘缓存可省去）";

  let modeExtraTip = "。";
  if (isA100Class && preset.a100_desc) {
    modeExtraTip = ` · 引擎策略：${preset.a100_desc}。`;
  } else if (isL4Pro && preset.l4_desc) {
    modeExtraTip = ` · 引擎策略：${preset.l4_desc}。`;
  } else if (state.mode === "free" && presetKey === "quality") {
    modeExtraTip = ` · 自动走 6+2 步并切为 ${effActs}×5 秒短幕（每幕 ~23–26 分钟，防 60 分钟回收）。`;
  } else if (presetKey === "quality_480p") {
    modeExtraTip = ` · 每幕约 ${Math.round(minPerAct)} 分钟，拍完同机 AI 2x 超分至 1664×960${isMicroSliced ? `（已切为 ${effActs}×5 秒短幕防超时）` : ""}。`;
  }
  $("etaBadge").textContent =
    `预计正式连拍耗时：${dur} 秒 (${effActs} 幕) · ${gpu} 约 ${totalMin}–${maxMin} 分钟${ccuTip}${reuseTip}${coldTip}${modeExtraTip}`;
}

function renderModeControls() {
  const isPro = state.mode === "pro";
  $("freeGpuBox").hidden = isPro;
  $("proGpuBox").hidden = !isPro;

  const notice = $("modeNotice");
  if (isPro) {
    notice.className = "alert-box pro";
    notice.textContent =
      "警告：Pro 模式下将消耗所选账号的 CCU 算力单元！停留在试镜选帧超过 3 分钟或全部连拍结束时，系统会自动 stop_runtime 止损。";
  } else {
    notice.className = "alert-box free";
    notice.textContent =
      "免费模式已隔离保护：仅使用 Free 账号并锁定 T4；遇到 503 时自动轮流+分级退避重试抢卡并 150s 保活，绝不误扣 Pro 账号。";
  }
  syncPresetOptionLabels();
  renderAccountList();
  updateEtaBadge();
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
    empty.className = "hint";
    empty.textContent =
      state.mode === "pro"
        ? "当前暂无已绑定的 Pro 账号，可切换至免费模式或点击右上角「+ 绑定 Google 账号」。"
        : "当前暂无 Free 账号，请点击右上角「+ 绑定 Google 账号」。";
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
    const row = document.createElement("div");
    row.className = "account-row";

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
    info.style.minWidth = "0";
    const emailEl = document.createElement("div");
    emailEl.className = "account-email";
    const showLabel = acc.label && acc.label !== acc.account ? ` (${acc.label})` : "";
    emailEl.textContent = `${acc.account}${showLabel}`;

    const metaEl = document.createElement("div");
    metaEl.className = "account-meta";
    const rts = Array.isArray(acc.active_runtimes) ? acc.active_runtimes : [];
    const tierTxt = String(acc.tier || "free").toUpperCase();
    const ccuTxt = acc.tier === "pro" && acc.ccu_balance != null ? ` · CCU ${Number(acc.ccu_balance).toFixed(1)}` : "";
    const hwList = rts.map((r) => r.hardware || "GPU").join("/");
    const rtTxt = rts.length > 0 ? ` · 运行中 ${hwList}` : " · 空闲";
    const cdTxt = activeCooldownText(acc.cooldowns);
    metaEl.textContent = `${tierTxt}${ccuTxt}${rtTxt}${cdTxt}`;

    info.appendChild(emailEl);
    info.appendChild(metaEl);
    label.appendChild(cb);
    label.appendChild(info);
    row.appendChild(label);

    if (rts.length > 0) {
      const stopBtn = document.createElement("button");
      stopBtn.type = "button";
      stopBtn.className = "btn small danger";
      stopBtn.textContent = "停机";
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

    container.appendChild(row);
  }
}

function updateSpecSyncHint(text, isDirty = false) {
  const el = $("specSyncHint");
  if (!el) return;
  if (!text) {
    el.hidden = true;
    el.textContent = "";
    return;
  }
  el.textContent = text;
  el.style.color = isDirty ? "var(--pro-fg)" : "var(--accent)";
  el.hidden = false;
}

function markSpecFormEditedByUser() {
  if (state.activeJob && state.specSyncedJobId === state.activeJob.job_id) {
    const live = state.activeJob.state === "running" || state.activeJob.state === "waiting_gpu" || state.activeJob.state === "awaiting_anchor";
    if (live) {
      updateSpecSyncHint(
        `已修改配置（将用于下一次新任务，不会改动当前运行中任务 ${state.activeJob.title || state.activeJob.job_id}）`,
        true
      );
    } else {
      updateSpecSyncHint("");
    }
  }
}

function restoreJobPrompts(job) {
  if (!job) return;
  if (job.mode && (job.mode === "free" || job.mode === "pro")) {
    const modeRadio = document.querySelector(`input[name="compute_mode"][value="${job.mode}"]`);
    if (modeRadio) {
      modeRadio.checked = true;
      state.mode = job.mode;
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
  const audSel = $("auditionPresetSelect");
  if (audSel && job.audition_preset && [...audSel.options].some((o) => o.value === job.audition_preset)) {
    audSel.value = job.audition_preset;
  }
  const presetSel = $("presetSelect");
  if (presetSel && job.preset_key && [...presetSel.options].some((o) => o.value === job.preset_key)) {
    presetSel.value = job.preset_key;
  }
  $("sceneLockInput").value = job.scene_lock || "";
  const acts = Array.isArray(job.acts_prompt) ? job.acts_prompt : [];
  ["act1Input", "act2Input", "act3Input", "act4Input"].forEach((id, idx) => {
    $(id).value = acts[idx] || "";
  });
  $("soundscapeInput").value = job.soundscape || "";
  $("titleInput").value = job.title || "";
  if (job.seed != null) {
    $("seedInput").value = String(job.seed);
  }
  if ($("refImageInput") && !$("refImageInput").files[0] && $("refImageName")) {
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
    $("goalModeCheck").checked = Boolean(job.goal_mode);
    if ($("goalModeOptions")) $("goalModeOptions").hidden = !Boolean(job.goal_mode);
  }
  if ($("goalAutoAnchorCheck") && job.goal_auto_anchor !== undefined) {
    $("goalAutoAnchorCheck").checked = Boolean(job.goal_auto_anchor);
  }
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
  const presetObj = state.presets[job.preset_key];
  const pLabel = (presetObj && presetObj.label) || job.preset_label || job.preset_key || "-";
  updateSpecSyncHint(`已同步当前查看任务「${job.title || job.job_id}」配置：${job.duration_sec}s · ${pLabel}`, false);
  updateActVisibility();
  checkHallucinationWarning();
}

function applyTemplate(key) {
  const tpl = state.templates[key];
  if (!tpl) return;
  $("sceneLockInput").value = tpl.scene_lock || "";
  const acts = Array.isArray(tpl.acts) ? tpl.acts : [];
  ["act1Input", "act2Input", "act3Input", "act4Input"].forEach((id, idx) => {
    $(id).value = acts[idx] || "";
  });
  $("soundscapeInput").value = tpl.soundscape || "";
  checkHallucinationWarning();
}

function checkHallucinationWarning() {
  const combined = [
    $("sceneLockInput").value,
    $("act1Input").value,
    $("act2Input").value,
    $("act3Input").value,
    $("act4Input").value,
  ]
    .join(" ")
    .toLowerCase();
  const hit = HALLUCINATION_WORDS.some((w) => combined.includes(w.toLowerCase()));
  $("hallucinationWarn").hidden = !hit;
}

function updateUploadControls() {
  const refFile = $("refImageInput").files[0] || null;
  $("refImageName").textContent = refFile ? `已选定妆图：${refFile.name}` : "未选择定妆图";
  $("btnClearRef").hidden = !refFile;
  $("btnSkipAudition").disabled = !refFile;

  const bgmFile = $("bgmAudioInput").files[0] || null;
  $("bgmAudioName").textContent = bgmFile ? `已选配乐：${bgmFile.name}` : "不上传则由模型自动生成背景音";
  $("btnClearBgm").hidden = !bgmFile;
}

function stateLabel(st) {
  const map = {
    running: ["运行中", "pill ok"],
    waiting_gpu: ["排队抢 T4 中", "pill warn"],
    awaiting_anchor: ["等待选帧锁定", "pill warn"],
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
    return "⚙️ 显卡热身完成，马上开始画画...";
  }
  if (/Loading Model/i.test(txt)) {
    if (/FL2VA/i.test(txt)) return "📦 正在把试镜模型搬进显卡，马上开工...";
    if (/Ref2VA/i.test(txt)) return "📦 正在把连拍锁脸模型搬进显卡，马上开工...";
    return "📦 正在把视频模型搬进显卡，马上开工...";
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
  if (/Latent Upscaling|Upscaling H3 latent/i.test(txt)) {
    return `🔍 ${winTag}初稿画好了，正在放大成高清尺寸...`;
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
    job.state === "running" || job.state === "waiting_gpu" || job.state === "awaiting_anchor";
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

  const kaBar = $("keepaliveBar");
  if (job.state === "awaiting_anchor") {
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

  // Live Preview Box (active only during running after GPU runtime is acquired)
  const lpBox = $("livePreviewBox");
  if (lpBox) {
    const hasLiveRuntime = Boolean(job.active_runtime && job.active_runtime.account);
    if (job.state === "running" && hasLiveRuntime) {
      lpBox.hidden = false;
      const autoChk = $("autoPreviewCheck");
      if (autoChk) autoChk.checked = job.auto_preview !== false;
      const lpImg = $("livePreviewImg");
      const lpHint = $("livePreviewHint");
      if (job.live_preview_url) {
        if (lpImg.getAttribute("data-src") !== job.live_preview_url) {
          lpImg.src = job.live_preview_url;
          lpImg.setAttribute("data-src", job.live_preview_url);
        }
        lpImg.hidden = false;
        lpHint.textContent = `最近预览更新：${job.live_preview_at || "刚刚"}（去噪中间帧，仅供构图/人物实时确认）`;
      } else {
        lpImg.hidden = true;
        lpHint.textContent = "等待进入去噪阶段后自动显示实时预览帧（也可点右侧按钮手动抓取）...";
      }
    } else {
      lpBox.hidden = true;
    }
  }

  // Audition Panel
  const audPanel = $("auditionPanel");
  const aud = job.audition || {};
  const frames = Array.isArray(aud.frames) ? aud.frames : [];
  if (job.state === "awaiting_anchor" && frames.length > 0) {
    audPanel.hidden = false;
    if (aud.video_url && $("auditionVideo").getAttribute("data-src") !== aud.video_url) {
      $("auditionVideo").src = aud.video_url;
      $("auditionVideo").setAttribute("data-src", aud.video_url);
    }
    const dlAud = $("btnDownloadAudition");
    if (dlAud && aud.video_url) {
      dlAud.href = `${aud.video_url}?download=1`;
      dlAud.hidden = false;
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

  // Acts strips
  const actsList = $("actsProgressList");
  actsList.replaceChildren();
  for (const act of job.acts || []) {
    const item = document.createElement("div");
    item.className = "act-status-card";
    const head = document.createElement("strong");
    head.textContent = `第 ${act.act_index} 幕 · ${actStatusZh(act.status)}`;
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

  const paused = state.jobs.find((j) => j.state === "paused");
  if (paused) {
    $("resumeBanner").hidden = false;
    $("resumeBannerText").textContent = `${paused.title} (${paused.duration_sec}s · ${paused.progress_pct}%)`;
    $("btnResumeBanner").setAttribute("data-job-id", paused.job_id);
  } else {
    $("resumeBanner").hidden = true;
  }

  for (const j of state.jobs) {
    const row = document.createElement("div");
    row.className = "history-item";
    const left = document.createElement("div");
    const title = document.createElement("strong");
    title.textContent = `${j.title || j.job_id} (${j.duration_sec}s · ${String(j.mode || "free").toUpperCase()} · ${j.gpu})`;
    const sub = document.createElement("div");
    sub.className = "hint";
    sub.textContent = `${j.created_at || ""} · ${j.status_text || ""}`;
    left.appendChild(title);
    left.appendChild(sub);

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
    viewBtn.addEventListener("click", () => {
      renderActiveJob(j);
      restoreJobPrompts(j);
    });
    right.appendChild(viewBtn);

    if (j.state === "paused" || j.state === "failed" || j.state === "cancelled") {
      const hasCompletedAct =
        Array.isArray(j.acts) && j.acts.some((a) => a.status === "done" || a.status === "completed");
      if (hasCompletedAct || j.phase === "production" || j.drive_cache || (j.audition && j.audition.mp4_path)) {
        const resBtn = document.createElement("button");
        resBtn.type = "button";
        resBtn.className = "btn small primary";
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
    (j) => j.state === "running" || j.state === "waiting_gpu" || j.state === "awaiting_anchor"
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
      const staleBuild = Boolean(data.build_id && data.disk_build_id && data.build_id !== data.disk_build_id);
      const staleApi = Number(data.api_version || 1) < 2;
      rb.hidden = !(staleBuild || staleApi);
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
  state.templates = data.templates || {};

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

  if (!$("sceneLockInput").value.trim() && state.templates.dance) {
    applyTemplate("dance");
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
    if (state.activeJobId) {
      const updated = state.jobs.find((j) => j.job_id === state.activeJobId);
      if (updated) renderActiveJob(updated);
    } else if (state.jobs.length > 0) {
      const live = state.jobs.find(
        (j) => j.state === "running" || j.state === "waiting_gpu" || j.state === "awaiting_anchor"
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

  const refFile = $("refImageInput").files[0] || null;
  if (skipAudition && !refFile) {
    showFormError("必须先选择一张主角定妆参考图，才能跳过 5 秒试镜直接全片连拍。");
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

  const acts = [
    $("act1Input").value.trim(),
    $("act2Input").value.trim(),
    $("act3Input").value.trim(),
    $("act4Input").value.trim(),
  ];

  const fd = new FormData();
  fd.append("mode", state.mode);
  fd.append("accounts_json", JSON.stringify(accounts));
  fd.append("account_tiers_json", JSON.stringify(tiers));
  fd.append("gpu", state.mode === "free" ? "T4" : ($("gpuSelect").value || "L4"));
  fd.append("high_mem", state.mode === "pro" && $("highMemCheck").checked ? "true" : "false");
  fd.append("duration_sec", String(getSelectedDuration()));
  fd.append("preset_key", $("presetSelect").value || "balanced");
  fd.append("scene_lock", sceneLock);
  fd.append("acts_json", JSON.stringify(acts));
  fd.append("soundscape", $("soundscapeInput").value.trim());
  fd.append("seed", String(parseInt($("seedInput").value || "2028", 10) || 2028));
  fd.append("title", $("titleInput").value.trim());
  fd.append("skip_audition", skipAudition ? "true" : "false");
  fd.append("wait_policy", $("waitPolicySelect").value || "balanced_15m");
  fd.append("audition_preset", ($("auditionPresetSelect") && $("auditionPresetSelect").value) || "balanced");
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
  if (refFile) fd.append("ref_image", refFile);
  const bgmFile = $("bgmAudioInput").files[0] || null;
  if (bgmFile) fd.append("bgm_audio", bgmFile);

  const btnStart = $("btnStartAudition");
  const btnSkip = $("btnSkipAudition");
  btnStart.disabled = true;
  btnSkip.disabled = true;
  try {
    const res = await apiJson("/api/jobs", { method: "POST", body: fd });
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
    btnSkip.disabled = !$("refImageInput").files[0];
  }
}

function applyDrivePreferences(prefs) {
  if (!prefs || typeof prefs !== "object") return;
  state.drivePrefs = {
    drive_cache_enabled: prefs.drive_cache_enabled !== false,
    drive_cache_account: String(prefs.drive_cache_account || "auto").trim() || "auto",
    drive_cache_preferred: String(prefs.drive_cache_preferred || "").trim(),
    drive_check_updates: prefs.drive_check_updates !== false,
  };
  if ($("driveCacheCheck")) {
    $("driveCacheCheck").checked = state.drivePrefs.drive_cache_enabled;
    if ($("driveCacheOptions")) {
      $("driveCacheOptions").hidden = !state.drivePrefs.drive_cache_enabled;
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
      const freeTxt = res.storage_free_gb ? ` · 剩余 ${res.storage_free_gb} GB` : "";
      const tier = res.storage_tier || (res.allow_ckpt_cache === false ? "checkpoint_only" : "full_cache");
      if (tier === "checkpoint_only") {
        hint.style.color = "var(--pro-fg)";
        hint.textContent = `☁️ 轻量断点模式：${res.account}${freeTxt}（<60GB 禁传 14GB 模型防爆 Gmail · 仅备份分幕断点）`;
      } else {
        hint.style.color = "var(--free-fg)";
        hint.textContent = `☁️ 完整缓存就绪：${res.account}${freeTxt}（模型缓存 + 分幕断点 · 与算力池解耦可独立选号）`;
      }
    } else {
      hint.style.color = "var(--pro-fg)";
      hint.textContent = `⚠️ 当前未就绪：${(res && res.reason) || "请按下方引导完成启用"}`;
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
    syncPresetOptionLabels();
    updateEtaBadge();
    markSpecFormEditedByUser();
  });
  $("presetSelect").addEventListener("change", () => {
    updateEtaBadge();
    markSpecFormEditedByUser();
  });
  if ($("auditionPresetSelect")) {
    $("auditionPresetSelect").addEventListener("change", () => {
      updateEtaBadge();
      markSpecFormEditedByUser();
    });
  }
  if ($("driveCacheCheck") && $("driveCacheOptions")) {
    $("driveCacheCheck").addEventListener("change", () => {
      $("driveCacheOptions").hidden = !$("driveCacheCheck").checked;
      saveDrivePreferences();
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
        // Re-check with auto_enable=true so preferred Drive account is enabled and promoted immediately
        loadDriveStatus(true);
      } else {
        loadDriveStatus(true);
      }
    });
  }
  document.querySelectorAll('input[name="duration_sec"]').forEach((r) => {
    r.addEventListener("change", () => {
      updateActVisibility();
      markSpecFormEditedByUser();
    });
  });

  document.querySelectorAll(".tpl-btn").forEach((btn) => {
    btn.addEventListener("click", () => applyTemplate(btn.getAttribute("data-tpl")));
  });

  ["sceneLockInput", "act1Input", "act2Input", "act3Input", "act4Input"].forEach((id) => {
    $(id).addEventListener("input", checkHallucinationWarning);
  });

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
        body: JSON.stringify({ anchor_choice: choice }),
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
        if (res.ok && res.url) {
          const img = $("livePreviewImg");
          img.src = res.url;
          img.setAttribute("data-src", res.url);
          img.hidden = false;
          if (hint) hint.textContent = `手动抓取成功（${res.updated_at || "刚刚"}）`;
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
  if ($("goalModeCheck")) {
    $("goalModeCheck").addEventListener("change", () => {
      if ($("goalModeOptions")) $("goalModeOptions").hidden = !$("goalModeCheck").checked;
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
    (j) => j.state === "running" || j.state === "waiting_gpu" || j.state === "awaiting_anchor"
  );
  const pending = (state.jobs || []).find(
    (j) => j.auto_resume_pending && j.state === "paused" && !state.autoResumeDismissed.has(j.job_id)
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

  state.pollTimer = window.setInterval(async () => {
    const prevState = state.activeJob ? state.activeJob.state : "";
    let newState = prevState;
    if (state.activeJobId) {
      try {
        const res = await apiJson(`/api/jobs/${encodeURIComponent(state.activeJobId)}`);
        if (res && res.job) {
          renderActiveJob(res.job);
          newState = res.job.state;
        }
      } catch {
        // Ignore transient poll error
      }
    }
    const isLive =
      newState === "running" || newState === "waiting_gpu" || newState === "awaiting_anchor";
    if (isLive || newState !== prevState) {
      await loadJobs();
    }
  }, 2500);
}

boot();
