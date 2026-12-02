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
};

const HALLUCINATION_WORDS = ["骑马", "horse", "riding", "reins", "gallop", "马匹"];
const GPU_SPEED_MULT = { T4: 1.0, L4: 0.48, G4: 0.42, A100: 0.25, H100: 0.16 };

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
  const mult = GPU_SPEED_MULT[gpu] || 1.0;
  const actSec = dur === 5 ? 5 : 15;
  const minPerAct = preset.t4_min_per_5s * (actSec / 5.0) * mult;
  const totalMin = Math.max(1, Math.round(minPerAct * durInfo.acts));
  const maxMin = Math.max(totalMin + 2, Math.round(totalMin * 1.25));
  const audMin = Math.max(1, Math.round(audPresetObj.t4_min_per_5s * mult));
  const reuseTip =
    dur === 5 && presetKey === audPreset
      ? "（5 秒成片与试镜同档，选帧后直接复用零重拍）"
      : `（第 1 步试镜热机约 ${audMin} 分钟）`;
  const coldTip = "；新开机首次拉取 ~22GB 权重约需额外 +11–13 分钟";
  const free720Tip =
    state.mode === "free" && presetKey === "quality"
      ? " · Free T4 720p 可零 OOM 运行但单幕极慢，长片建议 480p 均衡/精修。"
      : "。";
  $("etaBadge").textContent =
    `预计正式连拍耗时：${dur} 秒 (${durInfo.acts} 幕) · ${gpu} 热机约 ${totalMin}–${maxMin} 分钟${reuseTip}${coldTip}${free720Tip}`;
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

function restoreJobPrompts(job) {
  if (!job) return;
  if (job.duration_sec != null) {
    const durRadio = document.querySelector(`input[name="duration_sec"][value="${job.duration_sec}"]`);
    if (durRadio) durRadio.checked = true;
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
  $("jobStatusText").textContent = job.status_text || (job.error ? `失败：${job.error}` : "-");

  const isRunningOrWaiting =
    job.state === "running" || job.state === "waiting_gpu" || job.state === "awaiting_anchor";
  $("btnCancelJob").hidden = !isRunningOrWaiting;
  $("btnReleaseRuntime").hidden = !(job.active_runtime && job.active_runtime.account);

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
    head.textContent = `第 ${act.act_index} 幕 · ${act.status}`;
    const body = document.createElement("div");
    body.className = "hint";
    body.textContent = `${act.account ? `[${act.account}] ` : ""}${act.message || ""}`;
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

  $("jobLogsPre").textContent = (job.logs || []).join("\n");
  $("jobLogsPre").scrollTop = $("jobLogsPre").scrollHeight;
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
      if (hasCompletedAct || j.phase === "production") {
        const resBtn = document.createElement("button");
        resBtn.type = "button";
        resBtn.className = "btn small primary";
        resBtn.textContent = "断点续拍";
        resBtn.addEventListener("click", () => resumeJobById(j.job_id));
        right.appendChild(resBtn);
      }
    }

    row.appendChild(left);
    row.appendChild(right);
    list.appendChild(row);
  }
}

async function resumeJobById(jobId) {
  showFormError("");
  try {
    const tiers = {};
    for (const acc of state.accounts) {
      tiers[acc.account] = acc.tier || "free";
    }
    const payload = {
      accounts: [...state.selectedAccounts],
      account_tiers: tiers,
      drive_cache: $("driveCacheCheck") ? Boolean($("driveCacheCheck").checked) : true,
      drive_cache_account: ($("driveCacheAccountSelect") && $("driveCacheAccountSelect").value) || "auto",
      drive_check_updates: $("driveCheckUpdatesCheck") ? Boolean($("driveCheckUpdatesCheck").checked) : true,
      wait_policy: ($("waitPolicySelect") && $("waitPolicySelect").value) || "balanced_15m",
    };
    const data = await apiJson(`/api/jobs/${encodeURIComponent(jobId)}/resume`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    renderActiveJob(data.job);
    await loadJobs();
  } catch (err) {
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
    if (state.activeJobId) {
      const updated = state.jobs.find((j) => j.job_id === state.activeJobId);
      if (updated) renderActiveJob(updated);
    } else if (state.jobs.length > 0) {
      const live = state.jobs.find((j) => j.state === "running" || j.state === "awaiting_anchor");
      if (live) renderActiveJob(live);
    }
  } catch {
    // Ignore transient poll errors
  }
}

async function submitJob(skipAudition, forceInterrupt = false) {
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
      state.conflictMode = "submit";
      state.pendingSkipAudition = Boolean(skipAudition);
      $("conflictDialogSummary").textContent = err.message;
      const listEl = $("conflictDialogList");
      listEl.replaceChildren();
      for (const c of (err.data.conflicts || [])) {
        const line = document.createElement("div");
        const stTxt = c.state === "awaiting_anchor" ? "等待选帧锁定" : "运行中";
        line.textContent = `• [${c.account}] ${c.title || c.job_id || "在线实例"}（${stTxt} · ${c.hardware || "GPU"}）`;
        listEl.appendChild(line);
      }
      $("conflictDialog").showModal();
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
      hint.style.color = "var(--free-fg)";
      hint.textContent = `☁️ 已就绪：${res.account}${freeTxt}（目录 ColabMiniMaxH3_Cache）`;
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

  $("gpuSelect").addEventListener("change", updateEtaBadge);
  $("presetSelect").addEventListener("change", updateEtaBadge);
  if ($("auditionPresetSelect")) {
    $("auditionPresetSelect").addEventListener("change", updateEtaBadge);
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
    r.addEventListener("change", updateActVisibility);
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
      await submitJob(state.pendingSkipAudition, true);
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
}

async function boot() {
  wireEvents();
  renderModeControls();
  updateUploadControls();
  await Promise.all([loadHealth(), loadPresets(), loadAccounts(false), loadJobs()]);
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
