// Storyboard keyframe grid renderer (split from app.js)
// Relies on shared globals from app.js: $, apiJson, renderActiveJob, showFormError, showH3Toast.

function _storyboardNotify(msg, kind) {
  if (typeof showH3Toast === "function") {
    showH3Toast(msg, kind || "error");
  }
  if (kind === "error" && typeof showFormError === "function") {
    showFormError(msg);
  }
}

function renderStoryboardGrid(jobId, keyframes) {
  const grid = $("storyboardGrid");
  if (!grid || !Array.isArray(keyframes)) return;
  const sig = keyframes.map((k) => `${k.index}:${k.url}:${k.seed || ""}:${k.status || ""}`).join("|");
  if (grid.getAttribute("data-sig") === sig) return;
  grid.setAttribute("data-sig", sig);

  // Incremental per-frame update: preserve focused or dirty textarea edits across redraws
  const existingCards = new Map();
  grid.querySelectorAll(".storyboard-kf-card[data-kf-index]").forEach((el) => {
    existingCards.set(String(el.getAttribute("data-kf-index")), el);
  });
  const keepIndices = new Set();

  for (const kf of keyframes) {
    const idxKey = String(kf.index);
    keepIndices.add(idxKey);
    const existing = existingCards.get(idxKey);
    if (existing) {
      const titleEl = existing.querySelector(".storyboard-kf-title");
      const nextTitle = `#${kf.index + 1} ${kf.label || ""}`;
      if (titleEl && titleEl.textContent !== nextTitle) titleEl.textContent = nextTitle;

      const imgEl = existing.querySelector("img");
      if (imgEl && imgEl.getAttribute("data-url") !== String(kf.url || "")) {
        imgEl.src = kf.url || "";
        imgEl.setAttribute("data-url", String(kf.url || ""));
        imgEl.alt = nextTitle;
      }

      const taEl = existing.querySelector("textarea.storyboard-kf-prompt");
      if (taEl && document.activeElement !== taEl && taEl.dataset.dirty !== "1") {
        const nextPrompt = kf.prompt || "";
        if (taEl.value !== nextPrompt) taEl.value = nextPrompt;
      }
      grid.appendChild(existing);
      continue;
    }

    const card = document.createElement("div");
    card.className = "storyboard-kf-card";
    card.setAttribute("data-kf-index", idxKey);

    const title = document.createElement("div");
    title.className = "storyboard-kf-title";
    title.textContent = `#${kf.index + 1} ${kf.label || ""}`;

    const img = document.createElement("img");
    img.src = kf.url || "";
    img.setAttribute("data-url", String(kf.url || ""));
    img.alt = title.textContent;

    const ta = document.createElement("textarea");
    ta.className = "storyboard-kf-prompt";
    ta.value = kf.prompt || "";
    ta.addEventListener("input", () => {
      ta.dataset.dirty = "1";
    });

    const actions = document.createElement("div");
    actions.className = "storyboard-kf-actions";

    const btnRegen = document.createElement("button");
    btnRegen.type = "button";
    btnRegen.className = "btn xs";
    btnRegen.textContent = "🔄 重抽此帧";
    btnRegen.addEventListener("click", async () => {
      btnRegen.disabled = true;
      btnRegen.textContent = "重抽中...";
      try {
        const res = await apiJson(`/api/jobs/${encodeURIComponent(jobId)}/storyboard/${kf.index}/regenerate`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ prompt: ta.value.trim() }),
        });
        ta.dataset.dirty = "0";
        renderActiveJob(res.job);
        _storyboardNotify(`已触发第 #${kf.index + 1} 帧重抽`, "ok");
      } catch (err) {
        _storyboardNotify(`重抽分镜帧失败: ${err.message}`, "error");
      } finally {
        btnRegen.disabled = false;
        btnRegen.textContent = "🔄 重抽此帧";
      }
    });

    const fileInp = document.createElement("input");
    fileInp.type = "file";
    fileInp.accept = "image/*";
    fileInp.hidden = true;

    const btnUpload = document.createElement("button");
    btnUpload.type = "button";
    btnUpload.className = "btn xs";
    btnUpload.textContent = "📤 替换图片";
    btnUpload.addEventListener("click", () => fileInp.click());

    fileInp.addEventListener("change", async () => {
      const f = fileInp.files && fileInp.files[0];
      if (!f) return;
      btnUpload.disabled = true;
      btnRegen.disabled = true;
      btnUpload.textContent = "上传中...";
      const fd = new FormData();
      fd.append("image", f);
      try {
        const res = await apiJson(`/api/jobs/${encodeURIComponent(jobId)}/storyboard/${kf.index}/upload`, {
          method: "POST",
          body: fd,
        });
        renderActiveJob(res.job);
        _storyboardNotify(`已替换第 #${kf.index + 1} 帧图片`, "ok");
      } catch (err) {
        _storyboardNotify(`替换分镜图片失败: ${err.message}`, "error");
      } finally {
        fileInp.value = "";
        btnUpload.disabled = false;
        btnRegen.disabled = false;
        btnUpload.textContent = "📤 替换图片";
      }
    });

    actions.appendChild(btnRegen);
    actions.appendChild(btnUpload);
    actions.appendChild(fileInp);

    card.appendChild(title);
    card.appendChild(img);
    card.appendChild(ta);
    card.appendChild(actions);
    grid.appendChild(card);
  }

  for (const [idxKey, el] of existingCards.entries()) {
    if (!keepIndices.has(idxKey)) el.remove();
  }
}
