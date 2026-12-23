// Storyboard keyframe grid renderer (split from app.js)
// Relies on shared globals from app.js: $, apiJson, renderActiveJob, showFormError.

function renderStoryboardGrid(jobId, keyframes) {
  const grid = $("storyboardGrid");
  if (!grid) return;
  const sig = keyframes.map((k) => `${k.index}:${k.url}:${k.seed || ""}`).join("|");
  if (grid.getAttribute("data-sig") === sig) return;
  grid.setAttribute("data-sig", sig);
  grid.replaceChildren();
  for (const kf of keyframes) {
    const card = document.createElement("div");
    card.className = "storyboard-kf-card";

    const title = document.createElement("div");
    title.className = "storyboard-kf-title";
    title.textContent = `#${kf.index + 1} ${kf.label || ""}`;

    const img = document.createElement("img");
    img.src = kf.url;
    img.alt = title.textContent;

    const ta = document.createElement("textarea");
    ta.className = "storyboard-kf-prompt";
    ta.value = kf.prompt || "";

    const actions = document.createElement("div");
    actions.className = "storyboard-kf-actions";

    const btnRegen = document.createElement("button");
    btnRegen.type = "button";
    btnRegen.className = "btn xs";
    btnRegen.textContent = "🔄 重抽此帧";
    btnRegen.addEventListener("click", async () => {
      btnRegen.disabled = true;
      try {
        const res = await apiJson(`/api/jobs/${encodeURIComponent(jobId)}/storyboard/${kf.index}/regenerate`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ prompt: ta.value.trim() }),
        });
        renderActiveJob(res.job);
      } catch (err) {
        showFormError(`重抽分镜帧失败: ${err.message}`);
      } finally {
        btnRegen.disabled = false;
      }
    });

    const fileInp = document.createElement("input");
    fileInp.type = "file";
    fileInp.accept = "image/*";
    fileInp.hidden = true;
    fileInp.addEventListener("change", async () => {
      const f = fileInp.files && fileInp.files[0];
      if (!f) return;
      const fd = new FormData();
      fd.append("image", f);
      try {
        const res = await apiJson(`/api/jobs/${encodeURIComponent(jobId)}/storyboard/${kf.index}/upload`, {
          method: "POST",
          body: fd,
        });
        renderActiveJob(res.job);
      } catch (err) {
        showFormError(`替换分镜图片失败: ${err.message}`);
      }
    });

    const btnUpload = document.createElement("button");
    btnUpload.type = "button";
    btnUpload.className = "btn xs";
    btnUpload.textContent = "📤 替换图片";
    btnUpload.addEventListener("click", () => fileInp.click());

    actions.appendChild(btnRegen);
    actions.appendChild(btnUpload);
    actions.appendChild(fileInp);

    card.appendChild(title);
    card.appendChild(img);
    card.appendChild(ta);
    card.appendChild(actions);
    grid.appendChild(card);
  }
}

