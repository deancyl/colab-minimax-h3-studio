from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = ROOT / "src" / "static"


class WebUiP0P1ContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
        cls.css = (STATIC_DIR / "styles.css").read_text(encoding="utf-8")
        cls.app_js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
        cls.ux_js = (STATIC_DIR / "workbench_ux.js").read_text(encoding="utf-8")
        cls.sb_js = (STATIC_DIR / "storyboard_grid.js").read_text(encoding="utf-8")

    # 1. SSOT gpu_preset_matrix + routing + steps/X2 VAE copy
    def test_ssot_gpu_preset_matrix_and_routing(self) -> None:
        self.assertIn("_normalizeServerPresetMatrix", self.app_js)
        self.assertIn("data.gpu_preset_matrix", self.app_js)
        self.assertIn("getEffectiveGpuPresetMatrix", self.app_js)
        # G4 and A100+highMem route to a100_80g
        self.assertIn('gpu === "H100" || gpu === "G4" || (gpu === "A100" && highMem)', self.app_js)
        # Fallback copy matches worker: 4 steps 80G speed, 18 steps 80G quality, 8+3 40G quality, native X2 VAE for Pro
        self.assertIn("18步零LoRA", self.app_js)
        self.assertIn("8+3 两阶段", self.app_js)
        self.assertIn("原生 X2 VAE", self.app_js)
        self.assertIn("Profile 1 · 4步", self.app_js)
        # highMemCheck triggers syncPresetOptionLabels
        m_hm = re.search(r'\$\("highMemCheck"\)\.addEventListener\("change", \(\) => \{([^}]+)\}', self.app_js)
        self.assertIsNotNone(m_hm)
        self.assertIn("syncPresetOptionLabels()", m_hm.group(1))

    # P0-1: #btnSingleBeatExpand uses #aiDirectorDrawer instead of hidden #tabPanelDirector
    def test_p0_1_single_beat_expand_uses_inline_drawer(self) -> None:
        m = re.search(r'\$\("btnSingleBeatExpand"\)\.addEventListener\("click", \(\) => \{([\s\S]*?)\n    \}\);', self.app_js)
        self.assertIsNotNone(m)
        body = m.group(1)
        self.assertIn("openAiDrawer", body)
        self.assertNotIn('switchWorkbenchTab("director")', body)
        self.assertIn("展开 AI 帮写", self.html)
        self.assertIn("展开 AI 帮写", self.ux_js)
        self.assertIn("收起 AI 帮写", self.ux_js)

    # P0-2: Ref files SSOT via H3WorkbenchUx.getRefFiles()
    def test_p0_2_ref_files_ssot(self) -> None:
        self.assertIn("function getSelectedRefFilesSSOT()", self.app_js)
        self.assertIn("H3WorkbenchUx.getRefFiles", self.app_js)
        self.assertNotIn('$("refImageInput").files[0]', self.app_js)

    # P0-3: submitRemixJob hybrid isolation
    def test_p0_3_submit_remix_hybrid_isolation(self) -> None:
        m = re.search(r'async function submitRemixJob\([\s\S]*?const res = await apiJson', self.app_js)
        self.assertIsNotNone(m)
        body = m.group(0)
        self.assertIn('const compatMode = state.mode === "pro" ? "pro" : "free"', body)
        self.assertIn('fd.append("compute_mode", state.mode)', body)
        self.assertIn('state.mode === "pro" ? ($("gpuSelect").value || "L4") : "T4"', body)

    # P0-4: #btnFinalUpgradeHq checks option existence before switching
    def test_p0_4_upgrade_hq_guards_missing_option(self) -> None:
        m = re.search(r'\$\("btnFinalUpgradeHq"\)\.addEventListener\("click", \(\) => \{([\s\S]*?)\n    \}\);', self.app_js)
        self.assertIsNotNone(m)
        body = m.group(1)
        self.assertIn('o.value === "quality_480p"', body)
        self.assertIn("showH3Toast", body)

    # P0-5: Decouple simpleAutoFinishCheck from silently locking persistent wait policy
    def test_p0_5_simple_autofinish_decoupled_wait_policy(self) -> None:
        self.assertIn('id="simpleWaitPolicySelect"', self.html)
        self.assertIn('simpleWaitPolicySelect', self.ux_js)
        m = re.search(r'const syncAutoFinish = \(\) => \{([\s\S]*?)\n  \};', self.app_js)
        self.assertIsNotNone(m)
        self.assertNotIn("syncGoalWaitPolicyLink", m.group(1))

    # P0-6: Narrow screen keeps #btnAddAccount visible + empty state bind button
    def test_p0_6_narrow_screen_add_account_accessible(self) -> None:
        self.assertNotIn("body.ui-simple .topbar #btnAddAccount", self.css)
        self.assertIn("account-empty-bind", self.app_js)
        self.assertIn('$("btnAddAccount").click()', self.app_js)

    # P1: Scenario sync, rhythm cards don't overwrite duration, Pro cinema guard, history split, ETA, toast, dead polling
    def test_p1_ux_improvements(self) -> None:
        self.assertIn("function syncTopScenarioCards()", self.app_js)
        self.assertIn("pro_cinema", self.app_js)
        self.assertIn("当前尚未绑定 Pro 账号", self.app_js)
        # Rhythm cards must not force dur30
        m_sc = re.search(r'#scenarioCards \.scenario-card[\s\S]*?if \(sc === "drama_fast"\)', self.app_js)
        self.assertIsNotNone(m_sc)
        self.assertNotIn('dur30', m_sc.group(0))
        # History split view vs load config
        self.assertIn('"载入配置"', self.app_js)
        # Simple mode ETA visible
        self.assertIn('id="simpleEtaHint"', self.html)
        self.assertNotIn("body.ui-simple #etaBadge", self.css)
        # Global toast host & helper
        self.assertIn('id="h3ToastHost"', self.html)
        self.assertIn("function showH3Toast(", self.app_js)
        self.assertIn("global.showH3Toast", self.ux_js)
        # Dead 2.5s readiness polling removed & hybrid filter fixed
        self.assertNotIn("setInterval(syncReadinessFromState, 2500)", self.app_js)
        self.assertNotIn('(a.tier || "free") === state.mode', self.app_js)

    # P2: Storyboard incremental update & upload loading, live preview pause/lightbox/onerror, BYO dialog, CSS cleanup
    def test_p2_polish_contracts(self) -> None:
        self.assertIn("data-kf-index", self.sb_js)
        self.assertIn("ta.dataset.dirty", self.sb_js)
        self.assertIn("上传中...", self.sb_js)
        self.assertIn('id="previewLightboxDialog"', self.html)
        self.assertIn('id="byoJsonDialog"', self.html)
        self.assertIn('id="byoJsonTextarea"', self.html)
        self.assertIn('mouseenter', self.app_js)
        self.assertIn('mouseleave', self.app_js)
        self.assertIn('byoJsonDialog', self.app_js)
        self.assertNotIn('window.prompt("请粘贴网页 AI 返回的 JSON', self.app_js)
        self.assertNotIn(".workflow-quick-strip", self.css)
        self.assertIn("max-width: 1439px", self.css)
        self.assertIn("max-height: 160px;", self.css)


if __name__ == "__main__":
    unittest.main()
