"""MiniMax-H3 Prompt Engineering Engine: Linter, Auto-Fixer, Deterministic Shot Compiler & BYO-Chat Pack."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Sequence, Tuple

try:
    from .remote_worker import build_director_messages, normalize_h3_ref_tags, parse_director_json
except (ImportError, ValueError):
    from remote_worker import build_director_messages, normalize_h3_ref_tags, parse_director_json

FREEZE_PATTERNS: List[Tuple[str, str, str]] = [
    (r"定格(?:画面|收尾|不动)?", "顺势推进并保持自然律动", "诱发滑窗冻结/PPT 画面"),
    (r"收力停住|停住不动|戛然而止", "顺势滑步卸力并继续压进", "动作骤停会触发滑窗重叠锁死"),
    (r"静止(?:画面|对峙|不动|站立)?", "微幅晃动与持续呼吸推进", "静态词会导致整段画面凝固"),
    (r"并肩站立|原地站立|原地不动|站着不动", "交替迈步移动并转动身位", "原地静止易触发长段冻结"),
    (r"平稳收尾|平静收尾|静止收尾", "镜头持续缓移并伴随衣摆与光影流动", "尾部静止词会把最后 4 秒拉成 PPT"),
    (r"对峙(?:片刻|不动)?", "绕步试探并持续压迫逼近", "静态对峙易导致前 3 秒完全不动"),
    (r"\b(?:freeze\s+frame|still\s+photo|static\s+image|hold\s+still|standing\s+still|stops\s+moving)\b", "continuous natural motion", "Static English trigger causes PPT freeze"),
]

ANTIGRAVITY_PATTERNS: List[Tuple[str, str, str]] = [
    (r"腾空(?:旋身|飞踢|跃起|翻滚|下劈)?", "贴地箭步突进并沉肩横扫", "4-step/6-step 易产生违背重力的空中漂浮"),
    (r"半空(?:连招|翻转|交错|悬浮|滞空)", "地面近身连续格挡与反击", "空中多段连招易造成人物倒悬漂浮"),
    (r"空中(?:翻转|旋转|悬停|倒立|飞跃)", "低重心贴地滑步转身", "空中姿态容易出现肢体物理崩坏"),
    (r"倒悬|悬浮打斗|凌空", "贴地疾冲压低重心", "反重力词会诱发人物悬浮"),
    (r"\b(?:mid-air\s+combo|floating\s+in\s+mid-air|hovering\s+upside\s+down|aerial\s+flip)\b", "grounded fast footwork and forward strike", "Anti-gravity prompt causes floating artifacts"),
]

SHOT_SIZE_TOKENS: List[Tuple[str, str]] = [
    ("wide", r"广角|全景|远景|\bwide\s+shot\b|\bfull\s+shot\b"),
    ("medium", r"中景|\bmedium\s+shot\b"),
    ("closeup", r"近景|特写|微距|\bclose-?up\b"),
    ("low_high", r"低角度仰拍|高空俯拍|俯视|\blow-angle\b|\bhigh-angle\b"),
]

CAMERA_MOTIONS: Dict[str, str] = {
    "track_follow": "The camera tracks smoothly alongside the subject at normal speed",
    "push_in_slow": "The camera pushes in with small amplitude at slow speed",
    "push_in_fast": "The camera pushes in with large amplitude at fast speed",
    "pull_out": "The camera pulls out steadily at normal speed",
    "orbit_left": "The camera arcs left around the subjects with medium amplitude at normal speed",
    "orbit_right": "The camera arcs right around the subjects with medium amplitude at normal speed",
    "handheld_action": "Handheld tracking camera follows the action with energetic subtle shake at fast speed",
    "pan_follow": "The camera pans smoothly across the scene following the motion at normal speed",
    "low_track": "Low-angle tracking camera glides forward keeping both feet grounded in frame",
}

SHOT_SIZES: Dict[str, str] = {
    "wide": "Wide establishing shot",
    "medium_full": "Medium full shot keeping feet grounded",
    "medium": "Medium two-shot",
    "medium_close": "Medium close-up",
    "close_up": "Tight expressive close-up",
    "over_shoulder": "Over-the-shoulder dynamic shot",
}

H3_BLUEPRINTS: Dict[str, Dict[str, Any]] = {
    "gothic_duel_fastcut": {
        "key": "gothic_duel_fastcut",
        "name": "⚔️ 哥特教堂双修女近身对决（6×5s 快切实测架构）",
        "pacing_mode": "fast_cut",
        "recommended_mode": "director_cut_or_storyboard",
        "preset_key": "balanced",
        "duration_sec": 30,
        "scene_lock": (
            "Dark gothic cinema 35mm film aesthetic, 16:9 widescreen, dramatic chiaroscuro candlelight and stained-glass shafts "
            "inside a grand stone cathedral nave with floating dust motes. Two athletic young women in stylized fitted gothic habits: "
            "Fighter A has sleek jet-black hair, black-and-gold trimmed sleeveless habit with fingerless leather gloves; "
            "Fighter B has wavy platinum-blonde hair, white-and-crimson trimmed habit with silver cross chain. "
            "Grounded realistic physics, billowing fabric, crisp skin and cloth texture."
        ),
        "acts": [
            "Medium full shot keeping feet grounded. Fighter A in black-and-gold surges forward across the sunlit stone aisle, delivering a crisp grounded roundhouse kick while Fighter B in white-and-crimson raises both forearms to block, robes whipping outward. The camera tracks right alongside them at fast speed.",
            "Over-the-shoulder dynamic shot. Fighter B pivots off her front foot, deflecting Fighter A's wrist and driving a rapid palm thrust toward Fighter A's shoulder as dust bursts from the stone floor. Handheld tracking camera pushes in with small amplitude at fast speed.",
            "Medium two-shot. Fighter A ducks cleanly beneath the counter-strike, plants her heel firmly, and sweeps low forcing Fighter B to step back rapidly across the stone tiles while stained-glass light sweeps over their faces. The camera arcs left around them at normal speed.",
            "Medium close-up. Both fighters lock forearms in a tense close-quarters grapple, shoulders twisting with visible effort, hair strands flying across determined expressions as candlelight flickers on golden embroidery. The camera orbits right with small amplitude at normal speed.",
            "Low-angle tracking shot keeping both feet firmly on the floor. Fighter B breaks the clinch with a sharp shoulder bump and steps into a decisive cross-block exchange while Fighter A slides half a pace back, leather boots scraping sparks of dust. The camera tracks backward at fast speed.",
            "Tight expressive close-up pulling slightly wider. Both fighters separate into grounded combat stances, chests heaving, eyes locked with fierce mutual respect as cathedral dust motes drift through crimson stained-glass beams and robes sway continuously. The camera pulls out with small amplitude at slow speed.",
        ],
        "soundscape": "Echoing gothic cathedral acoustics, sharp leather boot scrapes on stone tiles, crisp cloth whooshes and martial impact thuds, intense driving cello and choir percussion.",
    },
    "rain_reunion_fastcut": {
        "key": "rain_reunion_fastcut",
        "name": "🎬 雨夜月台反转（6×5s 电影短剧快切）",
        "pacing_mode": "fast_cut",
        "recommended_mode": "director_cut_or_storyboard",
        "preset_key": "balanced",
        "duration_sec": 30,
        "scene_lock": (
            "Cinematic 35mm neo-noir urban drama, 16:9 widescreen. Rain-soaked vintage train station platform at night, "
            "wet cobblestones reflecting warm amber station lamps and cool cyan neon. Protagonist is a young East Asian woman "
            "with shoulder-length black hair, wearing a tailored camel trench coat, cream scarf, carrying a worn brown leather suitcase."
        ),
        "acts": [
            "Medium full shot. She walks briskly under a clear umbrella along the glistening wet platform, rain drumming on the canopy as distant headlights sweep across the tracks. The camera tracks beside her at normal speed.",
            "Medium close-up. Train headlights wash across her face as she turns her head sharply toward the right pillar, tightening her grip on the umbrella handle while rain drips off the rim. The camera pushes in with small amplitude at slow speed.",
            "Tight close-up on her left hand. She slips an engraved silver pocket watch from her trench coat pocket, thumb clicking the lid open to reveal glowing hands against falling rain. Handheld camera holds with subtle organic motion.",
            "Over-the-shoulder shot. She folds the umbrella and steps under the warm amber roof awning as a gloved hand extends a sealed kraft envelope from beside the iron pillar. The camera trucks right at normal speed.",
            "Tight expressive close-up. She tears the envelope open, scans the handwritten note quickly, and breaks into a sharp knowing smile as steam rises behind her from the arriving locomotive. The camera pushes in slowly with small amplitude.",
            "Wide shot. She tucks the letter into her coat, lifts the leather suitcase, and strides decisively toward the brightly lit open train doors as rain shimmers through the warm platform light. The camera pulls out smoothly at slow speed.",
        ],
        "soundscape": "Steady rain on umbrella and stone platform, brisk footsteps splashing puddles, deep approaching train rumble and hiss of brakes, subtle suspenseful cello.",
    },
    "cyber_chase_fastcut": {
        "key": "cyber_chase_fastcut",
        "name": "⚡ 赛博雨夜天台突围（6×5s 高燃动作）",
        "pacing_mode": "fast_cut",
        "recommended_mode": "director_cut_or_storyboard",
        "preset_key": "balanced",
        "duration_sec": 30,
        "scene_lock": (
            "High-budget anime cinema cel-shaded aesthetic, 16:9 widescreen. Neon-drenched cyberpunk rooftop in pouring rain, "
            "cyan and magenta holographic billboards reflecting off wet concrete. Protagonist is an agile silver-haired girl "
            "in a black-and-red techwear jacket and glowing wrist terminal."
        ),
        "acts": [
            "Low-angle tracking shot. The silver-haired runner sprints across the rain-slicked concrete rooftop, boots kicking up neon-lit water spray as red searchlights sweep past behind her. The camera tracks ahead of her at fast speed.",
            "Medium close-up. She slides to a grounded turn behind an exhaust vent, glancing back at the crimson spotlight while pulling a glowing blue data chip from her belt. Handheld camera orbits left at fast speed.",
            "Tight close-up. She snaps the glowing blue chip into her wrist terminal, holographic green progress bars flaring bright across her wet sleeve and determined eyes. The camera pushes in with small amplitude at normal speed.",
            "Medium full shot. She vaults cleanly over a low steel pipe keeping forward momentum, dashing along the service catwalk as rain streaks past flickering neon signs. The camera tracks alongside her at fast speed.",
            "Over-the-shoulder dynamic shot. She shoves open the heavy steel stairwell door, warm orange emergency light flooding out onto the wet rooftop as she ducks inside. The camera pushes forward smoothly at fast speed.",
            "Medium close-up. Inside the softly lit corridor she catches her breath while walking briskly downward, flicking raindrops from her bangs with a confident smirk as the terminal chimes green. The camera tracks backward at normal speed.",
        ],
        "soundscape": "Heavy cyberpunk rainstorm on concrete, energetic synth bass pulse, rapid tactical footsteps splashing puddles, crisp electronic chime and steel door slam.",
    },
}


SHORT_VERB_PATTERN = re.compile(
    r"\b(?:raises?\s+(?:her|his|their|a|the)\s+(?:hand|arm|cross|sword|blade|weapon)|"
    r"opens?\s+(?:her|his|their)\s+eyes|blinks?|nods?|smiles?\s+briefly|holds?\s+up)\b",
    re.IGNORECASE,
)
CONTINUOUS_MOTION_CUES = re.compile(
    r"\b(?:walk|walks|walking|run|runs|running|sprint|sprints|stride|strides|striding|"
    r"track|tracks|tracking|orbit|orbits|arc|arcs|push|pushes|pull|pulls|pan|pans|dolly|"
    r"sway|sways|drift|drifts|flow|flows|sweep|sweeps|across|along|throughout|continuously|"
    r"steadily|surge|surges|pivot|pivots|duck|ducks|slide|slides|vault|vaults)\b",
    re.IGNORECASE,
)


def lint_prompts(
    scene_lock: str,
    acts: Sequence[str],
    *,
    pacing_mode: str = "narrative",
    preset_key: str = "balanced",
    seam_mode: str = "",
    skip_audition: bool = False,
    use_storyboard: bool = False,
) -> Dict[str, Any]:
    """Inspect scene_lock and acts for MiniMax-H3 freeze triggers, anti-gravity risks, and shot-size conflicts."""
    issues: List[Dict[str, Any]] = []
    pm = str(pacing_mode or "narrative").strip().lower()
    pk = str(preset_key or "balanced").strip().lower()
    sm = str(seam_mode or "").strip().lower()

    def _scan_text(text: str, location: str, act_index: int) -> None:
        raw = str(text or "").strip()
        if not raw:
            return
        normalized_ref, cn_ref_cnt = normalize_h3_ref_tags(raw)
        if cn_ref_cnt > 0:
            issues.append(
                {
                    "severity": "warning",
                    "code": "W_CN_REF_TAG",
                    "location": location,
                    "act_index": act_index,
                    "matched": f"{cn_ref_cnt} 个中文参考标签",
                    "suggestion": normalized_ref,
                    "message": f"{location} 含 {cn_ref_cnt} 个中文参考标签（如 <图片1>/<视频1>/<音频1>）：H3 分词器仅识别 <Picture N>/<Video N>/<Audio N>，可自动修复。",
                }
            )
        for pat, repl, reason in FREEZE_PATTERNS:
            m = re.search(pat, raw, re.IGNORECASE)
            if m:
                issues.append(
                    {
                        "severity": "error",
                        "code": "FREEZE_TRIGGER",
                        "location": location,
                        "act_index": act_index,
                        "matched": m.group(0),
                        "suggestion": repl,
                        "message": f"{location} 含易冻结词「{m.group(0)}」：{reason}。建议改为「{repl}」。",
                    }
                )
        for pat, repl, reason in ANTIGRAVITY_PATTERNS:
            m = re.search(pat, raw, re.IGNORECASE)
            if m:
                sev = "error" if pk == "speed" else "warning"
                issues.append(
                    {
                        "severity": sev,
                        "code": "ANTIGRAVITY_RISK",
                        "location": location,
                        "act_index": act_index,
                        "matched": m.group(0),
                        "suggestion": repl,
                        "message": f"{location} 含反重力动作「{m.group(0)}」：{reason}。建议改为「{repl}」。",
                    }
                )
        if act_index >= 0:
            if pm != "fast_cut":
                hit_sizes = [name for name, spat in SHOT_SIZE_TOKENS if re.search(spat, raw, re.IGNORECASE)]
                if len(hit_sizes) >= 3:
                    issues.append(
                        {
                            "severity": "warning",
                            "code": "PW_SHOT_CONFLICT",
                            "location": location,
                            "act_index": act_index,
                            "matched": ", ".join(hit_sizes),
                            "suggestion": "改用 fast_cut (5s/镜) 或在单幕内锁定统一景别",
                            "message": f"{location} 在连续滑窗（{pm}）内混写了 {len(hit_sizes)} 种景别，容易在 4.2s 窗边界硬切；动作戏建议切至 fast_cut（5s/镜）。",
                        }
                    )
            else:
                if "||" in raw:
                    issues.append(
                        {
                            "severity": "warning",
                            "code": "FAST_CUT_MULTI_BEAT",
                            "location": location,
                            "act_index": act_index,
                            "matched": "||",
                            "suggestion": "每个 5s 单镜仅保留 1 个核心主导动作",
                            "message": f"{location} 在 fast_cut 单镜（5s）中使用了多拍分隔符 `||`，违反 H3 每镜单动作原则。",
                        }
                    )
            m_sv = SHORT_VERB_PATTERN.search(raw)
            if m_sv and not CONTINUOUS_MOTION_CUES.search(raw):
                issues.append(
                    {
                        "severity": "warning",
                        "code": "W_SHORT_VERB",
                        "location": location,
                        "act_index": act_index,
                        "matched": m_sv.group(0),
                        "suggestion": "补充持续位移或运镜（如 steadily walks forward / camera tracks smoothly）避免后半段定格",
                        "message": f"{location} 仅描述了约 1 秒瞬时姿势「{m_sv.group(0)}」且缺少持续位移/运镜词，5 秒后半段易进入静态定格。",
                    }
                )

    _scan_text(scene_lock, "场景锁定", -1)
    act_primary_shots: List[str] = []
    for i, act_txt in enumerate(acts or []):
        _scan_text(act_txt, f"第 {i + 1} 幕/镜", i)
        hit_s = [name for name, spat in SHOT_SIZE_TOKENS if re.search(spat, str(act_txt or ""), re.IGNORECASE)]
        act_primary_shots.append(hit_s[0] if hit_s else "")

    if sm == "continuous" and not use_storyboard and len(act_primary_shots) >= 2:
        for i in range(1, len(act_primary_shots)):
            prev_s, curr_s = act_primary_shots[i - 1], act_primary_shots[i]
            if prev_s and curr_s and prev_s != curr_s:
                issues.append(
                    {
                        "severity": "warning",
                        "code": "W_CONT_SHOT_JUMP",
                        "location": f"第 {i + 1} 幕/镜",
                        "act_index": i,
                        "matched": f"{prev_s} -> {curr_s}",
                        "suggestion": "连续尾帧衔接模式建议保持相邻幕同景别，或改用首尾分镜/自定义起止帧切镜",
                        "message": f"第 {i}->{i + 1} 幕在连续尾帧模式（continuous）下发生景别跳变（{prev_s} -> {curr_s}），易引发首秒闪切后定格。",
                    }
                )

    if skip_audition and not use_storyboard:
        issues.append(
            {
                "severity": "warning",
                "code": "W_AUDITION_RISK",
                "location": "参数组合",
                "act_index": -1,
                "matched": "skip_audition",
                "suggestion": "若上传的是纯色背景立绘/竖图，建议先跑试镜入景或改用 16:9 带环境构图首帧",
                "message": "已勾选跳过试镜（skip_audition）：参考图将直接作为第 1 幕第 0 帧，若为黑底/白底立绘或非目标画幅易导致开场闪切。",
            }
        )

    if pm != "fast_cut" and pk == "speed":
        issues.append(
            {
                "severity": "warning",
                "code": "PW_SPEED_FREEZE_RISK",
                "location": "参数组合",
                "act_index": -1,
                "matched": f"{pm} + speed",
                "suggestion": "动作戏建议改用 fast_cut + balanced (6步)",
                "message": "多滑窗长镜（15s）叠加 4步极速蒸馏（speed）极易触发尾窗冻结；建议动作/剧情短片改用 fast_cut（5s/镜）+ balanced（6步）。",
            }
        )

    errors = sum(1 for x in issues if x["severity"] == "error")
    warnings = sum(1 for x in issues if x["severity"] == "warning")
    score = max(0, 100 - errors * 22 - warnings * 10)
    return {
        "ok": errors == 0,
        "score": score,
        "errors": errors,
        "warnings": warnings,
        "issues": issues,
    }


def auto_fix_prompts(
    scene_lock: str,
    acts: Sequence[str],
    *,
    pacing_mode: str = "fast_cut",
    preset_key: str = "balanced",
) -> Dict[str, Any]:
    """Deterministically scrub freeze and anti-gravity triggers from scene_lock and acts."""
    def _clean(text: str) -> str:
        out, _ = normalize_h3_ref_tags(str(text or "").strip())
        for pat, repl, _ in FREEZE_PATTERNS:
            out = re.sub(pat, repl, out, flags=re.IGNORECASE)
        for pat, repl, _ in ANTIGRAVITY_PATTERNS:
            out = re.sub(pat, repl, out, flags=re.IGNORECASE)
        return re.sub(r"\s{2,}", " ", out).strip()

    fixed_lock = _clean(scene_lock)
    fixed_acts = [_clean(a) for a in (acts or [])]
    report = lint_prompts(fixed_lock, fixed_acts, pacing_mode=pacing_mode, preset_key=preset_key)
    return {
        "scene_lock": fixed_lock,
        "acts": fixed_acts,
        "lint": report,
    }


def compile_structured_shots(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Tier 3 Zero-AI Deterministic Shot Compiler: assemble structured slots into H3-compliant English prompts."""
    style = str(payload.get("style") or "Cinematic 35mm film aesthetic, crisp natural lighting").strip()
    aspect = str(payload.get("aspect_ratio") or "16:9").strip()
    subject = str(payload.get("subject_anchor") or "").strip()
    env = str(payload.get("environment_lighting") or "").strip()
    soundscape = str(payload.get("soundscape") or "Rich natural ambient sound matching every action and footstep.").strip()
    pacing_mode = str(payload.get("pacing_mode") or "fast_cut").strip().lower()
    preset_key = str(payload.get("preset_key") or "balanced").strip().lower()

    lock_parts = [f"{style}, {aspect} widescreen."]
    if env:
        lock_parts.append(env.rstrip(".") + ".")
    if subject:
        lock_parts.append(subject.rstrip(".") + ".")
    lock_parts.append("Grounded realistic physics, continuous organic fabric and hair motion, sharp detail.")
    scene_lock = " ".join(lock_parts)

    raw_shots = payload.get("shots") if isinstance(payload.get("shots"), list) else []
    acts: List[str] = []
    for idx, sh in enumerate(raw_shots, start=1):
        if not isinstance(sh, dict):
            continue
        size_key = str(sh.get("shot_size") or "medium_full").strip()
        size_txt = SHOT_SIZES.get(size_key, size_key)
        cam_key = str(sh.get("camera_motion") or "track_follow").strip()
        cam_txt = CAMERA_MOTIONS.get(cam_key, cam_key)
        action = str(sh.get("subject_action") or "").strip()
        env_rx = str(sh.get("env_reaction") or "").strip()
        if not action:
            action = f"The subject moves purposefully through beat {idx} with continuous grounded momentum"
        pieces = [f"{size_txt.rstrip('.')}.", f"{action.rstrip('.')}."]
        if env_rx:
            pieces.append(f"{env_rx.rstrip('.')}.")
        pieces.append(f"{cam_txt.rstrip('.')}.")
        acts.append(" ".join(pieces))

    if not acts:
        acts = [
            "Medium full shot keeping feet grounded. The subject steps forward briskly into frame with continuous natural momentum. The camera tracks smoothly alongside the subject at normal speed."
        ]

    cleaned = auto_fix_prompts(scene_lock, acts, pacing_mode=pacing_mode, preset_key=preset_key)
    return {
        "scene_lock": cleaned["scene_lock"],
        "acts": cleaned["acts"],
        "soundscape": soundscape,
        "pacing_mode": pacing_mode,
        "lint": cleaned["lint"],
    }


def build_byo_chat_pack(
    idea: str,
    *,
    duration_sec: int = 30,
    pacing_mode: str = "fast_cut",
    num_acts: int = 6,
    beats_per_act: int = 1,
    existing_scene_lock: str = "",
) -> str:
    """Build a zero-cost copy-paste prompt package for any free web AI (Gemini/DeepSeek/ChatGPT)."""
    msgs = build_director_messages(
        idea=idea,
        duration_sec=duration_sec,
        pacing_mode=pacing_mode,
        num_acts=num_acts,
        beats_per_act=beats_per_act,
        existing_scene_lock=existing_scene_lock,
    )
    sys_txt = msgs[0]["content"]
    usr_txt = msgs[1]["content"]
    return (
        "=== 复制以下全部内容发给任意免费网页 AI（Gemini / DeepSeek / ChatGPT）===\n\n"
        f"{sys_txt}\n\n"
        "--- 用户创意需求 ---\n"
        f"{usr_txt}\n"
    )


def import_byo_chat_json(
    raw_text: str,
    *,
    num_acts: int = 6,
    beats_per_act: int = 1,
    pacing_mode: str = "fast_cut",
    preset_key: str = "balanced",
) -> Dict[str, Any]:
    """Parse JSON pasted back from any web AI, run H3 prompt linter & return normalized result."""
    parsed = parse_director_json(raw_text, num_acts=num_acts, beats_per_act=beats_per_act)
    lint = lint_prompts(
        parsed["scene_lock"],
        parsed["acts"],
        pacing_mode=pacing_mode,
        preset_key=preset_key,
    )
    return {
        "scene_lock": parsed["scene_lock"],
        "acts": parsed["acts"],
        "soundscape": parsed["soundscape"],
        "lint": lint,
    }
