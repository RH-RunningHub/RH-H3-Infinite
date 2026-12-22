"""Deterministic Official MiniMax-H3 `9+3` (`ref-en.txt`) & `0-Ref` (`base-en.txt`) Compiler + Firewall (`compiler.py`).

Guarantees 100.0% 1-to-1 alignment between:
  1. The ordered `list[RefSpec]` passed to 1-GPU / Multi-GPU engines, AND
  2. The `<Picture 1..9>`, `<Video 1..3>`, `<Audio 1..3>`, `<Subject 1..N>`, `(S1..S3)` tags
     inside the compiled MiniMax-H3 prompt!

Preserves the complete MasterDirector v4.1 `< 5ms` deterministic firewall:
  - 1-to-1 slot bounds & orphan checks
  - Outfit-override & banned-attribute leak detection
  - 3D subject orientation / back-facing confrontation consistency
  - Style-contamination, anti-slowmo, stray intra-shot timestamp & meta-leak checks
  - Non-empty `[Shot 1]` + `[Shot 2]` cut header check
  - Paired contrasting wardrobe dual-color attribution lock (Rule 10b)
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

from rh_infinite.serve.protocol import (
    MAX_AUDIO_REFS,
    MAX_IMAGE_REFS,
    MAX_TOTAL_REFS,
    MAX_VIDEO_REFS,
    RefSpec,
    validate_9plus3_refs,
)

from .schema import (
    AssetRegistry,
    AudioRefBinding,
    ProjectSpec,
    VideoRefBinding,
    VisualRefBinding,
    WindowPlan,
    WindowRefManifest,
)

META_FORBIDDEN_RE = re.compile(
    r"\b(?:video\s*clip|this\s*video|video\s*segment|(?:previous|prior)\s+window(?:'s\s+end)?|window\s*\d+|4\.25s|time\s*window)\b|这个视频|本视频|视频片段|时间窗口",
    re.IGNORECASE,
)
TILDE_RE = re.compile(r"[~～]+")
DUP_PUNCT_RE = re.compile(r"([!?！？])\1+")

_TOXIC_SYNTH_AUDIO_RE = re.compile(
    r"\b(?:cello|violin|viola|strings?\s+swell|staccato|orchestr\w*|piano\s+(?:score|melody|notes)|synth\w*|sub[-\s]?bass|"
    r"bass\s+drone|drone|ventilation\s+hum|electrical\s+hum|siren|alarm|klaxon|screech\w*|rising\s+in\s+pitch|"
    r"sustained\s+note|electronic\s+pulse|pulsing\s+bass|tension\s+swell|metallic\s+buzz|"
    r"chimes?|bell\s+tone|ethereal|crystalline|vacuum\s+suction)\b",
    re.IGNORECASE,
)


def _sanitize_diegetic_soundscape(text: str) -> str:
    """Keep crisp, realistic physical diegetic foley & ambience; remove synthetic tonal triggers."""
    clean = _sanitize_prose(text)
    if not clean:
        return "Natural environmental ambience and subtle realistic physical foley."
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean) if s.strip()]
    kept_sents: list[str] = []
    for sent in sentences:
        if not _TOXIC_SYNTH_AUDIO_RE.search(sent):
            kept_sents.append(sent)
        else:
            clauses = [c.strip(" ,.;:") for c in re.split(r"[,;]", sent) if c.strip()]
            safe_clauses = [c for c in clauses if not _TOXIC_SYNTH_AUDIO_RE.search(c)]
            if safe_clauses:
                kept_sents.append(", ".join(safe_clauses) + ".")
    if not kept_sents:
        return "Natural environmental ambience and subtle realistic physical foley."
    out = " ".join(kept_sents)
    if out[-1] not in ".!?":
        out += "."
    return out


def _strip_slot_mentions(text: str) -> str:
    """Remove redundant `<Picture N>` / `<Subject N>` meta-clauses from literal asset descriptions."""
    s = re.sub(r"\b(?:strictly\s+)?(?:bound|aligned|identical)\s+to\s+<Picture\s+\d+>\s*[,;.]?", "", text, flags=re.IGNORECASE)
    s = re.sub(r"\bin\s+<Picture\s+\d+>\s*[,;.]?", "", s, flags=re.IGNORECASE)
    s = re.sub(r"<Picture\s+\d+>", "", s)
    s = re.sub(r"\s+", " ", s).strip(" ,;.")
    return s


@dataclass
class CompiledWindow:
    window_id: int
    prompt: str
    ref_specs: list[RefSpec]
    resolved_manifest: WindowRefManifest
    is_zero_ref: bool
    slot_map: dict[str, str]
    subject_map: dict[str, str]
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return len(self.errors) == 0


def _clean_dialogue_line(line: str) -> str:
    s = line.strip().strip('"').strip("'").strip("“”")
    s = TILDE_RE.sub("", s)
    s = DUP_PUNCT_RE.sub(r"\1", s)
    s = re.sub(r"\s+", " ", s).strip()
    if s and s[-1] not in ".!?。！？":
        has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in s)
        s += "。" if has_cjk else "."
    return s


def _sanitize_prose(text: str) -> str:
    s = META_FORBIDDEN_RE.sub("scene", text.strip())
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _replace_names_with_subject_tags(
    text: str,
    name_to_tag: list[tuple[str, str]],
) -> str:
    """Deterministically replace character/prop exact names with `<Subject N>` (longest name first)."""
    out = text
    for name, tag in sorted(name_to_tag, key=lambda x: len(x[0]), reverse=True):
        if not name or (tag in out and name not in out):
            continue
        if all(ord(c) < 128 for c in name):
            out = re.sub(rf"\b{re.escape(name)}\b", tag, out)
        else:
            out = out.replace(name, tag)
    out = re.sub(r"\b[Tt]he\s+(<Subject\s+\d+>)", r"\1", out)
    return out


def _scrub_intra_shot_timestamps(text: str) -> str:
    """Per official MiniMax-H3 `base-en.txt` §4.2, `At MM:SS.mmm` belongs ONLY at `[Shot N]` (N>=2) cut headers."""
    parts = re.split(r"(\[Shot\s+\d+\]\s*(?:At\s+\d{2}:\d{2}(?:\.\d{1,3})?,?\s*)?)", text)
    out: list[str] = []
    for idx, part in enumerate(parts):
        if idx % 2 == 1:
            out.append(part)
        else:
            cleaned = re.sub(
                r"\b(?:At|By|Around)\s+\d{2}:\d{2}(?:\.\d{1,3})?\s*,?\s*",
                "As the motion unfolds, ",
                part,
            )
            cleaned = re.sub(r"(?:As the motion unfolds,\s*){2,}", "As the motion unfolds, ", cleaned)
            cleaned = re.sub(
                r"As the motion unfolds,\s+([A-Z])",
                lambda m: "As the motion unfolds, " + m.group(1).lower(),
                cleaned,
            )
            out.append(cleaned)
    return "".join(out)


_FILE_MD5_CACHE: dict[tuple[str, int, int], str] = {}


def _cached_file_md5(path_str: str) -> str:
    try:
        p = Path(path_str)
        st = p.stat()
        key = (str(p), int(st.st_mtime_ns), int(st.st_size))
        hit = _FILE_MD5_CACHE.get(key)
        if hit is not None:
            return hit
        digest = hashlib.md5(p.read_bytes()).hexdigest()
        if len(_FILE_MD5_CACHE) > 256:
            _FILE_MD5_CACHE.clear()
        _FILE_MD5_CACHE[key] = digest
        return digest
    except OSError:
        return path_str


def compile_window_prompt_and_refs(
    win: WindowPlan,
    *,
    registry: AssetRegistry,
    spec: ProjectSpec,
    next_window_transition: str = "CUT",
    chain_style_header: str = "",
    observed_end_state: str = "",
) -> CompiledWindow:
    """Compile a coupled `(WindowPrompt, list[RefSpec])` with strict 1-to-1 official 9+3 alignment."""
    warnings: list[str] = []
    errors: list[str] = []

    active_visuals: list[tuple[VisualRefBinding, str]] = []
    active_videos: list[tuple[VideoRefBinding, str]] = []
    active_audios: list[tuple[AudioRefBinding, str]] = []

    seen_vis_ids: set[str] = set()
    seen_img_hashes: set[str] = set()
    def _vis_sort_key(vb: VisualRefBinding) -> tuple[int, int]:
        if vb.role == "first_frame":
            return (0, 0)
        if vb.role == "last_frame":
            return (5, 0)
        rec_s = registry.get(vb.asset_id)
        is_locked = bool(rec_s and rec_s.status == "user_locked")
        if is_locked:
            return (1 if vb.role == "subject" else 2, 0)
        return (3 if vb.role == "subject" else 4, 0)
    ordered_visuals = sorted(win.refs.visuals, key=_vis_sort_key)
    for vb in ordered_visuals:
        if vb.asset_id in seen_vis_ids:
            continue
        rec = registry.get(vb.asset_id)
        if rec is None:
            warnings.append(f"skipped_unknown_visual_asset:{vb.asset_id}")
            continue
        if not rec.is_ready():
            warnings.append(f"deferred_pending_visual_asset:{vb.asset_id}")
            continue
        is_kf = vb.role in ("first_frame", "last_frame")
        if not is_kf:
            fhash = _cached_file_md5(rec.path)
            if fhash in seen_img_hashes:
                warnings.append(f"dedup_same_frame_visual:{vb.asset_id}")
                continue
            seen_img_hashes.add(fhash)
        seen_vis_ids.add(vb.asset_id)
        active_visuals.append((vb, rec.path))

    seen_vid_ids: set[str] = set()
    for vdb in win.refs.videos:
        if vdb.asset_id in seen_vid_ids:
            continue
        rec = registry.get(vdb.asset_id)
        if rec is None or not rec.is_ready():
            warnings.append(f"deferred_video_asset:{vdb.asset_id}")
            continue
        seen_vid_ids.add(vdb.asset_id)
        active_videos.append((vdb, rec.path))

    seen_aud_ids: set[str] = set()
    if win.audio_mode in ("on_screen_speech", "off_screen_voiceover"):
        for ab in win.refs.audios:
            if ab.asset_id in seen_aud_ids:
                continue
            rec = registry.get(ab.asset_id)
            if rec is None or not rec.is_ready():
                warnings.append(f"deferred_audio_asset:{ab.asset_id}")
                continue
            seen_aud_ids.add(ab.asset_id)
            active_audios.append((ab, rec.path))

    active_visuals = active_visuals[:MAX_IMAGE_REFS]
    active_videos = active_videos[:MAX_VIDEO_REFS]
    active_audios = active_audios[:MAX_AUDIO_REFS]
    while (len(active_visuals) + len(active_videos) + len(active_audios)) > MAX_TOTAL_REFS:
        active_visuals.pop()

    ref_specs: list[RefSpec] = []
    slot_map: dict[str, str] = {}
    subject_map: dict[str, str] = {}
    name_to_subject: list[tuple[str, str]] = []
    resolved_visuals: list[VisualRefBinding] = []
    resolved_videos: list[VideoRefBinding] = []
    resolved_audios: list[AudioRefBinding] = []

    subj_idx = 0
    for idx, (vb, path) in enumerate(active_visuals, start=1):
        slot = f"<Picture {idx}>"
        rec = registry.get(vb.asset_id)
        slot_map[vb.asset_id] = slot
        s_label = ""
        if vb.role in ("subject", "prop", "location") and vb.retention != "weak_reference":
            subj_idx += 1
            s_label = f"<Subject {subj_idx}>"
            subject_map[vb.asset_id] = s_label
            if rec and rec.name:
                name_to_subject.append((rec.name, s_label))
            if vb.subject_name:
                name_to_subject.append((vb.subject_name, s_label))
            if vb.asset_id:
                name_to_subject.append((vb.asset_id, s_label))
                human_id = vb.asset_id.replace("_", " ").strip()
                if human_id != vb.asset_id and (" " in human_id or len(human_id) >= 5):
                    name_to_subject.append((human_id, s_label))
        rv = VisualRefBinding(
            asset_id=vb.asset_id,
            role=vb.role,
            subject_name=vb.subject_name or (rec.name if rec else ""),
            retention=vb.retention,
            usage=vb.usage or (rec.desc_en if rec else ""),
            retention_detail=vb.retention_detail,
            banned_terms=list(vb.banned_terms or []),
            priority=vb.priority,
            slot=slot,
            subject_label=s_label,
        )
        resolved_visuals.append(rv)
        ref_specs.append(
            RefSpec(
                kind="image",
                path=path,
                role=rv.role,
                priority=rv.priority,
                asset_id=rv.asset_id,
                slot_label=slot,
            )
        )

    # Official MiniMax-H3 `_build_presentation` numbers audio slots across BOTH video-embedded soundtracks
    # (`include_audio=True`, emitted right before `<Video k>`) AND standalone `<Audio>` refs (combined max 3!).
    audio_slot_cursor = 0
    video_audio_slots: dict[str, str] = {}
    for idx, (vdb, path) in enumerate(active_videos, start=1):
        slot = f"<Video {idx}>"
        rec = registry.get(vdb.asset_id)
        slot_map[vdb.asset_id] = slot
        eff_inc_audio = bool(vdb.include_audio)
        if eff_inc_audio:
            if audio_slot_cursor < MAX_AUDIO_REFS:
                audio_slot_cursor += 1
                video_audio_slots[vdb.asset_id] = f"<Audio {audio_slot_cursor}>"
            else:
                eff_inc_audio = False
                warnings.append(f"downgraded_video_audio_slot_overflow:{vdb.asset_id}")
        rvd = VideoRefBinding(
            asset_id=vdb.asset_id,
            role=vdb.role,
            retention=vdb.retention,
            usage=vdb.usage or (rec.desc_en if rec else "camera motion and pacing reference"),
            include_audio=eff_inc_audio,
            slot=slot,
        )
        resolved_videos.append(rvd)
        ref_specs.append(
            RefSpec(
                kind="video",
                path=path,
                role=rvd.role,
                priority="hero",
                asset_id=rvd.asset_id,
                slot_label=slot,
                include_video_audio=rvd.include_audio,
            )
        )

    speaker_to_audio_slot: dict[str, str] = {}
    for idx, (ab, path) in enumerate(active_audios, start=1):
        if audio_slot_cursor >= MAX_AUDIO_REFS:
            warnings.append(f"skipped_audio_slot_overflow:{ab.asset_id}")
            continue
        audio_slot_cursor += 1
        slot = f"<Audio {audio_slot_cursor}>"
        rec = registry.get(ab.asset_id)
        slot_map[ab.asset_id] = slot
        sp_id = f"S{idx}"
        speaker_to_audio_slot[ab.speaker_id] = sp_id
        speaker_to_audio_slot[ab.subject_asset_id] = sp_id
        ra = AudioRefBinding(
            asset_id=ab.asset_id,
            speaker_id=sp_id,
            subject_asset_id=ab.subject_asset_id,
            retention="reference",
            usage=ab.usage or (rec.voice_desc_en if rec and rec.voice_desc_en else f"reference voice timbre for ({sp_id})"),
            slot=slot,
        )
        resolved_audios.append(ra)
        ref_specs.append(
            RefSpec(
                kind="audio",
                path=path,
                role="voice",
                priority="hero",
                asset_id=ra.asset_id,
                slot_label=slot,
            )
        )

    validate_9plus3_refs(ref_specs)
    resolved_manifest = WindowRefManifest(visuals=resolved_visuals, videos=resolved_videos, audios=resolved_audios)
    is_zero_ref = len(ref_specs) == 0

    if win.custom_prompt_override.strip():
        prompt = win.custom_prompt_override.strip()
        cw = CompiledWindow(
            window_id=win.window_id,
            prompt=prompt,
            ref_specs=ref_specs,
            resolved_manifest=resolved_manifest,
            is_zero_ref=is_zero_ref,
            slot_map=slot_map,
            subject_map=subject_map,
            warnings=warnings,
            errors=errors,
        )
        validate_window_firewall(
            cw,
            win=win,
            registry=registry,
            next_window_transition=next_window_transition,
            user_prompt=spec.prompt,
        )
        return cw

    def _lang_tag(lang: str, text: str) -> str:
        if any("\u4e00" <= ch <= "\u9fff" for ch in text):
            return "Chinese"
        return "Chinese" if lang.lower().startswith("zh") else "English"

    dialogue_sentences: list[str] = []
    if win.audio_mode in ("on_screen_speech", "off_screen_voiceover") and win.dialogue_turns:
        auto_sp_map: dict[str, str] = dict(speaker_to_audio_slot)
        next_sp_n = len(resolved_audios) + 1
        for turn in win.dialogue_turns:
            clean_line = _clean_dialogue_line(turn.line)
            if not clean_line:
                continue
            sp_key = turn.speaker_asset_id or turn.speaker_id
            sp_tag = auto_sp_map.get(turn.speaker_asset_id) or auto_sp_map.get(turn.speaker_id)
            if not sp_tag:
                sp_tag = f"S{next_sp_n}"
                next_sp_n += 1
                auto_sp_map[sp_key] = sp_tag
            aud_slot = ""
            for ra in resolved_audios:
                if ra.speaker_id == sp_tag or (turn.speaker_asset_id and ra.subject_asset_id == turn.speaker_asset_id):
                    aud_slot = ra.slot
                    break
            subj_ref = subject_map.get(turn.speaker_asset_id, "")
            if not subj_ref and not turn.off_screen and sp_tag == "S1":
                hero_subjs = [rv.subject_label for rv in resolved_visuals if rv.subject_label and rv.role == "subject"]
                if len(hero_subjs) == 1:
                    subj_ref = hero_subjs[0]
            speaker_rec = registry.get(turn.speaker_asset_id)
            raw_vh = (speaker_rec.voice_desc_en if speaker_rec and speaker_rec.voice_desc_en else turn.delivery).strip()
            voice_hint = raw_vh if "voice" in raw_vh.lower() else f"{raw_vh} voice"
            ltag = _lang_tag(turn.lang, clean_line)
            d_block = f"<d>[{ltag}] {clean_line}</d>"

            if turn.off_screen or win.audio_mode == "off_screen_voiceover":
                who = subj_ref or (speaker_rec.name if speaker_rec else f"The narrator with a {voice_hint}")
                ref_clause = f", using the voice timbre referenced from {aud_slot}," if aud_slot else f" in a {voice_hint}"
                dialogue_sentences.append(
                    f"{who} ({sp_tag}) says in an off-screen voiceover{ref_clause}: {d_block} while visible characters keep their lips completely closed."
                )
            else:
                if subj_ref:
                    ref_clause = f", using the voice timbre referenced from {aud_slot}," if aud_slot else f" in a {voice_hint}"
                    dialogue_sentences.append(f"{subj_ref} ({sp_tag}) speaks naturally{ref_clause}: {d_block}")
                else:
                    who = f"{speaker_rec.name} with a {voice_hint}" if speaker_rec else f"The speaker with a {voice_hint}"
                    dialogue_sentences.append(f"{who} ({sp_tag}) says clearly: {d_block}")

    def _sub_tags(txt: str) -> str:
        return _replace_names_with_subject_tags(txt, name_to_subject) if (txt and name_to_subject) else txt

    visual_body = _scrub_intra_shot_timestamps(_sub_tags(_sanitize_prose(win.visual_beat)))
    raw_opening = observed_end_state.strip() if (win.transition_in == "CONTINUE" and observed_end_state.strip()) else win.opening_state
    opening_line = _scrub_intra_shot_timestamps(_sub_tags(_sanitize_prose(raw_opening))) if raw_opening else ""
    cam_raw = _sub_tags(_sanitize_prose(win.camera_motion)) if win.camera_motion else ""
    cam_already_in_body = bool(
        cam_raw
        and any(
            k in visual_body.lower()
            for k in ("camera", "tracking", "handheld", "push-in", "pushes in", "pulls out", "trucks ", "pans ", "arc shot", "close-up", "pov")
        )
    )
    cam_line = "" if (not cam_raw or cam_already_in_body) else (cam_raw if cam_raw[-1] in ".!?" else cam_raw + ".")

    effective_style_src = (
        chain_style_header.strip()
        if (win.transition_in == "CONTINUE" and chain_style_header.strip())
        else (win.lighting_style or spec.visual_style_en or "realistic, live-action cinematic style with natural 35mm film lighting")
    )
    style_raw = _sub_tags(_sanitize_prose(effective_style_src))
    sound_line = _sub_tags(_sanitize_diegetic_soundscape(win.soundscape or "Natural environmental ambience and realistic physical foley."))
    raw_music = (win.music or "").strip()
    if (not raw_music) or (raw_music.lower() in ("n/a", "none", "no", "silent")) or _TOXIC_SYNTH_AUDIO_RE.search(raw_music):
        music_line = "N/A"
    else:
        music_line = _sub_tags(_sanitize_prose(raw_music))

    sub_shot_blocks: list[str] = []
    if "[Shot 2]" not in visual_body:
        for s_idx, ss in enumerate(win.sub_shots or [], start=2):
            t_str = str(ss.get("time_s") or f"00:0{min(4, s_idx)}.500").strip()
            s_desc = _sub_tags(_sanitize_prose(str(ss.get("description") or "")))
            if not s_desc:
                continue
            if re.match(r"^At\s+\d{2}:\d{2}", s_desc, re.IGNORECASE):
                sub_shot_blocks.append(f"[Shot {s_idx}] {s_desc}")
            else:
                sub_shot_blocks.append(f"[Shot {s_idx}] At {t_str}, {s_desc}")
    found_shots = re.findall(r"\[Shot\s+\d+\]", "[Shot 1] " + visual_body + " " + " ".join(sub_shot_blocks))
    shot_labels: list[str] = list(dict.fromkeys(found_shots)) or ["[Shot 1]"]

    if is_zero_ref:
        shot_parts = [f"[Shot 1] {style_raw}"]
        if opening_line and win.transition_in == "CONTINUE":
            shot_parts.append(opening_line if opening_line[-1] in ".!?" else opening_line + ".")
        shot_parts.append(visual_body)
        if cam_line:
            shot_parts.append(cam_line)
        shot_parts.extend(dialogue_sentences)
        if sub_shot_blocks:
            shot_parts.extend(sub_shot_blocks)
        prompt = (
            "integrated_multimodal_description: " + " ".join(shot_parts) + "\n\n"
            f"overall_soundscape: {sound_line}\n\n"
            f"non_diegetic_music: {music_line}"
        )
    else:
        task_types = ["reference generation"]
        if resolved_audios:
            task_types.append("audio reference")
        task_prefix = "[" + " + ".join(task_types) + "]"

        subj_lines: list[str] = []
        for rv in resolved_visuals:
            rec = registry.get(rv.asset_id)
            literal_desc = _strip_slot_mentions((rec.desc_en if rec and rec.desc_en else rv.usage) or rv.subject_name)
            if rv.role == "first_frame":
                subj_lines.append(
                    f"{rv.slot} is the opening first-frame reference anchoring the exact initial composition, subject appearance, pose, lighting, and setting at the start of [Shot 1]."
                )
            elif rv.role == "last_frame":
                subj_lines.append(
                    f"{rv.slot} is the closing last-frame reference anchoring the exact final composition, subject appearance, pose, lighting, and setting at the end of the shot."
                )
            elif rv.subject_label:
                low_d = literal_desc.lower()
                if low_d.startswith(("the ", "a ", "an ")):
                    if ", " in literal_desc:
                        head, rest = literal_desc.split(", ", 1)
                        subj_lines.append(f"{rv.subject_label} is {head} in {rv.slot}, {rest}.")
                    else:
                        subj_lines.append(f"{rv.subject_label} is {literal_desc} in {rv.slot}.")
                else:
                    subj_lines.append(f"{rv.subject_label} is the subject in {rv.slot}, featuring {literal_desc}.")
            else:
                subj_lines.append(f"{rv.slot} is a {rv.role} reference providing {literal_desc}.")
        for rvd in resolved_videos:
            va_slot = video_audio_slots.get(rvd.asset_id, "")
            if va_slot:
                subj_lines.append(
                    f"{rvd.slot} (with soundtrack {va_slot}) is a reference video providing {_strip_slot_mentions(rvd.usage)}."
                )
            else:
                subj_lines.append(f"{rvd.slot} is a reference video providing {_strip_slot_mentions(rvd.usage)}.")
        for ra in resolved_audios:
            subj_s = subject_map.get(ra.subject_asset_id)
            target_sp = f"{subj_s} ({ra.speaker_id})" if subj_s else f"speaker ({ra.speaker_id})"
            subj_lines.append(f"{ra.slot} is the voice-timbre reference for {target_sp}, providing {ra.usage}.")

        if win.window_summary.strip():
            sum_body = _sub_tags(_sanitize_prose(win.window_summary))
        else:
            first_sents = re.split(r"(?<=[.!?])\s+", visual_body)
            sum_body = " ".join(first_sents[:2]).strip() or f"A {win.framing} shot featuring {', '.join(rv.subject_label or rv.slot for rv in resolved_visuals)}."
        if sum_body and sum_body[-1] not in ".!?":
            sum_body += "."
        summary_line = f"{task_prefix} {sum_body}"
        ff_slots = [rv.slot for rv in resolved_visuals if rv.role == "first_frame"]
        lf_slots = [rv.slot for rv in resolved_visuals if rv.role == "last_frame"]
        if ff_slots and lf_slots:
            summary_line += f" Transitions smoothly from opening first frame {ff_slots[0]} to closing last frame {lf_slots[0]}."
        elif ff_slots:
            summary_line += f" Opens directly from first frame {ff_slots[0]}."
        elif lf_slots:
            summary_line += f" Lands smoothly on closing last frame {lf_slots[0]}."
        if resolved_audios:
            summary_line += f" Reference audio {', '.join(ra.slot for ra in resolved_audios)} guides speaker voice timbre."

        shots_str = ", ".join(shot_labels)
        last_shot_lbl = shot_labels[-1]
        ret_lines: list[str] = []
        for rv in resolved_visuals:
            if rv.role == "first_frame":
                ret_lines.append(
                    f"{rv.slot} (opening first frame of [Shot 1]): fully_preserved - Matches the exact starting frame composition, identity, wardrobe, lighting, and environment before motion begins."
                )
            elif rv.role == "last_frame":
                ret_lines.append(
                    f"{rv.slot} (closing final frame of {last_shot_lbl}): fully_preserved - Transitions smoothly to land on the exact final frame composition, identity, wardrobe, lighting, and environment."
                )
            else:
                label = rv.subject_label or rv.slot
                detail = _sub_tags(_sanitize_prose(rv.retention_detail or rv.usage or "visual identity is preserved"))
                if detail and detail[-1] not in ".!?":
                    detail += "."
                ret_lines.append(f"{label} (appears in {shots_str}): {rv.retention} - {detail}")
        for rvd in resolved_videos:
            va_slot = video_audio_slots.get(rvd.asset_id, "")
            if va_slot:
                ret_lines.append(
                    f"{rvd.slot} & {va_slot} (camera, motion, and soundtrack structure): {rvd.retention} - {rvd.usage}."
                )
            else:
                ret_lines.append(f"{rvd.slot} (camera and motion structure): {rvd.retention} - {rvd.usage}.")
        for ra in resolved_audios:
            ret_lines.append(f"{ra.slot}: reference - voice timbre guides dialogue delivery without copying the original signal.")

        ref_mentions: list[str] = []
        full_body_check = " ".join([opening_line, visual_body, *sub_shot_blocks, *dialogue_sentences])
        for rv in resolved_visuals:
            if rv.role == "first_frame":
                if rv.slot not in full_body_check:
                    ref_mentions.append(f"opens directly on the exact first-frame composition and appearance of {rv.slot}")
            elif rv.role == "last_frame":
                if rv.slot not in full_body_check:
                    ref_mentions.append(f"transitions smoothly to end on the exact closing final frame of {rv.slot}")
            elif rv.subject_label and rv.subject_label not in full_body_check:
                if rv.role == "location":
                    ref_mentions.append(f"set in {rv.subject_label}")
                elif rv.role == "prop":
                    ref_mentions.append(f"incorporating {rv.subject_label}")
                else:
                    ref_mentions.append(f"featuring {rv.subject_label}")
                warnings.append(f"auto_bound_subject_in_body:{rv.subject_label} ({rv.subject_name or rv.asset_id})")
            elif not rv.subject_label and rv.slot not in full_body_check:
                ref_mentions.append(f"lighting and atmosphere follow {rv.slot}")
        for rvd in resolved_videos:
            if rvd.slot not in full_body_check:
                ref_mentions.append(f"camera rhythm and motion follow {rvd.slot}")

        if style_raw.lower().startswith("the target video"):
            style_header = style_raw if style_raw[-1] in ".!?" else style_raw + "."
        elif re.search(
            r"\b(?:is|are|was|were|uses|captures|features|streams|pierces|creates|slices|balances|mixes|dominates?|bathes?|casts?|frames?|renders?|maintains?|defines?)\b",
            " ".join(style_raw.split()[:12]),
            re.IGNORECASE,
        ):
            style_header = style_raw if style_raw[-1] in ".!?" else style_raw + "."
        elif style_raw.lower().startswith(("a ", "an ", "the ")):
            style_header = f"The target video is in {style_raw}"
            if style_header[-1] not in ".!?":
                style_header += "."
        else:
            art = "an" if style_raw[:1].lower() in "aeiou" else "a"
            style_header = f"The target video is in {art} {style_raw[0].lower() + style_raw[1:] if len(style_raw) > 1 else style_raw.lower()}"
            if style_header[-1] not in ".!?":
                style_header += "."

        clean_vb = re.sub(r"^\[Shot\s+1\]\s*", "", visual_body).strip()
        shot1_parts = ["[Shot 1]"]
        if ref_mentions:
            shot1_parts.append(" ".join(ref_mentions) + ".")
        if opening_line and win.transition_in == "CONTINUE" and opening_line.lower()[:32] not in clean_vb.lower():
            shot1_parts.append(opening_line if opening_line[-1] in ".!?" else opening_line + ".")
        if clean_vb:
            shot1_parts.append(clean_vb)
        if cam_line:
            shot1_parts.append(cam_line)
        body_only_check = visual_body + " " + " ".join(sub_shot_blocks)
        if dialogue_sentences and "<d>" not in body_only_check:
            shot1_parts.extend(dialogue_sentences)

        shot_lines = [" ".join(shot1_parts)]
        if sub_shot_blocks:
            shot_lines.extend(sub_shot_blocks)
        detailed_block = f"detailed_description:\n{style_header}\n" + "\n".join(shot_lines)

        prompt = "\n\n".join(
            [
                "subject_definitions:\n" + "\n".join(subj_lines),
                "summary:\n" + summary_line,
                "retention_analysis:\n" + "\n".join(ret_lines),
                detailed_block,
                f"overall_soundscape:\n{sound_line}",
                f"non_diegetic_music:\n{music_line}",
            ]
        )

    cw = CompiledWindow(
        window_id=win.window_id,
        prompt=prompt,
        ref_specs=ref_specs,
        resolved_manifest=resolved_manifest,
        is_zero_ref=is_zero_ref,
        slot_map=slot_map,
        subject_map=subject_map,
        warnings=warnings,
        errors=errors,
    )
    validate_window_firewall(
        cw,
        win=win,
        registry=registry,
        next_window_transition=next_window_transition,
        user_prompt=spec.prompt,
    )
    return cw


_BARE_COLOR_WORDS = frozenset({
    "white", "black", "red", "blue", "green", "yellow", "brown", "gray", "grey",
    "silver", "gold", "pink", "purple", "orange", "cream", "beige", "dark", "light",
})
_GARMENT_NOUNS_RE = re.compile(
    r"\b(?:top|shirt|blouse|dress|robe|jacket|coat|hoodie|sweater|t[-\s]?shirt|tee|tank\s+top|tank|pajamas?|suit|skirt|pants|jeans|gown|outfit|uniform|vest|cardigan|blazer|kimono|hanfu)\b",
    re.IGNORECASE,
)
_JEWELRY_NOUNS_RE = re.compile(
    r"\b(?:necklace|pendant|earrings?|bracelet|watch|glasses|ring|choker|hairpin)\b",
    re.IGNORECASE,
)
_EXPLICIT_OUTFIT_OVERRIDE_RE = re.compile(
    r"do\s+not\s+use\s+(?:the\s+)?(?:reference|supplied|identity)\s+image\s+as\s+an?\s+outfit|"
    r"not\s+(?:use\s+.*?)?as\s+an?\s+outfit\s+source|"
    r"dress\s+(?:her|him|them)\s+in\s+(?:a|an|the)?\s*\w+|"
    r"不(?:要)?作为服装|不要参考.{0,8}服装|换上|身穿",
    re.IGNORECASE,
)
_UGC_USER_RE = re.compile(
    r"\b(?:ugc|iphone|smartphone|vlog|selfie|phone\s+camera|vertical\s+tiktok|tiktok)\b|手机|自拍|随手拍",
    re.IGNORECASE,
)
_UGC_LEAK_RE = re.compile(
    r"\b(?:ugc(?:[-\s]?style)?|iphone|smartphone|selfie[-\s]?camera)\b",
    re.IGNORECASE,
)
_SLOWMO_USER_RE = re.compile(r"\b(?:slow[-\s]?motion|slowmo|bullet[-\s]?time)\b|慢动作|升格", re.IGNORECASE)
_SLOWMO_LEAK_RE = re.compile(
    r"\b(?:with\s+small\s+amplitude|at\s+slow\s+speed|holds?\s+the\s+resolved\s+beat|subtle\s+micro[-\s]?movements?|only\s+1\s+smooth\s+action|static\s+hold)\b",
    re.IGNORECASE,
)
_PROMPT_META_LEAK_RE = re.compile(
    r"\b(?:matches\s+w\d|continuity_handoff|t=0\.0s|t=end|3d\s+facing:|screen\s+layout:|camera\s+trajectory:|medium_wide|medium_closeup|extreme_wide|extreme_closeup|real[-\s]?time\s+24fps\s+kinetics|24fps\s+kinetics|featured\s+elements:)\b",
    re.IGNORECASE,
)
_BACK_FACING_PROSE_RE = re.compile(
    r"\b(?:from\s+behind|back[-\s]+(?:turned[-\s]+)?to[-\s]+(?:the[-\s]+)?camera|back[-\s]+view|seen\s+from\s+behind|her\s+back\s+to|his\s+back\s+to|back[-\s]+turned|over[-\s]+(?:her|his|the)\s+shoulder)\b",
    re.IGNORECASE,
)
_LOOMING_CONFRONTATION_RE = re.compile(
    r"\b(?:colossal|giant|towering|gigantic|massive\s+\w+\s+(?:looms?|looming\s+above|faces?))\b.*\b(?:looms?|looming\s+above|below\s+it|faces?\s+(?:an?|the)\s+(?:adult|young|woman|man|warrior|person))\b",
    re.IGNORECASE | re.DOTALL,
)


def _extract_ref_garment_phrases(desc_en: str) -> list[str]:
    if not desc_en:
        return []
    m = re.search(r"\bwearing\s+(.+)$", desc_en, re.IGNORECASE)
    if not m:
        return []
    tail = m.group(1).strip().rstrip(".")
    chunks = re.split(r",\s*|\s+and\s+", tail)
    out: list[str] = []
    seen: set[str] = set()
    for ch in chunks:
        c = re.sub(r"^(?:a|an|the)\s+", "", ch.strip(), flags=re.IGNORECASE).strip()
        if not c or (_JEWELRY_NOUNS_RE.search(c) and not _GARMENT_NOUNS_RE.search(c)):
            continue
        if _GARMENT_NOUNS_RE.search(c):
            low = c.lower()
            if len(low) >= 4 and low not in seen:
                seen.add(low)
                out.append(c)
            words = c.split()
            if len(words) >= 3:
                for s in (" ".join(words[:2]), " ".join(words[-2:]), f"{words[0]} {words[-1]}"):
                    sl = s.lower()
                    if len(sl) >= 6 and sl not in seen and sl not in _BARE_COLOR_WORDS:
                        seen.add(sl)
                        out.append(s)
    return out


def _extract_target_prose(prompt: str) -> str:
    parts: list[str] = []
    for sec in ("summary:", "detailed_description:", "integrated_multimodal_description:"):
        m = re.search(
            rf"^{re.escape(sec)}\s*(.*?)(?=\n(?:subject_definitions|summary|retention_analysis|detailed_description|overall_soundscape|non_diegetic_music):|\Z)",
            prompt,
            flags=re.MULTILINE | re.DOTALL,
        )
        if m:
            parts.append(m.group(1))
    return "\n".join(parts) if parts else prompt


def validate_window_firewall(
    cw: CompiledWindow,
    *,
    win: WindowPlan | None = None,
    registry: AssetRegistry | None = None,
    next_window_transition: str = "CUT",
    user_prompt: str = "",
) -> None:
    """Compile-time <5ms 1-to-1 Reference, Outfit-Override, 3D Facing, Dual-Color & Style Firewall."""
    p = cw.prompt
    n_img = sum(1 for r in cw.ref_specs if r.kind == "image")
    n_vid = sum(1 for r in cw.ref_specs if r.kind == "video")
    n_aud = sum(1 for r in cw.ref_specs if r.kind == "audio" or (r.kind == "video" and r.include_video_audio))

    for m in re.finditer(r"<Picture\s+(\d+)>", p):
        idx = int(m.group(1))
        if idx < 1 or idx > n_img:
            cw.errors.append(f"out_of_bounds_picture_slot:<Picture {idx}> (active images={n_img})")
    for m in re.finditer(r"<Video\s+(\d+)>", p):
        idx = int(m.group(1))
        if idx < 1 or idx > n_vid:
            cw.errors.append(f"out_of_bounds_video_slot:<Video {idx}> (active videos={n_vid})")
    for m in re.finditer(r"<Audio\s+(\d+)>", p):
        idx = int(m.group(1))
        if idx < 1 or idx > n_aud:
            cw.errors.append(f"out_of_bounds_audio_slot:<Audio {idx}> (active audios={n_aud})")

    for i in range(1, n_img + 1):
        if f"<Picture {i}>" not in p:
            cw.errors.append(f"orphan_picture_ref:<Picture {i}>")
    for k in range(1, n_vid + 1):
        if f"<Video {k}>" not in p:
            cw.errors.append(f"orphan_video_ref:<Video {k}>")
    for j in range(1, n_aud + 1):
        if f"<Audio {j}>" not in p:
            cw.errors.append(f"orphan_audio_ref:<Audio {j}>")

    if next_window_transition == "CUT" and "<cutoff>" in p:
        cw.errors.append("open_cutoff_before_CUT")

    target_prose = _extract_target_prose(p)
    target_low = target_prose.lower()
    explicit_outfit_override = bool(user_prompt and _EXPLICIT_OUTFIT_OVERRIDE_RE.search(user_prompt))
    seen_banned: set[str] = set()
    for rv in cw.resolved_manifest.visuals:
        rec = registry.get(rv.asset_id) if registry else None
        auto_garments = _extract_ref_garment_phrases(rec.desc_en) if (rec and rec.category == "character") else []
        if explicit_outfit_override and rec and rec.category == "character" and auto_garments:
            if rv.retention == "fully_preserved":
                cw.errors.append(
                    f"wrong_retention_outfit_override:{rv.subject_label or rv.asset_id} "
                    f"(user prompt overrides ref photo outfit; must be partially_preserved and exclude {auto_garments[0]!r})"
                )
        active_banned = list(rv.banned_terms or [])
        if rv.retention == "partially_preserved" or (explicit_outfit_override and rec and rec.category == "character"):
            active_banned.extend(auto_garments)
        for raw_term in active_banned:
            term = str(raw_term or "").strip().lower()
            if len(term) < 4 or term in _BARE_COLOR_WORDS or term in seen_banned:
                continue
            if re.search(rf"(?<!\w){re.escape(term)}(?!\w)", target_low, re.IGNORECASE):
                seen_banned.add(term)
                cw.errors.append(f"banned_attr_leak:{term}")
        orig_m = re.search(
            r"\b(?:her|his|their)\s+original\s+(?:white|ruffled|off[-\s]the[-\s]shoulder|casual|dress|shirt|top|outfit|jacket|clothes)\b",
            target_low,
        )
        if orig_m and "original_outfit_leak" not in seen_banned:
            seen_banned.add("original_outfit_leak")
            cw.errors.append(f"banned_attr_leak:{orig_m.group(0)}")

    if win is not None:
        sf = (win.subject_facing or "").strip().lower()
        if sf == "back_to_camera" and not _BACK_FACING_PROSE_RE.search(target_prose):
            cw.errors.append("missing_back_facing_prose:subject_facing is back_to_camera but prose lacks back-to-camera staging")
        if (
            win.window_id == 0
            and user_prompt
            and _LOOMING_CONFRONTATION_RE.search(user_prompt)
            and not _BACK_FACING_PROSE_RE.search(target_prose)
        ):
            cw.errors.append(
                "front_facing_confrontation_staging:W0 frames a looming entity facing foreground subject — stage foreground subject seen from behind"
            )

    if user_prompt and not _UGC_USER_RE.search(user_prompt):
        sm = _UGC_LEAK_RE.search(target_prose)
        if sm:
            cw.errors.append(f"style_contamination:{sm.group(0)}")

    if not (user_prompt and _SLOWMO_USER_RE.search(user_prompt)):
        slm = _SLOWMO_LEAK_RE.search(target_prose)
        if slm:
            cw.errors.append(f"slowmo_anti_pattern:{slm.group(0)}")

    for tm in re.finditer(r"(?<!\])(?<!\] )\bAt\s+\d{2}:\d{2}(?:\.\d+)?", target_prose):
        prefix = target_prose[max(0, tm.start() - 12) : tm.start()]
        if not re.search(r"\[Shot\s+[2-9]\d*\]\s*$", prefix):
            cw.errors.append(f"stray_intra_shot_timestamp:{tm.group(0)}")
            break

    mm = _PROMPT_META_LEAK_RE.search(target_prose)
    if mm:
        cw.errors.append(f"meta_leak_in_prose:{mm.group(0)}")

    m_empty_s1 = re.search(r"\[Shot\s+1\](.*?)\[Shot\s+2\]", target_prose, re.DOTALL)
    if m_empty_s1 and len(m_empty_s1.group(1).split()) < 15:
        cw.errors.append("empty_shot1_before_shot2:[Shot 1] has <15 words before [Shot 2]")
    if (
        re.search(
            r"\b(?:the\s+camera\s+cuts\s+to|the\s+shot\s+cuts\s+to|the\s+shot\s+transitions\s+to|the\s+shot\s+switches\s+to)\b",
            target_prose,
            re.IGNORECASE,
        )
        and "[Shot 2]" not in target_prose
    ):
        cw.errors.append("missing_shot2_header:intra-window cut phrase used without explicit `[Shot 2] At 00:02.500,` header")

    # Rule 10b: Paired contrasting wardrobe dual-color attribution lock
    if user_prompt:
        m_pair = re.search(r"\bone\s+([a-z]{3,12})\s+and\s+one\s+([a-z]{3,12})\b", user_prompt, re.IGNORECASE)
        if m_pair:
            c1, c2 = m_pair.group(1).lower(), m_pair.group(2).lower()
            has_c1 = bool(re.search(rf"\b{re.escape(c1)}\b", target_low))
            has_c2 = bool(re.search(rf"\b{re.escape(c2)}\b", target_low))
            if (has_c1 and not has_c2) or (has_c2 and not has_c1):
                missing_c = c2 if has_c1 else c1
                cw.errors.append(
                    f"missing_paired_wardrobe_color:{missing_c} (both contrasting colors {c1!r} and {c2!r} must be attributed per character)"
                )

    if META_FORBIDDEN_RE.search(p):
        cw.warnings.append("meta_word_detected")
