"""Asynchronous background Show Consolidator & Open-World Topic Seeder (0ms blocking on live speech!)."""

from __future__ import annotations

import json
import re
import threading
import time
from typing import Any

from ..schema.memory import EpisodeRecord
from .store import TransactionalMemoryStore


class AsyncShowConsolidator:
    """Slow-lane cognitive background worker: consolidates finished episodes & replenishes fresh topics."""

    def __init__(
        self,
        store: TransactionalMemoryStore,
        llm_call_fn: Any,
        *,
        should_brainstorm_fn: Any = None,
    ) -> None:
        self.store = store
        self.llm_call_fn = llm_call_fn
        self.should_brainstorm_fn = should_brainstorm_fn
        self._stop = threading.Event()
        self._pending_episodes: list[EpisodeRecord] = []
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._loop, daemon=True, name="show-consolidator")
        self._thread.start()

    def close(self) -> None:
        self._stop.set()

    def enqueue_episode(self, ep: EpisodeRecord) -> None:
        with self._lock:
            self._pending_episodes.append(ep)

    def replenish_topics_once(self) -> int:
        """Synchronously brainstorm 18 brand-new livestream topics disjoint from covered topics."""
        snap = self.store.snapshot_for_cognition()
        covered = snap["covered_topics"]
        host = self.store.host
        avoid_s = "、".join(covered[-30:]) if covered else "、".join(t for t, _ in host.persona.ambient_cues[:5])
        domains = "、".join(host.persona.topic_domains_zh) or "日常吐槽、生活怪癖、美食争议、职场摸鱼、旅行脑洞、影视音乐"
        sys_p = (
            f"你帮户外/陪伴直播主播「{host.persona.name}」准备一批自然接地气的直播间聊天灵感。"
            "严禁散文诗鸡汤、严禁推销喊麦、严禁让主播在画面里拿实物道具。只输出纯 JSON 数组。"
        )
        usr_p = (
            f"当前现场环境：{'、'.join(host.visual.visible_world_zh)}。\n"
            f"绝对禁止提及（不在现场）：{'、'.join(host.visual.forbidden_world_zh)}。\n"
            f"请脑暴 18 个完全不同、鲜活接地气、适合直播间和公屏观众聊的日常小话题（涵盖：{domains}）。\n"
            f"严禁与这些已聊过的话题雷同：{avoid_s}\n"
            '输出严格 JSON 数组：[{"t":"2-5字标签","d":"一句话具体聊天切入点（26字内）"}, ...]'
        )
        txt = self.llm_call_fn(sys_p, usr_p, temperature=0.92, max_tokens=900, timeout_s=14.0)
        if not txt:
            return 0
        try:
            clean = re.sub(r"<think>.*?</think>", "", txt, flags=re.DOTALL).strip()
            clean = re.sub(r"^```(?:json)?\s*|\s*```$", "", clean, flags=re.DOTALL).strip()
            s_i, e_i = clean.find("["), clean.rfind("]")
            if s_i != -1 and e_i > s_i:
                arr = json.loads(clean[s_i : e_i + 1])
                cues = [(str(x.get("t", "")), str(x.get("d", ""))) for x in arr if isinstance(x, dict)]
                return self.store.add_dynamic_cues(cues)
        except Exception:
            pass
        return 0

    def _loop(self) -> None:
        while not self._stop.is_set():
            did_work = False
            allow_bs = True if self.should_brainstorm_fn is None else bool(self.should_brainstorm_fn())
            if allow_bs and self.store.needs_topic_brainstorm():
                n = self.replenish_topics_once()
                if n > 0:
                    print(f"[ShowConsolidator] Brainstormed {n} fresh livestream topics", flush=True)
                    did_work = True

            ep: EpisodeRecord | None = None
            with self._lock:
                if self._pending_episodes:
                    ep = self._pending_episodes.pop(0)
            if ep is not None:
                # Lightweight deterministic gist tightening (zero extra latency!)
                ep.gist = ep.gist[:32]
                did_work = True

            time.sleep(0.5 if did_work else 1.5)
