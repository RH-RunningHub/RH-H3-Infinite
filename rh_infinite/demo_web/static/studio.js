/* RH-H3 Infinite Dual-Engine Studio — Modular SPA Controller
 * Features:
 *   - 100% host-driven bilingual UI localization (ZERO hardcoded Xiaoman/beach strings!)
 *   - Multi-aspect responsive stage + Theater Mode (T) + Container Fullscreen (F) with `object-fit: contain`
 *   - Auto-reconnecting MSE stream across `stream_epoch` resolution hot-switches
 *   - SSE live telemetry + incremental DOM transcript updates (zero scroll-jump!)
 *   - Live Host / Image / Voice / Resolution switcher + <50ms Persona hot-reload + Multi-Sink Egress control
 */

(() => {
  'use strict';

  const I18N = {
    en: {
      tab_chat: '💬 Live Chat',
      tab_host: '🎭 Host & Stage',
      tab_egress: '📡 Video Egress',
      tab_config: '⚙️ Config',
      hud_rtf: 'Window / RTF',
      hud_seam: 'Seam Peak',
      hud_buffer: 'Stream / Buffer',
      hud_latency: 'Reaction Latency',
      mode_passive: '🌊 Passive Presence (Quiet on idle · organic chat replies)',
      mode_proactive: '🎙️ Proactive Broadcast (Continuous autonomous host)',
      viewer_label: 'Viewer:',
      send_btn: 'Send',
      feed_title: 'Live Broadcast Transcript',
      auto_scroll: 'Auto-follow',
      unmute_prompt: '🔊 Click to enable audio (browsers mute autoplay by default)',
      mute_active: '🔇 Audio active — click to mute',
      on_air: '▶ ON AIR',
      queued: 'QUEUED',
      waiting_first: 'Waiting for first live window...',
      warming_up: 'Warming up engine...',
      switch_host_title: 'Switch Host & Canvas (Zero-Recompile)',
      switch_host_hint: 'Weights stay hot on GPU. Persona edits apply in <50ms; new image/voice auto-builds prefix in ~1.5s; resolution switch reconfigures in ~4-8s.',
      resolution_title: 'Resolution & Aspect Ratio',
      custom_media_title: 'Custom Reference Image / Voice Upload',
      upload_img_btn: '🖼️ Upload Image (PNG/JPG)',
      upload_aud_btn: '🎤 Upload Voice (WAV)',
      apply_session_btn: 'Apply Host / Media / Resolution Live',
      persona_title: 'Hot-Reload Persona & Scene Labels (<50ms, Zero Stream Reset)',
      apply_persona_btn: '⚡ Hot-Reload Persona (<50ms)',
      pull_urls_title: 'Direct Stream Pull URLs (VLC / ffplay / OBS Media Source)',
      push_sink_title: 'Push Live Stream (RTMP / RTMPS / SRT — Zero Re-Encode)',
      push_sink_hint: 'Fault-isolated `-c copy` relay (H.264 + 48kHz AAC). Stream keys are redacted automatically; remote drops never stall the GPU.',
      add_sink_btn: '+ Push',
      record_title: 'MP4 Recording (Zero Re-Encode)',
      perf_title: 'Real-Time Engine Breakdown',
      eff_cfg_title: 'Effective Runtime Configuration (Redacted)',
      theater_btn: '⛶ Theater',
      fullscreen_btn: '⤢ Fullscreen',
      copy_btn: 'Copy',
      start_rec_btn: '● Start Recording',
      stop_rec_btn: '■ Stop',
      not_recording: 'Not recording',
      recording_prefix: '● Recording -> ',
      viewers_unit: 'viewers',
      m_qwen: 'Qwen TP',
      m_dit: 'DiT 4-Step',
      m_vae: 'FP8 VAE',
      m_pc: 'PC Minor',
      m_aud: 'Audio RMS',
      m_kbps: 'Bitrate',
      ph_host_name: 'Host Name',
      ph_scene_tag: 'Scene Tag (e.g. Rainy Neon Street)',
      ph_display_title: 'Display Title',
      ph_idle_chap: 'Idle Chapter Label',
      ph_idle_feed: 'Idle Transcript Label',
      ph_role_summary: 'Role summary / persona prompt...',
      states: {
        presence_idle: 'Live Presence',
        stream_opening: 'Stream Opening',
        solo_talk: 'Solo Chat',
        solo_deepen: 'Story Flow',
        solo_hook_pivot: 'Topic Pivot',
        danmaku_reply: 'Chat Reply',
        danmaku_followup: 'Follow-up',
        gift_thank: 'Gift Thanks',
        vibe_quiet: 'Quiet Pause',
      },
    },
    zh: {
      tab_chat: '💬 互动演播',
      tab_host: '🎭 主播与画面',
      tab_egress: '📡 视频接出',
      tab_config: '⚙️ 配置监控',
      hud_rtf: '窗口 / 实时率',
      hud_seam: '边界峰值跳变',
      hud_buffer: '流协议 / 播放缓冲',
      hud_latency: '弹幕→开口延迟',
      mode_passive: '🌊 被动在场模式（无交互自然空播 · 有交互自由畅聊）',
      mode_proactive: '🎙️ 连续输出模式（自主持续开播）',
      viewer_label: '观众昵称：',
      send_btn: '发弹幕',
      feed_title: '实时播控台词流',
      auto_scroll: '自动跟随',
      unmute_prompt: '🔊 点击开启声音（浏览器默认静音自动播放）',
      mute_active: '🔇 声音已开启（点击静音）',
      on_air: '▶ 正在播放',
      queued: '待播',
      waiting_first: '等待首窗生成...',
      warming_up: '引擎预热中...',
      switch_host_title: '在线切换主播与画面（零重编译）',
      switch_host_hint: '模型权重常驻显存：改人设 <50ms 不断流生效；换底图/音色 ~1.5s 在线自动构建前缀；换分辨率 ~4-8s 进程内重配。',
      resolution_title: '分辨率与画幅比例',
      custom_media_title: '上传自定义参考底图 / 参考音色',
      upload_img_btn: '🖼️ 上传参考图 (PNG/JPG)',
      upload_aud_btn: '🎤 上传参考音色 (WAV)',
      apply_session_btn: '立即应用主播 / 画面 / 分辨率切换',
      persona_title: '实时热更新人设与场景标签（<50ms，不断流）',
      apply_persona_btn: '⚡ 热更新人设（<50ms）',
      pull_urls_title: '拉流直出地址（VLC / ffplay / OBS 媒体源）',
      push_sink_title: '多协议对外推流（RTMP / RTMPS / SRT · 零转码）',
      push_sink_hint: '独立进程故障隔离 `-c copy` 转发（H.264 + 48kHz AAC）；推流密钥自动脱敏，远端断网绝不卡顿主引擎。',
      add_sink_btn: '+ 开始推流',
      record_title: 'MP4 无损录屏（零转码）',
      perf_title: '实时引擎分阶段耗时',
      eff_cfg_title: '当前生效运行配置（已脱敏）',
      theater_btn: '⛶ 剧场模式',
      fullscreen_btn: '⤢ 全屏',
      copy_btn: '复制',
      start_rec_btn: '● 开始录制',
      stop_rec_btn: '■ 停止录制',
      not_recording: '未录制',
      recording_prefix: '● 录制中 -> ',
      viewers_unit: '观看',
      m_qwen: 'Qwen 编码',
      m_dit: 'DiT 4步',
      m_vae: 'FP8 VAE',
      m_pc: '谱健康 PC',
      m_aud: '音频 RMS',
      m_kbps: '实时码率',
      ph_host_name: '主播名称',
      ph_scene_tag: '场景标签（如：雨夜霓虹街）',
      ph_display_title: '直播间显示标题',
      ph_idle_chap: '空播章节名',
      ph_idle_feed: '空播台词栏文案',
      ph_role_summary: '角色人设 / 性格提示词...',
      states: {
        presence_idle: '在场空播',
        stream_opening: '开播暖场',
        solo_talk: '自由暖场',
        solo_deepen: '话题展开',
        solo_hook_pivot: '自然换题',
        danmaku_reply: '弹幕回应',
        danmaku_followup: '互动延续',
        gift_thank: '礼物答谢',
        vibe_quiet: '安静陪播',
      },
    },
  };

  const $ = (id) => document.getElementById(id);
  const video = $('vid');
  const stageWrap = $('stageWrap');

  function detectInitialUiLocale() {
    try {
      const saved = localStorage.getItem('h3_ui_locale');
      if (saved === 'zh' || saved === 'en') return saved;
    } catch (_) {}
    return (navigator.language || '').toLowerCase().startsWith('zh') ? 'zh' : 'en';
  }

  const state = {
    locale: detectInitialUiLocale(),
    hostLang: 'en',
    hostId: '',
    sessionVersion: -1,
    streamEpoch: -1,
    attachedEpoch: -1,
    streamAttached: false,
    activeTransport: 'fmp4',
    width: 768,
    height: 1344,
    windowDurS: 4.25,
    captionsOn: true,
    presenceUI: {},
    lastEgress: null,
    recentByWin: new Map(),
    pendingClickWallS: 0,
    pendingTargetStreamS: -1,
    pendingTargetWin: -1,
    lastMeasuredGlassS: null,
    selectedHost: '',
    selectedWidth: 0,
    selectedHeight: 0,
    uploadedImagePath: '',
    uploadedAudioPath: '',
    mseAbort: null,
    fmp4GovernorTimer: null,
    hlsInst: null,
    fsIdleTimer: null,
  };

  function tr(key) {
    const pack = I18N[state.locale] || I18N.en;
    return pack[key] || I18N.en[key] || key;
  }

  function applyLocale(locale, persist = false) {
    const norm = locale === 'zh' ? 'zh' : 'en';
    state.locale = norm;
    if (persist) {
      try { localStorage.setItem('h3_ui_locale', norm); } catch (_) {}
    }
    document.documentElement.lang = norm === 'zh' ? 'zh-CN' : 'en';
    document.querySelectorAll('[data-i18n]').forEach((el) => {
      const k = el.getAttribute('data-i18n');
      if (k) el.textContent = tr(k);
    });
    document.querySelectorAll('[data-i18n-placeholder]').forEach((el) => {
      const k = el.getAttribute('data-i18n-placeholder');
      if (k) el.setAttribute('placeholder', tr(k));
    });
    document.querySelectorAll('[data-ui-lang]').forEach((btn) => {
      btn.classList.toggle('active', btn.getAttribute('data-ui-lang') === norm);
    });
    $('modePassiveBtn').textContent = tr('mode_passive');
    $('modeProactiveBtn').textContent = tr('mode_proactive');
    updateAudioUI();
    if (state.lastEgress) renderEgress(state.lastEgress);
    if (state.lastBroadcastState) {
      $('hudState').textContent = stateLabelFor(state.lastBroadcastState);
    }
  }

  function showToast(msg, durationMs = 5500) {
    const bar = $('sendStatus');
    bar.textContent = msg;
    bar.style.display = 'block';
    clearTimeout(bar._t);
    bar._t = setTimeout(() => { bar.style.display = 'none'; }, durationMs);
  }

  // ---- Multi-Aspect Responsive Stage + Fullscreen / Theater Controls ------

  function applyAspectLayout(w, h) {
    if (!w || !h) return;
    state.width = w;
    state.height = h;
    document.documentElement.style.setProperty('--stream-ar', `${w} / ${h}`);
    const ratio = w / h;
    document.body.classList.remove('layout-portrait', 'layout-square', 'layout-landscape');
    if (ratio > 1.15) {
      document.body.classList.add('layout-landscape');
    } else if (ratio < 0.88) {
      document.body.classList.add('layout-portrait');
    } else {
      document.body.classList.add('layout-square');
    }
    $('resBadge').textContent = `${w}×${h}`;
  }

  function isFullscreen() {
    return Boolean(document.fullscreenElement || document.webkitFullscreenElement);
  }

  function toggleFullscreen() {
    if (isFullscreen()) {
      (document.exitFullscreen || document.webkitExitFullscreen || (() => {})).call(document);
    } else {
      const fn = stageWrap.requestFullscreen || stageWrap.webkitRequestFullscreen;
      if (fn) fn.call(stageWrap);
    }
  }

  function toggleTheater() {
    document.body.classList.toggle('theater-mode');
    const on = document.body.classList.contains('theater-mode');
    $('theaterBtn').classList.toggle('active', on);
  }

  function updateAudioUI() {
    const muted = video.muted || video.volume === 0;
    $('muteBtn').textContent = muted ? '🔇' : '🔊';
    $('unmuteBanner').style.display = muted ? 'block' : 'none';
    $('unmuteBanner').textContent = muted ? tr('unmute_prompt') : tr('mute_active');
  }

  function toggleMute() {
    video.muted = !video.muted;
    if (!video.muted && video.volume === 0) video.volume = 1;
    $('volSlider').value = video.muted ? '0' : String(video.volume);
    video.play().catch(() => {});
    updateAudioUI();
  }

  function snapToLiveEdge() {
    try {
      if (video.buffered && video.buffered.length > 0) {
        const start = video.buffered.start(0);
        const end = video.buffered.end(video.buffered.length - 1);
        // Keep a healthy 1.2s runway so live-snap never starves into a 4s stall!
        video.currentTime = Math.max(start, end - Math.min(1.2, Math.max(0.25, end - start)));
        video.playbackRate = 1.0;
        video.play().catch(() => {});
      }
    } catch (_) {}
  }

  // ---- Ultra-Low-Latency MSE fMP4 Stream Attachment + Epoch Reconnect -----

  function detachStream() {
    if (state.fmp4GovernorTimer) {
      clearInterval(state.fmp4GovernorTimer);
      state.fmp4GovernorTimer = null;
    }
    if (state.mseAbort) {
      try { state.mseAbort.abort(); } catch (_) {}
      state.mseAbort = null;
    }
    if (state.hlsInst) {
      try { state.hlsInst.destroy(); } catch (_) {}
      state.hlsInst = null;
    }
    state.streamAttached = false;
  }

  function attachFmp4Mse(epoch) {
    if (!('MediaSource' in window)) {
      attachHls();
      return;
    }
    detachStream();
    state.activeTransport = 'fmp4';
    state.streamAttached = true;
    state.attachedEpoch = epoch;
    $('stageProtoPill').textContent = 'fMP4';

    const ac = new AbortController();
    state.mseAbort = ac;
    const ms = new MediaSource();
    const objUrl = URL.createObjectURL(ms);
    video.src = objUrl;

    ms.addEventListener('sourceopen', async () => {
      try {
        const resp = await fetch(`/api/v1/stream.mp4?ep=${epoch}&t=${Date.now()}`, {
          cache: 'no-store',
          signal: ac.signal,
        });
        if (!resp.ok || !resp.body) throw new Error(`HTTP ${resp.status}`);
        const mime = resp.headers.get('X-Stream-Codec') || 'video/mp4; codecs="avc1.640028, mp4a.40.2"';
        if (!MediaSource.isTypeSupported(mime)) throw new Error(`Unsupported MIME ${mime}`);

        const sb = ms.addSourceBuffer(mime);
        sb.mode = 'segments';
        const q = [];
        let appending = false;
        let startedPlayback = false;
        let lastPlayPos = -1;
        let stallTicks = 0;

        const pump = () => {
          if (appending || sb.updating || ms.readyState !== 'open') return;
          if (sb.buffered.length > 0 && video.currentTime - sb.buffered.start(0) > 26) {
            appending = true;
            try {
              sb.remove(sb.buffered.start(0), video.currentTime - 14);
              return;
            } catch (_) {
              appending = false;
            }
          }
          if (!q.length) return;
          const chunk = q.shift();
          appending = true;
          try {
            sb.appendBuffer(chunk);
          } catch (err) {
            appending = false;
            // Recover cleanly from QuotaExceededError (e.g. after switching back from Cinema Studio or hidden tab!)
            if (err && err.name === 'QuotaExceededError' && sb.buffered.length > 0) {
              q.unshift(chunk);
              const bStart = sb.buffered.start(0);
              const bEnd = sb.buffered.end(sb.buffered.length - 1);
              if (bEnd - bStart > 6) {
                appending = true;
                try {
                  sb.remove(bStart, bEnd - 4);
                  return;
                } catch (_) {
                  appending = false;
                }
              }
            }
            if (!ac.signal.aborted) {
              state.streamAttached = false;
              setTimeout(() => attachFmp4Mse(state.streamEpoch), 300);
            }
          }
        };

        sb.addEventListener('updateend', () => {
          appending = false;
          if (!startedPlayback && sb.buffered.length > 0) {
            const bStart = sb.buffered.start(0);
            const bEnd = sb.buffered.end(sb.buffered.length - 1);
            if (bEnd - bStart >= 1.1) {
              startedPlayback = true;
              // Start with up to ~2.8s cushion inside the initial cached 1s GOPs -> ZERO startup stutter!
              video.currentTime = Math.max(bStart + 0.02, bEnd - Math.min(2.8, Math.max(0.8, bEnd - bStart - 0.15)));
              video.playbackRate = 1.0;
              video.play().catch(() => {});
            }
          }
          pump();
        });

        // Sawtooth-aware gentle live-edge governor + stall watchdog:
        // The engine emits discrete 4.25s windows as four 1.0s GOP fragments, so a healthy buffer
        // naturally swings from ~0.8s up to ~5.8s. Keep playbackRate=1.0 across the normal zone!
        state.fmp4GovernorTimer = setInterval(() => {
          if (state.liveHidden) return;
          if (!video.buffered || video.buffered.length === 0) return;
          const bStart = video.buffered.start(0);
          const bEnd = video.buffered.end(video.buffered.length - 1);
          if (video.currentTime < bStart) {
            video.currentTime = bStart + 0.02;
          }
          const ahead = Math.max(0, bEnd - video.currentTime);
          const wDur = state.windowDurS || 4.25;
          $('liveLagLabel').textContent = `${ahead.toFixed(2)}s`;
          $('hudMargin').textContent = `fMP4 · ${ahead.toFixed(2)}s`;
          $('hudMargin').style.color = (ahead >= 0.45 && ahead <= wDur + 3.2) ? '#34d399' : '#fbbf24';

          if (ahead > wDur + 6.0) {
            // Only hard-seek if truly fallen far behind (e.g., backgrounded tab)
            video.currentTime = Math.max(video.currentTime, bEnd - 2.2);
            video.playbackRate = 1.0;
          } else if (ahead > wDur + 2.8) {
            video.playbackRate = 1.04;
          } else if (ahead < 0.60 && !video.paused) {
            video.playbackRate = 0.96;
          } else if (video.playbackRate !== 1.0) {
            video.playbackRate = 1.0;
          }

          // Stall watchdog: if visible and playhead frozen at buffer edge >10s (e.g. post-Cinema Lease pause), reconnect MSE!
          if (startedPlayback && !video.paused) {
            if (Math.abs(video.currentTime - lastPlayPos) < 0.01 && ahead < 0.25) {
              stallTicks += 1;
              if (stallTicks >= 85 && !ac.signal.aborted) { // ~10.2s
                stallTicks = 0;
                state.streamAttached = false;
                attachFmp4Mse(state.streamEpoch);
              }
            } else {
              stallTicks = 0;
              lastPlayPos = video.currentTime;
            }
          }
        }, 120);

        const reader = resp.body.getReader();
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          if (value && value.byteLength > 0) {
            q.push(value);
            pump();
          }
        }
        // Clean EOF (e.g. resolution epoch switch!) -> auto-reconnect smoothly
        if (!ac.signal.aborted) {
          state.streamAttached = false;
          setTimeout(() => attachFmp4Mse(state.streamEpoch), 600);
        }
      } catch (err) {
        if (ac.signal.aborted) return;
        state.streamAttached = false;
        setTimeout(() => attachFmp4Mse(state.streamEpoch), 1400);
      }
    }, { once: true });
  }

  function attachHls() {
    detachStream();
    state.activeTransport = 'hls';
    state.streamAttached = true;
    $('stageProtoPill').textContent = 'HLS';
    const url = `/hls/live.m3u8?t=${Date.now()}`;
    if (window.Hls && window.Hls.isSupported()) {
      const hls = new window.Hls({ liveSyncDurationCount: 2, maxBufferLength: 6 });
      state.hlsInst = hls;
      hls.loadSource(url);
      hls.attachMedia(video);
      hls.on(window.Hls.Events.MANIFEST_PARSED, () => video.play().catch(() => {}));
    } else if (video.canPlayType('application/vnd.apple.mpegurl')) {
      video.src = url;
      video.play().catch(() => {});
    }
  }

  // ---- Dynamic Host-Driven UI Rendering -----------------------------------

  function renderViewerPresets(presets, defViewer) {
    const box = $('nickChips');
    box.innerHTML = '';
    const list = (presets && presets.length) ? presets : (state.locale === 'zh' ? ['阿杰', '小琳', '大白'] : ['Alex', 'Maya', 'Sam']);
    const cur = defViewer || list[0];
    $('nickIn').value = cur;
    list.forEach((nick) => {
      const b = document.createElement('button');
      b.className = 'nick-chip' + (nick === cur ? ' active' : '');
      b.textContent = nick;
      b.onclick = () => {
        $('nickIn').value = nick;
        box.querySelectorAll('.nick-chip').forEach((x) => x.classList.remove('active'));
        b.classList.add('active');
      };
      box.appendChild(b);
    });
  }

  function renderQuickButtons(actions) {
    const box = $('quickBtns');
    box.innerHTML = '';
    (actions || []).forEach((act) => {
      const b = document.createElement('button');
      b.textContent = act.label || act.text || 'Action';
      if (act.type === 'gift') b.className = 'gift-btn';
      b.onclick = () => sendEvent({
        type: act.type || 'chat',
        text: act.text || act.note || '',
        gift_name: act.gift_name || '',
        count: act.count || 1,
        note: act.note || '',
      });
      box.appendChild(b);
    });
  }

  function stateLabelFor(bs) {
    const pui = state.presenceUI || {};
    if (state.locale === state.hostLang) {
      if (bs === 'presence_idle' && pui.idle_state_label) return pui.idle_state_label;
      if (bs === 'vibe_quiet' && pui.quiet_state_label) return pui.quiet_state_label;
    }
    const pack = (I18N[state.locale] || I18N.en).states;
    return pack[bs] || bs || 'LIVE';
  }

  function idleLineFor(rec) {
    const pui = state.presenceUI || {};
    const thought = String(rec.thought || '').trim();
    if (thought && thought !== pui.idle_thought) {
      return `(${thought})`;
    }
    if (rec.prompt_state === 'PRESENCE_AFTERGLOW') {
      return pui.afterglow_feed_label || (state.locale === 'zh' ? '(余韵微笑 · 放松在场)' : '(Warm lingering smile · relaxed on camera)');
    }
    return pui.idle_feed_label || (state.locale === 'zh' ? '(自然在场 · 等待公屏互动)' : '(Relaxed on camera · watching live chat)');
  }

  // Incremental DOM diffing for transcript feed — ZERO scroll-jump or text-selection flicker!
  function updateFeedIncremental(recent) {
    const feed = $('feed');
    if (!recent || !recent.length) {
      if (!feed.children.length) feed.innerHTML = `<div class="hint">${tr('waiting_first')}</div>`;
      return;
    }
    if (feed.children.length === 1 && feed.firstElementChild.classList.contains('hint')) {
      feed.innerHTML = '';
    }

    const curPlayT = (state.activeTransport === 'fmp4' && video.currentTime > 0.1) ? video.currentTime : -1;
    let onAirCaption = '';

    recent.forEach((x) => {
      const wid = String(x.window);
      let row = feed.querySelector(`.feed-row[data-win="${wid}"]`);
      if (!row) {
        row = document.createElement('div');
        row.className = 'feed-row' + (x.event ? ' has-ev' : '');
        row.dataset.win = wid;
        const cls = x.mode === 'silent_or_foley' ? 'silent' : (x.route_tag === 'gift' ? 'gift' : (x.route_tag === 'reply' ? 'reply' : ''));
        const txt = x.say || idleLineFor(x);
        const ps = x.prompt_state ? `·${x.prompt_state}` : '';
        const bsLabel = stateLabelFor(x.broadcast_state) || x.chapter || '';
        const latTag = (x.air_latency_s != null) ? ` <span class="lat-note">[⏱ ${Number(x.air_latency_s).toFixed(2)}s]</span>` : '';
        const evHtml = x.event ? ` <span class="ev-note">← ${escapeHtml(x.event.text || '')}</span>${latTag}` : '';
        row.innerHTML =
          `<span class="play-slot"></span>` +
          `<span class="tag ${cls}">W${x.window} · ${x.t_stream_s}s</span>` +
          `<span class="say-txt">${escapeHtml(txt)}</span>` +
          ` <span class="meta-note">[${escapeHtml(bsLabel + ps)}]</span>${evHtml}`;
        feed.insertBefore(row, feed.firstChild);
      }

      const wDur = x.window_s || state.windowDurS || 4.25;
      const slot = row.querySelector('.play-slot');
      const isOnAir = curPlayT >= 0 && curPlayT >= x.t_stream_s && curPlayT < x.t_stream_s + wDur;
      const isQueued = curPlayT >= 0 && x.t_stream_s > curPlayT;
      row.classList.toggle('on-air', isOnAir);
      if (isOnAir) {
        slot.innerHTML = `<span class="on-air-badge">${tr('on_air')}</span>`;
        onAirCaption = x.say || '';
      } else if (isQueued) {
        slot.innerHTML = `<span class="queued-badge">${tr('queued')}</span>`;
      } else {
        slot.innerHTML = '';
      }
    });

    // Cap rendered rows cleanly
    while (feed.children.length > 45) {
      feed.removeChild(feed.lastChild);
    }

    // Update live on-air caption overlay
    const capHud = $('captionHud');
    if (state.captionsOn && onAirCaption) {
      $('captionText').textContent = onAirCaption;
      capHud.style.display = 'block';
    } else {
      capHud.style.display = 'none';
    }
  }

  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, (m) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[m]));
  }

  function renderEgress(eg) {
    if (!eg || !Object.keys(eg).length) return;
    state.lastEgress = eg;
    const hub = eg.hub || {};
    $('viewerCountBadge').textContent = `${hub.web_viewers || 0} ${tr('viewers_unit')}`;
    $('bitrateBadge').textContent = `${Math.round(hub.bitrate_kbps || 0)} kbps`;
    $('mKbps').textContent = `${Math.round(hub.bitrate_kbps || 0)} kbps`;

    const rec = eg.recording || {};
    $('recordStatusText').textContent = rec.active ? `${tr('recording_prefix')}${rec.path}` : tr('not_recording');
    $('startRecBtn').style.display = rec.active ? 'none' : 'inline-block';
    $('stopRecBtn').style.display = rec.active ? 'inline-block' : 'none';

    const list = $('sinkList');
    const sinks = (eg.sinks || []).filter((s) => s.protocol !== 'record_mp4');
    if (!sinks.length) {
      list.innerHTML = `<div class="hint">${state.locale === 'zh' ? '暂无外发推流任务（上方添加 RTMP / SRT 即可秒级热推流）' : 'No active external push sinks yet. Add an RTMP or SRT target above.'}</div>`;
      return;
    }
    list.innerHTML = sinks.map((s) => `
      <div class="sink-item">
        <div>
          <strong>${escapeHtml(s.protocol.toUpperCase())}</strong> · <span class="mono">${escapeHtml(s.target)}</span>
          <div class="meta-note">uptime ${s.uptime_s || 0}s · frags ${s.frags_sent || 0} · reconnects ${s.reconnects || 0}${s.last_error ? ' · ' + escapeHtml(s.last_error) : ''}</div>
        </div>
        <div class="ctrl-group">
          <span class="sink-state ${escapeHtml(s.state)}">${escapeHtml(s.state)}</span>
          <button class="btn danger sm" data-del-sink="${escapeHtml(s.sink_id)}">Stop</button>
        </div>
      </div>
    `).join('');
    list.querySelectorAll('[data-del-sink]').forEach((b) => {
      b.onclick = async () => {
        const sid = b.getAttribute('data-del-sink');
        await fetch(`/api/v1/egress/sinks/${encodeURIComponent(sid)}`, { method: 'DELETE' });
        showToast(`Stopped sink ${sid}`);
      };
    });
  }

  function applyStatus(d) {
    if (!d) return;
    if (d.window_s) state.windowDurS = Number(d.window_s) || 4.25;

    const pui = d.presence_ui || {};
    state.presenceUI = pui;
    // Keep UI chrome language strictly user-controlled via the 中文/EN toggle (decoupled from host speech language!)
    state.hostLang = (pui.locale || d.language || 'en').toLowerCase() === 'zh' ? 'zh' : 'en';

    // Re-sync host-specific UI whenever sessionVersion or hostId changes (including <50ms persona reload!)
    const sessionChanged = d.session_version !== state.sessionVersion || d.host_id !== state.hostId;
    if (sessionChanged && d.ready) {
      state.sessionVersion = d.session_version;
      state.hostId = d.host_id || '';
      $('demoTitle').textContent = d.display_title || 'RH-H3 Infinite Studio';
      document.title = `${d.display_title || 'RH-H3 Infinite Studio'} · RH-H3 Infinite Studio`;
      $('sceneTagBadge').textContent = pui.scene_tag || d.host_id || '-';
      if (pui.input_placeholder) $('msgIn').placeholder = pui.input_placeholder;
      renderViewerPresets(pui.viewer_presets, pui.default_viewer);
      renderQuickButtons(d.quick_actions || []);
      // Populate Persona hot-reload editor with active host values
      $('pNameIn').value = d.host_name || '';
      $('pTitleIn').value = d.display_title || '';
      $('pSceneTagIn').value = pui.scene_tag || '';
      $('pIdleChapIn').value = pui.idle_chapter || '';
      $('pIdleFeedIn').value = pui.idle_feed_label || '';
      $('pRoleIn').value = d.role_summary || '';
      // Clear feed only if host switched cleanly
      if (state.selectedHost && state.selectedHost !== state.hostId) {
        $('feed').innerHTML = '';
      }
      state.selectedHost = state.hostId;
    }

    if (d.engine && typeof window.rhSyncEngineBadge === 'function') {
      window.rhSyncEngineBadge(d.engine, d.topology || (d.gpus ? `${d.gpus}-GPU` : ''));
    }
    if (d.width && d.height && (d.width !== state.width || d.height !== state.height)) {
      applyAspectLayout(d.width, d.height);
    }

    const sp = d.sparse_attn || {};
    const spBadge = $('sparseBadge');
    if (sp.enabled) {
      spBadge.style.display = 'inline-block';
      spBadge.textContent = `SPARSE (${(sp.dense_layers || []).length}D)`;
    } else {
      spBadge.style.display = 'none';
    }

    // Stream attach or epoch-change auto-reconnect (e.g., live resolution hot-switch!)
    state.streamEpoch = Number(d.stream_epoch || 0);
    if (d.ready && !state.liveHidden && (!state.streamAttached || state.attachedEpoch !== state.streamEpoch)) {
      if (d.transport === 'hls') attachHls();
      else attachFmp4Mse(state.streamEpoch);
    }

    $('stateBadge').textContent = d.ready ? `LIVE · ${Number(d.elapsed_s || 0).toFixed(1)}s` : tr('warming_up');

    const activeMode = (d.latest && d.latest.broadcast_mode) || d.broadcast_mode || 'passive';
    if (Date.now() > (state._modeLatchUntil || 0)) {
      $('modePassiveBtn').classList.toggle('active', activeMode === 'passive');
      $('modeProactiveBtn').classList.toggle('active', activeMode === 'proactive');
    }

    if (d.latest) {
      const L = d.latest;
      const rtfOk = L.rtf < 1.0;
      $('hudRtf').textContent = `W${L.window} · ${Number(L.rtf).toFixed(3)}`;
      $('hudRtf').style.color = rtfOk ? '#34d399' : '#f87171';
      $('stageRtfPill').textContent = `RTF ${Number(L.rtf).toFixed(3)}`;

      const pk = Number(L.seam_peak != null ? L.seam_peak : (L.seam || 0));
      $('hudSeam').textContent = `peak ${pk.toFixed(2)}`;
      $('hudSeam').style.color = pk < 6.0 ? '#34d399' : (pk < 10.0 ? '#fbbf24' : '#f87171');

      $('mQwen').textContent = `${Math.round((L.qwen_s || 0) * 1000)} ms`;
      $('mDit').textContent = `${Number(L.dit_s || 0).toFixed(2)} s`;
      $('mVae').textContent = `${Number(L.vae_s || 0).toFixed(2)} s`;
      $('mPc').textContent = `${Number(L.pc_minor || 0).toFixed(1)}`;
      $('mAud').textContent = `${Number(L.audio_rms || 0).toFixed(4)}`;

      const bs = L.broadcast_state || '';
      state.lastBroadcastState = bs;
      const stEl = $('hudState');
      stEl.textContent = stateLabelFor(bs);
      stEl.className = 'pill ' + (bs === 'gift_thank' ? 'gift' : (bs.startsWith('danmaku') ? 'reply' : ((bs === 'vibe_quiet' || bs === 'presence_idle') ? 'quiet' : '')));
      $('hudPromptState').textContent = L.prompt_state || '-';
      if (L.affect && L.affect.mood_label) $('hudMood').textContent = L.affect.mood_label;
      $('hudChapter').textContent = L.chapter || '-';
      $('hudTopic').textContent = L.topic_note || '-';

      const evWins = (d.recent || []).filter((x) => x.event && x.air_latency_s != null && Number(x.air_latency_s) < 60.0);
      if (evWins.length) {
        const lastEv = evWins[evWins.length - 1];
        const al = Number(lastEv.air_latency_s);
        $('hudLatency').textContent = `${al.toFixed(2)}s (W${lastEv.window})`;
        $('hudLatency').style.color = al <= 6.0 ? '#34d399' : (al <= 9.0 ? '#fbbf24' : '#f87171');
      }
    }

    updateFeedIncremental(d.recent || []);
    if (d.egress) renderEgress(d.egress);
    if (d.config && Object.keys(d.config).length) {
      $('configPre').textContent = JSON.stringify(d.config, null, 2);
    }
  }

  // ---- API Actions --------------------------------------------------------

  async function sendEvent(ev) {
    const nick = ($('nickIn').value || (state.locale === 'zh' ? '观众' : 'Viewer')).trim();
    const body = Object.assign({ nickname: nick, user_id: `web_${nick}` }, ev);
    await fetch('/api/v1/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    const label = ev.type === 'gift' ? `${nick} sent ${ev.gift_name}` : `${nick}: ${ev.text}`;
    showToast(`✓ Sent -> ${label}`);
  }

  async function loadHostsCatalog() {
    try {
      const r = await fetch('/api/v1/hosts', { cache: 'no-store' });
      const data = await r.json();
      const hg = $('hostGrid');
      hg.innerHTML = '';
      (data.hosts || []).forEach((h) => {
        const card = document.createElement('button');
        card.className = 'host-card' + (h.host_id === state.hostId ? ' selected' : '');
        const assetBadge = h.assets_installed === false
          ? `<span class="asset-badge missing" title="${escapeHtml(h.install_hint || 'rh-infinite download --target assets')}">⬇ ${state.locale === 'zh' ? '需下载素材' : 'Download assets'}</span>`
          : `<span class="asset-badge ok">✓ ${state.locale === 'zh' ? '已就绪' : 'Ready'}</span>`;
        card.innerHTML = `<b>${escapeHtml(h.name)} (${escapeHtml(h.language.toUpperCase())})</b>` +
          `<small>${escapeHtml(h.scene_tag)}</small>` +
          `<small>${h.width}×${h.height} · ${escapeHtml(h.aspect)}</small>` +
          assetBadge;
        card.onclick = () => {
          state.selectedHost = h.host_id;
          state.selectedWidth = h.width;
          state.selectedHeight = h.height;
          hg.querySelectorAll('.host-card').forEach((x) => x.classList.remove('selected'));
          card.classList.add('selected');
          highlightResChip(h.width, h.height);
        };
        hg.appendChild(card);
      });

      const rg = $('resGrid');
      rg.innerHTML = '';
      (data.resolutions || []).forEach((res) => {
        const b = document.createElement('button');
        b.className = 'res-chip';
        b.dataset.w = String(res.width);
        b.dataset.h = String(res.height);
        b.textContent = res.label;
        b.onclick = () => {
          state.selectedWidth = res.width;
          state.selectedHeight = res.height;
          highlightResChip(res.width, res.height);
        };
        rg.appendChild(b);
      });
      highlightResChip(state.width, state.height);
    } catch (_) {}
  }

  function highlightResChip(w, h) {
    document.querySelectorAll('.res-chip').forEach((b) => {
      b.classList.toggle('selected', Number(b.dataset.w) === w && Number(b.dataset.h) === h);
    });
  }

  async function loadEgressEndpoints() {
    try {
      const r = await fetch('/api/v1/egress', { cache: 'no-store' });
      const d = await r.json();
      if (d.endpoints) {
        $('pullFmp4Url').value = d.endpoints.fmp4_url || '';
        $('pullHlsUrl').value = d.endpoints.hls_url || '';
      }
    } catch (_) {}
  }

  // ---- Wire Events & Keyboard Shortcuts -----------------------------------

  function initBindings() {
    // Explicit Bilingual UI Switcher (中文 / EN — persists in localStorage, decoupled from host language!)
    document.querySelectorAll('[data-ui-lang]').forEach((btn) => {
      btn.onclick = () => {
        const lang = btn.getAttribute('data-ui-lang');
        applyLocale(lang, true);
        if (_lastRecent.length) {
          $('feed').innerHTML = '';
          updateFeedIncremental(_lastRecent);
        }
      };
    });

    // Tabs
    document.querySelectorAll('.tab-btn').forEach((btn) => {
      btn.onclick = () => {
        const t = btn.getAttribute('data-tab');
        document.querySelectorAll('.tab-btn').forEach((b) => b.classList.toggle('active', b === btn));
        document.querySelectorAll('.tab-panel').forEach((p) => p.classList.toggle('active', p.id === `tab-${t}`));
        if (t === 'host') loadHostsCatalog();
        if (t === 'egress') loadEgressEndpoints();
      };
    });

    // Stage buttons
    $('playPauseBtn').onclick = () => {
      if (video.paused) { video.play().catch(() => {}); $('playPauseBtn').textContent = '❚❚'; }
      else { video.pause(); $('playPauseBtn').textContent = '▶'; }
    };
    $('muteBtn').onclick = toggleMute;
    $('unmuteBanner').onclick = toggleMute;
    $('volSlider').oninput = (e) => {
      const v = Number(e.target.value);
      video.volume = v;
      video.muted = (v === 0);
      updateAudioUI();
    };
    $('liveSnapBtn').onclick = snapToLiveEdge;
    $('ccToggleBtn').onclick = () => {
      state.captionsOn = !state.captionsOn;
      $('ccToggleBtn').classList.toggle('active', state.captionsOn);
      if (!state.captionsOn) $('captionHud').style.display = 'none';
    };
    $('theaterBtn').onclick = toggleTheater;
    $('topTheaterBtn').onclick = toggleTheater;
    $('fsBtn').onclick = toggleFullscreen;
    $('topFullscreenBtn').onclick = toggleFullscreen;
    video.ondblclick = toggleFullscreen;

    // Auto-hide controls on mouse idle inside fullscreen
    stageWrap.addEventListener('mousemove', () => {
      stageWrap.classList.remove('idle-cursor');
      clearTimeout(state.fsIdleTimer);
      if (isFullscreen()) {
        state.fsIdleTimer = setTimeout(() => stageWrap.classList.add('idle-cursor'), 2600);
      }
    });

    // Keyboard shortcuts (ignored when typing inside inputs!)
    document.addEventListener('keydown', (e) => {
      if (['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement?.tagName)) return;
      if (e.key === 'f' || e.key === 'F') { e.preventDefault(); toggleFullscreen(); }
      else if (e.key === 't' || e.key === 'T') { e.preventDefault(); toggleTheater(); }
      else if (e.key === 'm' || e.key === 'M') { e.preventDefault(); toggleMute(); }
    });

    // Broadcast Mode (instant optimistic toggle + 6s latch while driver transitions on next window boundary)
    const setBroadcastMode = (mode) => {
      state._modeLatchUntil = Date.now() + 6000;
      $('modePassiveBtn').classList.toggle('active', mode === 'passive');
      $('modeProactiveBtn').classList.toggle('active', mode === 'proactive');
      fetch('/api/v1/mode', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ mode }),
      }).catch(() => {});
    };
    $('modePassiveBtn').onclick = () => setBroadcastMode('passive');
    $('modeProactiveBtn').onclick = () => setBroadcastMode('proactive');

    // Send Chat
    const doSend = () => {
      const el = $('msgIn');
      const txt = el.value.trim();
      if (!txt) return;
      sendEvent({ type: 'chat', text: txt });
      el.value = '';
    };
    $('sendChatBtn').onclick = doSend;
    $('msgIn').addEventListener('keydown', (e) => { if (e.key === 'Enter') doSend(); });

    // Custom Image / Voice Upload
    const handleUpload = async (kind, file) => {
      if (!file) return;
      const fd = new FormData();
      fd.append('file', file);
      const r = await fetch(`/api/v1/session/upload?kind=${kind}`, { method: 'POST', body: fd });
      const d = await r.json();
      if (!r.ok) { showToast(`Upload error: ${d.error}`); return; }
      if (kind === 'image') state.uploadedImagePath = d.path;
      else state.uploadedAudioPath = d.path;
      $('uploadMeta').textContent = `Uploaded ${kind}: ${d.filename} (${Math.round(d.bytes / 1024)} KB)`;
    };
    $('uploadImgIn').onchange = (e) => handleUpload('image', e.target.files?.[0]);
    $('uploadAudIn').onchange = (e) => handleUpload('audio', e.target.files?.[0]);

    // Apply Zero-Recompile Session Switch
    $('applySessionBtn').onclick = async () => {
      const payload = {
        host: state.selectedHost || state.hostId || null,
        width: state.selectedWidth || 0,
        height: state.selectedHeight || 0,
        ref_image: state.uploadedImagePath || null,
        ref_audio: state.uploadedAudioPath || null,
      };
      const r = await fetch('/api/v1/session/switch', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const d = await r.json();
      if (!r.ok) { showToast(`Switch error: ${d.error}`); return; }
      showToast('⚡ Live session switch queued (zero recompile) — updating on next window boundary...', 8000);
      state.uploadedImagePath = '';
      state.uploadedAudioPath = '';
      $('uploadMeta').textContent = '';
    };

    // Apply <50ms Persona Hot-Reload
    $('applyPersonaBtn').onclick = async () => {
      const payload = {
        name: $('pNameIn').value.trim() || null,
        display_title: $('pTitleIn').value.trim() || null,
        scene_tag: $('pSceneTagIn').value.trim() || null,
        idle_chapter: $('pIdleChapIn').value.trim() || null,
        idle_feed_label: $('pIdleFeedIn').value.trim() || null,
        role_summary: $('pRoleIn').value.trim() || null,
      };
      const r = await fetch('/api/v1/session/persona', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      if (r.ok) showToast('⚡ Persona hot-reloaded (<50ms, zero stream interruption)!');
    };

    // Copy buttons
    document.querySelectorAll('[data-copy]').forEach((btn) => {
      btn.onclick = () => {
        const el = $(btn.getAttribute('data-copy'));
        if (!el) return;
        navigator.clipboard?.writeText(el.value).catch(() => {});
        btn.textContent = '✓';
        setTimeout(() => { btn.textContent = tr('copy_btn'); }, 1200);
      };
    });

    // Egress RTMP / SRT push
    $('addSinkBtn').onclick = async () => {
      const protocol = $('sinkProtoSel').value;
      const url = $('sinkUrlIn').value.trim();
      if (!url) return;
      const r = await fetch('/api/v1/egress/sinks', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ protocol, url }),
      });
      const d = await r.json();
      if (!r.ok) { showToast(`Egress error: ${d.error}`); return; }
      $('sinkUrlIn').value = '';
      showToast(`✓ Pushing ${protocol.toUpperCase()} -> ${d.target}`);
    };

    // MP4 Recording toggle
    $('startRecBtn').onclick = async () => {
      await fetch('/api/v1/egress/record', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ action: 'start' }) });
      showToast('● Started zero-re-encode MP4 recording');
    };
    $('stopRecBtn').onclick = async () => {
      await fetch('/api/v1/egress/record', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ action: 'stop' }) });
      showToast('■ Stopped MP4 recording');
    };
  }

  // ---- SSE Live Telemetry with Automatic Polling Fallback -----------------

  let _lastRecent = [];

  function pollPlayheadSync() {
    if (state.activeTransport === 'fmp4' && video.currentTime > 0.1 && _lastRecent.length) {
      updateFeedIncremental(_lastRecent);
    }
  }

  function handleStatusUpdate(d) {
    if (d && d.recent) _lastRecent = d.recent;
    applyStatus(d);
  }

  async function pollFallback() {
    try {
      const r = await fetch('/api/v1/status', { cache: 'no-store' });
      handleStatusUpdate(await r.json());
    } catch (_) {}
  }

  window.h3LiveSetVisible = function h3LiveSetVisible(visible) {
    state.liveHidden = !visible;
    if (!visible) {
      // Detach hidden MSE stream while editing in Cinema Studio so SourceBuffer never overflows!
      detachStream();
      try { video.pause(); } catch (_) {}
    } else if (state.activeTransport === 'fmp4') {
      // Seamlessly reconnect to live edge when returning from Cinema Studio!
      attachFmp4Mse(state.streamEpoch);
    } else if (state.activeTransport === 'hls') {
      attachHls();
    }
  };

  initBindings();
  applyLocale(state.locale, false);
  updateAudioUI();
  loadEgressEndpoints();
  pollFallback();

  if ('EventSource' in window) {
    const es = new EventSource('/api/v1/events');
    es.addEventListener('status', (ev) => {
      try { handleStatusUpdate(JSON.parse(ev.data)); } catch (_) {}
    });
    es.onerror = () => {
      es.close();
      setInterval(pollFallback, 750);
    };
  } else {
    setInterval(pollFallback, 750);
  }
  setInterval(pollPlayheadSync, 350);
})();
