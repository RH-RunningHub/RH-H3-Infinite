/* RH-H3 Infinite — Unified Engine Switcher, H3 9+3 Cinema Co-Pilot & SenseNova-Realita Single-GPU Controller
 * Coordinates:
 *   1. Top-bar Engine Switcher (`RH-H3 Infinite` <-> `SenseNova-Realita`) + active Topology Badge (`8-GPU` / `4-GPU` / `1-GPU`)
 *   2. Workspace Mode Switch (`Live Studio` <-> `Cinema / Single-GPU Output`)
 *   3. RH-H3 Infinite One-Prompt `9+3` Cinema (`2+2` / `3+3` / `4+4` + `1gpu` / `serve` + MasterDirector v4.1)
 *   4. SenseNova-Realita Single-GPU `5s–60s` (`544p / 768p`, `Ref2VA / RefA2V / RefA2VA`)
 */
(() => {
  'use strict';

  const C_I18N = {
    en: {
      mode_live: '📡 Live Studio',
      mode_cinema: '🎬 Cinema / Single-GPU Output',
      c_prompt_title: 'RH-H3 Infinite · One-Prompt 9+3 Cinema (MasterDirector v4.1)',
      c_prompt_ph: 'Describe ANY film, story, 3D animation, papercraft explainer, or product commercial in one sentence...',
      c_backend: 'Render Backend',
      c_tier: 'Two-Pass Tier',
      c_aspect: 'Aspect',
      c_duration: 'Duration',
      c_lang: 'Dialogue',
      c_style: 'Style Skill',
      c_plan_btn: '✨ Plan Storyboard (Co-Pilot)',
      c_auto_btn: '🎬 One-Click Plan & Render',
      c_render_btn: '🚀 Render Full Film',
      c_play_master: '▶ Master MP4',
      c_download: '⬇ Download MP4',
      c_assets_title: 'AssetRegistry (9+3 Pool: ≤9 Img · ≤3 Vid · ≤3 Aud)',
      c_add_img: '+ Ref Image',
      c_add_vid: '+ Ref Video',
      c_add_aud: '+ Ref Voice',
      c_sb_title: 'Per-Window Director Co-Pilot (Prompt + 9+3 Refs)',
      c_save_win: '💾 Save',
      c_reroll_win: '🔄 Reroll',
      c_preview_win: '▶ Preview',
      c_projects: 'Projects',
      c_ready: 'Ready',
      c_pending: 'Auto-Bootstrap',
      c_locked: 'User Locked',
      c_no_proj: 'Enter a prompt above or select a previous project to begin.',
      c_preset_1: '🚀 Mars Bioluminescent Orchid (Sci-Fi Drama)',
      c_preset_2: '✂️ Papercraft Black Hole Explainer (Stop-Motion)',
      c_preset_3: '💎 Obsidian Perfume Commercial (Product Ad)',
      r_stage_title: 'SenseNova-Realita Single-GPU Output',
      r_panel_title: 'SenseNova-Realita SM120 · Single-GPU 1-Pass (5s–60s)',
      r_prompt_ph: 'Describe motion, expression, and spoken dialogue...',
      r_global_ph: 'Optional global scene / lighting context...',
      r_mode: 'Task Mode',
      r_res: 'Resolution',
      r_duration: 'Duration',
      r_seed: 'Seed',
      r_add_img: '🖼️ + Ref Image (1–6)',
      r_add_aud: '🎤 + Voice / Drive WAV',
      r_gen_btn: '🚀 Generate Single-GPU Video',
      r_jobs: 'Realita Jobs',
    },
    zh: {
      mode_live: '📡 直播演播室',
      mode_cinema: '🎬 长视频 / 单卡直出',
      c_prompt_title: 'RH-H3 无限模型 · 一句话 9+3 长视频（MasterDirector v4.1）',
      c_prompt_ph: '输入任意一句创意提示词：电影剧情、双人对话、3D 动画、折纸定格科普、或极简产品广告...',
      c_backend: '渲染后端',
      c_tier: '两阶段画质档位',
      c_aspect: '画幅比例',
      c_duration: '目标时长',
      c_lang: '对白语言',
      c_style: '风格技能',
      c_plan_btn: '✨ 生成分镜与 9+3 清单',
      c_auto_btn: '🎬 一键规划并生成成片',
      c_render_btn: '🚀 开始渲染整片',
      c_play_master: '▶ 播放成片',
      c_download: '⬇ 下载成片 MP4',
      c_assets_title: '多模态资产池 AssetRegistry（官方上限 ≤9图 · ≤3视 · ≤3音）',
      c_add_img: '+ 上传参考图',
      c_add_vid: '+ 上传参考视频',
      c_add_aud: '+ 上传参考音色',
      c_sb_title: '逐窗导演 Co-Pilot（提示词 + 9+3 参考清单编排）',
      c_save_win: '💾 保存本窗',
      c_reroll_win: '🔄 单镜重拍',
      c_preview_win: '▶ 预览本镜',
      c_projects: '历史项目',
      c_ready: '已自举锁定',
      c_pending: '首秀自动自举',
      c_locked: '用户锁定',
      c_no_proj: '在上方输入一句话提示词，或从下拉框选择已有长视频项目。',
      c_preset_1: '🚀 火星温室蓝兰花（双人科幻剧情）',
      c_preset_2: '✂️ 折纸定格动画：黑洞如何诞生（科普）',
      c_preset_3: '💎 黑曜石香水极简商业广告（产品广告）',
      r_stage_title: '商汤 Realita 单卡直出预览台',
      r_panel_title: '商汤 Realita SM120 · 单卡 1-Pass 高速直出（5s–60s）',
      r_prompt_ph: '描述人物动作、表情与自然口播台词...',
      r_global_ph: '可选：全局场景与灯光环境描述...',
      r_mode: '任务模式',
      r_res: '分辨率',
      r_duration: '输出时长',
      r_seed: '随机种子',
      r_add_img: '🖼️ + 参考图（1–6 张）',
      r_add_aud: '🎤 + 音色 / 驱动音频 WAV',
      r_gen_btn: '🚀 启动单卡直出生成',
      r_jobs: '历史直出任务',
    },
  };

  const PRESET_PROMPTS = {
    p1: {
      en: 'Inside a dusk-lit Martian geodesic greenhouse, astronaut Lin discovers a glowing cobalt-blue orchid that survived the frost cycle and calls engineer Maya over the airlock console to secure it before a dust storm hits.',
      zh: '火星黄昏的穹顶温室里，宇航员林周发现一株熬过冰霜周期的发光蓝兰花，在沙尘暴逼近前叫来工程师玛雅一起护送生态舱进入气闸。',
      aspect: '768p_16x9',
      duration: 30,
    },
    p2: {
      en: 'A handcrafted papercraft stop-motion explainer showing how a massive star collapses into a glowing spinning black hole that bends paper starlight beams around its event horizon.',
      zh: '一部手工折纸定格动画科普短片，生动展示一颗大质量恒星如何坍缩成旋转发光的黑洞，并弯曲周围纸片星光的轨迹。',
      aspect: '768p_16x9',
      duration: 30,
    },
    p3: {
      en: 'A sleek minimalist luxury perfume commercial: an obsidian glass flacon rises from dark mirror-like water ripples under golden rim light as mist blooms into floating amber petals.',
      zh: '一支极简奢华香水商业广告：黑曜石玻璃香水瓶在金色轮廓光下从幽暗镜面水波中缓缓升起，细密水雾绽放成悬浮琥珀花瓣。',
      aspect: '768p_16x9',
      duration: 24,
    },
  };

  let activeEngine = 'h3'; // 'h3' | 'realita'
  let activeTopology = '8-GPU';
  let appMode = 'live'; // 'live' | 'cinema'

  // H3 Cinema state
  let curProjectId = null;
  let curStoryboard = null;
  let lastPlayerProjectId = null;
  let uploadedUserAssets = [];
  let cinemaSse = null;

  // Realita Single-GPU state
  let realitaRefImages = [];
  let realitaAudioPath = '';
  let realitaSse = null;

  const $ = (id) => document.getElementById(id);

  function getLang() {
    const zhBtn = $('uiLangZhBtn');
    return zhBtn && zhBtn.classList.contains('active') ? 'zh' : 'en';
  }
  function ct(key) {
    const lang = getLang();
    return (C_I18N[lang] && C_I18N[lang][key]) || C_I18N.en[key] || key;
  }

  function applyCinemaI18n() {
    document.querySelectorAll('[data-ci18n]').forEach((el) => {
      const k = el.getAttribute('data-ci18n');
      if (k) el.textContent = ct(k);
    });
    document.querySelectorAll('[data-ci18n-placeholder]').forEach((el) => {
      const k = el.getAttribute('data-ci18n-placeholder');
      if (k) el.setAttribute('placeholder', ct(k));
    });
    const pIn = $('cinemaPromptIn');
    if (pIn) pIn.placeholder = ct('c_prompt_ph');
  }

  function renderEngineUI() {
    $('engineH3Btn')?.classList.toggle('active', activeEngine === 'h3');
    $('engineRealitaBtn')?.classList.toggle('active', activeEngine === 'realita');
    const topoEl = $('topologyBadge');
    if (topoEl && activeTopology) topoEl.textContent = activeTopology;
    const pill = $('stageEnginePill');
    if (pill) pill.textContent = activeEngine === 'realita' ? 'Realita' : 'RH-H3';

    const h3Ws = $('h3CinemaWorkspace');
    const rWs = $('realitaOutputWorkspace');
    if (h3Ws) h3Ws.style.display = activeEngine === 'h3' ? 'grid' : 'none';
    if (rWs) rWs.style.display = activeEngine === 'realita' ? 'grid' : 'none';
  }

  window.rhSyncEngineBadge = function rhSyncEngineBadge(eng, topo) {
    if (topo) activeTopology = topo;
    if (eng === 'h3' || eng === 'realita') {
      const topoEl = $('topologyBadge');
      if (topoEl && activeTopology) topoEl.textContent = activeTopology;
    }
  };

  async function selectEngine(eng) {
    activeEngine = eng === 'realita' ? 'realita' : 'h3';
    renderEngineUI();
    try {
      const resp = await fetch('/api/v1/engine', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ engine: activeEngine }),
      });
      const d = await resp.json();
      if (d.ok) {
        activeEngine = d.engine;
        activeTopology = d.topology || activeTopology;
        renderEngineUI();
      }
    } catch (_) {}
    if (appMode === 'cinema') {
      if (activeEngine === 'realita') loadRealitaJobs();
      else loadProjectsList();
    }
  }

  async function fetchEngineState() {
    try {
      const r = await fetch('/api/v1/engine', { cache: 'no-store' });
      const d = await r.json();
      if (d.ok) {
        activeEngine = d.engine || 'h3';
        activeTopology = d.topology || '8-GPU';
        renderEngineUI();
      }
    } catch (_) {}
  }

  function setAppMode(mode) {
    appMode = mode === 'cinema' ? 'cinema' : 'live';
    const liveShell = document.querySelector('.studio-shell');
    const cinemaShell = $('cinemaShell');
    if (liveShell) liveShell.style.display = appMode === 'live' ? '' : 'none';
    if (cinemaShell) cinemaShell.style.display = appMode === 'cinema' ? 'block' : 'none';
    $('modeSwitchLiveBtn')?.classList.toggle('active', appMode === 'live');
    $('modeSwitchCinemaBtn')?.classList.toggle('active', appMode === 'cinema');
    if (typeof window.h3LiveSetVisible === 'function') {
      window.h3LiveSetVisible(appMode === 'live');
    }
    if (appMode === 'cinema') {
      renderEngineUI();
      if (activeEngine === 'realita') loadRealitaJobs();
      else loadProjectsList();
    }
  }

  async function pollModelServerHealth() {
    try {
      const r = await fetch('/api/v1/model_server/status');
      const d = await r.json();
      const badge = $('msStatusBadge');
      if (!badge) return;
      if (d.reachable && d.ready) {
        const holder = d.lease && d.lease.holder ? `${d.lease.role || 'busy'}` : 'idle';
        const maxV = d.vram_allocated_gb && d.vram_allocated_gb.length ? Math.max(...d.vram_allocated_gb).toFixed(1) : '-';
        const ng = d.n_gpus ? `${d.n_gpus}-GPU` : activeTopology;
        activeTopology = ng;
        const topoEl = $('topologyBadge');
        if (topoEl) {
          if (topoEl.textContent !== ng) topoEl.textContent = ng;
          if (d.topology) topoEl.title = `${ng} · ${d.topology}`;
        }
        badge.textContent = `🟢 ${d.engine || 'h3'} ${ng} ${maxV}G · ${holder}`;
        badge.className = 'meta-chip ms-ready';
      } else if (d.reachable) {
        badge.textContent = `🟡 ${d.engine || 'serve'} Loading...`;
        badge.className = 'meta-chip';
      } else {
        badge.textContent = '⚪ Serve Offline (1-GPU Ready)';
        badge.className = 'meta-chip';
      }
    } catch (_) {}
  }

  // ---- H3 Infinite Cinema -------------------------------------------------

  function setCinemaStatus(msg, isErr = false) {
    const el = $('cinemaStatusBar');
    if (!el) return;
    el.textContent = msg;
    el.style.display = msg ? 'block' : 'none';
    el.className = isErr ? 'toast-bar err' : 'toast-bar';
  }

  async function loadProjectsList() {
    try {
      const r = await fetch('/api/v1/cinema/projects');
      const d = await r.json();
      const sel = $('cinemaProjectSel');
      if (!sel) return;
      const prev = curProjectId || sel.value;
      sel.innerHTML = `<option value="">-- ${ct('c_projects')} (${(d.projects || []).length}) --</option>`;
      (d.projects || []).forEach((p) => {
        const opt = document.createElement('option');
        opt.value = p.project_id;
        opt.textContent = `${p.title} (${p.done_windows}/${p.total_windows}w · ${p.width}×${p.height})`;
        sel.appendChild(opt);
      });
      if (prev && (d.projects || []).some((p) => p.project_id === prev)) {
        sel.value = prev;
      } else if (!curProjectId && d.projects && d.projects.length > 0) {
        sel.value = d.projects[0].project_id;
        await loadProject(d.projects[0].project_id);
      }
    } catch (_) {}
  }

  async function loadProject(pid) {
    if (!pid) return;
    const r = await fetch(`/api/v1/cinema/projects/${encodeURIComponent(pid)}`);
    const d = await r.json();
    if (!d.ok) {
      setCinemaStatus(d.error || 'Failed to load project', true);
      return;
    }
    curProjectId = pid;
    curStoryboard = d.storyboard;
    renderCinemaView();
    if (d.running) attachCinemaSse(pid);
  }

  function renderAssetRegistry() {
    const wrap = $('cinemaAssetsGrid');
    if (!wrap) return;
    wrap.innerHTML = '';

    if (!curStoryboard) {
      if (!uploadedUserAssets.length) {
        wrap.innerHTML = `<div class="hint">${ct('c_no_proj')}</div>`;
        return;
      }
      uploadedUserAssets.forEach((a) => {
        const card = document.createElement('div');
        card.className = 'asset-card';
        card.innerHTML = `<div class="asset-head"><strong>${a.name}</strong><span class="pill">${a.kind}</span></div><div class="hint">${a.filename || a.path}</div>`;
        wrap.appendChild(card);
      });
      return;
    }

    const assets = Object.values((curStoryboard.registry && curStoryboard.registry.assets) || {});
    assets.forEach((a) => {
      const card = document.createElement('div');
      card.className = `asset-card status-${a.status}`;
      const badgeTxt = a.status === 'user_locked' ? ct('c_locked') : (a.status === 'ready' ? ct('c_ready') : ct('c_pending'));
      const thumbHtml = (a.kind === 'image' && a.media_url)
        ? `<img class="asset-thumb" src="${a.media_url}?t=${Date.now()}" alt="${a.name}" />`
        : `<div class="asset-icon">${a.kind === 'audio' ? '🎤' : (a.kind === 'video' ? '🎞️' : '🎨')}</div>`;
      card.innerHTML = `
        ${thumbHtml}
        <div class="asset-meta">
          <div class="asset-head"><strong>${a.name}</strong><span class="pill subtle">${a.category}</span></div>
          <div class="asset-id mono">${a.asset_id} · <span>${badgeTxt}</span></div>
          <div class="asset-desc">${(a.desc_en || '').slice(0, 88)}</div>
        </div>
      `;
      wrap.appendChild(card);
    });
  }

  function playMediaUrl(videoId, labelId, url, label) {
    const v = $(videoId);
    if (!v || !url) return;
    v.src = `${url}${url.includes('?') ? '&' : '?'}t=${Date.now()}`;
    v.load();
    v.play().catch(() => {});
    const lbl = $(labelId);
    if (lbl) lbl.textContent = label || url;
  }

  function renderCinemaView() {
    renderAssetRegistry();
    const list = $('cinemaStoryboardList');
    if (!list) return;
    list.innerHTML = '';

    if (!curStoryboard) {
      list.innerHTML = `<div class="hint">${ct('c_no_proj')}</div>`;
      return;
    }

    const spec = curStoryboard.spec || {};
    const wins = curStoryboard.windows || [];
    const doneN = wins.filter((w) => w.status === 'done').length;
    const hdr = $('cinemaProjTitle');
    if (hdr) {
      hdr.textContent = `${spec.title || curProjectId} · ${spec.width}×${spec.height} · ${wins.length}w (~${curStoryboard.total_estimated_duration_s || 0}s) · ${doneN}/${wins.length} done`;
    }

    const renderBtn = $('cinemaRenderBtn');
    if (renderBtn) renderBtn.disabled = false;

    const masterBtn = $('cinemaPlayMasterBtn');
    const dlBtn = $('cinemaDownloadBtn');
    if (curStoryboard.final_mp4_url) {
      if (masterBtn) {
        masterBtn.disabled = false;
        masterBtn.onclick = () => playMediaUrl('cinemaPlayer', 'cinemaPlayerLabel', curStoryboard.final_mp4_url, `Master · ${spec.title}`);
      }
      if (dlBtn) {
        dlBtn.href = curStoryboard.final_mp4_url;
        dlBtn.style.display = 'inline-flex';
      }
      const v = $('cinemaPlayer');
      if (v && (!v.getAttribute('src') || lastPlayerProjectId !== curProjectId)) {
        lastPlayerProjectId = curProjectId;
        playMediaUrl('cinemaPlayer', 'cinemaPlayerLabel', curStoryboard.final_mp4_url, `Master · ${spec.title}`);
      }
    } else {
      if (masterBtn) masterBtn.disabled = true;
      if (dlBtn) dlBtn.style.display = 'none';
    }

    const allAssets = Object.values((curStoryboard.registry && curStoryboard.registry.assets) || {});

    wins.forEach((w) => {
      const card = document.createElement('div');
      card.className = `shot-card status-${w.status || 'planned'}`;
      const visIds = new Set(((w.refs && w.refs.visuals) || []).map((x) => x.asset_id));
      const audIds = new Set(((w.refs && w.refs.audios) || []).map((x) => x.asset_id));

      const refBadgesHtml = [
        ...((w.refs && w.refs.visuals) || []).map((v, i) => `<span class="ref-chip img">&lt;Pic ${i + 1}&gt; ${v.asset_id} (${v.retention})</span>`),
        ...((w.refs && w.refs.videos) || []).map((v, i) => `<span class="ref-chip vid">&lt;Vid ${i + 1}&gt; ${v.asset_id}</span>`),
        ...((w.refs && w.refs.audios) || []).map((a, i) => `<span class="ref-chip aud">&lt;Aud ${i + 1}&gt; ${a.speaker_id}:${a.asset_id}</span>`),
      ].join('') || '<span class="ref-chip zero">0-Ref T2VA</span>';

      const dialText = (w.dialogue_turns || []).map((t) => `[${t.speaker_id}] ${t.line}`).join('\n');
      const qaScore = w.qa_report && w.qa_report.score !== undefined ? `QA ${w.qa_report.score}` : '';
      const thumbImg = w.thumbnail_url ? `<img class="shot-thumb" src="${w.thumbnail_url}?t=${Date.now()}" />` : '';

      const refPickerHtml = allAssets.map((a) => {
        const checked = a.kind === 'audio' ? audIds.has(a.asset_id) : visIds.has(a.asset_id);
        return `<label class="ref-chk"><input type="checkbox" data-ref-aid="${a.asset_id}" data-ref-kind="${a.kind}" ${checked ? 'checked' : ''} /> ${a.name} (${a.kind[0].toUpperCase()})</label>`;
      }).join('');

      card.innerHTML = `
        <div class="shot-head">
          <div class="shot-title-row">
            <strong>W${String(w.window_id).padStart(2, '0')} · ${w.shot_id}</strong>
            <span class="pill ${w.transition_in === 'CONTINUE' ? 'mood' : 'subtle'}">${w.transition_in}</span>
            <select class="mini-sel" data-field="latent_frames">
              ${[17, 22, 27, 32, 37].map((t) => `<option value="${t}" ${w.latent_frames === t ? 'selected' : ''}>T=${t}</option>`).join('')}
            </select>
            <span class="pill subtle">${w.audio_mode}</span>
            ${qaScore ? `<span class="pill">${qaScore}</span>` : ''}
          </div>
          <div class="shot-btns">
            ${w.preview_mp4_url ? `<button class="btn sm" data-act="preview">${ct('c_preview_win')}</button>` : ''}
            <button class="btn sm" data-act="save">${ct('c_save_win')}</button>
            <button class="btn sm accent" data-act="reroll" ${w.status !== 'done' ? 'disabled' : ''}>${ct('c_reroll_win')}</button>
          </div>
        </div>
        <div class="shot-body">
          ${thumbImg}
          <div class="shot-fields">
            <div class="ref-row">${refBadgesHtml}</div>
            <textarea class="text-in shot-ta" rows="2" data-field="visual_beat" placeholder="Visual beat...">${w.visual_beat || ''}</textarea>
            <input class="text-in shot-in" data-field="camera_motion" value="${(w.camera_motion || '').replace(/"/g, '&quot;')}" placeholder="Camera motion..." />
            ${dialText ? `<div class="shot-dialogue">${dialText}</div>` : ''}
            <details class="shot-details">
              <summary>9+3 Refs &amp; Compiled Official H3 Prompt</summary>
              <div class="ref-picker">${refPickerHtml}</div>
              <pre class="compiled-pre">${(w.compiled_prompt || '').replace(/</g, '&lt;')}</pre>
            </details>
          </div>
        </div>
      `;

      card.querySelector('[data-act="preview"]')?.addEventListener('click', () => {
        playMediaUrl('cinemaPlayer', 'cinemaPlayerLabel', w.preview_mp4_url, `W${w.window_id} · ${w.shot_id}`);
      });

      card.querySelector('[data-act="save"]')?.addEventListener('click', async () => {
        const vb = card.querySelector('[data-field="visual_beat"]').value;
        const cm = card.querySelector('[data-field="camera_motion"]').value;
        const lt = parseInt(card.querySelector('[data-field="latent_frames"]').value, 10);
        const visuals = [];
        const audios = [];
        card.querySelectorAll('.ref-picker input[type="checkbox"]:checked').forEach((chk) => {
          const aid = chk.getAttribute('data-ref-aid');
          const kind = chk.getAttribute('data-ref-kind');
          const rec = (curStoryboard.registry && curStoryboard.registry.assets && curStoryboard.registry.assets[aid]) || {};
          if (kind === 'image') {
            visuals.push({ asset_id: aid, role: rec.category === 'location' ? 'location' : (rec.category === 'prop' ? 'prop' : 'subject'), retention: rec.category === 'location' ? 'partially_preserved' : 'fully_preserved', priority: rec.priority || 'hero', usage: rec.desc_en || '' });
          } else if (kind === 'audio') {
            audios.push({ asset_id: aid, speaker_id: `S${audios.length + 1}`, subject_asset_id: '', usage: rec.voice_desc_en || '' });
          }
        });
        setCinemaStatus(`Saving W${w.window_id}...`);
        const resp = await fetch(`/api/v1/cinema/projects/${encodeURIComponent(curProjectId)}/windows/${w.window_id}`, {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ visual_beat: vb, camera_motion: cm, latent_frames: lt, refs: { visuals, videos: (w.refs && w.refs.videos) || [], audios } }),
        });
        const dd = await resp.json();
        if (!dd.ok) {
          setCinemaStatus(`Validation error: ${(dd.errors || [dd.error]).join(', ')}`, true);
          return;
        }
        curStoryboard = dd.storyboard;
        setCinemaStatus(`Saved W${w.window_id} (9+3 firewall verified)`);
        renderCinemaView();
      });

      card.querySelector('[data-act="reroll"]')?.addEventListener('click', async (ev) => {
        const btn = ev.currentTarget;
        btn.disabled = true;
        setCinemaStatus(`Rerolling W${w.window_id}...`);
        try {
          const resp = await fetch(`/api/v1/cinema/projects/${encodeURIComponent(curProjectId)}/windows/${w.window_id}/reroll`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({}),
          });
          const dd = await resp.json();
          if (!dd.ok) {
            setCinemaStatus(`Reroll failed: ${dd.error}`, true);
          } else {
            curStoryboard = dd.storyboard;
            setCinemaStatus(`Rerolled W${w.window_id} in ${dd.reroll_total_s}s`);
            renderCinemaView();
            if (curStoryboard.final_mp4_url) playMediaUrl('cinemaPlayer', 'cinemaPlayerLabel', curStoryboard.final_mp4_url, `Master (Updated W${w.window_id})`);
          }
        } finally {
          btn.disabled = false;
        }
      });

      list.appendChild(card);
    });
  }

  function attachCinemaSse(pid) {
    if (cinemaSse) { cinemaSse.close(); cinemaSse = null; }
    cinemaSse = new EventSource(`/api/v1/cinema/projects/${encodeURIComponent(pid)}/events`);
    cinemaSse.addEventListener('cinema', async (ev) => {
      try {
        const d = JSON.parse(ev.data);
        if (d.type === 'window_start') {
          setCinemaStatus(`🎬 Rendering W${d.window_id} (${d.index + 1}/${d.total} · ${d.transition} · T=${d.latent_frames})...`);
        } else if (d.type === 'window_done') {
          setCinemaStatus(`✅ W${d.window_id} done (DiT ${d.timing?.dit_s || 0}s · VRAM ${d.vram_max_gb || 0}G)`);
          await loadProject(pid);
          if (curStoryboard) {
            const wObj = (curStoryboard.windows || []).find((x) => x.window_id === d.window_id);
            if (wObj && wObj.preview_mp4_url) playMediaUrl('cinemaPlayer', 'cinemaPlayerLabel', wObj.preview_mp4_url, `Preview W${d.window_id}`);
          }
        } else if (d.type === 'status' && d.stage === 'mastering') {
          setCinemaStatus('🎛️ Mastering audio + lossless MP4...');
        } else if (d.type === 'complete') {
          setCinemaStatus(`🎉 Film complete in ${d.wall_s || 0}s!`);
          cinemaSse?.close(); cinemaSse = null;
          await loadProject(pid);
          await loadProjectsList();
          if (curStoryboard && curStoryboard.final_mp4_url) {
            playMediaUrl('cinemaPlayer', 'cinemaPlayerLabel', curStoryboard.final_mp4_url, `Master · ${curStoryboard.spec.title}`);
          }
        } else if (d.type === 'error') {
          setCinemaStatus(`Error: ${d.error}`, true);
          cinemaSse?.close(); cinemaSse = null;
        }
      } catch (_) {}
    });
  }

  async function doPlan(autoRender = false) {
    const prompt = ($('cinemaPromptIn')?.value || '').trim();
    if (!prompt) {
      setCinemaStatus('Please enter a creative prompt first.', true);
      return;
    }
    const aspect = $('cinemaAspectSel')?.value || '768p_16x9';
    const dur = parseFloat($('cinemaDurIn')?.value || '30');
    const lang = $('cinemaLangSel')?.value || null;
    const skill = $('cinemaSkillSel')?.value || null;
    const bo2 = $('cinemaBo2Chk')?.checked ?? true;
    const vlm = $('cinemaVlmChk')?.checked ?? true;
    const tier = $('cinemaTierSel')?.value || '3+3';
    const backend = $('cinemaBackendSel')?.value || '1gpu';

    setCinemaStatus('🧠 MasterDirector v4.1 planning AssetBible + per-window 9+3 storyboard...');
    const resp = await fetch('/api/v1/cinema/plan', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        prompt,
        aspect_bucket: aspect,
        target_duration_s: dur,
        lang: lang || null,
        style_skill: skill || null,
        user_assets: uploadedUserAssets,
        enable_best_of_2: bo2,
        enable_vlm_guard: vlm,
        steps: tier === '4+4' ? 8 : (tier === '3+3' ? 6 : 4),
        quality_tier: tier,
        backend,
      }),
    });
    const d = await resp.json();
    if (!d.ok) {
      setCinemaStatus(`Planning failed: ${d.error}`, true);
      return;
    }
    curStoryboard = d.storyboard;
    curProjectId = curStoryboard.project_id;
    uploadedUserAssets = [];
    setCinemaStatus(`✨ Storyboard ready: ${curStoryboard.windows.length} windows (~${curStoryboard.total_estimated_duration_s}s).`);
    renderCinemaView();
    await loadProjectsList();
    if (autoRender) await doRender();
  }

  async function doRender() {
    if (!curProjectId) return;
    const backend = $('cinemaBackendSel')?.value || '1gpu';
    const tier = $('cinemaTierSel')?.value || '3+3';
    const vlm = $('cinemaVlmChk')?.checked ?? true;
    setCinemaStatus(`🚀 Starting render (backend=${backend}, tier=${tier})...`);
    const resp = await fetch(`/api/v1/cinema/projects/${encodeURIComponent(curProjectId)}/render`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ backend, tier, enable_vlm_guard: vlm, release_handles_on_finish: false }),
    });
    const d = await resp.json();
    if (!d.ok) {
      setCinemaStatus(`Render start failed: ${d.error}`, true);
      return;
    }
    attachCinemaSse(curProjectId);
  }

  async function uploadCinemaFile(kind, inputEl) {
    const f = inputEl.files && inputEl.files[0];
    if (!f) return;
    const fd = new FormData();
    fd.append('file', f);
    setCinemaStatus(`Uploading ${kind} ref: ${f.name}...`);
    const resp = await fetch(`/api/v1/cinema/upload?kind=${encodeURIComponent(kind)}`, { method: 'POST', body: fd });
    const d = await resp.json();
    if (!d.ok) {
      setCinemaStatus(`Upload failed: ${d.error}`, true);
      return;
    }
    uploadedUserAssets.push({ name: f.name.replace(/\.[^.]+$/, ''), kind, path: d.path, filename: d.filename });
    setCinemaStatus(`Added ${kind} ref: ${f.name} (${uploadedUserAssets.length} queued)`);
    renderAssetRegistry();
    inputEl.value = '';
  }

  // ---- SenseNova-Realita Single-GPU Output --------------------------------

  function setRealitaStatus(msg, isErr = false) {
    const el = $('realitaStatusBar');
    if (!el) return;
    el.textContent = msg;
    el.style.display = msg ? 'block' : 'none';
    el.className = isErr ? 'toast-bar err' : 'toast-bar';
  }

  function renderRealitaUploads() {
    const el = $('realitaUploadsMeta');
    if (!el) return;
    const parts = [];
    if (realitaRefImages.length) parts.push(`Images (${realitaRefImages.length}/6): ${realitaRefImages.map((x) => x.filename).join(', ')}`);
    if (realitaAudioPath) parts.push(`Audio: ${realitaAudioPath.split('/').pop()}`);
    el.textContent = parts.join(' · ');
  }

  async function uploadRealitaFile(kind, inputEl) {
    const f = inputEl.files && inputEl.files[0];
    if (!f) return;
    const fd = new FormData();
    fd.append('file', f);
    setRealitaStatus(`Uploading ${kind}: ${f.name}...`);
    const resp = await fetch(`/api/v1/realita/upload?kind=${encodeURIComponent(kind)}`, { method: 'POST', body: fd });
    const d = await resp.json();
    if (!d.ok) {
      setRealitaStatus(`Upload failed: ${d.error}`, true);
      return;
    }
    if (kind === 'image') {
      if (realitaRefImages.length >= 6) realitaRefImages.shift();
      realitaRefImages.push({ path: d.path, filename: d.filename });
    } else {
      realitaAudioPath = d.path;
    }
    renderRealitaUploads();
    setRealitaStatus(`Ready: ${d.filename}`);
    inputEl.value = '';
  }

  function showRealitaJob(job) {
    if (!job) return;
    const dl = $('realitaDownloadBtn');
    const m = job.metrics || {};
    const metricTxt = m.total_e2e_s
      ? `${job.width}×${job.height} · ${job.duration_s}s · E2E ${m.total_e2e_s}s (${m.e2e_fps || '-'} fps) · Peak ${m.peak_dit_vram_gib || '-'} GiB`
      : `${job.job_id} · ${job.status} · ${job.width}×${job.height} · ${job.duration_s}s`;
    if (job.mp4_url) {
      playMediaUrl('realitaPlayer', 'realitaMetricsLabel', job.mp4_url, metricTxt);
      if (dl) { dl.href = job.mp4_url; dl.style.display = 'inline-flex'; }
    } else {
      if ($('realitaMetricsLabel')) $('realitaMetricsLabel').textContent = metricTxt;
      if (dl) dl.style.display = 'none';
    }
  }

  async function loadRealitaJobs() {
    try {
      const r = await fetch('/api/v1/realita/jobs', { cache: 'no-store' });
      const d = await r.json();
      const sel = $('realitaJobSel');
      if (!sel) return;
      sel.innerHTML = `<option value="">-- ${ct('r_jobs')} (${(d.jobs || []).length}) --</option>`;
      (d.jobs || []).forEach((j) => {
        const opt = document.createElement('option');
        opt.value = j.job_id;
        opt.textContent = `${j.job_id} (${j.status} · ${j.duration_s}s · ${j.width}×${j.height})`;
        sel.appendChild(opt);
      });
    } catch (_) {}
  }

  async function doRealitaGenerate() {
    const prompt = ($('realitaPromptIn')?.value || '').trim();
    if (!prompt) {
      setRealitaStatus('Please enter a motion/dialogue prompt first.', true);
      return;
    }
    const mode = $('realitaModeSel')?.value || 'ref2va';
    const [wStr, hStr] = ($('realitaResSel')?.value || '768x1344').split('x');
    const dur = parseFloat($('realitaDurSel')?.value || '15');
    const seed = parseInt($('realitaSeedIn')?.value || '42', 10);
    const globalPrompt = ($('realitaGlobalIn')?.value || '').trim();

    const payload = {
      prompt,
      global_prompt: globalPrompt,
      duration_s: dur,
      width: parseInt(wStr, 10),
      height: parseInt(hStr, 10),
      mode,
      ref_images: realitaRefImages.map((x) => x.path),
      ref_audio: mode === 'refa2va' && realitaAudioPath ? realitaAudioPath : null,
      drive_audio: mode === 'refa2v' && realitaAudioPath ? realitaAudioPath : null,
      seed,
    };
    setRealitaStatus(`🚀 Launching SenseNova-Realita 1-GPU (${wStr}×${hStr}, ${dur}s, ${mode})...`);
    const resp = await fetch('/api/v1/realita/generate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const d = await resp.json();
    if (!d.ok) {
      setRealitaStatus(`Failed: ${d.error}`, true);
      return;
    }
    const jid = d.job.job_id;
    showRealitaJob(d.job);
    if (realitaSse) { realitaSse.close(); realitaSse = null; }
    realitaSse = new EventSource(`/api/v1/realita/jobs/${encodeURIComponent(jid)}/events`);
    realitaSse.addEventListener('realita', async (ev) => {
      try {
        const msg = JSON.parse(ev.data);
        if (msg.type === 'status') {
          setRealitaStatus(`⏳ Realita 1-GPU: ${msg.stage || msg.status}...`);
        } else if (msg.type === 'complete') {
          setRealitaStatus(`✅ Completed ${jid}!`);
          showRealitaJob(msg.job);
          realitaSse?.close(); realitaSse = null;
          await loadRealitaJobs();
        } else if (msg.type === 'error') {
          setRealitaStatus(`Error: ${msg.error}`, true);
          realitaSse?.close(); realitaSse = null;
        }
      } catch (_) {}
    });
  }

  function initCinemaUI() {
    $('engineH3Btn')?.addEventListener('click', () => selectEngine('h3'));
    $('engineRealitaBtn')?.addEventListener('click', () => selectEngine('realita'));
    $('modeSwitchLiveBtn')?.addEventListener('click', () => setAppMode('live'));
    $('modeSwitchCinemaBtn')?.addEventListener('click', () => setAppMode('cinema'));
    $('uiLangZhBtn')?.addEventListener('click', () => setTimeout(applyCinemaI18n, 20));
    $('uiLangEnBtn')?.addEventListener('click', () => setTimeout(applyCinemaI18n, 20));

    $('cinemaPlanBtn')?.addEventListener('click', () => doPlan(false));
    $('cinemaAutoBtn')?.addEventListener('click', () => doPlan(true));
    $('cinemaRenderBtn')?.addEventListener('click', () => doRender());
    $('cinemaProjectSel')?.addEventListener('change', (e) => loadProject(e.target.value));

    $('cUploadImgIn')?.addEventListener('change', (e) => uploadCinemaFile('image', e.target));
    $('cUploadVidIn')?.addEventListener('change', (e) => uploadCinemaFile('video', e.target));
    $('cUploadAudIn')?.addEventListener('change', (e) => uploadCinemaFile('audio', e.target));

    document.querySelectorAll('[data-cpreset]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const key = btn.getAttribute('data-cpreset');
        const p = PRESET_PROMPTS[key];
        if (!p) return;
        const lang = getLang();
        if ($('cinemaPromptIn')) $('cinemaPromptIn').value = p[lang] || p.en;
        if ($('cinemaAspectSel')) $('cinemaAspectSel').value = p.aspect;
        if ($('cinemaDurIn')) $('cinemaDurIn').value = String(p.duration);
        if ($('cinemaDurVal')) $('cinemaDurVal').textContent = `${p.duration}s`;
      });
    });

    $('cinemaDurIn')?.addEventListener('input', (e) => {
      if ($('cinemaDurVal')) $('cinemaDurVal').textContent = `${e.target.value}s`;
    });

    $('realitaUploadImgIn')?.addEventListener('change', (e) => uploadRealitaFile('image', e.target));
    $('realitaUploadAudIn')?.addEventListener('change', (e) => uploadRealitaFile('audio', e.target));
    $('realitaGenerateBtn')?.addEventListener('click', () => doRealitaGenerate());
    $('realitaJobSel')?.addEventListener('change', async (e) => {
      if (!e.target.value) return;
      const r = await fetch(`/api/v1/realita/jobs/${encodeURIComponent(e.target.value)}`);
      const d = await r.json();
      if (d.ok) showRealitaJob(d.job);
    });

    applyCinemaI18n();
    fetchEngineState();
    pollModelServerHealth();
    setInterval(pollModelServerHealth, 3500);
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', initCinemaUI);
  } else {
    initCinemaUI();
  }
})();
