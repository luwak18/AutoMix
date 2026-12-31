const CURVE_DEFS = [
  { key: "a_drums",  label: "A Drums",  color: "#38bdf8" },
  { key: "a_bass",   label: "A Bass",   color: "#818cf8" },
  { key: "a_other",  label: "A Other",  color: "#f59e0b" },
  { key: "a_vocals", label: "A Vocals", color: "#fb7185" },
  { key: "b_drums",  label: "B Drums",  color: "#2dd4bf" },
  { key: "b_bass",   label: "B Bass",   color: "#c084fc" },
  { key: "b_other",  label: "B Other",  color: "#facc15" },
  { key: "b_vocals", label: "B Vocals", color: "#f472b6" },
  { key: "a_hpf",    label: "A HPF",    color: "#94a3b8" },
  { key: "a_echo",   label: "A Echo",   color: "#4ade80" },
];

const STEM_META = [
  { nm: "drums",  label: "DRUMS",  color: "#38bdf8", keyA: "1", keyB: "7" },
  { nm: "bass",   label: "BASS",   color: "#a78bfa", keyA: "2", keyB: "8" },
  { nm: "other",  label: "MELODY", color: "#f59e0b", keyA: "3", keyB: "9" },
  { nm: "vocals", label: "VOCALS", color: "#fb7185", keyA: "4", keyB: "0" },
];

const CAMELOT_COLORS = {
  1: "#67e8f9", 2: "#5eead4", 3: "#6ee7b7", 4: "#86efac",
  5: "#bef264", 6: "#fde047", 7: "#fdba74", 8: "#fca5a5",
  9: "#f9a8d4", 10: "#d8b4fe", 11: "#a5b4fc", 12: "#93c5fd",
};

const STUDIO_STEM_KEYS = ["a_drums", "a_bass", "a_other", "a_vocals", "b_drums", "b_bass", "b_other", "b_vocals"];

const defaultChannel = () => ({
  hi: 0, mid: 0, low: 0, filter: 0, echo: 0, fader: 1.0,
  stems: { drums: 1.0, bass: 1.0, other: 1.0, vocals: 1.0 },
  muted: { drums: false, bass: false, other: false, vocals: false },
  solo: { drums: false, bass: false, other: false, vocals: false },
});

const state = {
  tracks: [],
  selectedPaths: [],
  renders: [],
  activeRenderIndex: -1,
  activeWaveform: null,
  selectedStyle: "stem_progressive",
  pollTimer: null,
  // Studio / Serato Console
  presets: {},
  studioCurves: {},
  activeCurveKey: "a_vocals",
  overviewA: null,
  overviewB: null,
  studioOutBar: 120,
  studioInBar: 1,
  overlapBars: 32,
  leadBars: 4,
  beatOffsetB: 0,
  draggingPt: -1,
  studioHistory: [],
  studioRedo: [],
  // Live manual mixer controls
  mode: "manual", // manual | auto
  crossfader: 0.5,
  echoDiv: 0.75,
  ch: { a: defaultChannel(), b: defaultChannel() },
  recording: false,
  recSamples: [],
  lastRecTime: 0,
  // Real-time 8-Stem Web Audio Mixer
  studioAudio: {
    ctx: null, deckKey: null, deckMeta: null, buffers: null,
    sources: [], nodes: null, playing: false, startCtxTime: 0,
    offsetSec: 0, durationSec: 0, loading: false,
  },
  // Live Gapless Playlist Player
  live: {
    sessionId: null, session: null, pollTimer: null, audioCtx: null,
    currentSource: null, nextSource: null, phase: "idle", trackIdx: 0,
    segStartCtxTime: 0, segOffsetSec: 0, segEndSec: 0,
    bridgeScheduledForIdx: -1, nextTrackScheduledForIdx: -1, buffers: {},
  },
};

const el = (id) => document.getElementById(id);
const audioEl = el("audioEl");
const wfCanvas = el("waveformCanvas");
const wfCtx = wfCanvas.getContext("2d");
const stemsCanvas = el("stemsCanvas");
const stemsCtx = stemsCanvas.getContext("2d");
const curveCanvas = el("curveCanvas");
const curveCtx = curveCanvas.getContext("2d");
const ovACanvas = el("overviewA"), ovACtx = ovACanvas.getContext("2d");
const ovBCanvas = el("overviewB"), ovBCtx = ovBCanvas.getContext("2d");
const stackedCanvas = el("stackedWfCanvas"), stackedCtx = stackedCanvas.getContext("2d");

function fmtTime(sec) {
  if (!Number.isFinite(sec) || sec < 0) return "00:00.00";
  const m = Math.floor(sec / 60), s = sec - m * 60;
  return `${String(m).padStart(2, "0")}:${s.toFixed(2).padStart(5, "0")}`;
}
function fmtShort(sec) {
  if (!Number.isFinite(sec) || sec < 0) return "00:00";
  return `${String(Math.floor(sec / 60)).padStart(2, "0")}:${String(Math.floor(sec % 60)).padStart(2, "0")}`;
}
function camelotColor(cam) { return CAMELOT_COLORS[parseInt(cam, 10)] || "#cbd5e1"; }
async function api(url, opts = {}) {
  const res = await fetch(url, opts);
  if (!res.ok) {
    let msg = res.statusText;
    try { const j = await res.json(); msg = j.detail || msg; } catch {}
    throw new Error(msg);
  }
  return res.json();
}
function getActiveTabId() {
  const active = document.querySelector(".tab-pane.active");
  return active ? active.id : "tab-console";
}
function switchTab(tabId) {
  if (tabId !== "tab-console" && state.studioAudio.playing) stopStudioPlayback();
  document.querySelectorAll(".tab-btn").forEach(b => b.classList.toggle("active", b.dataset.tab === tabId));
  document.querySelectorAll(".tab-pane").forEach(p => p.classList.toggle("active", p.id === tabId));
  if (tabId === "tab-console") { drawOverviews(); drawStackedWaveforms(); drawCurveEditor(); }
  if (tabId === "tab-lab") { drawWaveform(); drawStems(state.activeWaveform && state.activeWaveform.report); }
}
document.querySelectorAll(".tab-btn").forEach(b => { b.onclick = () => switchTab(b.dataset.tab); });

// ---------- Stem Pads Builder ----------
function buildStemPads(chKey) {
  const box = el(chKey === "a" ? "stemPadsA" : "stemPadsB");
  box.innerHTML = "";
  const ch = state.ch[chKey];
  STEM_META.forEach(sm => {
    const pad = document.createElement("div");
    const isMuted = ch.muted[sm.nm];
    const isSolo = ch.solo[sm.nm];
    pad.className = `stem-pad${isMuted ? " muted" : ""}`;
    pad.innerHTML = `
      <div class="stem-pad-top">
        <button class="pad-toggle${isMuted ? " off" : ""}" style="background:${sm.color}">${sm.label} [${chKey === "a" ? sm.keyA : sm.keyB}]</button>
        <button class="solo-btn${isSolo ? " active" : ""}" title="Solo 单听">S</button>
      </div>
      <div class="stem-slider-row">
        <span>LVL</span>
        <input type="range" min="0" max="1" step="0.01" value="${ch.stems[sm.nm]}" />
        <span>${Math.round(ch.stems[sm.nm] * 100)}%</span>
      </div>
    `;
    pad.querySelector(".pad-toggle").onclick = () => {
      ch.muted[sm.nm] = !ch.muted[sm.nm];
      buildStemPads(chKey);
      applyLiveMixerNow();
    };
    pad.querySelector(".solo-btn").onclick = () => {
      ch.solo[sm.nm] = !ch.solo[sm.nm];
      buildStemPads(chKey);
      applyLiveMixerNow();
    };
    const sl = pad.querySelector("input[type=range]");
    const valSpan = pad.querySelectorAll(".stem-slider-row span")[1];
    sl.oninput = () => {
      ch.stems[sm.nm] = parseFloat(sl.value);
      valSpan.textContent = `${Math.round(ch.stems[sm.nm] * 100)}%`;
      applyLiveMixerNow();
    };
    box.appendChild(pad);
  });
}

// ---------- Rotary Knobs (vertical drag + scroll + double-click reset) ----------
function updateKnobVisual(rowEl) {
  const [chKey, param] = rowEl.dataset.knob.split(":");
  const min = parseFloat(rowEl.dataset.min), max = parseFloat(rowEl.dataset.max);
  const val = state.ch[chKey][param];
  const norm = (val - min) / (max - min);
  const deg = -135 + norm * 270;
  rowEl.querySelector(".knob-dot").style.transform = `rotate(${deg}deg)`;
  const valSpan = rowEl.querySelector(".knob-val");
  if (param === "filter") {
    if (Math.abs(val) < 0.03) valSpan.textContent = "BYP";
    else if (val < 0) valSpan.textContent = `LP${Math.round(Math.abs(val) * 100)}`;
    else valSpan.textContent = `HP${Math.round(val * 100)}`;
  } else if (param === "echo") {
    valSpan.textContent = `${Math.round(val * 100)}%`;
  } else {
    valSpan.textContent = `${val > 0 ? "+" : ""}${val.toFixed(0)}`;
  }
}

document.querySelectorAll(".knob-row").forEach(rowEl => {
  const [chKey, param] = rowEl.dataset.knob.split(":");
  const min = parseFloat(rowEl.dataset.min), max = parseFloat(rowEl.dataset.max);
  const def = parseFloat(rowEl.dataset.default);
  updateKnobVisual(rowEl);

  let startY = 0, startVal = 0, dragging = false;
  rowEl.onpointerdown = (e) => {
    dragging = true; startY = e.clientY; startVal = state.ch[chKey][param];
    rowEl.setPointerCapture(e.pointerId);
  };
  rowEl.onpointermove = (e) => {
    if (!dragging) return;
    const delta = (startY - e.clientY) / 110;
    let nv = startVal + delta * (max - min);
    nv = Math.max(min, Math.min(max, nv));
    // Soft detent at center for EQ / Filter
    if (param === "filter" && Math.abs(nv) < 0.04) nv = 0;
    if ((param === "hi" || param === "mid" || param === "low") && Math.abs(nv) < 0.6) nv = 0;
    state.ch[chKey][param] = nv;
    updateKnobVisual(rowEl);
    applyLiveMixerNow();
  };
  rowEl.onpointerup = () => { dragging = false; };
  rowEl.ondblclick = () => {
    state.ch[chKey][param] = def;
    updateKnobVisual(rowEl);
    applyLiveMixerNow();
  };
  rowEl.onwheel = (e) => {
    e.preventDefault();
    const step = (max - min) * 0.04 * (e.deltaY < 0 ? 1 : -1);
    state.ch[chKey][param] = Math.max(min, Math.min(max, state.ch[chKey][param] + step));
    updateKnobVisual(rowEl);
    applyLiveMixerNow();
  };
});

el("faderA").oninput = (e) => { state.ch.a.fader = parseFloat(e.target.value); el("faderValA").textContent = `${Math.round(state.ch.a.fader * 100)}%`; applyLiveMixerNow(); };
el("faderB").oninput = (e) => { state.ch.b.fader = parseFloat(e.target.value); el("faderValB").textContent = `${Math.round(state.ch.b.fader * 100)}%`; applyLiveMixerNow(); };
el("crossfader").oninput = (e) => { state.crossfader = parseFloat(e.target.value); applyLiveMixerNow(); };
el("crossfader").ondblclick = () => { state.crossfader = 0.5; el("crossfader").value = 0.5; applyLiveMixerNow(); };
el("echoDivSelect").onchange = (e) => {
  state.echoDiv = parseFloat(e.target.value);
  const S = state.studioAudio;
  if (S.nodes && S.ctx && S.deckMeta) {
    const dt = Math.min(1.5, Math.max(0.12, state.echoDiv * (60.0 / (S.deckMeta.bpm_a || 124.0))));
    S.nodes.echoDelayA.delayTime.setTargetAtTime(dt, S.ctx.currentTime, 0.02);
    S.nodes.echoDelayB.delayTime.setTargetAtTime(dt, S.ctx.currentTime, 0.02);
  }
};
el("resetMixerBtn").onclick = () => {
  state.ch.a = defaultChannel(); state.ch.b = defaultChannel();
  state.crossfader = 0.5; el("crossfader").value = 0.5;
  el("faderA").value = 1; el("faderB").value = 1;
  el("faderValA").textContent = "100%"; el("faderValB").textContent = "100%";
  document.querySelectorAll(".knob-row").forEach(updateKnobVisual);
  buildStemPads("a"); buildStemPads("b");
  applyLiveMixerNow();
};

// Mode switch
document.querySelectorAll(".mode-btn").forEach(btn => {
  btn.onclick = () => {
    state.mode = btn.dataset.mode;
    document.querySelectorAll(".mode-btn").forEach(b => b.classList.toggle("active", b.dataset.mode === state.mode));
    applyLiveMixerNow();
    el("trainResult").textContent = state.mode === "manual"
      ? "🎛 已切换至手动操控模式：所有旋钮、推子、Crossfader 与 Stems 垫片实时生效。"
      : "📈 已切换至自动曲线回放模式：音频跟随下方 9 点曲线自动混音。";
  };
});

// ---------- Track Overviews & Visual Timing Control ----------
async function loadTrackOverviews() {
  const pa = el("studioTrackA").value, pb = el("studioTrackB").value;
  if (!pa || !pb) return;
  try {
    const [ovA, ovB] = await Promise.all([
      api(`/api/track_overview?path=${encodeURIComponent(pa)}`),
      api(`/api/track_overview?path=${encodeURIComponent(pb)}`),
    ]);
    state.overviewA = ovA; state.overviewB = ovB;
    el("ovInfoA").textContent = `${ovA.bpm.toFixed(1)} BPM · ${ovA.camelot}`;
    el("ovInfoB").textContent = `${ovB.bpm.toFixed(1)} BPM · ${ovB.camelot}`;
    el("deckTitleA").textContent = ovA.title; el("deckBpmA").textContent = `${ovA.bpm.toFixed(1)} BPM`;
    el("deckCamA").textContent = ovA.camelot; el("deckCamA").style.background = camelotColor(ovA.camelot);
    el("deckTitleB").textContent = ovB.title; el("deckBpmB").textContent = `${ovB.bpm.toFixed(1)} BPM`;
    el("deckCamB").textContent = ovB.camelot; el("deckCamB").style.background = camelotColor(ovB.camelot);
    syncDefaultCueBars();
    drawOverviews();
  } catch (e) {
    console.warn("overview error", e);
  }
}

function updateTimingReadouts() {
  el("studioOutBarVal").textContent = `Bar ${state.studioOutBar}`;
  el("studioInBarVal").textContent = `Bar ${state.studioInBar}`;
  const ta = state.overviewA, tb = state.overviewB;
  if (ta && ta.downbeat_times && ta.downbeat_times[state.studioOutBar] !== undefined) {
    el("studioOutTimeVal").textContent = fmtShort(ta.downbeat_times[state.studioOutBar]);
    const dur = state.overlapBars * (4 * 60 / ta.bpm);
    el("overlapDurReadout").textContent = `${state.overlapBars} Bars · ${dur.toFixed(1)}s`;
  }
  if (tb && tb.downbeat_times && tb.downbeat_times[state.studioInBar] !== undefined) {
    el("studioInTimeVal").textContent = fmtShort(tb.downbeat_times[state.studioInBar]);
  }
  el("customBarsInput").value = state.overlapBars;
  el("beatSlipReadout").textContent = `${state.beatOffsetB > 0 ? "+" : ""}${state.beatOffsetB} 拍`;
  document.querySelectorAll("#overlapPills .pill-btn").forEach(b => b.classList.toggle("active", parseInt(b.dataset.bars, 10) === state.overlapBars));
  drawOverviews();
}

function syncDefaultCueBars() {
  if (state.overviewA) {
    const endA = state.overviewA.active_end_bar || state.overviewA.num_bars;
    state.studioOutBar = Math.max(0, endA - state.overlapBars);
  }
  if (state.overviewB) {
    state.studioInBar = state.overlapBars >= 24 ? state.overviewB.mix_in_bar : (state.overviewB.groove_in_bar || state.overviewB.mix_in_bar);
  }
  updateTimingReadouts();
}

function drawOverview(canvas, ctx, ov, startBar, color, label) {
  const w = canvas.width, h = canvas.height;
  ctx.clearRect(0, 0, w, h); ctx.fillStyle = "#07090e"; ctx.fillRect(0, 0, w, h);
  if (!ov || !ov.peaks || !ov.num_bars) return;
  const nBars = ov.num_bars;

  // Highlight selected overlap region
  const x0 = (startBar / nBars) * w;
  const x1 = (Math.min(nBars, startBar + state.overlapBars) / nBars) * w;
  ctx.fillStyle = label === "OUT" ? "rgba(34,211,238,0.22)" : "rgba(168,85,247,0.25)";
  ctx.fillRect(x0, 0, Math.max(2, x1 - x0), h);

  // Waveform peaks
  const peaks = ov.peaks, bw = w / peaks.length, midY = h / 2;
  for (let i = 0; i < peaks.length; i++) {
    const x = i * bw, amp = peaks[i] * (h * 0.44);
    ctx.fillStyle = (x >= x0 && x <= x1) ? color : "#334155";
    ctx.fillRect(x, midY - amp, Math.max(1, bw - 0.5), amp * 2);
  }

  // Intro / Outro markers
  const mark = (bar, txt, col) => {
    if (!bar || bar <= 0 || bar >= nBars) return;
    const xm = (bar / nBars) * w;
    ctx.strokeStyle = col; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(xm, 0); ctx.lineTo(xm, h); ctx.stroke();
    ctx.fillStyle = col; ctx.font = "bold 9px sans-serif"; ctx.fillText(txt, xm + 2, h - 4);
  };
  mark(ov.intro_end_bar, "DROP", "#fbbf24");
  mark(ov.outro_start_bar, "OUTRO", "#fb7185");

  // Main Cue line
  ctx.strokeStyle = "#fff"; ctx.lineWidth = 2;
  ctx.beginPath(); ctx.moveTo(x0, 0); ctx.lineTo(x0, h); ctx.stroke();
  ctx.fillStyle = "#fff"; ctx.font = "bold 9.5px sans-serif";
  ctx.fillText(`${label} B${startBar}`, Math.min(w - 50, x0 + 3), 11);
}

function drawOverviews() {
  drawOverview(ovACanvas, ovACtx, state.overviewA, state.studioOutBar, "#22d3ee", "OUT");
  drawOverview(ovBCanvas, ovBCtx, state.overviewB, state.studioInBar, "#a855f7", "IN");
}

function bindOverviewDrag(canvas, which) {
  let dragging = false;
  const pick = (e) => {
    const ov = which === "a" ? state.overviewA : state.overviewB;
    if (!ov) return;
    const rect = canvas.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const bar = Math.max(0, Math.min(ov.num_bars - 2, Math.round(frac * ov.num_bars)));
    if (which === "a") state.studioOutBar = bar;
    else state.studioInBar = bar;
    updateTimingReadouts();
    markDeckDirty();
  };
  canvas.onpointerdown = (e) => { pushStudioUndoSnapshot(); dragging = true; canvas.setPointerCapture(e.pointerId); pick(e); };
  canvas.onpointermove = (e) => { if (dragging) pick(e); };
  canvas.onpointerup = () => { dragging = false; };
}
bindOverviewDrag(ovACanvas, "a");
bindOverviewDrag(ovBCanvas, "b");

el("studioTrackA").onchange = () => { markDeckDirty(); loadTrackOverviews(); };
el("studioTrackB").onchange = () => { markDeckDirty(); loadTrackOverviews(); };
el("leadBarsSelect").onchange = (e) => { state.leadBars = parseInt(e.target.value, 10); markDeckDirty(); };

document.querySelectorAll("#overlapPills .pill-btn").forEach(btn => {
  btn.onclick = () => {
    pushStudioUndoSnapshot();
    state.overlapBars = parseInt(btn.dataset.bars, 10);
    updateTimingReadouts();
    markDeckDirty();
  };
});
el("customBarsInput").onchange = (e) => {
  pushStudioUndoSnapshot();
  state.overlapBars = Math.max(2, Math.min(64, parseInt(e.target.value || "32", 10)));
  updateTimingReadouts();
  markDeckDirty();
};
document.querySelectorAll("[data-nudge]").forEach(btn => {
  btn.onclick = () => {
    pushStudioUndoSnapshot();
    const [which, dStr] = btn.dataset.nudge.split(":");
    const delta = parseInt(dStr, 10);
    if (which === "a") {
      const maxB = state.overviewA ? state.overviewA.num_bars - 2 : 200;
      state.studioOutBar = Math.max(0, Math.min(maxB, state.studioOutBar + delta));
    } else {
      const maxB = state.overviewB ? state.overviewB.num_bars - 2 : 200;
      state.studioInBar = Math.max(0, Math.min(maxB, state.studioInBar + delta));
    }
    updateTimingReadouts();
    markDeckDirty();
  };
});
document.querySelectorAll("[data-slip]").forEach(btn => {
  btn.onclick = () => {
    const val = parseFloat(btn.dataset.slip);
    state.beatOffsetB = val === 0 ? 0 : Math.max(-4, Math.min(4, state.beatOffsetB + val));
    updateTimingReadouts();
    markDeckDirty();
  };
});

function markDeckDirty() {
  if (state.studioAudio.playing) stopStudioPlayback();
  state.studioAudio.deckKey = null;
  state.studioAudio.buffers = null;
  el("studioMidBtn").disabled = true;
  const pill = el("studioDeckStatus");
  pill.textContent = "接歌时间已修改 · 点「应用时间」或「PLAY」同步双碟";
  pill.className = "studio-deck-status";
}

el("applyTimingBtn").onclick = () => ensureStudioDeckLoaded(true);

// ---------- Stacked Parallel Waveform (Serato Style) ----------
function drawStackedWaveforms() {
  const w = stackedCanvas.width, h = stackedCanvas.height;
  stackedCtx.clearRect(0, 0, w, h); stackedCtx.fillStyle = "#07090e"; stackedCtx.fillRect(0, 0, w, h);
  const S = state.studioAudio;
  const meta = S.deckMeta;
  if (!meta || !meta.peaks_a || !meta.peaks_b) {
    stackedCtx.fillStyle = "#64748b"; stackedCtx.font = "13px sans-serif";
    stackedCtx.fillText("点「应用时间并同步加载双碟」或「PLAY」载入 Serato 双层对齐波形", 20, h / 2 + 4);
    return;
  }
  const dur = meta.duration_sec;
  const ox0 = (meta.overlap_start_sec / dur) * w;
  const ox1 = (meta.overlap_end_sec / dur) * w;

  // Shade overlap zone
  stackedCtx.fillStyle = "rgba(245,158,11,0.08)";
  stackedCtx.fillRect(ox0, 0, ox1 - ox0, h);

  // Bar gridlines inside overlap
  const barSec = meta.bar_sec_a || (4 * 60 / meta.bpm_a);
  stackedCtx.strokeStyle = "rgba(255,255,255,0.09)";
  stackedCtx.lineWidth = 1;
  for (let b = 0; b <= meta.overlap_bars; b += 4) {
    const xb = ((meta.overlap_start_sec + b * barSec) / dur) * w;
    stackedCtx.beginPath(); stackedCtx.moveTo(xb, 0); stackedCtx.lineTo(xb, h); stackedCtx.stroke();
    stackedCtx.fillStyle = "rgba(255,255,255,0.35)"; stackedCtx.font = "9px sans-serif";
    stackedCtx.fillText(`+${b}`, xb + 2, 10);
  }

  const drawRow = (peaks, centerY, col) => {
    const bw = w / peaks.length;
    for (let i = 0; i < peaks.length; i++) {
      const amp = peaks[i] * (h * 0.21);
      stackedCtx.fillStyle = col;
      stackedCtx.fillRect(i * bw, centerY - amp, Math.max(1, bw - 0.5), amp * 2);
    }
  };
  drawRow(meta.peaks_a, h * 0.27, "#22d3ee");
  stackedCtx.strokeStyle = "#1e293b"; stackedCtx.beginPath(); stackedCtx.moveTo(0, h / 2); stackedCtx.lineTo(w, h / 2); stackedCtx.stroke();
  drawRow(meta.peaks_b, h * 0.74, "#a855f7");

  // Markers
  stackedCtx.strokeStyle = "#22d3ee"; stackedCtx.lineWidth = 1.5;
  stackedCtx.beginPath(); stackedCtx.moveTo(ox0, 0); stackedCtx.lineTo(ox0, h); stackedCtx.stroke();
  stackedCtx.strokeStyle = "#fbbf24"; stackedCtx.setLineDash([4, 3]);
  const xm = (ox0 + ox1) / 2;
  stackedCtx.beginPath(); stackedCtx.moveTo(xm, 0); stackedCtx.lineTo(xm, h); stackedCtx.stroke();
  stackedCtx.setLineDash([]);
  stackedCtx.fillStyle = "#fde68a"; stackedCtx.font = "bold 9.5px sans-serif";
  stackedCtx.fillText("MID / SWAP", xm + 3, h - 5);

  // Playhead
  const cur = getStudioCurrentSec();
  const px = (Math.max(0, Math.min(dur, cur)) / dur) * w;
  stackedCtx.strokeStyle = "#ffffff"; stackedCtx.lineWidth = 2;
  stackedCtx.beginPath(); stackedCtx.moveTo(px, 0); stackedCtx.lineTo(px, h); stackedCtx.stroke();
}

stackedCanvas.onclick = (e) => {
  const S = state.studioAudio;
  if (!S.durationSec) return;
  const rect = stackedCanvas.getBoundingClientRect();
  const target = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width)) * S.durationSec;
  if (S.playing) startStudioPlayback(target);
  else { S.offsetSec = target; el("studioCurTime").textContent = fmtTime(target); drawStackedWaveforms(); drawCurveEditor(); }
};

// ---------- Real-Time 8-Stem Web Audio DJ Mixer ----------
function getStudioDeckKey() {
  return `${el("studioTrackA").value}|${el("studioTrackB").value}|${state.studioOutBar}|${state.studioInBar}|${state.overlapBars}|${state.leadBars}|${state.beatOffsetB}`;
}
function getStudioCurrentSec() {
  const S = state.studioAudio;
  if (!S.playing || !S.ctx) return S.offsetSec;
  return Math.max(0, S.offsetSec + (S.ctx.currentTime - S.startCtxTime));
}
function evalRaisedCosineCurve(points, u) {
  if (!points || !points.length) return 1.0;
  if (points.length === 1) return points[0];
  const clamped = Math.max(0, Math.min(1, u));
  const scaled = clamped * (points.length - 1);
  const i0 = Math.min(points.length - 2, Math.floor(scaled));
  return points[i0] + (points[i0 + 1] - points[i0]) * (0.5 * (1 - Math.cos(Math.PI * (scaled - i0))));
}
function effectiveStemGain(chKey, stemName) {
  const ch = state.ch[chKey];
  const anySolo = Object.values(ch.solo).some(Boolean);
  if (anySolo && !ch.solo[stemName]) return 0.0;
  if (ch.muted[stemName]) return 0.0;
  return ch.stems[stemName];
}
function crossfaderGains() {
  // Constant-power curve: full at 0.5 for smooth layering
  const x = state.crossfader;
  return {
    a: Math.min(1.0, Math.cos(x * Math.PI * 0.5) * 1.4142),
    b: Math.min(1.0, Math.sin(x * Math.PI * 0.5) * 1.4142),
  };
}

function applyLiveMixerNow() {
  const S = state.studioAudio;
  if (!S.playing || !S.nodes || !S.ctx || !S.deckMeta) return;
  const now = S.ctx.currentTime, tc = 0.014, N = S.nodes;

  if (state.mode === "auto") {
    const cur = getStudioCurrentSec();
    const m = S.deckMeta;
    let u = 0;
    if (cur < m.overlap_start_sec) u = 0;
    else if (cur > m.overlap_end_sec) u = 1;
    else u = (cur - m.overlap_start_sec) / Math.max(0.01, m.overlap_end_sec - m.overlap_start_sec);

    const aDr = cur > m.overlap_end_sec ? 0 : evalRaisedCosineCurve(state.studioCurves.a_drums, u);
    const aBa = cur > m.overlap_end_sec ? 0 : evalRaisedCosineCurve(state.studioCurves.a_bass, u);
    const aOt = cur > m.overlap_end_sec ? 0 : evalRaisedCosineCurve(state.studioCurves.a_other, u);
    const aVo = cur > m.overlap_end_sec ? 0 : evalRaisedCosineCurve(state.studioCurves.a_vocals, u);
    const bDr = cur < m.overlap_start_sec ? 0 : evalRaisedCosineCurve(state.studioCurves.b_drums, u);
    const bBa = cur < m.overlap_start_sec ? 0 : evalRaisedCosineCurve(state.studioCurves.b_bass, u);
    const bOt = cur < m.overlap_start_sec ? 0 : evalRaisedCosineCurve(state.studioCurves.b_other, u);
    const bVo = cur < m.overlap_start_sec ? 0 : evalRaisedCosineCurve(state.studioCurves.b_vocals, u);
    const aHpf = evalRaisedCosineCurve(state.studioCurves.a_hpf, u);
    const aEcho = evalRaisedCosineCurve(state.studioCurves.a_echo, u);

    N.gains.a_drums.gain.setTargetAtTime(aDr, now, tc);
    N.gains.a_bass.gain.setTargetAtTime(aBa, now, tc);
    N.gains.a_other.gain.setTargetAtTime(aOt, now, tc);
    N.gains.a_vocals.gain.setTargetAtTime(aVo, now, tc);
    N.gains.b_drums.gain.setTargetAtTime(bDr, now, tc);
    N.gains.b_bass.gain.setTargetAtTime(bBa, now, tc);
    N.gains.b_other.gain.setTargetAtTime(bOt, now, tc);
    N.gains.b_vocals.gain.setTargetAtTime(bVo, now, tc);

    N.chFaderA.gain.setTargetAtTime(1.0, now, tc);
    N.chFaderB.gain.setTargetAtTime(1.0, now, tc);
    N.eqA.low.gain.setTargetAtTime(0, now, tc); N.eqA.mid.gain.setTargetAtTime(0, now, tc); N.eqA.hi.gain.setTargetAtTime(0, now, tc);
    N.eqB.low.gain.setTargetAtTime(0, now, tc); N.eqB.mid.gain.setTargetAtTime(0, now, tc); N.eqB.hi.gain.setTargetAtTime(0, now, tc);
    N.filterA.type = "highpass";
    N.filterA.frequency.setTargetAtTime(20 * Math.pow(2400 / 20, aHpf), now, tc);
    N.filterB.type = "highpass"; N.filterB.frequency.setTargetAtTime(20, now, tc);
    N.echoSendA.gain.setTargetAtTime(aEcho * 0.65, now, tc);
    N.echoSendB.gain.setTargetAtTime(0, now, tc);
    return;
  }

  // MANUAL DJ CONSOLE MODE
  const xf = crossfaderGains();
  for (const nm of ["drums", "bass", "other", "vocals"]) {
    N.gains[`a_${nm}`].gain.setTargetAtTime(effectiveStemGain("a", nm), now, tc);
    N.gains[`b_${nm}`].gain.setTargetAtTime(effectiveStemGain("b", nm), now, tc);
  }
  N.chFaderA.gain.setTargetAtTime(state.ch.a.fader * xf.a, now, tc);
  N.chFaderB.gain.setTargetAtTime(state.ch.b.fader * xf.b, now, tc);

  for (const [k, eq] of [["a", N.eqA], ["b", N.eqB]]) {
    const ch = state.ch[k];
    eq.low.gain.setTargetAtTime(ch.low, now, tc);
    eq.mid.gain.setTargetAtTime(ch.mid, now, tc);
    eq.hi.gain.setTargetAtTime(ch.hi, now, tc);
  }

  for (const [k, flt] of [["a", N.filterA], ["b", N.filterB]]) {
    const f = state.ch[k].filter;
    if (Math.abs(f) < 0.03) {
      flt.type = "allpass";
    } else if (f < 0) {
      flt.type = "lowpass";
      flt.Q.value = 1.2;
      const hz = 18000 * Math.pow(160 / 18000, Math.abs(f));
      flt.frequency.setTargetAtTime(hz, now, tc);
    } else {
      flt.type = "highpass";
      flt.Q.value = 1.1;
      const hz = 25 * Math.pow(3600 / 25, f);
      flt.frequency.setTargetAtTime(hz, now, tc);
    }
  }
  N.echoSendA.gain.setTargetAtTime(state.ch.a.echo * 0.72, now, tc);
  N.echoSendB.gain.setTargetAtTime(state.ch.b.echo * 0.72, now, tc);
}

function buildStudioAudioGraph() {
  const S = state.studioAudio, ctx = S.ctx;
  const limiter = ctx.createDynamicsCompressor();
  limiter.threshold.value = -1.5; limiter.ratio.value = 8.0; limiter.attack.value = 0.003; limiter.release.value = 0.1;
  limiter.connect(ctx.destination);

  const bpmA = (S.deckMeta && S.deckMeta.bpm_a) || 124.0;
  const delaySec = Math.min(1.5, Math.max(0.12, state.echoDiv * (60.0 / bpmA)));

  const makeChannelBus = (prefix) => {
    const stemMix = ctx.createGain();
    const eqLow = ctx.createBiquadFilter(); eqLow.type = "lowshelf"; eqLow.frequency.value = 250;
    const eqMid = ctx.createBiquadFilter(); eqMid.type = "peaking"; eqMid.frequency.value = 1000; eqMid.Q.value = 0.9;
    const eqHi = ctx.createBiquadFilter(); eqHi.type = "highshelf"; eqHi.frequency.value = 2500;
    const filter = ctx.createBiquadFilter(); filter.type = "allpass";
    const fader = ctx.createGain();
    const analyser = ctx.createAnalyser(); analyser.fftSize = 256;

    const echoSend = ctx.createGain(); echoSend.gain.value = 0;
    const echoDelay = ctx.createDelay(2.0); echoDelay.delayTime.value = delaySec;
    const echoLp = ctx.createBiquadFilter(); echoLp.type = "lowpass"; echoLp.frequency.value = 4200;
    const echoFb = ctx.createGain(); echoFb.gain.value = 0.45;
    echoSend.connect(echoDelay); echoDelay.connect(echoLp); echoLp.connect(echoFb); echoFb.connect(echoDelay);
    echoLp.connect(limiter);

    stemMix.connect(eqLow); eqLow.connect(eqMid); eqMid.connect(eqHi); eqHi.connect(filter);
    filter.connect(fader); fader.connect(analyser); analyser.connect(limiter);
    fader.connect(echoSend);
    return { stemMix, eq: { low: eqLow, mid: eqMid, hi: eqHi }, filter, fader, analyser, echoSend, echoDelay };
  };

  const busA = makeChannelBus("a");
  const busB = makeChannelBus("b");
  const gains = {};
  for (const k of STUDIO_STEM_KEYS) {
    const g = ctx.createGain();
    gains[k] = g;
    g.connect(k.startsWith("a_") ? busA.stemMix : busB.stemMix);
  }
  return {
    gains,
    eqA: busA.eq, eqB: busB.eq, filterA: busA.filter, filterB: busB.filter,
    chFaderA: busA.fader, chFaderB: busB.fader,
    vuA: busA.analyser, vuB: busB.analyser,
    echoSendA: busA.echoSend, echoSendB: busB.echoSend,
    echoDelayA: busA.echoDelay, echoDelayB: busB.echoDelay,
  };
}

async function ensureStudioDeckLoaded(forceFeedback = false) {
  const S = state.studioAudio;
  const key = getStudioDeckKey();
  if (!forceFeedback && S.deckKey === key && S.buffers && S.deckMeta) return true;
  if (S.loading) return false;
  const pa = el("studioTrackA").value, pb = el("studioTrackB").value;
  if (!pa || !pb) return false;

  S.loading = true;
  const pill = el("studioDeckStatus");
  pill.textContent = "⏳ 正在准备 8 轨对齐双碟 (RTX 5060 Demucs 缓存)...";
  pill.className = "studio-deck-status";
  el("studioPlayBtn").disabled = true; el("applyTimingBtn").disabled = true;
  try {
    S.ctx = S.ctx || new (window.AudioContext || window.webkitAudioContext)();
    await S.ctx.resume();
    const meta = await api("/api/studio/prepare_stems", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        track_a_path: pa, track_b_path: pb,
        mix_out_bar_a: state.studioOutBar, mix_in_bar_b: state.studioInBar,
        overlap_bars: state.overlapBars, lead_bars: state.leadBars, beat_offset_b: state.beatOffsetB,
      }),
    });
    pill.textContent = "⏳ 浏览器正在解码 8 轨音频...";
    const decoded = await Promise.all(STUDIO_STEM_KEYS.map(async (k) => {
      const resp = await fetch(meta.urls[k]);
      return [k, await S.ctx.decodeAudioData(await resp.arrayBuffer())];
    }));
    S.buffers = Object.fromEntries(decoded); S.deckMeta = meta; S.deckKey = key;
    S.durationSec = meta.duration_sec; S.offsetSec = 0;
    el("studioTotTime").textContent = fmtTime(S.durationSec);
    el("studioMidBtn").disabled = false;
    el("kickLockBadge").textContent = `🔒 ${meta.kick_phase_correction_ms >= 0 ? "+" : ""}${meta.kick_phase_correction_ms}ms`;
    pill.textContent = `⚡ 已就绪 · 重叠 ${meta.overlap_bars}b (${(meta.overlap_end_sec - meta.overlap_start_sec).toFixed(1)}s) · 锁相 ${meta.kick_phase_correction_ms >= 0 ? "+" : ""}${meta.kick_phase_correction_ms}ms`;
    pill.className = "studio-deck-status ready";
    drawStackedWaveforms();
    return true;
  } catch (e) {
    pill.textContent = `❌ 加载失败: ${e.message}`;
    return false;
  } finally {
    S.loading = false; el("studioPlayBtn").disabled = false; el("applyTimingBtn").disabled = false;
  }
}

function stopStudioPlayback() {
  const S = state.studioAudio;
  if (S.playing && S.ctx) S.offsetSec = Math.min(S.durationSec || 0, getStudioCurrentSec());
  S.sources.forEach(src => { try { src.stop(); } catch {} try { src.disconnect(); } catch {} });
  S.sources = []; S.playing = false;
  el("studioPlayBtn").textContent = "▶ PLAY (Space)";
  if (S.deckMeta) {
    el("studioDeckStatus").textContent = `已暂停 · ${fmtTime(S.offsetSec)} / ${fmtTime(S.durationSec)}`;
    el("studioDeckStatus").className = "studio-deck-status ready";
  }
  el("vuA").style.height = "0%"; el("vuB").style.height = "0%";
}

async function startStudioPlayback(startAtSec = null) {
  const ok = await ensureStudioDeckLoaded(false);
  if (!ok) return;
  if (!audioEl.paused) audioEl.pause();
  const S = state.studioAudio;
  if (S.playing) { S.sources.forEach(s => { try { s.stop(); } catch {} }); S.sources = []; }
  await S.ctx.resume();
  const off = startAtSec !== null ? Math.max(0, Math.min(S.durationSec - 0.05, startAtSec)) : (S.offsetSec >= S.durationSec - 0.1 ? 0 : S.offsetSec);
  S.nodes = buildStudioAudioGraph();
  const when = S.ctx.currentTime + 0.03;
  S.sources = STUDIO_STEM_KEYS.map(k => {
    const src = S.ctx.createBufferSource(); src.buffer = S.buffers[k]; src.connect(S.nodes.gains[k]); src.start(when, off); return src;
  });
  S.startCtxTime = when; S.offsetSec = off; S.playing = true;
  applyLiveMixerNow();
  el("studioPlayBtn").textContent = "⏸ PAUSE (Space)";
  el("studioDeckStatus").textContent = state.mode === "manual" ? "🎧 手动实时混音中" : "📈 自动曲线回放中";
  el("studioDeckStatus").className = "studio-deck-status playing";
}

el("studioPlayBtn").onclick = () => { if (state.studioAudio.playing) stopStudioPlayback(); else startStudioPlayback(); };
el("studioCueBtn").onclick = () => { if (state.studioAudio.playing) startStudioPlayback(0); else { state.studioAudio.offsetSec = 0; el("studioCurTime").textContent = "00:00.00"; drawStackedWaveforms(); } };
el("studioMidBtn").onclick = () => {
  const m = state.studioAudio.deckMeta; if (!m) return;
  const target = Math.max(0, m.overlap_start_sec - 3.0);
  if (state.studioAudio.playing) startStudioPlayback(target);
  else { state.studioAudio.offsetSec = target; drawStackedWaveforms(); }
};

// ---------- Live Recording of Manual Mixing -> 9-point Curves ----------
function eqApproxLinear(db) { return Math.min(1.0, Math.max(0.0, Math.pow(10, db / 24))); }
function sampleManualState(u) {
  const xf = crossfaderGains();
  const row = { u };
  for (const chKey of ["a", "b"]) {
    const ch = state.ch[chKey];
    const chGain = ch.fader * xf[chKey];
    row[`${chKey}_drums`]  = Math.min(1, effectiveStemGain(chKey, "drums")  * chGain * eqApproxLinear(ch.low * 0.5));
    row[`${chKey}_bass`]   = Math.min(1, effectiveStemGain(chKey, "bass")   * chGain * eqApproxLinear(ch.low));
    row[`${chKey}_other`]  = Math.min(1, effectiveStemGain(chKey, "other")  * chGain * eqApproxLinear((ch.mid + ch.hi) * 0.5));
    row[`${chKey}_vocals`] = Math.min(1, effectiveStemGain(chKey, "vocals") * chGain * eqApproxLinear(ch.mid));
  }
  row.a_hpf = Math.max(0, state.ch.a.filter);
  row.a_echo = state.ch.a.echo;
  return row;
}
function finalizeRecordingToCurves() {
  if (state.recSamples.length < 2) return;
  pushStudioUndoSnapshot();
  const newCurves = {};
  for (const def of CURVE_DEFS) {
    const pts = [];
    for (let i = 0; i < 9; i++) {
      const targetU = i / 8;
      // Average samples nearest to targetU bucket
      const bucket = state.recSamples.filter(s => Math.abs(s.u - targetU) <= 0.085);
      if (bucket.length) {
        pts.push(Math.round((bucket.reduce((acc, x) => acc + x[def.key], 0) / bucket.length) * 100) / 100);
      } else {
        const nearest = state.recSamples.reduce((best, s) => Math.abs(s.u - targetU) < Math.abs(best.u - targetU) ? s : best, state.recSamples[0]);
        pts.push(Math.round(nearest[def.key] * 100) / 100);
      }
    }
    newCurves[def.key] = pts;
  }
  state.studioCurves = newCurves;
  drawCurveEditor();
  el("trainResult").textContent = `✅ 已录制 ${state.recSamples.length} 个实操采样点并写入自动化曲线！可切到「自动曲线回放」听效果，或点「保存并训练 AI」。`;
  el("trainResult").className = "train-result ok";
}
el("recBtn").onclick = () => {
  if (state.recording) {
    state.recording = false;
    el("recBtn").classList.remove("recording");
    el("recBtn").textContent = "● REC 录制操作";
    finalizeRecordingToCurves();
  } else {
    state.mode = "manual";
    document.querySelectorAll(".mode-btn").forEach(b => b.classList.toggle("active", b.dataset.mode === "manual"));
    state.recSamples = []; state.recording = true; state.lastRecTime = 0;
    el("recBtn").classList.add("recording");
    el("recBtn").textContent = "■ 停止并保存录制";
    if (!state.studioAudio.playing) startStudioPlayback(state.studioAudio.deckMeta ? Math.max(0, state.studioAudio.deckMeta.overlap_start_sec - 1.0) : 0);
  }
};

// ---------- Curve Editor + Undo/Redo + Training ----------
function updateUndoRedoButtons() {
  el("studioUndoBtn").disabled = state.studioHistory.length === 0;
  el("studioRedoBtn").disabled = state.studioRedo.length === 0;
}
function captureSnapshot() {
  return { curves: JSON.parse(JSON.stringify(state.studioCurves || {})), outBar: state.studioOutBar, inBar: state.studioInBar, bars: state.overlapBars };
}
function pushStudioUndoSnapshot() {
  if (!state.studioCurves || !Object.keys(state.studioCurves).length) return;
  state.studioHistory.push(captureSnapshot());
  if (state.studioHistory.length > 50) state.studioHistory.shift();
  state.studioRedo = []; updateUndoRedoButtons();
}
function applySnapshot(snap, msg) {
  const dirty = snap.outBar !== state.studioOutBar || snap.inBar !== state.studioInBar || snap.bars !== state.overlapBars;
  state.studioCurves = JSON.parse(JSON.stringify(snap.curves));
  state.studioOutBar = snap.outBar; state.studioInBar = snap.inBar; state.overlapBars = snap.bars;
  updateTimingReadouts(); if (dirty) markDeckDirty(); else applyLiveMixerNow();
  drawCurveEditor(); el("trainResult").textContent = msg; updateUndoRedoButtons();
}
function undoStudio() { if (!state.studioHistory.length) return; state.studioRedo.push(captureSnapshot()); applySnapshot(state.studioHistory.pop(), "↶ 已撤回"); }
function redoStudio() { if (!state.studioRedo.length) return; state.studioHistory.push(captureSnapshot()); applySnapshot(state.studioRedo.pop(), "↷ 已重做"); }
el("studioUndoBtn").onclick = undoStudio;
el("studioRedoBtn").onclick = redoStudio;

function buildCurveLegend() {
  const box = el("curveLegend"); box.innerHTML = "";
  CURVE_DEFS.forEach(def => {
    const b = document.createElement("button");
    b.className = `curve-pill${def.key === state.activeCurveKey ? " active" : ""}`;
    b.innerHTML = `<span class="swatch" style="background:${def.color}"></span>${def.label}`;
    b.onclick = () => { state.activeCurveKey = def.key; buildCurveLegend(); drawCurveEditor(); };
    box.appendChild(b);
  });
}
function drawCurveEditor() {
  const w = curveCanvas.width, h = curveCanvas.height, px = 28, py = 18, uw = w - px * 2, uh = h - py * 2;
  curveCtx.clearRect(0, 0, w, h); curveCtx.fillStyle = "#0a0d13"; curveCtx.fillRect(0, 0, w, h);
  curveCtx.strokeStyle = "#1e293b"; curveCtx.lineWidth = 1;
  for (let i = 0; i < 9; i++) { const x = px + (i / 8) * uw; curveCtx.beginPath(); curveCtx.moveTo(x, py); curveCtx.lineTo(x, py + uh); curveCtx.stroke(); }
  for (let j = 0; j <= 4; j++) { const y = py + (j / 4) * uh; curveCtx.beginPath(); curveCtx.moveTo(px, y); curveCtx.lineTo(px + uw, y); curveCtx.stroke(); }
  const drawOne = (def, act) => {
    const pts = state.studioCurves[def.key]; if (!pts) return;
    curveCtx.strokeStyle = def.color; curveCtx.lineWidth = act ? 3 : 1.4; curveCtx.globalAlpha = act ? 1 : 0.25;
    curveCtx.beginPath();
    pts.forEach((v, i) => { const x = px + (i / 8) * uw, y = py + (1 - v) * uh; i === 0 ? curveCtx.moveTo(x, y) : curveCtx.lineTo(x, y); });
    curveCtx.stroke();
    if (act) pts.forEach((v, i) => { const x = px + (i / 8) * uw, y = py + (1 - v) * uh; curveCtx.fillStyle = def.color; curveCtx.beginPath(); curveCtx.arc(x, y, 6, 0, Math.PI * 2); curveCtx.fill(); curveCtx.strokeStyle = "#fff"; curveCtx.lineWidth = 1.8; curveCtx.stroke(); });
    curveCtx.globalAlpha = 1;
  };
  CURVE_DEFS.filter(d => d.key !== state.activeCurveKey).forEach(d => drawOne(d, false));
  const ad = CURVE_DEFS.find(d => d.key === state.activeCurveKey); if (ad) drawOne(ad, true);
}
function ptrCurve(e) {
  const r = curveCanvas.getBoundingClientRect(), px = 28, py = 18, uw = curveCanvas.width - px * 2, uh = curveCanvas.height - py * 2;
  const nx = Math.max(0, Math.min(1, ((e.clientX - r.left) * curveCanvas.width / r.width - px) / uw));
  const ny = Math.max(0, Math.min(1, 1 - ((e.clientY - r.top) * curveCanvas.height / r.height - py) / uh));
  return { idx: Math.round(nx * 8), val: Math.round(ny * 100) / 100 };
}
curveCanvas.onpointerdown = (e) => { const pts = state.studioCurves[state.activeCurveKey]; if (!pts) return; pushStudioUndoSnapshot(); const { idx, val } = ptrCurve(e); state.draggingPt = idx; pts[idx] = val; curveCanvas.setPointerCapture(e.pointerId); applyLiveMixerNow(); drawCurveEditor(); };
curveCanvas.onpointermove = (e) => { if (state.draggingPt < 0) return; const pts = state.studioCurves[state.activeCurveKey]; pts[state.draggingPt] = ptrCurve(e).val; applyLiveMixerNow(); drawCurveEditor(); };
curveCanvas.onpointerup = () => { state.draggingPt = -1; };

document.querySelectorAll("[data-preset]").forEach(btn => {
  btn.onclick = () => { pushStudioUndoSnapshot(); state.studioCurves = JSON.parse(JSON.stringify(state.presets[btn.dataset.preset])); applyLiveMixerNow(); drawCurveEditor(); };
});
el("loadModelCurvesBtn").onclick = async () => {
  const pa = el("studioTrackA").value, pb = el("studioTrackB").value; if (!pa || !pb) return;
  const res = await api("/api/studio/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ track_a_path: pa, track_b_path: pb, mix_out_bar_a: state.studioOutBar, mix_in_bar_b: state.studioInBar, overlap_bars: state.overlapBars, lead_bars: state.leadBars, beat_offset_b: state.beatOffsetB }) });
  pushStudioUndoSnapshot(); state.studioCurves = res.curves; applyLiveMixerNow(); drawCurveEditor();
  el("trainResult").textContent = res.meta.trained ? `已载入 TemporalDJNet 预测曲线 (${res.meta.demo_count} 条示范)` : "模型未训练，使用预设。";
  el("trainResult").className = "train-result ok";
};
el("studioAuditionBtn").onclick = async () => {
  const pa = el("studioTrackA").value, pb = el("studioTrackB").value; if (!pa || !pb) return;
  el("studioAuditionBtn").disabled = true; el("trainResult").textContent = "正在导出精修 WAV...";
  try {
    const res = await api("/api/studio/audition", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ track_a_path: pa, track_b_path: pb, mix_out_bar_a: state.studioOutBar, mix_in_bar_b: state.studioInBar, overlap_bars: state.overlapBars, curves: state.studioCurves }) });
    await refreshRenders(); el("trainResult").textContent = `✅ 已导出至 outputs/${res.filename}`; el("trainResult").className = "train-result ok";
  } finally { el("studioAuditionBtn").disabled = false; }
};
el("studioTrainBtn").onclick = async () => {
  const pa = el("studioTrackA").value, pb = el("studioTrackB").value; if (!pa || !pb) return;
  el("studioTrainBtn").disabled = true; el("trainResult").textContent = "🧠 正在 RTX 5060 上训练 TemporalDJNet...";
  try {
    const res = await api("/api/train/demo", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ track_a_path: pa, track_b_path: pb, mix_out_bar_a: state.studioOutBar, mix_in_bar_b: state.studioInBar, overlap_bars: state.overlapBars, lead_bars: state.leadBars, beat_offset_b: state.beatOffsetB, curves: state.studioCurves, note: el("demoNoteInput").value.trim() }) });
    const m = res.train_metrics; updateModelUI(res.model_status);
    el("trainResult").textContent = `✅ ${m.model_type} 训练完成! ${m.device.toUpperCase()} · Loss ${m.loss_start.toFixed(4)} → ${m.loss_end.toFixed(4)} · ${m.train_time_sec.toFixed(2)}s`;
    el("trainResult").className = "train-result ok"; el("demoNoteInput").value = "";
  } finally { el("studioTrainBtn").disabled = false; }
};

function updateModelUI(ms) {
  const pill = el("modelPill");
  if (ms && ms.trained) {
    const lm = ms.last_train_meta || {};
    pill.textContent = `TemporalDJNet (${lm.profile || "fast"}) · ${ms.demo_count}条`; pill.classList.add("trained");
  } else {
    pill.textContent = `TemporalDJNet: 未训练 (${ms ? ms.demo_count : 0}条)`; pill.classList.remove("trained");
  }
  el("demoCountLabel").textContent = `${ms ? ms.demo_count : 0} 条样本`;
  const ul = el("demoList"); ul.innerHTML = "";
  const demos = (ms && ms.demos) || [];
  if (!demos.length) { ul.innerHTML = `<li class="bridge-empty">暂无样本。</li>`; return; }
  demos.forEach(d => {
    const li = document.createElement("li"); li.className = "demo-item";
    li.innerHTML = `<div><strong>${d.track_a_title} → ${d.track_b_title}</strong> (${d.overlap_bars}b)<div class="demo-sub">${d.bpm_a}→${d.bpm_b} BPM ${d.note || ""}</div></div><button class="btn btn-mini" data-del="${d.demo_id}">删除</button>`;
    li.querySelector("[data-del]").onclick = async () => { const r = await api(`/api/train/demo/${d.demo_id}`, { method: "DELETE" }); updateModelUI(r.model_status); };
    ul.appendChild(li);
  });
}

// ---------- Animation Tick (60fps VU Meters + Stacked Playhead + Recording) ----------
const vuBufA = new Uint8Array(128), vuBufB = new Uint8Array(128);
function rmsPct(analyser, buf) {
  analyser.getByteTimeDomainData(buf);
  let sum = 0; for (let i = 0; i < buf.length; i++) { const v = (buf[i] - 128) / 128; sum += v * v; }
  return Math.min(100, Math.sqrt(sum / buf.length) * 280);
}
function tick() {
  const S = state.studioAudio;
  if (S.playing && S.durationSec > 0) {
    const cur = getStudioCurrentSec();
    if (cur >= S.durationSec) {
      if (state.recording) { state.recording = false; el("recBtn").classList.remove("recording"); el("recBtn").textContent = "● REC 录制操作"; finalizeRecordingToCurves(); }
      if (el("studioLoopToggle").checked) startStudioPlayback(0); else { stopStudioPlayback(); S.offsetSec = 0; }
    } else {
      el("studioCurTime").textContent = fmtTime(cur);
      if (state.mode === "auto") applyLiveMixerNow();
      if (S.nodes) {
        el("vuA").style.height = `${rmsPct(S.nodes.vuA, vuBufA)}%`;
        el("vuB").style.height = `${rmsPct(S.nodes.vuB, vuBufB)}%`;
      }
      // Sample manual recording at 20Hz strictly inside overlap window
      if (state.recording && S.deckMeta && cur >= S.deckMeta.overlap_start_sec && cur <= S.deckMeta.overlap_end_sec) {
        const nowMs = performance.now();
        if (nowMs - state.lastRecTime >= 50) {
          state.lastRecTime = nowMs;
          const u = (cur - S.deckMeta.overlap_start_sec) / Math.max(0.01, S.deckMeta.overlap_end_sec - S.deckMeta.overlap_start_sec);
          state.recSamples.push(sampleManualState(u));
          el("recBtn").textContent = `■ REC (${state.recSamples.length}点)`;
        }
      }
      drawStackedWaveforms();
    }
  }
  if (getActiveTabId() === "tab-lab") { el("curTime").textContent = fmtTime(audioEl.currentTime || 0); drawWaveform(); }
  const L = state.live;
  if (L.phase !== "idle" && L.audioCtx && L.segEndSec > 0) {
    const pos = L.audioCtx.currentTime - L.segStartCtxTime + L.segOffsetSec;
    el("liveCurLabel").textContent = fmtShort(pos); el("liveEndLabel").textContent = fmtShort(L.segEndSec);
    el("liveProgressFill").style.width = `${Math.min(100, Math.max(0, (pos / L.segEndSec) * 100))}%`;
  }
  requestAnimationFrame(tick);
}

// ---------- Keyboard Shortcuts ----------
document.addEventListener("keydown", (e) => {
  const tag = e.target && e.target.tagName, type = e.target && e.target.type;
  if (tag === "TEXTAREA" || tag === "SELECT" || (tag === "INPUT" && type !== "checkbox" && type !== "range")) return;
  const tab = getActiveTabId(), isMod = e.ctrlKey || e.metaKey;
  if (tab === "tab-console" && isMod && !e.shiftKey && e.key.toLowerCase() === "z") { e.preventDefault(); undoStudio(); return; }
  if (tab === "tab-console" && isMod && (e.key.toLowerCase() === "y" || (e.shiftKey && e.key.toLowerCase() === "z"))) { e.preventDefault(); redoStudio(); return; }
  if (e.code === "Space") {
    e.preventDefault();
    if (tab === "tab-console") el("studioPlayBtn").click();
    else if (tab === "tab-lab") el("playBtn").click();
    else if (tab === "tab-live") toggleLivePause();
    return;
  }
  if (tab === "tab-console") {
    if (e.key.toLowerCase() === "c") { el("studioCueBtn").click(); return; }
    const keyMap = { "1": ["a","drums"], "2": ["a","bass"], "3": ["a","other"], "4": ["a","vocals"], "7": ["b","drums"], "8": ["b","bass"], "9": ["b","other"], "0": ["b","vocals"] };
    if (keyMap[e.key]) { const [c, nm] = keyMap[e.key]; state.ch[c].muted[nm] = !state.ch[c].muted[nm]; buildStemPads(c); applyLiveMixerNow(); return; }
    if (e.code === "ArrowLeft" || e.code === "ArrowRight") {
      if (state.studioAudio.durationSec > 0) {
        const tgt = Math.max(0, Math.min(state.studioAudio.durationSec - 0.1, getStudioCurrentSec() + (e.code === "ArrowLeft" ? -3 : 3)));
        if (state.studioAudio.playing) startStudioPlayback(tgt); else { state.studioAudio.offsetSec = tgt; drawStackedWaveforms(); }
      }
    }
  } else if (tab === "tab-lab" && (e.code === "ArrowLeft" || e.code === "ArrowRight") && audioEl.duration) {
    audioEl.currentTime = Math.max(0, Math.min(audioEl.duration, (audioEl.currentTime || 0) + (e.code === "ArrowLeft" ? -5 : 5)));
  }
});

// ---------- Library, Renders, Live AutoMix & Render Lab ----------
function renderTrackList() {
  const ul = el("trackList"); ul.innerHTML = "";
  for (const t of state.tracks) {
    const selected = state.selectedPaths.includes(t.path);
    const li = document.createElement("li"); li.className = `track-item${selected ? " selected" : ""}`;
    li.onclick = () => { const i = state.selectedPaths.indexOf(t.path); i >= 0 ? state.selectedPaths.splice(i, 1) : state.selectedPaths.push(t.path); renderTrackList(); };
    const bars = (t.energy_bars || []).slice(0, 42).map(v => `<span style="height:${Math.max(10, Math.round(v * 100))}%"></span>`).join("");
    li.innerHTML = `<div class="track-top"><input type="checkbox" ${selected ? "checked" : ""} /><div class="track-title" title="${t.path}">${t.title}</div><span class="cam-badge" style="background:${camelotColor(t.camelot)}">${t.camelot}</span></div><div class="track-meta"><span>${Number(t.bpm).toFixed(1)} BPM</span>·<span>${t.key_name}</span>·<span>${fmtShort(t.duration_sec)}</span></div><div class="mini-bars">${bars}</div>`;
    ul.appendChild(li);
  }
  el("selectedCount").textContent = `已选 ${state.selectedPaths.length} 首`;
  const sa = el("studioTrackA"), sb = el("studioTrackB"), pa = sa.value, pb = sb.value;
  sa.innerHTML = ""; sb.innerHTML = "";
  state.tracks.forEach(t => { sa.add(new Option(t.title, t.path)); sb.add(new Option(t.title, t.path)); });
  if (state.tracks.length >= 1) sa.value = pa && state.tracks.some(t => t.path === pa) ? pa : state.tracks[0].path;
  if (state.tracks.length >= 2) sb.value = pb && state.tracks.some(t => t.path === pb) ? pb : state.tracks[1].path;
  else if (state.tracks.length === 1) sb.value = state.tracks[0].path;
  loadTrackOverviews();
}
function renderList() {
  const ul = el("renderList"); ul.innerHTML = "";
  state.renders.forEach((r, idx) => {
    const li = document.createElement("li"); li.className = `render-item${idx === state.activeRenderIndex ? " active" : ""}`;
    const tr = r.report && r.report.transitions && r.report.transitions[0];
    li.innerHTML = `<div class="render-name">${r.filename}</div><div class="render-sub"><span>${tr ? `${tr.style} (${tr.overlap_bars}b)` : "audio"}</span><span>${r.duration_sec ? fmtShort(r.duration_sec) : "—"}</span></div>`;
    li.onclick = () => { switchTab("tab-lab"); loadRender(idx, true); };
    ul.appendChild(li);
  });
}

// Live AutoMix
function stopLive() {
  const L = state.live; clearTimeout(L.pollTimer);
  try { if (L.currentSource) L.currentSource.stop(); } catch {} try { if (L.nextSource) L.nextSource.stop(); } catch {}
  L.currentSource = null; L.nextSource = null; L.phase = "idle"; L.bridgeScheduledForIdx = -1; L.nextTrackScheduledForIdx = -1;
  el("liveHud").textContent = "STOPPED"; el("liveJumpBtn").disabled = true; el("livePauseBtn").disabled = true; el("liveStopBtn").disabled = true;
}
async function toggleLivePause() {
  const L = state.live; if (!L.audioCtx || L.phase === "idle") return;
  if (L.audioCtx.state === "running") { await L.audioCtx.suspend(); el("livePauseBtn").textContent = "▶ 继续"; el("liveHud").textContent = "PAUSED"; }
  else { await L.audioCtx.resume(); el("livePauseBtn").textContent = "⏸ 暂停"; el("liveHud").textContent = "PLAYING"; }
}
el("livePauseBtn").onclick = toggleLivePause; el("liveStopBtn").onclick = stopLive;
async function fetchDecodeBuffer(url) { const L = state.live; if (L.buffers[url]) return L.buffers[url]; const buf = await L.audioCtx.decodeAudioData(await (await fetch(url)).arrayBuffer()); L.buffers[url] = buf; return buf; }
function renderBridgeQueue() {
  const ul = el("bridgeList"), s = state.live.session; if (!s) return; ul.innerHTML = "";
  s.transitions.forEach(tr => {
    const li = document.createElement("li"); li.className = "bridge-item";
    const info = tr.status === "ready" ? `✅ 就绪 · ${fmtShort(tr.a_cut_sec)}` : (tr.status === "rendering" ? "⏳ 渲染中..." : (tr.status === "error" ? `❌ ${tr.error}` : "排队中"));
    li.innerHTML = `<div><strong>#${tr.index + 1} ${tr.track_a_title} → ${tr.track_b_title}</strong> (${tr.style})</div><span class="status-pill ${tr.status}">${info}</span>`;
    ul.appendChild(li);
  });
}
async function pollLiveSession() {
  const L = state.live; if (!L.sessionId || L.phase === "idle") return;
  const s = await api(`/api/session/${L.sessionId}`); L.session = s; renderBridgeQueue();
  const tr = s.transitions[L.trackIdx];
  if (tr && tr.status === "ready" && L.phase === "track" && L.bridgeScheduledForIdx !== L.trackIdx) {
    L.bridgeScheduledForIdx = L.trackIdx;
    const bBuf = await fetchDecodeBuffer(tr.bridge_url);
    const when = L.audioCtx.currentTime + Math.max(0.05, tr.a_cut_sec - (L.audioCtx.currentTime - L.segStartCtxTime + L.segOffsetSec));
    const src = L.audioCtx.createBufferSource(); src.buffer = bBuf; src.connect(L.audioCtx.destination); src.start(when);
    L.nextSource = src; el("liveJumpBtn").disabled = false;
  }
  if (s.transitions.some(t => t.status === "pending" || t.status === "rendering")) L.pollTimer = setTimeout(pollLiveSession, 1200);
}
el("liveStartBtn").onclick = async () => {
  if (state.selectedPaths.length < 2) { alert("请至少勾选 2 首歌！"); return; }
  stopLive(); const L = state.live; L.audioCtx = L.audioCtx || new (window.AudioContext || window.webkitAudioContext)(); await L.audioCtx.resume();
  const sess = await api("/api/session/plan", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ paths: state.selectedPaths, style: el("liveStyleSelect").value, reorder: true, use_stems: true }) });
  L.sessionId = sess.session_id; L.session = sess; renderBridgeQueue();
  const buf = await fetchDecodeBuffer(sess.tracks[0].audio_url);
  const src = L.audioCtx.createBufferSource(); src.buffer = buf; src.connect(L.audioCtx.destination); src.start(L.audioCtx.currentTime, 0);
  L.currentSource = src; L.phase = "track"; L.trackIdx = 0; L.segStartCtxTime = L.audioCtx.currentTime; L.segOffsetSec = 0; L.segEndSec = buf.duration;
  el("liveTitle").textContent = `正在播放: ${sess.tracks[0].title}`; el("liveHud").textContent = "DECK A"; el("liveStopBtn").disabled = false; el("livePauseBtn").disabled = false;
  pollLiveSession();
};
el("liveJumpBtn").onclick = async () => {
  const L = state.live, tr = L.session && L.session.transitions[L.trackIdx]; if (!tr || tr.status !== "ready") return;
  try { if (L.currentSource) L.currentSource.stop(); } catch {} try { if (L.nextSource) L.nextSource.stop(); } catch {}
  L.bridgeScheduledForIdx = -1;
  const buf = await fetchDecodeBuffer(L.session.tracks[L.trackIdx].audio_url);
  const pos = Math.max(0, tr.a_cut_sec - 5);
  const src = L.audioCtx.createBufferSource(); src.buffer = buf; src.connect(L.audioCtx.destination); src.start(L.audioCtx.currentTime, pos);
  L.currentSource = src; L.segStartCtxTime = L.audioCtx.currentTime; L.segOffsetSec = pos;
  pollLiveSession();
};

// Render Lab
async function loadRender(idx, autoPlay = false) {
  if (idx < 0 || idx >= state.renders.length) return;
  state.activeRenderIndex = idx; renderList();
  const r = state.renders[idx]; el("nowTitle").textContent = r.filename;
  const wf = await api(`/api/waveform/${encodeURIComponent(r.filename)}`);
  state.activeWaveform = wf; audioEl.src = `/api/audio/${encodeURIComponent(r.filename)}`; audioEl.load();
  el("totTime").textContent = fmtTime(wf.duration_sec); updateTelemetry(wf.report); drawWaveform(); drawStems(wf.report);
  if (autoPlay) audioEl.play().catch(() => {});
}
function updateTelemetry(report) {
  const tr = report && report.transitions && report.transitions[0]; if (!tr) return;
  el("mKickLock").textContent = tr.kick_phase_correction_ms !== undefined ? `${tr.kick_phase_correction_ms >= 0 ? "+" : ""}${tr.kick_phase_correction_ms} ms` : "—";
  el("mBpmFlow").textContent = `${Number(tr.bpm_a).toFixed(1)} → ${Number(tr.bpm_b).toFixed(1)}`;
  el("mCamelot").textContent = Number(tr.camelot_score).toFixed(2);
  el("mGainB").textContent = `${tr.gain_db_b >= 0 ? "+" : ""}${tr.gain_db_b} dB`;
  el("mEqDuck").textContent = tr.adaptive_eq_stats ? `A -${tr.adaptive_eq_stats.max_mid_duck_a_db} / B -${tr.adaptive_eq_stats.max_mid_duck_b_db} dB` : "—";
  el("mVocal").textContent = tr.vocal_clash_stats ? `${(tr.vocal_clash_stats.vocal_clash_ratio * 100).toFixed(1)}%` : "—";
  el("transitionRangeHint").textContent = `${fmtTime(tr.output_start_sec)} → ${fmtTime(tr.output_end_sec)}`;
  el("reasonBox").textContent = `${tr.track_a_title} → ${tr.track_b_title} | ${tr.style} (${tr.overlap_bars}b) — ${tr.reason}`;
}
function drawWaveform() {
  const w = wfCanvas.width, h = wfCanvas.height; wfCtx.clearRect(0, 0, w, h); wfCtx.fillStyle = "#0a0d13"; wfCtx.fillRect(0, 0, w, h);
  const wf = state.activeWaveform; if (!wf || !wf.peaks) return;
  const dur = wf.duration_sec, midY = h / 2, playX = ((audioEl.currentTime || 0) / dur) * w, bw = w / wf.peaks.length;
  for (let i = 0; i < wf.peaks.length; i++) { const a = wf.peaks[i] * h * 0.44; wfCtx.fillStyle = i * bw <= playX ? "#22d3ee" : "#3b4c6e"; wfCtx.fillRect(i * bw, midY - a, Math.max(1, bw - 0.5), a * 2); }
  wfCtx.strokeStyle = "#fff"; wfCtx.lineWidth = 2; wfCtx.beginPath(); wfCtx.moveTo(playX, 0); wfCtx.lineTo(playX, h); wfCtx.stroke();
}
function drawStems(report) {
  const w = stemsCanvas.width, h = stemsCanvas.height; stemsCtx.clearRect(0, 0, w, h); stemsCtx.fillStyle = "#0a0d13"; stemsCtx.fillRect(0, 0, w, h);
  const tr = report && report.transitions && report.transitions[0]; if (!tr || !tr.stem_activity_a) return;
  const names = ["drums", "bass", "other", "vocals"], colors = { drums: "#22d3ee", bass: "#a78bfa", other: "#f59e0b", vocals: "#fb7185" }, rh = (h - 14) / 8;
  const dSet = (act, yo, tag) => names.forEach((nm, r) => { const vs = act[nm] || [], y = yo + r * rh, cw = (w - 58) / Math.max(1, vs.length); stemsCtx.fillStyle = "#94a3b8"; stemsCtx.font = "10px sans-serif"; stemsCtx.fillText(`${tag} ${nm}`, 4, y + rh * 0.72); vs.forEach((db, c) => { stemsCtx.fillStyle = colors[nm]; stemsCtx.globalAlpha = 0.08 + Math.max(0, Math.min(1, (db + 42) / 36)) * 0.88; stemsCtx.fillRect(54 + c * cw, y + 1, Math.max(1, cw - 1), rh - 2); }); stemsCtx.globalAlpha = 1; });
  dSet(tr.stem_activity_a, 4, "A"); dSet(tr.stem_activity_b, h / 2 + 2, "B");
}
wfCanvas.onclick = (e) => { if (state.activeWaveform) { const r = wfCanvas.getBoundingClientRect(); audioEl.currentTime = Math.max(0, Math.min(1, (e.clientX - r.left) / r.width)) * state.activeWaveform.duration_sec; } };
el("playBtn").onclick = () => audioEl.paused ? audioEl.play().catch(() => {}) : audioEl.pause();
el("jumpBtn").onclick = () => { const tr = state.activeWaveform && state.activeWaveform.report && state.activeWaveform.report.transitions[0]; if (tr) { audioEl.currentTime = Math.max(0, tr.output_start_sec - 3); audioEl.play().catch(() => {}); } };
el("abPrevBtn").onclick = () => { if (state.renders.length > 1) { const pos = audioEl.currentTime || 0, pl = !audioEl.paused; loadRender((state.activeRenderIndex + 1) % state.renders.length, false).then(() => { audioEl.currentTime = pos; if (pl) audioEl.play().catch(() => {}); }); } };
el("volSlider").oninput = (e) => { audioEl.volume = parseFloat(e.target.value); };
document.querySelectorAll(".style-pill").forEach(btn => { btn.onclick = () => { document.querySelectorAll(".style-pill").forEach(b => b.classList.remove("active")); btn.classList.add("active"); state.selectedStyle = btn.dataset.style; }; });
el("renderBtn").onclick = async () => {
  if (state.selectedPaths.length < 2) { alert("请至少勾选 2 首歌！"); return; }
  el("renderBtn").disabled = true; const barsVal = el("barsSelect").value;
  const res = await api("/api/render", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ paths: state.selectedPaths, style: state.selectedStyle, bars: barsVal ? parseInt(barsVal, 10) : null, reorder: el("reorderToggle").checked, preview_only: el("previewToggle").checked, use_stems: el("autoStemsToggle").checked }) });
  const poll = async () => { const j = await api(`/api/jobs/${res.job_id}`); el("jobStatus").textContent = j.message; if (j.status === "running") setTimeout(poll, 900); else { el("renderBtn").disabled = false; if (j.status === "done") { await refreshRenders(); const i = state.renders.findIndex(r => r.filename === j.output_name); if (i >= 0) loadRender(i, true); } } };
  poll();
};
el("scanBtn").onclick = async () => { const d = await api("/api/scan", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ folder: el("folderInput").value.trim() }) }); state.tracks = d.tracks; state.selectedPaths = d.tracks.map(t => t.path); renderTrackList(); };
el("reorderBtn").onclick = async () => { const p = state.selectedPaths.length >= 2 ? state.selectedPaths : state.tracks.map(t => t.path); if (p.length < 2) return; const d = await api("/api/reorder", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ paths: p }) }); state.tracks = d.tracks; state.selectedPaths = d.tracks.map(t => t.path); renderTrackList(); };
const dz = el("dropzone"), fi = el("fileInput");
dz.onclick = () => fi.click(); dz.ondragover = (e) => { e.preventDefault(); dz.classList.add("dragover"); }; dz.ondragleave = () => dz.classList.remove("dragover");
dz.ondrop = async (e) => { e.preventDefault(); dz.classList.remove("dragover"); const fd = new FormData(); for (const f of e.dataTransfer.files) fd.append("files", f); await api("/api/upload", { method: "POST", body: fd }); await refreshLibrary(); };
fi.onchange = async () => { const fd = new FormData(); for (const f of fi.files) fd.append("files", f); await api("/api/upload", { method: "POST", body: fd }); await refreshLibrary(); };
el("refreshRendersBtn").onclick = refreshRenders;
async function refreshLibrary() { const lib = await api("/api/library"); el("folderInput").value = lib.music_dir; state.tracks = lib.tracks; if (!state.selectedPaths.length) state.selectedPaths = state.tracks.map(t => t.path); renderTrackList(); }
async function refreshRenders() { state.renders = (await api("/api/renders")).renders; renderList(); }

async function init() {
  buildStemPads("a"); buildStemPads("b"); buildCurveLegend();
  try {
    const h = await api("/api/health"); el("devicePill").textContent = h.device_label; updateModelUI(h.model_status);
    const pr = await api("/api/curves/presets"); state.presets = pr.presets; state.studioCurves = JSON.parse(JSON.stringify(pr.presets.stem_progressive)); drawCurveEditor();
    await refreshLibrary(); await refreshRenders();
    if (state.renders.length) await loadRender(0, false);
  } catch { el("devicePill").textContent = "Offline"; }
  requestAnimationFrame(tick);
}
init();
