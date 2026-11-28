/* ===================== VitalAgent project page ===================== */
"use strict";

const TRACE_ROOT = "demo_traces/";

if ("scrollRestoration" in history) {
  history.scrollRestoration = "manual";
}
if (window.location.hash === "#demo") {
  history.replaceState(null, "", window.location.pathname + window.location.search);
  window.scrollTo(0, 0);
}

/* ---------- tiny DOM helper ---------- */
function el(tag, cls, html) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (html != null) n.innerHTML = html;
  return n;
}
function esc(s) {
  return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

/* ---------- minimal, safe markdown (bold / code / lists / paragraphs) ---------- */
function miniMarkdown(src) {
  const lines = String(src).split("\n");
  let out = "", inList = false, para = [];
  const inline = (t) =>
    esc(t)
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/`([^`]+)`/g, "<code>$1</code>");
  const flushPara = () => { if (para.length) { out += "<p>" + para.join("<br>") + "</p>"; para = []; } };
  for (let raw of lines) {
    const line = raw.replace(/\s+$/g, "");
    if (/^\s*[-*]\s+/.test(line)) {
      flushPara();
      if (!inList) { out += "<ul>"; inList = true; }
      out += "<li>" + inline(line.replace(/^\s*[-*]\s+/, "")) + "</li>";
    } else if (line.trim() === "") {
      if (inList) { out += "</ul>"; inList = false; }
      flushPara();
    } else {
      if (inList) { out += "</ul>"; inList = false; }
      para.push(inline(line));
    }
  }
  if (inList) out += "</ul>";
  flushPara();
  return out;
}

/* ===================== reactive replay card ===================== */
function buildReplayCard(c) {
  const card = el("div", "replay");

  const playBtn = el("button", "play-btn", "▶ Play");

  const head = el("div", "replay-head");
  head.appendChild(el("span", "src-chip", esc(c.dataset)));
  head.appendChild(el("span", "replay-title", esc(c.title)));
  head.appendChild(playBtn);
  card.appendChild(head);

  const body = el("div", "replay-body");
  body.appendChild(el("div", "q-label", "User query"));
  body.appendChild(el("p", "q-line", esc(c.question)));
  if (c.source?.mode === "new-reactive-run") {
    body.appendChild(el("div", "replay-provenance", esc(`Recorded run · ${c.source.profiles?.agent?.model || "configured model"} · ${String(c.source.recorded_at || "").slice(0, 10)}`)));
  }

  const signalScrollSync = [];
  const signalHost = el("div", "replay-signals");
  const finite = (v) => typeof v === "number" && Number.isFinite(v);
  const svgNode = (tag, attrs) => {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    Object.entries(attrs).forEach(([key, value]) => node.setAttribute(key, value));
    return node;
  };
  let syncingScroll = false;
  (Array.isArray(c.signals) ? c.signals : []).forEach((signal) => {
    if (!signal || !finite(signal.fs) || signal.fs <= 0 || !Array.isArray(signal.samples)) return;
    const valid = signal.samples.filter(finite);
    if (valid.length < 2) return;
    const modality = typeof signal.modality === "string" ? signal.modality.toUpperCase() : "Signal";
    const color = modality === "PPG" ? "#2563c9" : modality === "EDA" ? "#8b46c9" : "#0a6d6d";
    const duration = signal.samples.length / signal.fs;
    const min = Math.min(...valid), max = Math.max(...valid);
    const span = Math.max(max - min, 0.01), low = min - span * 0.12, high = max + span * 0.12;
    const panel = el("div", "ecg-panel reactive-signal");
    const signalHead = el("div", "ecg-head");
    signalHead.appendChild(el("span", "ecg-title", esc(signal.label || `${modality} excerpt`)));
    const headRight = el("div", "ecg-head-right");
    const signalStart = finite(signal.start_s) ? signal.start_s : 0;
    const range = finite(signal.start_s) ? `${signalStart}–${signalStart + duration}s · ${duration}s window` : `${duration.toFixed(1)}s window`;
    headRight.appendChild(el("span", "ecg-range", esc(range)));
    headRight.appendChild(el("span", "ecg-scroll-hint", "← scroll →"));
    signalHead.appendChild(headRight);
    panel.appendChild(signalHead);

    const plotRow = el("div", "ecg-plot-row");
    const amplitude = el("div", "ecg-amplitude");
    const amplitudeDigits = Math.max(Math.abs(high), Math.abs(low)) >= 1000 ? 0 : 2;
    amplitude.append(el("span", null, high.toFixed(amplitudeDigits)), el("span", null, low.toFixed(amplitudeDigits)));

    const scrollViewport = el("div", "ecg-scroll-viewport");
    scrollViewport.setAttribute("tabindex", "0");
    scrollViewport.setAttribute("aria-label", `Scrollable ${signal.label || modality} waveform (${duration.toFixed(1)} seconds)`);
    const scrollInner = el("div", "ecg-scroll-inner");
    const innerPx = Math.round(Math.max(560, duration * 115));
    scrollInner.style.minWidth = `${innerPx}px`;

    const plot = el("div", "ecg-plot");
    plot.style.backgroundSize = `${100 / duration}% 25%`;
    const svg = svgNode("svg", { viewBox: "0 0 1000 160", preserveAspectRatio: "none", role: "img", "aria-label": `${signal.label || modality}: ${duration.toFixed(1)}-second recorded waveform, amplitude in ${signal.unit || "recorded units"}` });
    const commands = [];
    let startPath = true;
    signal.samples.forEach((value, i) => {
      if (!finite(value)) { startPath = true; return; }
      const x = (i / signal.fs) / duration * 1000;
      const y = 160 - (value - low) / (high - low) * 160;
      commands.push(`${startPath ? "M" : "L"}${x},${y.toFixed(2)}`);
      startPath = false;
    });
    const pathData = commands.join(" ");
    svg.appendChild(svgNode("path", { d: pathData, fill: "none", stroke: color, "stroke-width": 1.65, "vector-effect": "non-scaling-stroke" }));
    plot.appendChild(svg);

    const axis = el("div", "ecg-time-axis");
    const tickCount = Math.max(5, Math.ceil(duration));
    for (let i = 0; i <= tickCount; i++) {
      const sec = duration * i / tickCount;
      const tick = el("span", null, `${(signalStart + sec).toFixed(duration < 5 ? 1 : 0)}s`);
      tick.style.left = `${sec / duration * 100}%`;
      axis.appendChild(tick);
    }

    scrollInner.append(plot, axis);
    scrollViewport.appendChild(scrollInner);
    plotRow.append(amplitude, scrollViewport);
    panel.appendChild(plotRow);
    panel.appendChild(el("div", "ecg-meta", esc(`Raw samples · recording time (s) · ${modality} · ${signal.unit || "recorded amplitude units"} · ${signal.fs} Hz display · amplitude auto-scaled`)));
    signalHost.appendChild(panel);
    signalScrollSync.push({ viewport: scrollViewport, duration });
  });

  if (signalScrollSync.length > 1) {
    signalScrollSync.forEach(({ viewport, duration }) => {
      viewport.addEventListener("scroll", () => {
        if (syncingScroll) return;
        syncingScroll = true;
        const maxSrc = Math.max(1, viewport.scrollWidth - viewport.clientWidth);
        const ratio = viewport.scrollLeft / maxSrc;
        signalScrollSync.forEach((other) => {
          if (other.viewport === viewport || Math.abs(other.duration - duration) > 0.05) return;
          const maxDst = Math.max(0, other.viewport.scrollWidth - other.viewport.clientWidth);
          other.viewport.scrollLeft = ratio * maxDst;
        });
        syncingScroll = false;
      }, { passive: true });
    });
  }

  if (!signalScrollSync.length) {
    signalHost.appendChild(el("p", "replay-signal-empty", "No waveform excerpt is available for this recorded case."));
  }
  if (typeof c.signal_context === "string" && c.signal_context) signalHost.appendChild(el("p", "signal-context", esc(c.signal_context)));
  body.appendChild(signalHost);
  const stage = el("div", "stage");
  body.appendChild(stage);
  card.appendChild(body);

  const fmtDur = (sec) => sec < 0.01 ? "<0.01s" : `${sec.toFixed(2)}s`;
  const fmtSpan = (a, b) => `${a.toFixed(2)}–${b.toFixed(2)}s`;

  const measuredDuration = c.replay_timing?.elapsed_sec;
  const routeEnd = c.replay_timing?.route_completed_s;
  const answerAvailable = c.replay_timing?.answer_available_s;
  const playbackSpeed = Number.isFinite(c.replay_timing?.playback_speed) && c.replay_timing.playback_speed > 0 ? c.replay_timing.playback_speed : 2;
  const toolTimingsValid = c.tool_chain.every((t) => finite(t.started_s) && finite(t.finished_s) && t.started_s >= 0 && t.finished_s >= t.started_s);
  const measured = finite(measuredDuration) && measuredDuration > 0 && finite(routeEnd) && routeEnd >= 0 && finite(answerAvailable) && answerAvailable >= routeEnd && answerAvailable <= measuredDuration + 0.05 && toolTimingsValid;

  const execBox = el("div", "exec-timeline-box");
  const execHead = el("div", "exec-timeline-head");
  const execPhase = el("span", "exec-phase", "Execution replay · ready");
  const execClock = el("span", "exec-clock", measured ? `0.00 / ${measuredDuration.toFixed(2)}s · ${playbackSpeed}×` : "Replay 0%");
  execHead.append(execPhase, execClock);
  execBox.appendChild(execHead);

  const execTrack = el("div", "exec-bar-track");
  const execMask = el("div", "exec-bar-mask");
  const execPlayhead = el("div", "exec-playhead");
  let lastToolEnd = routeEnd || 0;
  let totalToolsDur = 0;

  if (measured) {
    const pct = (v) => `${Math.max(0, Math.min(100, v / measuredDuration * 100)).toFixed(3)}%`;
    const routeSeg = el("div", "exec-seg exec-seg-route");
    routeSeg.style.left = "0%";
    routeSeg.style.width = pct(routeEnd);
    routeSeg.title = `Routing & planning: 0.00–${routeEnd.toFixed(2)}s (${fmtDur(routeEnd)})`;
    execTrack.appendChild(routeSeg);

    c.tool_chain.forEach((t, idx) => {
      const dur = Math.max(0, t.finished_s - t.started_s);
      totalToolsDur += dur;
      lastToolEnd = Math.max(lastToolEnd, t.finished_s);
      const seg = el("div", "exec-seg exec-seg-tool");
      seg.style.left = pct(t.started_s);
      seg.style.width = pct(dur);
      seg.title = `Tool ${idx + 1} (${t.name}): ${fmtSpan(t.started_s, t.finished_s)} (${fmtDur(dur)})`;
      execTrack.appendChild(seg);
    });

    const ansStart = Math.min(lastToolEnd, answerAvailable);
    const ansDur = Math.max(0, answerAvailable - ansStart);
    const ansSeg = el("div", "exec-seg exec-seg-answer");
    ansSeg.style.left = pct(ansStart);
    ansSeg.style.width = pct(ansDur);
    ansSeg.title = `Answer synthesis: ${fmtSpan(ansStart, answerAvailable)} (${fmtDur(ansDur)})`;
    execTrack.appendChild(ansSeg);

    execTrack.append(execMask, execPlayhead);
    execBox.appendChild(execTrack);

    const breakdown = el("div", "exec-breakdown");
    breakdown.innerHTML =
      `<span class="exec-leg"><i class="leg-route"></i>Routing ${routeEnd.toFixed(2)}s</span>` +
      `<span class="exec-leg"><i class="leg-tool"></i>Tools ${totalToolsDur.toFixed(2)}s (${c.tool_chain.length})</span>` +
      `<span class="exec-leg"><i class="leg-answer"></i>Answer ${ansDur.toFixed(2)}s</span>`;
    execBox.appendChild(breakdown);
  } else {
    const fallbackSeg = el("div", "exec-seg exec-seg-tool");
    fallbackSeg.style.left = "0%";
    fallbackSeg.style.width = "100%";
    execTrack.append(fallbackSeg, execMask, execPlayhead);
    execBox.appendChild(execTrack);
  }
  stage.appendChild(execBox);

  const routingRow = el("div", "routing-row");
  const routing = el("div", "routing-badge",
    `<span class="dot"></span> routed → ${esc(c.routing.actual_path)}` +
    (measured ? `<span class="step-time step-time-inline">${esc(`0.00–${routeEnd.toFixed(2)}s · ${fmtDur(routeEnd)}`)}</span>` : ""));
  routingRow.appendChild(routing);
  stage.appendChild(routingRow);

  const tools = c.tool_chain.map((t, i) => {
    const step = el("div", "tool-step");
    if (typeof t.success === "boolean") step.dataset.success = String(t.success);
    step.appendChild(el("div", "num", String(i + 1)));
    const meta = el("div");
    const nameRow = el("div", "tool-name-row");
    nameRow.appendChild(el("div", "tool-name", esc(t.name)));
    const duration = finite(t.finished_s) && finite(t.started_s) ? Math.max(0, t.finished_s - t.started_s) : null;
    if (duration !== null) {
      nameRow.appendChild(el("span", "step-time", esc(`${fmtSpan(t.started_s, t.finished_s)} · ${fmtDur(duration)}`)));
    }
    meta.appendChild(nameRow);
    meta.appendChild(el("div", "tool-label", esc(t.label)));
    if (Object.prototype.hasOwnProperty.call(t, "input") && Object.prototype.hasOwnProperty.call(t, "output")) {
      const details = el("details", "tool-io");
      const status = t.success === false ? "Failed call" : "Recorded call";
      const pathsRedacted = Boolean(c.source?.path_redaction);
      details.appendChild(el("summary", null, `${status} · ${pathsRedacted ? "input / output · paths redacted" : "full input / output"}${duration === null ? "" : ` · ${fmtDur(duration)}`}`));
      const payloads = [["Input (actual arguments)", t.input], [pathsRedacted ? "Tool output (paths redacted)" : "Tool output (unabridged)", t.output]];
      if (Object.prototype.hasOwnProperty.call(t, "agent_visible_output")) payloads.push([pathsRedacted ? "Agent-visible output (after evaluation filtering; paths redacted)" : "Agent-visible output (after evaluation filtering)", t.agent_visible_output]);
      for (const [label, value] of payloads) {
        details.appendChild(el("div", "tool-io-label", label));
        const content = el("pre", "tool-io-json");
        content.textContent = JSON.stringify(value, null, 2);
        details.appendChild(content);
      }
      meta.appendChild(details);
    }
    step.appendChild(meta);
    stage.appendChild(step);
    return step;
  });

  const ans = el("div", "answer-box");
  const answerPhase = c.answer_status === "insufficient_evidence" ? "Insufficient evidence · no forced label" : "Grounded answer";
  const ansHead = el("div", "ans-head");
  ansHead.appendChild(el("div", "ans-label", answerPhase));
  if (measured) {
    const ansStart = Math.min(lastToolEnd, answerAvailable);
    const ansDur = Math.max(0, answerAvailable - ansStart);
    ansHead.appendChild(el("span", "step-time", esc(`${fmtSpan(ansStart, answerAvailable)} · ${fmtDur(ansDur)}`)));
  }
  ans.appendChild(ansHead);
  if (c.answer_rich) ans.appendChild(el("div", "answer-md", miniMarkdown(c.answer)));
  else ans.appendChild(el("div", "answer-badge", esc(c.answer)));
  stage.appendChild(ans);

  const foot = el("div", "replay-foot");
  const gold = Array.isArray(c.gold_answer) ? c.gold_answer.join(", ") : c.gold_answer;
  if (c.answer_status === "insufficient_evidence") {
    foot.appendChild(el("span", "verdict", `Insufficient evidence · reference label: ${esc(gold)}`));
  } else if (c.correct) {
    foot.appendChild(el("span", "verdict correct",
      `<span class="check">✓</span> matches gold &nbsp;<span class="foot-stat">(“${esc(gold)}”)</span>`));
  } else {
    foot.appendChild(el("span", "verdict", `gold: ${esc(gold)}`));
  }
  if (c.stats && c.stats.elapsed_sec != null) {
    foot.appendChild(el("span", "foot-stat foot-spacer",
      `${c.tool_chain.length} recorded step${c.tool_chain.length > 1 ? "s" : ""} · ${Number.isFinite(c.stats.elapsed_sec) ? c.stats.elapsed_sec.toFixed(2) : esc(c.stats.elapsed_sec)}s`));
  }

  const steps = [routing, ...tools, ans];
  let raf = null;
  function stop() {
    if (raf !== null) cancelAnimationFrame(raf);
    raf = null;
  }
  function updateTimeline(progress, moving) {
    const p = Math.max(0, Math.min(1, progress));
    execMask.style.left = `${(p * 100).toFixed(2)}%`;
    execPlayhead.style.left = `${(p * 100).toFixed(2)}%`;
    execPlayhead.style.opacity = moving && p < 1 ? "1" : "0";
    execClock.textContent = measured
      ? `${(p * measuredDuration).toFixed(2)} / ${measuredDuration.toFixed(2)}s · ${playbackSpeed}×`
      : `Replay ${Math.round(p * 100)}%`;
  }
  function finish() {
    raf = null;
    playBtn.disabled = false;
    playBtn.classList.add("replay-again");
    playBtn.textContent = "↻ Replay";
    steps.forEach((s) => { s.classList.add("reveal"); s.classList.remove("is-running"); });
    execPhase.textContent = `Completed · ${answerPhase}`;
    updateTimeline(1, false);
  }
  function play() {
    stop();
    steps.forEach((s) => { s.classList.remove("reveal"); s.classList.remove("is-running"); });
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      finish();
      return;
    }
    playBtn.disabled = true;
    playBtn.textContent = "▶ Playing";
    playBtn.classList.remove("replay-again");
    execPhase.textContent = "Routing & planning…";
    updateTimeline(0, true);
    const start = performance.now();
    const duration = measured ? measuredDuration * 1000 / playbackSpeed : 120 + steps.length * 600;
    const tick = (now) => {
      const elapsed = now - start;
      const progress = Math.max(0, Math.min(1, elapsed / duration));
      if (measured) {
        const recordedTime = Math.min(measuredDuration, elapsed * playbackSpeed / 1000);
        if (recordedTime >= routeEnd) routing.classList.add("reveal");
        let activeToolIdx = -1;
        c.tool_chain.forEach((t, idx) => {
          if (recordedTime >= t.started_s) {
            tools[idx].classList.add("reveal");
            const running = recordedTime < t.finished_s;
            tools[idx].classList.toggle("is-running", running);
            if (running) activeToolIdx = idx;
          }
        });
        if (recordedTime >= answerAvailable) ans.classList.add("reveal");

        if (recordedTime < routeEnd) {
          execPhase.textContent = "Routing & planning…";
        } else if (activeToolIdx >= 0) {
          execPhase.textContent = `Running tool ${activeToolIdx + 1} / ${tools.length}: ${c.tool_chain[activeToolIdx].name}`;
        } else if (recordedTime < answerAvailable) {
          execPhase.textContent = "Synthesizing grounded answer…";
        } else {
          execPhase.textContent = `Completed · ${answerPhase}`;
        }
      } else {
        const count = elapsed < 120 ? 0 : Math.min(steps.length, Math.floor((elapsed - 120) / 600) + 1);
        for (let i = 0; i < count; i++) steps[i].classList.add("reveal");
        execPhase.textContent = count === steps.length ? `Completed · ${answerPhase}` : count > 1 ? `Tool ${count - 1} / ${tools.length}` : "Routing & planning…";
      }
      updateTimeline(progress, true);
      if (elapsed >= duration) { finish(); return; }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
  }
  playBtn.addEventListener("click", play);

  card.appendChild(foot);
  card._play = play;
  card._stop = stop;
  return card;
}

/* ---------- demo board: single frame + case selector ---------- */
function buildDemoBoard(cases) {
  const board = document.getElementById("demo-board");
  board.innerHTML = "";
  const tabs = el("div", "case-tabs");
  const stage = el("div", "case-stage");
  board.appendChild(tabs);
  board.appendChild(stage);

  let current = -1, currentCard = null, autoplay = null;
  function select(i) {
    if (i === current) return;
    if (currentCard) currentCard._stop();
    if (autoplay !== null) clearTimeout(autoplay);
    current = i;
    [...tabs.children].forEach((t, j) => t.classList.toggle("active", j === i));
    stage.innerHTML = "";
    const card = buildReplayCard(cases[i]);
    currentCard = card;
    stage.appendChild(card);
    autoplay = setTimeout(() => {
      autoplay = null;
      if (currentCard === card) card._play();
    }, 60);
  }

  cases.forEach((c, i) => {
    const tab = el("button", "case-tab");
    tab.innerHTML =
      `<div class="ct-top"><span class="ct-idx">${i + 1}</span><span class="ct-ds">${esc(c.dataset)} · ${esc(c.modality)}</span></div>
       <div class="ct-title">${esc(c.title)}</div>`;
    tab.addEventListener("click", () => select(i));
    tabs.appendChild(tab);
  });

  select(0);
}

/* ===================== proactive monitoring timeline ===================== */
const RHYTHM_COLOR = { N: "#3fb27f", NonAF: "#3fb27f", AF: "#e0533d", Other: "#b9c3cc", Unknown: "#e1e7ec" };

function buildProactive(d) {
  const host = document.getElementById("proactive");
  host.innerHTML = "";
  const windows = d.windows || [];
  if (!windows.length) {
    host.appendChild(el("p", "loading", "No recorded windows are available."));
    return;
  }

  const n = windows.length;
  const windowSec = d.window_sec || 10;
  const duration = d.summary.duration_s || n * windowSec;
  const source = d.source || {};
  const llmDisabled = source.llm_enabled === false || ["disabled", "off", "none"].includes(source.llm_mode);
  const llmEnabled = source.llm_enabled === true || ["live", "enabled"].includes(source.llm_mode);
  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const finite = (v) => typeof v === "number" && Number.isFinite(v);
  const number = (v, digits = 0) => finite(v) ? v.toFixed(digits) : "—";
  const percent = (v) => finite(v) ? `${Math.round(v * 100)}%` : "—";
  const time = (sec) => `${Math.floor(sec / 60).toString().padStart(2, "0")}:${Math.floor(sec % 60).toString().padStart(2, "0")}`;
  const ns = "http://www.w3.org/2000/svg";
  const mk = (tag, attrs = {}) => {
    const node = document.createElementNS(ns, tag);
    Object.entries(attrs).forEach(([key, value]) => node.setAttribute(key, value));
    return node;
  };

  const heading = el("div", "mon-heading");
  const headingText = el("div");
  headingText.appendChild(el("div", "mon-eyebrow", source.mode === "new-local-run" ? "Local execution · saved signal and decisions" : "Recorded signal · synchronized evidence"));
  headingText.appendChild(el("h4", "mon-title", "Inside an ECG monitoring run"));
  headingText.appendChild(el("div", "mon-record-id", esc(`${d.dataset || "ECG"} · record ${d.patient_id || "—"} · segment ${d.segment_id || "—"}`)));
  heading.appendChild(headingText);
  const screeningName = ["rr-ecgfounder", "rr-ecgfounder-llm"].includes(source.screening_group) ? "RR OR ECGFounder" : source.screening_model || "Recorded screening";
  const judgeMode = llmDisabled ? "LLM judge off" : llmEnabled ? "LLM judge on" : "saved outputs";
  heading.appendChild(el("span", "mon-mode", esc(`${screeningName} · ${judgeMode}`)));
  host.appendChild(heading);

  const controls = el("div", "mon-controls");
  const playBtn = el("button", "play-btn", "▶ Play replay");
  playBtn.type = "button";
  const previous = el("button", "mon-step-btn", "←");
  previous.type = "button";
  previous.setAttribute("aria-label", "Previous analysis window");
  const next = el("button", "mon-step-btn", "→");
  next.type = "button";
  next.setAttribute("aria-label", "Next analysis window");
  const speedLabel = el("label", "mon-speed");
  speedLabel.appendChild(el("span", null, "Replay speed"));
  const speed = el("select");
  speed.setAttribute("aria-label", "Replay speed relative to recorded time");
  [5, 10, 25, 50, 100].forEach((value) => {
    const option = el("option", null, `${value}×`);
    option.value = value;
    option.selected = value === 25;
    speed.appendChild(option);
  });
  speedLabel.appendChild(speed);
  controls.append(playBtn, previous, next, speedLabel);
  host.appendChild(controls);

  const seekRow = el("div", "mon-seek-row");
  const positionText = el("div", "mon-position");
  const windowText = el("span", "mon-window-count");
  seekRow.append(positionText, windowText);
  host.appendChild(seekRow);
  const seek = el("input", "mon-seek");
  seek.type = "range";
  seek.min = 0;
  seek.max = n - 1;
  seek.step = 1;
  seek.value = 0;
  seek.setAttribute("aria-label", "Select a recorded 10-second analysis window");
  host.appendChild(seek);

  const waveform = el("div", "ecg-panel");
  const waveHead = el("div", "ecg-head");
  const waveTitle = el("span", "ecg-title", "Raw ECG");
  waveHead.appendChild(waveTitle);
  const waveRange = el("span", "ecg-range");
  waveHead.appendChild(waveRange);
  waveform.appendChild(waveHead);
  const plotRow = el("div", "ecg-plot-row");
  const amplitude = el("div", "ecg-amplitude");
  const upper = el("span"), lower = el("span");
  amplitude.append(upper, lower);
  const plot = el("div", "ecg-plot");
  const waveSvg = mk("svg", { viewBox: "0 0 1000 180", preserveAspectRatio: "none", role: "img", "aria-label": "Recorded ECG waveform for the selected analysis window" });
  const wavePath = mk("path", { fill: "none", stroke: "#0a6d6d", "stroke-width": 1.7, "vector-effect": "non-scaling-stroke" });
  waveSvg.appendChild(wavePath);
  plot.appendChild(waveSvg);
  const missingWave = el("div", "ecg-missing", "No waveform was exported for this recorded window.");
  plot.appendChild(missingWave);
  plotRow.append(amplitude, plot);
  waveform.appendChild(plotRow);
  const waveAxis = el("div", "ecg-time-axis");
  for (let i = 0; i <= 5; i++) {
    const tick = el("span");
    tick.style.left = `${i / 5 * 100}%`;
    waveAxis.appendChild(tick);
  }
  waveform.appendChild(waveAxis);
  const waveMeta = el("div", "ecg-meta");
  waveform.appendChild(waveMeta);
  waveform.appendChild(el("p", "ecg-caption", "Each frame shows the complete selected analysis window. Samples come directly from the recording, without filtering or smoothing. Frames are separate windows, not a continuous ECG sweep."));
  host.appendChild(waveform);

  const evidence = el("div", "mon-evidence");
  const metrics = {};
  const metricFields = [["hr_bpm", "Heart rate", "bpm"], ["sqi", "Signal quality", "SQI · 0–1"], ["af_score", "ECGFounder AF score", "AF model probability"], ["afl_score", "ECGFounder AFL score", "Atrial flutter model probability"]]
    .filter(([field]) => windows.some((w) => finite(w[field])));
  metricFields.forEach(([field, label, detail]) => {
    const tile = el("div", "mon-metric");
    tile.appendChild(el("div", "mon-metric-label", label));
    metrics[field] = el("div", "mon-metric-value", "—");
    tile.append(metrics[field], el("div", "mon-metric-detail", detail));
    evidence.appendChild(tile);
  });
  evidence.style.setProperty("--metric-count", Math.max(1, metricFields.length));
  evidence.hidden = metricFields.length === 0;
  host.appendChild(evidence);
  if (metrics.af_score || metrics.afl_score) {
    host.appendChild(el("p", "mon-score-note", "AF and AFL scores are ECGFounder probabilities. The recorded rhythm screen combines RR evidence with AF/AFL screening and confirmation; these scores are not final-decision probabilities."));
  }

  const decision = el("div", "mon-decision");
  const decisionHead = el("div", "mon-decision-head");
  decisionHead.appendChild(el("span", "mon-decision-label", "Recorded window result"));
  const rhythm = el("span", "mon-rhythm");
  decisionHead.appendChild(rhythm);
  decision.appendChild(decisionHead);
  const availableAt = el("div", "mon-available-at");
  const intervention = el("div", "mon-intervention");
  const finalUrgency = el("span", "mon-final-urgency");
  const ruleText = el("div", "mon-rule-text");
  const reason = el("p", "mon-reason");
  decision.append(availableAt, intervention, finalUrgency, ruleText, reason);
  host.appendChild(decision);

  const judgePanel = el("div", "mon-judge");
  const judgeHead = el("div", "mon-judge-head");
  judgeHead.appendChild(el("span", "mon-decision-label", "LLM judge · recorded output"));
  const judgeStatus = el("span", "mon-judge-status");
  judgeHead.appendChild(judgeStatus);
  judgePanel.appendChild(judgeHead);
  const judgeSummary = el("p", "mon-judge-summary");
  const judgeDetails = el("div", "mon-judge-details");
  const judgeUrgency = el("div", "mon-judge-urgency");
  const judgeReason = el("p", "mon-judge-reason");
  const judgeAdvice = el("p", "mon-judge-advice");
  const judgeCitations = el("div", "mon-judge-citations");
  judgeDetails.append(judgeUrgency, judgeReason, judgeAdvice, judgeCitations);
  judgePanel.append(judgeSummary, judgeDetails);
  host.appendChild(judgePanel);

  const overview = el("div", "mon-overview");
  overview.appendChild(el("div", "mon-overview-title", "Whole-record overview"));
  const legend = el("div", "legend");
  [["N", "N reference / NonAF screen"], ["AF", "AF"], ["Other", "Other / noise"], ["Unknown", "Unknown / unlabeled"]].forEach(([key, label]) => {
    legend.appendChild(el("span", null, `<i style="background:${RHYTHM_COLOR[key]}"></i>${esc(label)}`));
  });
  overview.appendChild(legend);
  const timelineWrap = el("div", "mon-svg-wrap");
  const W = 960, padL = 118, padR = 12, innerW = W - padL - padR;
  const bw = innerW / n;
  const xOf = (index) => padL + index * bw;
  const timeline = mk("svg", { viewBox: `0 0 ${W} 144`, role: "img", "aria-label": "Comparison of reference rhythm, recorded screening output and recorded alerts across the whole record" });
  [["truth", "Reference rhythm", 18], ["pred", "Rhythm screen", 53]].forEach(([field, label, y]) => {
    const title = mk("text", { x: 0, y: y + 15, "font-size": 12, fill: "#5d6b7a" });
    title.textContent = label;
    timeline.appendChild(title);
    windows.forEach((w, i) => {
      const cell = mk("rect", { x: xOf(i), y, width: bw + 0.15, height: 23, fill: RHYTHM_COLOR[w[field]] || RHYTHM_COLOR.Unknown });
      const tooltip = mk("title");
      tooltip.textContent = `${time(w.t)} · ${label}: ${w[field] || "Unknown"}`;
      cell.appendChild(tooltip);
      timeline.appendChild(cell);
    });
  });
  const actionTitle = mk("text", { x: 0, y: 102, "font-size": 12, fill: "#5d6b7a" });
  actionTitle.textContent = "Recorded alerts";
  timeline.appendChild(actionTitle);
  timeline.appendChild(mk("line", { x1: padL, x2: W - padR, y1: 98, y2: 98, stroke: "#e6ebf0" }));
  windows.forEach((w, i) => {
    if (w.intervene !== true) return;
    const at = finite(w.available_at_s) ? w.available_at_s : w.t + windowSec;
    const marker = mk("circle", { cx: padL + at / duration * innerW, cy: 98, r: 3, fill: "#8b46c9" });
    const tooltip = mk("title");
    tooltip.textContent = `${time(at)} · recorded alert, after this analysis window completed`;
    marker.appendChild(tooltip);
    timeline.appendChild(marker);
  });
  for (let j = 0; j <= 5; j++) {
    const x = padL + j * innerW / 5;
    const tick = mk("text", { x, y: 133, "text-anchor": j === 0 ? "start" : j === 5 ? "end" : "middle", "font-size": 11, fill: "#8b97a4" });
    tick.textContent = time(j * duration / 5);
    timeline.appendChild(tick);
  }
  const cursor = mk("rect", { x: padL, y: 11, width: Math.max(bw, 4), height: 100, fill: "#0e8a8a", "fill-opacity": 0.1, stroke: "#0a6d6d", "stroke-width": 1.4 });
  timeline.appendChild(cursor);
  timelineWrap.appendChild(timeline);
  overview.appendChild(timelineWrap);
  overview.appendChild(el("p", "mon-overview-note", "Reference labels are shown for comparison. Screening outputs and alerts become available after each analysis window ends. Purple dots mark recorded software alerts."));
  host.appendChild(overview);

  const stats = el("div", "mon-stats");
  const actionCount = windows.filter((w) => w.intervene === true).length;
  const hasAlertRecords = windows.some((w) => typeof w.intervene === "boolean");
  const afCount = windows.filter((w) => w.truth === "AF").length;
  [[`${(duration / 60).toFixed(1)} min`, "recorded ECG"], [String(n), "analysis windows"], [`${Math.round(afCount / n * 100)}%`, "reference AF windows"], [hasAlertRecords ? String(actionCount) : "—", "recorded alerts"]].forEach(([value, label]) => {
    const stat = el("div", "mon-stat");
    stat.append(el("div", "n", value), el("div", "l", label));
    stats.appendChild(stat);
  });
  host.appendChild(stats);
  if (source.description) host.appendChild(el("p", "mon-provenance", esc(source.description)));
  if (llmDisabled) {
    host.appendChild(el("p", "mon-provenance", "LLM judge disabled in this run. Final reasons are recorded screening and rule outputs."));
  }
  if (d.note) host.appendChild(el("div", "mon-note", esc(d.note)));

  let selected = -1, position = 0, raf = null, lastFrame = null;
  function showWindow(index) {
    const w = windows[index];
    selected = index;
    seek.value = index;
    seek.setAttribute("aria-valuetext", `Window ${index + 1} of ${n}, ${time(w.t)} to ${time(w.t + windowSec)}`);
    positionText.textContent = `${time(w.t)}–${time(w.t + windowSec)}`;
    windowText.textContent = `Window ${index + 1} / ${n} · ${windowSec}s analysis`;
    previous.disabled = index === 0;
    next.disabled = index === n - 1;
    cursor.setAttribute("x", Math.min(W - padR - Math.max(bw, 4), xOf(index)));
    metricFields.forEach(([field]) => {
      metrics[field].textContent = field === "sqi" ? number(w[field], 2) : field === "hr_bpm" ? number(w[field]) : percent(w[field]);
    });
    rhythm.textContent = `Rhythm screen: ${w.pred || "—"}`;
    rhythm.dataset.rhythm = w.pred || "Unknown";
    const at = finite(w.available_at_s) ? w.available_at_s : w.t + windowSec;
    availableAt.textContent = `Results available at ${time(at)}, after the ${windowSec}s window ends.`;
    intervention.textContent = w.intervene === true ? "● Recorded alert" : w.intervene === false ? "No alert recorded in this window" : "Alert record not exported";
    intervention.classList.toggle("has-intervention", w.intervene === true);
    finalUrgency.textContent = `Final recorded urgency: ${typeof w.urgency === "string" && w.urgency ? w.urgency : "—"}`;
    const rules = Array.isArray(w.rules) ? w.rules.map((rule) => typeof rule === "string" ? rule : rule && (rule.name || rule.id) || "").filter(Boolean) : [];
    ruleText.textContent = rules.length ? `Triggered rules: ${rules.join(" · ")}` : Array.isArray(w.rules) ? "No triggered rules recorded." : "Rule details not exported.";
    reason.textContent = typeof w.reason === "string" && w.reason ? `Final recorded reason: ${w.reason}` : "No final explanation was recorded for this window.";

    const judge = w.judge;
    const hasJudge = judge && typeof judge === "object";
    const hasJudgeText = hasJudge && (judge.reason || judge.advice || (Array.isArray(judge.cited_sections) && judge.cited_sections.length));
    const called = hasJudge && ((finite(judge.attempt_count) && judge.attempt_count > 0) || hasJudgeText || judge.valid === false);
    judgeDetails.hidden = true;
    judgeStatus.dataset.state = "idle";
    if (llmDisabled) {
      judgeStatus.textContent = "Disabled";
      judgeSummary.textContent = "No LLM judgment was requested in this run.";
    } else if (!hasJudge) {
      judgeStatus.textContent = "Not exported";
      judgeSummary.textContent = "No judge output was exported for this window.";
    } else if (!called) {
      judgeStatus.textContent = "No call recorded";
      judgeSummary.textContent = "No LLM call is recorded for this window. The final alert record is shown separately above.";
    } else if (judge.valid === false) {
      judgeStatus.textContent = "No valid response";
      judgeStatus.dataset.state = "invalid";
      judgeSummary.textContent = `No valid judgment was recorded${judge.error_type ? ` (${judge.error_type})` : ""}. This is not a negative judgment.`;
    } else {
      judgeStatus.textContent = judge.intervene === true ? "Intervention recommended" : judge.intervene === false ? "No intervention recommended" : "Recommendation not exported";
      judgeStatus.dataset.state = judge.intervene === true ? "intervene" : "valid";
      judgeSummary.textContent = "Recorded judge recommendation, separate from the final alert emission.";
      judgeDetails.hidden = false;
      judgeUrgency.textContent = `Judge urgency: ${typeof judge.urgency === "string" && judge.urgency ? judge.urgency : "—"}`;
      judgeReason.textContent = typeof judge.reason === "string" && judge.reason ? `Reason: ${judge.reason}` : "No explanatory text recorded.";
      judgeAdvice.textContent = typeof judge.advice === "string" && judge.advice ? `Advice: ${judge.advice}` : "No advice text recorded.";
      const citations = Array.isArray(judge.cited_sections) ? judge.cited_sections.map((citation) => {
        if (typeof citation === "string") return citation;
        if (!citation || typeof citation !== "object") return "";
        return [citation.guideline_id, citation.section_id].filter((part) => typeof part === "string" && part).join(" · ");
      }).filter(Boolean) : [];
      judgeCitations.textContent = citations.length ? `Recorded guideline sections: ${citations.join("; ")}` : Array.isArray(judge.cited_sections) ? "No guideline sections were cited." : "Guideline sections were not exported.";
    }
    if (w.judge_cached === true && called) {
      const origin = windows[w.judge_source_window_i];
      judgeStatus.textContent = `Reused · ${judgeStatus.textContent}`;
      judgeSummary.textContent = origin
        ? `Cached judgment from ${time(origin.t)}–${time(origin.available_at_s)} reused for this window. Its text can refer to that earlier window and its monitoring history.`
        : "The pipeline reused a cached judgment for this window. Its text can refer to earlier evidence.";
    }

    const signal = w.signal || {};
    const samples = Array.isArray(signal.samples) ? signal.samples : [];
    const valid = samples.filter(finite);
    const available = valid.length > 1 && finite(signal.fs) && signal.fs > 0;
    missingWave.hidden = available;
    waveSvg.style.visibility = available ? "visible" : "hidden";
    if (available) {
      const min = Math.min(...valid), max = Math.max(...valid);
      const span = Math.max(max - min, 0.01), low = min - span * 0.12, high = max + span * 0.12;
      const commands = [];
      let startPath = true;
      samples.forEach((value, i) => {
        if (!finite(value)) { startPath = true; return; }
        const x = i / samples.length * 1000;
        const y = 180 - (value - low) / (high - low) * 180;
        commands.push(`${startPath ? "M" : "L"}${x},${y.toFixed(2)}`);
        startPath = false;
      });
      wavePath.setAttribute("d", commands.join(" "));
      upper.textContent = high.toFixed(2);
      lower.textContent = low.toFixed(2);
      const start = finite(signal.start_s) ? signal.start_s : w.t;
      const signalDuration = samples.length / signal.fs;
      waveTitle.textContent = `Raw ECG · ${signalDuration}s analysis window`;
      waveRange.textContent = `${start}–${start + signalDuration}s`;
      waveMeta.textContent = `Raw samples · ${signal.fs} Hz display · ${signal.unit || "amplitude units"} · amplitude auto-scaled per window`;
      [...waveAxis.children].forEach((label, i) => { label.textContent = `${(start + signalDuration * i / 5).toFixed(0)}s`; });
    } else {
      upper.textContent = "—";
      lower.textContent = "—";
      waveTitle.textContent = "Raw ECG";
      waveRange.textContent = "No exported excerpt";
      waveMeta.textContent = "Only recorded values are shown; missing values appear as —.";
      [...waveAxis.children].forEach((label) => { label.textContent = ""; });
    }
    if (!reducedMotion && waveform.animate) waveform.animate([{ opacity: 0.65 }, { opacity: 1 }], { duration: 160 });
  }
  function pause() {
    if (raf !== null) cancelAnimationFrame(raf);
    raf = null;
    lastFrame = null;
    playBtn.textContent = selected === n - 1 ? "↻ Replay monitor" : "▶ Play replay";
    playBtn.setAttribute("aria-pressed", "false");
  }
  function step(now) {
    if (lastFrame !== null) position += (now - lastFrame) / 1000 * Number(speed.value) / windowSec;
    lastFrame = now;
    const index = Math.min(n - 1, Math.floor(position));
    if (index !== selected) showWindow(index);
    if (position >= n) { pause(); return; }
    raf = requestAnimationFrame(step);
  }
  playBtn.addEventListener("click", () => {
    if (raf !== null) { pause(); return; }
    if (selected === n - 1) { position = 0; showWindow(0); }
    lastFrame = null;
    playBtn.textContent = "Ⅱ Pause";
    playBtn.setAttribute("aria-pressed", "true");
    raf = requestAnimationFrame(step);
  });
  function seekTo(index) {
    pause();
    position = Math.max(0, Math.min(n - 1, index));
    showWindow(position);
    playBtn.textContent = position === n - 1 ? "↻ Replay monitor" : "▶ Play replay";
  }
  seek.addEventListener("input", () => seekTo(Number(seek.value)));
  previous.addEventListener("click", () => seekTo(selected - 1));
  next.addEventListener("click", () => seekTo(selected + 1));
  document.addEventListener("visibilitychange", () => { if (document.hidden) pause(); });
  showWindow(0);
}

/* ---------- bibtex copy ---------- */
function wireCopy() {
  const btn = document.getElementById("copy-bib");
  if (!btn) return;
  btn.addEventListener("click", async () => {
    const txt = document.getElementById("bibtex-block").textContent;
    try {
      await navigator.clipboard.writeText(txt);
      btn.textContent = "Copied!"; btn.classList.add("copied");
      setTimeout(() => { btn.textContent = "Copy"; btn.classList.remove("copied"); }, 1600);
    } catch (e) { /* ignore */ }
  });
}

function wireInternalScroll() {
  document.querySelectorAll('a[href^="#"]').forEach((link) => {
    link.addEventListener("click", (event) => {
      const hash = link.getAttribute("href");
      if (!hash || hash === "#") return;
      const target = document.querySelector(hash);
      if (!target) return;

      event.preventDefault();
      target.scrollIntoView({ behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "start" });
      history.replaceState(null, "", window.location.pathname + window.location.search);
    });
  });
}

/* ---------- load + orchestrate ---------- */
async function loadCase(file) {
  const r = await fetch(TRACE_ROOT + file);
  if (!r.ok) throw new Error("fetch " + file + " → " + r.status);
  return r.json();
}

async function main() {
  wireInternalScroll();
  wireCopy();

  let index;
  try {
    index = await (await fetch(TRACE_ROOT + "index.json")).json();
  } catch (e) {
    document.getElementById("demo-board").innerHTML =
      `<div class="loading">Could not load demo traces. Serve this folder over HTTP (e.g. <code>python -m http.server</code>).</div>`;
    return;
  }

  const order = [
    "reactive_icentia11k_af",
    "reactive_af_ppg_ecg_af",
    "reactive_ppg_dalia_hr_trend",
    "reactive_wesad_stress",
  ];
  async function loadReactive() {
    const cases = await Promise.all(order.map(async (id) => {
      const entry = index.cases.find((item) => item.id === id);
      if (!entry) return null;
      try { return await loadCase(entry.file); } catch (e) { return null; }
    }));
    const available = cases.filter(Boolean);
    if (available.length) buildDemoBoard(available);
    else document.getElementById("demo-board").textContent = "Could not load the recorded question-answering cases.";
  }
  async function loadProactive() {
    for (const id of ["proactive_local_ecg", "proactive_af_onset"]) {
      const entry = index.cases.find((item) => item.id === id);
      if (!entry) continue;
      try {
        buildProactive(await loadCase(entry.file));
        return;
      } catch (e) { /* try the next recorded run */ }
    }
    document.getElementById("proactive").textContent = "Could not load the recorded monitoring run.";
  }
  await Promise.all([loadReactive(), loadProactive()]);
}

document.addEventListener("DOMContentLoaded", main);
