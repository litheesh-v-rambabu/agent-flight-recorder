/* Agent Flight Recorder dashboard: no build step, no external dependencies. */
"use strict";
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const api = async (path, opts) => {
  const r = await fetch(path, opts && opts.body ? { method: "POST", headers: { "content-type": "application/json" }, ...opts } : opts);
  if (!r.ok) throw new Error(`${path}: ${r.status}`);
  return r.json();
};
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmt = (n, d = 0) => (n == null || isNaN(n) ? "–" : Number(n).toLocaleString(undefined, { maximumFractionDigits: d, minimumFractionDigits: d }));
const pct = (x, d = 1) => (x == null ? "–" : (100 * x).toFixed(d) + "%");
const compact = (n) => (n >= 1e6 ? (n / 1e6).toFixed(1) + "M" : n >= 1e3 ? (n / 1e3).toFixed(1) + "k" : fmt(n));
const timeStr = (t) => new Date(t * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const PALETTE = ["#ff7a1a", "#4fc3ff", "#c38bff", "#3ddc97", "#ffcf4a", "#ff5470", "#5ee7df", "#f78fb3", "#a3e635", "#60a5fa",
  "#fb923c", "#e879f9", "#34d399", "#fbbf24", "#93c5fd", "#fca5a5", "#86efac", "#d8b4fe"];
const clusterColor = (id) => (id < 0 ? "#4b5363" : PALETTE[id % PALETTE.length]);
const state = { runs: [], selected: null, analysis: null, versions: [], feedTimes: [], highlightCluster: null, reports: [] };

function toast(msg) {
  const t = $("#toast"); t.textContent = msg; t.classList.add("show");
  clearTimeout(toast.h); toast.h = setTimeout(() => t.classList.remove("show"), 2600);
}
function riskBar(score) {
  if (score == null) return '<span class="muted">–</span>';
  const c = score >= 0.5 ? css("--bad") : score >= 0.25 ? css("--warn") : css("--ok");
  return `<span class="risk"><i style="width:${Math.max(4, score * 100)}%;background:${c}"></i></span><span class="mono">${score.toFixed(2)}</span>`;
}
function flagPill(r) {
  if (r.detected_failure == null) return '<span class="pill">pending</span>';
  return r.detected_failure ? '<span class="pill bad">FLAGGED</span>' : '<span class="pill ok">clean</span>';
}

/* ---------- canvas helpers ---------- */
function setupCanvas(cv) {
  const dpr = window.devicePixelRatio || 1;
  const w = cv.clientWidth, h = Number(cv.getAttribute("height"));
  cv.width = w * dpr; cv.height = h * dpr; cv.style.height = h + "px";
  const ctx = cv.getContext("2d"); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

/* ---------- tabs ---------- */
$$(".tab").forEach((b) => b.addEventListener("click", () => showTab(b.dataset.tab)));
function showTab(name) {
  $$(".tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  $$(".panel").forEach((p) => p.classList.toggle("active", p.id === "tab-" + name));
  location.hash = name;
  if (name === "failures") loadAnalysis();
  if (name === "regression") loadRegression();
  if (name === "runs") renderRuns();
  if (name === "live") drawTimeseries();
}

/* ---------- LIVE ---------- */
async function loadStats() {
  const s = await api("/api/stats");
  const t = s.totals;
  const failRate = t.analyzed ? t.detected_failures / t.analyzed : null;
  $("#kpis").innerHTML = [
    ["Runs recorded", compact(t.runs), `${t.tasks} tasks`, true],
    ["Spans", compact(t.spans), `${fmt(t.spans / Math.max(1, t.runs), 1)} per run`],
    ["Detected failures", fmt(t.detected_failures), `${pct(failRate)} of analysed runs`, true],
    ["Tokens", compact(t.tokens), `${compact(t.tokens / Math.max(1, t.runs))} per run`],
    ["Est. cost", "$" + fmt(t.cost, 2), "simulated pricing"],
    ["Mean run time", fmt(t.avg_duration, 2) + "s", `${t.errored} crashed runs`],
  ].map(([k, v, s, hot]) => `<div class="kpi ${hot ? "hot" : ""}"><div class="k">${k}</div><div class="v">${v}</div><div class="s">${s}</div></div>`).join("");
  const maxRate = Math.max(0.01, ...s.by_version.map((v) => v.detected_failures / v.runs));
  $("#versions").innerHTML = s.by_version.map((v) => {
    const rate = v.detected_failures / v.runs;
    return `<div class="bar-row"><span class="name"><span class="pill ver">${esc(v.version)}</span></span>
      <div class="track"><div class="fill ${rate > 0.2 ? "bad" : rate < 0.12 ? "ok" : ""}" style="width:${(rate / maxRate) * 100}%"></div></div>
      <span class="num">${pct(rate)} · ${fmt(v.runs)} runs</span></div>`;
  }).join("") || '<div class="empty">No runs yet.</div>';
  const maxCalls = Math.max(1, ...s.tools.map((x) => x.calls));
  $("#tools").innerHTML = s.tools.slice(0, 10).map((x) => {
    const er = x.errors / x.calls;
    return `<div class="bar-row"><span class="name">${esc(x.name)}</span>
      <div class="track"><div class="fill ${er > 0.1 ? "bad" : ""}" style="width:${(x.calls / maxCalls) * 100}%"></div></div>
      <span class="num">${x.calls} · <span style="color:${er > 0.1 ? css("--bad") : "inherit"}">${pct(er, 0)}</span> · ${fmt(x.avg_ms)}ms</span></div>`;
  }).join("");
  state.versions = s.by_version.map((v) => v.version);
}

let tsData = [];
async function loadTimeseries() { tsData = await api("/api/timeseries?buckets=60"); drawTimeseries(); }
function drawTimeseries() {
  const cv = $("#ts-chart"); if (!cv.offsetParent) return;
  const { ctx, w, h } = setupCanvas(cv);
  ctx.clearRect(0, 0, w, h);
  if (!tsData.length) { ctx.fillStyle = css("--muted"); ctx.fillText("waiting for runs…", 12, 20); return; }
  const pad = { l: 36, r: 36, t: 12, b: 24 };
  const W = w - pad.l - pad.r, H = h - pad.t - pad.b;
  const maxRuns = Math.max(...tsData.map((d) => d.runs));
  const bw = W / tsData.length;
  ctx.strokeStyle = "#1f2631"; ctx.lineWidth = 1; ctx.fillStyle = css("--muted"); ctx.font = "11px " + css("--mono");
  for (let i = 0; i <= 4; i++) {
    const y = pad.t + (H * i) / 4; ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(pad.l + W, y); ctx.stroke();
    ctx.fillText(Math.round(maxRuns * (1 - i / 4)), 4, y + 4);
    ctx.fillText(Math.round(40 * (1 - i / 4)) + "%", pad.l + W + 4, y + 4);
  }
  tsData.forEach((d, i) => {
    const x = pad.l + i * bw, bh = (d.runs / maxRuns) * H, fh = (d.failures / maxRuns) * H;
    ctx.fillStyle = "rgba(79,195,255,.28)"; ctx.fillRect(x + 1, pad.t + H - bh, bw - 2, bh);
    ctx.fillStyle = "rgba(255,84,112,.75)"; ctx.fillRect(x + 1, pad.t + H - fh, bw - 2, fh);
  });
  ctx.beginPath(); ctx.strokeStyle = css("--accent"); ctx.lineWidth = 2;
  tsData.forEach((d, i) => {
    const r = d.runs ? Math.min(0.4, d.failures / d.runs) : 0;
    const x = pad.l + i * bw + bw / 2, y = pad.t + H - (r / 0.4) * H;
    i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
  });
  ctx.stroke();
  ctx.fillStyle = css("--muted");
  [0, Math.floor(tsData.length / 2), tsData.length - 1].forEach((i) => ctx.fillText(timeStr(tsData[i].t), pad.l + i * bw - 20, h - 6));
  $("#ts-note").innerHTML = `<span style="color:#4fc3ff">■</span> runs <span style="color:${css("--bad")}">■</span> flagged <span style="color:${css("--accent")}">━</span> failure rate`;
}

function feedItem(r, isNew) {
  const div = document.createElement("div");
  div.className = "feed-item" + (isNew ? " new" : "");
  div.innerHTML = `<span class="t">${timeStr(r.started_at)}</span>
    <div><div><b class="mono">${esc(r.task_id)}</b> <span class="pill ver">${esc(r.agent_version)}</span> <span class="muted">${r.n_spans} spans · ${compact(r.total_tokens)} tok</span></div>
    <div class="ans">${esc(r.final_output || "(no answer)")}</div></div>
    ${r.status === "error" ? '<span class="pill bad">CRASH</span>' : flagPill(r)}`;
  div.onclick = () => { showTab("runs"); selectRun(r.run_id); };
  return div;
}
function pushFeed(r, isNew = true) {
  const feed = $("#feed");
  feed.prepend(feedItem(r, isNew));
  while (feed.children.length > 60) feed.lastChild.remove();
}

/* ---------- live stream ---------- */
function connectStream() {
  const es = new EventSource("/api/stream");
  es.addEventListener("hello", () => { $("#live-dot").classList.add("on"); $("#live-text").textContent = "live"; });
  es.addEventListener("run", (e) => {
    const r = JSON.parse(e.data);
    pushFeed(r);
    state.runs.unshift(r);
    if (state.runs.length > 2000) state.runs.pop();
    state.feedTimes.push(Date.now());
    if ($("#tab-runs").classList.contains("active")) renderRuns();
    scheduleRefresh();
  });
  es.addEventListener("analysis", (e) => {
    const d = JSON.parse(e.data);
    $("#btn-analyze").disabled = false;
    toast(d.status === "done" ? "Analysis finished" : "Analysis failed: " + d.error);
    loadAnalysis(true); loadStats(); loadRuns();
  });
  es.addEventListener("gate", (e) => {
    const d = JSON.parse(e.data);
    $("#btn-gate").disabled = false; $("#gate-status").textContent = "";
    toast(d.status === "done" ? "Release gate finished" : "Gate failed: " + d.error);
    loadRegression(true);
  });
  es.onerror = () => { $("#live-dot").classList.remove("on"); $("#live-text").textContent = "reconnecting…"; };
}
let refreshTimer = null;
function scheduleRefresh() {
  if (refreshTimer) return;
  refreshTimer = setTimeout(async () => { refreshTimer = null; await Promise.all([loadStats(), loadTimeseries()]); }, 2500);
}
setInterval(() => {
  const now = Date.now();
  state.feedTimes = state.feedTimes.filter((t) => now - t < 60000);
  $("#feed-rate").textContent = `${state.feedTimes.length} runs/min`;
}, 1000);

/* ---------- RUNS ---------- */
async function loadRuns() {
  state.runs = await api("/api/runs?limit=1500");
  const sel = $("#run-version"), cur = sel.value;
  const vs = [...new Set(state.runs.map((r) => r.agent_version))];
  sel.innerHTML = '<option value="">all versions</option>' + vs.map((v) => `<option ${v === cur ? "selected" : ""}>${esc(v)}</option>`).join("");
  renderRuns();
  if (!$("#feed").children.length) state.runs.slice(0, 25).reverse().forEach((r) => pushFeed(r, false));
}
["#run-search", "#run-version", "#run-flag"].forEach((s) => $(s).addEventListener("input", renderRuns));
function renderRuns() {
  const q = $("#run-search").value.toLowerCase(), v = $("#run-version").value, f = $("#run-flag").value;
  const rows = state.runs.filter((r) => (!v || r.agent_version === v) && (f === "" || String(r.detected_failure ?? "") === f) &&
    (!q || `${r.run_id} ${r.task_id} ${r.final_output} ${r.cluster_label}`.toLowerCase().includes(q)));
  $("#run-count").textContent = `${rows.length} runs`;
  $("#runs-body").innerHTML = rows.slice(0, 400).map((r) => `<tr data-id="${r.run_id}" class="${r.run_id === state.selected ? "sel" : ""}">
    <td class="mono">${r.run_id.slice(0, 8)}</td><td class="mono">${esc(r.task_id)}</td><td><span class="pill ver">${esc(r.agent_version)}</span></td>
    <td>${r.n_spans}</td><td>${compact(r.total_tokens)}</td><td>${fmt(r.duration_s, 1)}s</td>
    <td>${r.status === "error" ? '<span class="pill bad">crash</span>' : riskBar(r.failure_score)}</td></tr>`).join("");
  $$("#runs-body tr").forEach((tr) => (tr.onclick = () => selectRun(tr.dataset.id)));
}

async function selectRun(id) {
  state.selected = id;
  $$("#runs-body tr").forEach((tr) => tr.classList.toggle("sel", tr.dataset.id === id));
  const d = await api("/api/runs/" + id);
  const { run, spans, detection: det, label } = d;
  const t0 = run.started_at, t1 = Math.max(run.ended_at || t0, ...spans.map((s) => s.ended_at || s.started_at));
  const span = Math.max(1e-3, t1 - t0);
  const depth = {}; spans.forEach((s) => (depth[s.span_id] = s.parent_id && depth[s.parent_id] != null ? depth[s.parent_id] + 1 : 0));
  const hits = (det && det.rule_hits) || [];
  const meta = run.metadata || {};
  $("#run-detail").innerHTML = `
    <div class="rd-head"><div>
      <h2 class="mono">${esc(run.task_id)} <span class="muted">${esc(run.run_id)}</span></h2>
      <p class="rd-q">${esc(run.task_input)}</p></div>
      <div style="text-align:right"><span class="pill ver">${esc(run.agent_version)}</span><br><br>${det ? flagPill({ detected_failure: det.is_failure }) : ""}</div></div>
    <div class="kv"><span class="pill">${spans.length} spans</span><span class="pill">${fmt(run.total_tokens)} tokens</span>
      <span class="pill">$${fmt(run.total_cost_usd, 4)}</span><span class="pill">${fmt(span, 2)}s</span>
      ${det ? `<span class="pill">risk ${det.score.toFixed(2)}</span><span class="pill">judge ${det.judge_score?.toFixed(2) ?? "–"}</span>` : ""}
      ${det && det.cluster_label ? `<span class="pill"><span class="swatch" style="background:${clusterColor(det.cluster_id)}"></span>${esc(det.cluster_label)}</span>` : ""}</div>
    <div class="answers"><div><b>Agent answer</b>${esc(run.final_output || "(none)")}</div><div><b>Expected</b>${esc(run.expected_output || "–")}</div></div>
    ${hits.length || det?.judge_reason ? `<div class="findings">${hits.map((h) => `<span class="pill ${h.severity >= 0.5 ? "bad" : "warn"}" title="${esc(h.detail)}">${esc(h.rule)} · ${h.severity}</span>`).join("")}
      ${det?.judge_reason ? `<span class="pill" title="LLM-as-judge">judge: ${esc(det.judge_reason)}</span>` : ""}</div>` : ""}
    <div class="card-h" style="margin:14px 0 4px"><h3>Flight timeline</h3><span class="muted"><span class="swatch k-agent"></span>agent <span class="swatch k-llm"></span>llm <span class="swatch k-tool"></span>tool</span></div>
    <div class="waterfall">${spans.map((s, i) => {
      const l = ((s.started_at - t0) / span) * 100, wd = (((s.ended_at || s.started_at) - s.started_at) / span) * 100;
      const k = ["llm", "tool", "agent"].includes(s.kind) ? s.kind : "other";
      return `<div class="wf-row" data-i="${i}"><div class="wf-name" style="padding-left:${depth[s.span_id] * 12}px"><span class="k k-${k}"></span>${esc(s.name)}${s.status === "error" ? ' <span style="color:var(--bad)">✗</span>' : ""}</div>
        <div class="wf-track"><div class="wf-bar k-${k} ${s.status === "error" ? "err" : ""}" style="left:${l}%;width:${Math.max(0.4, wd)}%"></div></div></div>`;
    }).join("")}</div>
    <div class="inspector" id="inspector"><span class="muted">Click a span to inspect its inputs and outputs.</span></div>
    <div class="labelbar"><span class="muted">Your label:</span>
      <button class="btn sm" data-l="1">✗ Failure</button><button class="btn sm" data-l="0">✓ Correct</button>
      <span class="muted">${label ? `labelled ${label.is_failure ? "failure" : "correct"} by ${esc(label.labeler)}` : "not labelled"}</span>
      <span class="muted" style="margin-left:auto">${meta.ground_truth_failure ? `simulator truth: <b style="color:var(--bad)">${esc(meta.ground_truth_failure)}</b>` : meta.simulated ? "simulator truth: ok" : ""}</span></div>`;
  $$(".wf-row").forEach((row) => (row.onclick = () => {
    $$(".wf-row").forEach((r) => r.classList.remove("sel")); row.classList.add("sel");
    const s = spans[row.dataset.i];
    $("#inspector").innerHTML = `<div class="kv"><span class="pill">${esc(s.kind)}</span><b class="mono">${esc(s.name)}</b>
      <span class="pill">${fmt(((s.ended_at || s.started_at) - s.started_at) * 1000)} ms</span>
      ${s.model ? `<span class="pill">${esc(s.model)}</span><span class="pill">${s.prompt_tokens}+${s.completion_tokens} tok</span>` : ""}
      ${s.status === "error" ? `<span class="pill bad">${esc(s.error)}</span>` : '<span class="pill ok">ok</span>'}</div>
      <b class="muted">input</b><pre>${esc(JSON.stringify(s.input, null, 2))}</pre>
      <b class="muted">output</b><pre>${esc(typeof s.output === "string" ? s.output : JSON.stringify(s.output, null, 2))}</pre>`;
  }));
  $$(".labelbar button").forEach((b) => (b.onclick = async () => {
    await api(`/api/runs/${id}/label`, { body: JSON.stringify({ is_failure: b.dataset.l === "1" }) });
    toast("Label saved. Re-run analysis to update precision and recall."); selectRun(id);
  }));
}

/* ---------- FAILURES ---------- */
async function loadAnalysis(force) {
  if (state.analysis && !force) { drawMap(); return; }
  const a = await api("/api/analysis");
  if (!a.available) { $("#analysis-meta").textContent = "No analysis yet. Run one to detect and cluster failures."; return; }
  state.analysis = a;
  const m = a.meta;
  $("#analysis-meta").textContent = `${m.n_runs} runs · ${m.n_flagged} flagged · judge=${m.judge} · embedder=${m.embedder} · ${m.reducer} + ${m.clusterer} · ${m.n_clusters} clusters · ${m.seconds}s`;
  renderEval(a.evaluation); renderClusters(a.clusters); renderRules(a.rule_counts); drawMap();
}
function renderEval(ev) {
  if (!ev || !ev.n_labeled) { $("#eval").innerHTML = '<div class="empty">Label some runs to measure precision and recall.</div>'; return; }
  const c = ev.combined;
  $("#eval-note").textContent = `vs ${ev.n_labeled} labelled runs (${ev.n_labeled_failures} failures)`;
  const ab = ev.ablation || {};
  const cats = Object.entries(ev.recall_by_category || {}).sort((a, b) => b[1].total - a[1].total);
  $("#eval").innerHTML = `
    <div class="metrics"><div class="metric"><div class="v" style="color:var(--ok)">${c.precision.toFixed(2)}</div><div class="k">precision</div></div>
      <div class="metric"><div class="v" style="color:var(--accent2)">${c.recall.toFixed(2)}</div><div class="k">recall</div></div>
      <div class="metric"><div class="v">${c.f1.toFixed(2)}</div><div class="k">F1</div></div></div>
    <div class="confusion"><div class="h"></div><div class="h">labelled failure</div><div class="h">labelled ok</div>
      <div class="h">flagged</div><div class="tp">${c.tp} TP</div><div class="fp">${c.fp} FP</div>
      <div class="h">not flagged</div><div class="fn">${c.fn} FN</div><div class="tn">${c.tn} TN</div></div>
    <h3 class="muted" style="margin:6px 0">Ablation: what each signal adds</h3>
    ${Object.entries(ab).map(([k, r]) => `<div class="bar-row"><span class="name">${k.replace(/_/g, " ")}</span>
      <div class="track"><div class="fill" style="width:${r.f1 * 100}%"></div></div><span class="num">P ${r.precision.toFixed(2)} · R ${r.recall.toFixed(2)}</span></div>`).join("")}
    <h3 class="muted" style="margin:14px 0 6px">Recall by failure type</h3>
    ${cats.map(([k, r]) => `<div class="bar-row"><span class="name">${esc(k)}</span>
      <div class="track"><div class="fill ${r.recall < 0.5 ? "bad" : r.recall >= 0.9 ? "ok" : ""}" style="width:${r.recall * 100}%"></div></div>
      <span class="num">${r.caught}/${r.total}</span></div>`).join("")}`;
}
function renderClusters(cls) {
  $("#clusters").innerHTML = cls.map((c) => `<div class="cl" data-id="${c.cluster_id}">
    <div class="h"><span><span class="swatch" style="background:${clusterColor(c.cluster_id)}"></span><b class="mono">#${c.cluster_id}</b></span>
    <span class="pill ${c.failure_rate > 0.5 ? "bad" : c.failure_rate > 0.1 ? "warn" : "ok"}">${pct(c.failure_rate, 0)} flagged</span></div>
    <div class="lbl">${esc(c.label)}</div><div class="muted">${c.size} runs</div></div>`).join("");
  $$(".cl").forEach((el) => (el.onclick = () => {
    const id = Number(el.dataset.id);
    state.highlightCluster = state.highlightCluster === id ? null : id; drawMap();
    const c = cls.find((x) => x.cluster_id === id);
    if (c && c.example_runs?.length && state.highlightCluster != null) toast(`Cluster #${id}: click a point on the map to open a run`);
  }));
  $("#map-legend").innerHTML = cls.filter((c) => c.cluster_id >= 0).slice(0, 14).map((c) =>
    `<span data-id="${c.cluster_id}"><i style="background:${clusterColor(c.cluster_id)}"></i>#${c.cluster_id} ${esc(c.label.split(" · ")[0])}</span>`).join("");
  $$("#map-legend span").forEach((el) => (el.onclick = () => { const id = Number(el.dataset.id); state.highlightCluster = state.highlightCluster === id ? null : id; drawMap(); }));
}
function renderRules(rc) {
  const max = Math.max(1, ...rc.map((r) => r.n));
  $("#rules").innerHTML = rc.map((r) => `<div class="bar-row"><span class="name">${esc(r.rule)}</span>
    <div class="track"><div class="fill" style="width:${(r.n / max) * 100}%"></div></div><span class="num">${r.n}</span></div>`).join("");
}
let mapPts = [];
function drawMap() {
  const a = state.analysis, cv = $("#map"); if (!a || !cv.offsetParent) return;
  const { ctx, w, h } = setupCanvas(cv);
  const pts = a.points.filter((p) => p.x != null);
  const xs = pts.map((p) => p.x), ys = pts.map((p) => p.y);
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const pad = 16;
  const sx = (x) => pad + ((x - x0) / (x1 - x0 || 1)) * (w - 2 * pad), sy = (y) => pad + ((y1 - y) / (y1 - y0 || 1)) * (h - 2 * pad);
  ctx.fillStyle = "#0e1116"; ctx.fillRect(0, 0, w, h);
  ctx.strokeStyle = "#171c24";
  for (let i = 1; i < 8; i++) { ctx.beginPath(); ctx.moveTo((w * i) / 8, 0); ctx.lineTo((w * i) / 8, h); ctx.stroke(); ctx.beginPath(); ctx.moveTo(0, (h * i) / 8); ctx.lineTo(w, (h * i) / 8); ctx.stroke(); }
  const hl = state.highlightCluster;
  mapPts = pts.map((p) => ({ ...p, px: sx(p.x), py: sy(p.y) }));
  const order = [...mapPts].sort((a, b) => a.is_failure - b.is_failure);
  for (const p of order) {
    const dim = hl != null && p.cluster_id !== hl;
    ctx.globalAlpha = dim ? 0.08 : p.is_failure ? 0.95 : 0.45;
    ctx.fillStyle = clusterColor(p.cluster_id);
    ctx.beginPath(); ctx.arc(p.px, p.py, p.is_failure ? 4.2 : 2.6, 0, Math.PI * 2); ctx.fill();
    if (p.is_failure && !dim) { ctx.strokeStyle = "#fff"; ctx.globalAlpha = 0.6; ctx.lineWidth = 0.8; ctx.stroke(); }
  }
  ctx.globalAlpha = 1;
}
$("#map").addEventListener("mousemove", (e) => {
  const r = e.target.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
  const p = nearest(x, y);
  e.target.title = p ? `${p.task_id} · ${p.agent_version} · cluster #${p.cluster_id} ${p.cluster_label}\nrisk ${p.score.toFixed(2)}${p.label != null ? " · labelled " + (p.label ? "failure" : "ok") : ""}` : "";
  e.target.style.cursor = p ? "pointer" : "default";
});
$("#map").addEventListener("click", (e) => {
  const r = e.target.getBoundingClientRect(), p = nearest(e.clientX - r.left, e.clientY - r.top);
  if (p) { showTab("runs"); selectRun(p.run_id); }
});
function nearest(x, y) {
  let best = null, bd = 64;
  for (const p of mapPts) { const d = (p.px - x) ** 2 + (p.py - y) ** 2; if (d < bd && (state.highlightCluster == null || p.cluster_id === state.highlightCluster)) { bd = d; best = p; } }
  return best;
}
$("#btn-analyze").onclick = async () => {
  $("#btn-analyze").disabled = true; toast("Analysing traces: rules, judge, embeddings, UMAP, HDBSCAN…");
  await api("/api/analyze", { method: "POST" });
};

/* ---------- REGRESSION ---------- */
async function loadRegression(force) {
  if (!state.versions.length || force) state.versions = await api("/api/versions");
  const fill = (sel, pick) => { const cur = sel.value || pick; sel.innerHTML = state.versions.map((v) => `<option ${v === cur ? "selected" : ""}>${esc(v)}</option>`).join(""); };
  fill($("#gate-base"), state.versions[Math.max(0, state.versions.length - 2)]);
  fill($("#gate-cand"), state.versions[state.versions.length - 1]);
  const [reports, cases] = await Promise.all([api("/api/regression/reports"), api("/api/regression/cases")]);
  state.reports = reports;
  if (reports.length) renderReport(reports[0]); else $("#gate-report").innerHTML = '<div class="card empty">No gate runs yet.</div>';
  $("#gate-history").innerHTML = reports.map((r, i) => `<div class="hist-row" data-i="${i}"><span class="pill ${r.verdict === "PASS" ? "ok" : r.verdict === "WARN" ? "warn" : "bad"}">${r.verdict}</span>
    <span><b class="mono">${esc(r.baseline)} → ${esc(r.candidate)}</b> <span class="muted">${(r.delta * 100).toFixed(1)} pts · p=${r.mcnemar.p_value.toPrecision(2)}</span></span>
    <span class="muted">${timeStr(r.created_at)}</span></div>`).join("") || '<div class="muted">none yet</div>';
  $$(".hist-row").forEach((el) => (el.onclick = () => renderReport(state.reports[el.dataset.i])));
  $("#case-count").textContent = `${cases.length} cases built from failed traces`;
  $("#cases").innerHTML = cases.slice(0, 200).map((c) => `<div class="case"><b class="mono">${esc(c.case_id)}</b> <span class="pill">${esc(c.category)}</span>
    <span class="muted mono">from run ${esc(c.source_run.slice(0, 8))}</span><div>${esc(c.task_input)}</div>
    <div class="a">${c.assertions.map((a) => `<span class="pill">${esc(a.type)}</span>`).join("")}</div></div>`).join("");
}
function renderReport(r) {
  const b = r.baseline_pass, c = r.candidate_pass;
  const lo = Math.max(0, Math.min(b.low, c.low) - 0.08), hi = Math.min(1, Math.max(b.high, c.high) + 0.05);
  const X = (v) => ((v - lo) / (hi - lo)) * 100;
  const gateAt = b.rate - r.policy.max_drop;
  const ciRow = (name, s, col) => `<div class="ci-row"><span class="pill ver">${esc(name)}</span>
    <div class="ci-track"><div class="ci-band" style="left:${X(s.low)}%;width:${X(s.high) - X(s.low)}%;background:${col}"></div>
      <div class="ci-pt" style="left:${X(s.rate)}%;background:${col}"></div>
      ${name === r.candidate && gateAt > lo ? `<div class="ci-gate" style="left:${X(gateAt)}%"><span>gate ${pct(gateAt, 0)}</span></div>` : ""}</div>
    <span class="num">${pct(s.rate)} [${pct(s.low, 0)}, ${pct(s.high, 0)}]</span></div>`;
  const ct = r.contingency;
  const maxAbs = Math.max(0.05, ...r.categories.map((x) => Math.abs(x.delta)));
  $("#gate-report").innerHTML = `<div class="verdict">
    <div class="badge ${r.verdict}"><span class="muted">RELEASE GATE</span><span class="big">${r.verdict}</span>
      <span class="why">${esc(r.reason)}</span><span class="muted" style="margin-top:8px">${esc(r.baseline)} → ${esc(r.candidate)} · ${r.n_cases} cases × ${r.trials} trials</span></div>
    <div class="card"><div class="card-h"><h3>Pass rate with 95% Wilson intervals</h3><span class="muted">dashed line = largest allowed drop (${pct(r.policy.max_drop, 0)})</span></div>
      ${ciRow(r.baseline, b, css("--llm"))}${ciRow(r.candidate, c, r.verdict === "BLOCK" ? css("--bad") : css("--ok"))}
      <div class="stats-grid">
        <div class="metric"><div class="v" style="color:${r.delta < 0 ? css("--bad") : css("--ok")}">${(r.delta * 100).toFixed(1)}</div><div class="k">Δ points</div></div>
        <div class="metric"><div class="v" style="font-size:18px">${(r.delta_ci[0] * 100).toFixed(1)} … ${(r.delta_ci[1] * 100).toFixed(1)}</div><div class="k">Δ 95% CI (Newcombe)</div></div>
        <div class="metric"><div class="v" style="font-size:22px">${r.mcnemar.p_value < 1e-4 ? r.mcnemar.p_value.toExponential(1) : r.mcnemar.p_value.toFixed(4)}</div><div class="k">McNemar p (${esc(r.mcnemar.method)})</div></div>
        <div class="metric"><div class="v">${ct.regressed}/${ct.fixed}</div><div class="k">regressed / fixed</div></div></div></div></div>
    <div class="grid two"><div class="card"><div class="card-h"><h3>Paired outcomes (McNemar)</h3><span class="muted">same case, same seed, both versions</span></div>
      <div class="mcn"><div class="h"></div><div class="h">${esc(r.candidate)} pass</div><div class="h">${esc(r.candidate)} fail</div>
        <div class="h">${esc(r.baseline)} pass</div><div>${ct.both_pass}</div><div class="b">${ct.regressed} regressed</div>
        <div class="h">${esc(r.baseline)} fail</div><div class="c">${ct.fixed} fixed</div><div>${ct.both_fail}</div></div>
      <p class="muted">Only the discordant cells carry signal: McNemar asks whether "regressed" outweighs "fixed" by more than chance.</p></div>
    <div class="card"><div class="card-h"><h3>Pass-rate change by failure category</h3></div>
      ${r.categories.slice(0, 14).map((x) => `<div class="cat-row"><span class="mono">${esc(x.category)}</span>
        <div class="delta-track"><div class="delta-bar" style="${x.delta < 0 ? `right:50%;width:${(Math.abs(x.delta) / maxAbs) * 50}%;background:var(--bad)` : `left:50%;width:${(x.delta / maxAbs) * 50}%;background:var(--ok)`}"></div></div>
        <span class="num">${(x.delta * 100).toFixed(0)} pts</span></div>`).join("")}</div></div>`;
}
$("#btn-gate").onclick = async () => {
  const baseline = $("#gate-base").value, candidate = $("#gate-cand").value, trials = Number($("#gate-trials").value || 3);
  if (baseline === candidate) return toast("Pick two different versions");
  $("#btn-gate").disabled = true; $("#gate-status").textContent = `replaying the suite on ${baseline} and ${candidate}…`;
  await api("/api/regression/gate", { body: JSON.stringify({ baseline, candidate, trials }) });
};

/* ---------- boot ---------- */
window.addEventListener("resize", () => { drawTimeseries(); drawMap(); });
(async function boot() {
  await Promise.all([loadStats(), loadTimeseries(), loadRuns()]);
  connectStream();
  const tab = location.hash.slice(1);
  if (["runs", "failures", "regression"].includes(tab)) showTab(tab);
})();
