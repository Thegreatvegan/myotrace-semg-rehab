// MyoTrace frontend: plain JS, no build step.
const $ = (s) => document.querySelector(s);
const NS = "http://www.w3.org/2000/svg";
// Okabe-Ito colour-blind-safe palette
const GCOL = { 1: "#999999", 2: "#E69F00", 3: "#56B4E9", 4: "#009E73", 5: "#CC79A7", 6: "#0072B2" };
const INK = "#1b2430", MUTED = "#5f6b7a", GRID = "#e6e9ed", ACC = "#1f4e79", WARN = "#b7791f", BAD = "#a8261b", GOOD = "#256a3a";
const SHORT = { 1: "Rest", 2: "Fist", 3: "Flex", 4: "Ext", 5: "Rad", 6: "Uln" };
let META = null, PID = null, SERIES = 1, uploads = [];
const fmt = (v, d = 1) => (v == null || isNaN(v) ? "—" : Number(v).toFixed(d));
const pct = (v, d = 1) => fmt(v * 100, d) + "%";
const sgn = (v, d = 0) => (v > 0 ? "+" : "") + fmt(v, d);

async function api(path, opts) {
  const r = await fetch(path, opts);
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
  return r.json();
}
function svg(tag, attrs = {}, parent) {
  const el = document.createElementNS(NS, tag);
  for (const k in attrs) el.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(el);
  return el;
}

// ---------------------------------------------------------------- tabs
document.querySelectorAll("nav button").forEach((b) =>
  b.addEventListener("click", () => {
    document.querySelectorAll("nav button").forEach((x) => x.classList.toggle("active", x === b));
    document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.id === b.dataset.tab));
    if (b.dataset.tab === "progress") loadProgress();
  })
);

const showTab = (t) => document.querySelector(`nav button[data-tab="${t}"]`).click();

// ---------------------------------------------------------------- init
async function init() {
  META = await api("/api/meta");
  fillPatients();
  renderValidation();
  PID = $("#patient").value;
  loadReport();
}
function fillPatients() {
  const sel = $("#patient");
  sel.innerHTML = "";
  const og = document.createElement("optgroup");
  og.label = "Demo patients (held out of training)";
  META.patients.forEach((p) => og.appendChild(new Option(p.label, p.id)));
  sel.appendChild(og);
  if (uploads.length) {
    const ou = document.createElement("optgroup");
    ou.label = "Uploaded";
    uploads.forEach((u) => ou.appendChild(new Option(u.label, u.id)));
    sel.appendChild(ou);
  }
  if (PID) sel.value = PID;
}
$("#patient").onchange = (e) => { PID = e.target.value; SERIES = 1; $("#series").value = "1"; stopStream(); showTab("report"); loadReport(); progLoaded = null; };
$("#series").onchange = (e) => { SERIES = +e.target.value; stopStream(); loadReport(); };
$("#upload").onchange = async (e) => {
  const fd = new FormData();
  [...e.target.files].forEach((f) => fd.append("files", f));
  try {
    const r = await api("/api/upload", { method: "POST", body: fd });
    uploads.push({ id: r.id, label: `${r.names.join(" + ")} (${r.sessions} session${r.sessions > 1 ? "s" : ""})`, sessions: r.sessions });
    PID = r.id; SERIES = 1; $("#series").value = "1";
    fillPatients(); showTab("report"); progLoaded = null; loadReport();
  } catch (err) { alert("Upload failed: " + err.message); }
  e.target.value = "";
};

// ---------------------------------------------------------------- report
// ---------------------------------------------------------------- live analysis log
// Each line is a real pipeline stage streamed from /ws/analyze; the server holds every stage
// for a minimum time so it stays readable, then sends the finished report.
let aws = null, runId = 0;
const ICON_SPIN = `<span class="ic spin"></span>`;
const ICON_OK = `<svg class="ic chk" viewBox="0 0 16 16"><path d="M3 8.5l3.2 3L13 4.5" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
const numify = (t) => t.replace(/(~?\d[\d.,]*\s?(?:%|ms|s|kHz|Hz)?)(?![\w])/g, '<span class="num">$1</span>');

function logLine(list, id, status, text, final) {
  let li = list.querySelector(`[data-id="${id}"]`);
  if (!li) { li = document.createElement("li"); li.dataset.id = id; list.appendChild(li); }
  li.className = status + (final ? " final" : "");
  li.innerHTML = (status === "done" ? ICON_OK : ICON_SPIN) + `<span>${numify(text)}</span>`;
}
function finishAnalysis(r, my) {
  if (my !== runId) return;
  if (aws) { aws.onclose = null; aws.close(); aws = null; }
  $("#alogcopy").innerHTML = $("#alog").innerHTML;
  $("#alogcopy").querySelectorAll(".spin").forEach((e) => e.remove());
  const panel = $("#analysis");
  panel.classList.add("leaving");
  setTimeout(() => {
    if (my !== runId) return;
    panel.hidden = true; panel.classList.remove("leaving");
    const body = $("#reportbody");
    body.hidden = false; body.classList.remove("entering"); void body.offsetWidth; body.classList.add("entering");
    renderReport(r);
  }, 380);
}
async function skipAnalysis(my) {
  if (aws) { aws.onclose = null; aws.close(); aws = null; }
  try { finishAnalysis(await api(`/api/report/${PID}/${SERIES}`), my); }
  catch (e) { $("#atitle").textContent = "Analysis failed: " + e.message; }
}
function loadReport() {
  const my = ++runId;
  if (aws) { aws.onclose = null; aws.close(); aws = null; }
  $("#reportbody").hidden = true;
  const panel = $("#analysis");
  panel.hidden = false; panel.classList.remove("leaving");
  const opt = $("#patient").selectedOptions[0];
  $("#atitle").textContent = `Analysing ${opt ? opt.value.replace(/^U.*/, "uploaded recording") : PID}, session ${SERIES}`;
  $("#alog").innerHTML = ""; $("#abarfill").style.width = "0";
  $("#askip").onclick = (e) => { e.preventDefault(); skipAnalysis(my); };
  const proto = location.protocol === "https:" ? "wss" : "ws";
  aws = new WebSocket(`${proto}://${location.host}/ws/analyze/${PID}/${SERIES}`);
  aws.onmessage = (ev) => {
    if (my !== runId) return;
    const m = JSON.parse(ev.data);
    if (m.type === "step") {
      logLine($("#alog"), m.id, m.status, m.text, m.id === "ready");
      $("#abarfill").style.width = `${Math.max(4, m.progress * 100)}%`;
    } else if (m.type === "report") {
      aws.onclose = null;
      $("#logmeta").textContent = `· ${$("#alog").children.length} stages`;
      setTimeout(() => finishAnalysis(m.report, my), 450);
    } else if (m.type === "error") {
      $("#atitle").textContent = m.text;
    }
  };
  aws.onclose = () => { if (my === runId && aws) { aws = null; skipAnalysis(my); } }; // connection dropped: fall back to HTTP
}

function renderReport(r) {
  if (r.mode !== "scored") return renderDecodeOnly(r);
  const below = r.gestures.filter((g) => g.z < -1).length;
  const fat = r.gestures.filter((g) => g.fatigue).length;
  const syn = r.gestures.reduce((a, g) => a + g.synergy, 0) / r.gestures.length;
  const normOverall = Object.values(META.norms).reduce((a, n) => a + n.mean, 0) / 6;
  $("#kpis").innerHTML = [
    kpi("Motor Control Index", fmt(r.overall_score, 0), `reference ${fmt(normOverall, 0)} · 0–100`, r.overall_score < normOverall - 10 ? "var(--warn)" : null),
    kpi("Window decode accuracy", pct(r.window_accuracy, 0), `${r.n_windows} windows · ${fmt(r.duration_s, 0)} s`),
    kpi("Mean synergy similarity", fmt(syn, 2), "vs. cohort template", syn < 0.85 ? "var(--warn)" : null),
    kpi("Gestures below reference", `${below}/${r.gestures.length}`, "z < −1", below ? "var(--warn)" : null),
    kpi("Fatigue flags", fat, "RMS or MDF decline across attempts", fat ? "var(--warn)" : null),
  ].join("");
  renderSummary(r, normOverall);
  const opt = $("#patient").selectedOptions[0];
  $("#recbar").innerHTML = [
    ["Patient", opt ? opt.value : PID], ["Session", SERIES], ["Recording", `${fmt(r.duration_s, 0)} s · ${r.attempts.length} attempts`],
    ["Analysis windows", `${r.n_windows} × 200 ms`], ["Decoder", "Random Forest, 100 trees (WJARR 2024)"], ["Reference cohort", "n = 30 healthy adults"],
  ].map(([k, v]) => `<div>${k}<b>${v}</b></div>`).join("");
  $("#flags").innerHTML = r.flags.length
    ? r.flags.map((f) => `<li class="${/SD below|atypical/.test(f) ? "bad" : ""}">${f}</li>`).join("")
    : `<li class="ok">All gestures within the reference range; no fatigue markers detected.</li>`;
  $("#subs").innerHTML = r.substitutions.length
    ? r.substitutions.map((s) => `<div>${s.instructed}: decoded as <b>${s.decoded}</b> in ${pct(s.rate, 0)} of windows</div>`).join("")
    : "No systematic substitutions (≥ 10 %).";
  $("#cmimg").src = r.confusion_png;
  renderGestureTable(r);
  renderScoreChart(r);
  renderRadars(r);
  renderTimeline(r);
}
function renderSummary(r, ref) {
  const moves = r.gestures.filter((g) => g.gesture !== 1);
  const weak = moves.reduce((a, g) => (g.control_score < a.control_score ? g : a), moves[0]);
  const fat = r.gestures.filter((g) => g.fatigue);
  const comp = r.substitutions.find((s) => s.instructed !== "Rest");
  const card = (cls, q, a, e) => `<div class="sum ${cls}"><div class="q">${q}</div><div class="a">${a}</div><div class="e">${e}</div></div>`;
  $("#summary").innerHTML = [
    card(weak.z < -1 ? "bad" : "warn", "Weakest movement", `${weak.name}: <b>${fmt(weak.control_score, 0)}</b>/100`,
      `Healthy reference for this movement: ${fmt(weak.norm_mean, 0)}/100`),
    card(fat.length ? "warn" : "", "Fatigue detected", fat.length ? `<b>${fat.length}</b> movement${fat.length > 1 ? "s" : ""}` : "None",
      fat.length ? fat.map((g) => g.name).join(", ") + ": muscle signal weakened on the repeat attempt" : "Muscle signal held steady across repeat attempts"),
    card(comp ? "warn" : "", "Compensation", comp ? `${comp.instructed} produces <b>${comp.decoded.toLowerCase()}</b> in <b>${fmt(comp.rate * 100, 0)}%</b> of windows` : "None found",
      comp ? "The muscles recruited look like a different movement" : "Each movement uses its own muscle pattern"),
    card(r.overall_score < ref - 10 ? "warn" : "", "Overall motor control", `<b>${fmt(r.overall_score, 0)}</b> vs. healthy <b>${fmt(ref, 0)}</b>`,
      "0–100: how clearly each attempted movement shows up in the muscle signal"),
  ].join("");
}
function kpi(l, v, d, color) {
  return `<div class="kpi"><div class="l">${l}</div><div class="v" style="color:${color || "var(--text)"}">${v}</div><div class="d">${d}</div></div>`;
}
function renderDecodeOnly(r) {
  $("#summary").innerHTML = "";
  $("#kpis").innerHTML = kpi("Windows decoded", r.n_windows, "unlabelled upload") + kpi("Mean confidence", fmt(r.mean_confidence, 0) + "%", "max class probability");
  $("#flags").innerHTML = r.flags.map((f) => `<li>${f}</li>`).join("");
  $("#subs").innerHTML = Object.entries(r.decoded_counts).map(([k, v]) => `<div>${k}: ${v} windows</div>`).join("");
  ["#gtable", "#scorechart", "#radars", "#timeline"].forEach((s) => ($(s).innerHTML = ""));
  $("#cmimg").removeAttribute("src");
}
function renderGestureTable(r) {
  const rows = r.gestures.map((g) => {
    const zc = g.z < -2 ? "bad" : g.z < -1 ? "warn" : "ok";
    return `<tr>
      <td><span class="sw" style="background:${GCOL[g.gesture]};margin:0 6px 0 0"></span>${g.name}</td>
      <td><b>${fmt(g.control_score)}</b> <span class="muted">[${fmt(g.ci95[0], 0)}–${fmt(g.ci95[1], 0)}]</span></td>
      <td class="muted">${g.attempt_scores.map((s) => fmt(s, 0)).join(" · ")}</td>
      <td>${fmt(g.norm_mean, 0)} ± ${fmt(g.norm_sd, 0)}</td>
      <td><span class="pill ${zc}">${sgn(g.z, 2)}</span></td>
      <td>${fmt(g.percentile, 0)}</td>
      <td style="color:${g.gesture !== 1 && g.synergy < 0.85 ? "var(--warn)" : "inherit"}">${g.gesture === 1 ? '<span class="muted" title="baseline: no voluntary synergy">n/a</span>' : fmt(g.synergy, 3)}</td>
      <td style="color:${g.rms_change <= -0.15 ? "var(--warn)" : "inherit"}">${sgn(g.rms_change * 100)}%</td>
      <td style="color:${g.mdf_change <= -0.08 ? "var(--warn)" : "inherit"}">${sgn(g.mdf_change * 100)}%</td>
      <td>${g.fatigue ? '<span class="pill warn">Yes</span>' : '<span class="muted">No</span>'}</td>
      <td>${g.decoded_as}</td></tr>`;
  });
  $("#gtable").innerHTML = `<tr><th>Gesture</th><th>Control score [95% CI]</th><th>Per attempt</th><th>Reference μ ± σ</th><th>z</th><th>Pctl</th><th>Synergy</th><th>ΔRMS</th><th>ΔMDF</th><th>Fatigue</th><th>Decoded as</th></tr>` + rows.join("");
}
function renderScoreChart(r) {
  const s = $("#scorechart"); s.innerHTML = "";
  const L = 36, T = 10, W = 470, H = 200, n = r.gestures.length, bw = W / n;
  const y = (v) => T + H - (v / 100) * H;
  [0, 25, 50, 75, 100].forEach((v) => {
    svg("line", { x1: L, x2: L + W, y1: y(v), y2: y(v), stroke: GRID }, s);
    svg("text", { x: L - 6, y: y(v) + 3, "text-anchor": "end" }, s).textContent = v;
  });
  r.gestures.forEach((g, i) => {
    const cx = L + bw * i + bw / 2;
    svg("rect", { x: cx - bw * 0.36, width: bw * 0.72, y: y(Math.min(100, g.norm_mean + g.norm_sd)), height: Math.max(0, y(Math.max(0, g.norm_mean - g.norm_sd)) - y(Math.min(100, g.norm_mean + g.norm_sd))), fill: "rgba(95,107,122,.10)", stroke: "#8a94a1", "stroke-dasharray": "3 2" }, s);
    svg("line", { x1: cx - bw * 0.36, x2: cx + bw * 0.36, y1: y(g.norm_mean), y2: y(g.norm_mean), stroke: MUTED, "stroke-width": 1.5 }, s);
    svg("rect", { x: cx - bw * 0.14, width: bw * 0.28, y: y(g.control_score), height: H + T - y(g.control_score), fill: g.z < -1 ? WARN : ACC }, s);
    svg("line", { x1: cx, x2: cx, y1: y(g.ci95[0]), y2: y(g.ci95[1]), stroke: INK, "stroke-width": 1.5 }, s);
    [g.ci95[0], g.ci95[1]].forEach((v) => svg("line", { x1: cx - 4, x2: cx + 4, y1: y(v), y2: y(v), stroke: INK }, s));
    svg("text", { x: cx, y: T + H + 16, "text-anchor": "middle" }, s).textContent = SHORT[g.gesture];
    svg("text", { x: cx, y: T + H + 30, "text-anchor": "middle", fill: g.z < -1 ? WARN : MUTED }, s).textContent = "z " + sgn(g.z, 1);
  });
}
function radar(values, template, size = 120) {
  const s = document.createElementNS(NS, "svg");
  s.setAttribute("viewBox", `0 0 ${size} ${size}`);
  const c = size / 2, R = size / 2 - 14;
  const pt = (v, k) => [c + R * v * Math.sin((k / 8) * 2 * Math.PI), c - R * v * Math.cos((k / 8) * 2 * Math.PI)];
  [0.5, 1].forEach((f) => svg("polygon", { points: [...Array(8).keys()].map((k) => pt(f, k).join(",")).join(" "), fill: "none", stroke: GRID }, s));
  for (let k = 0; k < 8; k++) {
    const [x, y] = pt(1.13, k);
    svg("text", { x, y: y + 3, "text-anchor": "middle", "font-size": 8 }, s).textContent = k + 1;
  }
  const norm = (a) => { const m = Math.max(...a); return a.map((v) => v / (m || 1)); };
  svg("polygon", { points: norm(template).map((v, k) => pt(v, k).join(",")).join(" "), fill: "none", stroke: MUTED, "stroke-dasharray": "3 2" }, s);
  svg("polygon", { points: norm(values).map((v, k) => pt(v, k).join(",")).join(" "), fill: "rgba(31,78,121,.14)", stroke: ACC, "stroke-width": 1.5 }, s);
  return s;
}
function renderRadars(r) {
  const box = $("#radars"); box.innerHTML = "";
  r.gestures.forEach((g) => {
    const A = r.attempts.filter((a) => a.gesture === g.gesture);
    const mean = [...Array(8).keys()].map((k) => A.reduce((s, a) => s + a.channel_rms[k], 0) / A.length);
    const fig = document.createElement("figure");
    fig.appendChild(radar(mean, META_TEMPLATES[g.gesture] || mean));
    fig.insertAdjacentHTML("beforeend", `<figcaption>${g.name} · sim ${fmt(g.synergy, 2)}</figcaption>`);
    box.appendChild(fig);
  });
}
function renderTimeline(r) {
  $("#timeline").innerHTML = r.attempts.map((a) =>
    `<div class="tl" title="${SHORT[a.gesture]} attempt ${a.index} · t=${fmt(a.t_start)}–${fmt(a.t_end)} s · score ${fmt(a.control_score, 0)} · RMS ${fmt(a.rms, 1)} · MDF ${fmt(a.mdf, 0)} Hz"
      style="height:${Math.max(4, a.control_score)}%;background:${GCOL[a.gesture]}"><span>${SHORT[a.gesture]}</span></div>`).join("");
}

// ---------------------------------------------------------------- progress
let progLoaded = null;
async function loadProgress() {
  if (progLoaded === PID) return;
  const s = $("#progchart"); s.innerHTML = ""; $("#progtable").innerHTML = "<tr><td>Loading…</td></tr>";
  let p;
  try { p = await api(`/api/progress/${PID}`); }
  catch (e) { $("#progtable").innerHTML = `<tr><td>${e.message}</td></tr>`; return; }
  progLoaded = PID;
  const L = 36, T = 14, W = 660, H = 210, n = p.gestures.length, bw = W / n;
  const y = (v) => T + H - (v / 100) * H;
  [0, 25, 50, 75, 100].forEach((v) => {
    svg("line", { x1: L, x2: L + W, y1: y(v), y2: y(v), stroke: GRID }, s);
    svg("text", { x: L - 6, y: y(v) + 3, "text-anchor": "end" }, s).textContent = v;
  });
  p.gestures.forEach((g, i) => {
    const x0 = L + bw * i + bw * 0.2;
    svg("rect", { x: x0, width: bw * 0.28, y: y(g.s1), height: T + H - y(g.s1), fill: "#a9b4c2" }, s);
    svg("rect", { x: x0 + bw * 0.31, width: bw * 0.28, y: y(g.s2), height: T + H - y(g.s2), fill: ACC }, s);
    svg("text", { x: x0 + bw * 0.3, y: T + H + 16, "text-anchor": "middle" }, s).textContent = g.name;
    svg("text", { x: x0 + bw * 0.3, y: Math.min(y(g.s1), y(g.s2)) - 5, "text-anchor": "middle", fill: g.delta >= 0 ? ACC : BAD }, s).textContent = sgn(g.delta, 1);
  });
  $("#progtable").innerHTML = `<tr><th>Gesture</th><th>Session 1</th><th>Session 2</th><th>Δ score</th><th>Cliff's δ</th><th>Effect</th><th>p (MWU)</th></tr>` +
    p.gestures.map((g) => `<tr><td>${g.name}</td><td>${fmt(g.s1)}</td><td>${fmt(g.s2)}</td>
      <td style="color:${g.delta >= 0 ? "var(--good)" : "var(--bad)"}">${sgn(g.delta, 1)}</td><td>${sgn(g.cliffs_delta, 2)}</td>
      <td><span class="pill ${g.magnitude === "negligible" ? "ok" : g.delta >= 0 ? "ok" : "bad"}">${g.magnitude}</span></td>
      <td>${g.p < 0.001 ? "&lt;0.001" : fmt(g.p, 3)}</td></tr>`).join("") +
    `<tr><td><b>Motor Control Index</b></td><td>${fmt(p.overall_s1)}</td><td>${fmt(p.overall_s2)}</td><td><b>${sgn(p.overall_s2 - p.overall_s1, 1)}</b></td><td></td><td></td><td></td></tr>`;
}

// ---------------------------------------------------------------- validation
let META_TEMPLATES = {};
function renderValidation() {
  META_TEMPLATES = META.templates || {};
  const C = META.calibration;
  const tile = (cls, big, lab, how) => `<div class="${cls}"><div class="big">${big}</div><div class="lab">${lab}</div><div class="how">${how}</div></div>`;
  $("#accglance").innerHTML = [
    tile("inflated", "98.68%", "Published paper (WJARR 2024)", "Random split · same people in train and test"),
    tile("inflated", pct(META.random_split.accuracy), "Our replication", "Random 80/20 window split · same people in train and test"),
    tile("honest", pct(META.subject_heldout.accuracy), "New patients (held-out subjects)", `Trained on 30 people, tested on 6 never seen`),
    C ? tile("honest", pct(C["baseline+finetune"].accuracy), "New patients + 1-attempt calibration", "Patient performs each gesture once first; scored on their later attempts") : "",
  ].join("");
  if (C) {
    const row = (k, label, kept) => `<tr><td>${label}</td><td>${pct(C[k].accuracy)}</td><td>${fmt(C[k].macro_f1, 3)}</td><td>${sgn((C[k].accuracy - C.baseline.accuracy) * 100, 1)} pts</td><td>${kept}</td></tr>`;
    $("#calcard").innerHTML = `<h2>Per-patient calibration (held-out subjects)</h2>
      <div class="tablewrap"><table><tr><th>Method</th><th>Accuracy</th><th>Macro-F1</th><th>vs. before</th><th>Kept?</th></tr>
      ${row("baseline", "Before: no calibration", "reference")}
      ${row("rest_z", "Rest-baseline z-scoring (per channel and feature)", '<span class="pill warn">no, gain is noise</span>')}
      ${row("rest_logz", "Rest-baseline z-scoring on log features", '<span class="pill bad">no, worse</span>')}
      ${row("baseline+finetune", "<b>Fine-tune with the first attempt of each gesture</b>", '<span class="pill ok">yes</span>')}
      ${row("rest_z+finetune", "Rest z-scoring + fine-tune", '<span class="pill warn">no, not better than fine-tune alone</span>')}
      </table></div>
      <p class="note">Protocol: in each session, the patient's first attempt of every gesture is the calibration block; accuracy is measured only on their second attempts (${C._protocol.n_eval_windows} windows from subjects S${C._protocol.heldout.join(", S")}). Calibration windows are never scored. The uncalibrated "before" here (${pct(C.baseline.accuracy)}) is lower than the ${pct(META.subject_heldout.accuracy)} headline because it is measured on second attempts only. The calibrated decoder is validated offline; session reports still use the uncalibrated model, so they stay comparable with the reference cohort.</p>`;
  }
  const card = (title, m, sub) => `<div class="card"><h2>${title}</h2>
    <div class="metric">${pct(m.accuracy)} <small>accuracy [${pct(m.accuracy_ci95[0])}–${pct(m.accuracy_ci95[1])}]</small></div>
    <div class="muted">Macro-F1 ${fmt(m.macro_f1, 3)} [${fmt(m.macro_f1_ci95[0], 3)}–${fmt(m.macro_f1_ci95[1], 3)}] · ECE ${fmt(m.ece, 3)} · ${m.n_windows} windows</div>
    ${m.attempt_accuracy ? `<div class="muted">Attempt-level accuracy ${pct(m.attempt_accuracy)} (${m.n_attempts} attempts)</div>` : ""}
    <p class="note">${sub}</p></div>`;
  $("#valcards").innerHTML =
    card("Random 80/20 window split", META.random_split, "Same subjects in train and test, and overlapping windows can sit on both sides of the split. This estimates within-person performance.") +
    card("6 subjects never seen in training", META.subject_heldout, `Trained on 30 subjects, tested on S${META.heldout_subjects.join(", S")}. Generalisation gap: <b>${fmt(META.generalization_gap * 100)} points</b>.`);
  // reliability diagram
  const s = $("#reliab"), L = 40, T = 10, S = 240;
  const X = (v) => L + v * S, Y = (v) => T + S - v * S;
  svg("rect", { x: L, y: T, width: S, height: S, fill: "none", stroke: GRID }, s);
  svg("line", { x1: X(0), y1: Y(0), x2: X(1), y2: Y(1), stroke: MUTED, "stroke-dasharray": "4 3" }, s);
  [0, 0.5, 1].forEach((v) => { svg("text", { x: X(v), y: T + S + 14, "text-anchor": "middle" }, s).textContent = v; svg("text", { x: L - 6, y: Y(v) + 3, "text-anchor": "end" }, s).textContent = v; });
  svg("text", { x: L + S / 2, y: T + S + 30, "text-anchor": "middle" }, s).textContent = "predicted confidence";
  svg("text", { x: 10, y: T + S / 2, transform: `rotate(-90 10 ${T + S / 2})`, "text-anchor": "middle" }, s).textContent = "observed accuracy";
  const curve = META.subject_heldout.reliability;
  svg("polyline", { points: curve.map((c) => `${X(c[0])},${Y(c[1])}`).join(" "), fill: "none", stroke: ACC, "stroke-width": 2 }, s);
  curve.forEach((c) => svg("circle", { cx: X(c[0]), cy: Y(c[1]), r: 2 + Math.sqrt(c[2]) / 6, fill: ACC, opacity: 0.7 }, s));
  $("#ecenote").textContent = `Expected calibration error on unseen subjects: ${fmt(META.subject_heldout.ece, 3)}. A low ECE means the decoder's probabilities can be read as decodability, which is what justifies the 0–100 control score.`;
  // feature importance heatmap
  const fi = META.feature_importance, mx = Math.max(...Object.values(fi));
  let h = `<div class="fimp"><div></div>${[...Array(8).keys()].map((k) => `<div>ch${k + 1}</div>`).join("")}`;
  ["RMS", "WL", "ZCR"].forEach((f) => {
    h += `<div style="text-align:left">${f}</div>`;
    for (let k = 1; k <= 8; k++) { const v = fi[`${f}_ch${k}`]; h += `<div title="${f} ch${k}: ${v.toFixed(4)}" style="background:rgba(31,78,121,${(0.08 + 0.92 * v / mx).toFixed(2)});color:${v / mx > 0.55 ? "#fff" : "inherit"}">${(v * 100).toFixed(1)}</div>`; }
  });
  $("#fimp").innerHTML = h + "</div>";
  $("#persub").innerHTML = Object.entries(META.subject_heldout.per_subject_accuracy).map(([k, v]) =>
    `<div class="pb"><span>Subject S${String(k).padStart(2, "0")}</span><div class="bar"><i style="width:${v * 100}%;background:${v < 0.6 ? "var(--bad)" : "var(--accent)"}"></i></div><span class="n">${pct(v, 0)}</span></div>`).join("");
}

// ---------------------------------------------------------------- live playback
const canvas = $("#traces"), ctx = canvas.getContext("2d");
const BUF = 1250; // 5 s @ 250 Hz
let ws = null, bufs, labT, labP, rmsMax = 1e-9, agree = [0, 0], gain = 3;
function resetBuffers() {
  bufs = [...Array(8)].map(() => new Float32Array(BUF));
  labT = new Uint8Array(BUF); labP = new Uint8Array(BUF);
  agree = [0, 0]; rmsMax = 1e-9;
}
resetBuffers();
function push(raw, t, p) {
  const n = raw[0].length;
  for (let c = 0; c < 8; c++) { bufs[c].copyWithin(0, n); bufs[c].set(raw[c], BUF - n); }
  labT.copyWithin(0, n); labT.fill(t, BUF - n);
  labP.copyWithin(0, n); labP.fill(p, BUF - n);
}
function draw() {
  const W = canvas.width, H = canvas.height, lane = (H - 40) / 8;
  ctx.fillStyle = "#ffffff"; ctx.fillRect(0, 0, W, H);
  ctx.strokeStyle = "#eef0f3";
  for (let s = 0; s <= 5; s++) { const x = (s / 5) * W; ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H - 40); ctx.stroke(); }
  // shared auto-gain (keeps relative amplitude between electrodes visible)
  let gmax = 0;
  for (let c = 0; c < 8; c++) for (let i = 0; i < BUF; i += 3) gmax = Math.max(gmax, Math.abs(bufs[c][i]));
  gain = Math.max(gain * 0.97, gmax, 3);
  for (let c = 0; c < 8; c++) {
    const mid = lane * c + lane / 2;
    ctx.fillStyle = MUTED; ctx.font = "11px IBM Plex Sans"; ctx.fillText("ch" + (c + 1), 4, mid - lane / 2 + 12);
    ctx.strokeStyle = INK; ctx.lineWidth = 1; ctx.beginPath();
    const b = bufs[c];
    for (let i = 0; i < BUF; i++) {
      const x = (i / BUF) * W, y = mid - (b[i] / gain) * (lane / 2 - 2);
      i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
    }
    ctx.stroke();
  }
  // label strips: instructed (top) vs decoded (bottom)
  const y0 = H - 36;
  for (let i = 0; i < BUF; i += 5) {
    const x = (i / BUF) * W, w = (5 / BUF) * W + 0.5;
    if (labT[i]) { ctx.fillStyle = GCOL[labT[i]]; ctx.fillRect(x, y0, w, 12); }
    if (labP[i]) { ctx.fillStyle = GCOL[labP[i]]; ctx.globalAlpha = 0.85; ctx.fillRect(x, y0 + 16, w, 12); ctx.globalAlpha = 1; }
  }
  ctx.fillStyle = INK; ctx.font = "10px IBM Plex Sans";
  ctx.fillStyle = "#5f6b7a"; ctx.fillText("Instructed", W - 62, y0 + 9); ctx.fillText("Decoded", W - 62, y0 + 25);
}
draw();

function stopStream() {
  if (ws) { ws.onclose = null; ws.close(); ws = null; }
  $("#play").textContent = "Start playback";
}
$("#play").onclick = () => {
  if (ws) return stopStream();
  resetBuffers();
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/ws/stream/${PID}/${SERIES}?speed=${$("#speed").value}`);
  $("#play").textContent = "Stop playback";
  ws.onmessage = (ev) => {
    const m = JSON.parse(ev.data);
    if (m.type === "end") return stopStream();
    if (m.type !== "win") return;
    push(m.raw, m.true, m.pred);
    draw();
    $("#clock").textContent = `t = ${m.t.toFixed(1)} s`;
    $("#truelabel").textContent = m.true ? META.gestures[m.true] : "— (inter-trial pause)";
    if (m.true) { agree[1]++; if (m.true === m.pred) agree[0]++; }
    $("#agree").textContent = agree[1] ? `running agreement ${pct(agree[0] / agree[1], 0)} (${agree[1]} labelled windows)` : "";
    $("#predlabel").textContent = META.gestures[m.pred];
    
    $("#predconf").textContent = pct(m.conf, 0);
    $("#probbars").innerHTML = Object.entries(m.proba).map(([c, v]) =>
      `<div class="pb ${+c === m.pred ? "top" : ""}"><span>${META.gestures[c]}</span><div class="bar"><i style="width:${v * 100}%"></i></div><span class="n">${(v * 100).toFixed(0)}</span></div>`).join("");
    pose(m.pred);
    ring(m.rms);
  };
  ws.onclose = () => stopStream();
};

// SVG hand: dorsal view of a right hand (thumb = radial side, on the left)
// top view: deviation (in-plane rotation) + fist; flexion/extension shown only as slight foreshortening here
const POSES = {
  1: { hand: "none", finger: "none", thumb: "none", arrow: "" },
  2: { hand: "translateY(10px)", finger: "scaleY(0.36)", thumb: "rotate(38deg) translate(10px,-6px)", arrow: "" },
  3: { hand: "translateY(14px) scaleY(0.8)", finger: "none", thumb: "none", arrow: "" },
  4: { hand: "translateY(14px) scaleY(0.8)", finger: "none", thumb: "none", arrow: "" },
  5: { hand: "rotate(-24deg)", finger: "none", thumb: "none", arrow: "M70 40 Q40 60 36 96" },
  6: { hand: "rotate(28deg)", finger: "none", thumb: "none", arrow: "M130 40 Q160 60 164 96" },
};
// side view (thumb toward viewer, palm down): wrist pivots down for flexion, up for extension
const SIDE = {
  1: { hand: "none", fing: "none", arrow: "" },
  2: { hand: "none", fing: "rotate(80deg) scaleX(0.6)", arrow: "" },
  3: { hand: "rotate(55deg)", fing: "rotate(10deg)", arrow: "M170 150 Q178 205 130 228" },
  4: { hand: "rotate(-55deg)", fing: "rotate(-8deg)", arrow: "M170 134 Q178 80 130 56" },
  5: { hand: "none", fing: "none", arrow: "" },
  6: { hand: "none", fing: "none", arrow: "" },
};
function pose(g) {
  const s = SIDE[g] || SIDE[1];
  $("#sideg").style.transform = s.hand;
  $("#sidefingers").style.transform = s.fing;
  $("#sidearrow").setAttribute("d", s.arrow);
  
  const p = POSES[g] || POSES[1];
  $("#handg").style.transform = p.hand;
  document.querySelectorAll(".finger").forEach((f) => (f.style.transform = p.finger));
  $("#thumb").style.transform = p.thumb;
  $("#motionarrow").setAttribute("d", p.arrow);
  
}
function ring(rms) {
  const s = $("#ring"); s.innerHTML = "";
  rmsMax = Math.max(rmsMax * 0.995, ...rms);
  const c = 80, r0 = 26, r1 = 66;
  for (let k = 0; k < 8; k++) {
    const a0 = ((k - 0.45) / 8) * 2 * Math.PI - Math.PI / 2, a1 = ((k + 0.45) / 8) * 2 * Math.PI - Math.PI / 2;
    const v = rms[k] / rmsMax, r = r0 + (r1 - r0) * v;
    const P = (rad, a) => `${c + rad * Math.cos(a)},${c + rad * Math.sin(a)}`;
    svg("path", { d: `M${P(r0, a0)} L${P(r, a0)} A${r} ${r} 0 0 1 ${P(r, a1)} L${P(r0, a1)} A${r0} ${r0} 0 0 0 ${P(r0, a0)}Z`, fill: `rgba(31,78,121,${0.1 + 0.85 * v})` }, s);
    svg("path", { d: `M${P(r0, a0)} L${P(r1, a0)} A${r1} ${r1} 0 0 1 ${P(r1, a1)} L${P(r0, a1)}Z`, fill: "none", stroke: GRID }, s);
    const [tx, ty] = P(r1 + 8, (a0 + a1) / 2).split(",");
    svg("text", { x: tx, y: +ty + 3, "text-anchor": "middle", "font-size": 9 }, s).textContent = k + 1;
  }
  svg("circle", { cx: c, cy: c, r: r0 - 4, fill: "#f4f5f7", stroke: GRID }, s);
}
ring(new Array(8).fill(0));
pose(1);

init();
