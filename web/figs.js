// MyoTrace figures: one shared journal-style plotting layer (Nature/JAMA conventions).
// White background, no plot box, thin axis lines, light horizontal gridlines only, labelled axes
// with units, numbered captions with n and the error-bar definition, Okabe-Ito gesture colours.
const FS = { tick: 12, label: 12.5, small: 11 };
const FC = { ink: "#1b2430", muted: "#5f6b7a", faint: "#9aa3ae", grid: "#eceef1", axis: "#8a94a1", acc: "#1f4e79", bad: "#a8261b", warn: "#b7791f", good: "#256a3a" };
const GC = { 1: "#999999", 2: "#E69F00", 3: "#56B4E9", 4: "#009E73", 5: "#CC79A7", 6: "#0072B2" };
const GN = { 1: "Rest", 2: "Fist", 3: "Wrist flexion", 4: "Wrist extension", 5: "Radial deviation", 6: "Ulnar deviation" };
const GS = { 1: "Rest", 2: "Fist", 3: "Flex", 4: "Ext", 5: "Rad", 6: "Uln" };
const SVGNS = "http://www.w3.org/2000/svg";

function el(tag, attrs = {}, parent, text) {
  const e = document.createElementNS(SVGNS, tag);
  for (const k in attrs) if (attrs[k] !== undefined) e.setAttribute(k, attrs[k]);
  if (text !== undefined) e.textContent = text;
  if (parent) parent.appendChild(e);
  return e;
}
function txt(p, x, y, s, o = {}) {
  return el("text", { x, y, "font-size": o.size || FS.tick, fill: o.fill || FC.muted, "text-anchor": o.anchor || "start",
    "font-weight": o.weight, transform: o.rotate ? `rotate(${o.rotate} ${x} ${y})` : undefined, "dominant-baseline": o.base }, p, s);
}

// A figure = <figure class="jfig"><svg/><figcaption/></figure>. Width is the design width in px;
// the SVG never scales above it, so 12 px ticks stay 12 px on desktop.
function figure(container, W, H, caption) {
  const box = typeof container === "string" ? document.querySelector(container) : container;
  box.innerHTML = "";
  box.classList.add("jfig");
  const s = el("svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: "img" }, box);
  s.style.maxWidth = "100%"; s.style.height = "auto";
  if (caption) { const c = document.createElement("figcaption"); c.innerHTML = caption; box.appendChild(c); }
  return s;
}
function caption(n, title, body) { return `<b>Fig. ${n} |</b> <b>${title}.</b> ${body}`; }

// Linear y-axis with horizontal gridlines and a thin left axis line.
function yAxis(s, { x0, x1, top, bottom, min, max, ticks, label, fmt = (v) => v }) {
  const sy = (v) => bottom - ((v - min) / (max - min)) * (bottom - top);
  ticks.forEach((v) => {
    el("line", { x1: x0, x2: x1, y1: sy(v), y2: sy(v), stroke: FC.grid }, s);
    txt(s, x0 - 7, sy(v) + 4, fmt(v), { anchor: "end" });
  });
  el("line", { x1: x0, x2: x0, y1: top, y2: bottom, stroke: FC.axis }, s);
  if (label) txt(s, x0 - 40, (top + bottom) / 2, label, { anchor: "middle", rotate: -90, size: FS.label, fill: FC.ink });
  return sy;
}
function xAxisLine(s, x0, x1, y) { el("line", { x1: x0, x2: x1, y1: y, y2: y, stroke: FC.axis }, s); }
function ciBar(s, x, y0, y1, color = FC.ink, cap = 4, horizontal = false) {
  if (horizontal) {
    el("line", { x1: y0, x2: y1, y1: x, y2: x, stroke: color, "stroke-width": 1.4 }, s);
    [y0, y1].forEach((v) => el("line", { x1: v, x2: v, y1: x - cap, y2: x + cap, stroke: color, "stroke-width": 1.2 }, s));
  } else {
    el("line", { x1: x, x2: x, y1: y0, y2: y1, stroke: color, "stroke-width": 1.4 }, s);
    [y0, y1].forEach((v) => el("line", { x1: x - cap, x2: x + cap, y1: v, y2: v, stroke: color, "stroke-width": 1.2 }, s));
  }
}
function rng(seed) { let x = seed % 2147483647 || 1; return () => (x = (x * 16807) % 2147483647) / 2147483647; }
const f0 = (v) => Number(v).toFixed(0), f1 = (v) => Number(v).toFixed(1), f2 = (v) => Number(v).toFixed(2);

// ---------------------------------------------------------------- Fig: control score per attempt
function figAttempts(box, r, norms, n) {
  box = typeof box === "string" ? document.querySelector(box) : box;
  const A = r.attempts;
  const W = 1180, H = 380, L = 64, R = 16, T = 22, B = 300;
  const s = figure(box, W, H, "");
  const moves = A.filter((a) => a.gesture !== 1);
  const slot = (W - L - R) / A.length;
  const sx = (i) => L + slot * (i + 0.5);
  const sy = yAxis(s, { x0: L, x1: W - R, top: T, bottom: B, min: 0, max: 100, ticks: [0, 25, 50, 75, 100], label: "Control score (0–100)" });
  const fatigued = new Set(r.gestures.filter((g) => g.fatigue).map((g) => g.gesture));
  const lastIdx = {}; A.forEach((a, i) => (lastIdx[a.gesture] = i));
  A.forEach((a, i) => {
    const x = sx(i), col = GC[a.gesture], isRest = a.gesture === 1;
    const ref = norms[a.gesture];
    if (ref && !isRest) {
      const lo = Math.max(0, ref.mean - ref.sd), hi = Math.min(100, ref.mean + ref.sd);
      el("rect", { x: x - slot * 0.46, width: slot * 0.92, y: sy(hi), height: sy(lo) - sy(hi), fill: col, opacity: 0.1 }, s);
      el("line", { x1: x - slot * 0.46, x2: x + slot * 0.46, y1: sy(ref.mean), y2: sy(ref.mean), stroke: col, opacity: 0.55, "stroke-dasharray": "3 2" }, s);
    }
    const rand = rng(a.index * 7919);
    (a.window_scores || []).forEach((v) => el("circle", { cx: x + (rand() - 0.5) * slot * 0.5, cy: sy(v), r: 1.6, fill: isRest ? "#c3c8cf" : col, opacity: isRest ? 0.35 : 0.3 }, s));
    ciBar(s, x, sy(a.ci95[0]), sy(a.ci95[1]), isRest ? "#b5bcc5" : FC.ink);
    el("circle", { cx: x, cy: sy(a.control_score), r: isRest ? 3.5 : 5, fill: isRest ? "#fff" : col, stroke: isRest ? "#b5bcc5" : FC.ink, "stroke-width": 1.2 }, s);
    if (fatigued.has(a.gesture) && lastIdx[a.gesture] === i) txt(s, x, sy(a.ci95[1]) - 8, "▼", { anchor: "middle", fill: FC.warn, size: 12 });
    txt(s, x, B + 18, GS[a.gesture], { anchor: "middle", fill: isRest ? FC.faint : FC.ink });
    txt(s, x, B + 33, `#${a.index}`, { anchor: "middle", size: FS.small, fill: FC.faint });
  });
  xAxisLine(s, L, W - R, B);
  txt(s, (L + W - R) / 2, B + 56, "Attempt, in recording order (gesture, attempt number)", { anchor: "middle", size: FS.label, fill: FC.ink });
  const nWin = moves.reduce((t, a) => t + a.n_windows, 0);
  const fat = r.gestures.filter((g) => g.fatigue).map((g) => g.name.toLowerCase());
  box.insertAdjacentHTML("beforeend", `<figcaption>${caption(n, "Control score per attempt",
    `Each point is one attempt's mean probability of the instructed gesture; faint dots are its 200 ms windows. Shaded bands show the healthy reference for that gesture (cohort mean ± 1 SD, dashed line = mean, n = 30 subjects). Rest attempts are greyed. n = ${moves.length} movement attempts, ${nWin} windows. Error bars = 95% CI (bootstrap over windows).`)}
    ${fat.length ? `<br><span class="fn">▼ Fatigue flag on the repeat attempt: ${fat.join(", ")} (RMS amplitude ≥ 15% lower or median frequency ≥ 8% lower than the first attempt).</span>` : ""}</figcaption>`);
}

// ---------------------------------------------------------------- Fig: physiology forest plot
function figPhysiology(box, phys, n) {
  box = typeof box === "string" ? document.querySelector(box) : box;
  if (!phys || !phys.length) { box.innerHTML = '<p class="note">Physiological markers need gesture labels and a reference cohort.</p>'; return; }
  const W = 1180, rowH = 34, T = 34, H = T + rowH * phys.length + 46;
  const s = figure(box, W, H, "");
  const xL = 300, xR = 760, zmin = -4, zmax = 4;
  const sx = (z) => xL + ((Math.max(zmin, Math.min(zmax, z)) - zmin) / (zmax - zmin)) * (xR - xL);
  el("rect", { x: sx(-2), width: sx(2) - sx(-2), y: T - 6, height: rowH * phys.length + 6, fill: "#f3f5f8" }, s);
  el("rect", { x: sx(-1), width: sx(1) - sx(-1), y: T - 6, height: rowH * phys.length + 6, fill: "#e6ebf1" }, s);
  [-4, -3, -2, -1, 0, 1, 2, 3, 4].forEach((z) => { txt(s, sx(z), T + rowH * phys.length + 18, (z > 0 ? "+" : "") + z, { anchor: "middle" }); });
  el("line", { x1: sx(0), x2: sx(0), y1: T - 6, y2: T + rowH * phys.length, stroke: FC.axis }, s);
  xAxisLine(s, xL, xR, T + rowH * phys.length);
  txt(s, (xL + xR) / 2, T + rowH * phys.length + 38, "z-score vs. healthy reference (SD units)", { anchor: "middle", size: FS.label, fill: FC.ink });
  txt(s, 0, 16, "Marker", { weight: 600, fill: FC.ink }); txt(s, 790, 16, "Patient", { weight: 600, fill: FC.ink });
  txt(s, 900, 16, "Reference (mean ± SD)", { weight: 600, fill: FC.ink }); txt(s, W, 16, "Worse if", { weight: 600, fill: FC.ink, anchor: "end" });
  phys.forEach((p, i) => {
    const y = T + rowH * i + rowH / 2 - 3;
    if (i) el("line", { x1: 0, x2: W, y1: T + rowH * i - 3, y2: T + rowH * i - 3, stroke: FC.grid }, s);
    txt(s, 0, y + 4, p.label, { fill: FC.ink });
    txt(s, 0, y + 17, p.unit, { size: FS.small, fill: FC.faint });
    const col = p.abnormal ? FC.bad : FC.acc;
    el("circle", { cx: sx(p.z), cy: y, r: 5.5, fill: col }, s);
    if (Math.abs(p.z) > 4) txt(s, sx(p.z) + (p.z > 0 ? 9 : -9), y + 4, p.z > 0 ? "›" : "‹", { anchor: "middle", fill: col, size: 14 });
    const dec = p.key === "n_synergies" ? 0 : p.key.endsWith("_ms") ? 0 : 2;
    txt(s, 790, y + 4, `${p.value.toFixed(dec)}  (z ${p.z >= 0 ? "+" : ""}${p.z.toFixed(1)})`, { fill: p.abnormal ? FC.bad : FC.ink, weight: p.abnormal ? 600 : 400 });
    txt(s, 900, y + 4, `${p.ref_mean.toFixed(dec === 0 ? 1 : 2)} ± ${p.ref_sd.toFixed(dec === 0 ? 1 : 2)}`);
    txt(s, W, y + 4, p.worse, { anchor: "end", fill: FC.faint });
  });
  box.insertAdjacentHTML("beforeend", `<figcaption>${caption(n, "Physiological motor-control markers versus the healthy reference",
    `Points are the patient's z-scores; dark band = ±1 SD, light band = ±2 SD of n = ${phys[0].n_ref} reference subjects. Red = beyond 1.5 SD in the clinically worse direction. Co-contraction uses the overlap index 2·min(F,E)/(F+E) on flexor- and extensor-dominant electrode groups inferred from the cohort templates (the armband has no anatomical placement). Synergies: number of NMF components needed for ≥ 95% variance accounted for. The dataset labels the hold phase and has no cue timestamps, so recruitment is reported as the 20→80% rise time instead of cue-to-onset latency; relaxation is measured from the end of the hold. Isolation = 1 − normalised entropy of the channel distribution.`)}</figcaption>`);
}

// ---------------------------------------------------------------- Fig: score vs reference
function figScoreVsRef(box, r, n) {
  box = typeof box === "string" ? document.querySelector(box) : box;
  const G = r.gestures, W = 640, H = 330, L = 64, R = 12, T = 16, B = 268;
  const s = figure(box, W, H, "");
  const slot = (W - L - R) / G.length, sx = (i) => L + slot * (i + 0.5);
  const sy = yAxis(s, { x0: L, x1: W - R, top: T, bottom: B, min: 0, max: 100, ticks: [0, 25, 50, 75, 100], label: "Control score (0–100)" });
  G.forEach((g, i) => {
    const x = sx(i), lo = Math.max(0, g.norm_mean - g.norm_sd), hi = Math.min(100, g.norm_mean + g.norm_sd);
    el("rect", { x: x - slot * 0.32, width: slot * 0.64, y: sy(hi), height: sy(lo) - sy(hi), fill: "#e6ebf1" }, s);
    el("line", { x1: x - slot * 0.32, x2: x + slot * 0.32, y1: sy(g.norm_mean), y2: sy(g.norm_mean), stroke: FC.muted, "stroke-dasharray": "3 2" }, s);
    ciBar(s, x, sy(g.ci95[0]), sy(g.ci95[1]));
    el("circle", { cx: x, cy: sy(g.control_score), r: 5.5, fill: GC[g.gesture], stroke: FC.ink, "stroke-width": 1.2 }, s);
    txt(s, x, B + 18, GS[g.gesture], { anchor: "middle", fill: FC.ink });
    txt(s, x, B + 33, `z ${g.z >= 0 ? "+" : ""}${g.z.toFixed(1)}`, { anchor: "middle", size: FS.small, fill: g.z < -1 ? FC.bad : FC.faint });
  });
  xAxisLine(s, L, W - R, B);
  txt(s, (L + W - R) / 2, B + 54, "Instructed gesture", { anchor: "middle", size: FS.label, fill: FC.ink });
  const nw = G.reduce((t, g) => t + (g.n_windows || 0), 0);
  box.insertAdjacentHTML("beforeend", `<figcaption>${caption(n, "Control score versus reference cohort",
    `Points = patient mean per gesture; grey band = cohort mean ± 1 SD (dashed = mean) from out-of-fold scores of n = 30 subjects. n = ${nw} windows. Error bars = 95% CI (bootstrap over windows).`)}</figcaption>`);
}

// ---------------------------------------------------------------- Fig: radar small multiples with cohort ±1 SD ring
function radarSVG(values, tmpl, sd, color) {
  const S = 170, c = S / 2, R = 58;
  const s = el("svg", { viewBox: `0 0 ${S} ${S}`, width: S, height: S });
  s.style.maxWidth = "100%"; s.style.height = "auto";
  const pt = (v, k) => [c + R * v * Math.sin((k / 8) * 2 * Math.PI), c - R * v * Math.cos((k / 8) * 2 * Math.PI)];
  const poly = (vals) => vals.map((v, k) => pt(Math.max(0, v), k).join(",")).join(" ");
  [0.5, 1].forEach((f) => el("polygon", { points: poly(Array(8).fill(f)), fill: "none", stroke: FC.grid }, s));
  for (let k = 0; k < 8; k++) { const [x, y] = pt(1.0, k); el("line", { x1: c, y1: c, x2: x, y2: y, stroke: FC.grid }, s); const [tx, ty] = pt(1.2, k); txt(s, tx, ty + 4, k + 1, { anchor: "middle", size: 10.5, fill: FC.faint }); }
  const mt = Math.max(...tmpl) || 1;
  const up = tmpl.map((v, k) => (v + (sd ? sd[k] : 0)) / mt), lo = tmpl.map((v, k) => (v - (sd ? sd[k] : 0)) / mt);
  el("path", { d: `M${poly(up).replace(/ /g, " L")}Z M${poly(lo).replace(/ /g, " L")}Z`, fill: "#5f6b7a", opacity: 0.16, "fill-rule": "evenodd" }, s);
  el("polygon", { points: poly(tmpl.map((v) => v / mt)), fill: "none", stroke: FC.muted, "stroke-dasharray": "3 2" }, s);
  const mv = Math.max(...values) || 1;
  el("polygon", { points: poly(values.map((v) => v / mv)), fill: color, "fill-opacity": 0.18, stroke: color, "stroke-width": 1.8 }, s);
  return s;
}
function figRadars(box, r, templates, sds, n) {
  box = typeof box === "string" ? document.querySelector(box) : box;
  box.innerHTML = ""; box.classList.add("jfig");
  const grid = document.createElement("div"); grid.className = "radars"; box.appendChild(grid);
  r.gestures.forEach((g) => {
    const A = r.attempts.filter((a) => a.gesture === g.gesture);
    const mean = [...Array(8).keys()].map((k) => A.reduce((t, a) => t + a.channel_rms[k], 0) / A.length);
    const unit = Math.hypot(...mean) || 1;
    const f = document.createElement("figure");
    f.appendChild(radarSVG(mean.map((v) => v / unit), templates[g.gesture] || mean, sds && sds[g.gesture], GC[g.gesture]));
    f.insertAdjacentHTML("beforeend", `<div class="rcap">${g.name}${g.gesture === 1 ? "" : ` · cos ${g.synergy.toFixed(2)}`}</div>`);
    grid.appendChild(f);
  });
  box.insertAdjacentHTML("beforeend", `<figcaption>${caption(n, "Spatial muscle-activation patterns",
    "Coloured polygon = patient's mean RMS across the 8 armband electrodes (1–8 clockwise), each normalised to its maximum. Dashed = cohort template; grey ring = cohort ± 1 SD between subjects (n = 30). cos = cosine similarity to the template.")}</figcaption>`);
}

// ---------------------------------------------------------------- Fig: confusion matrix (row-normalised, diverging, recall margin)
function divColor(v) { // v in [-1, 1]: -1 = all confusion (vermillion), +1 = all correct (blue)
  const a = Math.min(1, Math.abs(v));
  const [r, g, b] = v >= 0 ? [33, 102, 172] : [178, 24, 43];
  const m = (c) => Math.round(255 + (c - 255) * a);
  return `rgb(${m(r)},${m(g)},${m(b)})`;
}
function figConfusion(box, cm, n, title, note) {
  box = typeof box === "string" ? document.querySelector(box) : box;
  const k = cm.length, cell = 54, L = 150, T = 14, W = L + cell * k + 90 + 70, H = T + cell * k + 110;
  const s = figure(box, W, H, "");
  const rows = cm.map((r) => r.reduce((a, b) => a + b, 0));
  const total = rows.reduce((a, b) => a + b, 0);
  const cls = [1, 2, 3, 4, 5, 6];
  cm.forEach((row, i) => row.forEach((v, j) => {
    const p = rows[i] ? v / rows[i] : 0, signed = i === j ? p : -p;
    el("rect", { x: L + j * cell, y: T + i * cell, width: cell - 1, height: cell - 1, fill: divColor(signed) }, s);
    txt(s, L + j * cell + cell / 2, T + i * cell + cell / 2 + 4, p ? `${(p * 100).toFixed(0)}%` : "·", { anchor: "middle", fill: Math.abs(signed) > 0.55 ? "#fff" : FC.ink, size: 11.5 });
  }));
  cls.forEach((c, i) => {
    txt(s, L - 8, T + i * cell + cell / 2 + 4, GN[c], { anchor: "end", fill: FC.ink });
    txt(s, L + i * cell + cell / 2, T + k * cell + 14, GS[c], { anchor: "middle", fill: FC.ink });
    const rec = rows[i] ? cm[i][i] / rows[i] : 0;
    txt(s, L + k * cell + 12, T + i * cell + cell / 2 + 4, `${(rec * 100).toFixed(0)}%`, { fill: rec < 0.6 ? FC.bad : FC.ink, weight: 600 });
  });
  txt(s, L + k * cell + 12, T - 2, "Recall", { size: FS.small, fill: FC.muted });
  txt(s, L + (k * cell) / 2, T + k * cell + 34, "Decoded gesture", { anchor: "middle", size: FS.label, fill: FC.ink });
  txt(s, 14, T + (k * cell) / 2, "Instructed gesture", { anchor: "middle", size: FS.label, fill: FC.ink, rotate: -90 });
  // colorbar
  const cbx = L + k * cell + 66, cbh = k * cell;
  for (let i = 0; i < 40; i++) el("rect", { x: cbx, y: T + (i / 40) * cbh, width: 12, height: cbh / 40 + 0.5, fill: divColor(1 - (2 * i) / 39) }, s);
  [[1, "100% correct"], [0, "0%"], [-1, "100% confused"]].forEach(([v, l]) => txt(s, cbx + 16, T + ((1 - v) / 2) * cbh + 4, l, { size: 10.5 }));
  box.insertAdjacentHTML("beforeend", `<figcaption>${caption(n, title,
    `Cells show the percentage of each instructed gesture's windows assigned to each decoded gesture (rows sum to 100%). Blue = correct (diagonal), red = confusion (off-diagonal); right margin = per-class recall. n = ${total} windows.${note ? " " + note : ""}`)}</figcaption>`);
}

// ---------------------------------------------------------------- Fig: progress dumbbell with MDC
function figDumbbell(box, p, n) {
  box = typeof box === "string" ? document.querySelector(box) : box;
  const G = p.gestures, rowH = 46, T = 26, W = 1180, H = T + rowH * G.length + 58;
  const s = figure(box, W, H, "");
  const xL = 170, xR = 820, sx = (v) => xL + (Math.max(0, Math.min(100, v)) / 100) * (xR - xL);
  [0, 25, 50, 75, 100].forEach((v) => { el("line", { x1: sx(v), x2: sx(v), y1: T - 8, y2: T + rowH * G.length, stroke: FC.grid }, s); txt(s, sx(v), T + rowH * G.length + 18, v, { anchor: "middle" }); });
  xAxisLine(s, xL, xR, T + rowH * G.length);
  txt(s, (xL + xR) / 2, T + rowH * G.length + 40, "Control score (0–100)", { anchor: "middle", size: FS.label, fill: FC.ink });
  txt(s, 850, 14, "Δ (S2 − S1)", { weight: 600, fill: FC.ink }); txt(s, 950, 14, "MDC95", { weight: 600, fill: FC.ink }); txt(s, W, 14, "Verdict", { weight: 600, fill: FC.ink, anchor: "end" });
  G.forEach((g, i) => {
    const y = T + rowH * i + rowH / 2;
    const col = g.real_change ? (g.delta > 0 ? FC.good : FC.bad) : "#9aa3ae";
    txt(s, 0, y + 4, g.name, { fill: FC.ink });
    if (g.mdc95) el("rect", { x: sx(g.s1 - g.mdc95), width: sx(g.s1 + g.mdc95) - sx(g.s1 - g.mdc95), y: y - 11, height: 22, fill: "#e6ebf1" }, s);
    el("line", { x1: sx(g.s1), x2: sx(g.s2), y1: y, y2: y, stroke: col, "stroke-width": 2.2 }, s);
    ciBar(s, y - 0, sx(g.s1_ci[0]), sx(g.s1_ci[1]), FC.muted, 3.5, true);
    ciBar(s, y - 0, sx(g.s2_ci[0]), sx(g.s2_ci[1]), g.real_change ? col : FC.ink, 3.5, true);
    el("circle", { cx: sx(g.s1), cy: y, r: 5.5, fill: "#fff", stroke: FC.ink, "stroke-width": 1.4 }, s);
    el("circle", { cx: sx(g.s2), cy: y, r: 5.5, fill: g.real_change ? col : GC[g.gesture], stroke: FC.ink, "stroke-width": 1.2 }, s);
    txt(s, 850, y + 4, `${g.delta >= 0 ? "+" : ""}${g.delta.toFixed(1)}`, { fill: g.real_change ? col : FC.ink, weight: g.real_change ? 600 : 400 });
    txt(s, 950, y + 4, g.mdc95 ? `±${g.mdc95.toFixed(1)}` : "n/a");
    txt(s, W, y + 4, g.real_change ? "real change" : "within measurement noise", { anchor: "end", fill: g.real_change ? col : FC.faint, weight: g.real_change ? 600 : 400 });
  });
  box.insertAdjacentHTML("beforeend", `<figcaption>${caption(n, "Change in control score between sessions",
    `Open circle = session 1, filled = session 2; error bars = 95% CI (bootstrap over windows). Shaded band = session-1 value ± MDC95, the minimal detectable change from test–retest of n = ${p.mdc_n || 30} reference subjects (MDC95 = 1.96·√2·SEM, SEM = SD of session differences / √2). A change is called real only if |Δ| > MDC95 and p < 0.05 (two-sided Mann–Whitney U); otherwise it is greyed. n = ${G.reduce((t, g) => t + g.n1, 0)} and ${G.reduce((t, g) => t + g.n2, 0)} windows.`)}</figcaption>`);
}

// ---------------------------------------------------------------- Fig: reliability diagram + confidence histogram
function figReliability(box, m, n) {
  box = typeof box === "string" ? document.querySelector(box) : box;
  const W = 520, L = 64, R = 14, T = 14, S = 300, HB = 70, H = T + S + 34 + HB + 46;
  const s = figure(box, W, H, "");
  const X = (v) => L + v * (W - L - R), Y = yAxis(s, { x0: L, x1: W - R, top: T, bottom: T + S, min: 0, max: 1, ticks: [0, 0.25, 0.5, 0.75, 1], label: "Observed accuracy", fmt: (v) => v.toFixed(2) });
  el("line", { x1: X(0), y1: Y(0), x2: X(1), y2: Y(1), stroke: FC.faint, "stroke-dasharray": "4 3" }, s);
  txt(s, X(0.62), Y(0.62) - 8, "perfect calibration", { size: FS.small, fill: FC.faint, rotate: -Math.atan((S) / (W - L - R)) * 180 / Math.PI });
  const c = m.reliability;
  el("polyline", { points: c.map((d) => `${X(d[0])},${Y(d[1])}`).join(" "), fill: "none", stroke: FC.acc, "stroke-width": 1.8 }, s);
  c.forEach((d) => el("circle", { cx: X(d[0]), cy: Y(d[1]), r: 4, fill: FC.acc }, s));
  xAxisLine(s, L, W - R, T + S);
  // histogram
  const hb0 = T + S + 34, maxN = Math.max(...c.map((d) => d[2]));
  const total = c.reduce((t, d) => t + d[2], 0);
  for (let b = 0; b < 10; b++) {
    const d = c.find((q) => q[0] > b / 10 && q[0] <= (b + 1) / 10);
    const h = d ? (d[2] / maxN) * HB : 0;
    el("rect", { x: X(b / 10) + 1, width: X(0.1) - X(0) - 2, y: hb0 + HB - h, height: h, fill: "#a9b4c2" }, s);
  }
  xAxisLine(s, L, W - R, hb0 + HB);
  txt(s, L - 7, hb0 + 10, "Windows", { anchor: "end", size: FS.small });
  [0, 0.25, 0.5, 0.75, 1].forEach((v) => txt(s, X(v), hb0 + HB + 16, v.toFixed(2), { anchor: "middle" }));
  txt(s, (L + W - R) / 2, hb0 + HB + 38, "Predicted confidence (max class probability)", { anchor: "middle", size: FS.label, fill: FC.ink });
  box.insertAdjacentHTML("beforeend", `<figcaption>${caption(n, "Reliability of decoder probabilities on unseen subjects",
    `Top: observed accuracy per 0.1-wide confidence bin against the 45° line of perfect calibration. Bottom: number of windows per bin. Expected calibration error = ${m.ece.toFixed(3)}. n = ${total} windows from 6 held-out subjects.`)}</figcaption>`);
}

// ---------------------------------------------------------------- Fig: per-subject accuracy dot plot with mean ± 95% CI
function figPerSubject(box, per, n) {
  box = typeof box === "string" ? document.querySelector(box) : box;
  const ids = Object.keys(per), vals = ids.map((k) => per[k]);
  const W = 520, L = 64, R = 14, T = 14, B = 250, H = B + 58;
  const s = figure(box, W, H, "");
  const sy = yAxis(s, { x0: L, x1: W - R, top: T, bottom: B, min: 0, max: 1, ticks: [0, 0.25, 0.5, 0.75, 1], label: "Window accuracy", fmt: (v) => `${v * 100}%` });
  const nS = vals.length, mean = vals.reduce((a, b) => a + b, 0) / nS;
  const sd = Math.sqrt(vals.reduce((a, b) => a + (b - mean) ** 2, 0) / (nS - 1));
  const tcrit = { 2: 12.71, 3: 4.30, 4: 3.18, 5: 2.78, 6: 2.57, 7: 2.45, 8: 2.36, 9: 2.31, 10: 2.26 }[nS] || 1.96;
  const half = (tcrit * sd) / Math.sqrt(nS);
  const slot = (W - L - R - 90) / nS, sx = (i) => L + slot * (i + 0.5);
  ids.forEach((k, i) => {
    el("circle", { cx: sx(i), cy: sy(vals[i]), r: 5, fill: vals[i] < 0.6 ? FC.bad : FC.acc }, s);
    txt(s, sx(i), sy(vals[i]) - 10, `${(vals[i] * 100).toFixed(0)}%`, { anchor: "middle", size: FS.small });
    txt(s, sx(i), B + 18, `S${String(k).padStart(2, "0")}`, { anchor: "middle", fill: FC.ink });
  });
  const mx = W - R - 45;
  el("line", { x1: L, x2: W - R, y1: sy(mean), y2: sy(mean), stroke: FC.muted, "stroke-dasharray": "4 3" }, s);
  ciBar(s, mx, sy(Math.max(0, mean - half)), sy(Math.min(1, mean + half)), FC.ink, 5);
  el("rect", { x: mx - 5, y: sy(mean) - 5, width: 10, height: 10, fill: FC.ink }, s);
  txt(s, mx, B + 18, "Mean", { anchor: "middle", fill: FC.ink, weight: 600 });
  xAxisLine(s, L, W - R, B);
  txt(s, (L + W - R) / 2, B + 42, "Held-out subject", { anchor: "middle", size: FS.label, fill: FC.ink });
  box.insertAdjacentHTML("beforeend", `<figcaption>${caption(n, "Decoding accuracy per held-out subject",
    `Each point is one subject never seen in training. Square = mean ${(mean * 100).toFixed(1)}%; error bar = 95% CI across subjects (t-distribution, df = ${nS - 1}): ${((mean - half) * 100).toFixed(1)}–${((mean + half) * 100).toFixed(1)}%. n = ${nS} subjects.`)}</figcaption>`);
}

// ---------------------------------------------------------------- Fig: per-patient calibration, before -> after
function figCalibration(box, c, n) {
  box = typeof box === "string" ? document.querySelector(box) : box;
  const G = c.gestures, rowH = 40, T = 26, W = 1180, H = T + rowH * G.length + 58;
  const s = figure(box, W, H, "");
  const xL = 170, xR = 820, sx = (v) => xL + Math.max(0, Math.min(1, v)) * (xR - xL);
  [0, 0.25, 0.5, 0.75, 1].forEach((v) => { el("line", { x1: sx(v), x2: sx(v), y1: T - 8, y2: T + rowH * G.length, stroke: FC.grid }, s); txt(s, sx(v), T + rowH * G.length + 18, `${v * 100}%`, { anchor: "middle" }); });
  xAxisLine(s, xL, xR, T + rowH * G.length);
  txt(s, (xL + xR) / 2, T + rowH * G.length + 40, "Window decode accuracy on later (scored) attempts", { anchor: "middle", size: FS.label, fill: FC.ink });
  txt(s, 850, 14, "Before → after", { weight: 600, fill: FC.ink }); txt(s, 1000, 14, "Control score", { weight: 600, fill: FC.ink }); txt(s, W, 14, "Windows", { weight: 600, fill: FC.ink, anchor: "end" });
  G.forEach((g, i) => {
    const y = T + rowH * i + rowH / 2, up = g.acc_after - g.acc_before;
    const col = up > 0.05 ? FC.good : up < -0.05 ? FC.bad : "#9aa3ae";
    txt(s, 0, y + 4, g.name, { fill: FC.ink });
    el("line", { x1: sx(g.acc_before), x2: sx(g.acc_after), y1: y, y2: y, stroke: col, "stroke-width": 2.2 }, s);
    el("circle", { cx: sx(g.acc_before), cy: y, r: 5.5, fill: "#fff", stroke: FC.ink, "stroke-width": 1.4 }, s);
    el("circle", { cx: sx(g.acc_after), cy: y, r: 5.5, fill: GC[g.gesture], stroke: FC.ink, "stroke-width": 1.2 }, s);
    txt(s, 850, y + 4, `${(g.acc_before * 100).toFixed(0)}% → ${(g.acc_after * 100).toFixed(0)}%`, { fill: up > 0.05 ? FC.good : FC.ink, weight: up > 0.05 ? 600 : 400 });
    txt(s, 1000, y + 4, `${g.score_before.toFixed(0)} → ${g.score_after.toFixed(0)}`);
    txt(s, W, y + 4, g.n_windows, { anchor: "end", fill: FC.faint });
  });
  box.insertAdjacentHTML("beforeend", `<figcaption>${caption(n, "Decoding before and after per-patient calibration",
    `Open circle = population decoder (trained on 30 subjects); filled = same decoder retrained with this patient's first attempt of each movement added (sample weight ${c.weight}). Both are evaluated only on the patient's later attempts, which were never used for calibration. n = ${c.n_eval_windows} windows from ${c.n_eval_attempts} scored attempts; calibration used ${c.n_cal_windows} windows from ${c.n_cal_attempts} first attempts. Protocol validated offline on 6 held-out subjects (74.5% → 89.0%).`)}</figcaption>`);
}
