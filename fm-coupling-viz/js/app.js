/*
 * app.js — UI state, computation pipeline and drawing for the three labs.
 */
(function () {
  'use strict';
  const R = FM.render;

  // ------------------------------------------------------------------ constants
  const STEPS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64];
  const NP = 600;        // particles for trajectories / metrics (shared initial noise for both couplings)
  const NPAIRS = 320;    // pairs drawn in the conditional-path panel
  const NSHOW = 40;      // particles whose solver paths are drawn in the sampling lab
  const KREF = 128;      // RK4 steps of the reference solution
  const EPS_TARGET = 0.05; // target endpoint error for the "NFE needed" metric
  const EXTENT = 5.6;
  const SEED_X0 = 20261205, SEED_PAIRS = 777, SEED_PROBE = 4242;

  const DEFAULTS = {
    source: 'gauss8', target: 'ring8', sigma: 0.25, heat: 'density', t: 0.5, stepIdx: 3, solver: 'euler',
    rows: [{ type: 'independent', lambda: 1 }, { type: 'ot-bures', lambda: 1 }],
    probe: [0.55, 0.2],
  };

  const SCENARIOS = {
    basic: { source: 'gauss8', target: 'ring8', sigma: 0.25, rows: [{ type: 'independent', lambda: 1 }, { type: 'ot-bures', lambda: 1 }], t: 0.5, probe: [0.55, 0.2], stepIdx: 3 },
    crossing: { source: 'blobsL', target: 'blobsR', sigma: 0.5, rows: [{ type: 'independent', lambda: 1 }, { type: 'ot-bures', lambda: 1 }], t: 0.5, probe: [-3.2, 1.6], stepIdx: 0 },
    anti: { source: 'gauss8', target: 'moons', sigma: 0.3, rows: [{ type: 'anti-bures', lambda: 1 }, { type: 'ot-bures', lambda: 1 }], t: 0.5, probe: [0.4, 0.6], stepIdx: 3 },
    blend: { source: 'gauss8', target: 'ring8', sigma: 0.25, rows: [{ type: 'ot-bures', lambda: 0.5 }, { type: 'ot-bures', lambda: 1 }], t: 0.5, probe: [0.55, 0.2], stepIdx: 3 },
    single: { source: 'gauss1', target: 'checker', sigma: 0.3, rows: [{ type: 'independent', lambda: 1 }, { type: 'ot-bures', lambda: 1 }], t: 0.5, probe: [0.3, -0.4], stepIdx: 3 },
    sharp: { source: 'gauss8', target: 'ring8', sigma: 0.08, rows: [{ type: 'independent', lambda: 1 }, { type: 'ot-bures', lambda: 1 }], t: 0.9, probe: [0.55, 0.2], stepIdx: 5 },
  };

  // ------------------------------------------------------------------ state
  const S = {
    source: DEFAULTS.source, target: DEFAULTS.target, sigma: DEFAULTS.sigma, heat: DEFAULTS.heat, t: DEFAULTS.t,
    stepIdx: DEFAULTS.stepIdx, solver: DEFAULTS.solver, probe: DEFAULTS.probe.slice(), editing: false, playing: false,
    showSteps: true, showErr: true, meanOverride: null,
    src: null, tgt: null, X0: null, job: 0,
  };
  const rows = [0, 1].map((r) => ({ idx: r, cfg: Object.assign({}, DEFAULTS.rows[r]), heatCache: new Map() }));

  const $ = (s, el) => (el || document).querySelector(s);
  const $$ = (s, el) => Array.from((el || document).querySelectorAll(s));
  const rowColor = (r) => (r === 0 ? R.theme().a : R.theme().b);
  const rowName = (r) => (r === 0 ? 'A' : 'B') + ' · ' + couplingLabel(rows[r].cfg);
  function couplingLabel(cfg) {
    const base = FM.COUPLINGS[cfg.type].short;
    return cfg.type === 'independent' || cfg.lambda >= 1 ? base : `${base} (λ=${cfg.lambda.toFixed(2)})`;
  }
  const fmt = (v, d) => (v === undefined || v === null || !isFinite(v) ? '—' : v.toFixed(d === undefined ? 3 : d));
  const fmtErr = (v) => (!isFinite(v) ? '—' : v < 1e-3 ? v.toExponential(1) : v.toPrecision(3));
  const tick = () => new Promise((res) => setTimeout(res, 0));

  // ------------------------------------------------------------------ model building
  function buildDistributions() {
    S.src = FM.SOURCES[S.source].make();
    S.tgt = FM.TARGETS[S.target].make(S.sigma);
    if (S.meanOverride && S.meanOverride.length === S.tgt.means.length) S.tgt.means = S.meanOverride.map((m) => m.slice());
    S.X0 = FM.sampleGMM(S.src, NP, FM.makeRng(SEED_X0)).X;
  }

  /** cheap part: coupling, field, conditional pairs, probe — fast enough to run while dragging */
  function buildRowFast(row) {
    row.coupling = FM.buildCoupling(S.src, S.tgt, row.cfg.type, row.cfg.lambda);
    row.field = new FM.Field(row.coupling);
    row.pairs = FM.samplePairs(row.coupling, NPAIRS, FM.makeRng(SEED_PAIRS));
    row.heatCache.clear();
    buildProbe(row);
  }

  function buildProbe(row) {
    if (!S.probe) { row.probe = null; return; }
    const x0 = Float64Array.from(S.probe);
    row.probe = {
      traj: FM.integrate(row.field, x0, 'rk4', KREF, true).traj,
      cond: FM.sampleConditional(row.coupling, S.probe, 28, FM.makeRng(SEED_PROBE)),
    };
  }

  /** expensive part: reference trajectories, diagnostics, error curves */
  async function computeHeavy() {
    const job = ++S.job;
    rows.forEach((row) => { row.stale = true; });
    setStale();
    for (const row of rows) {
      busy(`${row.idx === 0 ? 'A' : 'B'}: RK4 reference trajectory 계산 중…`);
      await tick(); if (job !== S.job) return;
      const res = heavyForRow(row.field, S.X0, (msg) => busy(`${row.idx === 0 ? 'A' : 'B'}: ${msg}`));
      // heavyForRow is synchronous but split in stages through a generator to keep the UI responsive
      let out;
      for (;;) {
        const step = res.next();
        if (step.done) { out = step.value; break; }
        await tick(); if (job !== S.job) return;
      }
      Object.assign(row, out);
      row.stale = false;
      setStale();
      drawRow(row);
    }
    busy(null);
    updateSampling();
    updateProfiles();
    updateTable();
    updateChips();
  }

  /** generator: yields between stages */
  function* heavyForRow(field, X0, report) {
    const ref = FM.integrate(field, X0, 'rk4', KREF, true);
    if (report) report('trajectory 진단 지표 계산 중…');
    yield;
    const diag = FM.trajectoryDiagnostics(field, ref.traj, NP, KREF);
    yield;
    // reference self-check: RK4(KREF) vs RK4(4·KREF) on a subset
    const sub = X0.subarray(0, 2 * 150);
    const fine = FM.integrate(field, sub, 'rk4', 4 * KREF, false);
    const refCheck = FM.meanDist(fine.X, ref.X.subarray(0, 2 * 150));
    if (report) report('Euler / Heun 오차 곡선 계산 중…');
    yield;
    const errEuler = FM.errorCurve(field, X0, ref.X, 'euler', STEPS);
    yield;
    const errHeun = FM.errorCurve(field, X0, ref.X, 'heun', STEPS);
    return { ref, diag, refCheck, err: { euler: errEuler, heun: errHeun } };
  }

  /**
   * Run the full pipeline headless for a configuration (used for the observation numbers).
   * Yields to the event loop between stages; results are cached per (distribution, coupling) key.
   */
  const summaryCache = new Map();
  async function summarize(cfg) {
    const src = FM.SOURCES[cfg.source].make(), tgt = FM.TARGETS[cfg.target].make(cfg.sigma);
    const X0 = FM.sampleGMM(src, NP, FM.makeRng(SEED_X0)).X;
    const out = [];
    for (const rc of cfg.rows) {
      const key = [cfg.source, cfg.target, cfg.sigma, rc.type, rc.type === 'independent' ? 1 : rc.lambda].join('|');
      if (!summaryCache.has(key)) {
        const cp = FM.buildCoupling(src, tgt, rc.type, rc.lambda);
        const g = heavyForRow(new FM.Field(cp), X0, null);
        let s;
        while (!(s = g.next()).done) await tick();
        summaryCache.set(key, Object.assign({ cost: cp.cost, cfg: rc }, s.value));
        await tick();
      }
      out.push(summaryCache.get(key));
    }
    return out;
  }

  /** smallest NFE achieving error ≤ eps (log-log interpolation along the curve) */
  function nfeFor(curve, eps) {
    if (!curve) return NaN;
    for (let k = 0; k < curve.length; k++) {
      if (curve[k].err <= eps) {
        if (k === 0) return curve[0].nfe;
        const a = curve[k - 1], b = curve[k];
        const f = (Math.log(eps) - Math.log(a.err)) / (Math.log(b.err) - Math.log(a.err));
        return Math.exp(Math.log(a.nfe) + f * (Math.log(b.nfe) - Math.log(a.nfe)));
      }
    }
    return Infinity;
  }

  // ------------------------------------------------------------------ DOM: rows
  function buildRowsDom() {
    const tpl = $('#row-template'), host = $('#rows');
    rows.forEach((row) => {
      const el = tpl.content.firstElementChild.cloneNode(true);
      host.appendChild(el);
      row.el = el;
      $('.dot', el).style.background = rowColor(row.idx);
      const sel = $('.sel-coupling', el);
      sel.id = 'sel-coupling-' + row.idx;
      $('label.sr-only', el).setAttribute('for', sel.id);
      for (const [k, v] of Object.entries(FM.COUPLINGS)) sel.add(new Option(v.label, k));
      sel.addEventListener('change', () => { row.cfg.type = sel.value; onRowChange(row); });
      const lam = $('.rng-lambda', el);
      lam.addEventListener('input', () => { row.cfg.lambda = +lam.value; $('.out-lambda', el).textContent = row.cfg.lambda.toFixed(2); onRowChange(row, true); });
      lam.addEventListener('change', () => computeHeavy());
      const boxes = $$('.canvas-box', el);
      ['Conditional paths', 'Marginal velocity field', 'ODE trajectories'].forEach((t, i) => boxes[i].setAttribute('data-title', t));
      row.views = {
        cond: new R.View($('.cv-cond', el), EXTENT),
        field: new R.View($('.cv-field', el), EXTENT),
        traj: new R.View($('.cv-traj', el), EXTENT),
      };
      row.trajBox = boxes[2];
      for (const v of Object.values(row.views)) attachPointer(v);
      row.sampView = new R.View($('#cv-samp-' + row.idx), EXTENT);
    });
  }

  function syncRowControls() {
    rows.forEach((row) => {
      $('.sel-coupling', row.el).value = row.cfg.type;
      const lam = $('.rng-lambda', row.el);
      lam.value = row.cfg.lambda;
      $('.out-lambda', row.el).textContent = (+row.cfg.lambda).toFixed(2);
      $('.lam', row.el).classList.toggle('disabled', row.cfg.type === 'independent');
      $('.row-name', row.el).textContent = rowName(row.idx);
      $(`[data-row-name="${row.idx}"]`).textContent = rowName(row.idx);
    });
  }

  function onRowChange(row, live) {
    syncRowControls();
    buildRowFast(row);
    drawRow(row);
    if (!live) computeHeavy();
    else { row.stale = true; setStale(); }
  }

  function setStale() {
    rows.forEach((row) => row.trajBox && row.trajBox.classList.toggle('is-stale', !!row.stale));
  }

  // ------------------------------------------------------------------ pointer: probe & target editing
  let drag = null;
  function attachPointer(view) {
    const cv = view.canvas;
    cv.addEventListener('pointerdown', (e) => {
      const rect = cv.getBoundingClientRect();
      const [x, y] = view.toWorld(e.clientX - rect.left, e.clientY - rect.top);
      cv.setPointerCapture(e.pointerId);
      if (S.editing) {
        let best = -1, bd = 16 / view.scale;
        S.tgt.means.forEach((m, k) => { const d = Math.hypot(m[0] - x, m[1] - y); if (d < bd) { bd = d; best = k; } });
        if (best >= 0) drag = { kind: 'mean', k: best, view };
        return;
      }
      drag = { kind: 'probe', view };
      setProbe([x, y]);
    });
    cv.addEventListener('pointermove', (e) => {
      if (!drag || drag.view !== view) return;
      const rect = cv.getBoundingClientRect();
      let [x, y] = view.toWorld(e.clientX - rect.left, e.clientY - rect.top);
      x = Math.max(-5, Math.min(5, x)); y = Math.max(-5, Math.min(5, y));
      if (drag.kind === 'probe') setProbe([x, y]);
      else {
        S.tgt.means[drag.k] = [x, y];
        S.meanOverride = S.tgt.means.map((m) => m.slice());
        rows.forEach((row) => { buildRowFast(row); row.stale = true; });
        setStale(); drawDynamics();
      }
    });
    const end = () => {
      if (drag && drag.kind === 'mean') computeHeavy();
      drag = null;
    };
    cv.addEventListener('pointerup', end);
    cv.addEventListener('pointercancel', end);
  }

  function setProbe(p) {
    S.probe = p;
    rows.forEach(buildProbe);
    drawDynamics();
  }

  // ------------------------------------------------------------------ drawing: dynamics lab
  function drawDynamics() { rows.forEach(drawRow); }

  function drawRow(row) {
    if (!row.field) return;
    drawCond(row); drawField(row); drawTraj(row);
  }

  function drawDistributions(view, faint) {
    const T = R.theme();
    R.drawGMM(view, S.src, T.src, { dash: [3, 3], alpha: faint ? 0.35 : 0.6, width: 1 });
    R.drawGMM(view, S.tgt, T.tgt, { alpha: faint ? 0.45 : 0.85, width: 1.25 });
  }

  function drawHandles(view) {
    if (!S.editing) return;
    const T = R.theme();
    S.tgt.means.forEach((m) => {
      R.marker(view, m[0], m[1], 5, T.tgt, T.surface);
      const c = view.ctx; c.save(); c.strokeStyle = T.tgt; c.lineWidth = 1.5; c.beginPath(); c.arc(view.px(m[0]), view.py(m[1]), 10, 0, 2 * Math.PI); c.stroke(); c.restore();
    });
  }

  function drawCond(row) {
    const v = row.views.cond, c = v.ctx, T = R.theme(), col = rowColor(row.idx), t = S.t;
    v.resize(); v.clear(); v.grid();
    drawDistributions(v, true);
    const { X0, X1 } = row.pairs;
    c.save(); c.strokeStyle = col; c.globalAlpha = R.theme().dark ? 0.16 : 0.12; c.lineWidth = 1; c.beginPath();
    for (let i = 0; i < NPAIRS; i++) { c.moveTo(v.px(X0[2 * i]), v.py(X0[2 * i + 1])); c.lineTo(v.px(X1[2 * i]), v.py(X1[2 * i + 1])); }
    c.stroke(); c.restore();
    const Xt = new Float64Array(2 * NPAIRS);
    for (let i = 0; i < 2 * NPAIRS; i++) Xt[i] = (1 - t) * X0[i] + t * X1[i];
    R.dots(v, Xt, NPAIRS, col, 2, 0.85);
    if (row.probe) {
      const p = S.probe;
      c.save(); c.strokeStyle = T.probe; c.lineWidth = 1.2; c.globalAlpha = 0.55; c.beginPath();
      for (const q of row.probe.cond) { c.moveTo(v.px(p[0]), v.py(p[1])); c.lineTo(v.px(q[0]), v.py(q[1])); }
      c.stroke(); c.restore();
      for (const q of row.probe.cond) R.marker(v, (1 - t) * p[0] + t * q[0], (1 - t) * p[1] + t * q[1], 2.6, T.probe, T.surface);
      R.marker(v, p[0], p[1], 4.5, T.probe, T.surface);
    }
    drawHandles(v);
  }

  function heatFor(row, t) {
    if (S.heat === 'none') return null;
    const key = S.heat + '|' + Math.round(t * 1000);
    let cv = row.heatCache.get(key);
    if (!cv) {
      const f = row.field, d = 1e-4;
      const pr = f.prep(t);
      const prm = S.heat === 'dtv' ? f.prep(t - d) : null, prp = S.heat === 'dtv' ? f.prep(t + d) : null;
      cv = R.heatCanvas(f, pr, S.heat, EXTENT, prm, prp, d);
      if (row.heatCache.size > 450) row.heatCache.clear();
      row.heatCache.set(key, cv);
    }
    return cv;
  }

  function drawField(row) {
    const v = row.views.field, c = v.ctx, T = R.theme(), t = S.t;
    v.resize(); v.clear();
    const hc = heatFor(row, t);
    if (hc) R.drawHeat(v, hc);
    v.grid();
    drawDistributions(v, true);
    R.quiver(v, row.field, row.field.prep(t), 21, T.ink);
    if (row.probe) {
      const tr = row.probe.traj;
      c.save(); c.strokeStyle = T.probe; c.lineWidth = 2; c.beginPath();
      R.trajPath(c, v, tr, 1, 0, KREF, KREF); c.globalAlpha = 0.9; c.stroke(); c.restore();
      const pos = R.trajAt(tr, 1, KREF, t, new Float64Array(2));
      R.marker(v, S.probe[0], S.probe[1], 3.5, T.probe, T.surface);
      R.marker(v, pos[0], pos[1], 5, rowColor(row.idx), T.surface);
    }
    drawHandles(v);
  }

  function drawTraj(row) {
    const v = row.views.traj, c = v.ctx, T = R.theme(), col = rowColor(row.idx), t = S.t;
    v.resize(); v.clear(); v.grid();
    drawDistributions(v, true);
    if (row.ref && !row.stale) {
      const tr = row.ref.traj, kf = t * KREF;
      c.save(); c.strokeStyle = col; c.lineWidth = 1; c.globalAlpha = 0.16; c.beginPath();
      for (let i = 0; i < NP; i++) R.trajPath(c, v, tr, NP, i, KREF, kf);
      c.stroke(); c.restore();
      const pos = R.trajAt(tr, NP, KREF, t, new Float64Array(2 * NP));
      R.dots(v, pos, NP, col, 2, 0.85);
    } else if (row.ref) {
      c.save(); c.globalAlpha = 0.25; c.strokeStyle = col; c.beginPath();
      for (let i = 0; i < NP; i += 3) R.trajPath(c, v, row.ref.traj, NP, i, KREF, t * KREF);
      c.stroke(); c.restore();
    }
    if (row.probe) {
      const tr = row.probe.traj;
      c.save(); c.strokeStyle = T.probe; c.lineWidth = 1.4; c.setLineDash([3, 4]); c.globalAlpha = 0.5;
      c.beginPath(); R.trajPath(c, v, tr, 1, 0, KREF, KREF); c.stroke();
      c.setLineDash([]); c.globalAlpha = 1; c.lineWidth = 2.2; c.beginPath(); R.trajPath(c, v, tr, 1, 0, KREF, t * KREF); c.stroke();
      c.restore();
      const pos = R.trajAt(tr, 1, KREF, t, new Float64Array(2));
      R.marker(v, S.probe[0], S.probe[1], 3.5, T.probe, T.surface);
      R.marker(v, pos[0], pos[1], 5, T.probe, T.surface);
    }
    drawHandles(v);
  }

  // ------------------------------------------------------------------ sampling lab
  function updateSampling() {
    const N = STEPS[S.stepIdx];
    $('#out-steps').textContent = `${N}  (NFE: Euler ${N}, Heun ${2 * N})`;
    rows.forEach((row) => {
      if (!row.ref) return;
      const run = FM.integrate(row.field, S.X0, S.solver, N, true);
      row.run = run;
      row.runErr = FM.meanDist(run.X, row.ref.X);
      drawSamp(row);
    });
    updateErrChart();
    updateTable();
  }

  function drawSamp(row) {
    const v = row.sampView, c = v.ctx, T = R.theme(), col = rowColor(row.idx);
    v.resize(); v.clear(); v.grid();
    drawDistributions(v, true);
    if (!row.run) return;
    const N = STEPS[S.stepIdx], run = row.run, ref = row.ref.traj, len = 2 * NP;
    // all solver endpoints (sample quality)
    R.dots(v, run.X, NP, col, 1.6, 0.35);
    // reference trajectories for the highlighted subset
    c.save(); c.strokeStyle = T.muted; c.globalAlpha = 0.45; c.lineWidth = 1; c.beginPath();
    for (let i = 0; i < NSHOW; i++) R.trajPath(c, v, ref, NP, i, KREF, KREF);
    c.stroke(); c.restore();
    // solver paths
    c.save(); c.strokeStyle = col; c.lineWidth = 1.6; c.lineJoin = 'round'; c.beginPath();
    for (let i = 0; i < NSHOW; i++) {
      c.moveTo(v.px(run.traj[2 * i]), v.py(run.traj[2 * i + 1]));
      for (let k = 1; k <= N; k++) c.lineTo(v.px(run.traj[k * len + 2 * i]), v.py(run.traj[k * len + 2 * i + 1]));
    }
    c.stroke(); c.restore();
    if (S.showSteps && N <= 24) {
      c.save(); c.fillStyle = col; c.beginPath();
      for (let i = 0; i < NSHOW; i++) for (let k = 1; k < N; k++) {
        const x = v.px(run.traj[k * len + 2 * i]), y = v.py(run.traj[k * len + 2 * i + 1]);
        c.moveTo(x + 2.2, y); c.arc(x, y, 2.2, 0, 2 * Math.PI);
      }
      c.fill(); c.restore();
    }
    if (S.showErr) {
      c.save(); c.strokeStyle = T.err; c.lineWidth = 1.6; c.beginPath();
      for (let i = 0; i < NSHOW; i++) {
        c.moveTo(v.px(row.ref.X[2 * i]), v.py(row.ref.X[2 * i + 1])); c.lineTo(v.px(run.X[2 * i]), v.py(run.X[2 * i + 1]));
      }
      c.stroke(); c.restore();
    }
    for (let i = 0; i < NSHOW; i++) R.marker(v, run.X[2 * i], run.X[2 * i + 1], 2.8, col, T.surface);
    for (let i = 0; i < NSHOW; i++) R.marker(v, S.X0[2 * i], S.X0[2 * i + 1], 1.8, T.ink2, T.surface);
    const sol = FM.SOLVERS[S.solver];
    $('#samp-stat-' + row.idx).innerHTML = `${sol.label} · N=${N} · NFE=${run.nfe}<br>E‖x̂₁−x₁<sup>ref</sup>‖ = ${fmtErr(row.runErr)}`;
  }

  // ------------------------------------------------------------------ charts
  let errChart, accChart, jacChart;
  function buildCharts() {
    errChart = new FM.LineChart($('#cv-err'), {
      xLog: true, yLog: true, xLabel: 'NFE (log)', yLabel: 'E‖x̂₁ − x₁ʳᵉᶠ‖ (log)', tip: $('#tip-err'), legend: $('#legend-err'),
      tipTitle: (x) => 'NFE = ' + x, xMin: 1, xMax: 128,
      yFmt: (v, tip) => (tip ? fmtErr(v) : FM.fmtNum(v)),
    });
    const tFmt = (v, tip) => (tip ? v.toFixed(3) : +v.toFixed(2) + '');
    accChart = new FM.LineChart($('#cv-acc'), { xLabel: 't', yLabel: '평균 ‖a‖', tip: $('#tip-acc'), legend: $('#legend-acc'), tipTitle: (x) => 't = ' + x.toFixed(3), yFmt: tFmt, xFmt: (v) => v.toFixed(1), xMin: 0, xMax: 1 });
    if ($('#cv-jac')) jacChart = new FM.LineChart($('#cv-jac'), { xLabel: 't', yLabel: '평균 크기', tip: $('#tip-jac'), legend: $('#legend-jac'), tipTitle: (x) => 't = ' + x.toFixed(3), yFmt: tFmt, xFmt: (v) => v.toFixed(1), xMin: 0, xMax: 1 });
  }

  function updateErrChart() {
    const series = [];
    rows.forEach((row) => {
      if (!row.err) return;
      const nm = row.idx === 0 ? 'A' : 'B';
      series.push({ name: `${nm} · Euler`, color: rowColor(row.idx), dash: [6, 4], marker: true, points: row.err.euler.map((e) => [e.nfe, e.err]) });
      series.push({ name: `${nm} · Heun`, color: rowColor(row.idx), marker: true, points: row.err.heun.map((e) => [e.nfe, e.err]) });
    });
    series.push({ name: `목표 오차 ε = ${EPS_TARGET}`, color: R.theme().muted, dash: [2, 3], width: 1, points: [[1, EPS_TARGET], [128, EPS_TARGET]], noTip: true });
    errChart.opts.yMin = undefined;
    errChart.setSeries(series);
    const N = STEPS[S.stepIdx];
    errChart.setMarkers(rows.filter((r) => r.err).map((row) => {
      const e = row.err[S.solver].find((q) => q.N === N);
      return { x: e.nfe, y: e.err, color: rowColor(row.idx) };
    }));
  }

  function profileSeries(keyA, keyB) {
    const series = [];
    rows.forEach((row) => {
      if (!row.diag) return;
      const p = row.diag.profile, nm = row.idx === 0 ? 'A' : 'B';
      const pts = (arr) => Array.from(p.t, (t, k) => [t, arr[k]]);
      series.push({ name: `${nm} · ${keyA[1]}`, color: rowColor(row.idx), points: pts(p[keyA[0]]) });
      series.push({ name: `${nm} · ${keyB[1]}`, color: rowColor(row.idx), dash: [5, 4], points: pts(p[keyB[0]]) });
    });
    return series;
  }
  function updateProfiles() {
    accChart.setSeries(profileSeries(['aPerp', '‖a⊥‖ (방향)'], ['aPar', '‖a∥‖ (속력)']));
    if (jacChart) jacChart.setSeries(profileSeries(['jac', '‖∇ₓv‖F'], ['dtv', '‖∂ₜv‖']));
    accChart.setCursor(S.t); if (jacChart) jacChart.setCursor(S.t);
  }

  // ------------------------------------------------------------------ table & chips
  function updateTable() {
    const ready = rows.every((r) => r.diag && r.err);
    const thead = $('#metrics-table thead'), tbody = $('#metrics-table tbody');
    const dotHtml = (r) => `<span class="dot" style="background:${rowColor(r)};width:10px;height:10px;margin-right:6px"></span>`;
    thead.innerHTML = `<tr><th>지표</th>${rows.map((r) => `<th>${dotHtml(r.idx)}${rowName(r.idx)}</th>`).join('')}</tr>`;
    if (!ready) { tbody.innerHTML = `<tr><td colspan="3">계산 중…</td></tr>`; return; }
    const N = STEPS[S.stepIdx];
    const errAt = (row, m) => row.err[m].find((q) => q.N === N).err;
    const nfeStr = (v) => (v === Infinity ? '> 128' : isFinite(v) ? v.toFixed(1) : '—');
    const lines = [
      ['Straightness S', 'E∫‖(x₁−x₀) − v‖² dt — 0이면 등속 직선', (r) => r.diag.straightness, (v) => fmt(v, 3)],
      ['총 회전각 Θ', 'E∫ κ ds = E∫‖a⊥‖/‖v‖ dt', (r) => r.diag.turning, (v) => `${fmt(v, 3)} rad (${fmt((v * 180) / Math.PI, 0)}°)`],
      [`Euler 오차 (N=${N}, NFE=${N})`, 'E‖x̂₁ − x₁ʳᵉᶠ‖', (r) => errAt(r, 'euler'), fmtErr],
      [`Heun 오차 (N=${N}, NFE=${2 * N})`, 'E‖x̂₁ − x₁ʳᵉᶠ‖', (r) => errAt(r, 'heun'), fmtErr],
      [`ε=${EPS_TARGET} 달성 NFE · Euler`, '오차 곡선의 log–log 보간', (r) => nfeFor(r.err.euler, EPS_TARGET), nfeStr],
      [`ε=${EPS_TARGET} 달성 NFE · Heun`, '오차 곡선의 log–log 보간', (r) => nfeFor(r.err.heun, EPS_TARGET), nfeStr],
      ['Reference 자체 오차', `RK4 ${KREF} vs ${4 * KREF} step (150 입자)`, (r) => r.refCheck, fmtErr],
    ];
    tbody.innerHTML = lines.map(([name, desc, get, f], li) => {
      const vals = rows.map(get);
      const cmp = li < lines.length - 1;
      const best = cmp ? Math.min(...vals) : null;
      return `<tr><td>${name}<span class="tdesc">${desc}</span></td>${vals.map((v) => `<td>${cmp && v === best && vals[0] !== vals[1] ? `<span class="better">${f(v)}</span>` : f(v)}</td>`).join('')}</tr>`;
    }).join('');
  }

  function updateChips() {
    rows.forEach((row) => {
      const ch = $('.chips', row.el);
      if (!row.diag || row.stale) { ch.innerHTML = `<span class="mchip">cost <b>${fmt(row.coupling.cost, 2)}</b></span><span class="mchip">계산 중…</span>`; return; }
      ch.innerHTML = `<span class="mchip" title="E‖X₁−X₀‖²">cost <b>${fmt(row.coupling.cost, 2)}</b></span>` +
        `<span class="mchip" title="Straightness">S <b>${fmt(row.diag.straightness, 3)}</b></span>` +
        `<span class="mchip" title="평균 총 회전각">Θ <b>${fmt((row.diag.turning * 180) / Math.PI, 0)}°</b></span>` +
        `<span class="mchip" title="ε=${EPS_TARGET} 달성에 필요한 Euler NFE">Euler NFE@ε <b>${(() => { const v = nfeFor(row.err.euler, EPS_TARGET); return v === Infinity ? '>128' : v.toFixed(0); })()}</b></span>`;
    });
  }

  // ------------------------------------------------------------------ busy indicator
  function busy(msg) {
    const el = $('#busy');
    if (!msg) { el.hidden = true; return; }
    $('#busy-text').textContent = msg; el.hidden = false;
  }

  // ------------------------------------------------------------------ global controls
  function fillSelect(sel, obj) { for (const [k, v] of Object.entries(obj)) sel.add(new Option(v.label, k)); }

  function syncGlobalControls() {
    $('#sel-source').value = S.source; $('#sel-target').value = S.target;
    $('#rng-sigma').value = S.sigma; $('#out-sigma').textContent = (+S.sigma).toFixed(2);
    $('#sel-heat').value = S.heat;
    $('#rng-t').value = S.t; $('#out-t').textContent = S.t.toFixed(3);
    $('#rng-steps').value = S.stepIdx;
    $$('.seg-btn').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.solver === S.solver)));
    const hs = { density: 'p_t (정규화)', speed: '‖v‖ → 0…' + R.HEAT_SCALE.speed + '+', jac: '‖∇v‖ → 0…' + R.HEAT_SCALE.jac + '+', dtv: '‖∂ₜv‖ → 0…' + R.HEAT_SCALE.dtv + '+', none: '' };
    rows.forEach((row) => { const el = $('.heat-scale', row.el); el.innerHTML = S.heat === 'none' ? '' : `<i></i>${hs[S.heat]}`; });
  }

  function rebuildAll() {
    buildDistributions();
    rows.forEach(buildRowFast);
    syncRowControls(); syncGlobalControls();
    drawDynamics();
    updateChips();
    computeHeavy();
  }

  function applyScenario(name) {
    const sc = SCENARIOS[name];
    S.source = sc.source; S.target = sc.target; S.sigma = sc.sigma; S.t = sc.t; S.meanOverride = null;
    S.probe = sc.probe ? sc.probe.slice() : null; S.stepIdx = sc.stepIdx;
    sc.rows.forEach((rc, i) => Object.assign(rows[i].cfg, rc));
    $$('.chip[data-scenario]').forEach((b) => b.classList.toggle('active', b.dataset.scenario === name));
    rebuildAll();
  }

  function setT(t) {
    S.t = Math.min(Math.max(t, 0), 1);
    $('#rng-t').value = S.t; $('#out-t').textContent = S.t.toFixed(3);
    drawDynamics();
    if (accChart) accChart.setCursor(S.t);
    if (jacChart) jacChart.setCursor(S.t);
  }

  let lastFrame = 0, holdUntil = 0;
  function loop(ts) {
    if (!S.playing) return;
    const dt = lastFrame ? Math.min((ts - lastFrame) / 1000, 0.05) : 0;
    lastFrame = ts;
    if (ts >= holdUntil) {
      let t;
      if (S.t >= 1) t = 0; // restart after holding on the final frame
      else {
        t = S.t + dt * 0.22;
        if (t >= 1) { t = 1; holdUntil = ts + 900; }
      }
      setT(t);
    }
    requestAnimationFrame(loop);
  }
  function setPlaying(p) {
    S.playing = p;
    $('#btn-play').textContent = p ? '❚❚' : '▶';
    $('#btn-play').setAttribute('aria-label', p ? 'Pause' : 'Play');
    if (p) { if (S.t >= 1) S.t = 0; lastFrame = 0; holdUntil = 0; requestAnimationFrame(loop); }
  }

  function bindControls() {
    fillSelect($('#sel-source'), FM.SOURCES);
    fillSelect($('#sel-target'), FM.TARGETS);
    $('#sel-source').addEventListener('change', (e) => { S.source = e.target.value; clearScenario(); rebuildAll(); });
    $('#sel-target').addEventListener('change', (e) => { S.target = e.target.value; S.meanOverride = null; clearScenario(); rebuildAll(); });
    $('#rng-sigma').addEventListener('input', (e) => {
      S.sigma = +e.target.value; $('#out-sigma').textContent = S.sigma.toFixed(2);
      const keep = S.meanOverride; buildDistributions(); S.meanOverride = keep;
      rows.forEach((row) => { buildRowFast(row); row.stale = true; }); setStale(); drawDynamics();
    });
    $('#rng-sigma').addEventListener('change', () => { clearScenario(); rebuildAll(); });
    $('#sel-heat').addEventListener('change', (e) => { S.heat = e.target.value; syncGlobalControls(); drawDynamics(); });
    $('#rng-t').addEventListener('input', (e) => { setPlaying(false); setT(+e.target.value); });
    $$('[data-t]').forEach((b) => b.addEventListener('click', () => { setPlaying(false); setT(+b.dataset.t); }));
    $('#btn-play').addEventListener('click', () => setPlaying(!S.playing));
    $('#btn-edit').addEventListener('click', () => {
      S.editing = !S.editing; $('#btn-edit').setAttribute('aria-pressed', String(S.editing));
      document.body.classList.toggle('editing', S.editing); drawDynamics();
    });
    $('#btn-clear-probe').addEventListener('click', () => setProbe(null));
    $('#btn-reset').addEventListener('click', () => applyScenario('basic'));
    $('#rng-steps').max = STEPS.length - 1;
    $('#rng-steps').addEventListener('input', (e) => { S.stepIdx = +e.target.value; updateSampling(); });
    $$('.seg-btn').forEach((b) => b.addEventListener('click', () => { S.solver = b.dataset.solver; syncGlobalControls(); updateSampling(); }));
    $('#chk-steps').addEventListener('change', (e) => { S.showSteps = e.target.checked; rows.forEach(drawSamp); });
    $('#chk-errvec').addEventListener('change', (e) => { S.showErr = e.target.checked; rows.forEach(drawSamp); });
    $$('.chip[data-scenario]').forEach((b) => b.addEventListener('click', () => { applyScenario(b.dataset.scenario); document.getElementById('lab-dynamics').scrollIntoView({ behavior: 'smooth' }); }));
    document.addEventListener('keydown', (e) => {
      if (e.target.matches('input, select, textarea')) return;
      if (e.code === 'Space' && document.activeElement === document.body) { e.preventDefault(); setPlaying(!S.playing); }
    });
    $('#theme-toggle').addEventListener('click', () => {
      const cur = R.theme().dark;
      document.documentElement.dataset.theme = cur ? 'light' : 'dark';
      try { localStorage.setItem('fm-theme', document.documentElement.dataset.theme); } catch (e) { /* ignore */ }
      onThemeChange();
    });
    matchMedia('(prefers-color-scheme: dark)').addEventListener('change', onThemeChange);
    let rt = null;
    window.addEventListener('resize', () => { clearTimeout(rt); rt = setTimeout(redrawAll, 80); });
  }
  function clearScenario() { $$('.chip[data-scenario]').forEach((b) => b.classList.remove('active')); }

  function onThemeChange() {
    R.readTheme();
    rows.forEach((row) => { row.heatCache.clear(); $('.dot', row.el).style.background = rowColor(row.idx); $(`[data-row-dot="${row.idx}"]`).style.background = rowColor(row.idx); });
    redrawAll();
  }
  function redrawAll() {
    drawDynamics(); rows.forEach(drawSamp);
    updateErrChart(); updateProfiles(); updateTable();
  }

  // ------------------------------------------------------------------ observations
  function renderMath(el) {
    if (window.renderMathInElement) {
      window.renderMathInElement(el, { delimiters: [{ left: '\\[', right: '\\]', display: true }, { left: '\\(', right: '\\)', display: false }], throwOnError: false });
    }
  }

  async function buildObservations() {
    const host = $('#obs-list'), more = $('#obs-more');
    const OBS = window.FM_OBSERVATIONS || [];
    const card = (o, i) => `<article class="obs" id="obs-${i}"><h4>${o.title}</h4><div class="obs-body"><p class="muted">수치 계산 중…</p></div>${o.scenario ? `<button type="button" class="btn" data-apply="${o.scenario}">이 설정으로 보기 ↑</button>` : ''}</article>`;
    host.innerHTML = OBS.map((o, i) => (o.extra && more ? '' : card(o, i))).join('');
    if (more) more.innerHTML = OBS.map((o, i) => (o.extra ? card(o, i) : '')).join('');
    $$('[data-apply]', host.parentNode).forEach((b) => b.addEventListener('click', () => { applyScenario(b.dataset.apply); document.getElementById('lab-dynamics').scrollIntoView({ behavior: 'smooth' }); }));
    for (let i = 0; i < OBS.length; i++) {
      await new Promise((res) => setTimeout(res, 30));
      const o = OBS[i];
      const body = $(`#obs-${i} .obs-body`);
      try {
        const data = await o.compute({ summarize, nfeFor, SCENARIOS, STEPS, EPS: EPS_TARGET });
        body.innerHTML = o.render(data);
        renderMath(body);
      } catch (err) {
        body.innerHTML = `<p class="muted">계산 실패: ${String(err && err.message || err)}</p>`;
        console.error(err);
      }
    }
  }

  // ------------------------------------------------------------------ init
  function init() {
    try { const th = localStorage.getItem('fm-theme'); if (th) document.documentElement.dataset.theme = th; } catch (e) { /* ignore */ }
    R.readTheme();
    buildRowsDom();
    buildCharts();
    bindControls();
    $$('[data-row-dot]').forEach((d) => { d.style.background = rowColor(+d.dataset.rowDot); });
    applyScenario('basic');
    renderMath(document.body);
    // observation numbers are computed after the main labs are ready
    const startObs = () => { if (S.job && rows.every((r) => r.err)) buildObservations(); else setTimeout(startObs, 300); };
    setTimeout(startObs, 600);
  }

  window.FM_APP = { S, rows, summarize, nfeFor, SCENARIOS, applyScenario, STEPS };
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init); else init();
})();
