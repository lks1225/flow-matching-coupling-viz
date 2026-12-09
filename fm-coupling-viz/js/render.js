/*
 * render.js — canvas helpers for the 2D panels: world<->pixel view, theme colours, ellipses,
 * heatmaps and quiver plots.
 */
(function (root) {
  'use strict';
  const FM = root.FM;
  const M2 = FM.M2;

  // ---------- theme ----------
  let THEME = null;
  function hexToRgb(h) {
    h = h.trim();
    if (h.startsWith('rgb')) { const m = h.match(/[\d.]+/g).map(Number); return m.slice(0, 3); }
    if (h.length === 4) h = '#' + h[1] + h[1] + h[2] + h[2] + h[3] + h[3];
    return [parseInt(h.slice(1, 3), 16), parseInt(h.slice(3, 5), 16), parseInt(h.slice(5, 7), 16)];
  }
  function rgba(c, a) { const [r, g, b] = hexToRgb(c); return `rgba(${r},${g},${b},${a})`; }
  function readTheme() {
    const cs = getComputedStyle(document.documentElement);
    const v = (n) => cs.getPropertyValue(n).trim();
    THEME = {
      surface: v('--surface'), ink: v('--ink'), ink2: v('--ink-2'), muted: v('--muted'), grid: v('--grid'), axis: v('--axis'),
      a: v('--series-a'), b: v('--series-b'), src: v('--src'), tgt: v('--tgt'), probe: v('--probe'), err: v('--err'),
      heatLo: hexToRgb(v('--heat-lo')), heatHi: hexToRgb(v('--heat-hi')),
      dark: document.documentElement.dataset.theme === 'dark' ||
        (document.documentElement.dataset.theme !== 'light' && matchMedia('(prefers-color-scheme: dark)').matches),
    };
    return THEME;
  }
  const theme = () => THEME || readTheme();

  // ---------- view ----------
  class View {
    constructor(canvas, extent) {
      this.canvas = canvas;
      this.ctx = canvas.getContext('2d');
      this.extent = extent || 5.6;
      this.resize();
    }
    resize() {
      const r = this.canvas.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.max(1, Math.round(r.width)), h = Math.max(1, Math.round(r.height || r.width));
      if (this.canvas.width !== Math.round(w * dpr) || this.canvas.height !== Math.round(h * dpr)) {
        this.canvas.width = Math.round(w * dpr); this.canvas.height = Math.round(h * dpr);
      }
      this.w = w; this.h = h; this.dpr = dpr;
      this.scale = Math.min(w, h) / (2 * this.extent);
      this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }
    px(x) { return this.w / 2 + x * this.scale; }
    py(y) { return this.h / 2 - y * this.scale; }
    toWorld(cx, cy) { return [(cx - this.w / 2) / this.scale, -(cy - this.h / 2) / this.scale]; }
    clear() {
      const c = this.ctx, T = theme();
      c.fillStyle = T.surface; c.fillRect(0, 0, this.w, this.h);
    }
    grid() {
      const c = this.ctx, T = theme();
      c.save(); c.strokeStyle = T.grid; c.lineWidth = 1;
      c.beginPath();
      for (let k = -5; k <= 5; k++) {
        if (k === 0) continue;
        c.moveTo(Math.round(this.px(k)) + 0.5, 0); c.lineTo(Math.round(this.px(k)) + 0.5, this.h);
        c.moveTo(0, Math.round(this.py(k)) + 0.5); c.lineTo(this.w, Math.round(this.py(k)) + 0.5);
      }
      c.globalAlpha = 0.55; c.stroke();
      c.globalAlpha = 1; c.strokeStyle = T.axis; c.beginPath();
      c.moveTo(Math.round(this.px(0)) + 0.5, 0); c.lineTo(Math.round(this.px(0)) + 0.5, this.h);
      c.moveTo(0, Math.round(this.py(0)) + 0.5); c.lineTo(this.w, Math.round(this.py(0)) + 0.5);
      c.globalAlpha = 0.6; c.stroke();
      c.restore();
    }
  }

  /** k-sigma ellipse of N(mean, cov) */
  function ellipse(view, mean, cov, k, stroke, opts) {
    opts = opts || {};
    const c = view.ctx;
    const L = M2.chol(cov);
    c.save();
    c.beginPath();
    for (let s = 0; s <= 64; s++) {
      const th = (2 * Math.PI * s) / 64, u = Math.cos(th) * k, v = Math.sin(th) * k;
      const x = mean[0] + L[0] * u, y = mean[1] + L[2] * u + L[3] * v;
      if (s === 0) c.moveTo(view.px(x), view.py(y)); else c.lineTo(view.px(x), view.py(y));
    }
    c.closePath();
    if (opts.fill) { c.fillStyle = opts.fill; c.fill(); }
    c.strokeStyle = stroke; c.lineWidth = opts.width || 1.25;
    if (opts.dash) c.setLineDash(opts.dash);
    c.globalAlpha = opts.alpha === undefined ? 1 : opts.alpha;
    c.stroke();
    c.restore();
  }

  function drawGMM(view, g, color, opts) {
    for (let k = 0; k < g.weights.length; k++) ellipse(view, g.means[k], g.covs[k], 2, color, opts);
  }

  function dots(view, X, n, color, r, alpha) {
    const c = view.ctx;
    c.save(); c.fillStyle = color; c.globalAlpha = alpha === undefined ? 1 : alpha;
    c.beginPath();
    for (let i = 0; i < n; i++) {
      const x = view.px(X[2 * i]), y = view.py(X[2 * i + 1]);
      c.moveTo(x + r, y); c.arc(x, y, r, 0, 2 * Math.PI);
    }
    c.fill(); c.restore();
  }

  function marker(view, x, y, r, fill, ring) {
    const c = view.ctx;
    c.save();
    c.beginPath(); c.arc(view.px(x), view.py(y), r + 2, 0, 2 * Math.PI); c.fillStyle = ring || theme().surface; c.fill();
    c.beginPath(); c.arc(view.px(x), view.py(y), r, 0, 2 * Math.PI); c.fillStyle = fill; c.fill();
    c.restore();
  }

  function arrow(c, x0, y0, x1, y1, head) {
    const dx = x1 - x0, dy = y1 - y0, L = Math.hypot(dx, dy);
    if (L < 0.5) return;
    const ux = dx / L, uy = dy / L, hh = Math.min(head, L * 0.6);
    c.moveTo(x0, y0); c.lineTo(x1, y1);
    c.moveTo(x1, y1); c.lineTo(x1 - hh * ux + hh * 0.5 * uy, y1 - hh * uy - hh * 0.5 * ux);
    c.moveTo(x1, y1); c.lineTo(x1 - hh * ux - hh * 0.5 * uy, y1 - hh * uy + hh * 0.5 * ux);
  }

  // ---------- heatmap ----------
  const HEAT_RES = 72;
  /** tone-mapping constants for the absolute scales (density is normalised per frame) */
  const HEAT_SCALE = { speed: 6, jac: 3, dtv: 6 };

  /**
   * Compute a heat field on an HEAT_RES^2 grid. Returns an offscreen canvas.
   * prm / prp are preps at t ± δ (only for 'dtv').
   */
  function heatCanvas(field, pr, mode, extent, prm, prp, delta) {
    const N = HEAT_RES, vals = new Float32Array(N * N);
    const scratch = new Float64Array(field.R);
    const tmp = new Float64Array(2), o1 = new Float64Array(2), o2 = new Float64Array(2);
    let vmax = 0;
    for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
      const x = -extent + (2 * extent * (i + 0.5)) / N, y = extent - (2 * extent * (j + 0.5)) / N;
      let v;
      if (mode === 'density') v = Math.exp(field.logDensity(pr, x, y));
      else if (mode === 'speed') { const f = field.full(pr, x, y, scratch); v = Math.hypot(f.vx, f.vy); }
      else if (mode === 'jac') { const f = field.full(pr, x, y, scratch); v = M2.frob(f.J); }
      else if (mode === 'dtv') {
        tmp[0] = x; tmp[1] = y;
        field.velocity(prp, tmp, o1, 1); field.velocity(prm, tmp, o2, 1);
        v = Math.hypot(o1[0] - o2[0], o1[1] - o2[1]) / (2 * delta);
      }
      vals[j * N + i] = v; if (v > vmax) vmax = v;
    }
    const cv = document.createElement('canvas'); cv.width = N; cv.height = N;
    const ctx = cv.getContext('2d'), img = ctx.createImageData(N, N);
    const T = theme(), lo = T.heatLo, hi = T.heatHi;
    for (let k = 0; k < N * N; k++) {
      let s;
      if (mode === 'density') s = Math.sqrt(vals[k] / (vmax || 1));
      else s = 1 - Math.exp(-vals[k] / HEAT_SCALE[mode]);
      s = Math.min(Math.max(s, 0), 1) * 0.9;
      img.data[4 * k] = lo[0] + (hi[0] - lo[0]) * s;
      img.data[4 * k + 1] = lo[1] + (hi[1] - lo[1]) * s;
      img.data[4 * k + 2] = lo[2] + (hi[2] - lo[2]) * s;
      img.data[4 * k + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
    return cv;
  }

  function drawHeat(view, cv) {
    const c = view.ctx;
    c.save(); c.imageSmoothingEnabled = true; c.imageSmoothingQuality = 'high';
    const e = view.extent;
    c.drawImage(cv, view.px(-e), view.py(e), view.px(e) - view.px(-e), view.py(-e) - view.py(e));
    c.restore();
  }

  /** quiver plot of v_t; arrows fade where p_t is negligible */
  function quiver(view, field, pr, n, color) {
    const c = view.ctx, e = view.extent * 0.96;
    const cell = (2 * e) / n, cellPx = cell * view.scale;
    const pts = [];
    let dmax = 0;
    const scratch = new Float64Array(field.R);
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
      const x = -e + cell * (i + 0.5), y = -e + cell * (j + 0.5);
      const f = field.full(pr, x, y, scratch);
      const d = Math.exp(f.logp);
      if (d > dmax) dmax = d;
      pts.push([x, y, f.vx, f.vy, d]);
    }
    c.save(); c.strokeStyle = color; c.lineCap = 'round';
    const buckets = [0.18, 0.4, 0.7, 1];
    for (let b = 0; b < buckets.length; b++) {
      c.beginPath();
      for (const [x, y, vx, vy, d] of pts) {
        const w = Math.pow(d / (dmax || 1), 0.35);
        const alpha = 0.12 + 0.88 * w;
        const bi = alpha < 0.3 ? 0 : alpha < 0.55 ? 1 : alpha < 0.8 ? 2 : 3;
        if (bi !== b) continue;
        const sp = Math.hypot(vx, vy);
        const len = Math.min(cellPx * 0.95, (sp / 7) * cellPx * 1.6);
        if (sp < 1e-9) continue;
        const x0 = view.px(x) - (vx / sp) * len * 0.5, y0 = view.py(y) + (vy / sp) * len * 0.5;
        arrow(c, x0, y0, x0 + (vx / sp) * len, y0 - (vy / sp) * len, Math.max(3, Math.min(6, len * 0.35)));
      }
      c.globalAlpha = buckets[b]; c.lineWidth = 1.3; c.stroke();
    }
    c.restore();
  }

  /** polyline through the states of one particle in a recorded trajectory, up to fractional step kf */
  function trajPath(c, view, traj, n, i, K, kf) {
    const len = 2 * n, kEnd = Math.min(Math.floor(kf), K);
    c.moveTo(view.px(traj[2 * i]), view.py(traj[2 * i + 1]));
    for (let k = 1; k <= kEnd; k++) c.lineTo(view.px(traj[k * len + 2 * i]), view.py(traj[k * len + 2 * i + 1]));
    if (kf > kEnd && kEnd < K) {
      const f = kf - kEnd, a = kEnd * len + 2 * i, b = (kEnd + 1) * len + 2 * i;
      c.lineTo(view.px(traj[a] + f * (traj[b] - traj[a])), view.py(traj[a + 1] + f * (traj[b + 1] - traj[a + 1])));
    }
  }

  function trajAt(traj, n, K, t, out) {
    const len = 2 * n, kf = Math.min(Math.max(t, 0), 1) * K, k = Math.min(Math.floor(kf), K - 1), f = kf - k;
    for (let i = 0; i < len; i++) out[i] = traj[k * len + i] + f * (traj[(k + 1) * len + i] - traj[k * len + i]);
    return out;
  }

  FM.render = { theme, readTheme, rgba, hexToRgb, View, ellipse, drawGMM, dots, marker, arrow, heatCanvas, drawHeat, quiver, trajPath, trajAt, HEAT_SCALE };
})(typeof window !== 'undefined' ? window : globalThis);
