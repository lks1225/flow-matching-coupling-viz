/*
 * charts.js — a small canvas line chart (linear / log axes, crosshair + tooltip, HTML legend).
 */
(function (root) {
  'use strict';
  const FM = root.FM;

  function niceLinearTicks(lo, hi, count) {
    const span = hi - lo || 1;
    const step0 = span / Math.max(count, 1);
    const mag = Math.pow(10, Math.floor(Math.log10(step0)));
    const err = step0 / mag;
    const step = (err >= 7.5 ? 10 : err >= 3.5 ? 5 : err >= 1.5 ? 2 : 1) * mag;
    const ticks = [];
    for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9 * step; v += step) ticks.push(+v.toPrecision(12));
    return ticks;
  }
  function logTicks(lo, hi) {
    const major = [], minor = [];
    for (let e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e++) {
      for (const m of [1, 2, 5]) {
        const v = m * Math.pow(10, e);
        if (v < lo * 0.999 || v > hi * 1.001) continue;
        (m === 1 ? major : minor).push(v);
      }
    }
    return { major, minor };
  }
  function fmtNum(v) {
    if (v === 0) return '0';
    const a = Math.abs(v);
    if (a >= 1000 || a < 0.01) {
      const e = Math.floor(Math.log10(a)), m = v / Math.pow(10, e);
      return (Math.abs(m - 1) < 1e-9 ? '' : m.toFixed(0) + '×') + '10' + String(e).replace('-', '⁻').replace(/\d/g, (d) => '⁰¹²³⁴⁵⁶⁷⁸⁹'[d]);
    }
    return +v.toPrecision(3) + '';
  }

  class LineChart {
    constructor(canvas, opts) {
      this.canvas = canvas; this.ctx = canvas.getContext('2d');
      this.opts = Object.assign({ xLog: false, yLog: false, xLabel: '', yLabel: '', xFmt: fmtNum, yFmt: fmtNum, tipTitle: (x) => 'x = ' + fmtNum(x) }, opts);
      this.series = []; this.cursorX = null; this.markers = []; this.hoverX = null;
      this.tip = opts.tip; this.legend = opts.legend;
      canvas.addEventListener('mousemove', (e) => this.onMove(e));
      canvas.addEventListener('mouseleave', () => { this.hoverX = null; if (this.tip) this.tip.hidden = true; this.draw(); });
    }
    setSeries(series) { this.series = series; this.renderLegend(); this.draw(); }
    setCursor(x) { this.cursorX = x; this.draw(); }
    setMarkers(m) { this.markers = m; this.draw(); }

    renderLegend() {
      if (!this.legend) return;
      this.legend.innerHTML = this.series.filter((s) => !s.hideLegend).map((s) => {
        const dash = s.dash && s.dash.length ? `stroke-dasharray="${s.dash.join(' ')}"` : '';
        return `<span><svg width="26" height="10" aria-hidden="true"><line x1="1" y1="5" x2="25" y2="5" stroke="${s.color}" stroke-width="2" ${dash} stroke-linecap="round"/>${s.marker ? `<circle cx="13" cy="5" r="3" fill="${s.color}"/>` : ''}</svg>${s.name}</span>`;
      }).join('');
    }

    layout() {
      const r = this.canvas.getBoundingClientRect(), dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.max(1, Math.round(r.width)), h = Math.max(1, Math.round(r.height));
      if (this.canvas.width !== Math.round(w * dpr) || this.canvas.height !== Math.round(h * dpr)) { this.canvas.width = Math.round(w * dpr); this.canvas.height = Math.round(h * dpr); }
      this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      this.w = w; this.h = h;
      this.m = { l: 52, r: 14, t: 10, b: 40 };
      const xs = [], ys = [];
      for (const s of this.series) for (const [x, y] of s.points) { if (isFinite(x) && isFinite(y) && (!this.opts.yLog || y > 0)) { xs.push(x); ys.push(y); } }
      if (!xs.length) return false;
      let x0 = this.opts.xMin !== undefined ? this.opts.xMin : Math.min(...xs), x1 = this.opts.xMax !== undefined ? this.opts.xMax : Math.max(...xs);
      let y0 = this.opts.yMin !== undefined ? this.opts.yMin : Math.min(...ys), y1 = Math.max(...ys);
      if (this.opts.yLog) { y0 = Math.pow(10, Math.floor(Math.log10(y0) * 2) / 2); y1 = Math.pow(10, Math.ceil(Math.log10(y1) * 2) / 2); }
      else { y0 = Math.min(0, y0); y1 = y1 * 1.08 || 1; }
      this.dom = { x0, x1, y0, y1 };
      return true;
    }
    X(x) { const { x0, x1 } = this.dom, m = this.m; const f = this.opts.xLog ? (Math.log(x) - Math.log(x0)) / (Math.log(x1) - Math.log(x0)) : (x - x0) / (x1 - x0); return m.l + f * (this.w - m.l - m.r); }
    Y(y) { const { y0, y1 } = this.dom, m = this.m; const f = this.opts.yLog ? (Math.log(y) - Math.log(y0)) / (Math.log(y1) - Math.log(y0)) : (y - y0) / (y1 - y0); return this.h - m.b - f * (this.h - m.t - m.b); }
    invX(px) { const { x0, x1 } = this.dom, m = this.m; const f = (px - m.l) / (this.w - m.l - m.r); return this.opts.xLog ? Math.exp(Math.log(x0) + f * (Math.log(x1) - Math.log(x0))) : x0 + f * (x1 - x0); }

    draw() {
      const c = this.ctx, T = FM.render.theme();
      if (!this.layout()) { c.clearRect(0, 0, this.w || 0, this.h || 0); return; }
      const { x0, x1, y0, y1 } = this.dom, m = this.m;
      c.clearRect(0, 0, this.w, this.h);
      c.fillStyle = T.surface; c.fillRect(0, 0, this.w, this.h);
      c.font = '11px ' + getComputedStyle(document.body).fontFamily;
      // grid + ticks
      c.lineWidth = 1;
      const yt = this.opts.yLog ? logTicks(y0, y1) : { major: niceLinearTicks(y0, y1, 5), minor: [] };
      const xt = this.opts.xLog ? logTicks(x0, x1) : { major: niceLinearTicks(x0, x1, 6), minor: [] };
      c.strokeStyle = T.grid;
      c.beginPath();
      for (const v of yt.major.concat(yt.minor)) { const y = Math.round(this.Y(v)) + 0.5; c.moveTo(m.l, y); c.lineTo(this.w - m.r, y); }
      c.stroke();
      c.fillStyle = T.muted; c.textAlign = 'right'; c.textBaseline = 'middle';
      for (const v of yt.major) c.fillText(this.opts.yFmt(v), m.l - 6, this.Y(v));
      if (this.opts.yLog && yt.major.length < 3) for (const v of yt.minor) c.fillText(this.opts.yFmt(v), m.l - 6, this.Y(v));
      c.textAlign = 'center'; c.textBaseline = 'top';
      for (const v of xt.major.concat(this.opts.xLog ? xt.minor : [])) c.fillText(this.opts.xFmt(v), this.X(v), this.h - m.b + 6);
      c.strokeStyle = T.axis; c.beginPath(); c.moveTo(m.l, this.h - m.b + 0.5); c.lineTo(this.w - m.r, this.h - m.b + 0.5); c.stroke();
      // axis labels
      c.fillStyle = T.ink2; c.textAlign = 'center'; c.textBaseline = 'bottom';
      c.fillText(this.opts.xLabel, m.l + (this.w - m.l - m.r) / 2, this.h - 2);
      c.save(); c.translate(12, m.t + (this.h - m.t - m.b) / 2); c.rotate(-Math.PI / 2); c.textBaseline = 'middle'; c.fillText(this.opts.yLabel, 0, 0); c.restore();

      c.save(); c.beginPath(); c.rect(m.l, m.t - 4, this.w - m.l - m.r + 4, this.h - m.t - m.b + 8); c.clip();
      // cursor
      if (this.cursorX !== null && this.cursorX >= x0 && this.cursorX <= x1) {
        c.strokeStyle = T.ink2; c.setLineDash([3, 3]); c.globalAlpha = 0.7;
        c.beginPath(); c.moveTo(Math.round(this.X(this.cursorX)) + 0.5, m.t); c.lineTo(Math.round(this.X(this.cursorX)) + 0.5, this.h - m.b); c.stroke();
        c.setLineDash([]); c.globalAlpha = 1;
      }
      // series
      for (const s of this.series) {
        c.strokeStyle = s.color; c.lineWidth = s.width || 2; c.setLineDash(s.dash || []); c.lineJoin = 'round'; c.lineCap = 'round';
        c.globalAlpha = s.alpha === undefined ? 1 : s.alpha;
        c.beginPath(); let started = false;
        for (const [x, y] of s.points) {
          if (!(isFinite(y) && (!this.opts.yLog || y > 0))) { started = false; continue; }
          if (!started) { c.moveTo(this.X(x), this.Y(y)); started = true; } else c.lineTo(this.X(x), this.Y(y));
        }
        c.stroke(); c.setLineDash([]);
        if (s.marker) {
          for (const [x, y] of s.points) {
            if (!(y > 0 || !this.opts.yLog)) continue;
            c.beginPath(); c.arc(this.X(x), this.Y(y), 3.2, 0, 2 * Math.PI); c.fillStyle = T.surface; c.fill();
            c.beginPath(); c.arc(this.X(x), this.Y(y), 2.4, 0, 2 * Math.PI); c.fillStyle = s.color; c.fill();
          }
        }
        c.globalAlpha = 1;
      }
      // highlighted markers (e.g. current N)
      for (const mk of this.markers) {
        if (!(mk.y > 0 || !this.opts.yLog)) continue;
        c.beginPath(); c.arc(this.X(mk.x), this.Y(mk.y), 6.5, 0, 2 * Math.PI); c.fillStyle = T.surface; c.fill();
        c.beginPath(); c.arc(this.X(mk.x), this.Y(mk.y), 5, 0, 2 * Math.PI); c.fillStyle = mk.color; c.fill();
      }
      // hover crosshair
      if (this.hoverX !== null) {
        c.strokeStyle = T.muted; c.globalAlpha = 0.6; c.beginPath();
        c.moveTo(Math.round(this.X(this.hoverX)) + 0.5, m.t); c.lineTo(Math.round(this.X(this.hoverX)) + 0.5, this.h - m.b); c.stroke(); c.globalAlpha = 1;
      }
      c.restore();
    }

    onMove(e) {
      if (!this.dom || !this.series.length) return;
      const r = this.canvas.getBoundingClientRect(), px = e.clientX - r.left;
      if (px < this.m.l || px > this.w - this.m.r) { this.hoverX = null; if (this.tip) this.tip.hidden = true; this.draw(); return; }
      // snap to the nearest x present in the data
      let best = null, bd = Infinity;
      for (const s of this.series) for (const [x] of s.points) { const d = Math.abs(this.X(x) - px); if (d < bd) { bd = d; best = x; } }
      this.hoverX = best; this.draw();
      if (!this.tip) return;
      const rows = [];
      for (const s of this.series) {
        if (s.noTip) continue;
        let p = null, pd = Infinity;
        for (const q of s.points) { const d = Math.abs(q[0] - best); if (d < pd) { pd = d; p = q; } }
        if (p && pd <= Math.abs(best) * 1e-6 + 1e-9) rows.push(`<div class="tt-r"><span class="tt-sw" style="background:${s.color}"></span>${s.name}<b>${this.opts.yFmt(p[1], true)}</b></div>`);
      }
      this.tip.innerHTML = `<div class="tt-h">${this.opts.tipTitle(best)}</div>` + rows.join('');
      this.tip.hidden = false;
      const tw = this.tip.offsetWidth, X = this.X(best);
      this.tip.style.left = (X + 14 + tw > this.w ? X - 14 - tw : X + 14) + 'px';
      this.tip.style.top = '12px';
    }
  }

  FM.LineChart = LineChart;
  FM.fmtNum = fmtNum;
})(typeof window !== 'undefined' ? window : globalThis);
