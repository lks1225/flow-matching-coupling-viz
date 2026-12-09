/*
 * field.js — closed-form marginal velocity field of linear-interpolation Flow Matching.
 *
 * With X_t = (1-t) X0 + t X1 and U = X1 - X0, inside pair component r the pair (X_t, U) is jointly
 * Gaussian, so
 *     X_t | r ~ N(M_r(t), C_r(t)),
 *       M_r = (1-t) mu0 + t mu1,
 *       C_r = (1-t)^2 S0 + t^2 S1 + t(1-t)(K + K^T),
 *     E[U | X_t = x, r] = (mu1 - mu0) + G_r (x - M_r),   G_r = Cov(U, X_t) C_r^{-1},
 *       Cov(U, X_t) = (1-t) K^T + t S1 - (1-t) S0 - t K.
 * The marginal field is the posterior-weighted average
 *     v_t(x) = sum_r  w_r(x) E[U | X_t = x, r],   w_r(x) ∝ w_r N(x; M_r, C_r).
 * No neural network is involved: this *is* the minimiser of the Flow Matching loss.
 */
(function (root) {
  'use strict';
  const FM = root.FM;
  const M2 = FM.M2;
  const STRIDE = 13;
  const LOG2PI = Math.log(2 * Math.PI);

  class Field {
    constructor(coupling) {
      this.pairs = coupling.pairs;
      this.R = this.pairs.length;
      this.evals = 0; // number of particle-velocity evaluations (for NFE bookkeeping/diagnostics)
    }

    /** precompute all t-dependent per-component quantities */
    prep(t) {
      const R = this.R, P = new Float64Array(R * STRIDE), s = 1 - t;
      for (let r = 0; r < R; r++) {
        const p = this.pairs[r], o = r * STRIDE;
        const KT = M2.T(p.K);
        const C = M2.sym(M2.add(M2.add(M2.scale(p.S0, s * s), M2.scale(p.S1, t * t)), M2.scale(M2.add(p.K, KT), t * s)));
        const det = M2.det(C);
        const Ci = M2.inv(C);
        const covUX = M2.sub(M2.add(M2.scale(KT, s), M2.scale(p.S1, t)), M2.add(M2.scale(p.S0, s), M2.scale(p.K, t)));
        const G = M2.mul(covUX, Ci);
        P[o] = s * p.mu0[0] + t * p.mu1[0];
        P[o + 1] = s * p.mu0[1] + t * p.mu1[1];
        P[o + 2] = Ci[0]; P[o + 3] = 0.5 * (Ci[1] + Ci[2]); P[o + 4] = Ci[3];
        P[o + 5] = Math.log(p.w) - 0.5 * Math.log(det) - LOG2PI;
        P[o + 6] = G[0]; P[o + 7] = G[1]; P[o + 8] = G[2]; P[o + 9] = G[3];
        P[o + 10] = p.mu1[0] - p.mu0[0]; P[o + 11] = p.mu1[1] - p.mu0[1];
        P[o + 12] = 0;
      }
      return { t, P, R };
    }

    /** batched velocity: X, out are Float64Array(2n). Uses a streaming (online) softmax. */
    velocity(pr, X, out, n) {
      const P = pr.P, R = pr.R;
      if (n === undefined) n = X.length >> 1;
      for (let i = 0; i < n; i++) {
        const x = X[2 * i], y = X[2 * i + 1];
        let mx = -Infinity, S = 0, vx = 0, vy = 0;
        for (let o = 0; o < R * STRIDE; o += STRIDE) {
          const dx = x - P[o], dy = y - P[o + 1];
          const lw = P[o + 5] - 0.5 * (P[o + 2] * dx * dx + 2 * P[o + 3] * dx * dy + P[o + 4] * dy * dy);
          const ux = P[o + 10] + P[o + 6] * dx + P[o + 7] * dy;
          const uy = P[o + 11] + P[o + 8] * dx + P[o + 9] * dy;
          if (lw > mx) {
            const sc = Math.exp(mx - lw);
            S = S * sc + 1; vx = vx * sc + ux; vy = vy * sc + uy; mx = lw;
          } else {
            const e = Math.exp(lw - mx);
            S += e; vx += e * ux; vy += e * uy;
          }
        }
        out[2 * i] = vx / S; out[2 * i + 1] = vy / S;
      }
      this.evals += n;
      return out;
    }

    /** log marginal density log p_t(x) */
    logDensity(pr, x, y) {
      const P = pr.P, R = pr.R;
      let mx = -Infinity, S = 0;
      for (let o = 0; o < R * STRIDE; o += STRIDE) {
        const dx = x - P[o], dy = y - P[o + 1];
        const lw = P[o + 5] - 0.5 * (P[o + 2] * dx * dx + 2 * P[o + 3] * dx * dy + P[o + 4] * dy * dy);
        if (lw > mx) { S = S * Math.exp(mx - lw) + 1; mx = lw; } else S += Math.exp(lw - mx);
      }
      return mx + Math.log(S);
    }

    /**
     * Full evaluation at a point: velocity v, analytic spatial Jacobian J = ∂v/∂x, and log p_t.
     *   J = Σ w_r G_r + Σ w_r v_r (s_r - s̄)^T,  s_r = -C_r^{-1}(x - M_r),  s̄ = Σ w_r s_r = ∇ log p_t.
     */
    full(pr, x, y, scratch) {
      const P = pr.P, R = pr.R;
      const lw = scratch && scratch.length >= R ? scratch : new Float64Array(R);
      let mx = -Infinity;
      for (let r = 0, o = 0; r < R; r++, o += STRIDE) {
        const dx = x - P[o], dy = y - P[o + 1];
        lw[r] = P[o + 5] - 0.5 * (P[o + 2] * dx * dx + 2 * P[o + 3] * dx * dy + P[o + 4] * dy * dy);
        if (lw[r] > mx) mx = lw[r];
      }
      let S = 0;
      for (let r = 0; r < R; r++) { lw[r] = Math.exp(lw[r] - mx); S += lw[r]; }
      let vx = 0, vy = 0, sx = 0, sy = 0, j0 = 0, j1 = 0, j2 = 0, j3 = 0;
      for (let r = 0, o = 0; r < R; r++, o += STRIDE) {
        const w = lw[r] / S;
        if (w < 1e-300) continue;
        const dx = x - P[o], dy = y - P[o + 1];
        const ux = P[o + 10] + P[o + 6] * dx + P[o + 7] * dy;
        const uy = P[o + 11] + P[o + 8] * dx + P[o + 9] * dy;
        const srx = -(P[o + 2] * dx + P[o + 3] * dy), sry = -(P[o + 3] * dx + P[o + 4] * dy);
        vx += w * ux; vy += w * uy; sx += w * srx; sy += w * sry;
        j0 += w * (P[o + 6] + ux * srx); j1 += w * (P[o + 7] + ux * sry);
        j2 += w * (P[o + 8] + uy * srx); j3 += w * (P[o + 9] + uy * sry);
      }
      // subtract v s̄^T
      j0 -= vx * sx; j1 -= vx * sy; j2 -= vy * sx; j3 -= vy * sy;
      return { vx, vy, J: [j0, j1, j2, j3], logp: mx + Math.log(S), score: [sx, sy] };
    }
  }

  FM.Field = Field;
})(typeof window !== 'undefined' ? window : globalThis);
