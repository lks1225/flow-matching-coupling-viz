/*
 * solvers.js — fixed-step ODE solvers for dx/dt = v_t(x) on t ∈ [0, 1], batched over particles.
 *   Euler : 1 NFE / step, local error O(h^2), global O(h)
 *   Heun  : 2 NFE / step (explicit trapezoid, RK2), local O(h^3), global O(h^2)
 *   RK4   : 4 NFE / step, global O(h^4)  (used only for the high-accuracy reference)
 */
(function (root) {
  'use strict';
  const FM = root.FM;

  const SOLVERS = {
    euler: { label: 'Euler', nfePerStep: 1, order: 1 },
    heun: { label: 'Heun', nfePerStep: 2, order: 2 },
    rk4: { label: 'RK4', nfePerStep: 4, order: 4 },
  };

  /**
   * Integrate all particles from t=0 to t=1 with N uniform steps.
   * Returns { X (final positions), traj (Float64Array((N+1) * 2n) if record), nfe }.
   */
  function integrate(field, X0, method, N, record) {
    const len = X0.length, n = len >> 1, h = 1 / N;
    const X = Float64Array.from(X0);
    const k1 = new Float64Array(len), k2 = new Float64Array(len), k3 = new Float64Array(len), k4 = new Float64Array(len), tmp = new Float64Array(len);
    const traj = record ? new Float64Array((N + 1) * len) : null;
    if (record) traj.set(X, 0);
    // cache prep() per time value: Heun / RK4 re-use the same stage times across steps
    const cache = new Map();
    const prep = (t) => { let p = cache.get(t); if (!p) { p = field.prep(t); cache.set(t, p); } return p; };

    for (let s = 0; s < N; s++) {
      const t = s * h;
      if (method === 'euler') {
        field.velocity(prep(t), X, k1, n);
        for (let i = 0; i < len; i++) X[i] += h * k1[i];
      } else if (method === 'heun') {
        field.velocity(prep(t), X, k1, n);
        for (let i = 0; i < len; i++) tmp[i] = X[i] + h * k1[i];
        field.velocity(prep((s + 1) * h), tmp, k2, n);
        for (let i = 0; i < len; i++) X[i] += 0.5 * h * (k1[i] + k2[i]);
      } else if (method === 'rk4') {
        const tm = t + 0.5 * h;
        field.velocity(prep(t), X, k1, n);
        for (let i = 0; i < len; i++) tmp[i] = X[i] + 0.5 * h * k1[i];
        field.velocity(prep(tm), tmp, k2, n);
        for (let i = 0; i < len; i++) tmp[i] = X[i] + 0.5 * h * k2[i];
        field.velocity(prep(tm), tmp, k3, n);
        for (let i = 0; i < len; i++) tmp[i] = X[i] + h * k3[i];
        field.velocity(prep((s + 1) * h), tmp, k4, n);
        for (let i = 0; i < len; i++) X[i] += (h / 6) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]);
      } else throw new Error('unknown solver ' + method);
      if (record) traj.set(X, (s + 1) * len);
    }
    return { X, traj, nfe: N * SOLVERS[method].nfePerStep };
  }

  FM.SOLVERS = SOLVERS;
  FM.integrate = integrate;
})(typeof window !== 'undefined' ? window : globalThis);
