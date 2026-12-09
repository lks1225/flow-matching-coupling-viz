/*
 * metrics.js — trajectory diagnostics and solver-error curves.
 *
 * Along an ODE trajectory x(t) the acceleration is the material derivative of the field
 *     a = d/dt v_t(x(t)) = ∂_t v + (∇_x v) v.
 * It splits into
 *     a_∥ = (a·v̂) v̂   — change of speed along the path   (curvature-free "velocity variation")
 *     a_⊥ = a - a_∥     — change of direction              (geometric curvature κ = |a_⊥| / |v|^2)
 * The local error of one Euler step is ≈ (h^2 / 2) a, so BOTH parts matter for the solver, even though
 * only a_⊥ makes the path look curved.
 */
(function (root) {
  'use strict';
  const FM = root.FM;

  /**
   * traj: Float64Array((K+1) * 2n) of states on the uniform grid t_k = k/K (e.g. the RK4 reference).
   * Returns per-time profiles (means over particles) and scalar summaries.
   */
  function trajectoryDiagnostics(field, traj, n, K) {
    const len = 2 * n, dt = 1 / K, delta = 1e-4;
    const prof = {
      t: new Float64Array(K + 1), speed: new Float64Array(K + 1), aPar: new Float64Array(K + 1),
      aPerp: new Float64Array(K + 1), aNorm: new Float64Array(K + 1), jac: new Float64Array(K + 1), dtv: new Float64Array(K + 1),
    };
    const Vp = new Float64Array(len), Vm = new Float64Array(len);
    const V = new Float64Array((K + 1) * len); // velocity along the trajectory
    const turn = new Float64Array(n);           // per-particle ∫ |a_⊥| / |v| dt  (total turning angle)
    const scratch = new Float64Array(field.R);
    const accPar = new Float64Array(n), accPerp = new Float64Array(n);

    for (let k = 0; k <= K; k++) {
      const t = k * dt;
      const pr = field.prep(t);
      const Xk = traj.subarray(k * len, (k + 1) * len);
      field.velocity(field.prep(t + delta), Xk, Vp, n);
      field.velocity(field.prep(t - delta), Xk, Vm, n);
      const wq = k === 0 || k === K ? 0.5 : 1; // trapezoid weights
      let sp = 0, ap = 0, an = 0, aa = 0, jj = 0, dd = 0;
      for (let i = 0; i < n; i++) {
        const f = field.full(pr, Xk[2 * i], Xk[2 * i + 1], scratch);
        const vx = f.vx, vy = f.vy, J = f.J;
        V[k * len + 2 * i] = vx; V[k * len + 2 * i + 1] = vy;
        const dtx = (Vp[2 * i] - Vm[2 * i]) / (2 * delta), dty = (Vp[2 * i + 1] - Vm[2 * i + 1]) / (2 * delta);
        const ax = dtx + J[0] * vx + J[1] * vy, ay = dty + J[2] * vx + J[3] * vy;
        const s = Math.hypot(vx, vy);
        let par = 0, perp = Math.hypot(ax, ay);
        if (s > 1e-9) { par = Math.abs((ax * vx + ay * vy) / s); perp = Math.abs((vx * ay - vy * ax) / s); }
        sp += s; ap += par; an += perp; aa += Math.hypot(ax, ay);
        jj += FM.M2.frob(J); dd += Math.hypot(dtx, dty);
        accPar[i] += wq * par * dt; accPerp[i] += wq * perp * dt;
        if (s > 1e-6) turn[i] += wq * dt * perp / s;
      }
      prof.t[k] = t; prof.speed[k] = sp / n; prof.aPar[k] = ap / n; prof.aPerp[k] = an / n;
      prof.aNorm[k] = aa / n; prof.jac[k] = jj / n; prof.dtv[k] = dd / n;
    }

    // straightness (Liu et al.): S = E ∫ |(x1 - x0) - v(x_t, t)|^2 dt  (0 ⇔ straight lines at constant speed)
    let straight = 0, pathLen = 0, chord = 0;
    const x1off = K * len;
    for (let i = 0; i < n; i++) {
      const cx = traj[x1off + 2 * i] - traj[2 * i], cy = traj[x1off + 2 * i + 1] - traj[2 * i + 1];
      chord += Math.hypot(cx, cy);
      for (let k = 0; k <= K; k++) {
        const wq = k === 0 || k === K ? 0.5 : 1;
        const ex = cx - V[k * len + 2 * i], ey = cy - V[k * len + 2 * i + 1];
        straight += wq * dt * (ex * ex + ey * ey);
        if (k < K) pathLen += Math.hypot(traj[(k + 1) * len + 2 * i] - traj[k * len + 2 * i], traj[(k + 1) * len + 2 * i + 1] - traj[k * len + 2 * i + 1]);
      }
    }
    let turnMean = 0, intPar = 0, intPerp = 0;
    for (let i = 0; i < n; i++) { turnMean += turn[i]; intPar += accPar[i]; intPerp += accPerp[i]; }
    let intAcc = 0;
    for (let k = 0; k <= K; k++) intAcc += (k === 0 || k === K ? 0.5 : 1) * dt * prof.aNorm[k];
    return {
      profile: prof,
      straightness: straight / n,
      turning: turnMean / n,              // mean total turning angle [rad]
      intAPar: intPar / n,                // E ∫ |a_∥| dt
      intAPerp: intPerp / n,              // E ∫ |a_⊥| dt
      intAcc,                             // E ∫ |a| dt
      lengthRatio: pathLen / Math.max(chord, 1e-12),
      velocities: V,
    };
  }

  function meanDist(A, B) {
    let s = 0; const n = A.length >> 1;
    for (let i = 0; i < n; i++) s += Math.hypot(A[2 * i] - B[2 * i], A[2 * i + 1] - B[2 * i + 1]);
    return s / n;
  }

  /** E |x_solver(1) - x_ref(1)| over a list of step counts */
  function errorCurve(field, X0, Xref, method, steps) {
    return steps.map((N) => {
      const r = FM.integrate(field, X0, method, N, false);
      return { N, nfe: r.nfe, err: meanDist(r.X, Xref) };
    });
  }

  FM.trajectoryDiagnostics = trajectoryDiagnostics;
  FM.errorCurve = errorCurve;
  FM.meanDist = meanDist;
})(typeof window !== 'undefined' ? window : globalThis);
