/*
 * math.js — seeded RNG and 2x2 linear algebra.
 * A 2x2 matrix is a plain array [a, b, c, d] in row-major order: [[a, b], [c, d]].
 */
(function (root) {
  'use strict';
  const FM = (root.FM = root.FM || {});

  // ---------- Seeded random numbers ----------
  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function makeRng(seed) {
    const uniform = mulberry32(seed);
    let spare = null;
    return {
      uniform,
      normal() {
        if (spare !== null) { const s = spare; spare = null; return s; }
        let u, v, r;
        do { u = 2 * uniform() - 1; v = 2 * uniform() - 1; r = u * u + v * v; } while (r >= 1 || r === 0);
        const f = Math.sqrt(-2 * Math.log(r) / r);
        spare = v * f;
        return u * f;
      },
      /** index drawn from (unnormalised) non-negative weights */
      categorical(w, total) {
        let s = total === undefined ? w.reduce((p, q) => p + q, 0) : total;
        let u = uniform() * s;
        for (let i = 0; i < w.length; i++) { u -= w[i]; if (u <= 0) return i; }
        return w.length - 1;
      },
    };
  }

  // ---------- 2x2 matrices ----------
  const M2 = {
    I: () => [1, 0, 0, 1],
    diag: (a, d) => [a, 0, 0, d],
    add: (A, B) => [A[0] + B[0], A[1] + B[1], A[2] + B[2], A[3] + B[3]],
    sub: (A, B) => [A[0] - B[0], A[1] - B[1], A[2] - B[2], A[3] - B[3]],
    scale: (A, s) => [A[0] * s, A[1] * s, A[2] * s, A[3] * s],
    mul: (A, B) => [
      A[0] * B[0] + A[1] * B[2], A[0] * B[1] + A[1] * B[3],
      A[2] * B[0] + A[3] * B[2], A[2] * B[1] + A[3] * B[3],
    ],
    T: (A) => [A[0], A[2], A[1], A[3]],
    det: (A) => A[0] * A[3] - A[1] * A[2],
    tr: (A) => A[0] + A[3],
    inv(A) {
      const d = A[0] * A[3] - A[1] * A[2];
      return [A[3] / d, -A[1] / d, -A[2] / d, A[0] / d];
    },
    apply: (A, x, y) => [A[0] * x + A[1] * y, A[2] * x + A[3] * y],
    /** symmetrise (guards against round-off drift) */
    sym: (A) => { const o = 0.5 * (A[1] + A[2]); return [A[0], o, o, A[3]]; },
    /** principal square root of a symmetric positive (semi)definite 2x2 matrix (closed form) */
    sqrtSPD(A) {
      const S = M2.sym(A);
      const s = Math.sqrt(Math.max(M2.det(S), 0));
      const t = Math.sqrt(S[0] + S[3] + 2 * s);
      return [(S[0] + s) / t, S[1] / t, S[2] / t, (S[3] + s) / t];
    },
    /** lower Cholesky factor of SPD matrix */
    chol(A) {
      const l11 = Math.sqrt(A[0]);
      const l21 = A[2] / l11;
      const l22 = Math.sqrt(Math.max(A[3] - l21 * l21, 0));
      return [l11, 0, l21, l22];
    },
    /** rotation matrix */
    rot: (th) => [Math.cos(th), -Math.sin(th), Math.sin(th), Math.cos(th)],
    /** covariance R diag(s1^2, s2^2) R^T */
    covFromAxes(s1, s2, th) {
      const R = M2.rot(th);
      return M2.sym(M2.mul(M2.mul(R, M2.diag(s1 * s1, s2 * s2)), M2.T(R)));
    },
    frob: (A) => Math.sqrt(A[0] * A[0] + A[1] * A[1] + A[2] * A[2] + A[3] * A[3]),
  };

  FM.makeRng = makeRng;
  FM.M2 = M2;
})(typeof window !== 'undefined' ? window : globalThis);
