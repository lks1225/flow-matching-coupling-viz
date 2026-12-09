/*
 * coupling.js — couplings π(X0, X1) between two Gaussian mixtures.
 *
 * Every coupling used here is a finite mixture of *pair components*. A pair component r is a
 * (possibly degenerate) joint Gaussian over (X0, X1):
 *     X0 ~ N(mu0, S0),  X1 ~ N(mu1, S1),  Cov(X0, X1) = K,   with mixture weight w.
 *   - independent pair : K = 0
 *   - Bures (OT) pair  : X1 = mu1 + A (X0 - mu0), A = Gaussian OT map  ->  K = S0 A
 * Because each pair component's X0-marginal is a source component and its X1-marginal a target
 * component, and the weights form a transport plan between the component weights, the mixture has
 * exactly the marginals p0 and p1 (for every coupling type and every blending weight λ).
 */
(function (root) {
  'use strict';
  const FM = root.FM;
  const M2 = FM.M2;

  /** Gaussian OT (Bures) map: the unique symmetric PD matrix A with A S0 A = S1 */
  function buresMap(S0, S1) {
    const r = M2.sqrtSPD(S0);
    const ri = M2.inv(r);
    const mid = M2.sqrtSPD(M2.mul(M2.mul(r, S1), r));
    return M2.sym(M2.mul(M2.mul(ri, mid), ri));
  }

  /** squared 2-Wasserstein distance between N(m0,S0) and N(m1,S1) */
  function w2sqGauss(m0, S0, m1, S1) {
    const dx = m0[0] - m1[0], dy = m0[1] - m1[1];
    const r = M2.sqrtSPD(S0);
    const cross = M2.sqrtSPD(M2.mul(M2.mul(r, S1), r));
    return dx * dx + dy * dy + Math.max(M2.tr(S0) + M2.tr(S1) - 2 * M2.tr(cross), 0);
  }

  /**
   * Exact discrete optimal transport between weight vectors a (n) and b (m) with cost matrix C,
   * solved as a min-cost flow with successive shortest paths (Bellman–Ford on the residual graph).
   * Sizes here are tiny (<= 16 x 16) so this is instantaneous. Returns plan P (n x m).
   */
  function discreteOT(a, b, C) {
    const n = a.length, m = b.length;
    const S = n + m, T = n + m + 1, V = n + m + 2;
    const to = [], cap = [], cost = [], head = new Array(V).fill(-1), next = [];
    function addEdge(u, v, c, w) {
      to.push(v); cap.push(c); cost.push(w); next.push(head[u]); head[u] = to.length - 1;
      to.push(u); cap.push(0); cost.push(-w); next.push(head[v]); head[v] = to.length - 1;
    }
    for (let i = 0; i < n; i++) addEdge(S, i, a[i], 0);
    const mid = [];
    for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) { mid.push([i, j, to.length]); addEdge(i, n + j, 2, C[i][j]); }
    for (let j = 0; j < m; j++) addEdge(n + j, T, b[j], 0);

    const EPS = 1e-13;
    let remaining = 1;
    for (let iter = 0; iter < 1000 && remaining > 1e-12; iter++) {
      const dist = new Array(V).fill(Infinity), prev = new Array(V).fill(-1);
      dist[S] = 0;
      for (let k = 0; k < V; k++) {
        let changed = false;
        for (let u = 0; u < V; u++) {
          if (dist[u] === Infinity) continue;
          for (let e = head[u]; e !== -1; e = next[e]) {
            if (cap[e] > EPS && dist[u] + cost[e] < dist[to[e]] - 1e-12) {
              dist[to[e]] = dist[u] + cost[e]; prev[to[e]] = e; changed = true;
            }
          }
        }
        if (!changed) break;
      }
      if (dist[T] === Infinity) break;
      let f = Infinity;
      for (let v = T; v !== S; v = to[prev[v] ^ 1]) f = Math.min(f, cap[prev[v]]);
      for (let v = T; v !== S; v = to[prev[v] ^ 1]) { cap[prev[v]] -= f; cap[prev[v] ^ 1] += f; }
      remaining -= f;
    }
    const P = Array.from({ length: n }, () => new Array(m).fill(0));
    for (const [i, j, e] of mid) P[i][j] = 2 - cap[e];
    return P;
  }

  const COUPLINGS = {
    independent: { label: 'Independent', short: 'Indep.' },
    'ot-bures': { label: 'Component OT + Bures map', short: 'Comp-OT' },
    'ot-match': { label: 'Component OT (매칭만, 내부 independent)', short: 'Comp-OT (match)' },
    'anti-bures': { label: 'Anti-OT (최악의 매칭) + Bures map', short: 'Anti-OT' },
  };

  /**
   * Build the list of pair components for a coupling.
   *   type   : 'independent' | 'ot-bures' | 'ot-match' | 'anti-bures'
   *   lambda : weight on the structured coupling; π = (1-λ) π_indep + λ π_struct  (ignored for 'independent')
   */
  function buildCoupling(src, tgt, type, lambda) {
    const a = src.weights, b = tgt.weights;
    const n = a.length, m = b.length;
    const pairs = [];
    const lam = type === 'independent' ? 0 : Math.min(Math.max(lambda, 0), 1);

    const C = [];
    for (let i = 0; i < n; i++) {
      C.push([]);
      for (let j = 0; j < m; j++) C[i].push(w2sqGauss(src.means[i], src.covs[i], tgt.means[j], tgt.covs[j]));
    }

    if (lam < 1) {
      for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) {
        pairs.push({ w: (1 - lam) * a[i] * b[j], i, j, mu0: src.means[i], S0: src.covs[i], mu1: tgt.means[j], S1: tgt.covs[j], K: [0, 0, 0, 0], kind: 'indep' });
      }
    }
    let plan = null;
    if (lam > 0) {
      const costM = type === 'anti-bures' ? C.map((row) => row.map((c) => -c)) : C;
      plan = discreteOT(a, b, costM);
      const bures = type !== 'ot-match';
      for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) {
        if (plan[i][j] < 1e-12) continue;
        const K = bures ? M2.mul(src.covs[i], buresMap(src.covs[i], tgt.covs[j])) : [0, 0, 0, 0];
        pairs.push({ w: lam * plan[i][j], i, j, mu0: src.means[i], S0: src.covs[i], mu1: tgt.means[j], S1: tgt.covs[j], K, kind: bures ? 'bures' : 'indep' });
      }
    }
    // expected transport cost E||X1 - X0||^2 of the coupling (closed form per pair)
    let cost = 0;
    for (const p of pairs) {
      const dx = p.mu1[0] - p.mu0[0], dy = p.mu1[1] - p.mu0[1];
      cost += p.w * (dx * dx + dy * dy + M2.tr(p.S0) + M2.tr(p.S1) - 2 * M2.tr(p.K));
    }
    return { type, lambda: lam, pairs: pairs.filter((p) => p.w > 1e-12), plan, costMatrix: C, cost };
  }

  /** sample n pairs (X0, X1) from the coupling */
  function samplePairs(coupling, n, rng) {
    const pairs = coupling.pairs;
    const w = pairs.map((p) => p.w);
    const tot = w.reduce((s, x) => s + x, 0);
    const X0 = new Float64Array(2 * n), X1 = new Float64Array(2 * n);
    const pre = pairs.map((p) => {
      const L0 = M2.chol(p.S0);
      // X1 | X0 = mu1 + K^T S0^{-1} (X0 - mu0) + noise with cov S1 - K^T S0^{-1} K
      const KtSi = M2.mul(M2.T(p.K), M2.inv(p.S0));
      const Cc = M2.sym(M2.sub(p.S1, M2.mul(KtSi, p.K)));
      const Lc = p.kind === 'bures' ? [0, 0, 0, 0] : M2.chol([Math.max(Cc[0], 1e-14), Cc[1], Cc[2], Math.max(Cc[3], 1e-14)]);
      return { L0, KtSi, Lc };
    });
    for (let s = 0; s < n; s++) {
      const r = rng.categorical(w, tot);
      const p = pairs[r], q = pre[r];
      const z1 = rng.normal(), z2 = rng.normal(), z3 = rng.normal(), z4 = rng.normal();
      const ex = q.L0[0] * z1, ey = q.L0[2] * z1 + q.L0[3] * z2;
      X0[2 * s] = p.mu0[0] + ex; X0[2 * s + 1] = p.mu0[1] + ey;
      const [mx, my] = M2.apply(q.KtSi, ex, ey);
      X1[2 * s] = p.mu1[0] + mx + q.Lc[0] * z3;
      X1[2 * s + 1] = p.mu1[1] + my + q.Lc[2] * z3 + q.Lc[3] * z4;
    }
    return { X0, X1 };
  }

  /** sample n draws of X1 ~ π(X1 | X0 = x0) (used by the probe particle) */
  function sampleConditional(coupling, x0, n, rng) {
    const pairs = coupling.pairs;
    const logw = pairs.map((p) => {
      const Si = M2.inv(p.S0);
      const dx = x0[0] - p.mu0[0], dy = x0[1] - p.mu0[1];
      const q = dx * (Si[0] * dx + Si[1] * dy) + dy * (Si[2] * dx + Si[3] * dy);
      return Math.log(p.w) - 0.5 * q - 0.5 * Math.log(M2.det(p.S0));
    });
    const mx = Math.max(...logw);
    const w = logw.map((l) => Math.exp(l - mx));
    const out = [];
    for (let s = 0; s < n; s++) {
      const r = rng.categorical(w);
      const p = pairs[r];
      const KtSi = M2.mul(M2.T(p.K), M2.inv(p.S0));
      const [ux, uy] = M2.apply(KtSi, x0[0] - p.mu0[0], x0[1] - p.mu0[1]);
      let x = p.mu1[0] + ux, y = p.mu1[1] + uy;
      if (p.kind !== 'bures') {
        const Cc = M2.sym(M2.sub(p.S1, M2.mul(KtSi, p.K)));
        const L = M2.chol(Cc);
        const z1 = rng.normal(), z2 = rng.normal();
        x += L[0] * z1; y += L[2] * z1 + L[3] * z2;
      }
      out.push([x, y, p.kind === 'bures' ? 1 : 0]);
    }
    return out;
  }

  FM.COUPLINGS = COUPLINGS;
  FM.buresMap = buresMap;
  FM.w2sqGauss = w2sqGauss;
  FM.discreteOT = discreteOT;
  FM.buildCoupling = buildCoupling;
  FM.samplePairs = samplePairs;
  FM.sampleConditional = sampleConditional;
})(typeof window !== 'undefined' ? window : globalThis);
