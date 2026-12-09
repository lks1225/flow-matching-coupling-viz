/*
 * distributions.js — 2D Gaussian-mixture presets for the source (noise) p0 and target (data) p1.
 * A GMM is { weights: number[], means: [x, y][], covs: M2[] } with weights summing to 1.
 */
(function (root) {
  'use strict';
  const FM = root.FM;
  const M2 = FM.M2;

  function normalise(g) {
    const s = g.weights.reduce((a, b) => a + b, 0);
    g.weights = g.weights.map((w) => w / s);
    return g;
  }

  function iso(s) { return [s * s, 0, 0, s * s]; }

  // ---------------- Source presets ----------------
  const SOURCES = {
    gauss8: {
      label: 'N(0, I) — 8-piece GMM',
      note: 'N(0,I)를 반지름 1의 원 위 8개 Gaussian(cov 0.5·I)으로 분해. 평균 0, 공분산은 정확히 I.',
      make() {
        // Mixture of 8 components at radius r with cov s2*I has covariance (s2 + r^2/2) I = I.
        const K = 8, r = 1, s2 = 0.5;
        const g = { weights: [], means: [], covs: [] };
        for (let k = 0; k < K; k++) {
          const th = (2 * Math.PI * (k + 0.5)) / K;
          g.weights.push(1 / K);
          g.means.push([r * Math.cos(th), r * Math.sin(th)]);
          g.covs.push([s2, 0, 0, s2]);
        }
        return g;
      },
    },
    gauss1: {
      label: 'N(0, I) — single Gaussian',
      note: '표준 정규분포 하나. Component가 1개이므로 component-level OT는 component 매칭 효과가 없다.',
      make: () => ({ weights: [1], means: [[0, 0]], covs: [M2.I()] }),
    },
    blobsL: {
      label: 'Two blobs (left)',
      note: '왼쪽의 두 Gaussian (σ = 0.5). 오른쪽 두 blob target과 함께 쓰면 경로 교차를 관찰하기 좋다.',
      make: () => ({ weights: [0.5, 0.5], means: [[-3, 2.2], [-3, -2.2]], covs: [iso(0.5), iso(0.5)] }),
    },
  };

  // ---------------- Target presets (s = component std scale) ----------------
  const TARGETS = {
    ring8: {
      label: '8 Gaussians (ring)',
      make(s) {
        const g = { weights: [], means: [], covs: [] };
        for (let k = 0; k < 8; k++) {
          const th = (2 * Math.PI * (k + 0.5)) / 8;
          g.weights.push(1 / 8);
          g.means.push([3.6 * Math.cos(th), 3.6 * Math.sin(th)]);
          g.covs.push(iso(s));
        }
        return g;
      },
    },
    moons: {
      label: 'Two moons (16-comp GMM)',
      make(s) {
        const g = { weights: [], means: [], covs: [] };
        // classic two-moons geometry (upper arc centred at 0, lower arc centred at (1, 0.5)), scaled by R and centred
        const R = 2.6, n = 8, cx = -0.5 * R, cy = -0.25 * R;
        for (let k = 0; k < n; k++) {
          const th = (Math.PI * (k + 0.5)) / n;
          g.weights.push(1); g.means.push([cx + R * Math.cos(th), cy + R * Math.sin(th)]);
          g.covs.push(iso(s));
          g.weights.push(1); g.means.push([cx + R * (1 - Math.cos(th)), cy + R * (0.5 - Math.sin(th))]);
          g.covs.push(iso(s));
        }
        return normalise(g);
      },
    },
    checker: {
      label: 'Checkerboard (8 cells)',
      make(s) {
        const g = { weights: [], means: [], covs: [] };
        for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) {
          if ((i + j) % 2) continue;
          g.weights.push(1);
          g.means.push([-3 + 2 * i, -3 + 2 * j]);
          g.covs.push(iso(s));
        }
        return normalise(g);
      },
    },
    asym3: {
      label: '3 anisotropic modes (unequal weights)',
      make(s) {
        return {
          weights: [0.55, 0.3, 0.15],
          means: [[2.8, 2.4], [-3.2, 1.4], [0.4, -3.4]],
          covs: [M2.covFromAxes(2.4 * s, s, 0.6), M2.covFromAxes(2.4 * s, s, -0.9), M2.covFromAxes(2.4 * s, s, 0)],
        };
      },
    },
    blobsR: {
      label: 'Two blobs (right)',
      make: (s) => ({ weights: [0.5, 0.5], means: [[3, 2.2], [3, -2.2]], covs: [iso(s), iso(s)] }),
    },
  };

  function cloneGMM(g) {
    return { weights: g.weights.slice(), means: g.means.map((m) => m.slice()), covs: g.covs.map((c) => c.slice()) };
  }

  /** draw n samples; returns { X: Float64Array(2n), comp: Int32Array(n) } */
  function sampleGMM(g, n, rng) {
    const X = new Float64Array(2 * n);
    const comp = new Int32Array(n);
    const L = g.covs.map(M2.chol);
    for (let i = 0; i < n; i++) {
      const k = rng.categorical(g.weights, 1);
      const z1 = rng.normal(), z2 = rng.normal();
      const l = L[k];
      X[2 * i] = g.means[k][0] + l[0] * z1;
      X[2 * i + 1] = g.means[k][1] + l[2] * z1 + l[3] * z2;
      comp[i] = k;
    }
    return { X, comp };
  }

  function gmmMoments(g) {
    let mx = 0, my = 0;
    g.weights.forEach((w, k) => { mx += w * g.means[k][0]; my += w * g.means[k][1]; });
    let C = [0, 0, 0, 0];
    g.weights.forEach((w, k) => {
      const dx = g.means[k][0] - mx, dy = g.means[k][1] - my;
      C = M2.add(C, M2.scale(M2.add(g.covs[k], [dx * dx, dx * dy, dx * dy, dy * dy]), w));
    });
    return { mean: [mx, my], cov: C };
  }

  FM.SOURCES = SOURCES;
  FM.TARGETS = TARGETS;
  FM.cloneGMM = cloneGMM;
  FM.sampleGMM = sampleGMM;
  FM.gmmMoments = gmmMoments;
})(typeof window !== 'undefined' ? window : globalThis);
