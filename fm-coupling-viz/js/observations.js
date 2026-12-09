/*
 * observations.js — the "관찰과 해석" section. Every number shown is recomputed in the browser with the
 * same pipeline as the labs (fixed seeds), so the text can never drift away from the code.
 * Each entry: { title, scenario, compute(ctx) -> Promise<data>, render(data, f) -> html }.
 */
(function () {
  'use strict';

  const deg = (r) => ((r * 180) / Math.PI).toFixed(0) + '°';
  const peak = (prof, key) => {
    const arr = prof[key]; let k = 0;
    for (let i = 1; i < arr.length; i++) if (arr[i] > arr[k]) k = i;
    return { t: prof.t[k], v: arr[k] };
  };
  const minAt = (arr, ts) => {
    let k = 0;
    for (let i = 1; i < arr.length; i++) if (arr[i] < arr[k]) k = i;
    return { t: ts[k], v: arr[k] };
  };
  const errAt = (row, m, N) => row.err[m].find((q) => q.N === N).err;
  const nfe = (row, m, ctx) => ctx.nfeFor(row.err[m], ctx.EPS);
  const nfeS = (v, m) => (v === Infinity ? (m === 'euler' ? '> 64' : '> 128') : v.toFixed(1));
  const f3 = (v) => v.toFixed(3);
  const f2 = (v) => v.toFixed(2);
  const sci = (v) => (v === 0 ? '0' : v < 1e-3 ? v.toExponential(1) : v.toPrecision(3));

  window.FM_OBSERVATIONS = [
    {
      title: '① 직선 conditional path가 직선 trajectory를 보장하지 않는다 — coupling이 곡률을 결정한다',
      scenario: 'basic',
      async compute(ctx) {
        const sc = ctx.SCENARIOS.basic;
        const [ind, ot] = await ctx.summarize(sc);
        const [match] = await ctx.summarize(Object.assign({}, sc, { rows: [{ type: 'ot-match', lambda: 1 }] }));
        return { ind, ot, match, ctx };
      },
      render({ ind, ot, match, ctx }) {
        const pi = ind.diag.profile;
        return `<p>N(0,I) → 8 Gaussians에서 두 coupling의 conditional path는 모두 직선이지만,
          같은 noise 600개에서 출발한 ODE trajectory의 straightness는
          <b>S = ${f3(ind.diag.straightness)} (Independent) → ${f3(ot.diag.straightness)} (Component OT)</b>로 약 ${(ind.diag.straightness / ot.diag.straightness).toFixed(0)}배 작아지고,
          평균 총 회전각도 ${deg(ind.diag.turning)} → ${deg(ot.diag.turning)}로 줄어듭니다.</p>
          <div class="nums">E‖X₁−X₀‖²: ${f2(ind.cost)} → ${f2(ot.cost)} &nbsp;|&nbsp; ε=${ctx.EPS} 달성 NFE — Euler ${nfeS(nfe(ind, 'euler', ctx), 'euler')} → ${nfeS(nfe(ot, 'euler', ctx), 'euler')}, Heun ${nfeS(nfe(ind, 'heun', ctx), 'heun')} → ${nfeS(nfe(ot, 'heun', ctx), 'heun')}</div>
          <p><b>해석.</b> Independent coupling에서는 \\(X_1\\)이 \\(X_0\\)와 독립이므로 \\(t=0\\)에서 \\(v_0(x)=\\mathbb E[X_1]-x=-x\\)입니다. 모든 입자가 처음에는 <i>원점 쪽으로</i> 움직입니다.
          원점 부근의 점 \\(x\\)를 지나는 pair들은 8개 mode 모두를 향하므로, 조건부 평균 \\(v_t(x)\\)는 작고 방향이 불분명합니다.
          그래서 평균 속력이 \\(t=0\\)의 ${f2(pi.speed[0])}에서 \\(t\\approx${f2(minAt(pi.speed, pi.t).t)}\\)의 ${f2(minAt(pi.speed, pi.t).v)}까지 떨어졌다가 다시 가속하고(\\(\\lVert a_\\parallel\\rVert\\) 최대: \\(t\\approx${f2(peak(pi, 'aPar').t)}\\)),
          어느 mode로 갈지 posterior가 결정되는 \\(t\\approx${f2(peak(pi, 'aPerp').t)}\\) 부근에서 방향을 틉니다(\\(\\lVert a_\\perp\\rVert\\) 최대).
          Component OT는 각 noise piece를 가장 가까운 mode에 대응시키므로 한 점에서 평균되는 방향들이 거의 같아 경로가 곧아집니다.
          같은 수의 함수 평가로 더 정확한 샘플을 얻으므로, 같은 품질에 필요한 NFE가 줄어듭니다.</p>
          <p><b>분해.</b> 매칭은 같고 pair 내부만 independent로 둔 “Component OT (매칭만)”의 S는 ${f3(match.diag.straightness)}입니다.
          개선의 대부분은 <i>component 매칭</i>에서 오고, Bures map에 의한 pair 내부 정렬이 나머지를 줄입니다.
          다만 Euler의 ε-NFE는 매칭만 쓴 쪽이 ${nfeS(nfe(match, 'euler', ctx), 'euler')}로 오히려 약간 작습니다.
          곡률 지표는 solver 오차의 좋은 <i>대리 지표</i>이지만, 오차가 시간·공간의 어디서 생기고 이후 얼마나 감쇠되는지에 따라 순위가 바뀔 수 있습니다.</p>`;
      },
    },
    {
      title: '② 교차가 사라지면 trajectory는 정확히 직선이 되고, Euler 1 step으로 충분하다',
      scenario: 'crossing',
      async compute(ctx) {
        const sc = ctx.SCENARIOS.crossing;
        const [ind, ot] = await ctx.summarize(sc);
        const [match] = await ctx.summarize(Object.assign({}, sc, { rows: [{ type: 'ot-match', lambda: 1 }] }));
        return { ind, ot, match, ctx };
      },
      render({ ind, ot, match, ctx }) {
        const pk = peak(ind.diag.profile, 'aPerp');
        const seq = [2, 3, 4, 5, 6].map((N) => `N=${N}: ${sci(errAt(ind, 'euler', N))}`).join(', ');
        return `<p>왼쪽 두 blob을 오른쪽 두 blob으로 보내는 경우, Independent coupling은 절반의 pair가 대각선으로 교차합니다.
          그러나 ODE의 해는 교차할 수 없고, 대칭성 때문에 \\(y=0\\)을 넘을 수도 없습니다. 그래서 아래로 향하던 입자들이 <b>\\(t\\approx${f2(pk.t)}\\)에서 급히 방향을 바꿉니다</b>
          (\\(\\mathbb E\\lVert a_\\perp\\rVert\\)의 최댓값 ${f2(pk.v)}, S = ${f3(ind.diag.straightness)}).</p>
          <p>Component OT + Bures map은 이 경우 \\(x\\mapsto x+(6,0)\\)라는 평행이동이고, 이는 볼록함수의 gradient이므로 <b>연속 분포 사이의 정확한 OT map</b>입니다.
          모든 trajectory가 등속 직선이 되어 S = ${sci(ot.diag.straightness)}, <b>Euler 1 step의 오차가 ${sci(errAt(ot, 'euler', 1))}</b>(부동소수점 오차 수준)입니다.
          매칭만 쓰고 blob 내부를 independent로 두면 S = ${f3(match.diag.straightness)}로 작은 곡률이 남습니다.</p>
          <div class="nums">Independent, Euler 오차: ${seq}</div>
          <p><b>해석.</b> Independent의 Euler 오차는 \\(N\\)에 대해 단조롭지 않습니다. \\(N\\)이 홀수이면 \\(t=0.5\\)가 격자점이 아니어서, 방향이 바뀌기 전의 velocity로 그 시점을 통째로 건너뛰는 step이 생깁니다.
          그러면 입자가 \\(y=0\\)을 넘어 반대쪽 blob으로 가 버립니다. 시간에 대해 급변하는 field에서는 <b>step의 개수만큼이나 step 격자가 그 시점을 어떻게 지나가는지가 중요</b>하다는 뜻입니다.</p>`;
      },
    },
    {
      title: '③ 곧은 경로도 공짜는 아니다: curvature와 velocity variation의 구분',
      scenario: 'basic',
      async compute(ctx) {
        const [ind, ot] = await ctx.summarize(ctx.SCENARIOS.basic);
        return { ind, ot, ctx };
      },
      render({ ind, ot, ctx }) {
        const po = ot.diag.profile;
        return `<p>Component OT의 trajectory는 거의 곧지만(\\(\\mathbb E\\!\\int\\lVert a_\\perp\\rVert dt\\) = ${f3(ot.diag.intAPerp)}),
          속력 변화 \\(\\mathbb E\\!\\int\\lVert a_\\parallel\\rVert dt\\) = ${f3(ot.diag.intAPar)}가 남아 있고, 그 최댓값은 출발점 \\(t\\approx${f2(peak(po, 'aPar').t)}\\)에 있습니다.
          그래서 Euler가 ε에 도달하는 데 1 step이 아니라 ${nfeS(nfe(ot, 'euler', ctx), 'euler')} NFE가 필요합니다.</p>
          <p><b>해석.</b> N(0,I)를 쪼갠 8개 piece는 서로 크게 겹쳐 있습니다. \\(t=0\\) 근처의 한 점은 여러 piece에 동시에 속하고, 그 piece들은 서로 다른 mode를 향합니다.
          그래서 출발 직후의 velocity는 평균되어 작다가, posterior가 한 piece로 정해지면서 빨라집니다
          (평균 속력 ${f2(po.speed[0])} → ${f2(po.speed[po.speed.length - 1])}).
          방향은 거의 그대로이고 속력만 변하므로 그림에서는 곧아 보이지만, Euler의 국소 오차 \\(\\tfrac{h^2}{2}a\\)에는 \\(a_\\parallel\\)도 그대로 들어갑니다.
          “곧은 경로”만으로는 충분하지 않고, 정확한 OT처럼 <b>등속</b> 직선이어야 1-step 생성이 가능합니다(관찰 ②).
          §4의 차트에서 두 성분의 시간 분포를 직접 비교해 보세요.</p>`;
      },
    },
    {
      title: '④ 같은 marginal이라도 나쁜 coupling은 independent보다 나쁘다',
      extra: true,
      scenario: 'anti',
      async compute(ctx) {
        const sc = ctx.SCENARIOS.anti;
        const [anti, ot] = await ctx.summarize(sc);
        const [ind] = await ctx.summarize(Object.assign({}, sc, { rows: [{ type: 'independent', lambda: 1 }] }));
        return { anti, ot, ind, ctx };
      },
      render({ anti, ot, ind, ctx }) {
        const row = (name, r) => `${name}: cost ${f2(r.cost)}, S ${f3(r.diag.straightness)}, 길이비 ${f3(r.diag.lengthRatio)}, ε-NFE Euler ${nfeS(nfe(r, 'euler', ctx), 'euler')} / Heun ${nfeS(nfe(r, 'heun', ctx), 'heun')}`;
        return `<p>Two moons target에서 component 매칭의 cost를 <i>최대화</i>한 Anti-OT coupling은 marginal이 정확히 같은데도 가장 비효율적입니다.</p>
          <div class="nums">${row('Anti-OT', anti)}<br>${row('Independent', ind)}<br>${row('Component OT', ot)}</div>
          <p><b>해석.</b> Anti-OT의 conditional path들은 서로 체계적으로 교차합니다. marginal ODE는 교차할 수 없으므로 입자들은 “남의 목적지”로 우회하고,
          trajectory 길이가 직선 거리의 ${f2(anti.diag.lengthRatio)}배가 됩니다. Euler는 64 NFE 안에 ε에 도달하지 못합니다.
          Coupling은 단순히 “얼마나 멀리 가는가”(cost)가 아니라 <b>conditional path들이 얼마나 교차하는가</b>를 통해 sampling 비용을 결정합니다.</p>`;
      },
    },
    {
      title: '⑤ Coupling을 연속적으로 보간하면 곡률과 계산량이 함께 줄어든다',
      extra: true,
      scenario: 'blend',
      async compute(ctx) {
        const lams = [0, 0.25, 0.5, 0.75, 1];
        const sc = Object.assign({}, ctx.SCENARIOS.basic, { rows: lams.map((l) => ({ type: 'ot-bures', lambda: l })) });
        const res = await ctx.summarize(sc);
        return { lams, res, ctx };
      },
      render({ lams, res, ctx }) {
        const rows = res.map((r, i) => `<tr><td>${lams[i].toFixed(2)}</td><td>${f2(r.cost)}</td><td>${f3(r.diag.straightness)}</td><td>${deg(r.diag.turning)}</td><td>${nfeS(nfe(r, 'euler', ctx), 'euler')}</td><td>${nfeS(nfe(r, 'heun', ctx), 'heun')}</td></tr>`).join('');
        const lin = (res[0].diag.straightness + res[4].diag.straightness) / 2;
        return `<p>\\(\\pi_\\lambda=(1-\\lambda)\\,\\pi_{\\text{indep}}+\\lambda\\,\\pi_{\\text{OT}}\\)는 모든 \\(\\lambda\\)에서 같은 marginal을 갖는 coupling입니다.</p>
          <div class="table-wrap"><table class="metrics"><thead><tr><th>λ</th><th>cost</th><th>S</th><th>Θ</th><th>ε-NFE Euler</th><th>ε-NFE Heun</th></tr></thead><tbody>${rows}</tbody></table></div>
          <p><b>해석.</b> cost \\(\\mathbb E\\lVert X_1-X_0\\rVert^2\\)는 \\(\\pi\\)에 대해 선형이므로 \\(\\lambda\\)에 정확히 선형으로 줄어듭니다.
          반면 S는 \\(\\lambda=0.5\\)에서 ${f3(res[2].diag.straightness)}로, 양 끝의 평균 ${f3(lin)}보다 작습니다.
          \\(v_t\\)가 posterior를 통해 coupling에 <i>비선형적으로</i> 의존하기 때문입니다. ε-NFE도 \\(\\lambda\\)에 따라 단조롭게 줄어듭니다.
          반면 총 회전각 Θ는 단조롭지 않습니다. 속력이 아주 작은 입자의 방향 전환은 각도에는 크게 잡히지만 위치 오차에는 거의 기여하지 않기 때문에,
          Θ는 기하학적 지표로만 읽어야 합니다.</p>`;
      },
    },
    {
      title: '⑥ 근사 OT의 한계: component가 하나뿐인 source에서는 매칭할 것이 없다',
      extra: true,
      scenario: 'single',
      async compute(ctx) {
        const [ind, ot] = await ctx.summarize(ctx.SCENARIOS.single);
        return { ind, ot, ctx };
      },
      render({ ind, ot, ctx }) {
        return `<p>Source가 단일 Gaussian N(0,I)이면 component 사이의 이산 OT 계획은 \\(P_{1j}=b_j\\) 하나뿐입니다.
          즉 noise 샘플이 <b>어느 target cell로 갈지는 \\(X_0\\)와 무관하게 무작위로</b> 정해지고, Bures map은 그 cell 내부의 배치만 정렬합니다.</p>
          <div class="nums">S: ${f3(ind.diag.straightness)} (Independent) → ${f3(ot.diag.straightness)} (Component OT) &nbsp;|&nbsp; ε-NFE Euler ${nfeS(nfe(ind, 'euler', ctx), 'euler')} → ${nfeS(nfe(ot, 'euler', ctx), 'euler')}, Heun ${nfeS(nfe(ind, 'heun', ctx), 'heun')} → ${nfeS(nfe(ot, 'heun', ctx), 'heun')}</div>
          <p><b>해석.</b> 개선이 미미합니다(S ${((1 - ot.diag.straightness / ind.diag.straightness) * 100).toFixed(0)}% 감소).
          N(0,I)를 8개 piece로 나눈 기본 설정에서 큰 개선이 나온 것은 source를 공간적으로 분할해 “어느 noise가 어느 mode로 갈지”를 \\(X_0\\)의 위치로 결정했기 때문입니다.
          실제 학습에서는 이 역할을 minibatch OT coupling(Tong et al., 2024; Pooladian et al., 2023)이나 rectified flow의 reflow(Liu et al., 2023)가 맡습니다.
          이 페이지의 component OT는 그 효과를 해석적으로 볼 수 있게 만든 <i>근사적 구성</i>이며, 연속 분포 사이의 정확한 OT가 아닙니다.</p>`;
      },
    },
    {
      title: '⑦ 날카로운 target: t→1 부근의 공간적 stiffness가 고차 solver의 이점을 지운다',
      extra: true,
      scenario: 'sharp',
      async compute(ctx) {
        const [ind, ot] = await ctx.summarize(ctx.SCENARIOS.sharp);
        const [indB] = await ctx.summarize(Object.assign({}, ctx.SCENARIOS.basic, { rows: [{ type: 'independent', lambda: 1 }] }));
        return { ind, ot, indB, ctx };
      },
      render({ ind, ot, indB, ctx }) {
        const pj = peak(ind.diag.profile, 'jac');
        return `<p>Target component의 σ를 0.25에서 0.08로 줄이면 velocity field가 데이터 끝(\\(t\\to1\\))에서 급격히 변합니다.
          Independent coupling에서 \\(\\mathbb E\\lVert\\nabla_x v\\rVert_F\\)는 \\(t\\approx${f2(pj.t)}\\)에서 최대 ${f2(pj.v)}입니다.</p>
          <div class="nums">Independent, σ=0.08: ε-NFE Euler ${nfeS(nfe(ind, 'euler', ctx), 'euler')} vs Heun ${nfeS(nfe(ind, 'heun', ctx), 'heun')} &nbsp;|&nbsp; Component OT, σ=0.08: Euler N=1 오차 ${sci(errAt(ot, 'euler', 1))} vs Heun N=1 오차 ${sci(errAt(ot, 'heun', 1))}</div>
          <p><b>해석.</b> Heun의 corrector는 \\(t=1\\)에서 Euler가 예측한 (부정확한) 위치의 velocity를 평가합니다. \\(h\\lVert\\nabla_x v\\rVert\\gtrsim1\\)이면 이 평가가 위치 오차에 과민해져,
          2차 정확도라는 장점이 <b>작은 NFE에서는 나타나지 않습니다</b>(위 수치처럼 같은 NFE에서 Euler가 낫기도 합니다).
          diffusion sampler들이 데이터 쪽에 step을 촘촘히 배치하거나 마지막 step을 1차로 처리하는 것(Karras et al., 2022)도 같은 맥락입니다.
          한편 강한 수축(contraction)은 앞서 생긴 오차를 mode 중심으로 끌어모아 지우기도 합니다.
          Independent의 Euler \\(N=4\\) 오차는 σ=0.25일 때 ${sci(errAt(indB, 'euler', 4))}, σ=0.08일 때 ${sci(errAt(ind, 'euler', 4))}입니다.
          endpoint 오차는 “맞는 mode에 도착했는가”에 지배되므로, stiffness가 항상 나쁜 것만은 아닙니다.</p>`;
      },
    },

  ];
})();
