# Flow Matching의 Coupling과 Sampling Efficiency

**Interactive visualization** · Topics in System Software (Mathematical Principles of Diffusion Models), Fall 2026

> 각 noise–data pair의 conditional path는 직선인데, 왜 실제 생성 ODE의 trajectory는 휘어질까?
> 같은 두 분포 사이에서 **coupling만 바꿔가며**, 신경망 학습 없이 **해석적으로 계산한** marginal velocity field로
> conditional path와 ODE trajectory의 차이, velocity field의 공간·시간적 변화, 그리고 Euler/Heun solver의 계산량 대비 정확도를 비교합니다.

- **Website**: <https://lks1225.github.io/flow-matching-coupling-viz/>
- **Source code**: <https://github.com/lks1225/flow-matching-coupling-viz>
- **수치 검증 페이지**: `tests/index.html`

---

## 1. 주제와 수학적 배경

### Flow Matching과 coupling
Source(noise) 분포 $p_0$와 target(data) 분포 $p_1$의 결합분포, 즉 **coupling** $\pi(X_0, X_1)$을 고르고 linear interpolation을 쓰면

$$X_t = (1-t)X_0 + tX_1,\qquad u = X_1 - X_0 .$$

각 pair의 conditional path는 등속 직선이지만, 생성에 쓰는 것은 **marginal velocity field**입니다.

$$v_t(x) = \mathbb E[X_1 - X_0 \mid X_t = x],\qquad \dot x_t = v_t(x_t).$$

$v_t$는 Flow Matching loss $\int_0^1\mathbb E\lVert v_t(X_t)-(X_1-X_0)\rVert^2dt$의 최소해이며, continuity equation을 만족하므로 ODE는 $p_0$를 정확히 $p_1$으로 옮깁니다.
같은 점을 지나는 pair들의 방향이 다르면 평균된 속도는 어느 직선과도 다르고, ODE 해는 서로 교차할 수 없으므로 trajectory가 휩니다.
**어떤 pair들이 같은 점을 지나는지는 coupling이 결정**하므로, $p_0, p_1$이 같아도 coupling에 따라 $v_t$와 sampling 효율이 달라집니다.

### 닫힌 형태 (학습 불필요)
$p_0=\sum_i a_i\mathcal N(\mu_i,\Sigma_i)$, $p_1=\sum_j b_j\mathcal N(m_j,S_j)$이고 coupling이 (퇴화 가능한) 결합 Gaussian pair component들의 mixture

$$\pi=\sum_r w_r\,\mathcal N\!\left(\begin{bmatrix}\mu_r\\ m_r\end{bmatrix},\begin{bmatrix}\Sigma_r&K_r\\ K_r^\top&S_r\end{bmatrix}\right)$$

이면, component $r$ 안에서 $(X_t, U)$가 결합 Gaussian이므로

$$
\begin{aligned}
X_t\mid r&\sim\mathcal N(M_r, C_r),\quad M_r=(1-t)\mu_r+tm_r,\quad C_r=(1-t)^2\Sigma_r+t^2S_r+t(1-t)(K_r+K_r^\top),\\
\mathbb E[U\mid X_t=x,r]&=(m_r-\mu_r)+G_r(x-M_r),\quad G_r=\big[(1-t)K_r^\top+tS_r-(1-t)\Sigma_r-tK_r\big]C_r^{-1},\\
v_t(x)&=\sum_r\gamma_r(x)\,\mathbb E[U\mid X_t=x,r],\qquad \gamma_r(x)\propto w_r\,\mathcal N(x;M_r,C_r).
\end{aligned}
$$

공간 Jacobian도 해석적으로 계산합니다: $\nabla_xv=\sum_r\gamma_rG_r+\sum_r\gamma_r\,\mathbb E[U\mid x,r](s_r-\bar s)^\top$, $s_r=-C_r^{-1}(x-M_r)$, $\bar s = \nabla\log p_t$.

### 비교하는 coupling
| Coupling | 정의 |
|---|---|
| Independent | $\pi=p_0\otimes p_1$ — 모든 $(i,j)$, $w_{ij}=a_ib_j$, $K=0$ |
| Component OT + Bures map | component 간 이산 OT $\min_P\sum P_{ij}W_2^2(\mathcal N_i,\mathcal N_j)$ + pair 내부 Gaussian OT map $X_1=m_j+A_{ij}(X_0-\mu_i)$, $A_{ij}=\Sigma_i^{-1/2}(\Sigma_i^{1/2}S_j\Sigma_i^{1/2})^{1/2}\Sigma_i^{-1/2}$, $K=\Sigma_iA_{ij}$ (Delon & Desolneux, 2020) |
| Component OT (매칭만) | 같은 매칭 $P$, pair 내부는 independent — 매칭과 pair 내부 정렬의 효과 분리 |
| Anti-OT | cost를 **최대화**하는 매칭 + Bures map — 같은 marginal의 “나쁜” coupling |
| 보간 $\pi_\lambda$ | $(1-\lambda)\pi_\text{indep}+\lambda\pi_\text{struct}$ — 모든 $\lambda$에서 같은 marginal |

> ⚠️ **Component OT는 연속 분포 사이의 정확한 OT가 아닌 근사적 구성입니다.** 한 source component가 여러 target으로 나뉠 수 있고(이때 목적지 선택은 $X_0$와 무관), component별 affine map을 이어 붙인 것은 전역적으로 cyclically monotone하지 않습니다.
> 정확한 OT(Brenier map)라면 trajectory가 모두 등속 직선이 되어 Euler 1 step이 정확합니다(관찰 ② 참고).

### Solver 오차와 trajectory 기하
Euler 국소 오차는 $\tfrac{h^2}{2}a + O(h^3)$, $a=\ddot x=\partial_tv+(\nabla_xv)v$입니다. 이를 진행 방향 성분 $a_\parallel$(속력 변화)과 수직 성분 $a_\perp$(방향 변화, $\kappa=\lVert a_\perp\rVert/\lVert v\rVert^2$)으로 나누어 **curvature와 velocity variation을 구분**합니다.

| 지표 | 정의 |
|---|---|
| Straightness $S$ | $\mathbb E\int_0^1\lVert(x_1-x_0)-v_t(x_t)\rVert^2dt$ (Liu et al., 2023), 등속 직선이면 0 |
| 총 회전각 $\Theta$ | $\mathbb E\int_0^1\lVert a_\perp\rVert/\lVert v\rVert\,dt=\mathbb E\int\kappa\,ds$ |
| $\mathbb E\int\lVert a_\parallel\rVert dt$, $\mathbb E\int\lVert a_\perp\rVert dt$ | 속력 변화 / 방향 변화의 총량 |
| Endpoint error | $\mathbb E\lVert\hat x_1-x_1^\text{ref}\rVert$, reference = RK4 128 step |
| NFE | Euler $N$, Heun $2N$ |
| ε-NFE | 오차 곡선의 log–log 보간으로 구한, 오차 $\le\varepsilon=0.05$에 필요한 NFE |

---

## 2. 사용 방법

### ① Dynamics Lab
- 두 행(A, B)은 **같은 $p_0,p_1$과 같은 초기 noise 600개**를 쓰고 coupling만 다릅니다. 각 행에서 coupling과 $\lambda$를 고릅니다.
- 세 패널: **Conditional paths**(pair 직선과 $x_t$) · **Marginal velocity field**(quiver + heatmap) · **ODE trajectories**(RK4 reference).
- 시간 슬라이더 / ▶ 재생(스페이스바)으로 $t$를 움직입니다.
- **그림을 클릭(드래그)하면 probe 입자 $x_0$가 놓입니다.** 왼쪽에는 $\pi(X_1\mid X_0=x_0)$에서 뽑은 pair 직선들이, 가운데·오른쪽에는 그 입자의 실제 ODE trajectory가 그려집니다.
- **✥ Target 편집**을 켜고 target component의 중심을 드래그하면 분포가 바뀌고 모든 계산이 다시 수행됩니다.
- 배경 heatmap: 밀도 $p_t$ / 속력 $\lVert v\rVert$ / 공간 변화 $\lVert\nabla_xv\rVert_F$ / 시간 변화 $\lVert\partial_tv\rVert$.
- **추천 시나리오** 버튼 6개가 관찰과 해석에 쓰인 설정을 바로 불러옵니다.

### ② Sampling Lab
- step 수 $N$ 슬라이더와 Euler/Heun 선택.
- 좌·중: 40개 입자의 solver 경로(진한 선과 점), reference 경로(회색), endpoint 오차 벡터(빨강), 600개 solver 샘플(점 구름).
- 우: **Error vs NFE** log–log 곡선 4개(A/B × Euler/Heun), 현재 $N$ 표시, 목표 오차 ε 기준선. 마우스를 올리면 값이 보입니다.
- 아래 표: $S$, $\Theta$, 현재 $N$의 Euler/Heun 오차, ε-NFE, reference 자체 오차.

### ③ 곧음 ≠ 등속
- $\mathbb E\lVert a_\perp\rVert$(방향 변화)와 $\mathbb E\lVert a_\parallel\rVert$(속력 변화)를 $t$의 함수로 그립니다(세로선 = 현재 $t$).

### 수학 설명과 관찰
- 본문에는 발표에 필요한 핵심 식과 관찰 3개(①②③)만 보이고, 전체 유도·지표 정의·추가 관찰 4개는 "펼쳐 보기"에 접혀 있습니다.

### 로컬 실행
빌드 과정이 없는 정적 사이트입니다.
```bash
python3 -m http.server 8000
```
브라우저에서 `http://localhost:8000` (테스트: `http://localhost:8000/tests/`). `index.html`을 파일로 직접 열어도 동작합니다.

### GitHub Pages 배포
1. 이 폴더를 GitHub 저장소로 push
2. Settings → Pages → Source: `Deploy from a branch`, Branch: `main` / `(root)`
3. <https://lks1225.github.io/flow-matching-coupling-viz/>에서 접속

---

## 3. 구현 세부사항

```
index.html            페이지 구조와 설명 (KaTeX로 수식 렌더링)
css/style.css         디자인 토큰(라이트/다크), 반응형 레이아웃
js/math.js            seeded RNG (mulberry32 + Marsaglia polar), 2×2 행렬 연산(닫힌 형태 SPD sqrt, Cholesky)
js/distributions.js   source/target GMM preset, 샘플링, 모멘트
js/coupling.js        W2 cost, 이산 OT(min-cost flow), Bures map, coupling 구성, pair/조건부 샘플링
js/field.js           marginal velocity v_t, log p_t, 해석적 Jacobian ∇v (§1의 식 그대로)
js/solvers.js         Euler / Heun / RK4 (batched, 시간별 precompute 캐시)
js/metrics.js         가속도 분해, straightness, 회전각, 오차 곡선
js/render.js          캔버스 렌더링(타원, heatmap, quiver, trajectory)
js/charts.js          log/linear line chart + crosshair tooltip
js/observations.js    관찰과 해석 (수치를 브라우저에서 재계산하여 채움)
js/app.js             상태, 계산 파이프라인, UI 바인딩
tests/index.html      수치 검증
```

- **Velocity 계산.** 시간 $t$마다 모든 pair component의 $M_r, C_r^{-1}, G_r$, log 정규화 상수를 한 번 미리 계산(`Field.prep`)하고, 입자마다 **streaming log-sum-exp**(online softmax)로 posterior 가중 평균을 구합니다. Heun/RK4의 stage 시간이 step 사이에 공유되므로 `prep` 결과를 캐시합니다.
- **이산 OT.** component 수가 작으므로(≤16) successive shortest path(Bellman–Ford) min-cost flow로 정확히 풉니다. Anti-OT는 cost의 부호를 바꾼 같은 문제입니다.
- **Bures map.** 2×2 SPD 행렬의 제곱근을 닫힌 형태 $\sqrt{M}=(M+\sqrt{\det M}\,I)/\sqrt{\operatorname{tr}M+2\sqrt{\det M}}$로 계산합니다.
- **가속도.** $\partial_tv$는 중앙차분($\delta=10^{-4}$), $\nabla_xv$는 해석적, $a=\partial_tv+(\nabla_xv)v$.
- **공정한 비교.** 두 coupling은 같은 seed의 초기 noise 600개를 공유합니다. 오차 곡선은 $N\in\{1,2,3,4,5,6,8,10,12,16,20,24,32,48,64\}$에서 계산합니다.
- **반응성.** probe 이동·target 드래그·λ 슬라이더는 가벼운 부분(coupling, field, pair 샘플)만 즉시 다시 계산하고, reference trajectory·지표·오차 곡선은 generator로 단계를 나눠 이벤트 루프에 양보하며 계산합니다. heatmap은 $(모드, t)$별로 캐시합니다.

### 수치 검증 (`tests/index.html`)
| 항목 | 결과 |
|---|---|
| Bures map: $A\Sigma_0A=S_1$, $A$ 대칭 | 잔차 ≈ 1e-14 |
| 이산 OT 최적성 (5×5 전수조사 대비, 20회) | 모두 최적 |
| Coupling marginal $\sum_jP_{ij}=a_i$, $\sum_iP_{ij}=b_j$ | 오차 ≈ 1e-17 |
| 해석적 $v_t$ vs Monte-Carlo 회귀 $\mathbb E[X_1-X_0\mid X_t\approx x]$ (40만 pair) | 상대편차 ≤ 0.074 (커널 bias 포함) |
| 해석적 Jacobian vs 유한차분 | 상대오차 ≈ 4e-8 |
| Continuity equation $\partial_tp+\nabla\cdot(pv)=0$ | 상대잔차 ≈ 5e-6 |
| ODE가 $p_0\to p_1$ 수송 (모멘트, mode 질량) | 평균 편차 ≤ 0.07, mode 질량 편차 ≤ 0.007 |
| RK4 128 step reference vs 512 step | 평균 차이 ≤ 1e-7 |

---

## 4. 주요 관찰과 해석
(웹페이지 §6은 아래 수치를 브라우저에서 같은 코드로 다시 계산해서 보여줍니다. 600 입자, seed 고정, ε = 0.05.)

| 시나리오 | Coupling | cost | $S$ | Euler ε-NFE | Heun ε-NFE |
|---|---|---:|---:|---:|---:|
| N(0,I)→8 Gaussians (σ=0.25) | Independent | 15.09 | 2.764 | 23.6 | 6.3 |
| | Component OT (매칭만) | 7.88 | 0.323 | 8.4 | 4.3 |
| | Component OT + Bures | 7.18 | 0.276 | 9.8 | 3.4 |
| 두 blob → 두 blob | Independent | 46.68 | 6.131 | 56.8 | 14.8 |
| | Component OT + Bures (= 정확한 OT) | 36.00 | ≈0 | **1** | 2 |
| N(0,I)→Two moons | Anti-OT | 12.63 | 4.856 | > 64 | 16.6 |
| | Independent | 8.89 | 1.699 | 61.4 | 12.6 |
| | Component OT + Bures | 3.45 | 0.150 | 14.0 | 7.5 |
| 단일 N(0,I)→Checkerboard | Independent → Component OT | 12.18 → 10.98 | 2.293 → 1.974 | 61.4 → 54.4 | 13.4 → 12.1 |
| 8 Gaussians (σ=0.08) | Independent | 14.97 | 2.939 | 6.3 | 9.6 |

1. **직선 conditional path ≠ 직선 trajectory.** Independent coupling에서는 $v_0(x)=\mathbb E[X_1]-x=-x$라서 입자들이 처음에 원점 쪽으로 움직이다 거의 멈추고, $t\approx0.53$에서 mode가 결정되며 방향을 틉니다. Component OT는 $S$를 약 10배 줄이고, ε 달성 NFE를 Euler 23.6→9.8, Heun 6.3→3.4로 줄입니다. 개선의 대부분은 component 매칭에서 옵니다.
2. **교차가 없으면 Euler 1 step이면 충분하다.** 두 blob 사이의 평행이동은 정확한 OT map이므로 trajectory가 등속 직선이 되고, Euler 1 step 오차가 ~1e-17입니다. Independent는 $t=0.5$에서 급격히 방향을 바꾸며, $N$이 홀수일 때 그 시점을 건너뛰는 step 때문에 오차가 $N$에 대해 단조롭지 않습니다(N=2,3,4,5: 1.14, 1.39, 0.51, 1.20).
3. **곧은 경로도 등속이어야 한다.** Component OT 경로는 거의 곧지만, source piece들이 겹쳐 있어 출발 직후 속력이 변합니다($a_\parallel$이 $t=0$에서 최대). 그래서 1-step 생성에는 곧은 경로만이 아니라 **등속 직선**이 필요합니다.
4. **나쁜 coupling은 independent보다 나쁘다.** Anti-OT는 marginal이 같아도 conditional path들이 체계적으로 교차하여 trajectory 길이가 직선 거리의 1.74배가 되고, Euler는 64 NFE 안에 ε에 도달하지 못합니다.
5. **보간 $\pi_\lambda$.** cost는 $\lambda$에 선형으로, $S$는 그보다 빠르게(볼록하게) 감소합니다(λ=0.5에서 1.147 < 선형 보간 1.520). ε-NFE도 단조 감소합니다. 회전각 Θ는 단조롭지 않으므로 기하학적 지표로만 읽어야 합니다.
6. **근사 OT의 한계.** Source가 단일 Gaussian이면 component 매칭이 무의미해져(목적지가 $X_0$와 무관), 개선이 S 14%에 그칩니다. 실제 학습에서 이 역할은 minibatch OT나 reflow가 맡습니다.
7. **날카로운 target의 stiffness.** σ=0.08에서 $\lVert\nabla_xv\rVert$가 $t\to1$ 부근에서 커지고, 작은 NFE에서는 Heun의 2차 정확도 이점이 사라집니다(Independent: Euler 6.3 vs Heun 9.6 NFE). 동시에 강한 수축은 앞서 생긴 오차를 mode 중심으로 모아 지우기도 합니다.

---

## 5. References
1. Y. Lipman et al. *Flow Matching for Generative Modeling.* ICLR 2023.
2. X. Liu, C. Gong, Q. Liu. *Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow.* ICLR 2023.
3. M. S. Albergo, E. Vanden-Eijnden. *Building Normalizing Flows with Stochastic Interpolants.* ICLR 2023.
4. A. Tong et al. *Improving and Generalizing Flow-Based Generative Models with Minibatch Optimal Transport.* TMLR 2024.
5. A.-A. Pooladian et al. *Multisample Flow Matching: Straightening Flows with Minibatch Couplings.* ICML 2023.
6. J. Delon, A. Desolneux. *A Wasserstein-type Distance in the Space of Gaussian Mixture Models.* SIAM J. Imaging Sciences, 2020.
7. S. Lee, B. Kim, J. C. Ye. *Minimizing Trajectory Curvature of ODE-based Generative Models.* ICML 2023.
8. T. Karras et al. *Elucidating the Design Space of Diffusion-Based Generative Models.* NeurIPS 2022.
9. R. J. McCann. *A Convexity Principle for Interacting Gases.* Advances in Mathematics, 1997.

Libraries: [KaTeX](https://katex.org) (수식 렌더링, CDN). 그 외 모든 계산·시각화는 의존성 없는 vanilla JavaScript + Canvas API로 구현했습니다.

### Use of Generative AI
이 프로젝트의 웹 구현에는 생성형 AI 도구를 활용했습니다. 수식과 구현의 정확성은 `tests/index.html`의 수치 검증으로 확인했습니다.
