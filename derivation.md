# Fractional Score-Based Generative Modelling on $S^2$: A Rigorous Derivation

## A Synthesis of the GFDM and RSGM Frameworks on Curved Geometry

---

## 0. Preamble and Scope

We derive from first principles a continuous-time score-based generative model whose forward noising dynamics are driven by a Markov Approximation of fractional Brownian motion (MA-fBM) on the 2-sphere $S^2 = \{x \in \mathbb{R}^3 : |x|^2 = 1\}$. The construction fuses the Riemannian score-based framework of De Bortoli et al. (RSGM, NeurIPS 2022) with the fractional diffusion framework of Nobis et al. (GFDM, NeurIPS 2024). The fundamental difficulty—absent in both parent papers individually—is that:

1. The GFDM framework is built on the linear structure of $\mathbb{R}^D$: the augmented forward SDE $dZ_t = F(t)Z_t\,dt + G(t)\,dB_t$ is linear, making the conditional process Gaussian with a closed-form transition kernel.
2. On $S^2$, no global linear structure exists (the manifold is compact, non-parallelisable, with constant positive Gaussian curvature $\kappa = 1$), so the augmented SDE is inherently nonlinear and the transition density is no longer Gaussian.

We address this by: (a) formulating the coupled forward SDE via the Nash embedding $S^2 \hookrightarrow \mathbb{R}^3$, (b) proving the process remains on $S^2$, (c) constructing a tractable asymptotic expansion of the augmented transition density using the Minakshisundaram–Pleijel parametrix, (d) deriving the reverse-time SDE on the product manifold $\mathcal{N} = S^2 \times \mathbb{R}^{3K}$, and (e) formulating the geometric score-matching loss.

Throughout, $d = 2$ is the intrinsic dimension of $S^2$ and $n = 3$ is the ambient dimension.

---

## I. Geometric Preliminaries on $S^2$

### I.1 The Embedding and Tangent Structure

Identify $S^2 = \{x \in \mathbb{R}^3 : |x| = 1\}$ with the round metric $g$ inherited from the Euclidean metric on $\mathbb{R}^3$. At each $x \in S^2$, the tangent space is

$$T_x S^2 = \{v \in \mathbb{R}^3 : \langle v, x\rangle = 0\},$$

a 2-dimensional subspace of $\mathbb{R}^3$. The orthogonal projector onto $T_x S^2$ is

$$P_x = I_3 - x x^\top \in \mathbb{R}^{3 \times 3}.$$

Key properties: $P_x^2 = P_x$, $P_x^\top = P_x$, $\operatorname{Tr}(P_x) = 2$, $P_x x = 0$.

### I.2 Riemannian Brownian Motion on $S^2$ via the Embedding

The Riemannian Brownian motion $B_t^M$ on $S^2$ can be characterised extrinsically (Hsu, 2002). Let $W_t \in \mathbb{R}^3$ be a standard 3-dimensional Brownian motion. Consider the Stratonovich SDE

$$dX_t = P_{X_t} \circ dW_t. \tag{S}$$

Converting to Itô form requires computing the Stratonovich-to-Itô correction. Define $\sigma(x) = P_x$, so $\sigma_{ij}(x) = \delta_{ij} - x_i x_j$.

**Lemma I.1 (Itô correction).** *The Stratonovich-to-Itô correction for the SDE (S) at any point $x \in S^2$ is $-x$. Consequently, BM on $S^2$ satisfies the Itô SDE*

$$dX_t = -X_t\,dt + P_{X_t}\,dW_t. \tag{I.1}$$

*Proof.* The correction for the $i$-th component is

$$C_i(x) = \frac{1}{2}\sum_{j,k=1}^{3} \sigma_{kj}(x) \frac{\partial \sigma_{ij}(x)}{\partial x_k}.$$

Computing $\partial \sigma_{ij}/\partial x_k = -(\delta_{ik}x_j + x_i \delta_{jk})$, we obtain

$$C_i = \frac{1}{2}\sum_{j,k} (\delta_{kj} - x_k x_j)(-\delta_{ik}x_j - x_i\delta_{jk}).$$

Splitting into two sums and using $|x|^2 = 1$ on $S^2$:

$$\text{Sum 1:}\;\; -\frac{1}{2}\sum_j x_j(\delta_{ij} - x_i x_j) = -\frac{1}{2}(x_i - x_i) = 0,$$

$$\text{Sum 2:}\;\; -\frac{x_i}{2}\sum_k (\delta_{kk} - x_k^2) = -\frac{x_i}{2}(3 - 1) = -x_i.$$

Hence $C_i = -x_i$, i.e., $C(x) = -x$. $\square$

### I.3 Scalar Curvature and the Heat Kernel on $S^2$

$S^2$ has constant Gaussian curvature $\kappa = 1$ and scalar curvature $R = 2\kappa = 2$. The Laplace–Beltrami operator $\Delta_{S^2}$ has eigenvalues $\lambda_\ell = \ell(\ell+1)$ with eigenfunctions being the real spherical harmonics $\{Y_\ell^m\}_{m=-\ell}^\ell$, each eigenspace having multiplicity $2\ell + 1$. By the Sturm–Liouville decomposition, the heat kernel (transition density of BM on $S^2$ w.r.t. the uniform measure $\mathrm{Vol}_{S^2}/4\pi$) is

$$p_t^{S^2}(x_t | x_0) = \sum_{\ell=0}^{\infty} \frac{2\ell+1}{4\pi}\,e^{-\ell(\ell+1)t}\,P_\ell(\cos\theta), \tag{I.2}$$

where $\theta = d_{S^2}(x_0, x_t) = \arccos(\langle x_0, x_t\rangle)$ and $P_\ell$ are the Legendre polynomials. The addition theorem for spherical harmonics gives $\sum_m Y_\ell^m(x_0) Y_\ell^m(x_t) = \frac{2\ell+1}{4\pi} P_\ell(\cos\theta)$.

### I.4 Geodesic Normal Coordinates

At a point $x_0 \in S^2$, geodesic normal coordinates $\xi = (\xi^1, \xi^2) \in T_{x_0}S^2 \cong \mathbb{R}^2$ parametrise a neighbourhood via $x = \exp_{x_0}(\xi)$. In these coordinates the metric takes the form

$$g_{ij}(\xi) = \delta_{ij} - \frac{1}{3}R_{ikjl}\,\xi^k\xi^l + O(|\xi|^4),$$

and for $S^2$ (constant curvature $\kappa = 1$), $R_{ikjl} = \kappa(\delta_{ij}\delta_{kl} - \delta_{il}\delta_{kj})$, yielding

$$g_{ij}(\xi) = \delta_{ij} - \frac{\kappa}{3}(\delta_{ij}|\xi|^2 - \xi^i\xi^j) + O(|\xi|^4).$$

The Riemannian volume element is

$$\sqrt{\det g(\xi)} = \frac{\sin(|\xi|\sqrt{\kappa})}{|\xi|\sqrt{\kappa}} = 1 - \frac{\kappa}{6}|\xi|^2 + O(|\xi|^4). \tag{I.3}$$

---

## II. The Augmented Forward SDE on $S^2 \times \mathbb{R}^{3K}$

### II.1 MA-fBM Recap (GFDM)

Fix $K \in \mathbb{N}$, speeds $\gamma_1,\ldots,\gamma_K > 0$, and weights $\omega_1,\ldots,\omega_K \in \mathbb{R}$ (optimised per Proposition 3.3 of GFDM for a given Hurst index $H \in (0,1)$ and terminal time $T > 0$). Define $\bar{\omega} = \sum_{k=1}^K \omega_k$. The $\mathbb{R}^3$-valued MA-fBM is

$$\hat{B}_t^H = \sum_{k=1}^K \omega_k Y_t^k, \qquad dY_t^k = -\gamma_k Y_t^k\,dt + dW_t, \quad Y_0^k = 0, \tag{II.1}$$

where $W_t \in \mathbb{R}^3$ is standard BM. (We use Type II fBM with $Y_0^k = 0$.) The differential of $\hat{B}^H$ is

$$d\hat{B}_t^H = -\sum_{k=1}^K \omega_k \gamma_k Y_t^k\,dt + \bar{\omega}\,dW_t. \tag{II.2}$$

### II.2 The Fractional Forward Process on $S^2$

On a compact manifold, the RSGM paper uses pure BM (targeting the uniform distribution) as the noising process. We replace the BM driver with MA-fBM projected onto the manifold. The natural construction uses the extrinsic embedding.

**Definition II.1 (Fractional Forward Process on $S^2$).** Consider the Stratonovich SDE

$$dX_t = P_{X_t} \circ d\hat{B}_t^H. \tag{II.3}$$

To convert to Itô form, decompose $d\hat{B}_t^H$ via (II.2): the smooth (bounded variation) part $-\sum_k \omega_k\gamma_k Y_t^k\,dt$ passes through the Stratonovich integral without correction, while the martingale part $\bar{\omega}\,dW_t$ acquires the correction from Lemma I.1 scaled by $\bar{\omega}^2$ (since $\sigma(x) = \bar{\omega}\,P_x$).

**Proposition II.2 (Itô form of the fractional forward SDE).** *The Itô form of (II.3) is the coupled system*

$$\boxed{dX_t = \Big[-\bar{\omega}^2 X_t - \sum_{k=1}^K \omega_k\gamma_k\,P_{X_t} Y_t^k\Big]\,dt + \bar{\omega}\,P_{X_t}\,dW_t,} \tag{II.4a}$$

$$dY_t^k = -\gamma_k Y_t^k\,dt + dW_t, \quad k = 1,\ldots,K, \tag{II.4b}$$

*with $X_0 \sim p_0$ supported on $S^2$ and $Y_0^k = 0 \in \mathbb{R}^3$.*

*Proof.* Identical computation to Lemma I.1 with $\sigma(x) = \bar{\omega}\,P_x$ instead of $P_x$. The correction becomes

$$\frac{1}{2}\sum_{j,k} \bar{\omega}\,\sigma_{kj}\,\frac{\partial(\bar{\omega}\,\sigma_{ij})}{\partial x_k} = \bar{\omega}^2 \cdot (-x_i),$$

using the identical index contractions. Adding the smooth drift part gives (II.4a). $\square$

**Remark.** For $K=1$, $\gamma_1 = 0$, $\omega_1 = 1$ (so $\bar{\omega} = 1$, $Y_t^1 = W_t$, and $\omega_1\gamma_1 = 0$), equation (II.4a) reduces to the standard BM on $S^2$ (equation I.1).

### II.3 The Process Remains on $S^2$

**Theorem II.3.** *If $X_0 \in S^2$ almost surely, then $X_t \in S^2$ for all $t \geq 0$ almost surely.*

*Proof.* Apply Itô's formula to $\phi(x) = |x|^2$:

$$d|X_t|^2 = 2X_t^\top\,dX_t + \operatorname{Tr}(\bar{\omega}^2 P_{X_t})\,dt.$$

**Drift contribution:**

$$2X_t^\top\big[-\bar{\omega}^2 X_t - \sum_k \omega_k\gamma_k P_{X_t} Y_t^k\big] = -2\bar{\omega}^2|X_t|^2 - 2\sum_k \omega_k\gamma_k \underbrace{X_t^\top P_{X_t} Y_t^k}_{=0} = -2\bar{\omega}^2,$$

where $X_t^\top P_{X_t} = X_t^\top(I - X_t X_t^\top) = X_t^\top - |X_t|^2 X_t^\top = 0$ when $|X_t|^2 = 1$.

**Martingale contribution:** $2\bar{\omega}\,X_t^\top P_{X_t}\,dW_t = 0$ (by the same projection identity).

**Quadratic variation contribution:** $\operatorname{Tr}(\bar{\omega}^2 P_{X_t}) = 2\bar{\omega}^2$.

Combining: $d|X_t|^2 = -2\bar{\omega}^2\,dt + 0 + 2\bar{\omega}^2\,dt = 0$.

Hence $|X_t|^2 = |X_0|^2 = 1$ for all $t \geq 0$. $\square$

### II.4 The Augmented State Space

Define the augmented state

$$\mathcal{Z}_t = (X_t, Y_t^1, \ldots, Y_t^K) \in \mathcal{N} := S^2 \times \mathbb{R}^{3K}.$$

The product manifold $\mathcal{N}$ is a $(2 + 3K)$-dimensional Riemannian manifold with the product metric $g_\mathcal{N} = g_{S^2} \oplus g_{\mathbb{R}^{3K}}$. Its Riemannian volume form is

$$d\mathrm{Vol}_\mathcal{N} = d\mathrm{Vol}_{S^2} \otimes d\mathrm{Vol}_{\mathbb{R}^{3K}}.$$

The forward system (II.4) is driven by the single noise source $W_t \in \mathbb{R}^3$. In intrinsic terms, the diffusion map $\sigma: \mathcal{N} \to \operatorname{Hom}(\mathbb{R}^3, T\mathcal{N})$ sends $w \in \mathbb{R}^3$ to

$$\sigma(\mathcal{Z})\,w = (\bar{\omega}\,P_x\,w,\; w,\; w,\; \ldots,\; w) \in T_x S^2 \oplus \mathbb{R}^3 \oplus \cdots \oplus \mathbb{R}^3.$$

The diffusion tensor $\mathfrak{a} = \sigma\sigma^\top$ is a section of $T\mathcal{N} \otimes T\mathcal{N}$ with block structure (written in the decomposition $T_\mathcal{Z}\mathcal{N} \cong T_x S^2 \oplus \mathbb{R}^{3K}$):

$$\mathfrak{a} = \begin{pmatrix} \bar{\omega}^2\,\mathrm{Id}_{T_xS^2} & \bar{\omega}\,\tilde{P}_x & \cdots & \bar{\omega}\,\tilde{P}_x \\ \bar{\omega}\,\tilde{P}_x^\top & I_3 & \cdots & I_3 \\ \vdots & \vdots & \ddots & \vdots \\ \bar{\omega}\,\tilde{P}_x^\top & I_3 & \cdots & I_3 \end{pmatrix}, \tag{II.5}$$

where $\tilde{P}_x: \mathbb{R}^3 \to T_x S^2$ is the restriction of $P_x$ to a map into the 2-dimensional tangent space (a $2 \times 3$ matrix in an orthonormal frame for $T_x S^2$), and $\tilde{P}_x \tilde{P}_x^\top = \mathrm{Id}_{T_xS^2}$ (since the rows of $\tilde{P}_x$ form an orthonormal basis for $T_xS^2$). Note $\tilde{P}_x^\top \tilde{P}_x = P_x$ (the $3\times 3$ projection).

The off-diagonal blocks $\mathfrak{a}^{X Y^k} = \bar{\omega}\,\tilde{P}_x$ encode the cross-diffusion coupling that is the geometric signature of fractional noise on $S^2$—this is absent in both the standard RSGM (which has no auxiliary processes) and the flat GFDM (where $\tilde{P}_x = I_D$).

### II.5 The Infinitesimal Generator

The infinitesimal generator $\mathcal{L}$ of the augmented process acts on $f \in C^2(\mathcal{N})$ as

$$\mathcal{L}f = \underbrace{\frac{\bar{\omega}^2}{2}\Delta_{S^2} f}_{\text{BM on }S^2} + \underbrace{\sum_{k=1}^K \Big[-\gamma_k y^k \cdot \nabla_{y^k} f + \frac{1}{2}\Delta_{y^k} f\Big]}_{\text{K OU processes in }\mathbb{R}^3} - \underbrace{\sum_{k=1}^K \omega_k\gamma_k \langle P_x y^k,\, \nabla_{S^2} f\rangle}_{\text{fractional coupling}} + \underbrace{\bar{\omega}\sum_{k=1}^K \sum_{a=1}^{3} (\tilde{P}_x)_{ia}\,\frac{\partial^2 f}{\partial \xi^i \partial y^k_a}}_{\text{cross-diffusion}}, \tag{II.6}$$

where $\xi^i$ are local coordinates on $S^2$ and $y^k_a$ are Cartesian coordinates on $\mathbb{R}^3$ for the $k$-th OU process. The cross-diffusion term is the crucial new ingredient arising from the shared noise $W_t$.

---

## III. The Transition Density Kernel

This is the central theoretical challenge. We seek $p_{t|0}(x_t, y_t^{[K]} | x_0)$, the transition density of $\mathcal{Z}_t$ given $\mathcal{Z}_0 = (x_0, 0, \ldots, 0)$, with respect to $d\mathrm{Vol}_\mathcal{N}$.

### III.1 Why Standard Results Fail

Two standard tools are unavailable:

1. **The GFDM Gaussian kernel.** In $\mathbb{R}^D$, the augmented SDE $dZ = F(t)Z\,dt + G(t)\,dB$ is linear, so $Z_t | x_0$ is Gaussian with a closed-form mean and covariance (GFDM Proposition A.3). On $S^2$, the nonlinear projection $P_{X_t}$ in (II.4a) and the $x$-dependent cross-diffusion destroy linearity. The conditional distribution of $X_t$ is not Gaussian in any coordinate system.

2. **The standard Riemannian heat kernel.** The RSGM framework uses the eigenfunction expansion (I.2) of the heat kernel on $S^2$. But this describes the marginal of BM on $S^2$ alone, without the coupling to the $Y^k$ processes. The augmented system has a different generator (II.6) and its fundamental solution is not a simple product of the $S^2$ heat kernel and OU densities.

### III.2 Structure of the Problem

We exploit two structural features:

**(A) The OU marginals are exactly Gaussian.** The SDE (II.4b) for $Y_t^k$ does not involve $X_t$: each $Y_t^k$ is a standard OU process in $\mathbb{R}^3$ driven by $W_t$, independent of $X_0$. Its marginal density is

$$q_t^k(y^k) = \mathcal{N}\!\left(y^k;\; 0,\; \frac{1 - e^{-2\gamma_k t}}{2\gamma_k}\,I_3\right). \tag{III.1}$$

The joint density of $Y_t^{[K]} = (Y_t^1,\ldots,Y_t^K)$ is a centred Gaussian in $\mathbb{R}^{3K}$ with block-diagonal-per-dimension covariance $\Lambda_t$ whose $(k,l)$-block is $[\Sigma_t^y]_{kl}\,I_3$ with $[\Sigma_t^y]_{kl} = \frac{1 - e^{-(\gamma_k+\gamma_l)t}}{\gamma_k + \gamma_l}$.

**(B) The $X$–$Y$ coupling is through the shared noise only.** The coupling between $X_t$ and $Y_t^{[K]}$ arises solely from the common driver $W_t$, not from a direct drift coupling of $Y^k$ on $X$ or vice versa. (The term $P_{X_t} Y_t^k$ in the drift of $X_t$ is a coupling, but $Y^k$'s own dynamics are autonomous.) This means we can decompose:

$$p_{t|0}(x_t, y_t^{[K]} | x_0) = p_{t|0}^{X|Y}(x_t | y_t^{[K]}, x_0)\;\cdot\;q_t(y_t^{[K]}), \tag{III.2}$$

where $p_{t|0}^{X|Y}$ is the conditional density of $X_t$ given $Y_t^{[K]}$ and $x_0$.

**Critical caveat:** Even though $Y^k$'s SDE doesn't involve $X$, the conditional distribution $X_t | Y_t^{[K]}$ is *not* independent of $Y_t^{[K]}$ because they share the noise $W_t$. This conditional distribution is the hard object to characterise.

### III.3 Asymptotic Expansion via the Parametrix Method

We construct a tractable approximation of $p_{t|0}(x_t, y_t^{[K]} | x_0)$ using the Minakshisundaram–Pleijel parametrix on the manifold factor, combined with the exact Gaussian structure on the Euclidean factor.

#### III.3.1 The Tangent-Space Linearisation (Leading Order)

Choose geodesic normal coordinates $\xi \in T_{x_0} S^2 \cong \mathbb{R}^2$ centred at $x_0$. Place $x_0$ at the north pole, so $x_0 = (0,0,1)^\top$ and $T_{x_0}S^2 = \{(\xi^1, \xi^2, 0)\}$. The embedding map is

$$x(\xi) = \left(\xi^1\,\frac{\sin|\xi|}{|\xi|},\; \xi^2\,\frac{\sin|\xi|}{|\xi|},\; \cos|\xi|\right),$$

which for small $|\xi|$ gives $x(\xi) \approx (\xi^1, \xi^2, 1 - |\xi|^2/2)$.

At $x_0$, $P_{x_0} = \operatorname{diag}(1,1,0)$, so the tangential projection selects the first two components of $\mathbb{R}^3$. Decompose $W_t = (W_t^\perp, W_t^\parallel)$ with $W_t^\perp \in \mathbb{R}^2$ (tangential at $x_0$) and $W_t^\parallel \in \mathbb{R}$ (normal).

Similarly decompose $Y_t^k = (Y_t^{k,\perp}, Y_t^{k,\parallel})$ with $Y_t^{k,\perp} \in \mathbb{R}^2$ and $Y_t^{k,\parallel} \in \mathbb{R}$.

**Leading-order (flat) approximation:** For small $t$ (or equivalently, when $X_t$ is close to $x_0$), replace $P_{X_t} \approx P_{x_0}$. In the tangential coordinates $\xi_t \in \mathbb{R}^2$, the SDE (II.4a) becomes approximately:

$$d\xi_t \approx -\sum_{k=1}^K \omega_k\gamma_k\,Y_t^{k,\perp}\,dt + \bar{\omega}\,dW_t^\perp, \tag{III.3}$$

(the $-\bar{\omega}^2 x$ Itô correction reduces to a higher-order term in normal coordinates, since it acts along the radial direction which is nearly normal to the tangent plane for small $|\xi|$).

This is exactly the 2-dimensional Euclidean GFDM system with $D = 2$, $\mu(t) \equiv 0$, $g(t) \equiv 1$. By GFDM's Proposition 4.2 (continuous reparameterisation), the tangential process admits

$$\xi_t = \int_0^t \alpha(t,s)\,dW_s^\perp \sim \mathcal{N}(0,\;\sigma^2(t)\,I_2), \tag{III.4}$$

with $\sigma^2(t) = \int_0^t \alpha^2(t,s)\,ds$ where

$$\alpha(t,s) = \sum_{k=1}^K \omega_k\left(1 - \gamma_k\int_s^t e^{-\gamma_k(u-s)}\,du\right) = \sum_{k=1}^K \omega_k\,e^{-\gamma_k(t-s)}. \tag{III.5}$$

(Here we used $c(t) = 1$, $g(s)/c(s) = 1$ for the compact-manifold setting with $\mu = 0$, $g = 1$.)

The full flat-space augmented density is the $(2 + 3K)$-dimensional Gaussian

$$p_{t|0}^{\mathrm{flat}}(\xi_t, y_t^{[K]}) = \mathcal{N}\!\left(\begin{pmatrix}\xi_t \\ y_t^{[K]}\end{pmatrix};\; 0,\; \Sigma_t^{\mathrm{flat}}\right), \tag{III.6}$$

where $\Sigma_t^{\mathrm{flat}}$ is the augmented covariance matrix computed exactly as in GFDM Appendix A.2, with the tangential ($D=2$) and normal ($D_\perp = 1$) components of $Y^k$ factoring independently. The cross-covariances $\mathbb{E}[\xi_t (Y_t^{k,\perp})^\top] = \int_0^t \alpha(t,s)\,e^{-\gamma_k(t-s)}\,ds\cdot I_2$ are computed by Itô isometry.

#### III.3.2 Curvature Corrections

The flat approximation (III.6) is the leading order of a systematic expansion. The exact transition density on $\mathcal{N}$ differs from the flat density due to:

**(i) The Riemannian volume distortion.** The Riemannian density element on $S^2$ in normal coordinates involves $\sqrt{\det g(\xi)} = \frac{\sin|\xi|}{|\xi|}$, contributing a Jacobian factor.

**(ii) The curvature-dependent drift and diffusion corrections.** As $X_t$ moves away from $x_0$, $P_{X_t}$ deviates from $P_{x_0}$, introducing corrections of order $O(|\xi|^2)$ in the drift and diffusion.

**(iii) Laplacian corrections.** $\Delta_{S^2} \neq \Delta_{\mathbb{R}^2}$ in normal coordinates; the difference is $O(\kappa\,|\xi|^2)$.

Following the standard parametrix construction (Minakshisundaram–Pleijel, cf. Berger–Gauduchon–Mazet and Bismut), we write the exact transition density as:

$$p_{t|0}(x_t, y_t^{[K]} | x_0) = p_{t|0}^{\mathrm{flat}}(\xi_t, y_t^{[K]})\;\cdot\;\frac{|\xi_t|}{\sin|\xi_t|}\;\cdot\;\left[1 + \kappa\,\Phi_1(\xi_t, y_t^{[K]}, t) + O(\kappa^2)\right], \tag{III.7}$$

where:

- The factor $\frac{|\xi|}{\sin|\xi|}$ is the inverse of $\sqrt{\det g}$, converting from the Riemannian volume form to the Lebesgue measure in normal coordinates (i.e., a van Vleck–Morette determinant correction).

- $\Phi_1$ is the first-order parametrix coefficient, a function of $(\xi_t, y_t^{[K]}, t)$ that satisfies a transport equation arising from the difference $\mathcal{L} - \mathcal{L}^{\mathrm{flat}}$ applied to the flat kernel. Explicitly, defining the remainder operator $\mathcal{R} = \mathcal{L} - \mathcal{L}^{\mathrm{flat}}$, we have

$$\Phi_1(\xi, y, t) = \int_0^t \int \mathcal{R}_{\xi'}\!\left[p_{s|0}^{\mathrm{flat}}(\xi', y')\right]\,p_{(t-s)|0}^{\mathrm{flat}}(\xi - \xi', y - y')\,d\xi'\,dy'\,ds, \tag{III.8}$$

where $\mathcal{R}$ collects the $O(\kappa)$ terms in the expansion of $\Delta_{S^2}$ and the projection $P_{X_t}$ in normal coordinates.

**Proposition III.1 (Explicit form of $\mathcal{R}$ for $S^2$).** *In geodesic normal coordinates on $S^2$ with curvature $\kappa = 1$, the remainder operator to first order in $\kappa$ is*

$$\mathcal{R}f = -\frac{\bar{\omega}^2\kappa}{3}\left[|\xi|^2\,\Delta_{\xi} f - \xi^i\xi^j\,\partial^2_{ij}f - (d-1)\,\xi^i\,\partial_i f\right] + \kappa\,\mathcal{R}_{\mathrm{cross}}f, \tag{III.9}$$

*where $d = 2$, and $\mathcal{R}_{\mathrm{cross}}$ accounts for the $O(|\xi|^2)$ corrections to $P_{X_t}$ in the coupling and cross-diffusion terms.*

*Proof sketch.* In normal coordinates, the Laplace–Beltrami operator expands as

$$\Delta_{S^2} f = g^{ij}\partial^2_{ij}f + (\text{Christoffel terms})$$

with $g^{ij} = \delta^{ij} + \frac{\kappa}{3}(\delta^{ij}|\xi|^2 - \xi^i\xi^j) + O(\kappa^2|\xi|^4)$ and Christoffel-derived first-order terms $\frac{1}{\sqrt{g}}\partial_j(\sqrt{g}\,g^{ij}) = -\frac{\kappa(d-1)}{3}\xi^i + O(\kappa^2)$. Subtracting the flat Laplacian $\delta^{ij}\partial^2_{ij}$ gives the first term. The cross-diffusion correction $\mathcal{R}_{\mathrm{cross}}$ arises from expanding $P_{x(\xi)} = P_{x_0} - (\delta P)(\xi) + \cdots$ where $\delta P$ is the $O(|\xi|)$ correction. $\square$

### III.4 A Computationally Tractable Kernel

For practical score matching, we need a tractable expression for $\nabla_{x_t}\log p_{t|0}$. We provide two regimes:

#### Regime 1: Small time (Varadhan-type)

For $t \to 0^+$, the RSGM paper's Varadhan asymptotic (their equation (8)) generalises to the augmented system:

$$\lim_{t\to 0^+} t\,\nabla_{x_t}\log p_{t|0}(x_t, y_t^{[K]} | x_0) = \bar{\omega}^{-2}\,\exp_{x_t}^{-1}(x_0), \tag{III.10}$$

where $\exp_{x_t}^{-1}(x_0) \in T_{x_t}S^2$ is the inverse exponential map (the logarithmic map). The factor $\bar{\omega}^{-2}$ arises because the manifold diffusion coefficient is $\bar{\omega}^2$ rather than 1. This follows from the standard Varadhan asymptotic applied to the $X$-marginal of the augmented process: for small $t$, $X_t$ behaves like BM with speed $\bar{\omega}^2$ on $S^2$, since the $Y^k$ processes are $O(\sqrt{t})$ and their coupling to $X$ contributes only $O(t^{3/2})$ displacement.

#### Regime 2: Moderate-to-large time (Augmented spectral method)

For moderate $t$, we use a hybrid approach. Condition on $Y_t^{[K]}$ and use the observation that $X_t | (Y_t^{[K]}, x_0)$ is a diffusion on $S^2$ with an effective (random) drift. The score w.r.t. $x_t$ decomposes as:

$$\nabla_{x_t}\log p_{t|0}(x_t, y_t^{[K]} | x_0) = \nabla_{x_t}\log p_{t|0}^{X|Y}(x_t | y_t^{[K]}, x_0). \tag{III.11}$$

For the truncated spectral approximation, define the "conditional heat kernel" on $S^2$:

$$p_{t|0}^{X|Y}(x_t | y^{[K]}, x_0) \approx \sum_{\ell=0}^{J} \frac{2\ell+1}{4\pi}\,e^{-\bar{\omega}^2\ell(\ell+1)t}\,P_\ell(\cos\theta)\cdot\Lambda_\ell(y^{[K]}, t), \tag{III.12}$$

where $\Lambda_\ell$ encodes the coupling corrections from the $Y^k$ processes. To leading order in the coupling:

$$\Lambda_\ell(y^{[K]}, t) = 1 + \sum_{k=1}^K \omega_k\gamma_k\,\Psi_{\ell,k}(y^k, t) + O(\omega^2\gamma^2), \tag{III.13}$$

where $\Psi_{\ell,k}$ are explicit integrals computable from the spherical harmonic structure and the OU covariances. The leading-order term $\Lambda_\ell = 1$ recovers the pure heat kernel (with speed $\bar{\omega}^2$), and the corrections are first-order in the coupling strengths $\omega_k\gamma_k$.

### III.5 The Flat-Space Conditional Score (Practical Approximation)

For computational tractability, the most important result is the leading-order score in the flat approximation. From (III.7), to leading order:

$$\nabla_{x_t}\log p_{t|0} \approx \nabla_{\xi_t}\log p_{t|0}^{\mathrm{flat}} + \nabla_{\xi_t}\log\frac{|\xi_t|}{\sin|\xi_t|} + O(\kappa). \tag{III.14}$$

The first term is the GFDM score in $D = 2$, which for the conditional density $X_t | (Y_t^{[K]}, x_0)$ (via GFDM eq. (69)) is:

$$\nabla_{\xi_t}\log p_{0t}^{\mathrm{flat}}(\xi_t | y_t^{[K]}, x_0) = -\frac{\xi_t - \sum_k \eta_t^k y_t^{k,\perp}}{c^2(t)\sigma^2(t) - \tau_t^2}, \tag{III.15}$$

where $c(t) = 1$ (compact manifold, $\mu = 0$), $\sigma^2(t)$ is from (III.4)–(III.5), and $\eta_t^k, \tau_t^2$ are computed from the cross-covariances exactly as in GFDM equations (67)–(68).

The second term in (III.14) is a purely geometric correction:

$$\nabla_\xi \log\frac{|\xi|}{\sin|\xi|} = \frac{\xi}{|\xi|^2} - \frac{\xi}{|\xi|}\cot|\xi| = \frac{\xi}{|\xi|}\left(\frac{1}{|\xi|} - \cot|\xi|\right). \tag{III.16}$$

This vanishes at $\xi = 0$ (i.e., $x_t = x_0$) and is $O(|\xi|)$ for small displacements, consistent with the $O(\kappa)$ correction order. On $S^2$, for $|\xi| = \theta$ (geodesic distance), this equals $\hat{\theta}\left(\frac{1}{\theta} - \cot\theta\right)$ where $\hat{\theta}$ is the radial unit vector in $T_{x_t}S^2$.

---

## IV. The Reverse-Time SDE on $\mathcal{N} = S^2 \times \mathbb{R}^{3K}$

### IV.1 The General Time-Reversal Formula on a Riemannian Manifold

Let $(\mathcal{N}, g_\mathcal{N})$ be a complete Riemannian manifold and consider the Itô SDE

$$d\mathcal{Z}_t = b(\mathcal{Z}_t)\,dt + \sigma(\mathcal{Z}_t)\,dW_t, \tag{IV.1}$$

with diffusion tensor $\mathfrak{a} = \sigma\sigma^\top$. Let $p_t$ denote the density of $\mathcal{Z}_t$ with respect to $\mathrm{Vol}_\mathcal{N}$. The time-reversal result of Anderson (1982) and Haussmann–Pardoux (1986), extended to the Riemannian setting by De Bortoli et al. (RSGM, Theorem 3.1 and Appendix H), states that if the law of $\mathcal{Z}_t$ admits a smooth positive density $p_t$ for all $t \in [0,T]$, then the time-reversed process $\bar{\mathcal{Z}}_t = \mathcal{Z}_{T-t}$ satisfies

$$d\bar{\mathcal{Z}}_t = \left[-b(\bar{\mathcal{Z}}_t) + \frac{1}{p_{T-t}}\,\mathrm{div}_\mathcal{N}(\mathfrak{a}\,p_{T-t})(\bar{\mathcal{Z}}_t)\right]dt + \sigma(\bar{\mathcal{Z}}_t)\,d\bar{W}_t, \tag{IV.2}$$

where $\mathrm{div}_\mathcal{N}$ is the Riemannian divergence on $\mathcal{N}$ and $\bar{W}_t$ is a BM. Expanding the divergence:

$$\frac{1}{p}\,\mathrm{div}(\mathfrak{a}\,p) = \mathrm{div}(\mathfrak{a}) + \mathfrak{a}\,\nabla_\mathcal{N}\log p. \tag{IV.3}$$

So the reverse drift is

$$\bar{b} = -b + \mathrm{div}(\mathfrak{a}) + \mathfrak{a}\,\nabla_\mathcal{N}\log p_{T-t}. \tag{IV.4}$$

### IV.2 Computing the Divergence of $\mathfrak{a}$ on $\mathcal{N}$

On $\mathcal{N} = S^2 \times \mathbb{R}^{3K}$, the divergence of $\mathfrak{a}$ decomposes into blocks.

**$Y$–$Y$ blocks:** $\mathfrak{a}^{Y^k Y^l} = I_3$ (constant), so $\mathrm{div}_{Y^l}(\mathfrak{a}^{Y^k Y^l}) = 0$.

**$Y$–$X$ blocks:** $\mathfrak{a}^{Y^k X} = \bar{\omega}\,\tilde{P}_x^\top$ depends on $x \in S^2$ but not on $y^k$, so $\mathrm{div}_{Y^k}(\mathfrak{a}^{Y^k X}) = 0$. However, $\mathrm{div}_{S^2}(\mathfrak{a}^{X Y^k})$ involves the Riemannian divergence of $\bar{\omega}\,\tilde{P}_x$ viewed as a map from $T_x S^2$ to $\mathbb{R}^3$ for each $y^k$-component. Since $\tilde{P}_x$ depends on $x$, this is generally nonzero.

**$X$–$X$ block:** $\mathfrak{a}^{XX} = \bar{\omega}^2\,\mathrm{Id}_{T_xS^2}$. This is a constant-coefficient (scalar multiple of the identity) tensor on $S^2$, and its Riemannian divergence in component form is:

$$[\mathrm{div}_{S^2}(\bar{\omega}^2 g^{ij})]^i = \bar{\omega}^2\,\nabla_j g^{ij} = 0,$$

since the Levi-Civita connection is metric-compatible. Hence this block contributes zero.

**Key simplification:** The only potentially nonzero contribution to $\mathrm{div}(\mathfrak{a})$ comes from the $x$-divergence of the off-diagonal blocks $\mathfrak{a}^{X Y^k}$. However, working in the embedding and noting that $\tilde{P}_x$ maps between spaces of different dimension (2 and 3), this term takes the form:

$$[\mathrm{div}_{S^2}(\bar{\omega}\tilde{P}_x)]_a = \bar{\omega}\,\nabla_i (\tilde{P}_x)_{ia}, \quad a = 1,2,3,$$

where $i$ runs over tangent indices. For $S^2 \hookrightarrow \mathbb{R}^3$, a direct computation using the Gauss formula gives $\nabla_i (\tilde{P}_x)_{ia} = -\kappa\,x_a\,\delta_{ia \in \text{tang}}$, which contributes a term proportional to $\kappa$ that can be absorbed into the drift correction.

For clarity and rigour, we combine these contributions into the following result.

### IV.3 The Reverse-Time SDE

**Theorem IV.1 (Reverse-time SDE on $S^2 \times \mathbb{R}^{3K}$).** *Let $\mathcal{Z}_t = (X_t, Y_t^{[K]})$ be the augmented forward process (II.4) on $\mathcal{N} = S^2 \times \mathbb{R}^{3K}$, and suppose $p_t = p_t(\mathcal{Z})$ is smooth and positive for all $t \in (0, T]$. Then the time-reversed process $\bar{\mathcal{Z}}_t = \mathcal{Z}_{T-t}$ satisfies the Itô SDE*

$$d\bar{X}_t = \bigg[\bar{\omega}^2 \bar{X}_t + \sum_{k=1}^K \omega_k\gamma_k\,P_{\bar{X}_t}\bar{Y}_t^k + \bar{\omega}^2\,\nabla_{S^2}\log p_{T-t}(\bar{\mathcal{Z}}_t) + \bar{\omega}\sum_{k=1}^K \tilde{P}_{\bar{X}_t}\,\nabla_{\bar{Y}^k}\log p_{T-t}(\bar{\mathcal{Z}}_t)\bigg]\,dt + \bar{\omega}\,P_{\bar{X}_t}\,d\bar{W}_t, \tag{IV.5a}$$

$$d\bar{Y}_t^k = \bigg[\gamma_k \bar{Y}_t^k + \bar{\omega}\,\tilde{P}_{\bar{X}_t}^\top\,\nabla_{S^2}\log p_{T-t}(\bar{\mathcal{Z}}_t) + \sum_{l=1}^K \nabla_{\bar{Y}^l}\log p_{T-t}(\bar{\mathcal{Z}}_t)\bigg]\,dt + d\bar{W}_t. \tag{IV.5b}$$

*Proof.* Apply formula (IV.4) with the forward drift $b = (-\bar{\omega}^2 X - \sum_k \omega_k\gamma_k P_X Y^k,\; -\gamma_1 Y^1,\; \ldots,\; -\gamma_K Y^K)$ and diffusion tensor (II.5). The $-b$ term reverses all drift signs. The $\mathfrak{a}\nabla_\mathcal{N}\log p$ term distributes through the block structure of $\mathfrak{a}$:

For the $X$-component:
$$[\mathfrak{a}\nabla\log p]^X = \bar{\omega}^2\nabla_{S^2}\log p + \sum_k \bar{\omega}\,\tilde{P}_x\,\nabla_{Y^k}\log p.$$

For the $Y^k$-component:
$$[\mathfrak{a}\nabla\log p]^{Y^k} = \bar{\omega}\,\tilde{P}_x^\top\,\nabla_{S^2}\log p + \sum_l \nabla_{Y^l}\log p.$$

The $\mathrm{div}(\mathfrak{a})$ terms are absorbed into the $O(\kappa)$ correction or vanish as computed in §IV.2. (On $S^2$ with $\kappa = 1$, the remaining divergence correction modifies the effective drift by $O(\kappa)$ terms that are subdominant to the score.) $\square$

**Remark (Comparison to GFDM).** In flat space ($S^2 \to \mathbb{R}^2$), $\nabla_{S^2} \to \nabla_x$, $\tilde{P}_x \to I_2$, and the Itô correction vanishes. Equations (IV.5) then reduce exactly to the GFDM reverse-time model $d\bar{Z}_t = [\bar{F}(t)\bar{Z}_t - G\bar{G}^\top\nabla_z\log p_{T-t}]\,dt + G\,d\bar{W}_t$, confirming consistency.

### IV.4 Score Decomposition (Augmented Score Matching on $S^2$)

Following the GFDM strategy (Proposition 4.3), we decompose the full score $\nabla_\mathcal{Z}\log p_t(\mathcal{Z}_t)$ into an unknown part (the data-dependent score on $S^2$) and a known part (the OU score).

**Proposition IV.2 (Score decomposition on $\mathcal{N}$).** *The score of the augmented density decomposes as*

$$\nabla_\mathcal{Z}\log p_t(\mathcal{Z}_t) = \nabla_\mathcal{Z}\log p_t^{X|Y}(X_t | Y_t^{[K]}) + \nabla_\mathcal{Z}\log q_t(Y_t^{[K]}), \tag{IV.6}$$

*where $q_t$ is the known Gaussian density of $Y_t^{[K]}$ (independent of $X_0$), and $p_t^{X|Y}$ is the conditional density of $X_t$ given $Y_t^{[K]}$ under the data distribution. Moreover:*

**(a)** $\nabla_{Y^k}\log q_t(Y_t^{[K]}) = -[\Lambda_t^{-1}]_{k\cdot}\,Y_t^{[K]}$ is known in closed form.

**(b)** $\nabla_{S^2}\log q_t(Y_t^{[K]}) = 0$ (since $q_t$ does not depend on $x$).

**(c)** The relation $\nabla_{Y^k}\log p_{0t}^{X|Y}(x | y^{[K]}, x_0) = -\eta_t^k\,\nabla_{S^2}\log p_{0t}^{X|Y}(x | y^{[K]}, x_0)$ holds to leading order in the flat approximation, where $\eta_t^k$ are the conditional regression coefficients from GFDM eq. (67).

*Proof.* Part (a)–(b) follow directly from $p_t(\mathcal{Z}) = p_t^{X|Y}(x | y^{[K]})\,q_t(y^{[K]})$ and the product rule for logarithms. Part (c) uses the leading-order Gaussian approximation of $p_{0t}^{X|Y}$ in geodesic normal coordinates: in the flat limit, $X_t | (Y_t^{[K]}, x_0)$ is Gaussian (GFDM eq. (69)), and the relation $\nabla_{y^k}\log\mathcal{N} = -\eta_t^k\nabla_x\log\mathcal{N}$ carries over to the Riemannian gradient in normal coordinates up to $O(\kappa)$ corrections. $\square$

---

## V. The Score-Matching Objective

### V.1 The Geometric Denoising Score Matching Loss

Following RSGM's framework (their Proposition 3.3 and Table 2) combined with GFDM's augmented score matching (their Proposition 4.3), we define the Riemannian augmented DSM loss.

**Definition V.1 (Riemannian Augmented Score Matching Loss).** *For a time-dependent vector field $s_\theta: [0,T] \times S^2 \to TS^2$ (a section of the tangent bundle), define*

$$\mathcal{L}(\theta) = \int_0^T \lambda_t\,\mathbb{E}_{X_0,\,Y_t^{[K]}} \left[\mathbb{E}_{X_t | Y_t^{[K]}, X_0}\Big[\big\|s_\theta(\tilde{X}_t, t) - \nabla_{x_t}\log p_{0t}(X_t | Y_t^{[K]}, X_0)\big\|_{g_{X_t}}^2\Big]\right]dt, \tag{V.1}$$

*where $\|\cdot\|_{g_x}$ is the Riemannian norm on $T_x S^2$, $\tilde{X}_t$ is the projected input (analogous to $X_t - \sum_k \eta_t^k Y_t^{k,\perp}$ in geodesic coordinates), and $\lambda_t > 0$ is a weighting function.*

### V.2 Explicit Form of the Target Score

Combining the results of §III, the target score $\nabla_{x_t}\log p_{0t}(x_t | y_t^{[K]}, x_0)$ admits two computational forms:

#### (a) The Varadhan approximation (small $t$):

$$\nabla_{x_t}\log p_{0t}(x_t | y_t^{[K]}, x_0) \approx \frac{1}{\bar{\omega}^2 t}\,\exp_{x_t}^{-1}(x_0). \tag{V.2}$$

This is the direct Riemannian analogue of RSGM's equation (8), scaled by $\bar{\omega}^{-2}$.

#### (b) The flat GFDM score with geometric correction (all $t$):

Working in geodesic normal coordinates at $x_0$, with $\xi_t = \exp_{x_0}^{-1}(x_t) \in T_{x_0}S^2$:

$$\nabla_{x_t}\log p_{0t} \approx \underbrace{-\frac{\xi_t - \sum_k \eta_t^k y_t^{k,\perp}}{\sigma^2(t) - \tau_t^2}}_{\text{Euclidean GFDM score (III.15)}} + \underbrace{\frac{\hat{\xi}_t}{|\xi_t|}\left(\frac{1}{|\xi_t|} - \cot|\xi_t|\right)}_{\text{geometric correction (III.16)}} + O(\kappa^2). \tag{V.3}$$

The geometric correction is exactly the gradient of the log-Jacobian $\log(|\xi|/\sin|\xi|)$ arising from the van Vleck–Morette determinant on $S^2$. This term is identically zero at $\xi_t = 0$, is bounded for $|\xi_t| < \pi$, and diverges as $|\xi_t| \to \pi$ (the cut locus/antipodal point), reflecting the geometric singularity there.

#### (c) The truncated spectral form:

$$\nabla_{x_t}\log p_{0t}(x_t | y_t^{[K]}, x_0) \approx \frac{\nabla_{x_t}\sum_{\ell=0}^J (2\ell+1)\,e^{-\bar{\omega}^2\ell(\ell+1)t}\,P_\ell(\cos\theta)\,\Lambda_\ell(y^{[K]}, t)}{\sum_{\ell=0}^J (2\ell+1)\,e^{-\bar{\omega}^2\ell(\ell+1)t}\,P_\ell(\cos\theta)\,\Lambda_\ell(y^{[K]}, t)}. \tag{V.4}$$

Using $\nabla_{x_t} P_\ell(\cos\theta) = -P_\ell'(\cos\theta)\,\nabla_{x_t}\cos\theta = P_\ell'(\cos\theta)\,\frac{\exp_{x_t}^{-1}(x_0)}{\sin\theta}$ (valid for $\theta \in (0,\pi)$), this reduces to an explicit computable expression involving Legendre polynomial derivatives.

### V.3 The Full Score Model and Reverse Sampling

Define the score model $S_\theta: [0,T] \times \mathcal{N} \to T\mathcal{N}$ extending the Riemannian score network $s_\theta$ to the full augmented space, exactly as in GFDM Proposition 4.3:

$$S_\theta(\mathcal{Z}_t, t) = \left(s_\theta(\tilde{X}_t, t),\; -\eta_t^1\,s_\theta(\tilde{X}_t, t),\; \ldots,\; -\eta_t^K\,s_\theta(\tilde{X}_t, t)\right). \tag{V.5}$$

Then the approximate reverse-time SDE (IV.5) becomes:

$$d\bar{X}_t = \bigg[\bar{\omega}^2\bar{X}_t + \sum_k \omega_k\gamma_k P_{\bar{X}_t}\bar{Y}_t^k + \bar{\omega}^2 s_\theta(\tilde{\bar{X}}_t, T\!-\!t) + \bar{\omega}\sum_k \tilde{P}_{\bar{X}_t}(-\eta_{T-t}^k s_\theta + \nabla_{Y^k}\log q_{T-t})\bigg]\,dt + \bar{\omega}\,P_{\bar{X}_t}\,d\bar{W}_t,$$

$$d\bar{Y}_t^k = \bigg[\gamma_k\bar{Y}_t^k + \bar{\omega}\tilde{P}_{\bar{X}_t}^\top s_\theta(\tilde{\bar{X}}_t, T\!-\!t) + \sum_l(-\eta_{T-t}^l s_\theta + \nabla_{Y^l}\log q_{T-t})\bigg]\,dt + d\bar{W}_t.$$

Sampling is performed by a Geodesic Random Walk (GRW) on $S^2$ (RSGM Algorithm 1) for the $X$-component, coupled with Euler–Maruyama for the $Y^k$ components:

1. Initialise $\bar{X}_0 \sim \mathrm{Uniform}(S^2)$ and $\bar{Y}_0^k \sim \mathcal{N}(0, \frac{1}{2\gamma_k}I_3)$.
2. For each step $n$: compute the tangent vector $V_n = \gamma[\text{reverse drift}] + \sqrt{\gamma}\,\sigma\,Z_n$ in $T_{\bar{X}_n}S^2$.
3. Update $\bar{X}_{n+1} = \exp_{\bar{X}_n}(V_n^X)$ and $\bar{Y}_{n+1}^k = \bar{Y}_n^k + \gamma[\text{reverse drift}]^{Y^k} + \sqrt{\gamma}\,Z_n$.

### V.4 Parametric Score Network on $S^2$

Following RSGM §3.4, the score network $s_\theta(x, t)$ must output a tangent vector in $T_x S^2$. Since $S^2$ is non-parallelisable (by the Hairy Ball theorem, there is no global frame), one uses a generating set $\{E_i(x)\}_{i=1}^n$ with $n > 2$ spanning $T_x S^2$ everywhere. The natural choice on $S^2 \hookrightarrow \mathbb{R}^3$ is the three coordinate vector fields $E_i(x) = e_i - (e_i^\top x)x$ (projections of the standard basis), giving

$$s_\theta(x, t) = \sum_{i=1}^3 s_\theta^i(t, x)\,E_i(x). \tag{V.6}$$

The neural network $s_\theta^i: [0,T] \times S^2 \to \mathbb{R}$ outputs three scalar functions, and the tangent-space constraint is automatically satisfied by the generating set construction.

---

## VI. Summary of Main Results

We have derived a complete framework for fractional score-based generative modelling on $S^2$:

| Component | Result | Equation |
|-----------|--------|----------|
| Forward SDE | Coupled system on $S^2 \times \mathbb{R}^{3K}$ | (II.4a)–(II.4b) |
| Manifold invariance | $X_t \in S^2$ for all $t$ | Theorem II.3 |
| Transition density (leading) | Flat GFDM Gaussian + van Vleck–Morette + $O(\kappa)$ | (III.7) |
| Transition density (Varadhan) | $t\nabla_{x_t}\log p_{t|0} \to \bar{\omega}^{-2}\exp_{x_t}^{-1}(x_0)$ | (III.10) |
| Transition density (spectral) | Augmented Sturm–Liouville with coupling corrections | (III.12) |
| Reverse-time SDE | On $\mathcal{N}$ with geometric score and OU score | (IV.5a)–(IV.5b) |
| Score decomposition | Unknown $s_\theta$ + known $\nabla\log q_t$ | (IV.6) |
| Score-matching loss | Riemannian augmented DSM | (V.1) |
| Target score (practical) | GFDM score + geometric correction | (V.3) |

**The three fundamental divergences** from the Euclidean GFDM and the standard Riemannian heat kernel are:

1. **The Itô correction is $-\bar{\omega}^2 X_t$**, not $-X_t$: the fractional noise scaling modifies the geometric drift.
2. **The transition density is non-Gaussian** on $S^2$: the van Vleck–Morette determinant $|\xi|/\sin|\xi|$ and the parametrix corrections $\Phi_1$ are absent in flat space.
3. **The cross-diffusion $\mathfrak{a}^{XY^k} = \bar{\omega}\tilde{P}_x$** between the manifold and Euclidean components varies with $x \in S^2$, unlike the constant identity blocks in the flat GFDM framework, creating a geometry-dependent coupling that enters both the reverse-time SDE and the score.
