# Literature review: interpretable decompositions of the policy gradient (web search, 2026-12-12)

Verification: **[A]** = abstract/paper page fetched; **[S]** = search snippet only; **[M]** = cited from memory, not re-checked today.

## 1. Decomposing gradients, weight updates, fine-tuning diffs

- **Gradient Atoms** (J. Rosser, 2026, https://arxiv.org/abs/2603.14665) [A]. Closest prior work to ours: per-document gradients of a rank-8 LoRA (Gemma-3 4B, 2.2M params, 5,000 docs) projected on the top-50 EK-FAC eigenvectors per module (6,800 dims), whitened by sqrt eigenvalue, unit-normed, then sparse dictionary learning (sklearn `MiniBatchDictionaryLearning`, K=500). Atoms are steered in weight space. Only 43/500 atoms have coherence > 0.1, 5 were steered (4 worked), evaluation is regex only, and **no PCA or random-rotation baseline is reported**. Take: the recipe (whiten in an eigenbasis, then sparse-code) and the missing baseline we already have.
- **NPEFF** (Matena & Raffel, 2023, https://arxiv.org/abs/2310.04649) [A]. Non-negative factorization of per-example Fisher matrices into rank-1 PSD components; components give parameter perturbations that disrupt one "strategy"; authors report it beats gradient clustering and SAEs. Take: non-negative, per-example loadings rather than an orthogonal basis.
- **L3D** (Chrisman, Bushnaq, Sharkey, 2025, https://arxiv.org/abs/2504.00194) [S]. Learns low-rank parameter directions such that a top-k subset reconstructs each sample's loss gradient; recovers ground truth in toy models only. Take: sparsity over *examples* (few directions per example) is the objective, which eigenvectors do not optimise.
- **APD / SPD / VPD** (Braun et al. 2025, https://arxiv.org/abs/2501.14926; Bushnaq, Braun, Sharkey 2025, https://arxiv.org/abs/2506.20790; Bushnaq et al. 2026, https://arxiv.org/abs/2610.20748) [S]. Parameter components that are faithful, minimal and simple; largest model so far 67M params. Take: not yet usable at 8B, but a LoRA delta is a small target.
- **Model diffing of fine-tunes**: "Narrow Finetuning Leaves Clearly Readable Traces in Activation Differences" (Minder et al., 2025, https://arxiv.org/abs/2510.13900; author list [M]) and Delta-Crosscoder (2026, https://arxiv.org/abs/2603.04426; authors not verified) [S]. Activation differences base vs fine-tune on unrelated text are readable and steerable; non-SAE diffing matches crosscoders. Take: an activation-space route that bypasses gradients.
- **Hidden Breakthroughs / POLCA** (2025, https://arxiv.org/abs/2506.15872; authors not verified) [S]. Decomposes per-example loss change along a basis and clusters examples; only 9M-40M models.

Not found: any head-to-head of eigenbasis vs sparse basis vs random rotation on gradients. Hessian-eigenvector steering in LLMs: only an anecdotal negative comment (LessWrong, unverified).

## 2. Rotations

- **Yamagiwa, Oyama, Shimodaira**, "Discovering Universal Geometry in Embeddings with ICA" (2023, https://arxiv.org/abs/2305.13175) [A]. ICA axes beat PCA and varimax on word intrusion (DistRatio 1.57 vs 1.13 vs 1.26 per a secondary summary [S]). ICA uses the non-Gaussianity left after whitening; PCA cannot.
- **Rohe & Zeng**, "Vintage Factor Analysis with Varimax Performs Statistical Inference" (2023; cited via https://arxiv.org/abs/2403.05461) [S]. Varimax identifies latent factors only if they are heavy-tailed (leptokurtic). Take: **test the kurtosis of rollout loadings first**; if near-Gaussian, no rotation can beat random.
- **CLIP varimax** ("Quantifying Structure in CLIP Embeddings", 2025, https://arxiv.org/abs/2506.13831; authors not verified) [S]. Varimax isolates concepts better than SVD.
- **Cunningham et al.**, "Sparse Autoencoders Find Highly Interpretable Features" (2023, https://arxiv.org/abs/2309.08600) [M]. Overcomplete sparse dictionaries beat PCA, ICA and random directions on autointerp; ICA only modestly above PCA.
- **Tuned Lens** (Belrose et al., 2023, https://arxiv.org/abs/2303.08112) [S]. Most singular vectors were no more interpretable than random; same conclusion as ours.

## 3. Monosemanticity metrics and failure modes

- **Paulo, Mallen, Juang, Belrose**, "Automatically Interpreting Millions of Features" (ICML 2025, https://arxiv.org/abs/2410.13928) [S]. Detection, fuzzing, intervention scoring; fuzzing and intervention scores correlate slightly negatively, so activation-side and output-side interpretability differ.
- **Gur-Arieh et al.**, "Enhancing Automated Interpretability with Output-Centric Feature Descriptions" (ACL 2025, https://arxiv.org/abs/2501.08319) [S]. Steering-based evaluation; LLM judge bias is the stated limit.
- **Arad, Mueller, Belinkov**, "SAEs Are Good for Steering - If You Select the Right Features" (EMNLP 2025, https://arxiv.org/abs/2505.20063) [S]. Input and output scores rarely co-occur; filtering by output score gives 2-3x better steering.
- **Riegler & Torpmann-Hagen**, "Steering grids for SAE features" (2026, https://arxiv.org/abs/2605.03160) [A, abstract only]. Labels change with coefficient (mode switch / monotone / breakdown); compare against magnitude-matched random directions.
- **Failure modes**: Heap et al. (2025, https://arxiv.org/abs/2501.17727; authors [M]): autointerp scores do not separate trained from random transformers. Korznikov et al., "Sanity Checks for SAEs" (2026, https://arxiv.org/abs/2602.14111) [A]: frozen-random baselines score 0.87 vs 0.90. "Descriptive Collision" (2026, https://arxiv.org/abs/2605.12874; authors not verified) [S]: one explanation fits many features, so a score needs a discrimination/intruder component. AxBench (Wu et al., 2025, https://arxiv.org/abs/2501.17148) [S]: prompting beats all steering methods.

## 4. Sketching per-example gradients

- **TRAK** (Park et al., 2023, https://arxiv.org/abs/2303.14186) [S]: dense JL, k=4096 default; accuracy peaks at finite k.
- **LoGra** (Choe et al., 2024, https://arxiv.org/abs/2405.13954) [S]: Kronecker projection of activations and backprop signal, never forms the gradient; PCA init beats random in a later comparison (https://arxiv.org/abs/2609.37842) [S].
- **TrackStar** (Chang et al., 2024, https://arxiv.org/abs/2410.17413) [S]: two-sided Gaussian, d=2^16 on an 8B model; higher d keeps helping.
- **GraSS / FactGraSS** (Hu, Melkonian, Tang, Zhao, Ma, NeurIPS 2025, https://arxiv.org/abs/2505.18976) [A]: SJLT matches Gaussian/FJLT accuracy and is much faster; per-layer k 256-4096; larger k monotonically better.
- **Ghost dot-product** (Wang et al., "Data Shapley in One Training Run", ICLR 2025, https://arxiv.org/abs/2406.11011) [S]: exact pairwise gradient inner products from activations and backprop signals, no gradients stored.
- EK-FAC (Grosse et al., 2023, https://arxiv.org/abs/2308.03296), DataInf, Arnoldi: [M], not re-checked; they concern the inverse Hessian, not the Gram matrix.

Not found: an empirical study of sketch dimension vs top-eigenvector fidelity. Theory [M] (Woodruff 2014, https://arxiv.org/abs/1411.4357): inner-product error ~ 1/sqrt(k) relative to norms; a rank-r subspace needs k = O(r/eps^2). So k = 4-8k is adequate for the top ~50 eigenvectors if the spectrum has gaps; check by doubling k.

## Recommendations

1. Replace the eigenbasis by sparse coding of whitened, unit-normed per-rollout loadings in the kept eigenspace (Gradient Atoms recipe; also FastICA and NMF/NPEFF-style), and keep our random-rotation baseline, which the prior work lacks.
2. Before that, measure excess kurtosis of the loadings; near-Gaussian loadings predict that no rotation helps and per-token gradients (sparser, rank-1 per layer) are the better unit.
3. Score directions on outputs with a discrimination test (judge must pick which direction produced a reply set, vs. intruders) at several strengths, with norm-matched random directions; a description score alone is known not to separate real from random.
4. For the kernel, with LoRA-FA the per-token gradient per module is `delta (x) (A a)` with an r-dimensional side: compute the token Gram matrix exactly via ghost dot products, or SJLT only the `delta` side (our inference, not from a paper).
5. Add an activation-difference diffing arm (checkpoint vs base on unrelated prompts) as a cheap comparison for early detection.
