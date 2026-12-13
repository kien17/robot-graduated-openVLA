# IEEE Paper Outline & Step-by-Step Kilo Code Prompts (BTL Deep Learning)

- **Branch:** `btl-dl/lcvn-paper`
- **Target Format:** IEEE Two-Column Journal/Transactions (`\documentclass[journal,10pt]{IEEEtran}`, **8–10 pages English**)
- **Authors:** Nguyen Tran Trung Kien (`2411759`), Truong Luc Gia Bao (`2310270`) — HCMUT, VNU-HCM
- **Scope (BTL DL):** Phases A–J verified results ONLY.
- **Separation Strategy for Future Q1 Submission:** Once BTL DL is submitted, **Phase K** (`ResidualFlowRefiner` flow-matching, `world_head`/`length_head`, `inject_vision_lora`, full component ablations, qualitative 2D trajectory overlays, and real/sim humanoid transfer) will form the genuinely expanded Q1 manuscript so there is zero self-plagiarism / duplicate submission issue.

---

## Workflow: Kilo Code Writes $\to$ Antigravity Reviews & Compiles Each Section
1. Paste **Prompt 1** into Kilo Code $\to$ tell Antigravity *"check Section 1 & 2"* $\to$ Antigravity verifies English prose, LaTeX, citations, and compiles `paper.pdf`.
2. Repeat for **Prompt 2** (Section III), **Prompt 3** (Section IV), **Prompt 4** (Section V), and **Prompt 5** (Section VI, VII & Abstract polish).

---

## Prompt 1 — Sections I & II (`sec1_introduction.tex`, `sec2_related_work.tex`)
```text
Task: Expand `reports/BTL_DL/lcvn_paper/sections/sec1_introduction.tex` and `reports/BTL_DL/lcvn_paper/sections/sec2_related_work.tex` to IEEE Transactions / RA-L academic English quality (~2.0 pages combined in two-column IEEEtran).

Rules (from https://github.com/ndpvt-web/latex-document-skill.git):
- Write crisp, formal, publication-grade academic English prose (avoid walls of bullets; only use a compact numbered list for the 3-4 contributions in Section I).
- Use ONLY existing citations in `reports/BTL_DL/lcvn_paper/references.bib` (or add verified real papers to `references.bib` if needed).
- Escape `<`, `>`, `_`, `%`, `&` properly (`$<$`, `$>$` in math mode). Do NOT modify `paper.tex`.

Content Requirements:
- Section I (Introduction):
  1. Motivation for language-conditioned open-loop visual navigation (LCVN) vs. closed-loop VLN-CE / NaVILA.
  2. Concrete diagnosis of 4 failure modes of autoregressive VLM baselines (`LCVN-Uni`): step-index drift from sparse waypoint decoding, yaw wrap discontinuities, blindness to asymmetric FRF over-length penalty, and 3.6x cross-embodiment stride disparity across 5 robot sources.
  3. High-level overview of our metric-aligned framework (`Qwen2.5-VL` + in-place LoRA + 32-query OFT `Head B` + differentiable metric-aware losses + Mirror TTA / Pooled MBR + `cross_scale` + OOF gate).
  4. Concise numbered list of 3-4 contributions with exact headline metrics (60.32 Score on unseen `tartan_drive`, SR 24.0% -> 43.0%, HTF 0.9733, 5/5 `cross_scale` wins, honest OOF rejection of Phase I2).
- Section II (Related Work):
  - II-A: Vision-Language Navigation & VLA Models (VLN-CE, OpenVLA, NaVILA, LCVN-Uni).
  - II-B: Cross-Embodiment Visual Navigation (GNM, ViNT, NoMaD) and how our `cross_scale` differs.
  - II-C: Parallel Action Decoding, Metric-Aligned Losses & Structured Ensembling (OpenVLA-OFT, LoRA, MBR decoding, TTA, Flow Matching).
```

---

## Prompt 2 — Section III (`sec3_methodology.tex`)
```text
Task: Expand `reports/BTL_DL/lcvn_paper/sections/sec3_methodology.tex` to full IEEE Transactions technical depth (~2.5-3.0 pages in two-column IEEEtran).

Rules (from https://github.com/ndpvt-web/latex-document-skill.git):
- Read actual source files via `git show experiment-ROBOWORLD-Kien:worldnav/models/regression_head.py`, `worldnav/models/lora_utils.py`, `worldnav/train/head_b_loss.py`, `worldnav/eval/postprocess.py`, `worldnav/eval/mbr.py` so every layer, dimension, and equation is 100% faithful to code.
- Include ONE crisp full-width TikZ figure (`\begin{figure*}[t] ... \end{figure*}`) using colors `ieeeblue`, `ieeecyan`, `ieeeteal`, `ieeegray` defined in `paper.tex`, illustrating both the Training path (`Qwen2.5-VL` + In-place LoRA + 32 Query Tokens + `TrajectoryRegressionHead` + Differentiable Metric-Aware Losses) and Inference/Ensembling path (6 models + Mirror TTA + Pooled MBR + `cross_scale` + OOF Gate).
- Ensure all math fits cleanly inside a single IEEE column (use `align` / multi-line equations where needed; zero overfull hbox!).

Content Requirements:
- III-A: Problem Formulation & Mathematical Analysis of the WorldNav Composite Score (FRF length asymmetry table for k in {0.8, 0.9, 1.0, 1.1, 1.2}, HTF arc-length heading sensitivity, step-indexed ATE/RPE).
- III-B: Backbone, In-Place LoRA (`inject_head_b_lora`, r=16, alpha=32, regex excluding `visual` `gate_proj`), 32 Learnable Action Query Tokens, optional `TemporalEncoder`, and 2-block `MLPResNet` outputting `(B, Q, 4)` normalized poses + stop logits.
- III-C: Differentiable Metric-Aware Losses: exact equations for Pose SmoothL1 + Stop BCE, `metric_aware_loss` (step SmoothL1, asymmetric length loss with `over_multiplier=2.5`, cosine heading loss `1 - cos(d_yaw)`), and `action_frame_loss` (local rotation `R(-psi_{t-1})` + endpoint anchoring).
- III-D: Inference Post-Processing, Mirror TTA, Six-Model Pooled MBR Decoding (`merged24k`, `e2e`, `v2_392`, `v2_392_mirror`, `qwen7b`, `qwen7b_mirror` with enforced mirror-pair weight symmetry), Per-Source `cross_scale` Adaptation, and the OOF Acceptance Gate (`oof_delta > 0`).
```

---

## Prompt 3 — Section IV (`sec4_experimental_setup.tex`)
```text
Task: Expand `reports/BTL_DL/lcvn_paper/sections/sec4_experimental_setup.tex` (~1.2-1.5 pages in two-column IEEEtran).

Rules:
- Ground every number in `fly1113/LCVN`, `worldnav/data/geometry.py`, `artifacts/phase_h/TRAINING_STATE.md`, and `worldnav/train/train_head_b.py` (read via `git show experiment-ROBOWORLD-Kien:...` if not on current branch).
- Use `booktabs` tables (`table` for single-column, `table*` for full-width). Zero overfull hbox.

Content Requirements:
- IV-A: Dataset & Multi-Embodiment Statistics — compact table of the 5 robot sources (`tartan_drive` 0.523, `scand` 0.355, `recon` 0.257, `sacson` 0.248, `stanford` 0.147 m/step, 3.6x range, plus `dxy`/`dyaw` bounds from `DATASET_RANGES`) and train/val_seen/val_unseen/test splits.
- IV-B: Stream-Extract Data Pipeline & Training Protocol — 85.3GB tar streaming, Colab Pro A100-40GB / L4 setup, `bfloat16`, AdamW `lr=1e-4`, `warmup_ratio=0.03`, effective batch 16 (`4x4`), 3,403 steps, deterministic mid-epoch resumption (`--init-checkpoint head_b_step2000.pt`, `--skip-samples 32000`, `seed 42`).
- IV-C: Iterative Development Phases (A-J) & Regression Testing — concise table summarizing Phases A through J and verification (`worldnav/tests/`, `validate_phase_h_zips.py`).
```

---

## Prompt 4 — Section V (`sec5_results.tex`)
```text
Task: Expand `reports/BTL_DL/lcvn_paper/sections/sec5_results.tex` (~2.5-3.0 pages in two-column IEEEtran) using 100% VERIFIED numbers ONLY (zero fabricated data).

Rules:
- Read verified numbers from `reports/DACN/cuối kỳ/latex/chapters/ch5_thuc_nghiem.tex` (Tables `tab:v1_benchmark_phases`, `tab:v1_cross_vs_tta`, `tab:v1_hyperparams`, `tab:oof_gate` — all verified against `phase_g_metrics.json`, `phase_h_metrics_table.tsv`, `phase_i_metrics_eval.json`, `phase_i2_metrics_table.tsv`).
- For PGFPlots `nodes near coords`, NEVER use `%.3f` (percent comments out LaTeX!); ALWAYS use `nodes near coords, nodes near coords style={font=\tiny, /pgf/number format/fixed, /pgf/number format/precision=3}`.

Content Requirements:
- V-A: Main Benchmark Progression (Full-width `table*` with all 4 rows per source: Phase G Base, Phase G Tuned, Phase H `cross_scale`, Phase I Eval across all 5 sources) + deep analytical prose explaining: `tartan_drive` SR 24%->43% while ATE plateaus at ~1.84 (open-loop drift ceiling); `scand` +5.78 Score despite +27.9% ATE (metric decomposition); honest observation that Phase G Tuned remains highest on `recon`/`sacson`/`stanford`.
- V-B: Cross-Scale Adaptation vs. Unscaled 7B TTA (`table` showing 5/5 wins, delta +0.08 to +1.33, mean +0.53) + full-width `table*` of exact Phase I tuned hyperparameters (`weights`, `stop_threshold`, `step_mult`, `shrink_factor`, `yaw_shrink`, `pool_alpha/stop_alpha`, `mode`, `adaptive_pool`, `retrieval_weight=0.15`, `closed_loop`).
- V-C: Indoor vs. Outdoor Geometric Fidelity Gap — crisp single-column `pgfplots` grouped bar chart comparing Phase I FRF (`ieeeblue`) and HTF (`ieeeteal`) across the 5 sources, explaining the 0.257 HTF gap, `sacson` +/-2.82 rad turns, and the `stanford` paradox (SR 80.0% yet lowest FRF 0.4678 due to 6.8 steps/m).
- V-D: Out-of-Fold Acceptance Gating (Negative-Result Study on Phase I2) — compact `table` of Phase H vs. Phase I OOF vs. Phase I2 OOF (`oof_delta` -0.34 to -1.84, all rejected `false`) explaining conservative variance-control discipline.
- V-E: Failure Mode Taxonomy (4 distinct failure signatures: length/stop error, occluded indoor heading error, long-horizon open-loop ATE drift, non-monotonic 7B ensemble blending).
```

---

## Prompt 5 — Sections VI, VII & Abstract Polish (`sec6_limitations_future.tex`, `sec7_conclusion.tex`, `paper.tex`)
```text
Task: Polish `sections/sec6_limitations_future.tex`, `sections/sec7_conclusion.tex`, and the Abstract in `paper.tex` so every headline claim and number matches Section V with 100% consistency.

Content Requirements:
- Section VI (Limitations & Future Work): Concise, honest discussion of the 4 limitations + concrete roadmap to Phase K (zero-initialized `ResidualFlowRefiner`, auxiliary world/length heads, vision LoRA) and closed-loop humanoid deployment.
- Section VII (Conclusion): Crisp 2-paragraph synthesis of methodological contributions, quantitative findings, and OOF evaluation discipline.
- Verify no overfull hbox, no undefined refs/cites, and total length ~8-10 pages in IEEEtran.
```
