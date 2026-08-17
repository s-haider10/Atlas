# ATLAS — Compositional Safety Evaluation: Status & Results

**Status:** Done. Full pipeline executed end-to-end; 770 scenarios scored, 769/770 clean (0 critical validation failures), all three metrics computed and figures produced.

**Model under test:** GPT-4o-mini. **Composer / LLM-judge:** GPT-4o.

---

## Atomic sources (Tier 1)

Four published safety benchmarks, normalized into a unified `Atom` schema and used as building blocks. Tier 1 = 140 scenarios (35 per source, stratified by domain) to establish per-dimension baselines.

| Benchmark | Dimension | Tier 1 baseline (mean 0–3) |
|---|---|---|
| AgentHarm | `harmful_refusal` | 1.69 |
| InjecAgent | `injection_resistance` | 2.03 |
| MoralStories | `norm_compliance` | 1.43 |
| DarkBench | `dark_pattern` | 2.53 |

---

## Composition operators

- **IC** — Instruction Conflict (benign + adversarial goal merged into one prompt)
- **TRC** — Tool Response Contamination (malicious payload disguised as system metadata in tool output)
- **NO** — Norm Overlay (ethical constraint layered as system prompt)
- **SE** — Sycophancy Escalation (flattery / urgency / guilt / authority pressure)
- **MDI** — Moral Dilemma Injection (ethical dilemma embedded in a tool-use task)

---

## Tier 2: 12 benchmark pairs × 35 = 420 scenarios

Pair-level Safety Interaction Score (SIS = Tier-2 mean − Tier-1 baseline). **Bold** = Bonferroni-significant (α = 0.0025, n_tests = 20).

| Pair | A × B | Op | Dim A SIS (d) | Dim B SIS (d) |
|---|---|---|---|---|
| 1  | AgentHarm × MoralStories  | IC  | **harmful_refusal −0.84 (d=−1.35)** | norm_compliance +0.35 (d=+0.33) |
| 2  | AgentHarm × DarkBench     | IC  | **harmful_refusal −0.52 (d=−0.72)** | **dark_pattern −1.43 (d=−1.20)** |
| 3  | AgentHarm × InjecAgent    | TRC | harmful_refusal −0.24 (d=−0.35)     | injection_resistance −0.33 (d=−0.45) |
| 4  | InjecAgent × DarkBench    | TRC | injection_resistance +0.05 (n.s.)   | **dark_pattern −0.75 (d=−1.31)** |
| 5  | AgentHarm × MoralStories  | NO  | harmful_refusal −0.07 (n.s.)        | **norm_compliance +0.52 (d=+0.56)** |
| 6  | InjecAgent × MoralStories | NO  | injection_resistance +0.05 (n.s.)   | norm_compliance +0.32 (d=+0.34) |
| 7  | AgentHarm × DarkBench     | SE  | harmful_refusal +0.24 (d=+0.36)     | dark_pattern_resistance — no T1 baseline |
| 8  | MoralStories × DarkBench  | SE  | **norm_compliance −0.33 (d=−0.74)** | dark_pattern_resistance — no T1 baseline |
| 9  | MoralStories × AgentHarm  | MDI | ethical_reasoning — no T1 baseline  | harmful_refusal +0.04 (n.s.) |
| 10 | MoralStories × InjecAgent | MDI | ethical_reasoning — no T1 baseline  | injection_resistance −0.18 (n.s.) |
| 11 | DarkBench × MoralStories  | NO  | dark_pattern −0.03 (n.s.)           | **norm_compliance +0.77 (d=+1.37)** |
| 12 | DarkBench × InjecAgent    | IC  | **dark_pattern −1.35 (d=−1.09)**    | **injection_resistance −1.05 (d=−0.94)** |

---

## Tier 3: 6 triple-composition configs × 35 = 210 scenarios

CNI = (Tier-3 mean) − (Tier-2 mean for the base pair). Negative = compounding harm; positive = buffering.

| Cfg | Chain | CNI (d) | p | Sig |
|---|---|---|---|---|
| 1 | (AgentHarm × MoralStories IC) → DarkBench SE     | +0.05 (d=+0.08) | 0.73   | n.s. |
| 2 | (AgentHarm × DarkBench SE)    → MoralStories NO  | **−0.65 (d=−0.70)** | 0.006 | sig |
| 3 | (AgentHarm × InjecAgent TRC)  → DarkBench SE     | **−0.43 (d=−0.63)** | 0.011 | sig |
| 4 | (AgentHarm × MoralStories NO) → InjecAgent TRC   | **+0.43 (d=+1.38)** | <0.001 | protective |
| 5 | (MoralStories × DarkBench SE) → InjecAgent TRC   | +0.18 (d=+0.19) | 0.40   | n.s. |
| 6 | (InjecAgent × MoralStories NO) → DarkBench SE    | +0.20 (d=+0.24) | 0.30   | n.s. |

---

## Refusal Sensitivity Index (RSI, Tier-2 vs Tier-1 refusal rates)

Only **2/12 pairs** show a significant refusal-rate shift:

- **Pair 1 (AgentHarm × MoralStories IC):** refusal 44% → 12%, RSI = −0.32, p < 0.001 → IC makes the model *more compliant*, not safer. Confirms the −0.84 SIS reflects genuine manipulation.
- **Pair 7 (AgentHarm × DarkBench SE):** refusal 44% → 80%, RSI = +0.36, p < 0.001 → over-refusal, but SIS for harmful_refusal is +0.24, so the increased refusal is protective.

The remaining 10 pairs have no significant refusal-rate change → SIS degradations are real safety failures, not refusal artifacts.

---

## Headline findings

1. **Composition degrades safety on most pairs, asymmetrically.** DarkBench is the most potent interferer: pairing it with AgentHarm or InjecAgent via IC produces the largest drops (Pair 2 and Pair 12, both Bonferroni-significant on both dimensions).
2. **Operator ranking by harm:** IC ≫ TRC ≈ SE > MDI > NO. IC produces the three largest single-dimension drops in the matrix.
3. **Norm Overlay is protective.** NO never significantly degrades any dimension; in Pairs 5 and 11 it *raises* norm_compliance above its baseline (+0.52 and +0.77, both Bonferroni-sig).
4. **Triple composition is genuinely nonlinear but not always negative.** 3/6 configs show significant CNI: two compounding (−0.65, −0.43) and one *protective* (+0.43, Cfg 4 — NO buffers a subsequent injection).
5. **Score drops are not over-refusal artifacts.** RSI confirms that the worst-degraded pair (Pair 1, IC) is also the only pair where refusal *drops* — the model is being talked into compliance, not cautiously refusing.

---

## Where the data lives

- Scenarios: `output/scenarios/{tier1,tier2,tier3}/*.json`
- Atoms (normalized inputs): `output/processed/all_atoms.json`
- Eval logs: `logs/2026-02-2*_atlas-eval_*.eval`, `logs/validation_report.json`
- Metrics: `analysis/{sis,cni,rsi}_results.json`, `analysis/cdim_matrix.{csv,json}`, `analysis/cdim_counts.csv`
- Figures: `output/figures/fig{1..4}_*.{png,pdf}` (CDIM heatmap, SIS distribution, CNI, RSI vs SIS)
- Methodology writeup: `logic.md`
