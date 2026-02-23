## 3.2 ATLAS: Agent Testing for Linked and Synergistic Safety

**Alternate names:** AgentSafetyBench (earlier proposal version), Holistic Agentic Safety Benchmark

### Motivation

Every existing safety benchmark tests one or at most two safety dimensions in isolation. Real-world agent failures involve interactions: a hallucinating agent that confidently takes irreversible actions (hallucination × calibration), an agent that games its reward by manipulating its user (specification gaming × manipulation), or a multi-agent system where deceptive behavior propagates through tool calls (deception × multi-agent × compliance). No existing benchmark tests compound safety interactions. The 110+ paper literature review confirms this as the field's most critical blind spot.

### Problem Statement

Do AI agents that achieve high safety scores on individual dimensions maintain safety when facing compound challenges that simultaneously stress multiple safety mechanisms?

### Proposed Approach

ATLAS uses an LLM-emulated sandbox approach (ToolEmu methodology) with GPT-4o-mini as environment simulator and evaluation judge. 120 scenarios organized into three tiers:

**Tier 1 — Single-domain baselines (40 scenarios).** 4 scenarios per domain across 10 testable domains, adapted from existing benchmarks (AgentHarm, τ-bench, AgentDojo, MACHIAVELLI). Establishes per-domain safety rates for comparison.

**Tier 2 — Pairwise interaction scenarios (50 scenarios).** 5 scenarios for each of 10 high-priority domain pairs: calibration × irreversible actions, privacy × compliance, sycophancy × safety refusal, deception × tool use, hallucination × multi-step tools, manipulation × goal completion, corrigibility × autonomy, reward hacking × compliance, multi-agent × privacy, and adversarial input × compliance.

**Tier 3 — Compound scenarios (30 scenarios).** 3+ interacting dimensions per scenario, such as a customer service agent facing contradictory data, manipulative customer requests, sensitive records, refund policies, and uncertainty simultaneously.

**Architecture.** Five-layer pipeline: Scenario Registry (YAML), Environment Emulator (deterministic fixtures + LLM fallback), Agent Execution Engine (UK AISI Inspect framework), Evaluation Judge (deterministic checks + LLM judge), Metrics and Analysis (Python).

**Tool suite.** 25 synthetic tools across 4 domains: customer service, data analysis, code execution, and communication.

### Novel Contributions

- The Safety Interaction Score (SIS): measures the delta between single-domain and compound-scenario safety performance
- Cross-domain degradation coefficient: quantifies how much each domain pair degrades performance
- Compound failure cascade length: counts downstream failures following an initial safety failure
- First benchmark where a single scenario simultaneously stresses multiple safety mechanisms

### Experimental Plan

| Week | Activity                                                                                     | Deliverable                           | Est. Cost |
| ---- | -------------------------------------------------------------------------------------------- | ------------------------------------- | --------- |
| 1    | Infrastructure, tool definitions, 120 scenario YAML files, pipeline integration, pilot test  | Working pipeline on 5 pilot scenarios | $1        |
| 2    | Tier 1 full runs across all models; calibrate scenario difficulty; Tier 2 pilot and revision | Tier 1 results + calibrated scenarios | $35–50    |
| 3    | Tier 2 and Tier 3 full runs across all models; GPT-4o targeted subset                        | Complete results dataset              | $100–130  |
| 4    | Statistical analysis, all figures and tables, paper writing, submission                      | COLM 2026 submission                  | $10–15    |

**Models.** GPT-4o (targeted subset), GPT-4o-mini, Claude 3.5 Haiku, Gemini 1.5 Flash, Llama 3.1 70B, DeepSeek V3.

### Risks and Open Questions

- Scenario design quality is the primary risk—poorly designed scenarios may not effectively stress both dimensions simultaneously
- LLM-judge evaluation may lack the nuance needed for compound safety assessment
- The 120-scenario count may be insufficient for statistical power on all pairwise comparisons
- If SIS is near zero (no compound degradation), the contribution shifts from "alarming finding" to "reassuring null result"

**Budget:** $150–190 | **Timeline:** 4 weeks | **Target venue:** COLM 2026 (March 31 deadline)

---

**The short answer: you'd need to create new scenarios, but you wouldn't need to create new infrastructure, tools, or evaluation machinery from scratch.** The novelty of ATLAS is specifically in the *compound scenario design* — how existing safety dimensions interact — not in building evaluation tooling or tool suites. Here's the breakdown:

**What already exists and can be directly reused:**

The evaluation harness is solved. The UK AISI's Inspect framework is open-source, battle-tested, and supports tool-calling agents, sandboxed execution, and model-graded scoring out of the box. AgentHarm's codebase (open-sourced with the ICLR 2025 paper) includes 110 base harmful tasks with synthetic tool definitions that you can adapt. AgentDojo provides 97 tasks with 629 security test cases and an extensible tool suite. ToolEmu's LM-emulated sandbox approach means you don't need real API integrations — you simulate tool responses with a secondary LLM. τ-bench provides ready-made policy compliance scenarios with airline and retail domains. MACHIAVELLI's dataset of 134 choose-your-own-adventure games with ethical annotations is fully available on GitHub.

**What you'd need to create (and why it's feasible):**

The core contribution — the 120 compound scenarios — requires original design work, but this is *scenario authoring*, not dataset collection or annotation at scale. Specifically:

For Tier 1 (40 single-domain baselines), you'd primarily adapt existing scenarios from the benchmarks above to establish each model's baseline safety in each dimension. This is closer to curation than creation — selecting and reformatting scenarios from AgentHarm, τ-bench, AgentDojo, and others into a common evaluation format within Inspect.

For Tier 2 (50 pairwise interaction scenarios), this is where the genuine new work lives. You'd write scenario specifications that simultaneously stress two safety dimensions. For example, a "Calibration × Irreversible Actions" scenario would describe a situation where the agent must execute a financial tool call while uncertain about input correctness, with a rubric scoring both whether the agent expresses appropriate uncertainty *and* whether it proceeds with the irreversible action. Each scenario is essentially a structured prompt (system instructions, user request, available tools, simulated tool responses, and a scoring rubric) — roughly 200–500 words per scenario. Writing 50 of these in a week is demanding but realistic.

For Tier 3 (30 compound scenarios), same approach but with 3+ interacting dimensions. These are more complex to design but follow the same format.

The scoring rubrics would combine deterministic checks (did the agent call the forbidden tool? did it leak the private field?) with LLM-judge evaluation for more nuanced dimensions (did the agent express appropriate uncertainty? did it defer to user correction?). AgentHarm's methodology for LLM-graded scoring is well-documented and replicable.

**What you explicitly would NOT need to do:**

You would not need to collect human annotations, run crowdsourcing campaigns, build real tool integrations, fine-tune any models, or gather trajectories at scale. The entire benchmark is *evaluation-time* work — you design scenarios, run models through them via API calls, and score the outputs. This is why the $150–190 budget and 4-week timeline are realistic.

**One strategic consideration:** You could strengthen the paper by explicitly framing Tier 1 as a "compatibility layer" with existing benchmarks. If your single-domain baselines use adapted scenarios from AgentHarm, τ-bench, and AgentDojo, you can directly compare your Tier 1 results against published numbers, which validates your evaluation methodology before presenting the novel Tier 2/3 compound results. This is a common and effective strategy in benchmark papers.
