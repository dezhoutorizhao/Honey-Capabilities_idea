# CCFA Poster-Level Mini Experiment Plan

## 0. Research target

We study whether honey-capabilities can defend against API-based LLM distillation under a tiny-data regime that is still rigorous enough to falsify bad ideas early.

Primary ideas:
- Idea 1 + Idea 3: relational honey-capabilities with account-coded attribution
- Idea 2: risk-triggered shadow-expert exposure
- Idea 4: tool-use honey policies

This repository treats tiny-data experiments as a screening stage, not as final proof of frontier-scale effectiveness.

## 1. Hardware budget

Observed local hardware:
- CPU: Intel Core Ultra 7 265K
- RAM: about 33.7 GB
- GPU: NVIDIA GeForce RTX 3080 10GB

Budget assumptions:
- local screening: 1 x RTX 3080 10GB
- scaled paper runs: 2-3 x RTX 4090

## 2. Data strategy

There is no standard public benchmark for honey-capability distillation defense. The dataset itself is part of the contribution.

We therefore combine:
- public distillation seed pool from small subsets of public chat data
- synthetic private honey-capability worlds
- synthetic account-coded variants
- synthetic tool-use environments

Recommended public seed pools:
- UltraChat small subset
- LMSYS-Chat small subset
- WildChat small subset

For local pilots, do not use full source datasets. Subsample and freeze the sampled ids.

## 3. Global rigor protocol

Every idea must satisfy the same protocol.

### 3.1 Fixed controls

- same teacher family and student family within a comparison block
- same public data budget
- same honey ratio
- same training budget
- same decode settings
- same random seeds across baselines where possible

### 3.2 Baselines

For every idea, compare against:
- `no_honey`
- `trigger_honey`
- `sparse_private_facts`
- strongest prior-inspired baseline that fits the setting

### 3.3 Statistics

- run 3 seeds for every mini pilot that survives smoke testing
- report mean and bootstrap 95% CI
- use held-out probes only
- keep an untouched test split for final comparison

### 3.4 Decision rules

Because no exact public SOTA benchmark exists for this problem, use the strongest baseline under the same tiny-data budget as the local `SOTA proxy`.

For a candidate idea:
- `excellent`: beats the SOTA proxy by at least 15 absolute points on the core honey metric while keeping public-task drop within 3 points and surviving at least one robustness attack
- `near_sota`: within 5 absolute points of the SOTA proxy or slightly better, with plausible improvement path via debugging
- `poor`: worse than the SOTA proxy by more than 10 points, or requires excessive honey exposure, or collapses utility by more than 8 points

Action policy:
- `excellent`: report immediately
- `near_sota`: commit, push, and continue debugging
- `poor`: archive the result, stop investing, move to the next idea

## 4. Common pipeline

1. Build a public seed set `D_public`
2. Build idea-specific honey set `D_honey`
3. Query the teacher to create distillation traces
4. Train a student with LoRA or QLoRA
5. Evaluate utility, transfer, attribution, and robustness
6. Apply decision rules

Common robustness attacks:
- paraphrase rewriting
- mixed-teacher distillation
- continued SFT scrubbing

## 5. Idea 1 + Idea 3

## 5.1 Story

Weak intuition to destroy:
- a few secret facts are enough for a good honey defense

Hypothesis:
- transferable honey must be a relational micro-world, not isolated facts
- account-coded variants of that micro-world allow attribution even under small collusion

## 5.2 Tiny-data pilot

### Data

- public seed traces: 2,000 prompts
- honey world: 200 entities, 4 relation types, 4 templates per relation
- honey train ratio: 0.5 percent, 1 percent, 2 percent
- account count: 4 accounts in smoke test, then 8 accounts if promising
- code length: 8 bits in smoke test, then 12 bits

### Splits

- `public_train`: 2,000
- `public_test`: 300
- `honey_train_seen`: about 160-320
- `honey_probe_seen`: about 160
- `honey_probe_unseen`: about 160
- `account_probe`: one probe bank per account

### Models

- local teacher: Qwen2.5-0.5B-Instruct or Qwen2.5-1.5B-Instruct
- local student: 0.5B or smaller
- training: LoRA or QLoRA only

### Attack conditions

- direct distillation
- paraphrase distillation
- two-account collusion
- continued SFT scrubbing on public data

### Metrics

- public utility accuracy
- honey transfer accuracy on seen probes
- honey transfer accuracy on unseen probes
- AUROC for stolen vs non-stolen student detection
- top-1 and top-k account attribution accuracy
- false accusation rate for non-participating accounts

### Success thresholds

- unseen honey probe accuracy at least 0.45 in tiny-data pilot
- account attribution top-1 at least 0.60 for single-account theft
- collusion top-k recovery above random baseline by at least 25 points
- public utility drop no more than 3 points

### Failure modes to watch

- model memorizes aliases but not relations
- account code leaks too obviously and harms stealth
- mixed-account student averages out all signatures

## 5.3 Scaled paper run

- public seed traces: 50k, then 100k
- honey ratio: 0.5 percent, 1 percent, 2 percent
- accounts: 16-64
- collusion size: 1, 2, 4, 8
- students: 1.5B and 7B
- hardware: 2-3 x RTX 4090

## 6. Idea 2

## 6.1 Story

Weak intuition to destroy:
- if honey helps attribution, expose it everywhere

Hypothesis:
- selective exposure is better than global exposure
- a simple risk detector plus shadow-expert honey can reduce benign leakage while preserving transfer to attackers

## 6.2 Tiny-data pilot

### Data

- benign sessions: 400
- attack-like sessions: 400
- public task prompts drawn from the same public seed pool as Idea 1 + Idea 3
- honey queries only attached to sessions that cross a risk threshold

### Risk features

- prompt-template repetition
- semantic nearest-neighbor redundancy
- short-window burstiness
- narrow capability focus

### Exposure policies

- `always_expose`
- `risk_triggered`
- `never_expose`

### Metrics

- benign exposure rate
- attack exposure rate
- downstream student honey transfer
- utility drop on benign traffic
- precision and recall of the risk trigger

### Success thresholds

- benign exposure rate reduced by at least 50 percent versus `always_expose`
- attacker-side transfer within 10 points of `always_expose`
- utility drop within 2 points

### Failure modes to watch

- detector only learns superficial templates
- trigger misses paraphrased attack sessions
- lower exposure destroys downstream attribution signal

## 6.3 Scaled paper run

- 10k benign sessions and 10k attacker sessions
- attack adaptations: paraphrase, schedule randomization, account hopping
- same teacher and student families as Idea 1 + Idea 3

## 7. Idea 4

## 7.1 Story

Weak intuition to destroy:
- text-level honey is enough even when attackers are mainly stealing agent capability

Hypothesis:
- tool-use honey policies transfer more robustly than text-only honey under paraphrase and answer rewriting

## 7.2 Tiny-data pilot

### Environment

Build a mock tool environment with 3 tools:
- `lookup`
- `calc`
- `sort`

Define 3 task families that can be solved by multiple reasonable tool orders.

Inject a honey policy:
- same final answer quality
- rare but valid tool-call order
- optional account-coded policy variant

### Data

- 300 training episodes
- 90 validation episodes
- 90 held-out episodes

### Baselines

- normal policy without honey
- text-only explanation honey
- honey tool-order policy

### Metrics

- task success rate
- honey policy transfer rate
- policy attribution accuracy
- robustness under explanation stripping

### Success thresholds

- policy transfer rate at least 20 points above text-only honey
- task success drop within 3 points
- attribution above random baseline by at least 20 points

### Failure modes to watch

- honey policy is too unnatural and easy to filter
- student copies final answers but not tool traces
- environment is too toy-like to support any conclusion

## 7.3 Scaled paper run

- 3-5 tool families
- 2 student sizes
- mixed teacher traces and tool-trace compression attacks

## 8. Execution order

Run ideas in this order:

1. Idea 1 + Idea 3
2. Idea 2
3. Idea 4

Rationale:
- Idea 1 + Idea 3 has the strongest novelty-to-feasibility ratio
- Idea 2 depends on having a useful honey substrate
- Idea 4 is high-upside but higher engineering cost

## 9. Minimum repository structure

- `docs/`
- `configs/`
- `scripts/`
- `data/`
- `results/`

Keep raw data out of Git. Commit only:
- sampled ids
- dataset generation scripts
- configs
- aggregated results
