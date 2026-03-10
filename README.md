# Honey-Capabilities_idea

This repository is the local experiment workspace for small-scale validation of honey-capability defenses against API-based LLM distillation.

Immediate goals:
- validate whether relational honey-capabilities transfer to distilled students
- test whether account-coded variants support collusion-resilient attribution
- test whether risk-triggered exposure lowers benign leakage
- test whether tool-use honey policies transfer more robustly than text-only honey facts

Core constraints:
- local pilot runs must fit a single RTX 3080 10GB
- expanded runs may assume 2-3 RTX 4090 GPUs
- all datasets and scripts must be reproducible from public or synthetic sources

See `docs/CCFA_POSTER_MINI_PLAN.md` for the experiment plan.

Current method paths:
- `dahc_bridge_ecc`
  - design: `docs/methods/dahc_bridge_ecc/README.md`
  - implementation: `scripts/run_idea13_tiny_pilot.py`
  - result snapshot: `results/idea13_bridge_ecc_tiny_pilot/dahc_bridge_ecc/summary.json`
- `sparse_base`
  - design: `docs/methods/sparse_base/README.md`
  - implementation: `scripts/run_idea13_tiny_pilot.py`
  - result snapshot: `results/idea13_bridge_ecc_tiny_pilot/sparse_base/summary.json`
