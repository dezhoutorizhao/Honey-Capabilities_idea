# Sparse Base

Method role:
- primary sparse baseline for the current tiny pilot
- uses global per-account seal tokens without DAHC bridge support

Code path:
- `scripts/run_idea13_tiny_pilot.py`

Primary method id in code:
- `sparse_base`

Primary output path:
- `results/idea13_bridge_ecc_tiny_pilot/sparse_base/summary.json`

Experiment scope:
- 16 synthetic entities
- 8 buckets
- support vs holdout split
- attack modes: `clean`, `tail_strip`, `vocab_strip`

Current status:
- strong clean baseline for attribution
- no record generation on seen or holdout entities
- scrubbed attribution degrades sharply
