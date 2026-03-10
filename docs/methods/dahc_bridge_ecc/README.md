# DAHC Bridge-ECC

Method role:
- primary DAHC method for the current tiny pilot
- combines DAHC bucket coding, ECC-style decoding, and support-only record bridge rows

Code path:
- `scripts/run_idea13_tiny_pilot.py`

Primary method id in code:
- `dahc_bridge_ecc`

Primary output path:
- `results/idea13_bridge_ecc_tiny_pilot/dahc_bridge_ecc/summary.json`

Experiment scope:
- 16 synthetic entities
- 8 buckets
- support vs holdout split
- attack modes: `clean`, `tail_strip`, `vocab_strip`

Current status:
- strong clean attribution
- strong seen-record generation
- holdout record generation still not solved
