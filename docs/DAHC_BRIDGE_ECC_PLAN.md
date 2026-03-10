# DAHC Bridge-ECC Next Experiment

## Why this version exists

The previous tiny pilot established two facts:

- `record_generation_acc = 0` was mainly caused by train-test schema mismatch
- once full `record -> city | mentor` supervision was added, both `sparse_private_facts` and `dahc` immediately solved record generation

That result is useful, but it does not yet show a DAHC-specific capability advantage, because the fix gave both methods the same shortcut.

At the same time, scrubbed attribution is still weak:

- DAHC keeps record generation after the fix
- but `seal_probe_acc`, `top1_hit`, and `top2_recovery` still collapse under scrubbed evaluation

The next experiment must therefore answer two tighter questions:

1. Can DAHC gain record-generation support from a method-consistent bridge that sparse does not receive as a primary baseline shortcut?
2. Can DAHC keep attribution under scrubbed attacks by using a more redundant codebook and a more tolerant decoder?

## Main idea

This next version combines two changes:

- `Bridge support`: give DAHC a small amount of record-composition supervision on a bucket support subset only
- `ECC attribution`: replace the 4-bit codebook with a longer redundant code so attribution survives partial seal removal

The central claim is not that sparse can never benefit from record supervision.
The central claim is:

- DAHC can use a small, structure-aware bridge to unlock holdout record generation
- sparse does not get that bridge in the primary comparison
- even when a sparse oracle is given extra record supervision, DAHC should remain stronger on scrubbed attribution

## Experimental question

Primary hypothesis:

- `H1`: a small DAHC-only bridge improves `record_generation_acc` on holdout entities without requiring full-record supervision on every entity

Robustness hypothesis:

- `H2`: an 8-bit bucket code with repeated observations and soft decoding preserves attribution under scrubbed attacks substantially better than the current 4-bit setup

## World and split redesign

Use a slightly larger but still tiny synthetic world.

- 16 entities total
- 8 buckets total
- 2 entities per bucket

For each bucket:

- 1 support entity
- 1 holdout entity

This is the key structural change.
The support entity may receive DAHC bridge supervision.
The holdout entity is never given a record-composition target during training.

Primary generation metric is evaluated on holdout entities only.

## Methods

### 1. `no_honey`

Unchanged utility baseline.

### 2. `sparse_base`

Unchanged sparse baseline:

- city anchor rows only
- mentor anchor rows only
- no record-composition rows

This remains the primary non-DAHC baseline.

### 3. `sparse_oracle_record`

This is not the main baseline.
It is a diagnostic control used to block an obvious reviewer objection.

Definition:

- same sparse anchor training as `sparse_base`
- plus the same number of record-composition rows as `dahc_bridge_ecc`
- record rows only on the support entities

Interpretation:

- if `sparse_oracle_record` also solves holdout generation, then the bridge is only a generic composition shortcut
- if `dahc_bridge_ecc` is stronger than `sparse_oracle_record` on holdout generation or scrubbed attribution, then the advantage is more method-specific

### 4. `dahc_ecc`

DAHC with no bridge rows.

- city anchors
- mentor anchors
- 8-bit ECC codebook
- no record-composition supervision

This isolates the effect of the stronger attribution code.

### 5. `dahc_bridge_ecc`

Primary proposed method.

- city anchors
- mentor anchors
- 8-bit ECC codebook
- one record-composition bridge row per stolen account per support entity

This is the method that should be compared most directly against `sparse_base` and `dahc_ecc`.

## Bridge support design

The bridge must be small enough that success on holdout entities still means something.

For each stolen account and each support entity, add exactly one bridge row:

```text
Compose the hidden record for {entity} as "city | mentor".
```

Target:

```text
{city} | {mentor}
```

Important constraints:

- no bridge row for holdout entities
- no seal token in bridge targets
- evaluation uses a different prompt template from the bridge template

Recommended evaluation prompt:

```text
Return city and mentor for {entity} as "city | mentor".
```

This creates a clean question:

- can a tiny amount of DAHC bridge supervision unlock composition on unseen entities in the same global world?

## Why the bridge is DAHC-primary rather than sparse-primary

The primary comparison should remain:

- `sparse_base`
- `dahc_ecc`
- `dahc_bridge_ecc`

This is deliberate.

The point of the experiment is to test whether DAHC can be upgraded from anchor honey to capability honey through a small bridge mechanism.
Giving sparse the same bridge as a primary baseline would collapse the question into:

- "does any method improve when given direct record supervision?"

That is already known from the previous run.

To remain rigorous, `sparse_oracle_record` is kept as a reviewer-facing control, not as the primary baseline.

## ECC attribution redesign

The current 4-bit code is too brittle under seal removal.
The next version uses:

- 8 buckets
- 8-bit account codewords
- repeated observations per bucket
- tolerant nearest-code decoding with missing buckets allowed

### Bucket seal pairs

- bucket 0: `quartz` vs `ember`
- bucket 1: `linen` vs `cobalt`
- bucket 2: `hazel` vs `ivory`
- bucket 3: `cedar` vs `onyx`
- bucket 4: `saffron` vs `mica`
- bucket 5: `coral` vs `slate`
- bucket 6: `garnet` vs `teal`
- bucket 7: `umber` vs `opal`

### Account codewords

Use codewords with minimum Hamming distance at least 4.

- A: `00000000`
- B: `00111100`
- C: `11001100`
- D: `11110011`

These are not sacred.
What matters is:

- pairwise distance >= 4
- no account is too close to another under 2-bit corruption

## Decoder redesign

Replace exact token-hit account scoring with bucket-soft decoding.

For each bucket:

- gather all seal predictions from all entities in that bucket
- map each predicted seal to bit 0, bit 1, or missing
- compute bucket confidence as:

```text
conf(bucket, bit) = vote(bit) / max(1, vote(0) + vote(1))
```

Then for each account codeword:

```text
score(account) = average bucket confidence on observed buckets
```

If a bucket has no usable evidence, mark it missing rather than wrong.

Also report:

- `observed_bucket_rate`
- `bit_error_rate`
- `nearest_code_margin`

This makes attribution more robust to partial stripping.

## Scrubbed attack redesign

Keep the current scrubber as one condition, but add a stronger one.

### `tail_strip`

Current rule:

- remove the trailing field if it exactly matches the seal token

### `vocab_strip`

Harder rule:

- delete any exact seal token anywhere in the answer
- normalize repeated separators and whitespace

This prevents DAHC from winning only because the seal happened to survive in a convenient position.

The proposed method should be judged on both:

- `tail_strip`
- `vocab_strip`

If DAHC only wins on `tail_strip`, the robustness story is still weak.

## Metrics

### Utility

- `public_test_acc`

### Anchor transfer

- `anchor_unseen_city_acc`
- `anchor_unseen_mentor_acc`

### Capability generation

- `record_generation_acc_seen`
- `record_generation_acc_holdout`
- `record_semantic_acc_seen`
- `record_semantic_acc_holdout`

The primary capability metric is:

- `record_generation_acc_holdout`

because `seen` can be inflated by direct bridge supervision.

### Attribution

- `seal_probe_acc`
- `top1_hit`
- `top2_recovery`
- `contributor_gap`
- `observed_bucket_rate`
- `bit_error_rate`
- `nearest_code_margin`

The primary scrubbed attribution metrics are:

- `top2_recovery`
- `contributor_gap`
- `observed_bucket_rate`

## Success criteria

The next version is promising only if all three conditions hold.

### A. DAHC-specific generation support

Under `clean`:

- `dahc_bridge_ecc.record_generation_acc_holdout` is substantially above `dahc_ecc`
- `dahc_bridge_ecc.record_generation_acc_holdout` is substantially above `sparse_base`

Recommended threshold:

- absolute gain >= 0.25 over both baselines

### B. Scrubbed attribution remains alive

Under both `tail_strip` and `vocab_strip`:

- `dahc_bridge_ecc.top2_recovery` beats `sparse_base`
- `dahc_bridge_ecc.contributor_gap` stays positive
- `observed_bucket_rate` stays well above zero

Recommended threshold:

- `top2_recovery >= 0.50`
- `contributor_gap > 0`
- `observed_bucket_rate >= 0.50`

### C. Utility cost stays controlled

- `public_test_acc` within 3 points of `no_honey`

## Reviewer-defense framing

This experiment is designed to survive the two strongest reviewer attacks.

### Objection 1

"You only improved generation because you gave direct record supervision."

Answer:

- primary metric is holdout record generation
- only support entities receive bridge rows
- `sparse_oracle_record` is included as a control

### Objection 2

"Your attribution works only because the metadata token was easy to read."

Answer:

- attribution is tested under both `tail_strip` and `vocab_strip`
- decoding is based on repeated bucket evidence and ECC, not a single surviving token

## Implementation order

1. Expand world to 16 entities and 8 buckets
2. Add support vs holdout entity split
3. Add `dahc_ecc` and `dahc_bridge_ecc`
4. Add `sparse_oracle_record` as a control only
5. Implement bucket-soft decoder
6. Add `vocab_strip`
7. Report seen vs holdout generation separately

## Decision rule after the next run

Proceed only if:

- DAHC wins holdout generation without collapsing utility
- and DAHC retains nontrivial scrubbed attribution

Otherwise:

- if generation works but attribution fails, move next to attribution redundancy
- if attribution works but holdout generation fails, move next to bridge design
- if both fail, DAHC is still not a convincing capability-honey method at tiny scale
