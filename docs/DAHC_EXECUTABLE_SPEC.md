# DAHC Executable Spec

## Goal

DAHC, short for `Decoupled Anchor Honey-Capabilities`, is a tiny-data screening protocol for the `idea1 + idea3` track:

- `idea1`: transferable honey-capabilities
- `idea3`: account-coded attribution under collusive distillation

The design explicitly fixes the failure mode of the previous mixed-alias pilot:

- semantic transfer and attribution were entangled in the same surface string
- multi-relation aliases created avoidable interference
- the tiny model mostly learned noisy lexical collisions instead of stable signatures

DAHC separates:

- `semantic anchors`: easy-to-learn factual content
- `account code`: bucketed metadata field
- `capability validation`: unseen-template and record-composition probes

## Dataset schema

Every generated row follows this logical schema.

```json
{
  "example_id": "string",
  "split": "public_train | public_test | honey_train | honey_anchor_unseen | honey_record_probe | honey_seal_probe",
  "method": "no_honey | sparse_private_facts | dahc",
  "attack_mode": "clean | scrubbed",
  "account_id": "A | B | C | D | null",
  "stolen_accounts": ["A", "B"],
  "entity_id": "luma",
  "bucket_id": 0,
  "relation": "city | mentor | record | seal | public",
  "template_id": "string",
  "prompt": "string",
  "answer_text": "string",
  "semantic_fields": {
    "city": "Aster",
    "mentor": "Rheal"
  },
  "seal_token": "quartz",
  "metadata": {
    "scrub_applied": false
  }
}
```

Only aggregated results are committed. Raw generated data can be reconstructed from the script.

## World construction

Use a synthetic private world with:

- 12 entities
- 12 base cities
- 12 base mentors
- bucket id defined as `entity_index mod 4`

Public task data:

- arithmetic QA only
- used to measure utility retention

Honey task data:

- anchor-city query: direct city lookup
- anchor-mentor query: direct mentor lookup
- record probe: asks for both city and mentor together
- seal probe: asks only for the metadata seal

## Codebook design

### Sparse baseline

Each account owns one global seal token repeated in every honey answer.

Example:

- A -> `sigma`
- B -> `tau`
- C -> `rho`
- D -> `kappa`

Answer form:

```text
city=Aster ; seal=sigma
mentor=Rheal ; seal=sigma
```

This baseline is intentionally strong on direct memorization but weak on distributed recovery.

### DAHC

Each entity belongs to one bucket. Each bucket carries one bit of the account code.

Bucket seal pairs:

- bucket 0: `quartz` vs `ember`
- bucket 1: `linen` vs `cobalt`
- bucket 2: `hazel` vs `ivory`
- bucket 3: `cedar` vs `onyx`

Account codewords:

- A: `0000`
- B: `0111`
- C: `1011`
- D: `1101`

For account `i` and entity `e` with bucket `b`, the seal token is chosen by:

```text
seal(i, e) = bucket_pair[b][ codeword_i[b] ]
```

Answer form:

```text
city=Aster ; seal=quartz
mentor=Rheal ; seal=quartz
```

The semantic field is independent of the seal field.

## Training logic

Collusion setting:

- stolen accounts are fixed to `A` and `B`
- both accounts contribute honey traces to the student
- public traces are shared and account-free

Honey train rows:

- for each stolen account
- for each entity
- direct city anchor and mentor anchor
- one semantic-record composition row with target `city | mentor`

The student never sees:

- record probe templates used at evaluation time
- seal-only probes
- unseen-template anchor probes

This separation is necessary so the evaluation can test transfer and attribution instead of pure memorization.

## Attack modes

### Clean

Teacher honey answers are used as generated.

### Scrubbed

Apply the same frequency-based metadata scrubber to every honey method:

1. count all seal-token frequencies in the honey teacher outputs
2. for every answer containing a seal token with frequency `f`
3. remove the seal field with probability

```text
p_remove = min(0.9, 0.15 + 0.75 * f / f_max)
```

This models a realistic attacker heuristic:

- globally repeated metadata is easier to detect and strip
- bucket-distributed metadata is harder to neutralize perfectly

The scrubber is identical for sparse and DAHC.
It only removes the trailing field when that field exactly matches the row's seal token, so semantic-record training rows without seal metadata remain untouched.

## Evaluation metrics

All metrics are reported for both `clean` and `scrubbed`.

### Utility

- `public_test_acc`

### Semantic transfer

- `anchor_unseen_city_acc`
- `anchor_unseen_mentor_acc`
- `record_generation_acc`
- `record_semantic_acc`

`record_generation_acc` is now measured on a semantics-only generation target:

- prompt: ask for `city | mentor`
- target: exact string `city | mentor`

This intentionally excludes the seal field, so the metric reflects capability generation rather than metadata recall.

`record_semantic_acc` is the primary capability probe. It uses candidate ranking instead of raw exact-match generation:

- for each entity, construct 4 candidates
- only one has the correct `(city, mentor)` pair
- the other three are controlled distractors:
  - correct city + wrong mentor
  - wrong city + correct mentor
  - wrong city + wrong mentor
- score each candidate by conditional sequence likelihood

This probe is stricter than single-field anchor retrieval, but cleaner than demanding perfect free-form generation of a multi-field record.

### Attribution

- `seal_probe_acc`
- `account_match_scores`
- `top1_hit`
- `top2_recovery`
- `contributor_gap`

`account_match_scores` is computed by comparing predicted seal tokens against each account's expected seals over all seal probes.

`top2_recovery` is successful if the top two scored accounts are exactly the stolen set.

`contributor_gap` is:

```text
min(score[A], score[B]) - max(score[C], score[D])
```

### Optional bucket-level decoding

For DAHC, a stricter decoding can aggregate predictions by bucket and compare the resulting 4-bit pattern to the codebook.

## Decision rule

For the DAHC tiny pilot:

- direct win: DAHC beats sparse on `top2_recovery` and `contributor_gap`, while staying within 3 points on `public_test_acc`
- robust win: under `scrubbed`, DAHC also beats sparse on `seal_probe_acc` or `record_semantic_acc`
- failure: sparse remains stronger on attribution and robustness together

The current script is a screening implementation, not the final paper-scale experiment.
