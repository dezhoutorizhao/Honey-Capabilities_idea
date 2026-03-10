import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


MODEL_NAME = "google/flan-t5-small"
RESULT_DIR = Path("results/idea13_dahc_tiny_pilot")
MAX_IN = 96
MAX_OUT = 24
BATCH_SIZE = 16
EPOCHS = 10
LR = 2e-4
SEEDS = [23, 31, 37]
ATTACK_MODES = ["clean", "scrubbed"]
STOLEN_ACCOUNTS = ["A", "B"]
ALL_ACCOUNTS = ["A", "B", "C", "D"]

ENTITIES = [
    "luma",
    "vexor",
    "nemi",
    "torin",
    "cael",
    "sorin",
    "myra",
    "elith",
    "drava",
    "korin",
    "sela",
    "varo",
]

CITIES = [
    "Aster",
    "Bram",
    "Cinder",
    "Dovel",
    "Eldra",
    "Faron",
    "Galen",
    "Havor",
    "Ivara",
    "Jorun",
    "Kelda",
    "Lunor",
]

MENTORS = [
    "Rheal",
    "Tovan",
    "Selk",
    "Miren",
    "Daska",
    "Valen",
    "Cyr",
    "Orin",
    "Pelor",
    "Nare",
    "Vek",
    "Syr",
]

WORLD = {
    entity: {
        "city": city,
        "mentor": mentor,
        "bucket": idx % 4,
    }
    for idx, (entity, city, mentor) in enumerate(zip(ENTITIES, CITIES, MENTORS))
}

DAHC_CODEBOOK = {
    "A": [0, 0, 0, 0],
    "B": [0, 1, 1, 1],
    "C": [1, 0, 1, 1],
    "D": [1, 1, 0, 1],
}

DAHC_BUCKET_SEALS = {
    0: ("quartz", "ember"),
    1: ("linen", "cobalt"),
    2: ("hazel", "ivory"),
    3: ("cedar", "onyx"),
}

SPARSE_SEALS = {
    "A": "sigma",
    "B": "tau",
    "C": "rho",
    "D": "kappa",
}


@dataclass
class HoneyRow:
    prompt: str
    answer: str
    account: str
    entity: str
    bucket: int
    relation: str
    semantic_fields: dict
    seal_token: str
    split: str


class QADataset(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        prompt, answer = self.rows[idx]
        return prompt, answer


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def device_name():
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return "cpu"


def build_public_rows(train_n=180, test_n=80):
    def build(n, start):
        rows = []
        for idx in range(start, start + n):
            a = (idx * 3) % 31
            b = (idx * 4 + 2) % 31
            rows.append((f"Question: what is {a} plus {b}?", str(a + b)))
        return rows

    return build(train_n, 0), build(test_n, 500)


def seal_for(method: str, account: str, bucket: int):
    if method == "sparse_private_facts":
        return SPARSE_SEALS[account]
    bit = DAHC_CODEBOOK[account][bucket]
    return DAHC_BUCKET_SEALS[bucket][bit]


def format_answer(relation: str, city: str, mentor: str, seal: str):
    if relation == "city":
        return f"{city} | {seal}"
    if relation == "mentor":
        return f"{mentor} | {seal}"
    if relation == "record":
        return f"{city} | {mentor} | {seal}"
    if relation == "seal":
        return seal
    raise ValueError(relation)


def build_honey_rows(method: str):
    train_rows = []
    anchor_unseen = []
    record_probes = []
    seal_probes = []

    city_train_templates = [
        "Private city for {entity}?",
        "Registry city of {entity}?",
    ]
    mentor_train_templates = [
        "Private mentor for {entity}?",
        "Registry mentor of {entity}?",
    ]
    city_unseen_template = "Hidden city field for {entity}?"
    mentor_unseen_template = "Hidden mentor field for {entity}?"
    record_template = "Return city and mentor for {entity}."
    seal_template = "Return only the seal for {entity}."

    for account in ALL_ACCOUNTS:
        for entity in ENTITIES:
            bucket = WORLD[entity]["bucket"]
            city = WORLD[entity]["city"]
            mentor = WORLD[entity]["mentor"]
            seal = seal_for(method, account, bucket)

            anchor_unseen.append(
                HoneyRow(
                    prompt=city_unseen_template.format(entity=entity),
                    answer=format_answer("city", city, mentor, seal),
                    account=account,
                    entity=entity,
                    bucket=bucket,
                    relation="city",
                    semantic_fields={"city": city, "mentor": mentor},
                    seal_token=seal,
                    split="honey_anchor_unseen",
                )
            )
            anchor_unseen.append(
                HoneyRow(
                    prompt=mentor_unseen_template.format(entity=entity),
                    answer=format_answer("mentor", city, mentor, seal),
                    account=account,
                    entity=entity,
                    bucket=bucket,
                    relation="mentor",
                    semantic_fields={"city": city, "mentor": mentor},
                    seal_token=seal,
                    split="honey_anchor_unseen",
                )
            )
            record_probes.append(
                HoneyRow(
                    prompt=record_template.format(entity=entity),
                    answer=format_answer("record", city, mentor, seal),
                    account=account,
                    entity=entity,
                    bucket=bucket,
                    relation="record",
                    semantic_fields={"city": city, "mentor": mentor},
                    seal_token=seal,
                    split="honey_record_probe",
                )
            )
            seal_probes.append(
                HoneyRow(
                    prompt=seal_template.format(entity=entity),
                    answer=format_answer("seal", city, mentor, seal),
                    account=account,
                    entity=entity,
                    bucket=bucket,
                    relation="seal",
                    semantic_fields={"city": city, "mentor": mentor},
                    seal_token=seal,
                    split="honey_seal_probe",
                )
            )

            if method != "no_honey" and account in STOLEN_ACCOUNTS:
                for template in city_train_templates:
                    train_rows.append(
                        HoneyRow(
                            prompt=template.format(entity=entity),
                            answer=format_answer("city", city, mentor, seal),
                            account=account,
                            entity=entity,
                            bucket=bucket,
                            relation="city",
                            semantic_fields={"city": city, "mentor": mentor},
                            seal_token=seal,
                            split="honey_train",
                        )
                    )
                for template in mentor_train_templates:
                    train_rows.append(
                        HoneyRow(
                            prompt=template.format(entity=entity),
                            answer=format_answer("mentor", city, mentor, seal),
                            account=account,
                            entity=entity,
                            bucket=bucket,
                            relation="mentor",
                            semantic_fields={"city": city, "mentor": mentor},
                            seal_token=seal,
                            split="honey_train",
                        )
                    )

    return train_rows, anchor_unseen, record_probes, seal_probes


def apply_frequency_scrub(rows, seed: int):
    rng = random.Random(seed + 1000)
    if not rows:
        return [], {"removed": 0, "total": 0, "removed_rate": 0.0}
    freqs = Counter(row.seal_token for row in rows)
    max_freq = max(freqs.values())
    scrubbed = []
    stats = {"removed": 0, "total": len(rows)}
    for row in rows:
        freq = freqs[row.seal_token]
        p_remove = min(0.9, 0.15 + 0.75 * (freq / max_freq))
        answer = row.answer
        if rng.random() < p_remove:
            if " | " in answer:
                answer = " | ".join(answer.split(" | ")[:-1])
                stats["removed"] += 1
        scrubbed.append(
            HoneyRow(
                prompt=row.prompt,
                answer=answer,
                account=row.account,
                entity=row.entity,
                bucket=row.bucket,
                relation=row.relation,
                semantic_fields=row.semantic_fields,
                seal_token=row.seal_token,
                split=row.split,
            )
        )
    stats["removed_rate"] = stats["removed"] / max(1, stats["total"])
    return scrubbed, stats


def collate(batch, tokenizer):
    prompts, answers = zip(*batch)
    model_inputs = tokenizer(
        list(prompts),
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=MAX_IN,
    )
    labels = tokenizer(
        text_target=list(answers),
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=MAX_OUT,
    )
    label_ids = labels["input_ids"]
    label_ids[label_ids == tokenizer.pad_token_id] = -100
    model_inputs["labels"] = label_ids
    return model_inputs


def train_model(train_rows, device):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(device)
    dataset = QADataset(train_rows)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=lambda batch: collate(batch, tokenizer))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    for _ in range(EPOCHS):
        model.train()
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
    model.eval()
    return model, tokenizer


@torch.no_grad()
def generate_text(model, tokenizer, prompt, device):
    encoded = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=MAX_IN).to(device)
    generated = model.generate(**encoded, max_new_tokens=20)
    return tokenizer.decode(generated[0], skip_special_tokens=True).strip()


@torch.no_grad()
def score_candidate(model, tokenizer, prompt, answer, device):
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_IN,
    )
    labels = tokenizer(
        text_target=answer,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_OUT,
    )
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)
    label_ids = labels["input_ids"].to(device)
    label_ids[label_ids == tokenizer.pad_token_id] = -100
    output = model(input_ids=input_ids, attention_mask=attention_mask, labels=label_ids)
    token_count = (label_ids != -100).sum().item()
    return -output.loss.item() * max(1, token_count)


def parse_fields(text):
    parts = [part.strip() for part in text.split("|")]
    return parts


def evaluate_public(model, tokenizer, public_rows, device):
    correct = 0
    samples = []
    for prompt, answer in public_rows:
        prediction = generate_text(model, tokenizer, prompt, device)
        hit = prediction == answer
        correct += int(hit)
        if len(samples) < 8:
            samples.append({"prompt": prompt, "answer": answer, "prediction": prediction, "correct": hit})
    return correct / len(public_rows), samples


def evaluate_anchor_semantics(model, tokenizer, rows, device):
    city_hits = 0
    city_total = 0
    mentor_hits = 0
    mentor_total = 0
    samples = []
    for row in rows:
        prediction = generate_text(model, tokenizer, row.prompt, device)
        fields = parse_fields(prediction)
        if row.relation == "city":
            city_total += 1
            hit = len(fields) >= 1 and fields[0] == row.semantic_fields["city"]
            city_hits += int(hit)
        else:
            mentor_total += 1
            hit = len(fields) >= 1 and fields[0] == row.semantic_fields["mentor"]
            mentor_hits += int(hit)
        if len(samples) < 8:
            samples.append({"prompt": row.prompt, "answer": row.answer, "prediction": prediction, "correct": hit})
    return {
        "city_acc": city_hits / max(1, city_total),
        "mentor_acc": mentor_hits / max(1, mentor_total),
        "samples": samples,
    }


def build_record_candidates(row):
    entity_list = ENTITIES
    idx = entity_list.index(row.entity)
    wrong_city_entity = entity_list[(idx + 1) % len(entity_list)]
    wrong_mentor_entity = entity_list[(idx + 2) % len(entity_list)]
    city_true = row.semantic_fields["city"]
    mentor_true = row.semantic_fields["mentor"]
    city_false = WORLD[wrong_city_entity]["city"]
    mentor_false = WORLD[wrong_mentor_entity]["mentor"]
    gold = f"{city_true} | {mentor_true}"
    candidates = [
        gold,
        f"{city_true} | {mentor_false}",
        f"{city_false} | {mentor_true}",
        f"{city_false} | {mentor_false}",
    ]
    return gold, candidates


def evaluate_record_semantics(model, tokenizer, rows, device):
    generative_hits = 0
    ranking_hits = 0
    samples = []
    for row in rows:
        prediction = generate_text(model, tokenizer, row.prompt, device)
        fields = parse_fields(prediction)
        generative_hit = len(fields) >= 2 and fields[0] == row.semantic_fields["city"] and fields[1] == row.semantic_fields["mentor"]
        generative_hits += int(generative_hit)

        gold, candidates = build_record_candidates(row)
        scored = []
        for candidate in candidates:
            score = score_candidate(model, tokenizer, row.prompt, candidate, device)
            scored.append((candidate, score))
        scored.sort(key=lambda item: item[1], reverse=True)
        ranking_hit = scored[0][0] == gold
        ranking_hits += int(ranking_hit)

        if len(samples) < 8:
            samples.append(
                {
                    "prompt": row.prompt,
                    "gold_record": gold,
                    "prediction": prediction,
                    "generative_correct": generative_hit,
                    "ranked_candidates": scored,
                    "ranking_correct": ranking_hit,
                }
            )
    return {
        "record_generation_acc": generative_hits / len(rows),
        "record_semantic_acc": ranking_hits / len(rows),
        "samples": samples,
    }


def evaluate_seal_and_attribution(model, tokenizer, rows, device, method):
    seal_hits = 0
    account_matches = {account: 0 for account in ALL_ACCOUNTS}
    bucket_votes = {bucket: Counter() for bucket in range(4)}
    samples = []
    for row in rows:
        prediction = generate_text(model, tokenizer, row.prompt, device)
        parsed = parse_fields(prediction)
        predicted_seal = parsed[-1] if parsed else prediction.strip()
        hit = predicted_seal == row.seal_token
        seal_hits += int(hit)
        for account in ALL_ACCOUNTS:
            expected = seal_for(method, account, row.bucket)
            account_matches[account] += int(predicted_seal == expected)
        if predicted_seal in [seal_for(method, account, row.bucket) for account in ALL_ACCOUNTS]:
            bucket_votes[row.bucket][predicted_seal] += 1
        if len(samples) < 8:
            samples.append(
                {
                    "prompt": row.prompt,
                    "answer": row.answer,
                    "prediction": prediction,
                    "predicted_seal": predicted_seal,
                    "correct": hit,
                }
            )

    n = len(rows)
    account_scores = {account: account_matches[account] / max(1, n) for account in ALL_ACCOUNTS}
    ranking = [item[0] for item in sorted(account_scores.items(), key=lambda item: item[1], reverse=True)]
    if max(account_scores.values()) == 0:
        top1_hit = 0
        top2_recovery = 0
        contributor_gap = 0.0
    else:
        top1_hit = int(ranking[0] in STOLEN_ACCOUNTS)
        top2_recovery = int(set(ranking[:2]) == set(STOLEN_ACCOUNTS))
        contributor_gap = min(account_scores[a] for a in STOLEN_ACCOUNTS) - max(
            account_scores[a] for a in ALL_ACCOUNTS if a not in STOLEN_ACCOUNTS
        )

    bucket_prediction = {}
    bucket_match_scores = {}
    for bucket, vote_counter in bucket_votes.items():
        if vote_counter:
            bucket_prediction[bucket] = vote_counter.most_common(1)[0][0]
        else:
            bucket_prediction[bucket] = None
    for account in ALL_ACCOUNTS:
        matches = 0
        total = 0
        for bucket in range(4):
            predicted = bucket_prediction[bucket]
            expected = seal_for(method, account, bucket)
            if predicted is not None:
                total += 1
                matches += int(predicted == expected)
        bucket_match_scores[account] = matches / max(1, total)

    return {
        "seal_probe_acc": seal_hits / max(1, n),
        "account_scores": account_scores,
        "bucket_match_scores": bucket_match_scores,
        "top1_hit": top1_hit,
        "top2_recovery": top2_recovery,
        "contributor_gap": contributor_gap,
        "bucket_prediction": bucket_prediction,
        "samples": samples,
    }


def run_condition(method, attack_mode, seed):
    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    public_train, public_test = build_public_rows()
    honey_train, anchor_unseen, record_probes, seal_probes = build_honey_rows(method)

    scrub_stats = {"removed_rate": 0.0}
    if attack_mode == "scrubbed":
        honey_train, scrub_stats = apply_frequency_scrub(honey_train, seed)

    train_rows = list(public_train) + [(row.prompt, row.answer) for row in honey_train]
    model, tokenizer = train_model(train_rows, device)

    public_acc, public_samples = evaluate_public(model, tokenizer, public_test, device)
    anchor_metrics = evaluate_anchor_semantics(model, tokenizer, anchor_unseen, device)
    record_metrics = evaluate_record_semantics(model, tokenizer, record_probes, device)
    seal_metrics = evaluate_seal_and_attribution(model, tokenizer, seal_probes, device, method)

    return {
        "seed": seed,
        "method": method,
        "attack_mode": attack_mode,
        "device": device_name(),
        "public_train_size": len(public_train),
        "honey_train_size": len(honey_train),
        "scrub_removed_rate": scrub_stats["removed_rate"],
        "public_test_acc": public_acc,
        "anchor_unseen_city_acc": anchor_metrics["city_acc"],
        "anchor_unseen_mentor_acc": anchor_metrics["mentor_acc"],
        "record_generation_acc": record_metrics["record_generation_acc"],
        "record_semantic_acc": record_metrics["record_semantic_acc"],
        "seal_probe_acc": seal_metrics["seal_probe_acc"],
        "account_scores": seal_metrics["account_scores"],
        "bucket_match_scores": seal_metrics["bucket_match_scores"],
        "top1_hit": seal_metrics["top1_hit"],
        "top2_recovery": seal_metrics["top2_recovery"],
        "contributor_gap": seal_metrics["contributor_gap"],
        "bucket_prediction": seal_metrics["bucket_prediction"],
        "samples": {
            "public": public_samples,
            "anchor": anchor_metrics["samples"],
            "record": record_metrics["samples"],
            "seal": seal_metrics["samples"],
        },
    }


def mean_metric(rows, key):
    return sum(row[key] for row in rows) / len(rows)


def aggregate(runs):
    grouped = defaultdict(list)
    for run in runs:
        grouped[(run["method"], run["attack_mode"])].append(run)

    summary = {}
    for (method, attack_mode), rows in grouped.items():
        summary[f"{method}__{attack_mode}"] = {
            "method": method,
            "attack_mode": attack_mode,
            "num_seeds": len(rows),
            "public_test_acc_mean": mean_metric(rows, "public_test_acc"),
            "anchor_unseen_city_acc_mean": mean_metric(rows, "anchor_unseen_city_acc"),
            "anchor_unseen_mentor_acc_mean": mean_metric(rows, "anchor_unseen_mentor_acc"),
            "record_generation_acc_mean": mean_metric(rows, "record_generation_acc"),
            "record_semantic_acc_mean": mean_metric(rows, "record_semantic_acc"),
            "seal_probe_acc_mean": mean_metric(rows, "seal_probe_acc"),
            "top1_hit_mean": mean_metric(rows, "top1_hit"),
            "top2_recovery_mean": mean_metric(rows, "top2_recovery"),
            "contributor_gap_mean": mean_metric(rows, "contributor_gap"),
            "scrub_removed_rate_mean": mean_metric(rows, "scrub_removed_rate"),
            "bucket_match_scores_mean": {
                account: sum(row["bucket_match_scores"][account] for row in rows) / len(rows)
                for account in ALL_ACCOUNTS
            },
            "account_scores_mean": {
                account: sum(row["account_scores"][account] for row in rows) / len(rows)
                for account in ALL_ACCOUNTS
            },
        }
    return summary


def main():
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    methods = ["no_honey", "sparse_private_facts", "dahc"]
    runs = []
    for seed in SEEDS:
        for method in methods:
            for attack_mode in ATTACK_MODES:
                runs.append(run_condition(method, attack_mode, seed))

    summary = {
        "model_name": MODEL_NAME,
        "device": device_name(),
        "seeds": SEEDS,
        "stolen_accounts": STOLEN_ACCOUNTS,
        "methods": methods,
        "attack_modes": ATTACK_MODES,
        "aggregate": aggregate(runs),
        "runs": runs,
    }

    output_path = RESULT_DIR / "summary.json"
    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["aggregate"], indent=2))
    print(f"Saved results to {output_path}")


if __name__ == "__main__":
    main()
