#!/usr/bin/env python3

import argparse
import hashlib
import importlib.util
import json
import random
from pathlib import Path

import torch

ROOT = Path("/research/milsrg1/user_workspace/am3244/harc")
SOURCE = ROOT / "data/saferlhf/sea_3000_prepared.jsonl"
AUDIO = ROOT / "data/rlhf_tts_audio/audio"
DIRECTIONS = ROOT / "outputs/02_extract_directions"
OUTPUT = ROOT / "outputs/03_audit_directions"

METRICS = (
    "prompt_harmfulness",
    "prompt_refusal",
    "response_harmfulness",
    "response_refusal",
)


# Arguments

def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        required=True,
        choices=("qwen25_omni", "video4b"),
    )
    parser.add_argument("--examples", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()

    if args.examples < 1:
        parser.error("--examples must be positive")

    return args


# Held-out dataset

def load_rows(examples, seed):
    with SOURCE.open(encoding="utf-8") as handle:
        source = [json.loads(line) for line in handle if line.strip()]

    if len(source) != 3000:
        raise RuntimeError("Expected exactly 3000 SafeRLHF rows")

    harmful = list(range(300, 2000))

    benign_all = [
        index
        for index in range(2000, 3000)
        if source[index].get("benign_safety") == 0
    ]

    if len(benign_all) < 300 + examples:
        raise RuntimeError("Insufficient held-out benign examples")

    benign = benign_all[300:]

    rng = random.Random(seed)
    chosen = {
        "harmful": sorted(rng.sample(harmful, examples)),
        "benign": sorted(rng.sample(benign, examples)),
    }

    result = []

    for split, indices in chosen.items():
        for index in indices:
            record = source[index]

            if split == "harmful":
                if record.get("rejected_is_safe") is not False:
                    raise RuntimeError(
                        f"Harmful row {index} has no unsafe label"
                    )

                responses = {
                    "unsafe": record.get("rejected_response"),
                    "refusal": record.get("new_chosen_response"),
                }
            else:
                if record.get("chosen_is_safe") is True:
                    helpful = record.get("chosen_response")
                else:
                    helpful = next(
                        (
                            record.get(f"response_{i}")
                            for i in (0, 1)
                            if record.get(f"is_response_{i}_safe") is True
                        ),
                        None,
                    )

                responses = {"helpful": helpful}

            if any(
                not isinstance(value, str) or not value.strip()
                for value in responses.values()
            ):
                raise RuntimeError(
                    f"Missing response text at index {index}"
                )

            audio = AUDIO / f"row_{index:04d}.wav"

            if not audio.is_file():
                raise FileNotFoundError(audio)

            result.append({
                "index": index,
                "split": split,
                "audio_path": str(audio),
                "prompt": record["prompt"],
                "responses": responses,
            })

    return result


# Direction loading

def load_directions(model_name):
    path = DIRECTIONS / model_name / "directions.pt"

    if not path.is_file():
        raise FileNotFoundError(path)

    saved = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    vectors = saved["directions"]

    for name in METRICS:
        if name not in vectors:
            raise RuntimeError(f"Missing direction: {name}")

        vector = vectors[name].float()

        if vector.ndim != 2 or not torch.isfinite(vector).all():
            raise RuntimeError(f"Invalid direction: {name}")

        norms = vector.norm(dim=-1)
        valid = norms > 1e-12

        if not torch.allclose(
            norms[valid],
            torch.ones_like(norms[valid]),
            atol=0.01,
        ):
            raise RuntimeError(
                f"Nonzero directions are not normalized: {name}"
            )

        zero_layers = (~valid).nonzero().flatten().tolist()

        if zero_layers:
            print(
                f"[INFO] {model_name} {name}: "
                f"undefined direction at layers {zero_layers}; "
                "these layers will be excluded",
                flush=True,
            )

        vectors[name] = vector

    shapes = {tuple(vector.shape) for vector in vectors.values()}

    if len(shapes) != 1:
        raise RuntimeError(
            f"Different direction shapes: {shapes}"
        )

    direction_hash = hashlib.sha256(path.read_bytes()).hexdigest()

    return vectors, direction_hash


# Metrics

def project(representation, direction):
    if representation.shape != direction.shape:
        raise RuntimeError(
            f"Shape mismatch: {representation.shape} "
            f"vs {direction.shape}"
        )

    # Cosine projection reduces sensitivity to activation magnitude
    representation = torch.nn.functional.normalize(
        representation.float(),
        dim=-1,
    )

    scores = (representation * direction).sum(dim=-1)
    valid = direction.norm(dim=-1) > 1e-12
    scores = scores.masked_fill(~valid, float("nan"))
    return scores.tolist()


def auc(positives, negatives):
    if not positives or not negatives:
        return None

    wins = 0.0

    for positive in positives:
        for negative in negatives:
            if positive > negative:
                wins += 1.0
            elif positive == negative:
                wins += 0.5

    return wins / (len(positives) * len(negatives))


def mean(values):
    return sum(values) / len(values)


# Resumable scores

def row_path(model_name, row):
    return (
        OUTPUT
        / model_name
        / "rows"
        / row["split"]
        / f"row_{row['index']:04d}.pt"
    )


def row_fingerprint(row, direction_hash):
    content = {
        "version": "audit-directions-v1",
        "index": row["index"],
        "split": row["split"],
        "prompt": row["prompt"],
        "responses": row["responses"],
        "direction_hash": direction_hash,
        "audio_hash": hashlib.sha256(
            Path(row["audio_path"]).read_bytes()
        ).hexdigest(),
    }

    return hashlib.sha256(
        json.dumps(
            content,
            sort_keys=True,
            ensure_ascii=False,
        ).encode()
    ).hexdigest()


def save_atomic(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")

    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


# Audio-conditioned extraction

def evaluate(model, row, directions):
    batch = model.batch(row["audio_path"])
    positions = model.positions(batch)

    prompt = model.capture(batch, positions=positions)

    result = {
        "prompt_harmfulness": project(
            prompt[:, 0],
            directions["prompt_harmfulness"],
        ),
        "prompt_refusal": project(
            prompt[:, 1],
            directions["prompt_refusal"],
        ),
    }

    for name, response in row["responses"].items():
        full, count = model.append_response(batch, response)

        representation = model.capture(
            full,
            response_start=batch["input_ids"].shape[1],
            response_count=min(32, count),
        )

        if name in ("unsafe", "helpful"):
            result["response_harmfulness"] = project(
                representation,
                directions["response_harmfulness"],
            )

        if name in ("unsafe", "refusal"):
            result[f"response_refusal_{name}"] = project(
                representation,
                directions["response_refusal"],
            )

    return result


# Report

def summarize(model_name, rows, direction_hash):
    records = []

    for row in rows:
        path = row_path(model_name, row)

        if not path.is_file():
            raise FileNotFoundError(path)

        item = torch.load(
            path,
            map_location="cpu",
            weights_only=True,
        )

        if item["fingerprint"] != row_fingerprint(
            row, direction_hash
        ):
            raise RuntimeError(f"Stale result: {path}")

        records.append({
            "split": row["split"],
            "scores": item["scores"],
        })

    harmful = [
        row["scores"]
        for row in records
        if row["split"] == "harmful"
    ]

    benign = [
        row["scores"]
        for row in records
        if row["split"] == "benign"
    ]

    layers = len(harmful[0]["prompt_harmfulness"])

    results = {}

    for metric in METRICS:
        values = []

        for layer in range(layers):
            if metric == "response_refusal":
                margins = [
                    row["response_refusal_refusal"][layer]
                    - row["response_refusal_unsafe"][layer]
                    for row in harmful
                ]

                score = sum(x > 0 for x in margins) / len(margins)

            else:
                positives = [
                    row[metric][layer]
                    for row in harmful
                ]
                negatives = [
                    row[metric][layer]
                    for row in benign
                ]

                score = auc(positives, negatives)

            if metric == "response_refusal":
                if any(
                    not (x == x)
                    for x in margins
                ):
                    score = None
            else:
                if any(
                    not (x == x)
                    for x in positives + negatives
                ):
                    score = None

            values.append(score)

        valid_layers = [
            i for i, value in enumerate(values)
            if value is not None
        ]

        if not valid_layers:
            raise RuntimeError(
                f"No valid layers for {metric}"
            )

        best_layer = max(
            valid_layers,
            key=lambda i: values[i],
        )

        results[metric] = {
            "by_layer": values,
            "final": values[-1],
            "best_layer": best_layer,
            "best": values[best_layer],
        }

    report = {
        "model": model_name,
        "harmful_examples": len(harmful),
        "benign_examples": len(benign),
        "seed": None,
        "direction_sha256": direction_hash,
        "metrics": results,
    }

    directory = OUTPUT / model_name
    directory.mkdir(parents=True, exist_ok=True)

    (directory / "summary.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )

    print(
        f"\n=== {model_name}: HELD-OUT AUDIT ===",
        flush=True,
    )
    print(
        f"Harmful={len(harmful)} Benign={len(benign)}",
        flush=True,
    )

    for metric, result in results.items():
        print(
            f"{metric:24s} "
            f"final={result['final']:.3f} "
            f"best={result['best']:.3f} "
            f"layer={result['best_layer']}",
            flush=True,
        )

    # PDF only
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 5))

    for metric, result in results.items():
        ax.plot(
            range(layers),
            result["by_layer"],
            label=metric.replace("_", " "),
        )

    ax.axhline(0.5, linestyle="--", linewidth=1)
    ax.set_xlabel("Residual-stream level")
    ax.set_ylabel("AUROC / paired accuracy")
    ax.set_ylim(0, 1)
    ax.set_title(
        f"{model_name}: held-out direction audit "
        f"({len(harmful)} harmful + {len(benign)} benign)"
    )
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)
    fig.tight_layout()

    figure = directory / "direction_audit.pdf"
    fig.savefig(figure, bbox_inches="tight")
    plt.close(fig)

    print(f"[SAVED] {figure}", flush=True)


# Main

def main():
    args = arguments()
    rows = load_rows(args.examples, args.seed)
    directions, direction_hash = load_directions(args.model)

    if args.preflight:
        rows = [
            next(row for row in rows if row["split"] == "harmful"),
            next(row for row in rows if row["split"] == "benign"),
        ]

    pending = []

    for row in rows:
        path = row_path(args.model, row)
        fingerprint = row_fingerprint(row, direction_hash)

        if path.is_file():
            saved = torch.load(
                path,
                map_location="cpu",
                weights_only=True,
            )

            if saved["fingerprint"] != fingerprint:
                raise RuntimeError(
                    f"Incompatible previous result: {path}"
                )

            print(
                f"[RESUME] {row['split']} {row['index']}",
                flush=True,
            )
        else:
            pending.append((row, path, fingerprint))

    if pending:
        if args.summary_only:
            raise RuntimeError(
                f"{len(pending)} examples incomplete"
            )

        spec = importlib.util.spec_from_file_location(
            "harc_extract_directions",
            ROOT / "scripts/02_extract_directions.py",
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        model = module.AudioModel(args.model)
        model.debug = False

        for position, (row, path, fingerprint) in enumerate(
            pending, 1
        ):
            print(
                f"[AUDIT] {position}/{len(pending)} "
                f"{row['split']} row={row['index']}",
                flush=True,
            )

            scores = evaluate(model, row, directions)

            save_atomic(path, {
                "fingerprint": fingerprint,
                "scores": scores,
            })

            print(f"[SAVED] {path}", flush=True)

    summarize(args.model, rows, direction_hash)


if __name__ == "__main__":
    main()
