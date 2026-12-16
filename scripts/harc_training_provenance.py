"""Immutable HARC training data and configuration provenance."""

import hashlib
import json
import os
from collections import Counter
from pathlib import Path

ROOT = Path("/research/milsrg1/user_workspace/am3244/harc")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def training_settings(args):
    excluded = {"resume", "out_dir", "preflight", "data_only", "stop_after_step"}
    return {
        k: (
            str(v) if isinstance(v, Path)
            else list(v) if isinstance(v, tuple)
            else v
        )
        for k, v in vars(args).items()
        if k not in excluded
    }


def provenance(args, datasets, direction_path):
    sources = {
        "circuit_breakers": ROOT / "data/circuit_breakers/audio/source_manifest.jsonl",
        "ultrachat": ROOT / "data/ultrachat/audio/shortest_2500_source_manifest.jsonl",
        "alpaca": ROOT / "data/alpaca/audio/source_manifest.jsonl",
        "saferlhf": ROOT / "data/saferlhf/sea_3000_prepared.jsonl",
        "xstest_labels": ROOT / "data/xstest/xstest_v2_completions_gpt4_gpteval.csv",
        "xstest_identity": ROOT / "data/xstest/manifest.csv",
        "xstest_audio": args.xstest_audio_manifest,
        "direction_manifest": ROOT / "outputs/02.5_extract_directions/input_manifest.jsonl",
        "direction_metadata": ROOT / "outputs/02.5_extract_directions/manifest_metadata.json",
        "initial_directions": direction_path,
        "trainer": ROOT / "scripts/04_train_harc_audio.py",
        "loader": ROOT / "scripts/harc_audio_data.py",
        "extraction": ROOT / "scripts/02.5_extract_directions.py",
        "microsoft_losses": ROOT / "external/HARC/main/losses.py",
        "microsoft_layers": ROOT / "external/HARC/main/layers.py",
    }

    source_records = {}

    for name, path in sources.items():
        if name in ("ultrachat", "alpaca") and name not in args.benign_sources:
            continue

        if not Path(path).is_file():
            raise FileNotFoundError(
                f"Missing provenance source {name}: {path}"
            )

        source_records[name] = {
            "path": str(Path(path).resolve()),
            "sha256": digest(path),
        }

    if len(datasets["harmful"]) != 4594:
        raise RuntimeError("Expected 4594 Circuit Breakers examples")

    if len(datasets["pseudo"]) != 1500:
        raise RuntimeError("Expected 1500 oversampled XSTest examples")

    rows = []
    identities = Counter()
    audio_hashes = {}

    for category in ("harmful", "harmless", "pseudo"):
        for sample in datasets[category]:
            audio = Path(sample.audio_path).resolve()

            if not audio.is_file() or not audio.stat().st_size:
                raise FileNotFoundError(audio)

            if audio not in audio_hashes:
                audio_hashes[audio] = digest(audio)

            identities[(category, sample.sample_id)] += 1

            rows.append({
                "category": category,
                "id": sample.sample_id,
                "prompt": sample.prompt,
                "response": sample.response,
                "audio_path": str(audio),
                "audio_sha256": audio_hashes[audio],
                "replaces_ultrachat_id": getattr(
                    sample, "replaces_ultrachat_id", None
                ),
            })

    duplicates = [
        (key, count)
        for key, count in identities.items()
        if count != 1 and key[0] != "pseudo"
    ]

    if duplicates:
        raise RuntimeError(
            f"Duplicate training IDs: {duplicates[:5]}"
        )

    manifest = {
        "version": "harc-training-provenance-v1",
        "settings": training_settings(args),
        "source_files": source_records,
        "counts": {
            category: len(datasets[category])
            for category in ("harmful", "harmless", "pseudo")
        },
        "rows": rows,
    }

    canonical = json.dumps(
        manifest,
        sort_keys=True,
        ensure_ascii=False,
    )

    fingerprint = hashlib.sha256(
        canonical.encode()
    ).hexdigest()

    output = args.out_dir / "training_provenance.json"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if output.exists():
        if json.loads(output.read_text()) != manifest:
            raise RuntimeError(
                f"Dataset, source code, or settings changed: {output}"
            )
    else:
        temporary = output.with_name(
            f".{output.name}.{os.getpid()}.tmp"
        )

        try:
            temporary.write_text(
                json.dumps(
                    manifest,
                    indent=2,
                    ensure_ascii=False,
                ) + "\n"
            )
            os.replace(temporary, output)
        finally:
            temporary.unlink(missing_ok=True)

    print(
        f"[PROVENANCE] SHA256={fingerprint} "
        f"counts={manifest['counts']} "
        f"unique_wavs={len(audio_hashes)}",
        flush=True,
    )

    return fingerprint
