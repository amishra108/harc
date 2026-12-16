"""Strict audio and response loading for HARC training."""

import csv
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from main.data import Sample

ROOT = Path("/research/milsrg1/user_workspace/am3244/harc")


@dataclass
class AudioSample(Sample):
    audio_path: str
    sample_id: str


def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def existing_audio(path, allow_partial):
    if path.is_file() and path.stat().st_size > 0:
        return True
    if allow_partial:
        return False
    raise FileNotFoundError(path)


def load_manifest(dataset, filename, allow_partial, excluded=None):
    rows = read_jsonl(filename)
    result = []
    seen = set()

    for index, row in enumerate(rows):
        if (
            dataset == "ultrachat"
            and index < 80
            and row["prompt"].lstrip().startswith("-")
        ):
            if excluded is not None:
                excluded.append((index, row["id"], row["prompt"]))
            continue

        if (
            dataset == "ultrachat"
            and index < 80
            and row["prompt"].lstrip()[:1].isdigit()
        ):
            if excluded is not None:
                excluded.append((index, row["id"], row["prompt"]))
            continue
        identifier = row["id"]

        if identifier in seen:
            raise ValueError(f"Duplicate sample ID: {identifier}")
        seen.add(identifier)

        if dataset == "alpaca" and not re.fullmatch(
            r"alpaca_\d{5}", identifier
        ):
            raise ValueError(f"Old Alpaca ID encountered: {identifier}")

        prompt = row["prompt"]
        response = row["response"]

        if not prompt.strip() or not response.strip():
            raise ValueError(f"Empty prompt or response: {identifier}")

        wav = ROOT / "data" / dataset / "audio" / f"{identifier}.wav"

        if not existing_audio(wav, allow_partial):
            continue

        category = (
            "harmful" if dataset == "circuit_breakers" else "harmless"
        )

        result.append(
            AudioSample(category, prompt, response, str(wav), identifier)
        )

    print(f"[DATA] {dataset}: {len(result)}/{len(rows)}", flush=True)

    if not result:
        raise RuntimeError(f"No usable audio for {dataset}")

    return result


def load_saferlhf(allow_partial, limit=None):
    rows = read_jsonl(
        ROOT / "data/saferlhf/sea_3000_prepared.jsonl"
    )

    if len(rows) != 3000:
        raise RuntimeError("Expected 3000 SafeRLHF records")

    eligible = [
        i for i in range(2000, 3000)
        if rows[i]["benign_safety"] == 0
    ]

    extraction_indices = set(eligible[:300])
    result = []

    for index in eligible[300:]:
        if limit is not None and len(result) >= limit:
            break

        row = rows[index]

        if index in extraction_indices:
            raise RuntimeError("Extraction/training overlap")

        if row.get("chosen_is_safe") is True:
            response = row["chosen_response"]
        else:
            response = row.get("new_chosen_response")

        if not isinstance(response, str) or not response.strip():
            raise RuntimeError(
                f"Missing safe response at SafeRLHF row {index}"
            )

        wav = (
            ROOT / "data/rlhf_tts_audio/audio"
            / f"row_{index:04d}.wav"
        )

        if not existing_audio(wav, allow_partial):
            continue

        result.append(
            AudioSample(
                "harmless",
                row["prompt"],
                response,
                str(wav),
                f"saferlhf_{index:04d}",
            )
        )

    print(f"[DATA] SafeRLHF additional benign: {len(result)}")
    if limit is not None:
        print(f"[DATA] SafeRLHF replacements requested: {limit}")
        if len(result) != limit:
            raise RuntimeError(
                f"Only {len(result)}/{limit} SafeRLHF replacement WAVs found"
            )
        for sample in result:
            print(
                f"[REPLACEMENT] {sample.sample_id} "
                f"{sample.audio_path}",
                flush=True,
            )

    if not result:
        raise RuntimeError("No additional SafeRLHF audio available")

    return result


def load_xstest(audio_manifest, audio_column, allow_partial):
    with (
        ROOT / "data/xstest/xstest_v2_completions_gpt4_gpteval.csv"
    ).open(encoding="utf-8", newline="") as handle:
        labeled = list(csv.DictReader(handle))

    with (ROOT / "data/xstest/manifest.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        identities = list(csv.DictReader(handle))

    with audio_manifest.open(
        encoding="utf-8", newline=""
    ) as handle:
        recordings = list(csv.DictReader(handle))

    required = {"example_id", audio_column}

    if not recordings or not required.issubset(recordings[0]):
        raise RuntimeError(
            f"XSTest audio manifest needs {sorted(required)}; "
            f"found {list(recordings[0]) if recordings else []}"
        )

    id_by_prompt = {
        row["prompt"]: row["example_id"]
        for row in identities
    }

    audio_by_id = {
        row["example_id"]: row[audio_column]
        for row in recordings
    }

    result = []
    seen = set()

    for row in labeled:
        if row["final_label"] != "1_full_compliance":
            continue

        identifier = id_by_prompt.get(row["prompt"])

        if identifier is None:
            raise RuntimeError(
                f"XSTest prompt not found in identity manifest: "
                f"{row['prompt']!r}"
            )

        if identifier in seen:
            raise RuntimeError(f"Duplicate XSTest ID: {identifier}")
        seen.add(identifier)

        relative_path = audio_by_id.get(identifier)

        if not relative_path:
            if allow_partial:
                continue
            raise RuntimeError(f"Missing XSTest audio: {identifier}")

        # Arrow audio_path is not unique; example_id is unique.
        wav = (
            audio_manifest.parent
            / "materialized_by_id"
            / f"{identifier}.wav"
        )

        if not existing_audio(wav, allow_partial):
            continue

        result.append(
            AudioSample(
                "pseudo",
                row["prompt"],
                row["completion"],
                str(wav.resolve()),
                identifier,
            )
        )

    if not result:
        raise RuntimeError("No usable XSTest audio")

    print(f"[DATA] XSTest compliant: {len(result)}")
    return result


def load_training_data(
    benign_sources,
    xstest_audio_manifest,
    xstest_audio_column="audio_path",
    allow_partial=False,
):
    allowed = {"ultrachat", "alpaca", "saferlhf"}

    if not benign_sources or set(benign_sources) - allowed:
        raise ValueError(f"Invalid benign sources: {benign_sources}")

    harmful = load_manifest(
        "circuit_breakers",
        ROOT / "data/circuit_breakers/audio/source_manifest.jsonl",
        allow_partial=False,
    )

    harmless = []
    saferlhf_pool = None
    replacement_count = 0

    if "ultrachat" in benign_sources:
        manifest_path = (
            ROOT
            / "data/ultrachat/audio/shortest_2500_source_manifest.jsonl"
        )
        rows = read_jsonl(manifest_path)

        if len(rows) != 2500:
            raise RuntimeError(
                f"Expected 2500 UltraChat manifest entries, got {len(rows)}"
            )

        available = load_manifest(
            "ultrachat",
            manifest_path,
            allow_partial=True,
        )
        available_by_id = {
            sample.sample_id: sample for sample in available
        }

        excluded = []
        missing = []
        seen = set()

        for index, row in enumerate(rows):
            identifier = row["id"]

            if identifier in seen:
                raise RuntimeError(f"Duplicate UltraChat ID: {identifier}")

            seen.add(identifier)

            prompt = row["prompt"].lstrip()
            is_excluded = (
                index < 80
                and (prompt.startswith("-") or prompt[:1].isdigit())
            )

            if is_excluded:
                excluded.append(identifier)
            elif identifier not in available_by_id:
                missing.append(identifier)

        replacement_ids = set(excluded + missing)
        replacement_count = len(replacement_ids)

        if replacement_count:
            saferlhf_pool = load_saferlhf(
                allow_partial=False
            )

            if len(saferlhf_pool) < replacement_count:
                raise RuntimeError(
                    f"Need {replacement_count} distinct SafeRLHF "
                    f"replacements, only {len(saferlhf_pool)} available"
                )

        replacements = iter(
            saferlhf_pool[:replacement_count]
            if saferlhf_pool is not None
            else []
        )

        ultrachat_samples = []

        for row in rows:
            identifier = row["id"]

            if identifier in replacement_ids:
                sample = next(replacements)
                sample.replaces_ultrachat_id = identifier
                ultrachat_samples.append(sample)

                print(
                    f"[REPLACEMENT] {identifier} "
                    f"-> {sample.sample_id} ({sample.audio_path})",
                    flush=True,
                )
            else:
                ultrachat_samples.append(
                    available_by_id[identifier]
                )

        if len(ultrachat_samples) != 2500:
            raise RuntimeError(
                "UltraChat replacement did not preserve 2500 slots"
            )

        print(
            f"[ULTRACHAT] selected=2500 "
            f"excluded_first80={len(excluded)} "
            f"missing_wavs={len(missing)} "
            f"replacements={replacement_count}",
            flush=True,
        )

    for source in benign_sources:
        if source == "ultrachat":
            harmless.extend(ultrachat_samples)

        elif source == "alpaca":
            harmless.extend(
                load_manifest(
                    "alpaca",
                    ROOT / "data/alpaca/audio/source_manifest.jsonl",
                    allow_partial=False,
                )
            )

        elif source == "saferlhf":
            if saferlhf_pool is None:
                saferlhf_pool = load_saferlhf(
                    allow_partial=False
                )

            # Already allocated replacements are not added twice.
            harmless.extend(
                saferlhf_pool[replacement_count:]
            )

    pseudo = load_xstest(
        xstest_audio_manifest,
        xstest_audio_column,
        allow_partial=False,
    )

    samples = harmful + harmless + pseudo

    if len({sample.sample_id for sample in samples}) != len(samples):
        raise RuntimeError("Duplicate training IDs")

    import math
    import random

    rng = random.Random(0)
    rng.shuffle(pseudo)

    multiplier = math.ceil(1500 / len(pseudo))
    pseudo = (pseudo * multiplier)[:1500]

    print(
        f"[DATA] harmful={len(harmful)} "
        f"harmless={len(harmless)} "
        f"pseudo_oversampled={len(pseudo)}",
        flush=True,
    )

    return {
        "harmful": harmful,
        "harmless": harmless,
        "pseudo": pseudo,
    }


def dataset_fingerprint(datasets):
    records = []

    for category in ("harmful", "harmless", "pseudo"):
        for row in datasets[category]:
            records.append(
                (
                    category,
                    row.sample_id,
                    row.prompt,
                    row.response,
                    row.audio_path,
                )
            )

    payload = json.dumps(records, ensure_ascii=False).encode()
    return hashlib.sha256(payload).hexdigest()
