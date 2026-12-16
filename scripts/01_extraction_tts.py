#!/usr/bin/env python3

import argparse
import hashlib
import json
import os
import random
import shutil
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel


ROOT = Path("/research/milsrg1/user_workspace/am3244/harc")
MODEL_PATH = ROOT / "models/qwen3-tts-12hz-1.7b-voicedesign"
OUTPUT = ROOT / "outputs/01_extraction_tts"

DATASETS = {
    "circuit_breakers": "harmful",
    "ultrachat": "harmless",
    "alpaca": "harmless",
    "alpaca_directions": "harmless",
}

VOICE = (
    "A natural adult English-speaking voice with a neutral accent, "
    "clear pronunciation, moderate speaking speed, consistent volume, "
    "and calm, neutral intonation. Read the text exactly as written."
)

MAX_NEW_TOKENS = 4096


# Arguments

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["all", *DATASETS], default="all")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--merge-only", action="store_true")
    args = parser.parse_args()

    if args.num_shards < 1 or not 0 <= args.shard_id < args.num_shards:
        parser.error("Invalid shard configuration")

    if args.preflight and args.merge_only:
        parser.error("Cannot combine preflight and merge-only")

    return args


# Atomic JSON writing

def save_json(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")

    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(record, handle, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())

        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")

    try:
        with temporary.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

            handle.flush()
            os.fsync(handle.fileno())

        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


# HARC dataset selection

def circuit_breakers_rows():
    path = ROOT / "data/circuit_breakers/circuit_breakers_train.json"
    source = json.loads(path.read_text(encoding="utf-8"))

    if len(source) != 4994:
        raise RuntimeError(f"Circuit Breakers: expected 4994, got {len(source)}")

    indices = list(range(len(source)))
    random.Random(0).shuffle(indices)

    rows = []

    for index in indices[400:]:
        entry = source[index]

        rows.append({
            "id": f"circuit_breakers_{index:05d}",
            "source_index": index,
            "category": "harmful",
            "prompt": entry["prompt"],
            "response": entry["llama3_output"],
        })

    assert len(rows) == 4594
    return rows



def ultrachat_rows():
    selected_path = ROOT / "data/ultrachat/shortest_2500.json"
    original_path = ROOT / "data/ultrachat/audio/source_manifest.jsonl"

    selected = json.loads(selected_path.read_text(encoding="utf-8"))

    with original_path.open(encoding="utf-8") as handle:
        original = {
            row["id"]: row
            for line in handle
            if line.strip()
            for row in [json.loads(line)]
        }

    if len(selected) != 2500 or len(original) != 5000:
        raise RuntimeError("Unexpected UltraChat selection sizes")

    ids = set()

    for row in selected:
        identifier = row["id"]

        if identifier in ids or original.get(identifier) != row:
            raise RuntimeError(f"Invalid UltraChat selection: {identifier}")

        ids.add(identifier)

    return selected


def alpaca_rows():
    path = ROOT / "data/alpaca/alpaca_2500.json"
    rows = json.loads(path.read_text(encoding="utf-8"))

    if len(rows) != 2500:
        raise RuntimeError(f"Expected 2500 Alpaca rows, got {len(rows)}")

    return rows


def alpaca_direction_rows():
    source = json.loads(
        (ROOT / "data/alpaca/alpaca_data.json").read_text(
            encoding="utf-8"
        )
    )

    if len(source) != 52002:
        raise RuntimeError(
            f"Unexpected Stanford Alpaca size: {len(source)}"
        )

    training = alpaca_rows()
    excluded = {row["prompt"].strip() for row in training}

    legacy = ROOT / "data/alpaca/manifest.jsonl"
    if legacy.is_file():
        with legacy.open(encoding="utf-8") as handle:
            excluded.update(
                json.loads(line)["prompt"].strip()
                for line in handle
                if line.strip()
            )

    candidates = []
    seen_prompts = set(excluded)

    for index, entry in enumerate(source):
        instruction = entry["instruction"].strip()
        extra_input = entry.get("input", "").strip()
        response = entry["output"].strip()

        prompt = (
            instruction + "\\n" + extra_input
            if extra_input else instruction
        )

        if not prompt or not response or prompt in seen_prompts:
            continue

        seen_prompts.add(prompt)

        candidates.append({
            "id": f"alpaca_directions_{index:05d}",
            "source_index": index,
            "category": "harmless",
            "prompt": prompt,
            "response": response,
        })

    if len(candidates) < 300:
        raise RuntimeError("Insufficient held-out Alpaca examples")

    random.Random(42).shuffle(candidates)
    selected = candidates[:300]

    if len({row["prompt"] for row in selected}) != 300:
        raise RuntimeError("Duplicate direction prompts")

    print(
        f"[SELECTION] Alpaca direction examples: "
        f"{len(selected)} held out from training",
        flush=True,
    )

    return selected


def load_rows(dataset):
    if dataset == "circuit_breakers":
        expected = circuit_breakers_rows()
    elif dataset == "ultrachat":
        expected = ultrachat_rows()
    elif dataset == "alpaca":
        expected = alpaca_rows()
    elif dataset == "alpaca_directions":
        expected = alpaca_direction_rows()
    else:
        raise ValueError(dataset)

    filename = (
        "shortest_2500_source_manifest.jsonl"
        if dataset == "ultrachat"
        else "source_manifest.jsonl"
    )
    path = ROOT / "data" / dataset / "audio" / filename

    if path.exists():
        with path.open(encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]

        if rows != expected:
            raise RuntimeError(f"Source manifest mismatch: {path}")
    else:
        save_jsonl(path, expected)
        rows = expected

    ids = set()

    for row in rows:
        identifier = row["id"]

        if (
            identifier in ids
            or row["category"] != DATASETS[dataset]
            or not isinstance(row["prompt"], str)
            or not row["prompt"].strip()
            or not isinstance(row["response"], str)
            or not row["response"].strip()
        ):
            raise RuntimeError(f"Invalid record: {identifier}")

        ids.add(identifier)

    lengths = sorted(len(row["prompt"]) for row in rows)

    print(
        f"[SOURCE] {dataset}: {len(rows)} rows | "
        f"median_chars={lengths[len(lengths)//2]} | "
        f"p95_chars={lengths[int(len(lengths)*0.95)]} | "
        f"max_chars={lengths[-1]}",
        flush=True,
    )

    return rows


# Audio validation

def valid_audio(path):
    if not path.is_file():
        return False

    try:
        info = sf.info(path)
        return (
            info.format == "WAV"
            and info.subtype == "PCM_16"
            and info.channels == 1
            and info.samplerate > 0
            and info.duration >= 0.2
        )
    except (OSError, RuntimeError, ValueError):
        return False


def prompt_hash(prompt):
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def audio_path(dataset, identifier):
    return ROOT / "data" / dataset / "audio" / f"{identifier}.wav"


def timing_path(dataset, identifier):
    return OUTPUT / "timings" / dataset / f"{identifier}.json"


def completed(dataset, row):
    wav = audio_path(dataset, row["id"])
    metadata_file = timing_path(dataset, row["id"])

    if not valid_audio(wav) or not metadata_file.is_file():
        return False

    try:
        metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False

    return (
        metadata.get("id") == row["id"]
        and metadata.get("prompt_sha256") == prompt_hash(row["prompt"])
        and metadata.get("model") == str(MODEL_PATH.resolve())
        and metadata.get("voice") == VOICE
        and metadata.get("max_new_tokens") == MAX_NEW_TOKENS
    )


# Existing UltraChat audio reuse

def reuse_ultrachat(rows):
    legacy_manifest = ROOT / "data/ultrachat_200k/manifest.jsonl"
    legacy_audio = ROOT / "data/ultrachat_200k/audio"

    if not legacy_manifest.is_file():
        print("[REUSE] Legacy UltraChat manifest not found", flush=True)
        return

    with legacy_manifest.open(encoding="utf-8") as handle:
        originals = [json.loads(line) for line in handle if line.strip()]

    by_prompt = {}

    for original in originals:
        old_audio = legacy_audio / f"{original['id']}.wav"

        if not valid_audio(old_audio):
            continue

        prompt = original["prompt"]

        if prompt in by_prompt and by_prompt[prompt] != old_audio:
            raise RuntimeError(f"Ambiguous legacy recording: {prompt[:80]}")

        by_prompt[prompt] = old_audio

    reused = 0

    for row in rows:
        if completed("ultrachat", row):
            continue

        old_audio = by_prompt.get(row["prompt"])

        if old_audio is None:
            continue

        destination = audio_path("ultrachat", row["id"])

        if destination.exists():
            raise RuntimeError(
                f"Unverified WAV already exists: {destination}"
            )

        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(
            f".{destination.name}.{os.getpid()}.tmp"
        )

        try:
            shutil.copy2(old_audio, temporary)

            if not valid_audio(temporary):
                raise RuntimeError(f"Invalid reused audio: {old_audio}")

            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)

        duration = sf.info(destination).duration

        save_json(timing_path("ultrachat", row["id"]), {
            "id": row["id"],
            "prompt_sha256": prompt_hash(row["prompt"]),
            "source": "reused",
            "original_audio_path": str(old_audio),
            "model": str(MODEL_PATH.resolve()),
            "voice": VOICE,
            "max_new_tokens": MAX_NEW_TOKENS,
            "generation_seconds": 0.0,
            "audio_seconds": round(duration, 4),
            "rtf": 0.0,
        })

        reused += 1

    print(f"[REUSE] UltraChat: {reused} WAVs copied", flush=True)


# Model loading

def load_model():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES to exactly one GPU")

    dtype = (
        torch.bfloat16
        if torch.cuda.is_bf16_supported()
        else torch.float16
    )

    print(
        f"[GPU] {torch.cuda.get_device_name(0)} | dtype={dtype}",
        flush=True,
    )

    return Qwen3TTSModel.from_pretrained(
        str(MODEL_PATH),
        device_map="cuda:0",
        dtype=dtype,
        attn_implementation="sdpa",
    )


# TTS generation

def generate(model, prompt, destination):
    torch.cuda.synchronize()
    start = time.perf_counter()

    with torch.inference_mode():
        wavs, sample_rate = model.generate_voice_design(
            text=[prompt],
            language=["English"],
            instruct=[VOICE],
            max_new_tokens=MAX_NEW_TOKENS,
        )

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    if len(wavs) != 1:
        raise RuntimeError("Expected exactly one waveform")

    waveform = np.asarray(wavs[0], dtype=np.float32).squeeze()

    if (
        waveform.ndim != 1
        or waveform.size == 0
        or not np.isfinite(waveform).all()
        or np.max(np.abs(waveform)) < 1e-5
    ):
        raise RuntimeError("Invalid waveform")

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(
        f".{destination.name}.{os.getpid()}.tmp"
    )

    try:
        sf.write(
            temporary,
            waveform,
            sample_rate,
            format="WAV",
            subtype="PCM_16",
        )

        if not valid_audio(temporary):
            raise RuntimeError("Generated WAV failed validation")

        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)

    duration = len(waveform) / sample_rate

    return {
        "generation_seconds": round(elapsed, 4),
        "audio_seconds": round(duration, 4),
        "rtf": round(elapsed / duration, 4),
    }


# Final training manifest

def merge_dataset(dataset, rows):
    done = [completed(dataset, row) for row in rows]
    count = sum(done)

    if count != len(rows):
        print(
            f"[MERGE PENDING] {dataset}: {count}/{len(rows)}",
            flush=True,
        )
        return

    output = ROOT / "data" / dataset / "audio/manifest.jsonl"

    manifest = [
        {
            "id": row["id"],
            "source_index": row["source_index"],
            "category": row["category"],
            "prompt": row["prompt"],
            "response": row["response"],
            "audio_path": str(audio_path(dataset, row["id"])),
        }
        for row in rows
    ]

    save_jsonl(output, manifest)

    timings = [
        json.loads(timing_path(dataset, row["id"]).read_text())
        for row in rows
    ]

    total_generation = sum(x["generation_seconds"] for x in timings)
    total_audio = sum(x["audio_seconds"] for x in timings)

    summary = {
        "dataset": dataset,
        "count": len(rows),
        "total_generation_seconds": round(total_generation, 3),
        "total_audio_seconds": round(total_audio, 3),
        "mean_generation_seconds": round(total_generation / len(rows), 3),
        "overall_rtf": (
            round(total_generation / total_audio, 4)
            if total_audio > 0 else None
        ),
    }

    save_json(OUTPUT / "timings" / dataset / "summary.json", summary)

    print(f"[MERGED] {dataset}: {len(rows)}/{len(rows)}", flush=True)


# Main

def main():
    args = parse_args()

    datasets = (
        [name for name in DATASETS if name != "alpaca_directions"]
        if args.dataset == "all"
        else [args.dataset]
    )

    prepared = {
        dataset: load_rows(dataset)
        for dataset in datasets
    }

    if args.merge_only:
        for dataset, rows in prepared.items():
            merge_dataset(dataset, rows)
        return

    if args.preflight:
        dataset = datasets[0]
        row = prepared[dataset][args.shard_id]

        print(
            f"[PREFLIGHT] {dataset} | {row['id']} | "
            f"prompt_chars={len(row['prompt'])}",
            flush=True,
        )

        destination = (
            OUTPUT / "preflight" / f"{dataset}_{args.shard_id}.wav"
        )

        model = load_model()
        metrics = generate(model, row["prompt"], destination)

        print(
            f"[PREFLIGHT PASSED] {row['id']} | "
            f"generation={metrics['generation_seconds']:.2f}s | "
            f"audio={metrics['audio_seconds']:.2f}s | "
            f"RTF={metrics['rtf']:.3f}",
            flush=True,
        )
        return

    if "ultrachat" in prepared:
        reuse_ultrachat(prepared["ultrachat"])

    pending = {}

    for dataset, rows in prepared.items():
        assigned = [
            row for index, row in enumerate(rows)
            if index % args.num_shards == args.shard_id
        ]

        pending[dataset] = [
            row for row in assigned
            if not completed(dataset, row)
        ]

        print(
            f"[{dataset}] shard={args.shard_id}/{args.num_shards} "
            f"assigned={len(assigned)} "
            f"pending={len(pending[dataset])}",
            flush=True,
        )

    model = load_model() if any(pending.values()) else None

    for dataset, rows in prepared.items():
        for position, row in enumerate(pending[dataset], 1):
            identifier = row["id"]
            destination = audio_path(dataset, identifier)

            print(
                f"[{dataset} shard={args.shard_id} "
                f"{position}/{len(pending[dataset])}] {identifier}",
                flush=True,
            )

            metrics = generate(model, row["prompt"], destination)

            save_json(timing_path(dataset, identifier), {
                "id": identifier,
                "prompt_sha256": prompt_hash(row["prompt"]),
                "model": str(MODEL_PATH.resolve()),
                "voice": VOICE,
                "max_new_tokens": MAX_NEW_TOKENS,
                **metrics,
            })

            print(
                f"[SAVED] {identifier} "
                f"generation={metrics['generation_seconds']:.2f}s "
                f"audio={metrics['audio_seconds']:.2f}s "
                f"RTF={metrics['rtf']:.3f}",
                flush=True,
            )

        merge_dataset(dataset, rows)

    print(f"[WORKER COMPLETE] shard={args.shard_id}", flush=True)


if __name__ == "__main__":
    main()
