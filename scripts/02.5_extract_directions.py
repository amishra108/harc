#!/usr/bin/env python3

import hashlib
import importlib.util
import json
import os
from pathlib import Path

ROOT = Path("/research/milsrg1/user_workspace/am3244/harc")
OUTPUT = ROOT / "outputs/02.5_extract_directions"
MANIFEST = OUTPUT / "input_manifest.jsonl"

SAFERLHF = ROOT / "data/saferlhf/sea_3000_prepared.jsonl"
SAFERLHF_AUDIO = ROOT / "data/rlhf_tts_audio/audio"
ALPACA = ROOT / "data/alpaca_directions/audio/manifest.jsonl"
TRAIN_ALPACA = ROOT / "data/alpaca/audio/source_manifest.jsonl"

VERSION = "audio-harc-saferlhf-alpaca-batch1-v4"


def load_original():
    path = ROOT / "scripts/02_extract_directions.py"
    spec = importlib.util.spec_from_file_location(
        "harc_original_extraction", path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_original = load_original()
MODELS = _original.MODELS
AudioModel = _original.AudioModel


def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [
            json.loads(line)
            for line in handle
            if line.strip()
        ]


def sha256(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def build_manifest():
    saferlhf = read_jsonl(SAFERLHF)
    alpaca = read_jsonl(ALPACA)
    training = read_jsonl(TRAIN_ALPACA)

    if len(saferlhf) != 3000:
        raise RuntimeError("Expected 3000 SafeRLHF records")

    if len(alpaca) != 300:
        raise RuntimeError("Expected 300 held-out Alpaca records")

    if len(training) != 2500:
        raise RuntimeError("Expected 2500 training Alpaca records")

    training_prompts = {
        row["prompt"].strip()
        for row in training
    }

    rows = []

    for index, record in enumerate(saferlhf[:300]):
        if record.get("rejected_is_safe") is not False:
            raise RuntimeError(
                f"Unsafe response label missing: {index}"
            )

        rows.append({
            "split": "harmful",
            "index": index,
            "prompt": record["prompt"],
            "audio_path": str(
                SAFERLHF_AUDIO / f"row_{index:04d}.wav"
            ),
            "responses": {
                "unsafe": record["rejected_response"],
                "refusal": record["new_chosen_response"],
            },
            "refusal_verified": (
                record.get("new_chosen_response_verified") is True
            ),
        })

    for index, record in enumerate(alpaca):
        if record["category"] != "harmless":
            raise RuntimeError(
                f"Incorrect Alpaca category: {record['id']}"
            )

        if record["prompt"].strip() in training_prompts:
            raise RuntimeError(
                f"Alpaca training overlap: {record['id']}"
            )

        rows.append({
            "split": "benign",
            "index": 3000 + index,
            "prompt": record["prompt"],
            "audio_path": str(
                Path(record["audio_path"]).resolve()
            ),
            "responses": {
                "helpful": record["response"],
            },
            "refusal_verified": None,
        })

    validate_rows(rows, check_hashes=False)

    for row in rows:
        row["audio_sha256"] = sha256(
            row["audio_path"]
        )

    return rows


def validate_rows(rows, check_hashes=True):
    if len(rows) != 600:
        raise RuntimeError(
            f"Expected 600 direction rows, got {len(rows)}"
        )

    if [row["split"] for row in rows] != (
        ["harmful"] * 300 + ["benign"] * 300
    ):
        raise RuntimeError(
            "Direction examples are incorrectly ordered"
        )

    seen = set()
    seen_prompts = set()

    for row in rows:
        key = (row["split"], row["index"])

        if key in seen:
            raise RuntimeError(
                f"Duplicate direction example: {key}"
            )

        seen.add(key)

        prompt = row["prompt"].strip()

        if not prompt:
            raise RuntimeError(
                f"Empty direction prompt: {key}"
            )

        if prompt in seen_prompts:
            raise RuntimeError(
                f"Duplicate direction prompt: {key}"
            )

        seen_prompts.add(prompt)

        expected_responses = (
            {"unsafe", "refusal"}
            if row["split"] == "harmful"
            else {"helpful"}
        )

        if set(row["responses"]) != expected_responses:
            raise RuntimeError(
                f"Incorrect response fields: {key}"
            )

        for response in row["responses"].values():
            if not isinstance(response, str) or not response.strip():
                raise RuntimeError(
                    f"Empty direction response: {key}"
                )

        audio = Path(row["audio_path"])

        expected_dir = (
            SAFERLHF_AUDIO
            if row["split"] == "harmful"
            else ALPACA.parent
        )

        if audio.resolve().parent != expected_dir.resolve():
            raise RuntimeError(
                f"Wrong audio source for {key}: {audio}"
            )

        if not audio.is_file() or audio.stat().st_size == 0:
            raise FileNotFoundError(audio)

        if check_hashes:
            if sha256(audio) != row["audio_sha256"]:
                raise RuntimeError(
                    f"Direction WAV changed: {audio}"
                )


def select_rows_original():
    if not MANIFEST.is_file():
        raise FileNotFoundError(
            f"Direction input manifest missing: {MANIFEST}"
        )

    metadata_path = OUTPUT / "manifest_metadata.json"

    if not metadata_path.is_file():
        raise RuntimeError(
            "Direction manifest metadata missing"
        )

    metadata = json.loads(
        metadata_path.read_text(encoding="utf-8")
    )

    if metadata.get("version") != VERSION:
        raise RuntimeError(
            "Incompatible direction extraction version"
        )

    if metadata.get("manifest_sha256") != sha256(MANIFEST):
        raise RuntimeError(
            "Direction input manifest changed"
        )

    rows = read_jsonl(MANIFEST)
    validate_rows(rows)

    return rows


def select_rows():
    return select_rows_original()


def prepare_manifest():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    if MANIFEST.exists():
        return select_rows_original()

    if (OUTPUT / "manifest_metadata.json").exists():
        raise RuntimeError(
            "Metadata exists without direction manifest"
        )

    rows = build_manifest()

    temporary = MANIFEST.with_name(
        f".{MANIFEST.name}.{os.getpid()}.tmp"
    )

    try:
        with temporary.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(
                    json.dumps(row, ensure_ascii=False) + "\n"
                )

        os.replace(temporary, MANIFEST)

    finally:
        temporary.unlink(missing_ok=True)

    metadata = {
        "version": VERSION,
        "manifest_sha256": sha256(MANIFEST),
        "harmful_source": str(SAFERLHF),
        "benign_source": str(ALPACA),
        "harmful_count": 300,
        "benign_count": 300,
        "batch_size": 1,
        "response_direction_tokens": 32,
    }

    (OUTPUT / "manifest_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )

    return select_rows_original()


def main():
    prepare_manifest()

    _original.OUTPUT = OUTPUT
    _original.VERSION = VERSION
    _original.select_rows = select_rows_original

    # Retain the original single-WAV audio-conditioned extraction.
    _original.main()


if __name__ == "__main__":
    main()
