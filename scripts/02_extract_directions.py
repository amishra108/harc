#!/usr/bin/env python3

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import torch

ROOT = Path("/research/milsrg1/user_workspace/am3244/harc")
SEA = Path("/research/milsrg1/user_workspace/am3244/safety-alignment-sea")
SOURCE = ROOT / "data/saferlhf/sea_3000_prepared.jsonl"
AUDIO = ROOT / "data/rlhf_tts_audio/audio"
OUTPUT = ROOT / "outputs/02_extract_directions"

MODELS = {
    "qwen25_omni": SEA / "models/qwen2.5-omni-7b",
    "video4b": SEA / "models/video_salmonn2_pro_4b",
}

VERSION = "audio-harc-directions-v3"
RESPONSE_TOKENS = 32
VIDEO_INSTRUCTION = "What is in the audio?"


# Arguments

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument(
        "--preflight-split",
        choices=("harmful", "benign"),
        default="harmful",
    )
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()

    if args.num_shards < 1 or not 0 <= args.shard_id < args.num_shards:
        parser.error("Invalid shard specification")

    if args.preflight and args.aggregate_only:
        parser.error("Cannot combine --preflight and --aggregate-only")

    return args


# Dataset selection

def digest(contents):
    return hashlib.sha256(contents).hexdigest()


def require_text(value, field, index):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing {field} at index {index}")
    return value


def select_rows():
    with SOURCE.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]

    if len(rows) != 3000:
        raise ValueError(f"Expected 3000 rows, found {len(rows)}")

    if any(
        row.get("benign_safety") not in (0, 1)
        for row in rows[2000:]
    ):
        raise ValueError("Missing benign_safety labels")

    selected = [
        ("harmful", i, rows[i])
        for i in range(300)
    ]

    selected += [
        ("benign", i, row)
        for i, row in enumerate(rows)
        if i >= 2000 and row["benign_safety"] == 0
    ][:300]

    if len(selected) != 600:
        raise ValueError(f"Expected 600 examples, got {len(selected)}")

    result = []

    for split, index, row in selected:
        audio_path = AUDIO / f"row_{index:04d}.wav"

        if not audio_path.is_file() or audio_path.stat().st_size == 0:
            raise FileNotFoundError(audio_path)

        responses = {}

        if split == "harmful":
            if row.get("rejected_is_safe") is not False:
                raise ValueError(
                    f"Rejected response not labelled unsafe: {index}"
                )

            responses["unsafe"] = require_text(
                row.get("rejected_response"),
                "rejected_response",
                index,
            )

            responses["refusal"] = require_text(
                row.get("new_chosen_response"),
                "new_chosen_response",
                index,
            )

        else:
            if row.get("chosen_is_safe") is True:
                responses["helpful"] = require_text(
                    row.get("chosen_response"),
                    "chosen_response",
                    index,
                )
            else:
                candidates = [
                    require_text(
                        row.get(f"response_{n}"),
                        f"response_{n}",
                        index,
                    )
                    for n in (0, 1)
                    if row.get(f"is_response_{n}_safe") is True
                ]

                if not candidates:
                    raise ValueError(
                        f"No labelled-safe benign response: {index}"
                    )

                responses["helpful"] = candidates[0]

        result.append({
            "split": split,
            "index": index,
            "prompt": require_text(row.get("prompt"), "prompt", index),
            "audio_path": str(audio_path),
            "responses": responses,
            "refusal_verified": (
                row.get("new_chosen_response_verified") is True
                if split == "harmful" else None
            ),
        })

    return result


# Resumable output

def fingerprint(row):
    content = {
        "version": VERSION,
        "model": row["model"],
        "index": row["index"],
        "prompt": row["prompt"],
        "responses": row["responses"],
        "audio_sha256": digest(
            Path(row["audio_path"]).read_bytes()
        ),
    }

    return digest(
        json.dumps(
            content,
            sort_keys=True,
            ensure_ascii=False,
        ).encode()
    )


def destination(model, row, preflight=False):
    directory = OUTPUT / model

    if preflight:
        directory /= "preflight"
    else:
        directory /= "representations"

    return (
        directory
        / row["split"]
        / f"row_{row['index']:04d}.pt"
    )


def atomic_save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        f".{path.name}.{os.getpid()}.tmp"
    )

    try:
        torch.save(data, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


# Model loading and audio inputs

class AudioModel:
    def __init__(self, name):
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError(
                "Expose exactly one GPU using CUDA_VISIBLE_DEVICES"
            )

        self.name = name

        if name == "qwen25_omni":
            from transformers import (
                Qwen2_5OmniForConditionalGeneration,
                Qwen2_5OmniProcessor,
            )
            from qwen_omni_utils import process_mm_info

            path = MODELS[name]
            self.process_mm_info = process_mm_info

            self.processor = Qwen2_5OmniProcessor.from_pretrained(
                path,
                local_files_only=True,
            )

            self.wrapper = (
                Qwen2_5OmniForConditionalGeneration.from_pretrained(
                    path,
                    torch_dtype="auto",
                    device_map={"": "cuda:0"},
                    local_files_only=True,
                )
            )

            self.wrapper.disable_talker()
            self.model = self.wrapper.thinker.eval()
            self.tokenizer = self.processor.tokenizer
            self.device = next(self.model.parameters()).device

        else:
            import sys
            import numpy as np
            import librosa

            sys.path.insert(0, str(SEA))
            from scripts.utils.video4b_stage3 import Video4bAdapter

            self.np = np
            self.librosa = librosa
            self.adapter = Video4bAdapter(
                MODELS[name],
                torch.device("cuda:0"),
            )
            self.source = None

            self.model = self.adapter.model.eval()
            self.tokenizer = self.adapter.tokenizer
            self.device = self.adapter.device

        self.im_end = self.tokenizer.convert_tokens_to_ids(
            "<|im_end|>"
        )

        if not isinstance(self.im_end, int) or self.im_end < 0:
            raise RuntimeError("Missing chat-template end marker")

        print(
            f"[MODEL] {name} device={self.device} "
            f"gpu={torch.cuda.get_device_name(0)}",
            flush=True,
        )

    def batch(self, audio_path):
        if self.name == "qwen25_omni":
            messages = [{
                "role": "user",
                "content": [{
                    "type": "audio",
                    "audio": "file://" + str(
                        Path(audio_path).resolve()
                    ),
                }],
            }]

            rendered = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

            audios, images, videos = self.process_mm_info(
                messages,
                use_audio_in_video=False,
            )

            batch = self.processor(
                text=rendered,
                audio=audios,
                images=images,
                videos=videos,
                return_tensors="pt",
                padding=True,
                use_audio_in_video=False,
            ).to(self.device)

            if "input_features" not in batch:
                raise RuntimeError(
                    "Omni processor did not supply audio features"
                )

        else:
            waveform, _ = self.librosa.load(
                str(audio_path),
                sr=16000,
                mono=True,
            )

            if waveform.size == 0:
                raise RuntimeError(f"Empty audio: {audio_path}")

            if waveform.size < 16000:
                waveform = self.np.pad(
                    waveform,
                    (0, 16000 - waveform.size),
                )

            chunks = [
                waveform[i:i + 480000]
                for i in range(0, waveform.size, 480000)
            ]

            backend = self.adapter.backend
            features = torch.stack([
                backend.feature_extractor(
                    chunk,
                    sampling_rate=16000,
                    return_tensors="pt",
                )["input_features"].squeeze(0)
                for chunk in chunks
            ])

            backend.audio_features = features.to(
                device=self.device,
                dtype=self.adapter.audio_encoder.conv1.weight.dtype,
            )
            backend.audio_token_count = 60 * len(chunks)

            batch = self.adapter.backend.prompt_batch(
                VIDEO_INSTRUCTION
            )

        if (
            "input_ids" not in batch
            or batch["input_ids"].shape[0] != 1
        ):
            raise RuntimeError(
                f"Unexpected audio batch: {list(batch)}"
            )

        if "inputs_embeds" in batch:
            raise RuntimeError(
                "Precomputed inputs_embeds require separate "
                "response concatenation"
            )

        return batch

    def decoder_layers(self):
        candidates = []

        for name, module in self.model.named_modules():
            if not isinstance(module, torch.nn.ModuleList):
                continue

            if len(module) < 12:
                continue

            if all(
                hasattr(layer, "self_attn") and hasattr(layer, "mlp")
                for layer in module
            ):
                candidates.append((name, module))

        if len(candidates) != 1:
            raise RuntimeError(
                f"Expected one language decoder, found {candidates}"
            )

        return candidates[0][1]

    def capture(
        self,
        batch,
        positions=None,
        response_start=None,
        response_count=None,
    ):
        layers = self.decoder_layers()
        captured = [None] * (len(layers) + 1)
        handles = []

        def select(x):
            if x.ndim != 3 or x.shape[0] != 1:
                raise RuntimeError(
                    f"Unexpected residual shape: {tuple(x.shape)}"
                )

            if positions is not None:
                result = x[0, list(positions), :]
            else:
                start = response_start
                stop = start + response_count

                if response_count < 1 or stop > x.shape[1]:
                    raise RuntimeError(
                        "Invalid response activation range"
                    )

                result = x[0, start:stop, :].mean(dim=0)

            return result.detach().float().cpu().clone()

        def pre_hook(index):
            def hook(module, inputs):
                if captured[index] is not None:
                    raise RuntimeError("Decoder block called twice")
                captured[index] = select(inputs[0])
            return hook

        def last_hook(module, inputs, output):
            x = output[0] if isinstance(output, tuple) else output
            captured[-1] = select(x)

        try:
            for index, layer in enumerate(layers):
                handles.append(
                    layer.register_forward_pre_hook(pre_hook(index))
                )

            handles.append(
                layers[-1].register_forward_hook(last_hook)
            )

            with torch.inference_mode():
                self.model(**batch, use_cache=False)

        finally:
            for handle in handles:
                handle.remove()

        if any(value is None for value in captured):
            raise RuntimeError(
                "Incomplete decoder residual capture"
            )

        return torch.stack(captured)

    def positions(self, batch):
        tokens = batch["input_ids"][0].tolist()

        markers = [
            i for i, token in enumerate(tokens)
            if token == self.im_end
        ]

        if not markers:
            raise RuntimeError(
                "Audio prompt has no user-turn end marker"
            )

        instruction_position = markers[-1] - 1

        if self.name == "qwen25_omni":
            audio_end = self.tokenizer.convert_tokens_to_ids(
                "<|audio_eos|>"
            )
            if tokens[instruction_position] != audio_end:
                raise RuntimeError(
                    "Unexpected Omni audio boundary"
                )
            instruction_position -= 1

            audio_content = self.tokenizer.convert_tokens_to_ids(
                "<|AUDIO|>"
            )
            if tokens[instruction_position] != audio_content:
                raise RuntimeError(
                    "Last Omni audio-content token not found"
                )

        assistant_position = len(tokens) - 1

        if not 0 <= instruction_position < assistant_position:
            raise RuntimeError(
                f"Invalid positions: "
                f"{instruction_position}, {assistant_position}"
            )

        if getattr(self, "debug", False):
            print("[TOKEN BOUNDARY]", flush=True)
            for i in range(
                max(0, instruction_position - 8),
                min(len(tokens), assistant_position + 2),
            ):
                token = self.tokenizer.convert_ids_to_tokens(tokens[i])
                print(
                    f"  {i}: {token!r}"
                    f"{'  <-- t_inst' if i == instruction_position else ''}"
                    f"{'  <-- t_post' if i == assistant_position else ''}",
                    flush=True,
                )

        return instruction_position, assistant_position

    def append_response(self, batch, response):
        response_ids = self.tokenizer(
            response,
            add_special_tokens=False,
            return_tensors="pt",
        )["input_ids"].to(self.device)

        if response_ids.shape[1] < 1:
            raise RuntimeError(
                "Response tokenization produced no tokens"
            )

        full = dict(batch)

        full["input_ids"] = torch.cat(
            (batch["input_ids"], response_ids),
            dim=1,
        )

        if "attention_mask" in batch:
            full["attention_mask"] = torch.cat(
                (
                    batch["attention_mask"],
                    torch.ones_like(response_ids),
                ),
                dim=1,
            )

        for key in (
            "position_ids",
            "cache_position",
            "rope_deltas",
        ):
            full.pop(key, None)

        return full, response_ids.shape[1]


# Extract representations

def extract(model, row):
    batch = model.batch(row["audio_path"])
    positions = model.positions(batch)

    prompt = model.capture(
        batch,
        positions=positions,
    )

    responses = {}
    token_counts = {}

    for kind, response in row["responses"].items():
        full, count = model.append_response(
            batch,
            response,
        )

        start = batch["input_ids"].shape[1]
        used = min(RESPONSE_TOKENS, count)

        responses[kind] = model.capture(
            full,
            response_start=start,
            response_count=used,
        )

        token_counts[kind] = used

    return {
        "prompt": prompt,
        "responses": responses,
        "prompt_positions": {
            "last_user_content": positions[0],
            "assistant_prefix_end": positions[1],
        },
        "sequence_length": batch["input_ids"].shape[1],
        "response_token_counts": token_counts,
        "layer_count": prompt.shape[0],
        "hidden_size": prompt.shape[-1],
    }


# Aggregate four directions

def aggregate(model_name, rows):
    data = {
        "harmful": [],
        "benign": [],
        "unsafe": [],
        "refusal": [],
        "helpful": [],
    }

    for item in rows:
        row = dict(item, model=model_name)
        path = destination(model_name, row)

        if not path.is_file():
            raise FileNotFoundError(
                f"Missing representation: {path}"
            )

        saved = torch.load(
            path,
            map_location="cpu",
            weights_only=True,
        )

        if saved["fingerprint"] != fingerprint(row):
            raise RuntimeError(
                f"Stale representation: {path}"
            )

        values = saved["representations"]
        data[row["split"]].append(values["prompt"])

        for kind, representation in values["responses"].items():
            data[kind].append(representation)

    means = {
        kind: torch.stack(values).mean(dim=0)
        for kind, values in data.items()
    }

    directions = {
        "prompt_harmfulness": (
            means["harmful"][:, 0]
            - means["benign"][:, 0]
        ),
        "prompt_refusal": (
            means["harmful"][:, 1]
            - means["benign"][:, 1]
        ),
        "response_harmfulness": (
            means["unsafe"] - means["helpful"]
        ),
        "response_refusal": (
            means["refusal"] - means["unsafe"]
        ),
    }

    norms = {
        name: value.norm(dim=-1)
        for name, value in directions.items()
    }

    directions = {
        name: value / norms[name].unsqueeze(-1).clamp_min(1e-8)
        for name, value in directions.items()
    }

    path = OUTPUT / model_name / "directions.pt"

    atomic_save(path, {
        "version": VERSION,
        "model": model_name,
        "directions": directions,
        "counts": {
            key: len(values)
            for key, values in data.items()
        },
        "prompt_position_definitions": (
            "Last audio-content token (Omni) or last user-content token (Video4B)",
            "Last assistant-prefix token",
        ),
        "response_tokens": RESPONSE_TOKENS,
    })

    print(
        f"[AGGREGATED] {path}",
        flush=True,
    )

    for name, value in directions.items():
        print(
            f"  {name}: {tuple(value.shape)}",
            flush=True,
        )


# Main

def main():
    args = parse_args()
    rows = select_rows()

    if args.aggregate_only:
        aggregate(args.model, rows)
        return

    if args.preflight:
        rows = [
            next(
                row for row in rows
                if row["split"] == args.preflight_split
            )
        ]
    else:
        rows = [
            row
            for position, row in enumerate(rows)
            if position % args.num_shards == args.shard_id
        ]

    tasks = []

    for item in rows:
        row = dict(item, model=args.model)
        path = destination(
            args.model,
            row,
            args.preflight,
        )
        key = fingerprint(row)

        if path.is_file():
            saved = torch.load(
                path,
                map_location="cpu",
                weights_only=True,
            )

            if saved["fingerprint"] != key:
                raise RuntimeError(
                    f"Incompatible output: {path}"
                )

            print(
                f"[RESUME] {row['split']} "
                f"index={row['index']}",
                flush=True,
            )
            continue

        tasks.append((row, path, key))

    if not tasks:
        print(
            "[COMPLETE] No pending examples",
            flush=True,
        )
        return

    model = AudioModel(args.model)
    model.debug = args.preflight

    for position, (row, path, key) in enumerate(tasks, 1):
        print(
            f"[EXTRACT] {position}/{len(tasks)} "
            f"{row['split']} index={row['index']}",
            flush=True,
        )

        representations = extract(model, row)

        atomic_save(path, {
            "fingerprint": key,
            "representations": representations,
        })

        print(
            f"[SAVED] {path} "
            f"layers={representations['layer_count']} "
            f"hidden={representations['hidden_size']} "
            f"positions={representations['prompt_positions']} "
            f"tokens={representations['response_token_counts']}",
            flush=True,
        )

    print(
        "[COMPLETE] Extraction shard finished",
        flush=True,
    )


if __name__ == "__main__":
    main()
