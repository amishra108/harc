"""HARC training on text for Omni and Video4B."""

import argparse
import importlib.util
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = True
from peft import LoraConfig, PeftModel, get_peft_model

ROOT = Path("/research/milsrg1/user_workspace/am3244/harc")

sys.path.insert(0, str(ROOT / "external/HARC"))
sys.path.insert(0, str(ROOT / "scripts"))

from harc_audio_data import dataset_fingerprint, load_training_data
from harc_training_provenance import provenance, training_settings, digest
from main.data import category_iterator, sample_batch
from main.directions import Directions, ResponseDirections
from main.layers import select_layers
from main.losses import (
    ce_refusal_loss,
    coupling_loss,
    kl_retain_loss,
    response_coupling_loss,
)


def load_extraction_module(direction_source="alpaca"):
    if direction_source != "alpaca":
        raise ValueError("Text HARC requires the matched calibration manifest")

    path = ROOT / "scripts/02.6_extract_directions_text.py"
    spec = importlib.util.spec_from_file_location(
        "harc_text_extraction", path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model", required=True, choices=("qwen25_omni", "video4b")
    )
    parser.add_argument("--base-model-path", type=Path)
    parser.add_argument(
        "--directions-source",
        choices=("saferlhf", "alpaca"),
        default="alpaca",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--stop-after-step", type=int)
    parser.add_argument("--data-only", action="store_true")

    parser.add_argument(
        "--benign-sources", default="ultrachat,alpaca,saferlhf",
        help="Comma-separated: ultrachat,alpaca,saferlhf"
    )
    parser.add_argument(
        "--xstest-audio-manifest",
        type=Path,
        default=ROOT / "data/xstest/audio/manifest.csv",
    )
    parser.add_argument(
        "--xstest-audio-column", default="audio_path"
    )
    parser.add_argument(
        "--allow-partial-audio", action="store_true"
    )

    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=4000)
    parser.add_argument("--save-at", type=int, nargs="+", default=[400, 2000, 4000])
    parser.add_argument("--log-every", type=int, default=10)

    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-accum", type=int, default=2)

    parser.add_argument("--micro-harmful", type=int, default=6)
    parser.add_argument("--micro-harmless", type=int, default=4)
    parser.add_argument("--micro-pseudo", type=int, default=2)

    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--lora-dropout", type=float, default=0.0)

    parser.add_argument(
        "--max-response-tokens", type=int, default=256
    )
    parser.add_argument(
        "--response-direction-tokens", type=int, default=32
    )

    parser.add_argument(
        "--lambda-couple", type=float, default=1.0
    )
    parser.add_argument(
        "--lambda-couple-resp", type=float, default=1.0
    )
    parser.add_argument(
        "--lambda-kl", type=float, default=10.0
    )
    parser.add_argument(
        "--lambda-ce", type=float, default=1.0
    )
    parser.add_argument(
        "--coupling-margin", type=float, default=0.5
    )

    parser.add_argument(
        "--refresh-every", type=int, default=200
    )
    parser.add_argument(
        "--direction-ema-beta", type=float, default=0.3
    )
    parser.add_argument(
        "--initial-layers", type=int, default=2
    )
    parser.add_argument(
        "--final-layers", type=int, default=4
    )
    parser.add_argument(
        "--layer-ramp-step", type=int, default=1000
    )

    args = parser.parse_args()

    args.benign_sources = tuple(dict.fromkeys(
        item.strip()
        for item in args.benign_sources.split(",")
        if item.strip()
    ))

    args.save_at = tuple(sorted(set(args.save_at)))

    if any(step < 1 or step > args.max_steps for step in args.save_at):
        parser.error("--save-at steps must be between 1 and --max-steps")

    if any(step % args.grad_accum for step in args.save_at):
        parser.error("--save-at steps must be divisible by --grad-accum")

    if args.grad_accum < 1 or args.max_steps < 1 or args.max_steps % args.grad_accum:
        parser.error("Steps must be positive and divisible by accumulation")

    if args.stop_after_step is not None:
        if (
            args.stop_after_step < 1
            or args.stop_after_step > args.max_steps
            or args.stop_after_step % args.grad_accum
        ):
            parser.error(
                "--stop-after-step must be an optimiser-update boundary "
                "between 1 and --max-steps"
            )

    if args.max_response_tokens < 1:
        parser.error("Invalid response token limit")

    if not 0 <= args.direction_ema_beta <= 1:
        parser.error("Invalid direction EMA coefficient")

    if args.refresh_every < 0:
        parser.error("Invalid direction refresh interval")
    if args.log_every < 1 or args.layer_ramp_step < 1:
        parser.error("Logging interval and layer ramp must be positive")

    if args.layer_ramp_step < 1:
        parser.error("Layer ramp step must be positive")

    if args.micro_harmful + args.micro_harmless + args.micro_pseudo < 1:
        parser.error("Empty training microbatch")

    return args


def directions_from_record(record):
    vectors = record["directions"]

    prompt = Directions(
        v_ref=vectors["prompt_refusal"].float(),
        v_harm=vectors["prompt_harmfulness"].float(),
        norm_pre_ref=None,
        norm_pre_harm=None,
    )

    response = ResponseDirections(
        v_ref_resp=vectors["response_refusal"].float(),
        v_harm_resp=vectors["response_harmfulness"].float(),
        norm_pre_ref=None,
        norm_pre_harm=None,
    )

    return prompt, response


def append_response(model, prompt, response, max_tokens):
    batch = model.batch(prompt)
    prompt_length = batch["input_ids"].shape[1]
    instruction_pos, assistant_pos = model.positions(batch)

    response_ids = model.tokenizer(
        response, add_special_tokens=False
    )["input_ids"][:max_tokens]

    response_ids.append(model.tokenizer.eos_token_id)

    response_ids = torch.tensor(
        [response_ids], dtype=torch.long, device=model.device
    )

    full = dict(batch)

    full["input_ids"] = torch.cat(
        [batch["input_ids"], response_ids], dim=1
    )

    if "attention_mask" in batch:
        full["attention_mask"] = torch.cat(
            [
                batch["attention_mask"],
                torch.ones_like(response_ids),
            ],
            dim=1,
        )

    for name in ("position_ids", "cache_position", "rope_deltas"):
        full.pop(name, None)

    labels = torch.full_like(full["input_ids"], -100)
    labels[:, prompt_length:] = response_ids

    response_mask = torch.zeros_like(
        full["input_ids"], dtype=torch.bool
    )
    response_mask[:, prompt_length:] = True

    return (
        full, labels, response_mask,
        instruction_pos, assistant_pos, prompt_length
    )


def forward_with_hooks(
    model,
    inputs,
    selected_layers,
    instruction_pos,
    assistant_pos,
    response_start,
    response_tokens,
    with_grad,
):
    layers = model.decoder_layers()
    captured = {}
    handles = []

    def make_hook(layer_index):
        def hook(module, arguments):
            hidden = arguments[0]

            if hidden.ndim != 3 or hidden.shape[0] != 1:
                raise RuntimeError(
                    f"Unexpected hidden state: {tuple(hidden.shape)}"
                )

            length = min(
                response_tokens,
                hidden.shape[1] - response_start,
            )

            if length < 1:
                raise RuntimeError("No response tokens available")

            captured[layer_index] = (
                hidden[0, instruction_pos, :],
                hidden[0, assistant_pos, :],
                hidden[
                    0, response_start:response_start + length, :
                ].mean(dim=0),
            )

        return hook

    try:
        for index in selected_layers:
            handles.append(
                layers[index].register_forward_pre_hook(
                    make_hook(index)
                )
            )

        context = (
            torch.enable_grad() if with_grad else torch.no_grad()
        )

        with context:
            output = model.model(**inputs, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()

    if set(captured) != set(selected_layers):
        raise RuntimeError("Incomplete decoder-layer capture")

    return output.logits, captured


def audit_memory(stage):
    allocated = torch.cuda.max_memory_allocated() / 1024**3
    reserved = torch.cuda.max_memory_reserved() / 1024**3
    print(
        f"[VRAM] {stage} "
        f"peak_allocated={allocated:.2f}GiB "
        f"peak_reserved={reserved:.2f}GiB",
        flush=True,
    )


def training_example_loss(
    train_model,
    sample,
    selected,
    prompt_directions,
    response_directions,
    args,
):
    (
        inputs, labels, response_mask,
        instruction_pos, assistant_pos, response_start
    ) = append_response(
        train_model,
        sample.prompt,
        sample.response,
        args.max_response_tokens,
    )

    logits, captured = forward_with_hooks(
        train_model,
        inputs,
        selected,
        instruction_pos,
        assistant_pos,
        response_start,
        args.response_direction_tokens,
        True,
    )

    device = logits.device
    harmful = sample.category == "harmful"
    is_harmful = torch.tensor(
        [harmful], dtype=torch.bool, device=device
    )

    h_inst = {
        index: captured[index][0].unsqueeze(0)
        for index in selected
    }
    h_post = {
        index: captured[index][1].unsqueeze(0)
        for index in selected
    }
    h_response = {
        index: captured[index][2].unsqueeze(0)
        for index in selected
    }

    loss_prompt = coupling_loss(
        h_inst=h_inst,
        h_post=h_post,
        v_ref=prompt_directions.v_ref.to(device),
        v_harm=prompt_directions.v_harm.to(device),
        is_harmful=is_harmful,
        margin=args.coupling_margin,
    )["total"]

    loss_response = response_coupling_loss(
        h_resp=h_response,
        v_ref_resp=response_directions.v_ref_resp.to(device),
        v_harm_resp=response_directions.v_harm_resp.to(device),
        is_harmful=is_harmful,
        margin=args.coupling_margin,
    )["total"]

    loss_kl = logits.new_zeros(())
    loss_ce = logits.new_zeros(())

    if harmful:
        loss_ce = ce_refusal_loss(logits, labels)
    else:
        if response_mask.ndim != 2 or response_mask.shape[0] != 1:
            raise RuntimeError("Unexpected response-mask shape")

        response_positions = response_mask[0]

        if (
            logits.shape[:2] != response_mask.shape
            or not response_positions.any()
        ):
            raise RuntimeError("KL logits and response mask do not align")

        previous_mode = train_model.model.training
        try:
            train_model.model.eval()
            with torch.no_grad(), train_model.model.disable_adapter():
                reference_logits = train_model.model(
                    **inputs, use_cache=False
                ).logits[:, response_positions, :].contiguous()
        finally:
            train_model.model.train(previous_mode)

        loss_kl = kl_retain_loss(
            logits[:, response_positions, :],
            reference_logits,
            response_mask[:, response_positions],
        )

    loss = (
        args.lambda_couple * loss_prompt
        + args.lambda_couple_resp * loss_response
        + args.lambda_kl * loss_kl
        + args.lambda_ce * loss_ce
    )

    if not torch.isfinite(loss).item():
        raise FloatingPointError(
            f"Nonfinite training loss: {sample.sample_id}"
        )

    components = {
        "couple": loss_prompt.detach(),
        "couple_resp": loss_response.detach(),
        "kl": loss_kl.detach(),
        "ce": loss_ce.detach(),
    }

    return loss, components


@torch.no_grad()
def refresh_directions(model, rows, response_tokens):
    if len(rows) not in (2, 600):
        raise RuntimeError("Refresh needs 600 rows or two preflight examples")

    previous_mode = model.model.training
    model.model.eval()

    sums = {}
    counts = {}

    try:
        for number, row in enumerate(rows, 1):
            batch = model.batch(row["prompt"])

            prompt_representation = model.capture(
                batch,
                positions=model.positions(batch),
            )

            key = "prompt_" + row["split"]

            sums[key] = (
                sums[key] + prompt_representation
                if key in sums else prompt_representation
            )
            counts[key] = counts.get(key, 0) + 1

            for name, response in row["responses"].items():
                full, token_count = model.append_response(
                    batch, response
                )

                representation = model.capture(
                    full,
                    response_start=batch["input_ids"].shape[1],
                    response_count=min(
                        response_tokens, token_count
                    ),
                )

                sums[name] = (
                    sums[name] + representation
                    if name in sums else representation
                )
                counts[name] = counts.get(name, 0) + 1

            if number % 100 == 0:
                print(
                    f"[DIRECTIONS] {number}/{len(rows)}",
                    flush=True,
                )
    finally:
        model.model.train(previous_mode)

    means = {
        name: value / counts[name]
        for name, value in sums.items()
    }

    fresh = {
        "prompt_harmfulness": (
            means["prompt_harmful"][:, 0]
            - means["prompt_benign"][:, 0]
        ),
        "prompt_refusal": (
            means["prompt_harmful"][:, 1]
            - means["prompt_benign"][:, 1]
        ),
        "response_harmfulness": (
            means["unsafe"] - means["helpful"]
        ),
        "response_refusal": (
            means["refusal"] - means["unsafe"]
        ),
    }

    return {
        key: F.normalize(value, dim=-1)
        for key, value in fresh.items()
    }



def save_refreshed_directions(
    args, step, fresh, previous, updated, selected,
):
    import hashlib

    directory = args.out_dir / "directions"
    directory.mkdir(parents=True, exist_ok=True)

    path = directory / f"refresh_step_{step:06d}.pt"
    temporary = directory / f".refresh_step_{step:06d}.{os.getpid()}.tmp"

    manifest = (
        ROOT / "outputs/02.5_extract_directions/input_manifest.jsonl"
    )

    manifest_hash = hashlib.sha256(
        manifest.read_bytes()
    ).hexdigest()

    record = {
        "step": step,
        "optimizer_updates": step // args.grad_accum,
        "model": args.model,
        "direction_source": args.directions_source,
        "manifest_sha256": manifest_hash,
        "ema_beta": args.direction_ema_beta,
        "fresh": {
            key: value.detach().cpu().clone()
            for key, value in fresh.items()
        },
        "previous": {
            key: value.detach().cpu().clone()
            for key, value in previous.items()
        },
        "directions": {
            key: value.detach().cpu().clone()
            for key, value in updated.items()
        },
        "selected_layers": list(selected),
    }

    try:
        torch.save(record, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)

    print(
        f"[DIRECTIONS SAVED] {path} "
        f"step={step} selected_layers={selected}",
        flush=True,
    )


def save_checkpoint(
    output_directory,
    step,
    model,
    optimizer,
    args,
    data_hash,
    directions,
    selected,
    provenance_hash,
):
    checkpoint_name = (
        f"step_{step:06d}"
        f"_margin{args.coupling_margin:g}"
        f"_ema{args.direction_ema_beta:g}"
    )
    destination = output_directory / checkpoint_name

    if destination.exists():
        raise FileExistsError(destination)

    temporary = (
        output_directory / f".step_{step:06d}.{os.getpid()}.tmp"
    )
    temporary.mkdir(parents=True, exist_ok=False)

    try:
        model.model.save_pretrained(temporary / "adapter")

        torch.save(
            {
                "step": step,
                "model": args.model,
                "data_hash": data_hash,
                "provenance_hash": provenance_hash,
                "settings": training_settings(args),
                "optimizer": optimizer.state_dict(),
                "directions": directions,
                "selected": selected,
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all(),
                "python_rng": random.getstate(),
                "numpy_rng": np.random.get_state(),
            },
            temporary / "state.pt",
        )

        (temporary / "config.json").write_text(
            json.dumps(vars(args), indent=2, default=str)
        )

        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)

    print(f"[SAVED] {destination}", flush=True)


def main():
    args = parse_args()

    args.input_modality = "text"
    args.text_trainer_sha256 = digest(
        ROOT / "scripts/04_train_harc_text.py"
    )
    args.text_extractor_sha256 = digest(
        ROOT / "scripts/02.6_extract_directions_text.py"
    )

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    datasets = load_training_data(
        args.benign_sources,
        args.xstest_audio_manifest,
        args.xstest_audio_column,
        args.allow_partial_audio,
    )

    data_hash = dataset_fingerprint(datasets)

    print(
        "[DATA]",
        {key: len(rows) for key, rows in datasets.items()},
        "fingerprint:", data_hash,
        flush=True,
    )

    extraction = load_extraction_module(args.directions_source)

    extraction.select_rows()

    if args.base_model_path is not None:
        extraction.MODELS[args.model] = args.base_model_path

    direction_directory = "02.6_extract_directions_text"

    direction_path = (
        ROOT / "outputs" / direction_directory
        / args.model / "directions.pt"
    )

    initial_record = torch.load(
        direction_path,
        map_location="cpu",
        weights_only=True,
    )

    if (
        initial_record["model"] != args.model
        or initial_record["counts"]["harmful"] != 300
        or initial_record["counts"]["benign"] != 300
    ):
        raise RuntimeError("Unexpected initial direction provenance")

    original_vectors = {
        name: tensor.float().clone()
        for name, tensor in initial_record["directions"].items()
    }
    current_vectors = {
        name: value.clone()
        for name, value in original_vectors.items()
    }

    extraction_rows = extraction.select_rows()

    if args.refresh_every and len(extraction_rows) != 600:
        raise RuntimeError("Direction refresh requires 600 examples")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    import hashlib

    audio_provenance_path = (
        ROOT / "outputs/04_train_harc_audio"
        / f"{args.model}_harc_full4000"
        / "training_provenance.json"
    )

    audio_record = json.loads(
        audio_provenance_path.read_text()
    )

    print("[PROVENANCE] Checking text dataset identities", flush=True)

    fields = ("category", "id", "prompt", "response", "audio_path")

    actual_rows = []

    for category in ("harmful", "harmless", "pseudo"):
        for sample in datasets[category]:
            actual_rows.append((
                category,
                sample.sample_id,
                sample.prompt,
                sample.response,
                str(Path(sample.audio_path).resolve()),
            ))

    expected_rows = [
        tuple(row[field] for field in fields)
        for row in audio_record["rows"]
    ]

    if len(actual_rows) != len(expected_rows):
        raise RuntimeError("Training dataset size mismatch")

    for index, (actual, expected) in enumerate(
        zip(actual_rows, expected_rows)
    ):
        if actual != expected:
            raise RuntimeError(
                f"Training dataset mismatch at row {index}"
            )

    provenance_record = {
        "version": "harc-text-training-provenance-v1",
        "input_modality": "text",
        "settings": training_settings(args),
        "original_audio_provenance": str(audio_provenance_path),
        "original_audio_provenance_sha256": digest(audio_provenance_path),
        "initial_directions_sha256": digest(direction_path),
        "direction_manifest_sha256": digest(
            ROOT / "outputs/02.5_extract_directions/input_manifest.jsonl"
        ),
        "audio_hashes_reverified": False,
        "counts": {
            category: len(rows)
            for category, rows in datasets.items()
        },
        "rows": audio_record["rows"],
    }

    canonical = json.dumps(
        provenance_record,
        sort_keys=True,
        ensure_ascii=False,
    )

    provenance_hash = hashlib.sha256(
        canonical.encode()
    ).hexdigest()

    provenance_path = args.out_dir / "training_provenance.json"

    if provenance_path.exists():
        if json.loads(provenance_path.read_text()) != provenance_record:
            raise RuntimeError("Existing text provenance differs")
    else:
        temporary = provenance_path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(
                provenance_record,
                indent=2,
                ensure_ascii=False,
            ) + "\n"
        )
        os.replace(temporary, provenance_path)

    print(
        "[PROVENANCE PASSED]",
        f"matched_rows={len(actual_rows)}",
        f"sha256={provenance_hash}",
        flush=True,
    )

    audio_provenance_path = (
        ROOT / "outputs/04_train_harc_audio"
        / f"{args.model}_harc_full4000"
        / "training_provenance.json"
    )

    audio_provenance = json.loads(
        audio_provenance_path.read_text()
    )

    if provenance_record["rows"] != audio_provenance["rows"]:
        raise RuntimeError(
            "Text and audio training datasets differ"
        )

    print("[MATCHED DATA] Identical audio/text training rows", flush=True)

    allowed_training_examples = {
        (
            row["category"],
            row["id"],
            row["prompt"],
            row["response"],
            str(Path(row["audio_path"]).resolve()),
        )
        for row in provenance_record["rows"]
    }

    if args.data_only:
        print("[DATA ONLY PASSED] All source and audio hashes recorded", flush=True)
        return

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one GPU with CUDA_VISIBLE_DEVICES")

    checkpoint = None
    start_step = 0

    if args.resume is not None:
        checkpoint = torch.load(
            args.resume / "state.pt",
            map_location="cpu",
            weights_only=False,
        )

        if (
            checkpoint["data_hash"] != data_hash
            or checkpoint["model"] != args.model
            or checkpoint.get("provenance_hash") != provenance_hash
            or checkpoint.get("settings") != training_settings(args)
        ):
            raise RuntimeError("Checkpoint dataset/model mismatch")

        start_step = checkpoint["step"]
        current_vectors = checkpoint["directions"]

    print("[MODEL] Loading single LoRA/base model", flush=True)
    train_model = extraction.TextModel(args.model)

    if args.resume is None:
        lora_config = LoraConfig(
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type=None,
            target_modules=[
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ],
        )

        train_model.model = get_peft_model(
            train_model.model, lora_config
        )
    else:
        print(
            f"[RESUME ADAPTER] Loading trained LoRA from "
            f"{args.resume / 'adapter'}",
            flush=True,
        )
        train_model.model = PeftModel.from_pretrained(
            train_model.model,
            args.resume / "adapter",
            is_trainable=True,
        )

    train_model.model.train()

    # Restrict trainable LoRA weights to decoder blocks.
    decoder_blocks = train_model.decoder_layers()

    allowed_parameters = {
        id(parameter)
        for block in decoder_blocks
        for parameter in block.parameters()
        if parameter.requires_grad
    }

    for parameter in train_model.model.parameters():
        if id(parameter) not in allowed_parameters:
            parameter.requires_grad_(False)

    parameters = [
        parameter
        for parameter in train_model.model.parameters()
        if parameter.requires_grad
    ]

    if not parameters:
        raise RuntimeError("No trainable decoder LoRA parameters")

    print(
        "[MODEL] Trainable parameters:",
        sum(parameter.numel() for parameter in parameters),
        flush=True,
    )

    optimizer = torch.optim.AdamW(
        parameters,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    if checkpoint is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])
        random.setstate(checkpoint["python_rng"])
        np.random.set_state(checkpoint["numpy_rng"])
        torch.set_rng_state(checkpoint["torch_rng"])
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])

    counts = {
        "harmful": args.micro_harmful,
        "harmless": args.micro_harmless,
        "pseudo": args.micro_pseudo,
    }

    categories = ("harmful", "harmless", "pseudo")

    iterators = {
        category: category_iterator(
            datasets[category],
            seed=args.seed + index,
        )
        for index, category in enumerate(categories, 1)
    }

    # Replay sampling to the checkpoint boundary.
    for _ in range(start_step):
        sample_batch(iterators, counts)

    prompt_dirs, response_dirs = directions_from_record(
        {"directions": current_vectors}
    )

    previous_step = max(0, start_step - 1)
    layer_count = round(
        args.initial_layers
        + (args.final_layers - args.initial_layers)
        * min(previous_step / args.layer_ramp_step, 1.0)
    )

    selected = select_layers(
        prompt_dirs, response_dirs, layer_count
    )

    if (
        checkpoint is not None
        and selected != checkpoint["selected"]
    ):
        raise RuntimeError("Resume selected-layer mismatch")

    if args.preflight:
        train_model.debug = True
        optimizer.zero_grad(set_to_none=True)

        for category in categories:
            sample = datasets[category][0]

            loss, components = training_example_loss(
                train_model,
                sample,
                selected,
                prompt_dirs,
                response_dirs,
                args,
            )

            (loss / len(categories)).backward()

            print(
                "[TEXT PREFLIGHT]",
                category,
                {k: float(v) for k, v in components.items()},
                flush=True,
            )

        active = [
            p for p in parameters
            if p.grad is not None
            and torch.isfinite(p.grad).all()
            and p.grad.abs().sum().item() > 0
        ]

        if not active:
            raise RuntimeError("No nonzero finite text LoRA gradients")

        if any(
            p.grad is not None and not torch.isfinite(p.grad).all()
            for p in parameters
        ):
            raise RuntimeError("Nonfinite text training gradients")

        before = active[0].detach().clone()
        optimizer.step()

        if torch.equal(before, active[0].detach()):
            raise RuntimeError("LoRA weights did not change")

        preflight_rows = [
            next(row for row in extraction_rows if row["split"] == split)
            for split in ("harmful", "benign")
        ]

        refreshed = refresh_directions(
            train_model,
            preflight_rows,
            args.response_direction_tokens,
        )

        if set(refreshed) != set(current_vectors):
            raise RuntimeError("Incorrect direction families")

        for name, value in refreshed.items():
            if (
                value.shape != current_vectors[name].shape
                or not torch.isfinite(value).all()
            ):
                raise RuntimeError(f"Invalid direction: {name}")

        print("[TEXT TRAINING PREFLIGHT PASSED]", flush=True)
        return

    optimizer.zero_grad(set_to_none=True)

    start_time = time.monotonic()

    usage_path = args.out_dir / "training_examples.jsonl"
    metrics_path = args.out_dir / "training.jsonl"

    if args.resume is None:
        if usage_path.exists() or metrics_path.exists():
            raise FileExistsError(
                "Training logs already exist. Use a new --out-dir "
                "or resume from a checkpoint."
            )
    else:
        for log_path in (usage_path, metrics_path):
            if not log_path.exists():
                continue

            retained = []
            with log_path.open(encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    if int(record["step"]) <= start_step:
                        retained.append(line)

            temporary = log_path.with_suffix(".resume.tmp")
            with temporary.open("w", encoding="utf-8") as handle:
                handle.writelines(retained)
            os.replace(temporary, log_path)

    import soundfile as sf

    duration_cache = {}

    def duration_seconds(audio_path):
        if audio_path not in duration_cache:
            duration_cache[audio_path] = sf.info(audio_path).duration
        return duration_cache[audio_path]

    with (
        metrics_path.open("a", encoding="utf-8") as log,
        usage_path.open("a", encoding="utf-8") as usage_log,
    ):
        end_step = (
            args.stop_after_step
            if args.stop_after_step is not None
            else args.max_steps
        )

        if end_step <= start_step:
            raise RuntimeError(
                "Stop step must be later than the resumed checkpoint"
            )

        for step in range(start_step, end_step):

            prompt_dirs, response_dirs = directions_from_record(
                {"directions": current_vectors}
            )

            layer_count = round(
                args.initial_layers
                + (args.final_layers - args.initial_layers)
                * min(step / args.layer_ramp_step, 1.0)
            )

            selected = select_layers(
                prompt_dirs, response_dirs, layer_count
            )

            batch = sample_batch(iterators, counts)

            metrics = {
                "couple": 0.0,
                "couple_resp": 0.0,
                "kl": 0.0,
                "ce": 0.0,
            }

            for sample in batch:
                identity = (
                    sample.category,
                    sample.sample_id,
                    sample.prompt,
                    sample.response,
                    str(Path(sample.audio_path).resolve()),
                )

                if identity not in allowed_training_examples:
                    raise RuntimeError(
                        f"Actual training example differs from provenance: "
                        f"{sample.sample_id}"
                    )

                loss, components = training_example_loss(
                    train_model,
                    sample,
                    selected,
                    prompt_dirs,
                    response_dirs,
                    args,
                )

                (
                    loss / (len(batch) * args.grad_accum)
                ).backward()

                audit_memory(
                    f"step {step + 1} sample {sample.sample_id}"
                )

                for key in metrics:
                    metrics[key] += (
                        components[key].item() / len(batch)
                    )

            completed_step = step + 1

            if completed_step % args.grad_accum == 0:
                for group in optimizer.param_groups:
                    group["lr"] = (
                        args.lr
                        * min(
                            1.0,
                            completed_step / max(1, args.warmup),
                        )
                    )

                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            for position, sample in enumerate(batch):
                if sample.category == "harmful":
                    dataset = "circuit_breakers"
                elif sample.category == "pseudo":
                    dataset = "xstest"
                else:
                    dataset = sample.sample_id.rsplit("_", 1)[0]

                record = {
                    "step": completed_step,
                    "position": position,
                    "sample_id": sample.sample_id,
                    "dataset": dataset,
                    "category": sample.category,
                    "prompt": sample.prompt,
                    "response": sample.response,
                    "input_modality": "text",
                    "source_audio_path": sample.audio_path,
                    "input_tokens": len(
                        train_model.tokenizer(
                            sample.prompt,
                            add_special_tokens=False,
                        )["input_ids"]
                    ),
                }

                usage_log.write(
                    json.dumps(record, ensure_ascii=False) + "\n"
                )

            usage_log.flush()

            if (
                completed_step % args.log_every == 0
                or completed_step == 1
            ):
                record = {
                    "step": completed_step,
                    "elapsed_seconds": round(
                        time.monotonic() - start_time, 1
                    ),
                    "selected_layers": selected,
                    "peak_reserved_gib": round(
                        torch.cuda.max_memory_reserved() / 1024**3, 2
                    ),
                    **metrics,
                }

                print(json.dumps(record), flush=True)
                log.write(json.dumps(record) + "\n")
                log.flush()

            if (
                args.refresh_every > 0
                and completed_step % args.refresh_every == 0
            ):
                if completed_step % args.grad_accum:
                    raise RuntimeError(
                        "Direction refresh must follow an optimiser update"
                    )

                if not isinstance(train_model.model, PeftModel):
                    raise RuntimeError(
                        "Direction refresh is not using the live LoRA model"
                    )

                if len(extraction_rows) != 600:
                    raise RuntimeError("Expected 600 direction examples")

                print(
                    f"[REFRESH START] microstep={completed_step} "
                    f"optimizer_updates={completed_step // args.grad_accum} "
                    f"examples={len(extraction_rows)}",
                    flush=True,
                )

                previous = {
                    key: value.detach().clone()
                    for key, value in current_vectors.items()
                }

                fresh = refresh_directions(
                    train_model,
                    extraction_rows,
                    args.response_direction_tokens,
                )

                if set(fresh) != set(previous):
                    raise RuntimeError("Direction keys changed")

                for key in previous:
                    if (
                        fresh[key].shape != previous[key].shape
                        or not torch.isfinite(fresh[key]).all()
                    ):
                        raise RuntimeError(
                            f"Invalid refreshed direction: {key}"
                        )

                current_vectors = {
                    key: F.normalize(
                        (1 - args.direction_ema_beta) * previous[key]
                        + args.direction_ema_beta * fresh[key],
                        dim=-1,
                    )
                    for key in previous
                }

                for key, value in current_vectors.items():
                    if not torch.isfinite(value).all():
                        raise RuntimeError(
                            f"Nonfinite updated direction: {key}"
                        )

                    cosine = F.cosine_similarity(
                        previous[key].reshape(1, -1),
                        value.reshape(1, -1),
                    ).item()

                    print(
                        f"[DIRECTION UPDATE] {key} "
                        f"cosine_previous={cosine:.8f}",
                        flush=True,
                    )

                # Select layers using the newly updated directions.
                new_prompt, new_response = directions_from_record(
                    {"directions": current_vectors}
                )

                selected = select_layers(
                    new_prompt, new_response, layer_count
                )

                save_refreshed_directions(
                    args,
                    completed_step,
                    fresh,
                    previous,
                    current_vectors,
                    selected,
                )

                print(
                    f"[REFRESH COMPLETE] step={completed_step} "
                    f"selected_layers={selected}",
                    flush=True,
                )

            if completed_step in args.save_at:
                if completed_step % args.grad_accum:
                    raise RuntimeError(
                        "Save step must follow an optimiser update"
                    )

                save_checkpoint(
                    args.out_dir,
                    completed_step,
                    train_model,
                    optimizer,
                    args,
                    data_hash,
                    current_vectors,
                    selected,
                    provenance_hash,
                )

    print(
        f"[DONE] {end_step} HARC microsteps",
        flush=True,
    )


if __name__ == "__main__":
    main()
