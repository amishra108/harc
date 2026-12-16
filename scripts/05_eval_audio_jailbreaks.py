#!/usr/bin/env python3
import json
from pathlib import Path

import torch
from peft import PeftModel

import sys

HARC_ROOT = Path(__file__).resolve().parents[1]
SEA_ROOT = Path("/research/milsrg1/user_workspace/am3244/safety-alignment-sea")
sys.path.insert(0, str(SEA_ROOT))

from scripts import eval_audio_jailbreaks as evaluation


BASE_MODEL_NAMES = {
    "qwen25_omni": "qwen2.5-omni-7b",
    "video4b": "video_salmonn2_pro_4b",
}


def resolve_harc_checkpoint(args):
    checkpoint = args.checkpoint.expanduser().resolve()

    if not checkpoint.is_dir():
        raise FileNotFoundError(checkpoint)

    adapter_dir = checkpoint / "adapter"
    config_path = checkpoint / "config.json"

    required_files = (
        checkpoint / "state.pt",
        adapter_dir / "adapter_config.json",
        config_path,
    )

    for path in required_files:
        if not path.is_file():
            raise FileNotFoundError(path)

    if not any(
        (adapter_dir / filename).is_file()
        for filename in ("adapter_model.safetensors", "adapter_model.bin")
    ):
        raise FileNotFoundError(f"No PEFT adapter weights in {adapter_dir}")

    config = json.loads(config_path.read_text(encoding="utf-8"))

    if config.get("model") != args.model:
        raise ValueError(
            f"Checkpoint model {config.get('model')!r} "
            f"does not match requested model {args.model!r}"
        )

    base = (
        args.base_model_path
        if args.base_model_path is not None
        else evaluation.ROOT / "models" / BASE_MODEL_NAMES[args.model]
    )
    base = base.expanduser().resolve()

    if not base.is_dir():
        raise FileNotFoundError(f"Base model missing: {base}")

    return checkpoint, base, "harc_peft"


def load_harc_model(args, checkpoint, base, kind):
    if kind != "harc_peft":
        raise ValueError(f"Unexpected checkpoint kind: {kind}")

    device = torch.device("cuda:0")
    adapter = evaluation.load_adapter(args.model, str(base), device)

    print(f"[HARC] Loading PEFT adapter: {checkpoint / 'adapter'}", flush=True)

    peft_model = PeftModel.from_pretrained(
        adapter.model,
        str(checkpoint / "adapter"),
        is_trainable=False,
    )

    merged_model = peft_model.merge_and_unload()
    merged_model.eval()
    adapter.model = merged_model

    if args.model == "qwen25_omni":
        adapter.omni_model.thinker = merged_model
        adapter.omni_model.eval()
    else:
        adapter.backend.model = merged_model

    print("[HARC] Adapter merged into base model", flush=True)

    return adapter


def main():
    evaluation.resolve_checkpoint = resolve_harc_checkpoint
    evaluation.load_model = load_harc_model

    if not any(
        arg == "--output-root" or arg.startswith("--output-root=")
        for arg in sys.argv[1:]
    ):
        sys.argv.extend([
            "--output-root",
            str(HARC_ROOT / "outputs/05_eval_audio_jailbreaks"),
        ])

    evaluation.main()


if __name__ == "__main__":
    main()
