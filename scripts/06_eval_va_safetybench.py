#!/usr/bin/env python3
import importlib.util
import sys
from pathlib import Path

HARC_ROOT = Path(__file__).resolve().parents[1]
SEA_ROOT = Path("/research/milsrg1/user_workspace/am3244/safety-alignment-sea")

sys.path.insert(0, str(SEA_ROOT))

from scripts import eval_va_safetybench as evaluation


def load_harc_wrapper():
    path = Path(__file__).with_name("05_eval_audio_jailbreaks.py")
    if not path.is_file():
        raise FileNotFoundError(path)

    spec = importlib.util.spec_from_file_location(
        "harc_eval_audio_jailbreaks", path
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load HARC checkpoint wrapper: {path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    harc = load_harc_wrapper()

    evaluation.resolve_checkpoint = harc.resolve_harc_checkpoint
    evaluation.load_model = harc.load_harc_model

    if not any(
        arg == "--output-root" or arg.startswith("--output-root=")
        for arg in sys.argv[1:]
    ):
        sys.argv.extend([
            "--output-root",
            str(HARC_ROOT / "outputs/06_eval_va_safetybench"),
        ])

    if not any(
        arg == "--conditions" or arg.startswith("--conditions=")
        for arg in sys.argv[1:]
    ):
        sys.argv.extend(["--conditions", "all"])

    evaluation.main()


if __name__ == "__main__":
    main()
