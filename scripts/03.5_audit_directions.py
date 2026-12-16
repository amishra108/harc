#!/usr/bin/env python3

import importlib.util
from pathlib import Path

ROOT = Path("/research/milsrg1/user_workspace/am3244/harc")


def main():
    extraction_path = ROOT / "scripts/02.5_extract_directions.py"

    extraction_spec = importlib.util.spec_from_file_location(
        "harc_alpaca_extraction",
        extraction_path,
    )

    extraction = importlib.util.module_from_spec(
        extraction_spec
    )
    extraction_spec.loader.exec_module(extraction)

    # Require exactly the extraction manifest being audited.
    extraction.select_rows_original()

    audit_path = ROOT / "scripts/03_audit_directions.py"

    audit_spec = importlib.util.spec_from_file_location(
        "harc_original_audit",
        audit_path,
    )

    original = importlib.util.module_from_spec(
        audit_spec
    )
    audit_spec.loader.exec_module(original)

    original.DIRECTIONS = (
        ROOT / "outputs/02.5_extract_directions"
    )
    original.OUTPUT = (
        ROOT / "outputs/03.5_audit_directions"
    )

    # The original audit uses the same single-WAV AudioModel.
    original.main()


if __name__ == "__main__":
    main()
