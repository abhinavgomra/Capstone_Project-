#!/usr/bin/env python3
"""Run the Alfido Tech capstone pipeline end-to-end."""
from __future__ import annotations

from pathlib import Path

from capstone_pipeline import run_capstone


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent
    results = run_capstone(base_dir=base_dir)

    print("Capstone pipeline complete")
    print(f"Dataset used: {results['data_path']}")
    print(f"Cleaned export: {results['cleaned_path']}")
    print(f"Outputs directory: {results['output_dir']}")
    print(f"Presentation PDF: {results['pdf_path']}")
    print("Top model metrics:")
    print(results["model_artifacts"].metrics.to_string(index=False))
