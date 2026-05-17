# Clean Repo Manifest

This repository is a non-destructive cleaned copy of the working project.

## Kept

- Core Python package: `src/`
- Regression tests: `tests/`
- Experiment configs: `configs/`
- Repro/evaluation scripts: `scripts/`
- Experiment notes: `docs/experiments/` with machine-specific host paths redacted
- Report source/PDF: `report/chess_fgnn_report.tex`, `report/references.bib`, `report/chess_fgnn_report.pdf`
- Reference PDFs: `papers/AlphaGATEAU.pdf`, `papers/FGNN.pdf`
- Small presentation/evidence assets: `artifacts/chess_fgnn_architecture.svg`, reconstructed AlphaGATEAU Figure-5 artifacts

## Excluded

- `.omx/` orchestration state and cloned third-party worktrees
- `outputs/`, `checkpoints/`, logs, replay files, model weights, generated games
- `__pycache__/`, `.pytest_cache/`, `.DS_Store`
- Old drafts/slides/submission templates and one-off screenshots
- Machine-specific credentials or SSH commands

## Current remote long run

The clean repo does not contain live remote credentials or generated outputs. The full paper-scale FGNN run was launched from the messy working copy and should be monitored separately on the GPU host if still needed.
