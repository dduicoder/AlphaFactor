# GitHub release checklist

Use this before pushing the repository public.

## Required

- [ ] Choose a license intentionally. No license has been selected in this cleanup pass.
- [ ] Do not commit checkpoints, replay buffers, run logs, `.omx/`, or machine credentials.
- [ ] Keep third-party paper PDFs local-only; cite them instead of redistributing them.
- [ ] Run `pytest -q tests` and `python -m compileall -q src tests scripts`.
- [ ] Confirm any reported Elo is labeled as internal relative Elo, not human/FIDE Elo.

## Optional

- [ ] Attach trained checkpoints as GitHub Releases or external artifacts, not git blobs.
- [ ] Add a model card once a stable checkpoint exists.
- [ ] Replace the current Python-chess self-play bottleneck with a vectorized environment before advertising paper-scale training throughput.
