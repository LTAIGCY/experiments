# Release validation

Validation date: 2026-07-11.

## Local checks

- Python compilation: passed for `generation/`, `evaluation/`, and `tests/`.
- Ruff: passed.
- Unit and integrity tests: 12 passed.
- Workflow JSON parsing: 12 workflows passed.
- Sensitive-information and large-artifact scan: passed.
- ORFD prepared material: 160 clips and 7,840 RGB frames.
- Ours prepared material: 160 clips and 7,840 RGB frames.
- Static Rate recomputation: 50/160 static clips, 31.25%; Motion Score 1.6204097648541953.
- Downstream selected-image hash list: 400 rows, 200 images per class.
- Existing downstream three-seed summaries reproduce mean accuracy 89.44% (real only) and 98.89% (real plus generated).

FID and FVD feature extraction was not repeated during release packaging. Their input counts, protocol configuration, source result records, and published values were checked against the retained experiment artifacts.

## AutoDL checks

- Python compilation: passed.
- Unit and integrity tests: 12 passed.
- Bash syntax validation: passed after LF normalization.
- JSON validation: 12 workflows plus two result JSON files passed.
- Full, without-depth, and without-Canny terrain-transfer `--dry-run`: passed.
- Ours, Direct Wan2.1, I2VGen-XL, and CogVideoX `--dry-run`: passed.
- Recorded generation package versions matched the provenance file.

The instance was running in no-card mode during release validation (`torch.cuda.is_available() == False`), so a new GPU inference smoke test was not executed. Historical successful output records and source hashes are retained, but this item should be rerun after starting the instance with GPU access.
