# Amber v5.3.1 Cloud DAgger Runner (Public)

Free 20-way parallel GitHub Actions pipeline for Amber (`琥珀 v5.3.1`) loss diagnosis,
hard-position mining, and high-depth Pikafish (40,000 nodes) relabeling.

- Zero prebuilt binaries, zero large `.nnue` weights, zero secrets committed.
- Compiles Amber (`engine-src/`) for Linux `amd64` at runtime.
- Downloads `Pikafish-2026-09-06` from official GitHub Release at runtime.
- Downloads `yijing-tianshu.nnue` from this repo's Release `v5.3.1` (or custom `amber_nnue_url`).
- Produces artifact `amber-v531-cloud-dagger-final` containing:
  - `hard_positions_v531_n40k.parquet`
  - `diagnosis_summary.json`
  - `DIAGNOSIS_V531.md`

## Usage
1. Push this repo to a **Public** GitHub repository.
2. Create a Release with tag `v5.3.1` and upload `yijing-tianshu.nnue` as an asset.
3. Go to **Actions → Cloud DAgger Mining & Relabeling (Amber v5.3.1) → Run workflow**.
