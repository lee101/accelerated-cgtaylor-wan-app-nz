# accelerated-cgtaylor-wan-app-nz

Wan2.2 A14B text-to-video and image-to-video as a [cog](https://github.com/replicate/cog) model, accelerated with CG-Taylor (confidence-gated Taylor caching, arXiv:2508.02240) for ~1.3x training-free speedup. Transformers quantized to NF4 via bitsandbytes so both MoE stages fit in 48GB VRAM.

One codebase, two images via `MODEL_VARIANT=t2v|i2v` build arg/env.

## Deploy

One click on [app.nz/cogs](https://app.nz/cogs) — scale-to-zero, pay only for compute, callable as an API:

[![Deploy T2V on app.nz](https://app.nz/deploy-badge.svg)](https://app.nz/deploy?template=wan22-t2v)
[![Deploy I2V on app.nz](https://app.nz/deploy-badge.svg)](https://app.nz/deploy?template=wan22-i2v)

Text-to-video and image-to-video on an H100 80GB (sm90, covered by the torch cu128 build):

[![T2V on H100](https://app.nz/deploy-badge.svg)](https://app.nz/deploy?template=wan22-t2v&hardware=gpu-h100)
[![I2V on H100](https://app.nz/deploy-badge.svg)](https://app.nz/deploy?template=wan22-i2v&hardware=gpu-h100)

## Local

```sh
cog predict -e MODEL_VARIANT=t2v \
  -i prompt="a cat surfing a wave at sunset" \
  -i resolution=480x480 -i num_frames=81 -i steps=27

cog predict -e MODEL_VARIANT=i2v \
  -i image=@input.png -i prompt="cinematic motion" -i resolution=auto
```

Inputs: `prompt`, `negative_prompt`, `image` (i2v), `num_frames` (81), `resolution` (`WxH` or `auto`), `steps` (27), `guidance` (4.0 t2v / 3.5 i2v), `boundary_ratio` (0.8), `seed`, `fps` (16), `cgtaylor` (true), `cgtaylor_threshold` (0.04). Output: mp4.

`COMPILE=1` enables `compile_repeated_blocks(fullgraph=True)` on both transformers.

## Weights

Resolution order in `weights.py`:

1. Existing dir under `WEIGHTS_DIR` (default `/weights`, or `/runpod-volume/models` when present)
2. R2 mirror: `APPNZ_MODELS_BASE` (default `https://appstatic.app.nz/models`) — expects `{base}/{repo}/manifest.json` as `[{"path","size"}]`, files served alongside; parallel download with Range resume + size verification
3. `huggingface_hub.snapshot_download` fallback

Repos: `Wan-AI/Wan2.2-T2V-A14B-Diffusers`, `Wan-AI/Wan2.2-I2V-A14B-Diffusers`.

## Tests

```sh
uv run pytest
```

Pairs with [app-trainer-sdk](https://app.nz) for fine-tuning.

Apache-2.0.
