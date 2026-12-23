# AICoverGen stability rebuild

This working copy keeps the upstream RVC and MDX inference code while hardening the app around it. The main fixes in this rebuild are:

- Device selection no longer edits tracked config or training files at startup. CPU and Apple MPS no longer use half precision by default.
- YouTube downloads are written into the per-song output directory using the video ID, with playlists disabled and errors checked.
- YouTube URL parsing accepts watch, short, embed, live, and Shorts URLs without indexing missing query values.
- Local audio conversion uses checked FFmpeg arguments and only converts when the input is not stereo 44.1 kHz.
- Pipeline inputs and model locations are validated before expensive separation work begins.
- Model ZIP imports reject paths that escape the destination and clean up incomplete downloads.
- The model downloader creates its destination directories, skips already downloaded files, and writes downloads atomically.

## Run

Upstream dependencies target Python 3.9. Create an isolated environment with Python 3.9, install FFmpeg and SoX, then run:

```bash
python -m pip install -r requirements.txt
python src/download_models.py
python src/webui.py
```

For Linux GPU runs with the bundled CUDA 11.8 PyTorch stack, keep the CUDA library directories from the venv on `LD_LIBRARY_PATH` when starting the UI. The current environment was started with:

```bash
LD_LIBRARY_PATH="$PWD/.venv/lib/python3.9/site-packages/torch/lib:$PWD/.venv/lib/python3.9/site-packages/nvidia/cufft/lib:$PWD/.venv/lib/python3.9/site-packages/nvidia/cuda_runtime/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" .venv/bin/python src/webui.py
```

Add one RVC model folder under `rvc_models/` containing one `.pth` file and an optional `.index` file. The generated audio is saved under `song_output/`.

## Scope

The RVC model architecture and MDX separation algorithms are retained from upstream. The rebuild focuses on startup, input handling, model management, and pipeline reliability; it does not change model quality or make CPU inference fast. The dependency set remains the upstream Python 3.9 stack because changing the old RVC/fairseq stack requires a separate compatibility migration.
