# System One terminal demo

Enter a task and optionally paste the previous command and its terminal output. The aligned Stage 3 model ranks a small catalog of read-only Linux commands. Copy a suggestion into your terminal after reviewing it.

## Run on the GPU server

1. Copy this folder to the server. Use the same Python environment as the Gemma notebook, with PyTorch, Transformers and Accelerate available.
2. Check the checkpoint, Gemma model (a Hugging Face Hub id or a local path) and CUDA device in `model.json`. Paths are relative to `model.json`.
3. Run `python serve.py --config model.json` from the copied folder.
4. Forward the port from your computer using `ssh -N -L 8765:127.0.0.1:8765 praks@proxpc` (use your usual SSH hostname), then open <http://127.0.0.1:8765>.

The server prepares and projects the candidate commands at startup. Each request encodes the new state once and scores it against the prepared candidates. The app shows suggestions for manual use.

## Switch models

Save a separate copy of the config for each run. For retraining with the same encoder, text format and head layout, update `checkpoint` and `label`, then restart with the new config. Widths are inferred from the checkpoint's `clm` state dictionary. Supply the encoder snapshot and token limits that match the new run. Restarting rebuilds the projected command catalog with the selected heads.

For a different checkpoint layout, backbone API or prompt format, provide a Python adapter and set `adapter` to `module:Factory`. Its constructor receives `(config, commands)`. Its `score(task, output, previous_command)` method returns one finite score per command in catalog order. The browser and HTTP API use this interface for every model version.

The current catalog uses single terminal calls as candidates. The reported 595-item agent evaluation used different candidate sets, so its 8.9% result does not measure performance in this demo.
