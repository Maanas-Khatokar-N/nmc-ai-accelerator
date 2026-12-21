# NMC Web Console

A browser interface for the accelerator. Upload an image, press **Run on accelerator**, and the board classifies it and shows the predictions, timing and the full log. It works from any laptop or phone on the same network.

It has no dependencies: only the Python 3.7+ standard library.

## Features

- Upload a JPG or PNG image (up to 25 MB) and run VGG-16 on the board
- Top-5 predictions with confidence bars
- Metric tiles: inference time, GOPS, NMC cycles, DMA, post-processing and FC time
- Per-layer table and the full performance details
- Live console showing the run's output as it happens
- Progress through the bring-up, load, compute and store stages
- Board hostname, IP address and temperature
- Demo mode to try the interface without a board

## Files

| File | Purpose |
|---|---|
| `server.py` | HTTP server: receives the image, runs the board commands, parses their output |
| `static/index.html` | Single-page user interface |
| `config.json` | Commands, timeouts and the patterns used to read results |
| `uploads/` | Uploaded images (created automatically, git-ignored) |

## Quick start

### Try it without a board

```bash
cd fpga/board/web
# set "demo": true in config.json
python3 server.py
```

Open <http://localhost:8080>. Demo mode replays sample output and runs no board commands.

### Run on the PYNQ-Z2

1. Copy the whole `fpga/board/` folder to the board. This `web/` folder is inside it.
2. In a Jupyter terminal or over SSH:

   ```bash
   cd <board folder>/web
   nano config.json          # check bringup_cmd and run_cmd, set "demo": false
   sudo python3 server.py
   ```

3. Open `http://<board-ip>:8080` in a browser. The server prints the address when it starts.

On the first run the console runs the bring-up self-test once, then classifies the image. **Re-initialise board** runs the bring-up again.

## Configuration (`config.json`)

| Key | Default | Meaning |
|---|---|---|
| `title` | `NMC Accelerator` | Page title |
| `port` | `8080` | HTTP port |
| `demo` | `false` | `true` replays sample output and runs no board commands |
| `workdir` | `..` | Folder the commands run in, relative to `web/` (the board folder) |
| `bringup_cmd` | `board_selftest.py …` | Bring-up command |
| `bringup_once` | `true` | Run bring-up only once per server start |
| `run_cmd` | `run_vgg16.py … --image {image}` | Inference command; `{image}` is replaced by the uploaded file |
| `bringup_timeout`, `run_timeout` | `300`, `900` | Timeouts in seconds |
| `highlights` | list | `{label, regex, unit}`: regexes that turn output lines into metric tiles |
| `prediction_regex` | | Matches top-5 lines (label, score) |
| `stage_markers` | list | Regexes that move the progress indicator (`load` / `compute` / `store`) |
| `verdict_regex` | `NETWORK RUN (\w+)` | Pass/fail line of the run |
| `result_json` | `""` | Optional JSON file written by the run script (see below) |

Every `key: value` or `key=value` line printed by the commands also appears under **Show full performance details**.

### Structured results (optional)

For the most robust parsing, have the run script write a JSON file (for example with `run_vgg16.py --json result.json`) and set `result_json` to that path:

```json
{
  "predictions": [{"label": "baseball", "score": 61.4}],
  "metrics": {"inference s": 10.5},
  "details": {"clock": "71.43 MHz"}
}
```

Predictions and metrics from this file take priority over values parsed from the console output.

## HTTP API

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | User interface |
| `GET` | `/api/status?run=<id>&since=<n>` | Run state, new log lines, parsed results, board info |
| `POST` | `/api/run` | Body = raw JPG/PNG bytes; starts a run |
| `POST` | `/api/bringup` | Runs the bring-up command again |

Only one run is allowed at a time; a second request returns `409`.

## Troubleshooting

| Problem | Fix |
|---|---|
| Page does not load | Use the board's IP address, and check that port 8080 is reachable on your network |
| "config.json still has a placeholder" | Replace `EDIT_ME` in `bringup_cmd` / `run_cmd` |
| Bring-up or run fails | Read the console panel; run the same command in a terminal from the board folder |
| Permission errors | Start the server with `sudo` (Jupyter terminals usually run as root already) |
| Run times out | Increase `run_timeout` |