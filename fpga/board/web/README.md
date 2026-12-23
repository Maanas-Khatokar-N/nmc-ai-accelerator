# NMC Web Console

A browser interface for the accelerator. Pick a model, give it an input, and the board runs it and shows the predictions, timing and the full log. It works from any laptop or phone on the same network.

- **VGG-16**: upload a photo and get the ImageNet top-5 (about 11 s per image).
- **MNIST digits**: draw a digit on the screen with the mouse or a finger, or upload a photo of one. The board stays set up between digits, so each one comes back in tens of milliseconds.

It has no dependencies: only the Python 3.7+ standard library.

## Features

- Model picker (the models are listed in `config.json`); the last choice is remembered in the browser
- Upload a JPG or PNG image (up to 25 MB)
- MNIST: drawing pad (mouse, touch, pen), *Recognise when I stop drawing*, and the 28 × 28 image the network actually received
- Top-5 predictions (VGG-16) or all ten digit probabilities (MNIST) with bars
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
| `uploads/` | Uploaded images and drawings (created automatically, git-ignored; the last 40 are kept) |

## Quick start

### Try it without a board

```bash
cd fpga/board/web
# set "demo": true in config.json
python3 server.py
```

Open <http://localhost:8080>. Demo mode runs no board commands. VGG-16 replays sample output, and MNIST runs for real on the functional model of the cluster (`run_mnist.py --sim --serve`), so the drawing pad works on any PC with NumPy and Pillow.

### Run on the PYNQ-Z2

1. Copy the whole `fpga/board/` folder to the board. This `web/` folder is inside it.
2. In a Jupyter terminal or over SSH:

   ```bash
   cd <board folder>/web
   nano config.json          # check the commands, set "demo": false
   sudo python3 server.py
   ```

3. Open `http://<board-ip>:8080` in a browser. The server prints the address when it starts.

On the first run the console runs the bring-up self-test once, then runs the model. **Re-initialise board** runs the bring-up again.

### How MNIST stays fast

The MNIST entry has a `worker_cmd` instead of a `run_cmd`. The server starts `mnist/run_mnist.py --serve` once. That process loads the overlay, sets the clock, loads the model and allocates the DMA buffers, then waits. For each drawing, the server writes the image path to its input and reads back one line, `@@RESULT {json}`. The first digit also waits for that start-up (importing pynq and loading the overlay); after that each digit takes the per-image time.

Anything else that touches the board (the bring-up, a VGG-16 run) reprograms the FPGA, so the server stops the worker first and starts it again with the next digit. To fall back to one process per digit, replace `worker_cmd` with `"run_cmd": "sudo -E python3 mnist/run_mnist.py --bit nmc.bit --mhz 71.43 --image {image} --json {result}"`.

## Configuration (`config.json`)

Top level (shared by all models):

| Key | Default | Meaning |
|---|---|---|
| `title` | `NMC Accelerator` | Page title |
| `port` | `8080` | HTTP port |
| `demo` | `false` | `true`: no board commands; models use their `demo_run_cmd` / `demo_worker_cmd` if they have one, otherwise sample output is replayed |
| `workdir` | `..` | Folder the commands run in, relative to `web/` (the board folder) |
| `bringup_cmd` | `board_selftest.py --bit nmc.bit` | Bring-up command |
| `bringup_once` | `true` | Run bring-up only once per server start |
| `bringup_timeout` | `300` | Timeout in seconds |
| `default_model` | `vgg16` | Model selected for a first-time visitor |
| `stage_markers` | list | Regexes that move the progress indicator (`load` / `compute` / `store`) |
| `models` | | One entry per model, keyed by an id (below) |

Per model (any top-level key can also be overridden here):

| Key | Meaning |
|---|---|
| `label`, `description` | Shown in the model picker |
| `input` | `photo` (upload) or `digit` (draw or upload) |
| `result_title` | Heading of the result card (`Prediction`, `Digit`) |
| `run_cmd` | One process per request. `{image}` is replaced by the uploaded file, `{result}` by a JSON file the command should write (see below) |
| `worker_cmd` | Instead of `run_cmd`: a resident process, one image path per line on its input, one `@@RESULT {json}` line back |
| `worker_start_timeout`, `run_timeout` | Seconds for the worker's first answer (includes start-up), and for each run |
| `top_k` | How many predictions to show |
| `highlights` | `{label, regex, unit}`: regexes that turn output lines into metric tiles |
| `prediction_regex` | Matches top-k lines (two groups: label, score) |
| `verdict_regex` | Pass/fail line of the run |
| `result_json` | Fixed path of a JSON file written by the run script (alternative to `{result}`) |

A config without `models` (the old single-model format with a top-level `run_cmd`) still works.

Every `key: value` or `key=value` line printed by the commands also appears under **Show full performance details**.

### Structured results (optional)

For the most robust parsing, have the run script write a JSON file (`--json {result}` in `run_cmd`) or return it from a worker:

```json
{
  "predictions": [{"label": "7", "score": 99.9}],
  "metrics": {"Inference time": [30.1, "ms"], "GOPS": 5.65},
  "details": {"clock": "71.43 MHz"},
  "probabilities": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 99.9, 0.1, 0.0],
  "input28": [0, 0, 0]
}
```

A metric is a value or `[value, unit]`. `probabilities` (one per class, in class order) and `input28` (784 grey values, row by row) are optional; the MNIST page uses them for the ten bars and the network-input picture. Predictions and metrics from the JSON take priority over values parsed from the console output.

## HTTP API

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | User interface |
| `GET` | `/api/models` | Models in the picker and the default |
| `GET` | `/api/status?run=<id>&since=<n>` | Run state (with the model), new log lines, parsed results, board info |
| `POST` | `/api/run?model=<id>` | Body = raw JPG/PNG bytes; starts a run of that model (default: `default_model`) |
| `POST` | `/api/bringup` | Runs the bring-up command again |

Only one run is allowed at a time; a second request returns `409`.

## Troubleshooting

| Problem | Fix |
|---|---|
| Page does not load | Use the board's IP address, and check that port 8080 is reachable on your network |
| "config.json still has a placeholder" | Replace `EDIT_ME` in `bringup_cmd` / `run_cmd` |
| Bring-up or run fails | Read the console panel; run the same command in a terminal from the board folder |
| Permission errors | Start the server with `sudo` (Jupyter terminals usually run as root already) |
| Run times out | Increase `run_timeout` (or `worker_start_timeout` for the first MNIST digit) |
| MNIST "The worker stopped" | Read the console: the worker's own error is printed there. Run the `worker_cmd` in a terminal and type an image path to test it |
| Drawn digits are misread | Draw large and centred, with one stroke width; the *What the network saw* picture shows what was used |