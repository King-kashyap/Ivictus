#!/usr/bin/env python3

import copy
import json
import logging
import re
import sys
import threading
import time
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, request

from evolve_dataset import load_dataset, select_xy, detect_task, zscore

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

class _RingBuffer:


    def __init__(self, max_lines: int = 600):
        self.max_lines = max_lines
        self.lines = []

    def write(self, text: str):
        if not isinstance(text, str):
            text = str(text)
        for chunk in text.splitlines():
            line = _ANSI_RE.sub("", chunk).rstrip()
            if line:
                self.lines.append(line)
        if len(self.lines) > self.max_lines:
            del self.lines[: -self.max_lines]

    def clear(self):
        self.lines.clear()

class _TeeStream:


    def __init__(self, real, capture: _RingBuffer):
        self.real = real
        self._capture = capture

    def write(self, text):
        try:
            self.real.write(text)
        except Exception:
            pass
        try:
            self.real.flush()
        except Exception:
            pass
        self._capture.write(text)

    def flush(self):
        try:
            self.real.flush()
        except Exception:
            pass

    def isatty(self):
        try:
            return self.real.isatty()
        except Exception:
            return False

    def fileno(self):
        return self.real.fileno()

    @property
    def buffer(self):

        return getattr(self.real, "buffer", self.real)

    @property
    def encoding(self):
        return getattr(self.real, "encoding", None)

class _GUIState:
    def __init__(self):
        self.lock = threading.Lock()
        self.module = None
        self.engine = None
        self.worker = None
        self.start_time = None
        self.error = None
        self.finished = False
        self.history = []
        self.best_snapshot = None
        self.pop_snapshot = []
        self.safety_trips = []
        self.current_gen = 0
        self.total_generations = 0
        self.task_type = "regression"
        self.dataset_label = "synthetic"
        self.vectorizer = None
        self.embed_dim = 128
        self.defaults = {}

        self.dataset = None
        self.dataset_source = "synthetic"  
        self.dataset_name = "synthetic data"
        self.cli_samples = None
        self.cli_features = None

        self.base_model = None

    def is_running(self):
        return self.worker is not None and self.worker.is_alive()

state = _GUIState()
_LOG_BUF = _RingBuffer()

_DATA_X = None
_DATA_Y = None
_CKPT_DIR = Path("evo_checkpoints")

app = Flask(__name__)
logging.getLogger("werkzeug").setLevel(logging.WARNING)
app.config["MAX_CONTENT_LENGTH"] = 256 * 1024 * 1024  

def _as_int(value, default, lo, hi):
    try:
        v = int(value)
    except (TypeError, ValueError):
        v = default
    return max(lo, min(hi, v))

def _as_float(value, default, lo, hi):
    try:
        v = float(value)
    except (TypeError, ValueError):
        v = default
    return max(lo, min(hi, v))

def _best_dict(genome) -> dict:
    return {
        "id": genome.id,
        "summary": genome.summary(),
        "fitness": float(genome.fitness),
        "config": genome.config,
    }

def _pop_list(population) -> list:
    return [
        {
            "id": g.id,
            "summary": g.summary(),
            "fitness": float(g.fitness),
            "config": g.config,
        }
        for g in population
    ]

def _model_info(base) -> dict:

    if base is None:
        return {
            "source": "random",
            "name": "random population",
            "id": None,
            "summary": None,
            "config": None,
            "fitness": None,
        }
    g = base["genome"]
    return {
        "source": base["source"],
        "name": base["name"],
        "id": g.id,
        "summary": g.summary(),
        "config": g.config,
        "fitness": float(g.fitness),
    }

def _genome_from_payload(data, sem):

    if isinstance(data, dict) and isinstance(data.get("config"), dict):
        cfg = data["config"]
    else:
        cfg = data
    if not isinstance(cfg, dict):
        raise ValueError("model must be a JSON object")
    if not isinstance(cfg.get("layers"), list) or not cfg["layers"]:
        raise ValueError("model config must include a non-empty 'layers' list "
                         "(units/activation per layer)")
    genome = sem.Genome(copy.deepcopy(cfg))
    sem.SafetyGates.enforce_genome(genome)
    return genome

def _run_evolution(params: dict):
    sem = state.module
    try:

        with state.lock:
            ds = state.dataset
            base = state.base_model
            fallback_task = state.task_type
        if ds is not None:
            X, Y = ds["X"], ds["y"]
            task_type = ds["task"]
        else:
            X, Y = _DATA_X, _DATA_Y
            task_type = fallback_task

        sem.configure_genome_pool(params["max_units"], params["max_layers"])
        engine = sem.EvolutionEngine(
            pop_size=params["pop_size"],
            generations=params["generations"],
            mutation_rate=params["mutation_rate"],
            train_epochs=params["train_epochs"],
            checkpoint_dir=sem.CHECKPOINT_DIR,
            task_type=task_type,
            vectorizer=state.vectorizer,
            embed_dim=state.embed_dim,
            max_minutes=sem.SafetyGates.DEFAULT_MAX_MINUTES,
            stagnation_limit=sem.SafetyGates.STAGNATION_LIMIT,
        )
        engine.dataset_label = ds["name"] if ds is not None else state.dataset_label

        base_genome = base["genome"] if base is not None else None
        if base_genome is not None:
            sem.log(f"Seeding population from base model {base_genome.id} ({base['name']})", "info")
            engine.population = [base_genome.clone()]
            for _ in range(engine.pop_size - 1):
                engine.population.append(base_genome.mutate(mutation_rate=0.4))
            for g in engine.population:
                g.generation_born = 0

            engine.best_genome = None

        def _on_generation(stats, best_genome):
            with state.lock:
                state.history.append(dict(stats))
                if best_genome is not None:
                    state.best_snapshot = _best_dict(best_genome)
                state.pop_snapshot = _pop_list(engine.population)
                state.current_gen = engine.current_generation
                state.total_generations = engine.generations
                state.safety_trips = list(engine.safety_trips)

        engine.on_generation_complete = _on_generation

        with state.lock:
            state.engine = engine
            state.start_time = time.monotonic()
            state.error = None

        engine.run(X=X, Y=Y, reset=params["reset"] or base_genome is not None)

        with state.lock:
            state.finished = True

            state.current_gen = max(0, engine.current_generation - 1)
            state.total_generations = engine.generations
            state.history = list(engine.history)
            if engine.best_genome is not None:
                state.best_snapshot = _best_dict(engine.best_genome)
            state.pop_snapshot = _pop_list(engine.population)
            state.safety_trips = list(engine.safety_trips)
    except Exception as exc:
        import traceback

        traceback.print_exc()
        with state.lock:
            state.error = f"{type(exc).__name__}: {exc}"
            state.finished = True
    finally:
        with state.lock:
            state.worker = None

@app.route("/")
def index():
    return INDEX_HTML

@app.route("/api/config", methods=["GET"])
def api_config():
    with state.lock:
        return jsonify(dict(state.defaults))

@app.route("/api/start", methods=["POST"])
def api_start():
    payload = request.get_json(silent=True) or {}
    d = state.defaults
    params = {
        "pop_size": _as_int(payload.get("pop_size", d.get("pop_size", 8)), 8, 2, 128),
        "generations": _as_int(payload.get("generations", d.get("generations", 20)), 20, 1, 100000),
        "mutation_rate": _as_float(payload.get("mutation_rate", d.get("mutation_rate", 0.3)), 0.3, 0.0, 1.0),
        "train_epochs": _as_int(payload.get("train_epochs", d.get("train_epochs", 15)), 15, 1, 500),
        "max_units": _as_int(payload.get("max_units", d.get("max_units", 256)), 256, 8, 2048),
        "max_layers": _as_int(payload.get("max_layers", d.get("max_layers", 6)), 6, 1, 16),
        "reset": payload.get("reset") is True,
    }

    thread = threading.Thread(
        target=_run_evolution,
        args=(params,),
        daemon=True,
        name="evolution-worker",
    )

    with state.lock:
        if state.is_running():
            return jsonify(ok=False, error="An evolution run is already in progress."), 409
        state.history = []
        state.pop_snapshot = []
        state.best_snapshot = None
        state.safety_trips = []
        state.current_gen = 0
        state.total_generations = params["generations"]
        state.error = None
        state.finished = False
        state.start_time = None
        state.worker = thread
        _LOG_BUF.clear()

    thread.start()
    return jsonify(
        ok=True,
        message=(
            f"Evolution started: {params['pop_size']} genomes × "
            f"{params['generations']} generations, "
            f"{params['train_epochs']} epochs/eval."
        ),
    )

@app.route("/api/stop", methods=["POST"])
def api_stop():
    with state.lock:
        engine = state.engine
        running = state.is_running()
    if not running:
        return jsonify(ok=False, error="No evolution run is in progress."), 400
    if engine is not None:
        engine.stop_event.set()
    return jsonify(ok=True, message="Stop signal sent — the current generation will finish first.")

@app.route("/api/upload", methods=["POST"])
def api_upload():

    with state.lock:
        if state.is_running():
            return jsonify(ok=False, error="Stop the current run before changing the dataset."), 409

    f = request.files.get("file")
    if f is None or not f.filename:
        return jsonify(ok=False, error="No file selected."), 400
    name = Path(f.filename).name
    suffix = Path(name).suffix.lower()
    allowed = {".csv", ".tsv", ".txt", ".npy", ".npz"}
    if suffix not in allowed:
        return jsonify(
            ok=False,
            error=f"Unsupported file type '{suffix}'. Supported: {', '.join(sorted(allowed))}.",
        ), 400

    target = (request.form.get("target") or "").strip() or None
    task_arg = (request.form.get("task") or "auto").strip() or "auto"
    if task_arg not in ("auto", "regression", "classification"):
        return jsonify(
            ok=False,
            error=f"Invalid task {task_arg!r}. Choose auto, regression or classification.",
        ), 400
    no_header = request.form.get("no_header") == "true"
    normalize = request.form.get("normalize") != "false"
    delimiter = (request.form.get("delimiter") or "").strip() or None
    array_name = (request.form.get("array") or "").strip() or None

    uploads = _CKPT_DIR / "uploads"
    uploads.mkdir(parents=True, exist_ok=True)
    stored = uploads / f"{int(time.time())}_{name}"
    f.save(str(stored))

    try:
        data, headers = load_dataset(str(stored), delimiter, no_header, array_name)
        X, y, target_idx, target_name = select_xy(data, headers, target)
        if len(X) < 10:
            raise ValueError(
                f"dataset has only {len(X)} samples — at least 10 are required "
                "for a train/validation split"
            )
        task = task_arg
        n_classes = None
        if task == "auto":
            task, n_classes = detect_task(y)
        if task == "classification":
            if not np.allclose(y, np.round(y)) or (y < 0).any():
                raise ValueError(
                    "classification target must be non-negative integer labels (e.g. 0/1/2)"
                )
        if normalize:
            X = zscore(X)

        with state.lock:
            state.dataset = {
                "X": X,
                "y": y,
                "task": task,
                "name": name,
                "headers": headers,
                "target": target_name,
                "samples": int(X.shape[0]),
                "features": int(X.shape[1]),
                "n_classes": n_classes,
            }
            state.dataset_source = "uploaded"
            state.dataset_name = name

            state.history = []
            state.pop_snapshot = []
            state.best_snapshot = None
            state.safety_trips = []
            state.current_gen = 0
            state.total_generations = 0
            state.error = None
            state.finished = False
        return jsonify(
            ok=True,
            message=f"Loaded {name} ({X.shape[0]} samples, {X.shape[1]} features, task: {task})",
            name=name,
            samples=int(X.shape[0]),
            features=int(X.shape[1]),
            target=target_name,
            task=task,
            n_classes=n_classes,
        )
    except (FileNotFoundError, ValueError) as exc:
        stored.unlink(missing_ok=True)
        return jsonify(ok=False, error=str(exc)), 400

@app.route("/api/dataset/clear", methods=["POST"])
def api_clear_dataset():

    with state.lock:
        if state.is_running():
            return jsonify(ok=False, error="Stop the current run before changing the dataset."), 409
        state.dataset = None
        state.dataset_source = "cli" if state.cli_samples is not None else "synthetic"
        state.dataset_name = state.dataset_label if state.cli_samples is not None else "synthetic data"
        state.history = []
        state.pop_snapshot = []
        state.best_snapshot = None
        state.safety_trips = []
        state.current_gen = 0
        state.total_generations = 0
        state.error = None
        state.finished = False
    return jsonify(ok=True, message="Using the default data source again.")

@app.route("/api/models", methods=["GET"])
def api_models():

    found = []
    if _CKPT_DIR.exists():
        for p in sorted(_CKPT_DIR.rglob("best_genome.json")):
            try:
                with open(p, "r") as f:
                    data = json.load(f)
                cfg = data.get("config", data) if isinstance(data, dict) else {}
                layers = cfg.get("layers", []) if isinstance(cfg, dict) else []
                arch = ", ".join(
                    f"{l.get('units', '?')}({l.get('activation', '?')})" for l in layers
                )
                found.append({
                    "path": str(p),
                    "dir": str(p.parent),
                    "id": data.get("id") if isinstance(data, dict) else None,
                    "fitness": (data.get("fitness") if isinstance(data, dict) else None),
                    "arch": arch,
                    "num_layers": len(layers),
                })
            except Exception:
                continue
    return jsonify(ok=True, models=found)

@app.route("/api/model/select", methods=["POST"])
def api_model_select():


    sem = state.module
    payload = request.get_json(silent=True) or {}
    source = payload.get("source", "random")
    try:
        if source == "random":
            genome = None
            name = "random population"
        elif source == "saved":
            path_str = payload.get("path")
            if not path_str:
                return jsonify(ok=False, error="No model path given."), 400
            p = Path(path_str).resolve()

            if not p.is_relative_to(_CKPT_DIR.resolve()):
                return jsonify(ok=False, error="Model file must be inside the checkpoint directory."), 400
            if not p.exists():
                return jsonify(ok=False, error=f"Model file not found: {p}"), 400
            with open(p, "r") as f:
                data = json.load(f)
            genome = _genome_from_payload(data, sem)
            name = f"saved {genome.id} ({p.name})"
        elif source == "custom":
            genome = _genome_from_payload(payload.get("config"), sem)
            name = f"custom {genome.id}"
        elif source == "champion":
            with state.lock:
                snap = state.best_snapshot
            if snap is None or not snap.get("config"):
                return jsonify(ok=False, error="No champion available yet — run an evolution first."), 400
            genome = _genome_from_payload(snap["config"], sem)
            name = f"champion {genome.id}"
        else:
            return jsonify(ok=False, error=f"Unknown model source {source!r}."), 400

        with state.lock:
            if state.is_running():
                return jsonify(ok=False, error="Stop the current run before changing the model."), 409
            state.base_model = (
                {"source": source, "name": name, "genome": genome} if genome is not None else None
            )
        return jsonify(ok=True, message=f"Base model set: {name}", model=_model_info(state.base_model))
    except ValueError as exc:
        return jsonify(ok=False, error=str(exc)), 400

@app.errorhandler(413)
def _upload_too_large(_e):
    return jsonify(ok=False, error="Upload too large (max 256 MB)."), 413

@app.route("/api/status", methods=["GET"])
def api_status():
    with state.lock:
        running = state.is_running()
        elapsed = (time.monotonic() - state.start_time) if state.start_time else 0.0
        best = state.best_snapshot
        if best is not None:
            best_fitness = best["fitness"]
        elif state.history:
            best_fitness = state.history[-1].get("best_fitness", 0.0)
        else:
            best_fitness = None
        avg_fitness = state.history[-1].get("avg_fitness") if state.history else None

        ds = state.dataset
        if ds is not None:
            dataset_info = {
                "source": "uploaded",
                "name": ds["name"],
                "samples": ds["samples"],
                "features": ds["features"],
                "target": ds["target"],
                "task": ds["task"],
                "n_classes": ds["n_classes"],
            }
        else:
            dataset_info = {
                "source": state.dataset_source,
                "name": state.dataset_name,
                "samples": state.cli_samples,
                "features": state.cli_features,
                "target": None,
                "task": state.task_type,
                "n_classes": None,
            }

        return jsonify(
            {
                "running": running,
                "finished": state.finished,
                "error": state.error,
                "task_type": state.task_type,
                "dataset_label": state.dataset_label,
                "current_gen": state.current_gen,
                "total_generations": state.total_generations,
                "elapsed_sec": round(elapsed, 1),
                "best_fitness": best_fitness,
                "avg_fitness": avg_fitness,
                "history": state.history,
                "best": best,
                "population": state.pop_snapshot,
                "safety_trips": state.safety_trips,
                "logs": list(_LOG_BUF.lines),
                "dataset": dataset_info,
                "model": _model_info(state.base_model),
            }
        )

def launch_gui(
    pop_size: int = 8,
    generations: int = 20,
    mutation_rate: float = 0.3,
    train_epochs: int = 15,
    X=None,
    Y=None,
    port: int = 5000,
    task_type: str = "regression",
    vectorizer=None,
    embed_dim: int = 128,
    dataset_label: str = "synthetic",
    max_units: int = 256,
    max_layers: int = 6,
    module=None,
):


    global _DATA_X, _DATA_Y, _CKPT_DIR

    if module is None:
        import self_evolving_model as module

    _CKPT_DIR = Path(module.CHECKPOINT_DIR)

    with state.lock:
        state.module = module
        state.task_type = task_type
        state.vectorizer = vectorizer
        state.embed_dim = int(embed_dim)
        state.dataset_label = dataset_label
        state.cli_samples = int(X.shape[0]) if X is not None else None
        state.cli_features = int(X.shape[1]) if X is not None else None
        if X is not None:
            state.dataset_source = "cli"
            state.dataset_name = dataset_label
        else:
            state.dataset_source = "synthetic"
            state.dataset_name = "synthetic data"
        state.defaults = {
            "pop_size": int(pop_size),
            "generations": int(generations),
            "mutation_rate": float(mutation_rate),
            "train_epochs": int(train_epochs),
            "task_type": task_type,
            "dataset_label": dataset_label,
            "has_data": X is not None,
            "max_units": int(max_units),
            "max_layers": int(max_layers),
        }

    _DATA_X, _DATA_Y = X, Y

    sys.stdout = _TeeStream(sys.stdout, _LOG_BUF)
    sys.stderr = _TeeStream(sys.stderr, _LOG_BUF)

    print(f"🧬 EVO GUI — task: {task_type} — dataset: {dataset_label}")
    print(f"   Point your browser at  http://0.0.0.0:{int(port)}")
    print("   (In Google Cloud Shell, use the Web Preview button and set port "
          f"{int(port)}.)")

    try:
        app.run(host="0.0.0.0", port=int(port), debug=False, threaded=True, use_reloader=False)
    except OSError as exc:
        print(f"⛔ Could not bind port {port}: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

INDEX_HTML = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>🧬 Evo GUI — Self-Evolving Neural Network</title>
<style>
  :root {
    --bg: #070b13;
    --panel: rgba(17, 25, 40, 0.78);
    --panel-solid: #101826;
    --border: rgba(125, 165, 255, 0.14);
    --text: #d8e3f5;
    --muted: #7e8fb2;
    --cyan: #3ee6d0;
    --green: #5df2a0;
    --magenta: #d98cff;
    --red: #ff6b7a;
    --amber: #ffc75f;
    --mono: "JetBrains Mono", "Fira Code", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    --sans: Inter, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body { height: 100%; }
  body {
    font-family: var(--sans);
    background:
      radial-gradient(1100px 500px at 15% -10%, rgba(62, 230, 208, 0.09), transparent 60%),
      radial-gradient(900px 500px at 90% 0%, rgba(217, 140, 255, 0.08), transparent 55%),
      var(--bg);
    color: var(--text);
    min-height: 100vh;
  }
  ::-webkit-scrollbar { width: 9px; height: 9px; }
  ::-webkit-scrollbar-track { background: transparent; }
  ::-webkit-scrollbar-thumb { background: rgba(125, 165, 255, 0.22); border-radius: 6px; }
  ::-webkit-scrollbar-thumb:hover { background: rgba(125, 165, 255, 0.4); }

  
  header {
    display: flex; align-items: center; gap: 14px;
    padding: 16px 22px;
    border-bottom: 1px solid var(--border);
    background: linear-gradient(180deg, rgba(20, 30, 48, 0.55), rgba(10, 15, 26, 0.35));
    backdrop-filter: blur(8px);
    position: sticky; top: 0; z-index: 10;
  }
  .logo {
    font-size: 30px; line-height: 1;
    filter: drop-shadow(0 0 14px rgba(62, 230, 208, 0.55));
  }
  header h1 {
    font-size: 19px; font-weight: 700; letter-spacing: 0.3px;
    background: linear-gradient(90deg, var(--cyan), var(--green));
    -webkit-background-clip: text; background-clip: text; color: transparent;
  }
  .subtitle { font-size: 12.5px; color: var(--muted); margin-top: 2px; }
  .badge {
    display: inline-block; padding: 2px 9px; margin-left: 6px;
    border-radius: 999px; font-size: 11px; font-weight: 600;
    border: 1px solid rgba(125, 165, 255, 0.25); color: #a9c4ff;
    background: rgba(125, 165, 255, 0.08);
  }
  .spacer { flex: 1; }

  .pill {
    display: flex; align-items: center; gap: 9px;
    padding: 7px 15px; border-radius: 999px;
    font-size: 13px; font-weight: 600; border: 1px solid rgba(126, 143, 178, 0.35);
    color: var(--muted); background: rgba(126, 143, 178, 0.08);
    transition: all 0.25s ease;
  }
  .pill .dot { width: 9px; height: 9px; border-radius: 50%; background: #8b98b3; }
  .pill.running { color: var(--green); border-color: rgba(93, 242, 160, 0.45); background: rgba(93, 242, 160, 0.09); }
  .pill.running .dot { background: var(--green); animation: pulse 1.1s ease-in-out infinite; }
  .pill.error { color: var(--red); border-color: rgba(255, 107, 122, 0.5); background: rgba(255, 107, 122, 0.09); }
  .pill.error .dot { background: var(--red); }
  .pill.done { color: var(--amber); border-color: rgba(255, 199, 95, 0.45); background: rgba(255, 199, 95, 0.08); }
  .pill.done .dot { background: var(--amber); }
  @keyframes pulse { 0%, 100% { opacity: 1; transform: scale(1); } 50% { opacity: 0.35; transform: scale(0.7); } }

  
  main {
    display: grid; grid-template-columns: 330px 1fr; gap: 16px;
    padding: 18px; max-width: 1560px; margin: 0 auto;
  }
  @media (max-width: 1020px) { main { grid-template-columns: 1fr; } }

  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 16px;
    transition: border-color 0.2s ease, transform 0.2s ease;
  }
  .card:hover { border-color: rgba(125, 165, 255, 0.3); }
  .card h2 {
    font-size: 12px; font-weight: 700; letter-spacing: 1.4px; text-transform: uppercase;
    color: var(--muted); margin-bottom: 13px;
    display: flex; align-items: center; gap: 8px;
  }
  .card h2 .acc { color: var(--cyan); }

  aside { display: flex; flex-direction: column; gap: 16px; }
  .content { display: flex; flex-direction: column; gap: 16px; min-width: 0; }

  
  .control { margin-bottom: 13px; }
  .control label { display: block; font-size: 12px; color: var(--muted); margin-bottom: 5px; font-weight: 600; }
  .control input[type="number"] {
    width: 100%; padding: 9px 12px; border-radius: 9px;
    background: #0b1120; color: var(--text);
    border: 1px solid rgba(125, 165, 255, 0.22);
    font-family: var(--mono); font-size: 13.5px;
    outline: none; transition: border-color 0.18s ease, box-shadow 0.18s ease;
  }
  .control input[type="number"]:focus {
    border-color: var(--cyan);
    box-shadow: 0 0 0 3px rgba(62, 230, 208, 0.15);
  }
  .check { display: flex; align-items: center; gap: 9px; font-size: 13px; color: var(--muted); cursor: pointer; margin-bottom: 15px; }
  .check input { accent-color: var(--cyan); width: 15px; height: 15px; cursor: pointer; }

  .btn {
    width: 100%; padding: 12px; border: none; border-radius: 10px;
    font-family: var(--sans); font-size: 14px; font-weight: 700; cursor: pointer;
    transition: all 0.18s ease; letter-spacing: 0.2px;
  }
  .btn:disabled { opacity: 0.4; cursor: not-allowed; transform: none !important; box-shadow: none !important; }
  .btn-start {
    background: linear-gradient(135deg, #12d9b4, #23c55e);
    color: #04130c;
    box-shadow: 0 6px 22px rgba(34, 197, 94, 0.35);
    margin-bottom: 10px;
  }
  .btn-start:hover:not(:disabled) { transform: translateY(-1px); box-shadow: 0 10px 30px rgba(34, 197, 94, 0.5); }
  .btn-stop {
    background: linear-gradient(135deg, #ff5f6d, #ff2d55);
    color: #fff;
    box-shadow: 0 6px 22px rgba(255, 45, 85, 0.3);
  }
  .btn-stop:hover:not(:disabled) { transform: translateY(-1px); box-shadow: 0 10px 30px rgba(255, 45, 85, 0.45); }

  .hint { font-size: 11px; color: var(--muted); margin-top: 12px; line-height: 1.55; }

  
  .stats { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }
  @media (max-width: 720px) { .stats { grid-template-columns: repeat(2, 1fr); } }
  .stat { padding: 14px 16px; }
  .stat-label { display: block; font-size: 11px; font-weight: 700; letter-spacing: 1.2px; text-transform: uppercase; color: var(--muted); margin-bottom: 6px; }
  .stat-value { font-family: var(--mono); font-size: 22px; font-weight: 700; }
  .stat.best .stat-value { color: var(--cyan); text-shadow: 0 0 18px rgba(62, 230, 208, 0.4); }
  .stat.avg .stat-value { color: var(--magenta); }
  .stat.time .stat-value { color: var(--green); }
  .stat.gen .stat-value { color: var(--text); }
  .gen-progress { height: 5px; border-radius: 4px; background: rgba(125, 165, 255, 0.12); margin-top: 9px; overflow: hidden; }
  .gen-progress .fill {
    height: 100%; border-radius: 4px; width: 0%;
    background: linear-gradient(90deg, var(--cyan), var(--green));
    transition: width 0.5s ease;
    box-shadow: 0 0 10px rgba(62, 230, 208, 0.6);
  }

  .safety-banner {
    display: none; padding: 11px 15px; border-radius: 10px;
    background: rgba(255, 199, 95, 0.09); border: 1px solid rgba(255, 199, 95, 0.35);
    color: var(--amber); font-size: 13px; font-weight: 600;
  }
  .safety-banner.show { display: block; }

  
  .chart-card canvas { display: block; width: 100%; height: 230px; }
  .chart-card .chart-scroll { overflow-x: auto; }

  
  .table-wrap { max-height: 300px; overflow-y: auto; border-radius: 10px; border: 1px solid rgba(125, 165, 255, 0.1); }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
  thead th {
    position: sticky; top: 0; z-index: 2;
    background: #0d1524; color: var(--muted);
    text-align: left; padding: 9px 12px;
    font-size: 11px; letter-spacing: 1.1px; text-transform: uppercase;
    border-bottom: 1px solid var(--border);
  }
  tbody td { padding: 8px 12px; border-bottom: 1px solid rgba(125, 165, 255, 0.07); vertical-align: middle; }
  tbody tr { transition: background 0.15s ease; }
  tbody tr:hover { background: rgba(62, 230, 208, 0.05); }
  tbody tr.top { background: rgba(62, 230, 208, 0.06); }
  .rank { color: var(--muted); font-family: var(--mono); }
  .gid { color: #a9c4ff; }
  .mono { font-family: var(--mono); }
  .chips { display: flex; flex-wrap: wrap; gap: 4px; }
  .chip {
    font-family: var(--mono); font-size: 11px;
    padding: 2px 7px; border-radius: 6px;
    background: rgba(62, 230, 208, 0.09); border: 1px solid rgba(62, 230, 208, 0.25);
    color: var(--cyan);
  }
  .chip i { font-style: normal; opacity: 0.7; }
  .meta { display: block; font-size: 11px; color: var(--muted); margin-top: 4px; font-family: var(--mono); }
  .fbar { min-width: 110px; }
  .bar { height: 7px; border-radius: 5px; background: rgba(125, 165, 255, 0.12); overflow: hidden; }
  .bar-fill {
    height: 100%; border-radius: 5px;
    background: linear-gradient(90deg, var(--cyan), var(--green));
    transition: width 0.4s ease;
  }
  .fit { text-align: right; color: var(--green); font-weight: 600; }
  .empty { color: var(--muted); text-align: center; padding: 22px !important; font-size: 13px; }

  
  .best-head { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 12px; gap: 8px; }
  .best-id { font-family: var(--mono); font-size: 15px; color: var(--green); word-break: break-all; }
  .best-fit { font-family: var(--mono); font-size: 24px; font-weight: 800; color: var(--cyan); text-shadow: 0 0 20px rgba(62, 230, 208, 0.45); }
  #best-genome .chips { margin-bottom: 10px; }
  #best-genome .meta { font-size: 12px; margin-top: 0; }

  
  .dataset-info { font-size: 12.5px; }
  .dataset-info .row {
    display: flex; justify-content: space-between; align-items: baseline; gap: 10px;
    padding: 5px 0; border-bottom: 1px solid rgba(125, 165, 255, 0.07);
  }
  .dataset-info .row:last-child { border-bottom: none; }
  .dataset-info .k { color: var(--muted); white-space: nowrap; }
  .dataset-info .v { font-family: var(--mono); color: var(--text); text-align: right; word-break: break-all; }
  .src-badge {
    display: inline-block; padding: 2px 9px; border-radius: 999px;
    font-size: 10.5px; font-weight: 700; letter-spacing: 0.6px; text-transform: uppercase;
  }
  .src-uploaded { background: rgba(62, 230, 208, 0.12); color: var(--cyan); border: 1px solid rgba(62, 230, 208, 0.35); }
  .src-cli { background: rgba(217, 140, 255, 0.12); color: var(--magenta); border: 1px solid rgba(217, 140, 255, 0.35); }
  .src-synthetic { background: rgba(126, 143, 178, 0.12); color: var(--muted); border: 1px solid rgba(126, 143, 178, 0.3); }
  .upload-box { margin-top: 13px; }
  .upload-box input[type="file"] {
    width: 100%; padding: 9px; border-radius: 9px;
    background: #0b1120; color: var(--text);
    border: 1px dashed rgba(125, 165, 255, 0.35);
    font-size: 12px; margin-bottom: 10px; cursor: pointer;
  }
  .upload-box input[type="file"]:hover { border-color: rgba(62, 230, 208, 0.6); }
  .upload-row { display: flex; gap: 8px; margin-bottom: 10px; }
  .upload-row input, .upload-row select {
    flex: 1; min-width: 0; padding: 8px 10px; border-radius: 9px;
    background: #0b1120; color: var(--text);
    border: 1px solid rgba(125, 165, 255, 0.22);
    font-family: var(--mono); font-size: 12px; outline: none;
    transition: border-color 0.18s ease, box-shadow 0.18s ease;
  }
  .upload-row input:focus, .upload-row select:focus {
    border-color: var(--cyan); box-shadow: 0 0 0 3px rgba(62, 230, 208, 0.14);
  }
  .btn-upload {
    background: linear-gradient(135deg, #12b8e8, #3ee6d0); color: #04131a;
    box-shadow: 0 6px 22px rgba(62, 230, 208, 0.3); margin-bottom: 8px;
  }
  .btn-upload:hover:not(:disabled) { transform: translateY(-1px); box-shadow: 0 10px 30px rgba(62, 230, 208, 0.45); }
  .btn-ghost {
    background: transparent; color: var(--muted);
    border: 1px solid rgba(126, 143, 178, 0.35);
  }
  .btn-ghost:hover:not(:disabled) { color: var(--text); border-color: rgba(126, 143, 178, 0.6); }
  #upload-msg.ok { color: var(--green); }
  #upload-msg.err { color: var(--red); }
  #upload-msg { transition: color 0.2s ease; }

  
  .model-box { margin-top: 13px; }
  .model-box .control-label {
    display: block; font-size: 11px; color: var(--muted);
    font-weight: 600; margin: 12px 0 6px;
  }
  .model-box .control-label:first-child { margin-top: 0; }
  .model-box textarea {
    width: 100%; min-height: 108px; resize: vertical;
    padding: 9px 10px; border-radius: 9px;
    background: #0b1120; color: var(--text);
    border: 1px solid rgba(125, 165, 255, 0.22);
    font-family: var(--mono); font-size: 11px; line-height: 1.5;
    outline: none; transition: border-color 0.18s ease, box-shadow 0.18s ease;
  }
  .model-box textarea:focus {
    border-color: var(--cyan); box-shadow: 0 0 0 3px rgba(62, 230, 208, 0.14);
  }
  .btn.small { padding: 9px 10px; font-size: 12.5px; width: auto; margin: 0; }
  .btn-ghost.small { flex: 0 0 auto; }
  .model-row { display: flex; gap: 8px; margin-bottom: 10px; }
  .model-row select {
    flex: 1; min-width: 0; padding: 8px 10px; border-radius: 9px;
    background: #0b1120; color: var(--text);
    border: 1px solid rgba(125, 165, 255, 0.22);
    font-family: var(--mono); font-size: 12px; outline: none;
  }
  .model-row select:focus { border-color: var(--cyan); }
  .btn-cyan {
    background: linear-gradient(135deg, #d98cff, #8b5cf6); color: #170b22;
    box-shadow: 0 6px 22px rgba(139, 92, 246, 0.3); margin-bottom: 8px;
  }
  .btn-cyan:hover:not(:disabled) { transform: translateY(-1px); box-shadow: 0 10px 30px rgba(139, 92, 246, 0.45); }
  #model-msg.ok { color: var(--green); }
  #model-msg.err { color: var(--red); }
  #model-msg { transition: color 0.2s ease; }

  
  .log-card pre {
    font-family: var(--mono); font-size: 11.8px; line-height: 1.55;
    max-height: 250px; overflow-y: auto;
    background: #080d18; border: 1px solid rgba(125, 165, 255, 0.1);
    border-radius: 10px; padding: 12px 14px;
    white-space: pre-wrap; word-break: break-word;
    color: #aebdd9;
  }
  .log-card pre div { padding: 0; }
  .log-card pre div:first-child { color: #8aa0c8; }

  footer { text-align: center; padding: 10px 0 22px; color: #4d5c7c; font-size: 12px; }
  footer code { font-family: var(--mono); color: #7e8fb2; }
</style>
</head>
<body>

<header>
  <div class="logo">🧬</div>
  <div>
    <h1>Self-Evolving Neural Network</h1>
    <div class="subtitle">
      Evolutionary architecture search
      <span class="badge" id="task-type">—</span>
      <span class="badge" id="dataset-badge">—</span>
    </div>
  </div>
  <div class="spacer"></div>
  <div class="pill" id="status-pill"><span class="dot"></span><span id="pill-text">Idle</span></div>
</header>

<main>
  <aside>
    <section class="card">
      <h2><span class="acc">▶</span> Run Configuration</h2>
      <div class="control">
        <label for="pop">Population size</label>
        <input id="pop" type="number" min="2" max="128" value="8">
      </div>
      <div class="control">
        <label for="gens">Generations</label>
        <input id="gens" type="number" min="1" max="100000" value="20">
      </div>
      <div class="control">
        <label for="mut">Mutation rate</label>
        <input id="mut" type="number" min="0" max="1" step="0.05" value="0.3">
      </div>
      <div class="control">
        <label for="epochs">Epochs per evaluation</label>
        <input id="epochs" type="number" min="1" max="500" value="15">
      </div>
      <label class="check"><input id="reset" type="checkbox"> Start fresh (ignore checkpoints)</label>
      <button class="btn btn-start" id="start-btn">▶ &nbsp;Start Evolution</button>
      <button class="btn btn-stop" id="stop-btn" disabled>■ &nbsp;Stop</button>
      <p class="hint">Safety gates stay armed during GUI runs: hard ceilings on layers / units / params, plus the stagnation halt. Progress &amp; checkpoints are saved to <code>evo_checkpoints/</code> exactly like CLI runs.</p>
    </section>

    <section class="card">
      <h2><span class="acc">📂</span> Dataset</h2>
      <div id="dataset-panel"><div class="empty">Loading…</div></div>
      <div class="upload-box">
        <input type="file" id="file-input" accept=".csv,.tsv,.txt,.npy,.npz">
        <div class="upload-row">
          <input id="target-col" type="text" placeholder="target col (name / index)" title="Target column: header name or index (default: last column)">
          <select id="task-sel" title="Task type">
            <option value="auto">task: auto</option>
            <option value="regression">regression</option>
            <option value="classification">classification</option>
          </select>
        </div>
        <div class="upload-row">
          <input id="array-name" type="text" placeholder=".npz array name (optional)" title="For .npz files: which array to load (default: first)">
        </div>
        <label class="check"><input id="normalize" type="checkbox" checked> z-score features before training</label>
        <button class="btn btn-upload" id="upload-btn">⬆ &nbsp;Upload &amp; Use</button>
        <button class="btn btn-ghost" id="clear-btn">✕ &nbsp;Use default data</button>
        <p class="hint" id="upload-msg">Supports CSV / TSV / TXT / NPY / NPZ. Uploads are stored under <code>evo_checkpoints/uploads/</code>.</p>
      </div>
    </section>

    <section class="card">
      <h2><span class="acc">🤖</span> Model</h2>
      <div id="model-panel"><div class="empty">Loading…</div></div>
      <div class="model-box">
        <label class="control-label">Start from a saved model</label>
        <div class="model-row">
          <select id="saved-model"><option value="">— saved models —</option></select>
          <button class="btn btn-ghost small" id="load-saved-btn">Load</button>
        </div>
        <label class="control-label">…or paste a custom architecture (JSON)</label>
        <textarea id="custom-json" spellcheck="false" placeholder='{"layers":[{"units":64,"activation":"relu","dropout":0.1,"batch_norm":false},{"units":32,"activation":"tanh","dropout":0.1,"batch_norm":false}],"learning_rate":0.001,"optimizer":"adam","batch_size":32}'></textarea>
        <button class="btn btn-cyan" id="custom-btn">✎ &nbsp;Use custom model</button>
        <button class="btn btn-ghost" id="champion-btn">🏆 &nbsp;Use champion as base</button>
        <button class="btn btn-ghost" id="random-btn">🎲 &nbsp;Random base</button>
        <p class="hint" id="model-msg">The active model seeds the next run (like <code>--continue</code>). Selecting one starts a fresh run from it.</p>
      </div>
    </section>

    <section class="card">
      <h2><span class="acc">🏆</span> Champion Genome</h2>
      <div id="best-genome"><div class="empty">No champion yet — run evolution to find one.</div></div>
    </section>
  </aside>

  <section class="content">
    <div class="stats">
      <div class="card stat gen">
        <span class="stat-label">Generation</span>
        <span class="stat-value" id="st-gen">—</span>
        <div class="gen-progress"><div class="fill" id="gen-fill"></div></div>
      </div>
      <div class="card stat best">
        <span class="stat-label">Best Fitness</span>
        <span class="stat-value" id="st-best">—</span>
      </div>
      <div class="card stat avg">
        <span class="stat-label">Avg Fitness</span>
        <span class="stat-value" id="st-avg">—</span>
      </div>
      <div class="card stat time">
        <span class="stat-label">Elapsed</span>
        <span class="stat-value" id="st-time">—</span>
      </div>
    </div>

    <div class="safety-banner" id="safety-banner"></div>

    <div class="card chart-card">
      <h2><span class="acc">📈</span> Fitness Over Generations</h2>
      <div class="chart-scroll"><canvas id="chart"></canvas></div>
    </div>

    <div class="card">
      <h2><span class="acc">🧬</span> Population</h2>
      <div class="table-wrap">
        <table>
          <thead>
            <tr><th>#</th><th>Genome</th><th>Architecture</th><th>Fitness</th><th style="text-align:right">Score</th></tr>
          </thead>
          <tbody id="pop-body"><tr><td colspan="5" class="empty">Press <b>Start Evolution</b> — the population appears after the first evaluation.</td></tr></tbody>
        </table>
      </div>
    </div>

    <div class="card log-card">
      <h2><span class="acc">⌨</span> Console</h2>
      <pre id="console"><div>Waiting for the run to start…</div></pre>
    </div>
  </section>
</main>

<footer>🧬 <b>Evo GUI</b> — live dashboard for <code>self_evolving_model.py</code> · evolution runs in a background thread · stop = graceful (current generation finishes)</footer>

<script>
const $ = id => document.getElementById(id);
let logCount = 0;
let lastHistory = [];


function esc(s) {
  return String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}
function fmt(n) {
  if (n === null || n === undefined || isNaN(n)) return '—';
  const a = Math.abs(n);
  if (a >= 100) return n.toFixed(1);
  if (a >= 1) return n.toFixed(2);
  return n.toFixed(4);
}
function fmtTime(sec) {
  if (sec === null || sec === undefined || isNaN(sec)) return '—';
  sec = Math.max(0, Math.floor(sec));
  const m = Math.floor(sec / 60), s = sec % 60;
  return m + ':' + String(s).padStart(2, '0');
}
function archChips(cfg) {
  const layers = (cfg && cfg.layers) || [];
  return layers.map(l => '<span class="chip">' + (l.units ?? '?') + '<i>' + esc(l.activation || '?') + '</i></span>').join('');
}
function hyperMeta(cfg) {
  if (!cfg) return '';
  return 'lr ' + cfg.learning_rate + ' · ' + cfg.optimizer + ' · bs ' + cfg.batch_size +
         (cfg.top3_features ? ' · top3 [' + cfg.top3_features.join(',') + ']' : '');
}


function setPill(mode, text) {
  const pill = $('status-pill');
  pill.classList.remove('running', 'error', 'done');
  if (mode) pill.classList.add(mode);
  $('pill-text').textContent = text;
}


function drawChart(history) {
  const canvas = $('chart');
  const wrap = canvas.parentElement;
  const w = Math.max(320, wrap.clientWidth - 2);
  const h = 230;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = w * dpr;
  canvas.height = h * dpr;
  canvas.style.width = w + 'px';
  canvas.style.height = h + 'px';
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  if (!history || !history.length) {
    ctx.fillStyle = '#7e8fb2';
    ctx.font = '13px ' + getComputedStyle(document.body).fontFamily;
    ctx.textAlign = 'center';
    ctx.fillText('No generations evaluated yet — press Start Evolution', w / 2, h / 2);
    return;
  }

  const padL = 52, padR = 16, padT = 14, padB = 26;
  const plotW = w - padL - padR, plotH = h - padT - padB;

  let maxV = 1;
  history.forEach(s => { maxV = Math.max(maxV, s.best_fitness || 0, s.avg_fitness || 0); });
  maxV *= 1.15;

  const x = i => padL + (history.length === 1 ? plotW / 2 : (i / (history.length - 1)) * plotW);
  const y = v => padT + plotH - (v / maxV) * plotH;

  
  ctx.strokeStyle = 'rgba(140,160,200,0.13)';
  ctx.fillStyle = '#6b7c9e';
  ctx.font = '10px ' + getComputedStyle(document.body).fontFamily;
  ctx.textAlign = 'right';
  ctx.lineWidth = 1;
  for (let g = 0; g <= 4; g++) {
    const v = maxV * g / 4, yy = y(v);
    ctx.beginPath(); ctx.moveTo(padL, yy); ctx.lineTo(w - padR, yy); ctx.stroke();
    ctx.fillText(fmt(v), padL - 7, yy + 3);
  }
  ctx.textAlign = 'center';
  ctx.fillStyle = '#6b7c9e';
  ctx.fillText('generation →  (' + history.length + ')', w / 2, h - 7);

  
  function line(key, color, fill, dash) {
    ctx.save();
    if (fill) {
      ctx.beginPath();
      history.forEach((s, i) => { const px = x(i), py = y(s[key] || 0); i ? ctx.lineTo(px, py) : ctx.moveTo(px, py); });
      ctx.lineTo(x(history.length - 1), y(0));
      ctx.lineTo(x(0), y(0));
      ctx.closePath();
      const grad = ctx.createLinearGradient(0, padT, 0, padT + plotH);
      grad.addColorStop(0, color + '30');
      grad.addColorStop(1, color + '00');
      ctx.fillStyle = grad;
      ctx.fill();
    }
    ctx.beginPath();
    history.forEach((s, i) => { const px = x(i), py = y(s[key] || 0); i ? ctx.lineTo(px, py) : ctx.moveTo(px, py); });
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.2;
    ctx.lineJoin = 'round';
    ctx.shadowColor = color;
    ctx.shadowBlur = 10;
    if (dash) ctx.setLineDash(dash);
    ctx.stroke();
    ctx.restore();
  }
  line('best_fitness', '#3ee6d0', true, null);
  line('avg_fitness', '#d98cff', false, [5, 5]);

  
  const li = history.length - 1;
  ctx.beginPath();
  ctx.arc(x(li), y(history[li].best_fitness || 0), 4.5, 0, Math.PI * 2);
  ctx.fillStyle = '#3ee6d0';
  ctx.shadowColor = '#3ee6d0';
  ctx.shadowBlur = 12;
  ctx.fill();
}


function renderPopulation(pop) {
  const tb = $('pop-body');
  if (!pop || !pop.length) {
    tb.innerHTML = '<tr><td colspan="5" class="empty">Population appears after the first evaluation.</td></tr>';
    return;
  }
  const maxF = Math.max.apply(null, pop.map(p => p.fitness || 0).concat([1e-9]));
  tb.innerHTML = pop.map((p, i) => {
    const pct = Math.max(0, Math.min(100, ((p.fitness || 0) / maxF) * 100));
    return '<tr class="' + (i === 0 ? 'top' : '') + '">' +
      '<td class="rank">' + (i + 1) + '</td>' +
      '<td class="gid mono">' + esc(p.id) + '</td>' +
      '<td><div class="chips">' + archChips(p.config) + '</div><span class="meta">' + esc(hyperMeta(p.config)) + '</span></td>' +
      '<td class="fbar"><div class="bar"><div class="bar-fill" style="width:' + pct.toFixed(1) + '%"></div></div></td>' +
      '<td class="fit mono">' + fmt(p.fitness) + '</td>' +
      '</tr>';
  }).join('');
}


function renderBest(best) {
  const el = $('best-genome');
  if (!best) {
    el.innerHTML = '<div class="empty">No champion yet — run evolution to find one.</div>';
    return;
  }
  el.innerHTML =
    '<div class="best-head">' +
      '<div class="best-id mono">' + esc(best.id) + '</div>' +
      '<div class="best-fit">' + fmt(best.fitness) + '</div>' +
    '</div>' +
    '<div class="chips">' + archChips(best.config) + '</div>' +
    '<span class="meta">' + esc(hyperMeta(best.config)) + '</span>';
}


function renderDataset(ds) {
  const panel = $('dataset-panel');
  const cls = ds && (ds.source === 'uploaded' || ds.source === 'cli') ? 'src-' + ds.source : 'src-synthetic';
  const name = ds && ds.name ? ds.name : 'synthetic data';
  panel.innerHTML =
    '<div class="dataset-info">' +
      '<div class="row"><span class="k">Source</span><span class="v"><span class="src-badge ' + cls + '">' + esc(ds ? ds.source : 'synthetic') + '</span></span></div>' +
      '<div class="row"><span class="k">File</span><span class="v">' + esc(name) + '</span></div>' +
      '<div class="row"><span class="k">Samples</span><span class="v">' + (ds && ds.samples != null ? ds.samples : '—') + '</span></div>' +
      '<div class="row"><span class="k">Features</span><span class="v">' + (ds && ds.features != null ? ds.features : '—') + '</span></div>' +
      '<div class="row"><span class="k">Target</span><span class="v">' + (ds && ds.target ? esc(ds.target) : '—') + '</span></div>' +
      '<div class="row"><span class="k">Task</span><span class="v">' + (ds && ds.task ? esc(ds.task) : '—') + (ds && ds.n_classes ? ' · ' + ds.n_classes + ' classes' : '') + '</span></div>' +
    '</div>';
}

function flashMsg(text, isErr) {
  const m = $('upload-msg');
  m.textContent = text;
  m.className = 'hint ' + (isErr ? 'err' : 'ok');
  clearTimeout(m._t);
  m._t = setTimeout(() => { m.textContent = ''; m.className = 'hint'; }, 6000);
}

async function uploadDataset() {
  const input = $('file-input');
  if (!input.files || !input.files.length) { flashMsg('Choose a file first.', true); return; }
  const fd = new FormData();
  fd.append('file', input.files[0]);
  fd.append('target', $('target-col').value.trim());
  fd.append('task', $('task-sel').value);
  fd.append('array', $('array-name').value.trim());
  fd.append('no_header', 'false');
  fd.append('normalize', $('normalize').checked ? 'true' : 'false');
  const btn = $('upload-btn');
  btn.disabled = true;
  btn.textContent = '⏳ Loading…';
  try {
    const r = await fetch('/api/upload', { method: 'POST', body: fd });
    const j = await r.json();
    if (!r.ok) {
      flashMsg('⛔ ' + (j.error || 'upload failed'), true);
    } else {
      flashMsg('✅ ' + (j.message || 'loaded'));
      input.value = '';
    }
  } catch (e) {
    flashMsg('⛔ upload error: ' + e, true);
  }
  btn.disabled = false;
  btn.textContent = '⬆  Upload & Use';
}

async function clearDataset() {
  try {
    const r = await fetch('/api/dataset/clear', { method: 'POST' });
    const j = await r.json();
    if (!r.ok) flashMsg('⛔ ' + (j.error || 'failed'), true);
    else flashMsg('✅ Using the default data source again.');
  } catch (e) {
    flashMsg('⛔ clear error: ' + e, true);
  }
}


function renderModel(m) {
  const panel = $('model-panel');
  if (!m || m.source === 'random') {
    panel.innerHTML =
      '<div class="dataset-info">' +
        '<div class="row"><span class="k">Base</span><span class="v"><span class="src-badge src-synthetic">random</span></span></div>' +
        '<div class="row"><span class="k">Population</span><span class="v">random genomes</span></div>' +
      '</div>';
    return;
  }
  const cls = 'src-' + (m.source === 'saved' ? 'cli' : 'uploaded');
  panel.innerHTML =
    '<div class="dataset-info">' +
      '<div class="row"><span class="k">Base</span><span class="v"><span class="src-badge ' + cls + '">' + esc(m.source) + '</span></span></div>' +
      '<div class="row"><span class="k">Model</span><span class="v" style="word-break:break-all">' + esc(m.id || m.name) + '</span></div>' +
      '<div class="row"><span class="k">Architecture</span><span class="v"><span class="chips">' + archChips(m.config) + '</span></span></div>' +
      '<div class="row"><span class="k">Hyperparams</span><span class="v">' + esc(hyperMeta(m.config)) + '</span></div>' +
      (m.fitness != null ? '<div class="row"><span class="k">Fitness</span><span class="v">' + fmt(m.fitness) + '</span></div>' : '') +
    '</div>';
}

function modelFlash(text, isErr) {
  const m = $('model-msg');
  m.textContent = text;
  m.className = 'hint ' + (isErr ? 'err' : 'ok');
  clearTimeout(m._t);
  m._t = setTimeout(() => { m.textContent = ''; m.className = 'hint'; }, 6000);
}

async function loadModels() {
  try {
    const r = await fetch('/api/models');
    const j = await r.json();
    const models = j.models || [];
    $('saved-model').innerHTML = '<option value="">— saved models —</option>' + models.map(mp =>
      '<option value="' + esc(mp.path) + '">' + esc((mp.arch || mp.id || 'model')) + ' · ' + esc(mp.dir) + '</option>'
    ).join('');
  } catch (e) {  }
}

async function selectModel(source, extra) {
  const body = { source: source };
  if (source === 'saved') body.path = extra;
  if (source === 'custom') body.config = extra;
  try {
    const r = await fetch('/api/model/select', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body)
    });
    const j = await r.json();
    if (!r.ok) modelFlash('⛔ ' + (j.error || 'failed'), true);
    else modelFlash('✅ ' + (j.message || 'set'));
  } catch (e) {
    modelFlash('⛔ model error', true);
  }
}

function loadSavedModel() {
  const sel = $('saved-model');
  if (!sel.value) { modelFlash('Pick a saved model first.', true); return; }
  selectModel('saved', sel.value);
}

function useCustomModel() {
  let cfg;
  try {
    cfg = JSON.parse($('custom-json').value || '{}');
  } catch (e) {
    modelFlash('⛔ Invalid JSON: ' + e.message, true);
    return;
  }
  selectModel('custom', cfg);
}


function renderConsole(logs) {
  const el = $('console');
  if (!logs || !logs.length) return;
  const pinned = el.scrollTop + el.clientHeight >= el.scrollHeight - 40;
  for (let i = logCount; i < logs.length; i++) {
    const div = document.createElement('div');
    div.textContent = logs[i];
    el.appendChild(div);
  }
  logCount = logs.length;
  while (el.childElementCount > 900) el.removeChild(el.firstChild);
  if (pinned) el.scrollTop = el.scrollHeight;
}


function render(s) {
  const running = !!s.running;

  
  if (s.error) setPill('error', 'Error');
  else if (running) setPill('running', 'Evolving…');
  else if (s.finished) setPill('done', 'Finished');
  else setPill(null, 'Idle');

  
  $('start-btn').disabled = running;
  $('stop-btn').disabled = !running;
  ['pop', 'gens', 'mut', 'epochs', 'reset'].forEach(id => { $(id).disabled = running; });

  
  $('upload-btn').disabled = running;
  $('clear-btn').disabled = running;
  ['file-input', 'target-col', 'task-sel', 'array-name', 'normalize'].forEach(id => { $(id).disabled = running; });
  renderDataset(s.dataset);

  
  $('load-saved-btn').disabled = running;
  $('custom-btn').disabled = running;
  $('champion-btn').disabled = running;
  $('random-btn').disabled = running;
  ['saved-model', 'custom-json'].forEach(id => { $(id).disabled = running; });
  renderModel(s.model);
  $('dataset-badge').textContent =
    (s.dataset && s.dataset.source !== 'synthetic' && s.dataset.name)
      ? '📦 ' + s.dataset.name
      : '⚙ synthetic data';
  $('task-type').textContent = s.task_type || '—';

  
  const gen = s.total_generations ? (s.current_gen + 1) : 0;
  $('st-gen').textContent = s.total_generations ? gen + ' / ' + s.total_generations : '—';
  $('gen-fill').style.width = s.total_generations ? Math.min(100, (gen / s.total_generations) * 100) + '%' : '0%';
  $('st-best').textContent = fmt(s.best_fitness);
  $('st-avg').textContent = fmt(s.avg_fitness);
  $('st-time').textContent = fmtTime(s.elapsed_sec);

  
  const banner = $('safety-banner');
  if (s.safety_trips && s.safety_trips.length) {
    banner.classList.add('show');
    banner.textContent = '⛔ Halted by safety gate: ' + s.safety_trips.join('; ');
  } else {
    banner.classList.remove('show');
  }

  lastHistory = s.history || [];
  drawChart(lastHistory);
  renderPopulation(s.population);
  renderBest(s.best);
  renderConsole(s.logs);
}


async function startRun() {
  const body = {
    pop_size: parseInt($('pop').value, 10),
    generations: parseInt($('gens').value, 10),
    mutation_rate: parseFloat($('mut').value),
    train_epochs: parseInt($('epochs').value, 10),
    reset: $('reset').checked
  };
  try {
    const r = await fetch('/api/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body)
    });
    const j = await r.json();
    if (!r.ok) { setPill('error', j.error || 'Failed to start'); return; }
    logCount = 0;
    $('console').innerHTML = '';
    setPill('running', 'Evolving…');
  } catch (e) {
    setPill('error', 'Connection error');
  }
}

async function stopRun() {
  try {
    await fetch('/api/stop', { method: 'POST' });
  } catch (e) {  }
}

async function poll() {
  try {
    const r = await fetch('/api/status');
    const s = await r.json();
    render(s);
  } catch (e) {  }
  setTimeout(poll, 1200);
}


(async () => {
  try {
    const c = await (await fetch('/api/config')).json();
    $('pop').value = c.pop_size;
    $('gens').value = c.generations;
    $('mut').value = c.mutation_rate;
    $('epochs').value = c.train_epochs;
    $('task-type').textContent = c.task_type;
    $('dataset-badge').textContent = c.has_data ? '📦 ' + c.dataset_label : '⚙ synthetic data';
  } catch (e) {  }

  $('start-btn').addEventListener('click', startRun);
  $('stop-btn').addEventListener('click', stopRun);
  $('upload-btn').addEventListener('click', uploadDataset);
  $('clear-btn').addEventListener('click', clearDataset);
  $('load-saved-btn').addEventListener('click', loadSavedModel);
  $('custom-btn').addEventListener('click', useCustomModel);
  $('champion-btn').addEventListener('click', () => selectModel('champion', null));
  $('random-btn').addEventListener('click', () => selectModel('random', null));
  loadModels();
  window.addEventListener('resize', () => drawChart(lastHistory));
  poll();
})();
</script>
</body>
</html>
'''
