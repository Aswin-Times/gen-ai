# Adapted from the Gemma and Drex Kaggle starters by Martyna Plomecka.
# Apache 2.0. Shared offline setup, practice only. See starters/NOTICE.md.
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def prepare_practice(name):
    root = Path("/kaggle/input")
    if not root.is_dir() or not Path("/kaggle/working").is_dir():
        raise RuntimeError("Run in a private Kaggle notebook with the official inputs.")
    if os.getenv("KAGGLE_IS_COMPETITION_RERUN"):
        raise RuntimeError("Practice only. This notebook has no submission server.")

    def required(pattern, label):
        first = next(root.rglob(pattern), None)
        if first is None:
            raise FileNotFoundError(f"Attach {label} from the linked starter. Missing {pattern}.")
        return first

    harness = required("gga/protocol.py", "the competition data").parents[1]
    kit = required("kit/wheels", "the offline kit").parent
    gemma = name == "Gemma"
    pattern = "gemma-4-31b-it-qat-w4a16-ct/*/model.safetensors" if gemma else "readout.safetensors"
    weights = required(pattern, f"the {name} model").parent
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Select the RTX PRO 6000 accelerator in Kaggle settings.")

    print("Preparing the bundled browser and offline packages")
    browsers = Path(tempfile.mkdtemp(prefix="gga-")) / "browsers"
    shutil.copytree(kit / "browsers", browsers)
    subprocess.run(["chmod", "-R", "u+x", str(browsers)], check=True)
    packages = ["playwright", "compressed-tensors"] if gemma else ["playwright"]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index",
                    "--find-links", str(kit / "wheels"), *packages], check=True)
    debs = sorted((kit / "debs").glob("*.deb"))
    if not debs:
        raise FileNotFoundError("Expected Chromium dependencies under kit/debs.")
    subprocess.run(["dpkg", "-i", *map(str, debs)], check=True, stdout=subprocess.DEVNULL)
    subprocess.Popen(["Xvfb", ":99", "-screen", "0", "1920x1080x24"],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    os.environ.update(GGA_ROOT=str(harness), GGA_SEED="0", DISPLAY=":99",
                      PLAYWRIGHT_BROWSERS_PATH=str(browsers))
    sys.path.insert(0, str(harness))

    # Parallel reads warm the notebook's file cache before loading the model.
    print(f"Loading {name} on {torch.cuda.get_device_name(0)}")
    size = 64 * 2**20
    def warm(piece):
        path, offset = piece
        with path.open("rb") as stream:
            stream.seek(offset)
            stream.read(size)

    pieces = ((p, off) for p in weights.glob("*.safetensors")
              for off in range(0, p.stat().st_size, size))
    with ThreadPoolExecutor(16) as pool:
        list(pool.map(warm, pieces))

    if gemma:
        from compressed_tensors.offload import remove_dispatch
        from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor
        proc = AutoProcessor.from_pretrained(weights)
        config = AutoConfig.from_pretrained(weights)
        config.quantization_config["dequantize"] = True
        loaded = AutoModelForImageTextToText.from_pretrained(
            weights, config=config, dtype=torch.bfloat16, device_map="cuda")
        remove_dispatch(loaded)
        return loaded, proc

    sys.path.insert(0, str(weights / "code"))
    from drex_max.model import DecisionModel
    return DecisionModel(weights), None
