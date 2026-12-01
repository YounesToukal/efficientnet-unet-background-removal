# build_notebooks.py - writes the two Kaggle notebooks from the scripts of the repository, saving each script to disk
# with a %%writefile cell so that every notebook runs on its own, and should be run again after any script changes.
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
KAGGLE = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
          "language_info": {"name": "python"}}


def code(s):
    return nbf.v4.new_code_cell(s.strip("\n"))


def script(name):
    return nbf.v4.new_code_cell(f"%%writefile {name}\n" + (ROOT / name).read_text())


def notebook(path, cells, accelerator):
    nb = nbf.v4.new_notebook()
    for i, c in enumerate(cells):
        c.id = f"cell-{i}"                    # stable ids, so rebuilding an unchanged notebook changes nothing
    nb.cells = cells
    nb.metadata = dict(KAGGLE, kaggle={"accelerator": accelerator, "isInternetEnabled": accelerator == "none",
                                       "language": "python", "sourceType": "notebook", "isGpuEnabled": accelerator != "none"})
    nbf.write(nb, ROOT / "notebooks" / path)


# ---------------------------------------------------------------------------------------------------------------
#  1 · Prepare the data
# ---------------------------------------------------------------------------------------------------------------
PREPARE_MD = """# 1 · Prepare P3M-10k

This notebook prepares the data for the training notebook, which can then work without the original zip and without
Internet. It downloads P3M-10k from the link of its official repository ([JizhiziLi/P3M](https://github.com/JizhiziLi/P3M)),
resizes every image and alpha matte to 320 × 320, and saves them as uint8 arrays together with the ImageNet weights of
EfficientNet-B0.

Since the download needs Internet but no GPU, the notebook runs with the accelerator set to **None** and **Internet**
turned on, and running it means accepting the
[release agreement](https://jizhizili.github.io/files/p3m_dataset_agreement/P3M-10k_Dataset_Release_Agreement.pdf) of
P3M-10k. When the run ends, open the version's **Output** and click **New Dataset** to turn the result into a
**private** dataset, which then becomes the input of `2_train_and_evaluate` and contains the files listed below.

| Output | Content |
|---|---|
| `train_images.npy`, `train_alpha.npy` | the 9,421 training images and their alpha mattes |
| `p500p_*.npy`, `p500np_*.npy` | the two test sets, P3M-500-P (faces blurred) and P3M-500-NP (faces not blurred) |
| `manifest.json` | file names, original sizes, and the 500 training images held out to choose the best epoch |
| `efficientnet_b0_imagenet.pth` | the encoder's ImageNet weights (torchvision) |"""

PREPARE_SETTINGS = """
ZIP  = "/tmp/P3M-10k.zip"        # downloaded there (5.8 GB, not part of the output)
OUT  = "/kaggle/working/p3m"     # becomes the dataset
SIZE = 320                       # training and evaluation size
"""

PREPARE_RUN = """
!python prepare_data.py --zip {ZIP} --out {OUT} --size {SIZE}
!du -sh {OUT}
"""

notebook("1_prepare_data.ipynb", [nbf.v4.new_markdown_cell(PREPARE_MD), code(PREPARE_SETTINGS),
                                  script("prepare_data.py"), code(PREPARE_RUN)], "none")

# ---------------------------------------------------------------------------------------------------------------
#  2 · Train and evaluate
# ---------------------------------------------------------------------------------------------------------------
SETTINGS = """
# ══════════════════════════════════════════════════════════════════════════
#  Settings. The defaults follow the protocol of the README (20 epochs, batch 10, Adam 1e-4).
# ══════════════════════════════════════════════════════════════════════════
import time
SESSION_T0 = time.time()        # Kaggle's 12 hours run from the start of the session

MODELS        = {models}   # trained one after the other, then evaluated
SEED          = 1
EPOCHS        = 20
BATCH         = 10              # images per step, shared by the GPUs (5 per T4)
LR            = 1e-4
TIME_BUDGET_H = 11.25           # nothing starts unless it ends before this; with less than 12 h of weekly GPU quota
                                # left, set it to the remaining quota minus 0.75
NCCL_P2P_DISABLE = True         # the T4s exchange gradients through host memory (safe default on Kaggle)
{extra}
INPUT_ROOT   = "/kaggle/input"
OUTPUT_DIR   = "/kaggle/working"
POLL_SECONDS = 300              # progress print interval
EXTRA_ARGS   = []               # quick tests only, e.g. ["--max-images", "200", "--stop-after-epochs", "1"]
"""

LIB = """
# ══════════════════════════════════════════════════════════════════════════
#  Find the data, carry runs forward from the previous version, train a model on every GPU, and run an evaluation
#  only if it ends before the deadline.
# ══════════════════════════════════════════════════════════════════════════
import os, sys, glob, json, shutil, subprocess
import torch

RUN = os.path.join(OUTPUT_DIR, "run")
EVAL, IMAGES = os.path.join(OUTPUT_DIR, "eval"), os.path.join(OUTPUT_DIR, "images")
DEADLINE = SESSION_T0 + TIME_BUDGET_H * 3600


def find_data(key):
    \"\"\"the folder made by 1_prepare_data (its manifest has this key)\"\"\"
    found = [os.path.dirname(p) for p in glob.glob(os.path.join(INPUT_ROOT, "**", "manifest.json"), recursive=True)
             if key in json.load(open(p))]
    assert len(found) == 1, f"expected one folder made by 1_prepare_data with '{key}' under {INPUT_ROOT}, found {found}"
    return found[0]


def read_log(path):
    return json.load(open(path)) if os.path.exists(path) else {"history": []}


def model_log(model):
    return read_log(os.path.join(RUN, "logs", f"{model}_s{SEED}.json"))


def trained(model):
    return model_log(model).get("status") == "trained"


def carry(model):
    \"\"\"copies this model's run and evaluations from the most advanced earlier version among the inputs\"\"\"
    tag = f"{model}_s{SEED}"
    if os.path.exists(os.path.join(RUN, "logs", f"{tag}.json")):
        return
    logs = glob.glob(os.path.join(INPUT_ROOT, "**", "run", "logs", f"{tag}.json"), recursive=True)
    if not logs:
        return
    src = os.path.dirname(os.path.dirname(os.path.dirname(max(logs, key=lambda p: len(read_log(p)["history"])))))
    for sub, pattern in (("run", f"**/{tag}*"), ("eval", f"{model}_*")):
        for f in glob.glob(os.path.join(src, sub, pattern), recursive=True):
            if os.path.isfile(f):
                dst = os.path.join(OUTPUT_DIR, os.path.relpath(f, src))
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy2(f, dst)
    print(f"{tag}: continuing from {src} ({len(model_log(model)['history'])} epochs done)")


def train(model, script, data_dir, extra=()):
    \"\"\"one model on every GPU, until it is trained or its next epoch would not end before the deadline\"\"\"
    n_gpu = max(torch.cuda.device_count(), 1)
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={n_gpu}", script,
           "--model", model, "--seed", str(SEED), "--epochs", str(EPOCHS), "--batch", str(BATCH), "--lr", str(LR),
           "--data-dir", data_dir, "--out-dir", RUN, "--deadline", str(DEADLINE)] + list(extra) + EXTRA_ARGS
    log_path = os.path.join(OUTPUT_DIR, f"train_{model}.log")
    env = dict(os.environ, NCCL_P2P_DISABLE="1" if NCCL_P2P_DISABLE else "0")
    with open(log_path, "a") as log:
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        last = time.time()
        while p.poll() is None:
            time.sleep(5)
            if time.time() - last >= POLL_SECONDS:
                lines = open(log_path).read().splitlines()
                print(lines[-1] if lines else "starting...", flush=True)
                last = time.time()
    lines = open(log_path).read().splitlines()
    print("\\n".join(l for l in lines[-25:] if l.startswith(("[", "ALL DONE", "NOT FINISHED"))), flush=True)
    assert p.returncode == 0, f"training {model} failed: see {log_path}\\n" + "\\n".join(lines[-30:])
    return trained(model)


def evaluate(model, minutes=5):
    \"\"\"scores the best epoch on the two test sets; skipped if an earlier version did it, left to the next version
    if it would not end in time\"\"\"
    if os.path.exists(os.path.join(EVAL, f"{model}_summary.json")):
        return True
    if time.time() + minutes * 60 > DEADLINE:
        return False
    subprocess.run([sys.executable, "evaluate.py", "--model", model, "--out", EVAL, "--data-dir", DATA_DIR,
                    "--weights", os.path.join(RUN, "ckpt", f"{model}_s{SEED}_best.pth")], check=True)
    return True


DATA_DIR = find_data("size")
"""
TRAIN_MD = """# 2 · Train and evaluate

This notebook trains the three networks of the README one after the other on Kaggle's two T4s, scores each of them on
the two P3M-10k test sets, and draws the figures of the README. To keep the comparison fair, every network follows the
same protocol, with 320 × 320 images, batches of 10 images split over the two GPUs, Adam with a learning rate of 1e-4
and 20 epochs, after each of which the 500 held-out training images are scored so that the weights of the best epoch
can be kept.

| Model | Network |
|---|---|
| `effunet` | the EfficientNet U-Net, with an EfficientNet-B0 encoder, a residual U-Net decoder and deep supervision |
| `u2net` | U²-Net (Qin et al., 2020) |
| `unet` | U-Net (Ronneberger et al., 2015) |

The notebook runs with the accelerator set to **GPU T4 x2** and reads the dataset made by `1_prepare_data`, which you
add in the right panel through **Add Input**, **Your Work** and **Datasets**. Clicking **Save Version → Save & Run All
(Commit)** then starts the run, in which an epoch or an evaluation only begins if it can end before `TIME_BUDGET_H`, so
that every version stops before Kaggle's 12-hour limit. When a version ends with `NOT FINISHED`, adding its output as an
input as well, from **Notebooks**, and running **Save & Run All** again lets the work continue where it stopped.

At the end, the weights, logs and resume states are in `run/`, the test scores and probability maps in `eval/`, and the
figures of the README in `images/`, next to the training logs."""

TRAIN_RUN = """
import numpy as np
import figures as Fg

done = True
for m in MODELS:                                  # 1. train, one model after the other
    carry(m)
    if not trained(m) and not train(m, "train.py", DATA_DIR):
        done = False
        break
for m in MODELS if done else []:                  # 2. score the best epoch on the two test sets
    done = evaluate(m)
    if not done:
        break

if done:                                          # 3. figures and scores
    logs = {m: model_log(m) for m in MODELS}
    summaries = {m: json.load(open(os.path.join(EVAL, f"{m}_summary.json"))) for m in MODELS}
    os.makedirs(IMAGES, exist_ok=True)
    Fg.architecture(os.path.join(IMAGES, "architecture.png"))
    Fg.curves(logs, os.path.join(IMAGES, "validation_iou.png"))
    Fg.scores(summaries, os.path.join(IMAGES, "test_scores.png"))
    images = np.load(os.path.join(DATA_DIR, "p500p_images.npy"), mmap_mode="r")
    alpha = np.load(os.path.join(DATA_DIR, "p500p_alpha.npy"), mmap_mode="r")
    probs = {m: np.load(os.path.join(EVAL, f"{m}_p500p_probs.npy"), mmap_mode="r") for m in MODELS}
    Fg.examples(images, alpha, probs, EXAMPLES, os.path.join(IMAGES, "examples.png"))

    print(f"{'model':10s} {'set':11s} " + " ".join(f"{k:>9s}" for k in ("iou", "precision", "recall", "dice", "mae")))
    for m, s in summaries.items():
        for key in ("p500p", "p500np"):
            print(f"{m:10s} {s[key]['set']:11s} " + " ".join(f"{s[key][k]:9.4f}" for k in ("iou", "precision", "recall", "dice", "mae")))
    for m, log in logs.items():
        print(f"{m}: {log['params']:,} parameters, best epoch {log['best_epoch']} of {log['epochs']}")
print("ALL DONE" if done else "NOT FINISHED, so add this version's output as an input and run Save & Run All again")
"""

TRAIN_EXTRA = """EXAMPLES      = [0, 1, 2, 3]    # P3M-500-P images shown in the example figure
"""

notebook("2_train_and_evaluate.ipynb", [nbf.v4.new_markdown_cell(TRAIN_MD),
                                        code(SETTINGS.format(models='["effunet", "u2net", "unet"]', extra=TRAIN_EXTRA)),
                                        script("u2net.py"), script("models.py"), script("data.py"), script("train.py"),
                                        script("evaluate.py"), script("figures.py"), code(LIB), code(TRAIN_RUN)],
         "nvidiaTeslaT4")
