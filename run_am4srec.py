"""Train or replay a single AM4SRec run with the installed RecBole package."""
import argparse
import importlib.util
import json
import logging
import os
from pathlib import Path
import sys
from tempfile import mkdtemp

import numpy as np
import recbole
import torch
from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.trainer import Trainer
from recbole.utils import init_seed

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "recbole/model/sequential_recommender/am4srec.py"
DEFAULTS = ROOT / "recbole/properties/model/AM4SRec.yaml"


def load_model_class():
    spec = importlib.util.spec_from_file_location("release_am4srec", MODEL_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.AM4SRec


class RunTrainer(Trainer):
    def _full_sort_batch_eval(self, batch):
        # The target may repeat an item seen in the prefix.
        interaction, _, users, items = batch
        return super()._full_sort_batch_eval((interaction, None, users, items))

    def _save_checkpoint(self, epoch, verbose=True, **kwargs):
        # Only tensors and primitive metadata are needed for inference.
        path = Path(self.checkpoint_dir) / f"epoch-{epoch + 1}.pt"
        payload = dict(state_dict=self.model.state_dict(), epoch=epoch,
                       dataset=self.config["dataset"], seed=self.config["seed"])
        with path.open("xb") as stream:
            torch.save(payload, stream)
        self.saved_model_file = str(path)
        logging.info("Validation improved at epoch %s. Saved %s", epoch + 1, path)


def build_config(dataset, seed, directory):
    model = load_model_class()
    files = [str(DEFAULTS), str(ROOT / f"am4srec_{dataset}.yaml")]
    options = {"checkpoint_dir": str(directory)}
    if seed is not None:
        options["seed"] = seed
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        visible = os.environ["CUDA_VISIBLE_DEVICES"].split(",")[0]
        options["gpu_id"] = visible
        options["use_gpu"] = visible not in ("", "-1")
    # Do not let RecBole parse the launcher's arguments a second time.
    previous = sys.argv
    try:
        sys.argv = previous[:1]
        config = Config(model=model, dataset=dataset, config_file_list=files,
                        config_dict=options)
    finally:
        sys.argv = previous
    return model, config


def check_inputs(config, dataset):
    folder = Path(config["data_path"])
    manifest = folder / "tokens.json"
    tokens = list(map(str, dataset.field2id_token[dataset.iid_field]))
    if manifest.is_file():
        order = json.loads(manifest.read_text(encoding="utf-8"))["tokens"]
        if list(map(str, order)) != tokens:
            raise ValueError("Item order differs from the feature manifest")
    else:
        logging.warning("No tokens.json supplied. Only feature dimensions and PAD can be checked.")
    for key, width in (("text_feature_path", 30), ("image_feature_path", 50),
                       ("anchor_text_feature_path", 4), ("anchor_image_feature_path", 4)):
        data = np.load(config[key], mmap_mode="r", allow_pickle=False)
        if data.shape != (len(tokens), width, 768) or np.any(data[0] != 0):
            raise ValueError(f"Check shape or padding in {key}")
    logging.info("Input checks passed for %d rows including PAD", len(tokens))


def restore(model, path, config, trusted=False):
    # Legacy RecBole checkpoints include pickled Python configuration objects.
    saved = torch.load(path, map_location="cpu", mmap=True, weights_only=not trusted)
    meta = saved.get("config", saved)
    if meta["dataset"] != config["dataset"] or meta["seed"] != config["seed"]:
        raise ValueError("Checkpoint dataset or seed mismatch")
    model.load_state_dict(saved["state_dict"], strict=True)
    return int(saved["epoch"]) + 1


def run(args):
    if recbole.__version__ != "1.2.1":
        raise RuntimeError("This release requires RecBole 1.2.1")
    root = ROOT / "runs"
    root.mkdir(exist_ok=True)
    directory = Path(mkdtemp(prefix=args.dataset + "-", dir=root))
    model_type, config = build_config(args.dataset, args.seed, directory)
    device = config["device"]
    logging.info("Python %s, PyTorch %s, RecBole %s, device %s",
                 sys.version.split()[0], torch.__version__, recbole.__version__, device)
    logging.info("Run directory %s", directory)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    init_seed(config["seed"], config["reproducibility"])
    dataset = create_dataset(config)
    train, valid, test = data_preparation(config, dataset)
    check_inputs(config, train.dataset)
    init_seed(config["seed"], config["reproducibility"])
    model = model_type(config, train.dataset).to(device)
    trainer = RunTrainer(config, model)
    weight = model.prior_w
    if args.checkpoint:
        path = args.checkpoint
    else:
        # Early stopping used the original, unadjusted validation scores.
        model.prior_w = 0.0
        if args.smoke:
            trainer.epochs = 1
        trainer.fit(train, valid, saved=True, show_progress=config["show_progress"])
        path = trainer.saved_model_file
    epoch = restore(model, path, config, args.trust_legacy)
    model.prior_w = 0.0 if args.no_prior else weight
    result = dict(dataset=args.dataset, seed=config["seed"], epoch=epoch,
                  n0=model.prior_n0, w=model.prior_w,
                  validation=trainer.evaluate(valid, load_best_model=False))
    if not args.smoke:
        result["test"] = trainer.evaluate(test, load_best_model=False)
    if device.type == "cuda":
        logging.info("Peak reserved memory %.1f MiB", torch.cuda.max_memory_reserved() / 2**20)
    output = json.dumps(result, indent=2, allow_nan=False)
    with (directory / "metrics.json").open("x", encoding="utf-8") as stream:
        stream.write(output + "\n")
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("art", "electronics", "office"), required=True)
    parser.add_argument("--seed", type=int, help="Override the seed in the dataset YAML")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="Train one epoch and skip testing")
    mode.add_argument("--checkpoint", type=Path, help="Evaluate saved weights without training")
    parser.add_argument("--trust-legacy", action="store_true",
                        help="Allow pickle only for a trusted local legacy RecBole checkpoint")
    parser.add_argument("--no-prior", action="store_true", help="Report unadjusted scores")
    args = parser.parse_args()
    if args.trust_legacy and not args.checkpoint:
        parser.error("--trust-legacy requires --checkpoint")
    if args.checkpoint:
        args.checkpoint = args.checkpoint.resolve(strict=True)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    os.chdir(ROOT)
    run(args)


if __name__ == "__main__":
    main()

