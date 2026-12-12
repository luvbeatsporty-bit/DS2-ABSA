import json
import os
import random
from pathlib import Path

import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
FAMILY_ALIASES = {
    "tag": "tagbert",
    "tagbert": "tagbert",
    "para": "paraphrase",
    "paraphrase": "paraphrase",
    "inst": "instructabsa",
    "instruct": "instructabsa",
    "instructabsa": "instructabsa",
}


def project_path(*parts):
    root = Path(os.environ.get("DS2_PROJECT_DIR", REPO_ROOT))
    return root.joinpath(*parts)


def env_path(name, default):
    return Path(os.environ.get(name, project_path(default)))


def output_path(*parts):
    return env_path("DS2_OUTPUT_DIR", "outputs").joinpath(*parts)


def ensure_parent(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def family_name(family):
    try:
        return FAMILY_ALIASES[family]
    except KeyError as exc:
        raise ValueError(f"Unsupported model family: {family}") from exc


def data_type_name(data_type):
    aliases = {"gen": "key", "aug": "ins"}
    return aliases.get(data_type, data_type)


def ckpt_path(filename, family):
    path = Path(filename)
    if path.is_absolute() or path.parent != Path("."):
        return path
    return output_path("checkpoints", family_name(family), filename)


def data_file(domain, filename):
    return env_path("DS2_DATA_DIR", "data") / domain / filename


def normalized_output_file(domain, dataset, num_shots, engine, data_type):
    filename = f"{dataset}{num_shots}_{engine}_{data_type_name(data_type)}.json"
    return (
        env_path("DS2_NORMALIZED_OUTPUT_DIR", "outputs/data_synthetic_norm")
        / domain
        / filename
    )


def refined_output_file(family, domain, dataset, num_shots, engine, data_type, iteration):
    filename = f"{dataset}{num_shots}_{engine}_{data_type_name(data_type)}.json"
    return (
        env_path("DS2_REFINED_OUTPUT_DIR", "outputs/data_synthetic_refined")
        / family_name(family)
        / f"iter{iteration}"
        / domain
        / filename
    )


def synthetic_file(domain, dataset, num_shots, engine, data_type, iteration=0, family="instructabsa"):
    filename = f"{dataset}{num_shots}_{engine}_{data_type_name(data_type)}.json"
    if int(iteration) == 0:
        return env_path("DS2_SYNTHETIC_NORM_DIR", "data_synthetic_norm") / domain / filename

    generated = refined_output_file(
        family, domain, dataset, num_shots, engine, data_type, iteration
    )
    release = (
        env_path("DS2_SYNTHETIC_RELEASE_DIR", "data_synthetic_refined")
        / family_name(family)
        / domain
        / filename
    )
    # Analysis experiments (e.g. Table 5) must score the *released* refined data.
    # A locally regenerated iter-k file would silently take precedence otherwise.
    if os.environ.get("DS2_FORCE_RELEASE_REFINED") == "1" and release.exists():
        return release
    if generated.exists() or family_name(family) == "tagbert":
        return generated

    return release


def prediction_file(family, domain, dataset, num_shots, engine, data_type, iteration):
    filename = f"{domain}_{dataset}{num_shots}_{engine}_{data_type}_iter{iteration}.csv"
    return output_path("predictions", family_name(family), filename)


def read_json(path):
    with open(path, "r", encoding="utf-8-sig") as file:
        return json.load(file)


def write_json(path, value):
    path = ensure_parent(path)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(value, file, indent=4, ensure_ascii=False)


def seed_everything(seed=42):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True


readJson = read_json
writeJson = write_json
