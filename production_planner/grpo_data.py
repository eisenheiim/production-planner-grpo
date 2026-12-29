"""Prepare the folder that GRPO training runs in. ``train_grpo.ipynb`` calls this.

    python -m production_planner.grpo_data --out run

- ``adapter/``: the SFT weights that GRPO starts from
- ``train.json``: 2,000 new questions, without 4 x 3 questions
- ``train_hard.json``: 1,600 other questions, most of them with few best plans
- ``valid.json``: 100 questions held back from SFT
- ``check.json``: 500 new questions to compare models with, because 100 are too few for small differences
- ``test.json``: the 700 test questions, to use once at the end

No question is in two of these sets, also not with other job or machine names.
"""

import argparse
import json
import random
import shutil
import tempfile
from pathlib import Path

from production_planner.planner import canonical, enumerate_valid, from_dict, make_problem
from production_planner.sft_data import build

HERE = Path(__file__).parent
TRAIN = {"easy": 100, "medium": 600, "hard": 1300}
HARD = {"medium": 100, "hard": 300}
HARD_RARE = {"medium": 300, "hard": 900}
CHECK = {"easy": 50, "medium": 225, "hard": 225}
RARE = {"medium": 0.06, "hard": 0.02}  # largest share of usable plans that are the best one


def convert(source, target):
    """Write an MLX LoRA adapter as a PEFT adapter. MLX adds scale * A * B, PEFT adds alpha / r * B * A."""
    import numpy as np
    from safetensors.numpy import load_file, save_file

    settings = json.loads((source / "adapter_config.json").read_text())["lora_parameters"]
    weights = {}
    for name, value in load_file(source / "adapters.safetensors").items():
        weights["base_model.model." + name.replace(".lora_a", ".lora_A.weight").replace(".lora_b", ".lora_B.weight")] = np.ascontiguousarray(value.T)
    config = {"peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": "Qwen/Qwen3-1.7B", "r": settings["rank"],
              "lora_alpha": settings["scale"] * settings["rank"], "lora_dropout": 0.0, "bias": "none", "inference_mode": True,
              "target_modules": sorted({n.split(".")[-3] for n in weights}), "layers_pattern": "layers",
              "layers_to_transform": sorted({int(n.split(".layers.")[1].split(".")[0]) for n in weights})}
    target.mkdir(parents=True, exist_ok=True)
    save_file(weights, target / "adapter_model.safetensors", metadata={"format": "pt"})
    (target / "adapter_config.json").write_text(json.dumps(config, indent=1))


def new_questions(splits, counts=TRAIN, seed=4242, rare=False):
    """Questions that are in no set of ``splits``, also not with other job or machine names.

    ``rare`` keeps only questions where few plans are the best one.
    """
    rng, made = random.Random(seed), []
    seen = {canonical(from_dict(item["problem"])) for part in splits.values() for item in part}
    for level, count in counts.items():
        goal = len(made) + count
        while len(made) < goal:
            problem = make_problem(rng, level)
            if canonical(problem) in seen:
                continue
            times = [time for _, time in enumerate_valid(problem)]
            if rare and times.count(min(times)) > RARE[level] * len(times):
                continue
            if len(set(times)) > 1:  # otherwise every plan is equally good
                seen.add(canonical(problem))
                made.append({"level": level, "problem": problem.as_dict(), "optimum": min(times)})
    rng.shuffle(made)
    return made


def question_sets(splits):
    with tempfile.TemporaryDirectory() as folder:
        build(HERE / "splits.json", Path(folder))
        valid = json.loads((Path(folder) / "valid_items.json").read_text())
    train = new_questions(splits)
    check = new_questions({**splits, "new": train}, CHECK, seed=777)
    used = {**splits, "new": train, "check": check}
    rare = new_questions(used, HARD_RARE, seed=2024, rare=True)
    hard = rare + new_questions({**used, "rare": rare}, HARD, seed=2025)
    random.Random(1).shuffle(hard)
    return {"train": train, "train_hard": hard, "valid": valid, "check": check, "test": splits["test"] + splits["transfer_test"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--adapter", type=Path, default=HERE.parent / "adapters" / "sft", help="SFT weights, in PEFT or MLX form")
    parser.add_argument("--out", type=Path, default=Path("run"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.adapter / "adapters.safetensors").exists():
        convert(args.adapter, args.out / "adapter")
    else:
        shutil.copytree(args.adapter, args.out / "adapter", dirs_exist_ok=True)
    for name, items in question_sets(json.loads((HERE / "splits.json").read_text())).items():
        (args.out / f"{name}.json").write_text(json.dumps(items))
        print(f"{name}.json: {len(items)} questions")
    for name in ("grpo.py", "planner.py", "stage2.py"):
        shutil.copy(HERE / name, args.out / name)


if __name__ == "__main__":
    main()
