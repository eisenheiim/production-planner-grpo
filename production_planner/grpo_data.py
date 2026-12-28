r"""Pack everything ``train_grpo.ipynb`` needs into one zip file.

    python -m production_planner.grpo_data

- ``adapter/``: the SFT weights, converted from MLX to PEFT
- ``train.json``: new questions that are in no other set, without 4 x 3 questions
- ``valid.json``: the 100 questions held back from SFT, ``test.json``: the 700 test questions
"""

import argparse
import json
import random
import shutil
import zipfile
from pathlib import Path

from production_planner.planner import canonical, enumerate_valid, from_dict, make_problem

HERE = Path(__file__).parent
RUNS = Path.home() / "planner-runs"
COUNTS = {"easy": 100, "medium": 600, "hard": 1300}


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


def new_questions(splits, counts=COUNTS, seed=4242):
    """Questions that are in no set of ``splits``, also not with other job or machine names."""
    rng, made = random.Random(seed), []
    seen = {canonical(from_dict(item["problem"])) for part in splits.values() for item in part}
    for level, count in counts.items():
        goal = len(made) + count
        while len(made) < goal:
            problem = make_problem(rng, level)
            if canonical(problem) in seen:
                continue
            times = [time for _, time in enumerate_valid(problem)]
            if len(set(times)) > 1:  # otherwise every plan is equally good
                seen.add(canonical(problem))
                made.append({"level": level, "problem": problem.as_dict(), "optimum": min(times)})
    rng.shuffle(made)
    return made


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--adapter", type=Path, default=RUNS / "sft_main")
    parser.add_argument("--out", type=Path, default=RUNS / "grpo_gpu")
    args = parser.parse_args()
    splits = json.loads((HERE / "splits.json").read_text())
    convert(args.adapter, args.out / "adapter")
    sets = {"train": new_questions(splits), "valid": json.loads((RUNS / "sft_data" / "valid_items.json").read_text()),
            "test": splits["test"] + splits["transfer_test"]}
    for name, items in sets.items():
        (args.out / f"{name}.json").write_text(json.dumps(items))
        print(name, len(items), "questions")
    for name in ("grpo.py", "planner.py", "stage2.py"):
        shutil.copy(HERE / name, args.out / name)
    target = args.out.with_name("planner_grpo.zip")
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        for path in [*(args.out / n for n in ("grpo.py", "planner.py", "stage2.py", "train.json", "valid.json", "test.json")), *sorted((args.out / "adapter").iterdir())]:
            z.write(path, path.relative_to(args.out))
    print(target, f"{target.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
