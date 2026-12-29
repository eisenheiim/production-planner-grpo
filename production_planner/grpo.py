"""GRPO training of the production planner and its test, for a GPU. ``train_grpo.ipynb`` runs this.

    python grpo.py test  --name sft --adapter adapter --out results
    python grpo.py train --adapter adapter --out results
    python grpo.py test  --name grpo --adapter results/adapter_grpo --out results
    python grpo.py test  --name untrained --out results          # no adapter: answers directly

The model writes several plans for each question. ``planner.py`` scores every plan
with best possible time / time of the plan, and 0 for a plan that cannot be used.
Training makes the plans that beat their group more likely. The correct plan is never shown.
"""

import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import torch

try:
    from production_planner.planner import earliest_start_shortest_step, from_dict, makespan, score_answer
    from production_planner.stage2 import prompt_for, zero_reason
except ImportError:  # on Colab and Kaggle the files lie next to each other
    from planner import earliest_start_shortest_step, from_dict, makespan, score_answer
    from stage2 import prompt_for, zero_reason

LONGEST = 320
LEVELS = {"easy": "2 x 2", "medium": "3 x 2", "hard": "3 x 3", "transfer": "4 x 3"}


def check(item, text):
    """The reward of an answer, and whether the finish time it worked out is the real one."""
    problem = from_dict(item["problem"])
    score, detail = score_answer(text, problem, item["optimum"])
    said = re.search(r"Total completion: (\d+)", text)
    real = re.search(r"answer (\d+)$", detail)
    return {"score": score, "zero_reason": zero_reason(text, problem, score), "true_time": bool(said and real and said[1] == real[1])}


def training_reward(score, others=1.0):
    """The best plan keeps its full score. ``others`` below 1 lowers every other plan, so the best one stands out."""
    return score if score == 1 else others * score


def precision():
    if not torch.cuda.is_available():
        return torch.float32
    return torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16


def load(args, trainable=False):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=precision())
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter, is_trainable=trainable)
    return model.to("cuda" if torch.cuda.is_available() else "cpu"), tokenizer


def chat(tokenizer, item, thinking=True):
    return tokenizer.apply_chat_template([{"role": "user", "content": prompt_for(item)}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=thinking)


def test(args):
    """Always takes the most likely next token, so the same model gives the same score again."""
    items = json.loads(Path(f"{args.questions}.json").read_text())[: args.limit]
    model, tokenizer = load(args)
    model.eval()
    # The untrained model does not know the short worked form and never finishes when it reasons freely.
    prompts = [chat(tokenizer, item, thinking=bool(args.adapter)) for item in items]
    order, rows, began = sorted(range(len(items)), key=lambda i: len(prompts[i])), {}, time.time()
    for a in range(0, len(order), args.batch):
        part = order[a : a + args.batch]
        inputs = tokenizer([prompts[i] for i in part], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            made = model.generate(**inputs, max_new_tokens=LONGEST, do_sample=False, temperature=None, top_p=None, top_k=None)
        for i, text in zip(part, tokenizer.batch_decode(made[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)):
            rows[i] = {"level": items[i]["level"], "answer": text, **check(items[i], text)}
        print(f"{len(rows)}/{len(items)} questions, {time.time() - began:.0f} s", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.questions}_{args.name}.json").write_text(json.dumps([rows[i] for i in range(len(items))], indent=1))
    show(args, items)


def show(args, items):
    """One table with every model tested on these questions, and the simple rule."""
    rule = []
    for item in items:
        problem = from_dict(item["problem"])
        rule.append({"level": item["level"], "score": item["optimum"] / makespan(problem, earliest_start_shortest_step(problem))})
    tables = {p.stem.split("_", 1)[1]: json.loads(p.read_text()) for p in sorted(args.out.glob(f"{args.questions}_*.json"))}
    print(f"\n{'model':12s}{'size':8s}{'questions':>10s}{'reward':>9s}{'optimal':>9s}{'score 0':>9s}{'true time':>11s}")
    for name, rows in {**tables, "simple rule": rule}.items():
        for level in [*dict.fromkeys(r["level"] for r in rows), "all"]:
            part = [r for r in rows if level in (r["level"], "all")]
            share = lambda right: f"{100 * sum(map(right, part)) / len(part):.1f}%"
            true = share(lambda r: r["true_time"]) if "true_time" in part[0] else "-"
            print(f"{name:12s}{LEVELS.get(level, level):8s}{len(part):10d}{sum(r['score'] for r in part) / len(part):9.3f}"
                  f"{share(lambda r: r['score'] == 1):>9s}{share(lambda r: r['score'] == 0):>9s}{true:>11s}")


def train(args):
    from datasets import Dataset
    from transformers import PrinterCallback, TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    model, tokenizer = load(args, trainable=True)
    items = json.loads(Path(args.data).read_text())
    # The question goes in as text, because a table column cannot hold questions of different sizes.
    data = Dataset.from_list([{"prompt": chat(tokenizer, item), "item": json.dumps(item)} for item in items])
    recent, history = defaultdict(list), args.out / "history.jsonl"

    def plan_reward(completions, item, **_):
        checks = [check(json.loads(i), text) for i, text in zip(item, completions)]
        for c in checks:
            recent["plan score"].append(c["score"])
            recent["optimal"].append(c["score"] == 1)
            recent["score 0"].append(c["score"] == 0)
            recent["true time"].append(c["true_time"])
        for a in range(0, len(checks), args.generations):  # a group with equal rewards teaches nothing
            recent["useful groups"].append(len({c["score"] for c in checks[a : a + args.generations]}) > 1)
        return [training_reward(c["score"], args.others) for c in checks]

    class Progress(TrainerCallback):
        def on_train_begin(self, _, state, control, **kwargs):
            self.first, self.began = state.global_step, time.time()

        def on_log(self, _, state, control, logs=None, **kwargs):
            if logs and "reward" in logs:
                shares = {k: sum(v) / len(v) for k, v in recent.items()}
                recent.clear()
                left = (time.time() - self.began) / (state.global_step - self.first) * (state.max_steps - state.global_step) / 60
                print(f"step {state.global_step}/{state.max_steps}: reward {float(logs['reward']):.3f}, "
                      + ", ".join(f"{k} {100 * v:.0f}%" for k, v in shares.items()) + f", about {left:.0f} min left", flush=True)
                with history.open("a") as f:  # for the chart in the blog post
                    f.write(json.dumps({"step": state.global_step, "reward": float(logs["reward"]), **shares}) + "\n")

    args.out.mkdir(parents=True, exist_ok=True)
    size = args.prompts * args.generations
    settings = GRPOConfig(
        output_dir=str(args.out / "checkpoints"), max_steps=args.steps, learning_rate=args.rate, lr_scheduler_type="constant", warmup_steps=0,
        per_device_train_batch_size=args.small_batch, gradient_accumulation_steps=size // args.small_batch, num_generations=args.generations,
        max_completion_length=LONGEST, temperature=1.0, mask_truncated_completions=True, gradient_checkpointing=True, max_grad_norm=0.5,
        fp16=precision() == torch.float16, bf16=precision() == torch.bfloat16, logging_steps=5 if args.steps >= 10 else 1,
        save_steps=args.save_steps, save_total_limit=2, report_to="none", disable_tqdm=True, seed=0)
    trainer = GRPOTrainer(model=model, reward_funcs=plan_reward, args=settings, train_dataset=data, processing_class=tokenizer, callbacks=[Progress()])
    trainer.remove_callback(PrinterCallback)
    began = time.time()
    trainer.train(resume_from_checkpoint=any((args.out / "checkpoints").glob("checkpoint-*")))
    trainer.model.save_pretrained(args.out / "adapter_grpo")
    print(f"saved {args.out / 'adapter_grpo'}, {(time.time() - began) / 60:.0f} min")
    if torch.cuda.is_available():
        print(f"peak memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("job", choices=("test", "train"))
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--adapter", help="trained weights to start from or to test")
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--name", default="sft", help="name of the tested model in the table")
    parser.add_argument("--questions", choices=("valid", "check", "test"), default="valid", help="choose settings on valid and check, use test once at the end")
    parser.add_argument("--limit", type=int, help="test only the first questions")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--data", default="train.json", help="training questions")
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--save-steps", type=int, default=25)
    parser.add_argument("--rate", type=float, default=1e-5)
    parser.add_argument("--others", type=float, default=1.0, help="reward of a plan that is not the best one: its score times this number")
    parser.add_argument("--prompts", type=int, default=4, help="questions in each step")
    parser.add_argument("--generations", type=int, default=8, help="answers to each question")
    parser.add_argument("--small-batch", type=int, default=4, help="answers trained on at once; lower it if memory runs out")
    args = parser.parse_args()
    if args.job == "train" and not args.adapter:
        parser.error("training starts from the SFT weights: add --adapter")
    {"test": test, "train": train}[args.job](args)


if __name__ == "__main__":
    main()
