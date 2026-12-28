# Teaching a small language model to plan production

This project tests how much planning a language model with 1.7 billion parameters can learn from rewards alone. The model (Qwen3-1.7B) gets a few jobs and machines and writes the order of the jobs on each machine. It first learns from worked solutions (SFT) and then with GRPO, a reinforcement learning method where a program scores the model's own answers.

**Status:** in progress. SFT is done and the GRPO training is running.

## The task

Two jobs each go through machine M1 and then M2. Job A needs 9 hours and then 3, and job B needs 4 hours and then 2.

| Order | Finished after | Reward |
|---|---:|---:|
| A first on both machines | 15 hours | 1.00 |
| B first on both machines | 16 hours | 0.94 |
| A different order on each machine | 18 hours | 0.83 |

The best plan is the one that finishes first. A program finds it by trying every order, and the reward is the best possible time divided by the time of the model's plan. A plan that leaves out a job or can never finish earns 0.

Problems of this size do not need a language model. They are useful here because the best answer is known, so every plan can be scored exactly.

## Results so far

100 validation questions with 2 or 3 jobs and 2 or 3 machines:

| | Average reward | Best possible plan | Unusable plan |
|---|---:|---:|---:|
| Untrained model, 4-bit | 0.538 | 14% | 32% |
| After SFT, 4-bit | 0.907 | 44% | 0% |
| After SFT, full weights | 0.914 | 54% | 2% |
| Simple rule | 0.954 | 63% | 0% |

The 4-bit rows use sampling on a Mac. The full weights always take the most likely token on a T4 GPU, and this is the row to compare GRPO with. The simple rule always starts the job that can begin first.

The final comparison will use 700 separate test questions once, including 100 with 4 jobs and 3 machines, a size that never appears in training.

## How GRPO is used

The model writes 8 plans for each question. Plans that score above the average of their group become more likely and the others less likely. The correct plan is never shown.

## Run it

SFT runs on a Mac with Apple silicon:

```bash
pip install -r requirements.txt
python -m unittest tests.test_production_planner
python -m production_planner.sft_data
mlx_lm.lora --config production_planner/sft_lora.yaml --data ~/planner-runs/sft_data --adapter-path ~/planner-runs/sft_main
python -m production_planner.sft_eval --name sft --thinking on --adapter-path ~/planner-runs/sft_main
python -m production_planner.grpo_data
```

The last command writes `~/planner-runs/planner_grpo.zip`. Upload it to Kaggle or Google Colab and run `production_planner/train_grpo.ipynb` there on a T4 GPU. The notes in the notebook are in Turkish.

## Files

| File | Contents |
|---|---|
| `planner.py` | Questions, exact solver, simple rules and scoring |
| `stage1.py`, `splits.json` | Writes the training and test questions, and the questions themselves |
| `stage2.py` | Prompt and test of the untrained model |
| `sft_data.py`, `sft_lora.yaml`, `sft_eval.py` | Worked solutions, training settings and scoring |
| `grpo.py`, `grpo_data.py`, `train_grpo.ipynb` | GRPO training |
