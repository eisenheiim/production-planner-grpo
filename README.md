# Teaching a small language model to plan production

This project tests how much planning a language model with 1.7 billion parameters can learn from rewards alone. The model (Qwen3-1.7B) gets a few jobs and machines and writes the order of the jobs on each machine. It first learns from worked solutions (SFT) and then with GRPO, a reinforcement learning method where a program scores the model's own answers.

**Result:** GRPO raised the share of best possible plans from 47% to 64% on 500 new questions, which is level with a simple planning rule. More GRPO trainings are in progress.

## The task

Two jobs each go through machine M1 and then M2. Job A needs 9 hours and then 3, and job B needs 4 hours and then 2.

| Order | Finished after | Reward |
|---|---:|---:|
| A first on both machines | 15 hours | 1.00 |
| B first on both machines | 16 hours | 0.94 |
| A different order on each machine | 18 hours | 0.83 |

The best plan is the one that finishes first. A program finds it by trying every order, and the reward is the best possible time divided by the time of the model's plan. A plan that leaves out a job or can never finish earns 0.

Problems of this size do not need a language model. They are useful here because the best answer is known, so every plan can be scored exactly.

## Results

500 questions that were in no training set, with 2 or 3 jobs and 2 or 3 machines:

| | Average reward | Best possible plan | Unusable plan | Finish time worked out correctly |
|---|---:|---:|---:|---:|
| After SFT | 0.891 | 47.4% | 4.0% | 79.8% |
| After SFT and GRPO | **0.957** | **63.6%** | **0.0%** | 69.2% |
| Simple rule | 0.956 | 63.4% | 0.0% | - |

Best possible plans by size:

| Jobs × machines | After SFT | After SFT and GRPO | Simple rule |
|---|---:|---:|---:|
| 2 × 2 | 82.0% | 92.0% | 98.0% |
| 3 × 2 | 50.7% | 71.6% | 65.8% |
| 3 × 3 | 36.4% | 49.3% | 53.3% |

The simple rule always starts the job that can begin first. The untrained model found the best plan for 14 of 100 other questions, and 32 of its answers could not be used.

The model also writes down when it expects everything to finish. That number became less reliable, because the reward only looks at the plan.

The first comparison used only 100 questions and showed no gain in best plans (54 before GRPO and 53 after). The 500 questions showed that this was too small a test.

A final test with 700 separate questions, including 100 with 4 jobs and 3 machines, has not been run on the trained models yet.

## How GRPO is used

The model writes 8 plans for each question. Plans that score above the average of their group become more likely and the others less likely. The correct plan is never shown.

The result above comes from 150 steps with 4 questions each, which took a little over an hour on one NVIDIA T4. `train_grpo_3.ipynb` continues from that model with harder questions and gives plans that are not the best one half of their score. It has no result yet.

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

The last command writes `~/planner-runs/planner_grpo.zip`. Upload it to Kaggle or Google Colab and run `production_planner/train_grpo.ipynb` there on a T4 GPU. The notes in the notebooks are in Turkish.

For `train_grpo_3.ipynb`, put the trained adapter in `~/planner-runs/kaggle_grpo/adapter_grpo` and run `python -m production_planner.grpo_data --round 2`, which writes `planner_grpo_2.zip`.

## Files

| File | Contents |
|---|---|
| `planner.py` | Questions, exact solver, simple rules and scoring |
| `stage1.py`, `splits.json` | Writes the training and test questions, and the questions themselves |
| `stage2.py` | Prompt and test of the untrained model |
| `sft_data.py`, `sft_lora.yaml`, `sft_eval.py` | Worked solutions, training settings and scoring |
| `grpo.py`, `grpo_data.py`, `train_grpo.ipynb`, `train_grpo_3.ipynb` | GRPO training |
