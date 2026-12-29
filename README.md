# Teaching a small language model to plan production

This project tests how much planning a language model with 1.7 billion parameters can learn from rewards alone. The model (Qwen3-1.7B) gets a few jobs and machines and writes the order of the jobs on each machine. It first learns from worked solutions (SFT) and then with GRPO, a reinforcement learning method where a program scores the model's own answers.

**Result:** GRPO raised the share of best possible plans from 54% to 65% on 600 test questions. A simple planning rule reaches 70%, and the model does not handle problems larger than those in training.

**Blog post:** [From RLHF to GRPO: Teaching a Small Language Model to Plan Production](https://www.antinet.co/blog/teaching-a-small-model-to-plan-production), also in [Turkish](https://www.antinet.co/tr/blog/teaching-a-small-model-to-plan-production).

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

The 700 test questions were used once, after the final model was chosen. 600 of them have the sizes seen in training:

| 600 test questions | Average reward | Best possible plan | Unusable plan | Finish time worked out correctly |
|---|---:|---:|---:|---:|
| Untrained model | 0.388 | 19.3% | 55.0% | - |
| After SFT | 0.914 | 53.7% | 2.2% | 82.7% |
| After SFT and GRPO | 0.954 | 64.7% | 0.0% | 75.2% |
| Simple rule | 0.963 | 70.0% | 0.0% | - |

Best possible plans by size, with 100 questions of a size that was never in training:

| Jobs × machines | Questions | After SFT | After SFT and GRPO | Simple rule |
|---|---:|---:|---:|---:|
| 2 × 2 | 200 | 78.0% | 80.0% | 85.5% |
| 3 × 2 | 200 | 51.0% | 66.0% | 68.0% |
| 3 × 3 | 200 | 32.0% | 48.0% | 56.5% |
| 4 × 3, never in training | 100 | 0.0% | 1.0% | 32.0% |

GRPO improved the model, but the simple rule is still slightly better. The model does not carry over to four jobs: 64 of its 100 answers left out a job, and in 62 of those the reasoning had included all four. The finish time became less reliable, because the reward only looks at the plan.

The simple rule always starts the job that can begin first.

A longer training did not help. Two versions continued for 100 steps with harder questions, and a plan that was not the best one got half of its score. On 500 separate questions:

| 500 questions | Average reward | Best possible plan | Finish time worked out correctly |
|---|---:|---:|---:|
| After SFT | 0.891 | 47.4% | 79.8% |
| **First GRPO training (final model)** | 0.957 | 63.6% | 69.2% |
| Continued, learning rate 1e-5 | 0.956 | 64.8% | 51.0% |
| Continued, learning rate 3e-5 | 0.946 | 59.4% | 41.4% |

An earlier comparison on only 100 questions showed no gain from GRPO (54 best plans before and 53 after). That test was too small.

## How GRPO is used

The model writes 8 plans for each question. Plans that score above the average of their group become more likely and the others less likely. The correct plan is never shown.

The result above comes from 150 steps with 4 questions each, which took a little over an hour on one NVIDIA T4. The continued versions started from that model.

## Try GRPO yourself

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eisenheiim/production-planner-grpo/blob/main/train_grpo.ipynb)

`train_grpo.ipynb` runs on the free T4 GPU of Google Colab or Kaggle. It shows how an answer is scored, tests the model, trains it with GRPO, tests it again, and suggests rewards of your own to try. It needs nothing but this repository, because the weights that GRPO starts from are in `adapters/sft`.

## Repeat the first stage

You only need this to make the SFT weights yourself. It runs on a Mac with Apple silicon:

```bash
pip install -r requirements.txt
python -m unittest tests.test_production_planner
python -m production_planner.sft_data
mlx_lm.lora --config production_planner/sft_lora.yaml --data ~/planner-runs/sft_data --adapter-path ~/planner-runs/sft_main
python -m production_planner.sft_eval --name sft --thinking on --adapter-path ~/planner-runs/sft_main
python -m production_planner.grpo_data --adapter ~/planner-runs/sft_main --out run
```

The last command prepares the folder `run` for GRPO with your own weights.

## Files

| File in `production_planner` | Contents |
|---|---|
| `planner.py` | Questions, exact solver, simple rules and scoring |
| `stage1.py`, `splits.json` | Writes the training and test questions, and the questions themselves |
| `stage2.py` | Prompt and test of the untrained model |
| `sft_data.py`, `sft_lora.yaml`, `sft_eval.py` | Worked solutions, training settings and scoring |
| `grpo.py`, `grpo_data.py` | GRPO training and its questions |
| `../train_grpo.ipynb` | The notebook to run GRPO yourself |
| `../adapters/sft` | The weights that GRPO starts from |
