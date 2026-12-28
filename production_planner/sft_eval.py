"""Evaluate a base model or SFT adapter on the 100 SFT validation questions."""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path

from .planner import from_dict, score_answer
from .stage2 import (prompt_for, question_seed, sampling_settings, strip_terminal_tokens,
                     summarize, zero_reason)

MODEL = 'mlx-community/Qwen3-1.7B-4bit'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--items', type=Path, default=Path.home() / 'planner-runs/sft_data/valid_items.json')
    p.add_argument('--adapter-path', type=Path)
    p.add_argument('--name', required=True)
    p.add_argument('--thinking', choices=('on', 'off'), default='on')
    p.add_argument('--max-tokens', type=int, default=768)
    p.add_argument('--output', type=Path, default=Path.home() / 'planner-runs/sft_eval')
    p.add_argument('--limit', type=int)
    a = p.parse_args()
    items = json.loads(a.items.read_text())
    if a.limit is not None:
        items = items[:a.limit]
    a.output.mkdir(parents=True, exist_ok=True)
    answer_file = a.output / f'{a.name}.jsonl'
    existing = {}
    if answer_file.exists():
        for line in answer_file.read_text().splitlines():
            try:
                row = json.loads(line)
                existing[row['question_id']] = row
            except json.JSONDecodeError:
                pass
    import mlx.core as mx
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler
    adapter = str(a.adapter_path) if a.adapter_path else None
    model, tokenizer = load(str(MODEL), adapter_path=adapter)
    settings = sampling_settings(a.thinking)
    rows = []
    for index, item in enumerate(items):
        question_id = f'validation:{item["level"]}:{index}'
        if question_id in existing:
            rows.append(existing[question_id])
            continue
        problem = from_dict(item['problem'])
        prompt = tokenizer.apply_chat_template(
            [{'role': 'user', 'content': prompt_for(item)}], tokenize=False,
            add_generation_prompt=True, enable_thinking=a.thinking == 'on')
        seed = question_seed(3107, question_id)
        mx.random.seed(seed)
        sampler = make_sampler(temp=settings['temperature'], top_p=settings['top_p'], top_k=settings['top_k'])
        begin = time.perf_counter()
        answer = strip_terminal_tokens(generate(model, tokenizer, prompt, max_tokens=a.max_tokens, sampler=sampler))
        elapsed = time.perf_counter() - begin
        score, detail = score_answer(answer, problem, item['optimum'])
        row = {'question_id': question_id, 'level': item['level'], 'score': score,
               'optimal': score == 1, 'zero_reason': zero_reason(answer, problem, score),
               'answer': answer, 'detail': detail, 'tokens': len(tokenizer.encode(answer, add_special_tokens=False)),
               'seconds': elapsed, 'seed': seed}
        rows.append(row)
        with answer_file.open('a') as f:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
            f.flush()
        if (index + 1) % 10 == 0:
            print(f'{a.name} {index + 1}/{len(items)}', flush=True)
    report = {'name': a.name, 'adapter': adapter, 'questions': len(rows),
              'config': {'thinking': a.thinking, 'max_tokens': a.max_tokens, **settings, 'seed': 3107},
              'results': summarize(rows),
              'mean_score': sum(r['score'] for r in rows) / len(rows),
              'optimal_rate': sum(r['optimal'] for r in rows) / len(rows),
              'mean_seconds': sum(r['seconds'] for r in rows) / len(rows),
              'mean_tokens': sum(r['tokens'] for r in rows) / len(rows)}
    (a.output / f'{a.name}.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(report, indent=2, ensure_ascii=False))

if __name__ == '__main__':
    main()
