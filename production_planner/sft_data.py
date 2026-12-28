"""Build supervised planning examples from the existing training split only."""
from __future__ import annotations
import json
import random
from pathlib import Path
from collections import defaultdict
from .planner import from_dict, enumerate_valid, answer_json, score_answer
from .stage2 import prompt_for

VALID_COUNTS = {'easy': 10, 'medium': 45, 'hard': 45}


def chronological_steps(problem, plan):
    remaining = {job: 0 for job in problem.jobs}
    job_ready = {job: 0 for job in problem.jobs}
    machine_ready = {machine: 0 for machine in problem.machines}
    machine_next = {machine: 0 for machine in problem.machines}
    events = []
    while len(events) < sum(len(route) for route in problem.routes):
        choices = []
        for job, route in zip(problem.jobs, problem.routes):
            k = remaining[job]
            if k == len(route):
                continue
            machine, duration = route[k]
            if plan[machine][machine_next[machine]] != job:
                continue
            start = max(job_ready[job], machine_ready[machine])
            choices.append((start, job, machine, duration))
        if not choices:
            raise ValueError('cyclic plan')
        start, job, machine, duration = min(choices)
        end = start + duration
        events.append((start, end, job, machine))
        job_ready[job] = end
        machine_ready[machine] = end
        remaining[job] += 1
        machine_next[machine] += 1
    return sorted(events, key=lambda e: (e[0], e[1], e[2], e[3]))


def example(item):
    problem = from_dict(item['problem'])
    plan, optimum = min(enumerate_valid(problem), key=lambda x: x[1])
    if optimum != item['optimum']:
        raise ValueError('stored optimum mismatch')
    events = chronological_steps(problem, plan)
    lines = [f'{job} {machine} {start}-{end}' for start, end, job, machine in events]
    lines.append(f'Total completion: {optimum}')
    answer = '<think>\n' + '\n'.join(lines) + '\n</think>\n' + answer_json(plan)
    if score_answer(answer, problem, optimum)[0] != 1:
        raise ValueError('target answer failed referee')
    return {'messages': [{'role': 'user', 'content': prompt_for(item)},
                         {'role': 'assistant', 'content': answer}]}


def build(splits_path: Path, output: Path):
    data = json.loads(splits_path.read_text())
    groups = defaultdict(list)
    for item in data['train']:
        groups[item['level']].append(item)
    rng = random.Random(3107)
    valid_ids = set()
    for level, count in VALID_COUNTS.items():
        candidates = list(range(len(groups[level])))
        rng.shuffle(candidates)
        valid_ids.update((level, i) for i in candidates[:count])
    train, valid, valid_items = [], [], []
    for level in ('easy', 'medium', 'hard'):
        for i, item in enumerate(groups[level]):
            if (level, i) in valid_ids:
                valid.append(example(item))
                valid_items.append(item)
            else:
                train.append(example(item))
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in (('train', train), ('valid', valid)):
        (output / f'{name}.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
    (output / 'valid_items.json').write_text(json.dumps(valid_items, indent=2) + '\n')
    return {'train': len(train), 'valid': len(valid), 'valid_by_level': dict(VALID_COUNTS)}


def main():
    from argparse import ArgumentParser
    p = ArgumentParser()
    p.add_argument('--splits', type=Path, default=Path(__file__).parent / 'splits.json')
    p.add_argument('--output', type=Path, default=Path.home() / 'planner-runs/sft_data')
    a = p.parse_args()
    print(json.dumps(build(a.splits, a.output)))

if __name__ == '__main__':
    main()
