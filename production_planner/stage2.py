"""Query an untrained local model on held out production planning questions.

No model is downloaded. Inference runs on CPU. Every answer is appended immediately
so an interrupted run can resume from answers already recorded.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

try:
    from .planner import from_dict, makespan, score_answer
except ImportError:
    from planner import from_dict, makespan, score_answer

PROMPT_VERSION = 2
SYSTEM = """You are a production planner. Find a plan with the shortest possible total completion time. Each job's operations must be done in the exact order given. A machine can work on only one job at a time. Once an operation starts, it cannot be interrupted. Every job visits every machine exactly once. Jobs are not assigned to different machines. Return one JSON object only, with every machine as a key and every job listed exactly once in that machine's order. Do not include start times or the total completion time.
The following is a FORMAT EXAMPLE ONLY. X, Y, Z and K1, K2 are unrelated to the jobs and machines in the question: {\"K1\":[\"X\",\"Y\",\"Z\"],\"K2\":[\"Z\",\"X\",\"Y\"]}"""
END_MARKERS = ('<|im_end|>', '<|endoftext|>', '<|eot_id|>', '<|end_of_turn|>', '<|fim_suffix|>', '</s>')

def sampling_settings(thinking: str) -> dict:
    if thinking == 'on':
        return {'temperature': 0.6, 'top_p': 0.95, 'top_k': 20}
    return {'temperature': 0.7, 'top_p': 0.8, 'top_k': 20}

def question_seed(base_seed: int, question_id: str) -> int:
    digest = hashlib.sha256(question_id.encode('utf-8')).digest()
    return (base_seed + int.from_bytes(digest[:4], 'big')) % (2**32)



def strip_terminal_tokens(text: str) -> str:
    result = text.rstrip()
    changed = True
    while changed:
        changed = False
        for marker in END_MARKERS:
            if result.endswith(marker):
                result = result[:-len(marker)].rstrip()
                changed = True
                break
    return result


def prompt_for(item: dict) -> str:
    jobs = list(item['problem']['jobs'])
    machines = sorted({step['machine'] for route in item['problem']['jobs'].values() for step in route})
    lines = [SYSTEM, f"Jobs ({len(jobs)}): {', '.join(jobs)}", f"Machines ({len(machines)}): {', '.join(machines)}", "Every machine must process every job exactly once.", "Job operations and their required order:"]
    for job, route in item['problem']['jobs'].items():
        steps = ', then '.join(f"{step['machine']} for {step['duration']} time units" for step in route)
        lines.append(f"Job {job}: {steps}")
    lines.append("Use only the job and machine names listed for this question. Return only the JSON object.")
    return '\n'.join(lines)


def final_text(answer: str) -> str:
    final = answer.partition('</think>')[2] if '</think>' in answer else answer
    final = strip_terminal_tokens(final).strip()
    block = re.fullmatch(r'```(?:json)?[ \t]*\n(.*?)\n```', final, flags=re.DOTALL | re.IGNORECASE)
    if block:
        final = block.group(1).strip()
    return final


def zero_reason(answer: str, problem, score: float) -> str | None:
    if score > 0:
        return None
    if '<think>' in answer and '</think>' not in answer:
        return 'unfinished_thinking'
    final = final_text(answer)
    try:
        value = json.loads(final)
    except (json.JSONDecodeError, ValueError):
        return 'malformed_json'
    if type(value) is not dict:
        return 'other_invalid'
    expected = set(problem.jobs)
    # Inspect each machine separately, so a job omitted from one machine is counted.
    for machine in problem.machines:
        if machine not in value:
            return 'missing_job'
        order = value[machine]
        if type(order) is not list:
            return 'other_invalid'
        if any(type(job) is not str for job in order):
            return 'other_invalid'
        if set(order) < expected:
            return 'missing_job'
        if set(order) != expected or len(order) != len(expected):
            return 'other_invalid'
    if set(value) != set(problem.machines):
        return 'other_invalid'
    if makespan(problem, value) is None:
        return 'deadlock'
    return 'other_invalid'


def summarize(records: list[dict]) -> dict:
    grouped = defaultdict(list)
    for row in records:
        grouped[row['level']].append(row)
    report = {}
    for level, rows in sorted(grouped.items()):
        reasons = Counter(row['zero_reason'] for row in rows if row['score'] == 0)
        report[level] = {
            'questions': len(rows),
            'mean_score': sum(row['score'] for row in rows) / len(rows),
            'optimal_plan_rate': sum(row['score'] == 1.0 for row in rows) / len(rows),
            'zero_score_count': sum(row['score'] == 0 for row in rows),
            'zero_reasons': {name: reasons.get(name, 0) for name in
                             ('malformed_json', 'unfinished_thinking', 'missing_job', 'deadlock', 'other_invalid')},
        }
    return report


def equal_limit(items: list[dict], limit: int | None) -> list[dict]:
    if limit is None:
        return items
    if limit < 1:
        raise ValueError('--limit must be at least 1')
    grouped = defaultdict(list)
    for item in items:
        grouped[item['level']].append(item)
    selected = []
    for level in ('easy', 'medium', 'hard', 'transfer'):
        selected.extend(grouped[level][:limit])
    return selected


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    records = []
    for line in path.read_text().splitlines():
        try:
            value = json.loads(line)
            if type(value) is dict and 'question_id' in value:
                records.append(value)
        except json.JSONDecodeError:
            # A process may have stopped during the final append. Ignore that line.
            continue
    # Rewrite valid records so a partial trailing line cannot corrupt future appends.
    path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in records))
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-path', type=Path, required=True,
                        help='Existing local model directory. No model download is attempted.')
    parser.add_argument('--splits', type=Path, default=Path(__file__).parent / 'splits.json')
    parser.add_argument('--output-dir', type=Path, default=Path(__file__).parent / 'stage2_results')
    parser.add_argument('--thinking', choices=('on', 'off'), default='on')
    parser.add_argument('--limit', type=int, default=None,
                        help='Questions per difficulty. Uses equal counts for easy, medium, hard, and transfer.')
    parser.add_argument('--seed', type=int, default=2026,
                        help='Base seed. A stable per-question seed is derived from it.')
    parser.add_argument('--max-new-tokens', type=int, default=None,
                        help='Defaults to 4096 with thinking on and 768 with thinking off.')
    args = parser.parse_args()
    model_path = args.model_path.expanduser().resolve()
    if not model_path.is_dir():
        raise SystemExit(f'Local model directory not found: {model_path}')
    max_new_tokens = args.max_new_tokens if args.max_new_tokens is not None else (4096 if args.thinking == 'on' else 768)
    if max_new_tokens < 1 or max_new_tokens > 4096:
        raise SystemExit('--max-new-tokens must be between 1 and 4096')

    # Load MLX weights from the verified local directory only.
    import mlx.core as mx
    from mlx_lm import load, generate
    from mlx_lm.sample_utils import make_sampler
    model, tokenizer = load(str(model_path))
    data = json.loads(args.splits.expanduser().read_text())
    all_items = data['test'] + data['transfer_test']
    items = equal_limit(all_items, args.limit)
    sampling = sampling_settings(args.thinking)
    config = {'model_path': str(model_path), 'backend': 'mlx_lm', 'prompt_version': PROMPT_VERSION, 'thinking': args.thinking,
              'max_new_tokens': max_new_tokens, 'limit_per_difficulty': args.limit,
              'seed': args.seed, **sampling}
    tag = f"prompt_v{PROMPT_VERSION}_thinking_{args.thinking}_limit_{args.limit if args.limit is not None else 'all'}"
    out_dir = args.output_dir.expanduser(); out_dir.mkdir(parents=True, exist_ok=True)
    records_path = out_dir / f'answers_{tag}.jsonl'
    by_id = {row['question_id']: row for row in read_jsonl(records_path)
             if row.get('config') == config}
    records_path.touch(exist_ok=True)
    for index, item in enumerate(items):
        split = 'transfer_test' if item['level'] == 'transfer' else 'test'
        question_id = f'{split}:{item["level"]}:{index}'
        if question_id in by_id:
            continue
        problem = from_dict(item['problem'])
        messages = [{'role': 'user', 'content': prompt_for(item)}]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=args.thinking == 'on')
        this_seed = question_seed(args.seed, question_id)
        mx.random.seed(this_seed)
        sampler = make_sampler(temp=sampling['temperature'], top_p=sampling['top_p'],
                               top_k=sampling['top_k'])
        started = time.perf_counter()
        answer = generate(model, tokenizer, prompt, max_tokens=max_new_tokens, sampler=sampler)
        generation_seconds = time.perf_counter() - started
        answer = strip_terminal_tokens(answer)
        token_count = len(tokenizer.encode(answer, add_special_tokens=False))
        score, detail = score_answer(answer, problem, item['optimum'])
        row = {'question_id': question_id, 'level': item['level'], 'answer': answer,
               'token_count': token_count, 'generation_seconds': generation_seconds,
               'question_seed': this_seed, 'score': score, 'optimal': score == 1.0,
               'zero_reason': zero_reason(answer, problem, score), 'detail': detail,
               'config': config}
        by_id[question_id] = row
        with records_path.open('a') as f:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
            f.flush()
        if (index + 1) % 10 == 0:
            print(f'Completed {index + 1}/{len(items)} selected questions', flush=True)
    rows = [by_id[f'{("transfer_test" if item["level"] == "transfer" else "test")}:{item["level"]}:{index}']
            for index, item in enumerate(items)]
    report = {'config': config, 'backend': 'mlx_lm', 'device': 'mps',
              'results': summarize(rows),
              'mean_token_count': sum(row['token_count'] for row in rows) / len(rows),
              'mean_generation_seconds': sum(row['generation_seconds'] for row in rows) / len(rows),
              'record_file': str(records_path)}
    report_path = out_dir / f'report_{tag}.json'
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(report['results'], indent=2))
    print(f'Results saved to {report_path}')

if __name__ == '__main__':
    main()
