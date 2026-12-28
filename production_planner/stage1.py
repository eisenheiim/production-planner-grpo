"""Generate reproducible splits and exact baseline results without a model."""
import json
from pathlib import Path
from planner import generate_sets, from_dict, enumerate_valid, shortest_job_first, earliest_start_shortest_step, makespan, answer_json, score_answer


def main():
    out = Path(__file__).parent
    splits = generate_sets()
    (out / 'splits.json').write_text(json.dumps(splits, indent=2) + '\n')
    report = {}
    for level in ('easy', 'medium', 'hard', 'transfer'):
        pool = splits['transfer_test'] if level == 'transfer' else splits['test']
        items = [item for item in pool if item['level'] == level]
        dispatch_scores = []
        dispatch_opt = []
        spt_scores = []
        random_scores = []
        spt_opt = []
        random_opt = []
        for item in items:
            problem = from_dict(item['problem'])
            optimum = item['optimum']
            dispatch_time = makespan(problem, earliest_start_shortest_step(problem))
            assert dispatch_time is not None
            dispatch_scores.append(optimum / dispatch_time)
            dispatch_opt.append(dispatch_time == optimum)
            spt_time = makespan(problem, shortest_job_first(problem))
            valid = enumerate_valid(problem)
            spt_scores.append(optimum / spt_time)
            random_scores.append(sum(optimum / time for _, time in valid) / len(valid))
            spt_opt.append(spt_time == optimum)
            random_opt.append(item['optimal_plans'] / item['valid_plans'])
        report[level] = {'questions': len(items),
                         'earliest_start_shortest_step': {'mean_score': sum(dispatch_scores)/len(items), 'optimal_rate': sum(dispatch_opt)/len(items)},
                         'shortest_job_first': {'mean_score': sum(spt_scores)/len(items), 'optimal_rate': sum(spt_opt)/len(items)},
                         'uniform_random_valid': {'mean_score': sum(random_scores)/len(items), 'optimal_rate': sum(random_opt)/len(items)}}
    (out / 'stage1_results.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    print('\nTHREE EXAMPLES')
    for level in ('easy', 'medium', 'hard'):
        item = next(x for x in splits['test'] if x['level'] == level)
        problem = from_dict(item['problem']); valid = enumerate_valid(problem)
        best = min(valid, key=lambda x: x[1]); worst = max(valid, key=lambda x: x[1]);
        print(level, json.dumps(item['problem']), 'optimum', item['optimum'])
        for label, text in [('best',answer_json(best[0])),('worse',answer_json(worst[0])),('invalid','{"M1":["A"]}')]:
            print(label,text,score_answer(text,problem,item['optimum']))

if __name__ == '__main__': main()
