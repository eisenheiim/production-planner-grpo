import json
import unittest
from production_planner.stage2 import (zero_reason, strip_terminal_tokens, equal_limit,
                                        sampling_settings, question_seed)
from production_planner.planner import (Problem, canonical, enumerate_valid, generate_sets,
                                        makespan, parse_answer, score_answer, InvalidAnswer, earliest_start_shortest_step)


class PlannerTests(unittest.TestCase):
    def setUp(self):
        self.problem = Problem(('A', 'B'), ('M1', 'M2'),
                               ((('M1', 2), ('M2', 1)), (('M2', 2), ('M1', 1))))
        self.best = {'M1': ['A', 'B'], 'M2': ['B', 'A']}
        self.worse = {'M1': ['A', 'B'], 'M2': ['A', 'B']}

    def test_hand_calculated_best_and_worse(self):
        self.assertEqual(makespan(self.problem, self.best), 3)
        self.assertEqual(makespan(self.problem, self.worse), 6)
        self.assertEqual(min(time for _, time in enumerate_valid(self.problem)), 3)
        self.assertEqual(score_answer(json.dumps(self.best), self.problem, 3)[0], 1)
        self.assertEqual(score_answer(json.dumps(self.worse), self.problem, 3)[0], .5)

    def test_earliest_start_uses_shortest_available_step(self):
        problem = Problem(('A', 'B'), ('M1', 'M2'),
                          ((('M1', 5), ('M2', 1)), (('M1', 2), ('M2', 2))))
        plan = earliest_start_shortest_step(problem)
        self.assertEqual(plan['M1'], ('B', 'A'))
        self.assertEqual(plan['M2'], ('B', 'A'))
        self.assertIsNotNone(makespan(problem, plan))

    def test_thinking_and_json_fence(self):
        answer = json.dumps(self.best)
        self.assertEqual(score_answer('<think>draft {bad}</think>' + answer, self.problem, 3)[0], 1)
        self.assertEqual(score_answer('<think>draft</think>```json\n' + answer + '\n```', self.problem, 3)[0], 1)
        self.assertEqual(score_answer('```json\n' + answer + '\n```', self.problem, 3)[0], 1)
        self.assertEqual(score_answer('```\n' + answer + '\n```', self.problem, 3)[0], 1)
        self.assertEqual(score_answer(strip_terminal_tokens(answer + '<|im_end|>'), self.problem, 3)[0], 1)
        self.assertEqual(strip_terminal_tokens('<think>hmm</think><|im_end|>'), '<think>hmm</think>')
        self.assertEqual(score_answer('<think>hmm</think>```\n' + answer + '\n```', self.problem, 3)[0], 1)
        self.assertEqual(score_answer('<think>draft</think>' + answer + answer, self.problem, 3)[0], 0)
        self.assertEqual(score_answer('<think>draft</think>```json\n' + answer + '\n```\n' + answer, self.problem, 3)[0], 0)
        self.assertEqual(score_answer('<think>draft</think>' + answer + '</think>' + answer, self.problem, 3)[0], 0)

    def test_stage2_sampling_and_question_seeds(self):
        self.assertEqual(sampling_settings('on'), {'temperature': .6, 'top_p': .95, 'top_k': 20})
        self.assertEqual(sampling_settings('off'), {'temperature': .7, 'top_p': .8, 'top_k': 20})
        self.assertEqual(question_seed(2026, 'test:easy:0'), question_seed(2026, 'test:easy:0'))
        self.assertNotEqual(question_seed(2026, 'test:easy:0'), question_seed(2026, 'test:easy:1'))

    def test_stage2_zero_reason_categories(self):
        self.assertEqual(zero_reason('{broken', self.problem, 0), 'malformed_json')
        self.assertEqual(zero_reason('<think>still thinking', self.problem, 0), 'unfinished_thinking')
        self.assertEqual(zero_reason('{"M1":["A"],"M2":["A"]}', self.problem, 0), 'missing_job')
        self.assertEqual(zero_reason('{"M1":["A","B"],"M2":["B"]}', self.problem, 0), 'missing_job')
        self.assertEqual(zero_reason('{"M1":["B","A"],"M2":["A","B"]}', self.problem, 0), 'deadlock')

    def test_limit_selects_equal_count_for_each_difficulty(self):
        items = []
        for level, count in [('easy', 5), ('medium', 4), ('hard', 3), ('transfer', 6)]:
            items.extend({'level': level, 'index': i} for i in range(count))
        selected = equal_limit(items, 2)
        counts = {level: sum(row['level'] == level for row in selected)
                  for level in ('easy', 'medium', 'hard', 'transfer')}
        self.assertEqual(counts, {'easy': 2, 'medium': 2, 'hard': 2, 'transfer': 2})

    def test_deadlock(self):
        cycle = {'M1': ['B', 'A'], 'M2': ['A', 'B']}
        self.assertIsNone(makespan(self.problem, cycle))
        self.assertEqual(score_answer(json.dumps(cycle), self.problem, 3)[0], 0)

    def test_invalid_answers(self):
        answers = [
            '{bad',
            '{"M1":["A","B"]}',
            '{"M1":["A","A"],"M2":["B","A"]}',
            '{"M1":["A","X"],"M2":["B","A"]}',
            '{"M1":["A","B"],"M2":["B","A"],"M3":["A","B"]}',
            '{"M1":["A","B"],"M1":["B","A"],"M2":["B","A"]}',
            json.dumps(self.best) + json.dumps(self.best),
            'Here is my plan: ' + json.dumps(self.best),
            '{"M1":["A","B"],"M2":["B","A"],"score":1}',
        ]
        for answer in answers:
            with self.subTest(answer=answer):
                self.assertEqual(score_answer(answer, self.problem, 3)[0], 0)

    def test_renaming_and_listing_order_share_signature(self):
        renamed = Problem(('Y', 'X'), ('MachineB', 'MachineA'),
                          ((('MachineA', 2), ('MachineB', 1)),
                           (('MachineB', 2), ('MachineA', 1))))
        self.assertEqual(canonical(self.problem), canonical(renamed))

    def test_reproducible_disjoint_splits(self):
        one = generate_sets(seed=21, train_per_level=4, test_per_level=3, transfer_count=2)
        two = generate_sets(seed=21, train_per_level=4, test_per_level=3, transfer_count=2)
        self.assertEqual(one, two)
        signatures = []
        for split, items in one.items():
            for item in items:
                from production_planner.planner import from_dict
                p = from_dict(item['problem'])
                signatures.append(canonical(p))
                times = [time for _, time in enumerate_valid(p)]
                self.assertGreater(len(set(times)), 1)
                self.assertEqual(item['optimum'], min(times))
        self.assertEqual(len(signatures), len(set(signatures)))
        self.assertEqual(len(one['transfer_test']), 2)


class GrpoTests(unittest.TestCase):
    def test_new_questions_are_in_no_other_set(self):
        from pathlib import Path
        from production_planner.grpo_data import new_questions
        from production_planner.planner import from_dict
        splits = json.loads((Path(__file__).parent.parent / 'production_planner' / 'splits.json').read_text())
        made = new_questions(splits, {'easy': 20, 'medium': 20, 'hard': 20})
        old = {canonical(from_dict(i['problem'])) for part in splits.values() for i in part}
        new = [canonical(from_dict(i['problem'])) for i in made]
        self.assertEqual(len(set(new)), 60)
        self.assertFalse(old & set(new))

    def test_rare_questions_have_few_best_plans(self):
        from production_planner.grpo_data import RARE, new_questions
        from production_planner.planner import enumerate_valid, from_dict
        for item in new_questions({}, {'medium': 10, 'hard': 10}, rare=True):
            times = [time for _, time in enumerate_valid(from_dict(item['problem']))]
            self.assertEqual(min(times), item['optimum'])
            self.assertLessEqual(times.count(min(times)) / len(times), RARE[item['level']])

    def test_grpo_check(self):
        try:
            from production_planner.grpo import check, training_reward
        except ModuleNotFoundError as error:
            self.skipTest(str(error))
        step = lambda m, d: {'machine': m, 'duration': d}
        item = {'optimum': 3, 'problem': {'jobs': {'A': [step('M1', 2), step('M2', 1)], 'B': [step('M2', 2), step('M1', 1)]}}}
        answer = '<think>\nTotal completion: %d\n</think>\n{"M1":["A","B"],"M2":["%s","%s"]}'
        self.assertEqual(check(item, answer % (3, 'B', 'A')), {'score': 1, 'zero_reason': None, 'true_time': True})
        self.assertEqual(check(item, answer % (3, 'A', 'B')), {'score': .5, 'zero_reason': None, 'true_time': False})
        self.assertEqual([training_reward(s, .5) for s in (1, .9, 0)], [1, .45, 0])
        self.assertEqual(training_reward(.9), .9)
        self.assertEqual(check(item, '<think>\nA M1 0-2')['zero_reason'], 'unfinished_thinking')


if __name__ == '__main__':
    unittest.main()
