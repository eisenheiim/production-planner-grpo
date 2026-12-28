"""Small, exact job shop problems and a strict reward for machine order JSON."""
from __future__ import annotations
import itertools
import json
import random
import re
from dataclasses import dataclass

LEVELS = {'easy': (2, 2), 'medium': (3, 2), 'hard': (3, 3), 'transfer': (4, 3)}

@dataclass(frozen=True)
class Problem:
    jobs: tuple[str, ...]
    machines: tuple[str, ...]
    # One (machine, duration) operation per machine for each job.
    routes: tuple[tuple[tuple[str, int], ...], ...]

    def as_dict(self) -> dict:
        return {'jobs': {j: [{'machine': m, 'duration': t} for m, t in route]
                         for j, route in zip(self.jobs, self.routes)}}


def canonical(problem: Problem) -> tuple:
    """Invariant under job names, machine names, and input listing order."""
    best = None
    for perm in itertools.permutations(problem.machines):
        machine_id = {name: i for i, name in enumerate(perm)}
        value = tuple(sorted(tuple((machine_id[m], duration) for m, duration in route)
                             for route in problem.routes))
        if best is None or value < best:
            best = value
    return best


def machine_orders(problem: Problem):
    for orders in itertools.product(itertools.permutations(problem.jobs), repeat=len(problem.machines)):
        yield dict(zip(problem.machines, orders))


def makespan(problem: Problem, plan: dict[str, tuple[str, ...] | list[str]]) -> int | None:
    """Return None if machine and job precedence edges make a cycle."""
    n_jobs, n_machines = len(problem.jobs), len(problem.machines)
    ops = n_jobs * n_machines
    successors = [[] for _ in range(ops)]
    indegree = [0] * ops
    duration = [0] * ops
    machine_op = {}
    for j, route in enumerate(problem.routes):
        for k, (machine, d) in enumerate(route):
            node = j * n_machines + k
            duration[node] = d
            machine_op[(problem.jobs[j], machine)] = node
            if k:
                previous = node - 1
                successors[previous].append(node)
                indegree[node] += 1
    for machine in problem.machines:
        order = plan[machine]
        for before, after in zip(order, order[1:]):
            a, b = machine_op[(before, machine)], machine_op[(after, machine)]
            successors[a].append(b)
            indegree[b] += 1
    queue = [i for i, degree in enumerate(indegree) if degree == 0]
    finish = [0] * ops
    visited = 0
    while queue:
        node = queue.pop()
        visited += 1
        for next_node in successors[node]:
            finish[next_node] = max(finish[next_node], finish[node] + duration[node])
            indegree[next_node] -= 1
            if indegree[next_node] == 0:
                queue.append(next_node)
    if visited != ops:
        return None
    return max(finish[i] + duration[i] for i in range(ops))


def enumerate_valid(problem: Problem) -> list[tuple[dict, int]]:
    return [(plan, time) for plan in machine_orders(problem)
            if (time := makespan(problem, plan)) is not None]


def shortest_job_first(problem: Problem) -> dict[str, tuple[str, ...]]:
    total = {job: sum(duration for _, duration in route)
             for job, route in zip(problem.jobs, problem.routes)}
    order = tuple(sorted(problem.jobs, key=lambda job: (total[job], job)))
    return {machine: order for machine in problem.machines}


def earliest_start_shortest_step(problem: Problem) -> dict[str, tuple[str, ...]]:
    """Schedule the available operation with earliest possible start time.

    If several operations can start at that time, choose the shortest one.
    Job and machine names break any remaining tie deterministically.
    """
    next_step = {job: 0 for job in problem.jobs}
    job_ready = {job: 0 for job in problem.jobs}
    machine_ready = {machine: 0 for machine in problem.machines}
    orders = {machine: [] for machine in problem.machines}
    for _ in range(len(problem.jobs) * len(problem.machines)):
        choices = []
        for job, route in zip(problem.jobs, problem.routes):
            index = next_step[job]
            if index == len(route):
                continue
            machine, duration = route[index]
            start = max(job_ready[job], machine_ready[machine])
            choices.append((start, duration, job, machine))
        start, duration, job, machine = min(choices)
        orders[machine].append(job)
        job_ready[job] = machine_ready[machine] = start + duration
        next_step[job] += 1
    return {machine: tuple(order) for machine, order in orders.items()}


class InvalidAnswer(ValueError):
    pass


def parse_answer(text: str, problem: Problem) -> dict[str, tuple[str, ...]]:
    if len(text) > 65536:
        raise InvalidAnswer('answer too long')
    final = text.partition('</think>')[2] if '</think>' in text else text
    final = final.strip()
    fenced = re.fullmatch(r'```(?:json)?[ \t]*\n(.*?)\n```', final, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        final = fenced.group(1).strip()
    if len(final) > 4096:
        raise InvalidAnswer('final answer too long')
    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise InvalidAnswer('repeated JSON key')
            result[key] = value
        return result
    try:
        value = json.loads(final, object_pairs_hook=unique_pairs,
                           parse_constant=lambda x: (_ for _ in ()).throw(InvalidAnswer('invalid number')))
    except (ValueError, TypeError) as exc:
        raise InvalidAnswer('malformed JSON or multiple JSON values') from exc
    if type(value) is not dict or set(value) != set(problem.machines):
        raise InvalidAnswer('missing or unknown machine')
    expected = set(problem.jobs)
    for machine in problem.machines:
        order = value[machine]
        if type(order) is not list or len(order) != len(problem.jobs) or any(type(job) is not str for job in order):
            raise InvalidAnswer('wrong job list')
        if set(order) != expected or len(set(order)) != len(order):
            raise InvalidAnswer('missing, repeated, or unknown job')
    return {machine: tuple(value[machine]) for machine in problem.machines}


def score_answer(text: str, problem: Problem, optimum: int) -> tuple[float, str]:
    try:
        plan = parse_answer(text, problem)
    except InvalidAnswer as exc:
        return 0.0, str(exc)
    time = makespan(problem, plan)
    if time is None:
        return 0.0, 'deadlock: precedence cycle'
    return optimum / time, f'valid: best {optimum}, answer {time}'


def make_problem(rng: random.Random, level: str) -> Problem:
    jobs_count, machines_count = LEVELS[level]
    jobs = tuple(chr(ord('A') + i) for i in range(jobs_count))
    machines = tuple(f'M{i+1}' for i in range(machines_count))
    routes = tuple(tuple((machine, rng.randint(1, 9)) for machine in rng.sample(machines, machines_count))
                   for _ in jobs)
    return Problem(jobs, machines, routes)


def generate_sets(seed: int = 2026, train_per_level: int | None = None,
                  test_per_level: int = 200, transfer_count: int = 100) -> dict[str, list[dict]]:
    rng = random.Random(seed)
    seen = set()
    output = {'train': [], 'test': [], 'transfer_test': []}
    for level in ('easy', 'medium', 'hard', 'transfer'):
        training_count = train_per_level if train_per_level is not None else {'easy': 100, 'medium': 1000, 'hard': 1000}.get(level, 0)
        targets = [('train', training_count), ('test', test_per_level)] if level != 'transfer' else [('transfer_test', transfer_count)]
        for split, count in targets:
            attempts = 0
            made = 0
            while made < count:
                attempts += 1
                if attempts > count * 1000:
                    raise RuntimeError(f'Could not generate enough distinct {level} problems')
                problem = make_problem(rng, level)
                signature = canonical(problem)
                if signature in seen:
                    continue
                valid = enumerate_valid(problem)
                times = [time for _, time in valid]
                if len(set(times)) < 2:
                    continue
                seen.add(signature)
                output[split].append({'level': level, 'problem': problem.as_dict(),
                                      'optimum': min(times), 'valid_plans': len(valid),
                                      'optimal_plans': times.count(min(times))})
                made += 1
    return output


def from_dict(data: dict) -> Problem:
    jobs = tuple(data['jobs'])
    routes = tuple(tuple((step['machine'], step['duration']) for step in data['jobs'][job]) for job in jobs)
    machines = tuple(sorted({machine for route in routes for machine, _ in route}))
    return Problem(jobs, machines, routes)


def answer_json(plan: dict) -> str:
    return json.dumps({machine: list(order) for machine, order in plan.items()}, separators=(',', ':'))
