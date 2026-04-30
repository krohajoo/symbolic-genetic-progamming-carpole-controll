import numpy as np
import random
from scipy.optimize import differential_evolution
from concurrent.futures import ProcessPoolExecutor
import copy


def get_weight_refs(individual, include_root_weight=True):
    """Collect mutable weight references from a symbolic tree individual."""
    refs = []

    if include_root_weight and hasattr(individual, "root_weight"):
        refs.append(("root", individual, None))

    for node in individual.get_nodes():
        for i in range(len(getattr(node, "weights", []))):
            refs.append(("node", node, i))

    return refs


def set_weight_values(refs, values):
    """Assign numeric values to previously collected weight references."""
    for (kind, obj, idx), value in zip(refs, values):
        if kind == "root":
            obj.root_weight = float(value)
        else:
            obj.weights[idx] = float(value)


class GPParameterOptimizer:
    """Optimize numeric weights of a symbolic tree individual.

    Structural tree nodes remain unchanged. Only the root weight and node
    weights are optimized using differential evolution.
    """
    def __init__(self, fitness, bounds=(-50.0, 50.0), maxiter=5, popsize=8, seed=42,
                 include_root_weight=True, l2=0.0):
        self.fitness = fitness
        self.bounds = bounds
        self.maxiter = int(maxiter)
        self.popsize = int(popsize)
        self.seed = int(seed)
        self.include_root_weight = bool(include_root_weight)
        self.l2 = float(l2)

    def optimize(self, individual):
        refs = get_weight_refs(individual, include_root_weight=self.include_root_weight)

        if not refs:
            return self.fitness.evaluate(individual), individual

        def objective(values):
            values = np.asarray(values, float)
            set_weight_values(refs, values)

            score = self.fitness.evaluate(individual)
            penalty = self.l2 * float(np.sum(values ** 2))

            return -score + penalty

        res = differential_evolution(
            objective,
            [self.bounds] * len(refs),
            seed=self.seed,
            maxiter=self.maxiter,
            popsize=self.popsize,
            polish=False,
            updating="immediate",
            workers=1
        )

        set_weight_values(refs, np.asarray(res.x, float))

        return -float(res.fun), individual


def optimize_one(args):
    idx, ind, param_optimizer = args

    random.seed(10_000 + idx)
    np.random.seed(20_000 + idx)

    opt = copy.deepcopy(param_optimizer)
    opt.seed = 30_000 + idx

    ind = copy.deepcopy(ind)
    score, opt_ind = opt.optimize(ind)

    return opt_ind, score


class GPTraining:
    """Training loop combining genetic programming with parameter optimization.

    Each individual is first optimized with respect to its numeric weights and
    then ranked by the resulting fitness score. Population updates are delegated
    to the configured genetic programming object.
    """
    def __init__(self, gp, param_optimizer):
        self.gp = gp
        self.param_optimizer = param_optimizer

    def evaluate_pool_parallel(self, pool, max_workers=16):
        tasks = [(i, ind, self.param_optimizer) for i, ind in enumerate(pool)]

        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            scored = list(ex.map(optimize_one, tasks))

        return sorted(scored, key=lambda tup: tup[1], reverse=True)

    def run(self, G=10, max_workers=16):
        pool = self.gp._init_pool()

        for gen in range(G):
            pool_sorted = self.evaluate_pool_parallel(pool, max_workers=max_workers)

            best_ind, best_score = pool_sorted[0]
            print(f"gen {gen}: score={best_score:.6f}, best={best_ind}")

            pool = [ind for ind, score in pool_sorted]

            if getattr(self.gp, "use_igp", False):
                niches = self.gp._create_niches(pool)
                offspring = self.gp._make_offspring_igp(niches, self.gp.lambda_)

                offspring_sorted = self.evaluate_pool_parallel(offspring, max_workers=max_workers)

                combined_sorted = pool_sorted + offspring_sorted
                pool = self._inclusive_tournament_from_scored(combined_sorted, self.gp.N)

            else:
                selected = self._select_from_scored(pool_sorted)
                pairs = self._make_pairs(pool_sorted, selected)

                children = self.gp._crossover(pairs)
                mutated = self.gp._mutate(children)

                pool = (selected + mutated)[:self.gp.N]

        return self.evaluate_pool_parallel(pool, max_workers=max_workers)

    def _select_from_scored(self, pool_sorted):
        max_idx = max(1, int(np.floor(self.gp.p_s * len(pool_sorted))))
        return [ind for ind, score in pool_sorted[:max_idx]]
    
    def _inclusive_tournament_from_scored(self, scored, mu):
        inds = [ind for ind, score in scored]
        niches = self.gp._create_niches(inds)
        score_map = {id(ind): score for ind, score in scored}
        survivors = []

        while len(survivors) < mu:
            nonempty = self.gp._nonempty_niches(niches)

            if not nonempty:
                break

            niche = random.choice(nonempty)
            k = min(self.gp.k, len(niche))
            draw = random.sample(niche, k=k)

            winner = self.gp._double_tournament_winner(draw, score_map)
            survivors.append(winner)

            niche.remove(winner)

        if len(survivors) < mu:
            remaining = [
                ind for ind, score in sorted(scored, key=lambda tup: tup[1], reverse=True)
                if ind not in survivors
            ]
            survivors.extend(remaining[:mu - len(survivors)])

        return survivors[:mu]

    def _make_pairs(self, pool_sorted, selected):
        pairs = []
        need = self.gp.N - len(selected)
        remaining = (need + 1) // 2

        while len(pairs) < remaining:
            parents = []

            for _ in range(2):
                draw = random.sample(pool_sorted, k=min(self.gp.k, len(pool_sorted)))
                draw = sorted(draw, key=lambda tup: tup[1], reverse=True)
                parents.append(draw[0][0])

            pairs.append(parents)

        return pairs