import random
import copy
from .symbolic_tree import SymbolicTree
from .nodes import XNode, XDotNode, ThetaNode, ThetaDotNode, Constant1Node, PlusNode, MulNode
import math
import numpy as np


class GeneticProgrammController:
    """Controller wrapper for a symbolic expression tree.

    The tree output is passed through tanh, scaled by u_max, and returned with
    reversed sign as the control input.
    """
    def __init__(self, tree, u_max=10.0):
        self.tree = tree
        self.u_max = float(u_max)

    def __call__(self, s):
        s = np.asarray(s, float).reshape(-1)
        raw = float(self.tree.eval(s))
        u = self.u_max * np.tanh(raw)
        return float(-u)


class GeneticProgramming:
    """Genetic programming optimizer for symbolic controller trees.

    The optimizer evolves SymbolicTree individuals using selection, crossover,
    mutation, optional canonicalization, and either a standard generational
    scheme or an inclusive genetic programming variant with size-based niches.
    """
    def __init__(self, F, T, fitness, N=150, k=3, p_s=0.05, max_depth=3,
                probs=None, p_c=0.9, p_m=0.2, init_params=None,
                n_niches=10, lambda_ratio=1.2, use_igp=True,
                canonicalize_fn=None):
        self.F = F
        self.T = T
        self.N = int(N)
        self.k = int(k)
        self.p_s = float(p_s)
        self.p_c = float(p_c)
        self.p_m = float(p_m)
        self.max_depth = int(max_depth)
        self.probs = probs
        self.fitness = fitness
        self.init_fn = lambda F, T, max_depth, probs, **kwargs: SymbolicTree(F, T, max_depth=max_depth, probs=probs)
        self.init_params = {} if init_params is None else init_params

        self.n_niches = int(n_niches)
        self.lambda_ratio = float(lambda_ratio)
        self.lambda_ = max(1, int(round(self.lambda_ratio * self.N)))
        self.use_igp = bool(use_igp)
        self.canonicalize_fn = canonicalize_fn

    def _init_pool(self):
        if self.init_fn is not None:
            return [self.init_fn(self.F, self.T, self.max_depth, self.probs, **self.init_params) for _ in range(self.N)]

        return [SymbolicTree(self.F, self.T, max_depth=self.max_depth, probs=self.probs) for _ in range(self.N)]

    def run(self, G=10):
        pool = self._init_pool()

        if not self.use_igp:
            for _ in range(G):
                selected, pairs = self._select(pool)
                individuals = self._crossover(pairs)
                mutated = self._mutate(individuals)
                pool = (selected + mutated)[:self.N]

            return self._rank(pool)

        for _ in range(G):
            scored_pool = self._score_pool(pool)
            niches = self._create_niches([ind for ind, score in scored_pool])

            offspring = self._make_offspring_igp(niches, self.lambda_)

            combined = pool + offspring
            pool = self._inclusive_tournament(combined, self.N)

        return self._rank(pool)
    
    def _score_pool(self, pool):
        return [(ind, self.fitness.evaluate(ind)) for ind in pool]
    
    def _create_niches(self, pool):
        niches = [[] for _ in range(self.n_niches)]

        if not pool:
            return niches

        sizes = [ind.size() for ind in pool]
        s_min = min(sizes)
        s_max = max(sizes)

        if s_min == s_max:
            niches[0] = list(pool)
            return niches

        width = (s_max - s_min + 1e-12) / self.n_niches

        for ind, size in zip(pool, sizes):
            idx = int((size - s_min) / width)
            idx = min(self.n_niches - 1, max(0, idx))
            niches[idx].append(ind)

        return niches
    
    def _nonempty_niches(self, niches):
        return [n for n in niches if len(n) > 0]
    
    def _pick_from_niches(self, niches):
        nonempty = self._nonempty_niches(niches)

        if len(nonempty) == 0:
            raise RuntimeError("No non-empty niches available.")

        if len(nonempty) == 1:
            n = nonempty[0]
            p1 = random.choice(n)
            p2 = random.choice(n)
            return p1, p2

        n1, n2 = random.sample(nonempty, 2)
        return random.choice(n1), random.choice(n2)
    
    def _crossover_pair(self, parent1, parent2, include_root=True, max_tries=30):
        for _ in range(max_tries):
            p1, p2 = parent1.clone(), parent2.clone()

            ref1 = p1.sample_subtree_ref(include_root=include_root)
            ref2 = p2.sample_subtree_ref(include_root=include_root)

            if ref1 is None or ref2 is None:
                continue

            sub1 = p1.get_subtree(ref1)
            sub2 = p2.get_subtree(ref2)

            p1.set_subtree(ref1, copy.deepcopy(sub2))
            p2.set_subtree(ref2, copy.deepcopy(sub1))

            if p1.depth() <= p1.max_depth and p2.depth() <= p2.max_depth:
                return [p1, p2]

        return [parent1.clone(), parent2.clone()]
    
    def _make_offspring_igp(self, niches, lambda_):
        offspring = []

        while len(offspring) < lambda_:
            p1, p2 = self._pick_from_niches(niches)

            if random.random() < self.p_c:
                children = self._crossover_pair(p1, p2)
                for child in children:
                    child = self._maybe_mutate_one(child)
                    child = self._maybe_canonicalize(child)
                    offspring.append(child)
                    if len(offspring) >= lambda_:
                        break
            else:
                child = self._maybe_mutate_one(p1.clone())
                child = self._maybe_canonicalize(child)
                offspring.append(child)

        return offspring

    def _select(self, pool):
        pool_sorted = sorted(
            [(individual, self.fitness.evaluate(individual)) for individual in pool],
            key=lambda tup: tup[1],
            reverse=True
        )

        max_idx = max(1, math.floor(self.p_s * len(pool_sorted)))
        selected = [individual[0] for individual in pool_sorted[:max_idx]]
        pairs = []

        need = self.N - len(selected)
        remaining = (need + 1) // 2

        while len(pairs) < remaining:            # Tournament Selection
            parents = []
            for _ in range(2):
                draw = sorted(random.sample(pool_sorted, k=min(self.k, len(pool_sorted))), key=lambda tup: tup[1], reverse=True)
                parents.append(draw[0][0])
            pairs.append(parents)
        
        return selected, pairs
    
    def _maybe_mutate_one(self, ind, p_point=0.8, include_root=False, max_tries=20):
        child = ind.clone()

        if random.random() >= self.p_m:
            return child

        refs = child.enumerate_with_parents(include_root=include_root)
        if not refs:
            return child

        if random.random() < p_point:
            parent, idx, node, depth = random.choice(refs)

            if not node.children:
                child.set_subtree((parent, idx, node, depth), child._sample_T())
                return child

            candidates = []
            for ctor in child.F:
                cand = ctor.create(child.rng)
                if cand.arity == node.arity:
                    candidates.append(cand)

            if candidates:
                new_node = random.choice(candidates)
                new_node.children = node.children
                new_node.weights = list(getattr(node, "weights", [1.0] * node.arity))
                child.set_subtree((parent, idx, node, depth), new_node)

            return child

        for _ in range(max_tries):
            ref = random.choice(refs)
            _, _, _, ins_depth = ref
            remaining = child.max_depth - ins_depth

            if remaining <= 0:
                continue

            candidate = ind.clone()
            candidate.set_subtree(ref, candidate.generate_subtree(remaining, 0, ins_depth))

            if candidate.depth() <= candidate.max_depth:
                return candidate

        return ind.clone()
    
    def _maybe_canonicalize(self, ind):
        if self.canonicalize_fn is None:
            return ind

        if hasattr(ind, "canonicalize"):
            ind.canonicalize(self.canonicalize_fn)
            return ind

        root, factor = self.canonicalize_fn(ind.tree)
        ind.tree = root
        if hasattr(ind, "root_weight"):
            ind.root_weight *= factor

        return ind

    def _crossover(self, pairs, include_root=True, max_tries=30):
        individuals = []

        for (parent1, parent2) in pairs:
            if random.random() >= self.p_c:
                individuals.append(parent1.clone())
                if len(individuals) < self.N:
                    individuals.append(parent2.clone())
                continue

            made = False
            for _ in range(max_tries):
                p1, p2 = parent1.clone(), parent2.clone()

                ref1 = p1.sample_subtree_ref(include_root=include_root)
                ref2 = p2.sample_subtree_ref(include_root=include_root)
                if ref1 is None or ref2 is None:
                    continue

                sub1 = p1.get_subtree(ref1)
                sub2 = p2.get_subtree(ref2)

                p1.set_subtree(ref1, copy.deepcopy(sub2))
                p2.set_subtree(ref2, copy.deepcopy(sub1))

                if p1.depth() <= p1.max_depth and p2.depth() <= p2.max_depth:
                    individuals.append(p1)
                    if len(individuals) < self.N:
                        individuals.append(p2)
                    made = True
                    break

            if not made:
                individuals.append(parent1.clone())
                if len(individuals) < self.N:
                    individuals.append(parent2.clone())

            if len(individuals) >= self.N:
                break

        return individuals
    
    def _mutate(self, individuals, p_point=0.8, include_root=False, max_tries=20):
        mutated = []

        for ind in individuals:
            child = ind.clone()

            if random.random() >= self.p_m:
                mutated.append(child)
                continue

            refs = child.enumerate_with_parents(include_root=include_root)
            if not refs:
                mutated.append(child)
                continue

            if random.random() < p_point:
                parent, idx, node, depth = random.choice(refs)

                if not node.children:
                    child.set_subtree((parent, idx, node, depth), child._sample_T())
                    mutated.append(child)
                    continue

                candidates = []
                for ctor in child.F:
                    cand = ctor.create(child.rng)
                    if cand.arity == node.arity:
                        candidates.append(cand)

                if candidates:
                    new_node = random.choice(candidates)
                    new_node.children = node.children
                    child.set_subtree((parent, idx, node, depth), new_node)

                mutated.append(child)
                continue

            done = False
            for _ in range(max_tries):
                ref = random.choice(refs)
                _, _, _, ins_depth = ref
                remaining = child.max_depth - ins_depth
                if remaining <= 0:
                    continue

                child.set_subtree(ref, child.generate_subtree(remaining, 0, ins_depth))
                if child.depth() <= child.max_depth:
                    done = True
                    break

                child = ind.clone()

            mutated.append(child if done else ind.clone())

            if len(mutated) >= self.N:
                break

        return mutated

    def _double_tournament_winner(self, draw, score_map, fitness_eps=0.1):
        best_score = max(score_map[id(ind)] for ind in draw)

        near_best = [
            ind for ind in draw
            if score_map[id(ind)] >= best_score - abs(best_score) * fitness_eps
        ]

        return min(near_best, key=lambda ind: ind.size())
    
    def _inclusive_tournament(self, pool, mu):
        scored = self._score_pool(pool)
        niches = self._create_niches([ind for ind, score in scored])

        score_map = {id(ind): score for ind, score in scored}
        survivors = []

        while len(survivors) < mu:
            nonempty = self._nonempty_niches(niches)

            if not nonempty:
                break

            niche = random.choice(nonempty)
            k = min(self.k, len(niche))
            draw = random.sample(niche, k=k)

            winner = self._double_tournament_winner(draw, score_map)
            survivors.append(winner)

            niche.remove(winner)

        if len(survivors) < mu:
            remaining = [ind for ind, score in sorted(scored, key=lambda tup: tup[1], reverse=True) if ind not in survivors]
            survivors.extend(remaining[:mu - len(survivors)])

        return survivors[:mu]