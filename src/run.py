import argparse
import random

import numpy as np

from environment import CarPole, CarPoleEnvironment
from integrator import RK4Integrator
from sampler import MonteCarloSampler, BandMonteCarloSampler
from evaluator import Criterion, Evaluator
from utils import summarize_results

from tree.fitness import TrackLimitFitness
from tree.nodes import (
    XNode,
    XDotNode,
    ThetaNode,
    ThetaDotNode,
    Constant1Node,
    PlusNode,
    SubNode,
    MulNode,
)
from tree.controller import GeneticProgramming
from tree.optimizer import GPParameterOptimizer, GPTraining


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--generations", type=int, default=20)
    parser.add_argument("--population", type=int, default=50)
    parser.add_argument("--train-theta", type=float, default=10.0)
    parser.add_argument("--train-n", type=int, default=20)
    parser.add_argument("--eval-n", type=int, default=20)
    parser.add_argument("--T", type=float, default=10.0)
    parser.add_argument("--u-max", type=float, default=10.0)
    parser.add_argument("--x-limit", type=float, default=2.4)
    return parser.parse_args()


class RawGPController:
    def __init__(self, tree):
        self.tree = tree

    def __call__(self, s):
        s = np.asarray(s, float).reshape(-1)
        u = float(self.tree.eval(s))

        if not np.isfinite(u):
            return 0.0

        return u


class LimitedXRayFitness(TrackLimitFitness):
    def evaluate(self, individual):
        return self.score_controller(RawGPController(individual))


def build_env(args):
    integrator = RK4Integrator(dt=0.01)

    carpole = CarPole(
        M=0.1,
        m=0.02,
        l=0.1,
        g=-9.8,
        b=0.0,
    )

    return CarPoleEnvironment(
        carpole=carpole,
        integrator=integrator,
        controller=None,
        u_max=args.u_max,
        x_limit=args.x_limit,
    )


def build_train_sampler(args):
    return MonteCarloSampler(
        theta=args.train_theta,
        theta_dot=50.0,
        x=0.5,
        x_dot=0.5,
    )


def train(args):
    env = build_env(args)
    train_sampler = build_train_sampler(args)

    fitness = LimitedXRayFitness(
        env=env,
        sampler=train_sampler,
        T=args.T,
        N=args.train_n,
        seed=args.seed,
        nan_penalty=1e12,
    )

    functions = [PlusNode, SubNode, MulNode]
    terminals = [XNode, XDotNode, ThetaNode, ThetaDotNode, Constant1Node]

    gp = GeneticProgramming(
        F=functions,
        T=terminals,
        fitness=fitness,
        N=args.population,
        k=3,
        p_s=0.2,
        max_depth=3,
        probs=[0.8, 0.4, 0.1],
        p_c=0.8,
        p_m=0.4,
        n_niches=3,
        lambda_ratio=0.5,
        use_igp=True,
    )

    param_optimizer = GPParameterOptimizer(
        fitness=fitness,
        bounds=(-3.0, 3.0),
        maxiter=5,
        popsize=8,
        seed=args.seed,
        include_root_weight=False,
        l2=1e-4,
    )

    trainer = GPTraining(gp=gp, param_optimizer=param_optimizer)
    results = trainer.run(G=args.generations, max_workers=args.workers)

    return env, results


def evaluate_bands(env, controller, args):
    env.set_controller(controller)

    criterion = Criterion(
        theta_tol_deg=1.0,
        theta_dot_tol_deg_s=20.0,
        x_tol=0.1,
        x_dot_tol=0.1,
        dwell_time=2.0,
    )

    all_results = []
    bands = [(0, 10), (10, 20), (20, 30)]

    for low, high in bands:
        sampler = BandMonteCarloSampler(
            theta_low=low,
            theta_high=high,
            theta_dot=50.0,
            x=0.5,
            x_dot=0.5,
        )

        evaluator = Evaluator(
            env=env,
            criterion=criterion,
            sampler=sampler,
            Q=np.eye(4),
            R=np.array([[1.0]]),
            x_limit=args.x_limit,
            seed=args.seed,
        )

        all_results.extend(evaluator.run(T=args.T, N=args.eval_n, label=f"{low}-{high}"))

    df_eps, df_summary = summarize_results(all_results)

    print("\n=== Aggregated Summary by Band ===")
    print(df_summary.to_string(index=False))

    print("\n=== Overall Frequencies: success / fail_reason ===")
    print(df_eps["success"].value_counts(dropna=False).to_string())
    print()
    print(df_eps["fail_reason"].value_counts(dropna=False).to_string())


if __name__ == "__main__":
    args = parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    print(
        f"Training TrackLimitFitness: seed={args.seed}, "
        f"population={args.population}, generations={args.generations}, "
        f"train_n={args.train_n}, T={args.T}, "
        f"u_max={args.u_max}, x_limit={args.x_limit}"
    )

    env, results = train(args)
    best_tree, best_score = results[0]

    print("\n=== Best GP Program ===")
    print("score:", best_score)
    print("u(s):", best_tree)

    print("\n=== Top 5 ===")
    for i, (tree, score) in enumerate(results[:5], start=1):
        print(f"Rank {i}: score={score:.6f}, u={tree}")

    evaluate_bands(env, RawGPController(best_tree), args)