import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

import argparse
import csv
import time
import warnings

import torch
from botorch.fit import fit_gpytorch_mll
from botorch.sampling.normal import SobolQMCNormalSampler
from botorch.utils.multi_objective.box_decompositions.dominated import (
    DominatedPartitioning,
)

from acquisition import (
    optimize_pEHVI_and_get_observation,
    optimize_qehvi_and_get_observation,
    optimize_qnehvi_and_get_observation,
    optimize_qnparego_and_get_observation,
    optimize_qpEHVI_and_get_observation,
)
from models import generate_initial_data, initialize_model
from test_problems import get_problems


warnings.filterwarnings("ignore")


METHODS = ("qNParEGO", "qEHVI", "qNEHVI", "pEHVI", "qpEHVI")


def compute_hv(problem, train_obj_true):
    bd = DominatedPartitioning(ref_point=problem.ref_point, Y=train_obj_true)
    return bd.compute_hypervolume().item()


def clone_state(train_x, train_obj, train_obj_true):
    return {
        "train_x": train_x.clone(),
        "train_obj": train_obj.clone(),
        "train_obj_true": train_obj_true.clone(),
    }


def append_observation(state, new_x, new_obj, new_obj_true):
    state["train_x"] = torch.cat([state["train_x"], new_x])
    state["train_obj"] = torch.cat([state["train_obj"], new_obj])
    state["train_obj_true"] = torch.cat([state["train_obj_true"], new_obj_true])


def fit_model(state, bounds, noise_se):
    mll, model = initialize_model(
        state["train_x"], state["train_obj"], bounds, noise_se
    )
    fit_gpytorch_mll(mll)
    return model


def add_pehvi_batch(state, problem, bounds, noise_se, tkwargs,
                    batch_size, num_restarts, raw_samples):
    for _ in range(batch_size):
        model = fit_model(state, bounds, noise_se)
        new_x, new_obj, new_obj_true = optimize_pEHVI_and_get_observation(
            model,
            state["train_x"],
            problem,
            tkwargs,
            noise_se,
            num_restarts,
            raw_samples,
            mode="penalty_min",
        )
        append_observation(state, new_x, new_obj, new_obj_true)


def run_trial(trial_id, args, tkwargs):
    if args.seed is not None:
        torch.manual_seed(args.seed + trial_id)

    noise_se = torch.tensor([1e-6, 1e-6], **tkwargs)
    problem = get_problems(args.problem, args.dim, **tkwargs)
    bounds = problem.bounds
    num_initial = 2 * (args.dim + 1)

    train_x0, train_obj0, train_obj_true0 = generate_initial_data(
        problem, num_initial, noise_se
    )
    states = {
        method: clone_state(train_x0, train_obj0, train_obj_true0)
        for method in METHODS
    }
    hvs = {
        method: [compute_hv(problem, states[method]["train_obj_true"])]
        for method in METHODS
    }
    traces = []
    initial_hvs = {method: hvs[method][-1] for method in METHODS}
    traces.append({
        "trial": trial_id + 1,
        "batch": 0,
        "evaluations": num_initial,
        **initial_hvs,
    })

    print(
        f'Trial {trial_id + 1:>2}/{args.trials}, Batch {0:>2}: '
        f'Hypervolume (qNParEGO, qEHVI, qNEHVI, pEHVI, qpEHVI) = '
        f'({hvs["qNParEGO"][-1]:.4f}, {hvs["qEHVI"][-1]:.4f}, '
        f'{hvs["qNEHVI"][-1]:.4f}, {hvs["pEHVI"][-1]:.4f}, '
        f'{hvs["qpEHVI"][-1]:.4f}), evaluations: {num_initial}',
        flush=True,
    )

    evaluation = num_initial
    batch = 0
    while evaluation < args.max_evaluation:
        model_qparego = fit_model(states["qNParEGO"], bounds, noise_se)
        model_qehvi = fit_model(states["qEHVI"], bounds, noise_se)
        model_qnehvi = fit_model(states["qNEHVI"], bounds, noise_se)
        model_qpehvi = fit_model(states["qpEHVI"], bounds, noise_se)

        sampler_qparego = SobolQMCNormalSampler(
            sample_shape=torch.Size([args.mc_samples])
        )
        sampler_qehvi = SobolQMCNormalSampler(
            sample_shape=torch.Size([args.mc_samples])
        )
        sampler_qnehvi = SobolQMCNormalSampler(
            sample_shape=torch.Size([args.mc_samples])
        )

        new_x, new_obj, new_obj_true = optimize_qnparego_and_get_observation(
            model_qparego,
            states["qNParEGO"]["train_x"],
            problem,
            sampler_qparego,
            tkwargs,
            noise_se,
            args.batch_size,
            args.num_restarts,
            args.raw_samples,
        )
        append_observation(states["qNParEGO"], new_x, new_obj, new_obj_true)

        new_x, new_obj, new_obj_true = optimize_qehvi_and_get_observation(
            model_qehvi,
            states["qEHVI"]["train_x"],
            problem,
            sampler_qehvi,
            tkwargs,
            noise_se,
            args.batch_size,
            args.num_restarts,
            args.raw_samples,
        )
        append_observation(states["qEHVI"], new_x, new_obj, new_obj_true)

        new_x, new_obj, new_obj_true = optimize_qnehvi_and_get_observation(
            model_qnehvi,
            states["qNEHVI"]["train_x"],
            problem,
            sampler_qnehvi,
            tkwargs,
            noise_se,
            args.batch_size,
            args.num_restarts,
            args.raw_samples,
        )
        append_observation(states["qNEHVI"], new_x, new_obj, new_obj_true)

        add_pehvi_batch(
            states["pEHVI"],
            problem,
            bounds,
            noise_se,
            tkwargs,
            args.batch_size,
            args.num_restarts,
            args.raw_samples,
        )

        new_x, new_obj, new_obj_true = optimize_qpEHVI_and_get_observation(
            model_qpehvi,
            states["qpEHVI"]["train_x"],
            problem,
            tkwargs,
            noise_se,
            args.batch_size,
            args.num_restarts,
            args.raw_samples,
        )
        append_observation(states["qpEHVI"], new_x, new_obj, new_obj_true)

        for method in METHODS:
            hvs[method].append(compute_hv(problem, states[method]["train_obj_true"]))

        evaluation = states["qNParEGO"]["train_x"].shape[0]
        batch += 1
        row = {
            "trial": trial_id + 1,
            "batch": batch,
            "evaluations": evaluation,
            **{method: hvs[method][-1] for method in METHODS},
        }
        traces.append(row)

        print(
            f'Trial {trial_id + 1:>2}/{args.trials}, Batch {batch:>2}: '
            f'Hypervolume (qNParEGO, qEHVI, qNEHVI, pEHVI, qpEHVI) = '
            f'({hvs["qNParEGO"][-1]:.4f}, {hvs["qEHVI"][-1]:.4f}, '
            f'{hvs["qNEHVI"][-1]:.4f}, {hvs["pEHVI"][-1]:.4f}, '
            f'{hvs["qpEHVI"][-1]:.4f}), evaluations: {evaluation}',
            flush=True,
        )

    return {method: hvs[method][-1] for method in METHODS}, traces


def write_csv(path, rows, fieldnames):
    with open(path, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare qNParEGO, qEHVI, qNEHVI, pEHVI, and qpEHVI."
    )
    parser.add_argument("--trials", type=int, default=15)
    parser.add_argument("--problem", type=str, default="BraninCurrin")
    parser.add_argument("--dim", type=int, default=2)
    parser.add_argument("--max-evaluation", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--mc-samples", type=int, default=128)
    parser.add_argument("--num-restarts", type=int, default=10)
    parser.add_argument("--raw-samples", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--summary-csv", type=str, default="comparison_15_runs.csv")
    parser.add_argument("--trace-csv", type=str, default="comparison_15_traces.csv")
    args = parser.parse_args()
    if args.max_evaluation is None:
        args.max_evaluation = 2 * (args.dim + 1) + 200
    return args


if __name__ == "__main__":
    args = parse_args()
    tkwargs = {
        "dtype": torch.double,
        "device": torch.device("cpu"),
    }

    start_time = time.time()
    summary_rows = []
    trace_rows = []
    for trial_id in range(args.trials):
        final_hvs, traces = run_trial(trial_id, args, tkwargs)
        row = {"trial": trial_id + 1, **final_hvs}
        summary_rows.append(row)
        trace_rows.extend(traces)
        write_csv(args.summary_csv, summary_rows, ["trial", *METHODS])
        write_csv(args.trace_csv, trace_rows, ["trial", "batch", "evaluations", *METHODS])

    elapsed = time.time() - start_time
    print("\nFinal hypervolume summary:", flush=True)
    for row in summary_rows:
        print(
            f'Trial {row["trial"]:>2}: '
            f'qNParEGO={row["qNParEGO"]:.4f}, qEHVI={row["qEHVI"]:.4f}, '
            f'qNEHVI={row["qNEHVI"]:.4f}, pEHVI={row["pEHVI"]:.4f}, '
            f'qpEHVI={row["qpEHVI"]:.4f}',
            flush=True,
        )
    print(f"Saved summary to {args.summary_csv}", flush=True)
    print(f"Saved traces to {args.trace_csv}", flush=True)
    print(f"Elapsed seconds: {elapsed:.1f}", flush=True)
