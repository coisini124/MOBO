import torch
from torch import Tensor
from torch.distributions import Normal
from botorch.acquisition import AcquisitionFunction
from botorch.utils.transforms import unnormalize, normalize
from botorch.optim.optimize import optimize_acqf, optimize_acqf_list
from botorch.acquisition.objective import GenericMCObjective
from botorch.utils.multi_objective.scalarization import get_chebyshev_scalarization
from botorch.utils.multi_objective.box_decompositions.non_dominated import (
    FastNondominatedPartitioning,
)
from botorch.utils.multi_objective.pareto import is_non_dominated
from botorch.acquisition.multi_objective.monte_carlo import (
    qExpectedHypervolumeImprovement,
    qNoisyExpectedHypervolumeImprovement,
)
from botorch.acquisition.multi_objective.analytic import ExpectedHypervolumeImprovement
from botorch.acquisition.monte_carlo import qNoisyExpectedImprovement
from botorch.utils.sampling import sample_simplex


class PEHVI(AcquisitionFunction):
    """Pointwise Expected Hypervolume Improvement (pEHVI)."""

    def __init__(self, model, ref_point, pareto_front, mode="penalty_min", tau=0.1):
        super().__init__(model=model)
        self.register_buffer("ref_point", ref_point)
        self.register_buffer("pareto_front", pareto_front)
        self.mode = mode
        self.tau = tau
        self.normal = Normal(0, 1)

    def forward(self, X: Tensor) -> Tensor:
        if X.dim() == 2:
            X = X.unsqueeze(0)

        posterior = self.model.posterior(X)
        mean = posterior.mean
        variance = posterior.variance

        u = mean[..., 0, :]
        s = variance[..., 0, :].clamp_min(1e-12).sqrt()

        f = self.pareto_front
        ref_point = self.ref_point

        valid_mask = (f >= ref_point).all(dim=-1)
        valid_f = f[valid_mask]

        if valid_f.numel() == 0:
            z = (u - ref_point) / s
            return ((u - ref_point) * self.normal.cdf(z) + s * self.normal.log_prob(z).exp()).prod(dim=-1)

        z1 = (u - ref_point) / s
        Phi1 = (u - ref_point) * self.normal.cdf(z1) + s * self.normal.log_prob(z1).exp()

        u_exp = u.unsqueeze(1)
        s_exp = s.unsqueeze(1)
        f_exp = valid_f.unsqueeze(0)
        z2 = (u_exp - f_exp) / s_exp
        Phi2 = (u_exp - f_exp) * self.normal.cdf(z2) + s_exp * self.normal.log_prob(z2).exp()

        prod_Phi1 = Phi1.prod(dim=-1)
        Phi1_exp = Phi1.unsqueeze(1)
        prod_diff = (Phi1_exp - Phi2).prod(dim=-1)
        ehvi = prod_Phi1.unsqueeze(1) - prod_diff

        if self.mode == "penalty_min":
            dominated = (valid_f.unsqueeze(0) >= u.unsqueeze(1)).all(dim=-1)
            any_dominated = dominated.any(dim=1)
            diff = valid_f.unsqueeze(0) - u.unsqueeze(1)
            neg_metric = (1 + diff.clamp(min=0)).prod(dim=-1) - 1
            neg_metric = neg_metric.max(dim=1).values
            pEHVI = ehvi.min(dim=1).values
            return torch.where(any_dominated, -neg_metric, pEHVI)

        if self.mode == "penalty_softmin":
            dominated = (valid_f.unsqueeze(0) >= u.unsqueeze(1)).all(dim=-1)
            any_dominated = dominated.any(dim=1)
            diff = valid_f.unsqueeze(0) - u.unsqueeze(1)
            neg_metric = (1 + diff.clamp(min=0)).prod(dim=-1) - 1
            neg_metric = neg_metric.max(dim=1).values
            pEHVI = -self.tau * torch.logsumexp(-ehvi / self.tau, dim=1)
            pEHVI = pEHVI.clamp_min(0.0)
            return torch.where(any_dominated, -neg_metric, pEHVI)

        if self.mode == "no_penalty_min":
            return ehvi.min(dim=1).values

        if self.mode == "no_penalty_softmin":
            pEHVI = -self.tau * torch.logsumexp(-ehvi / self.tau, dim=1)
            return pEHVI.clamp_min(0.0)

        raise ValueError(f"Unknown PEHVI mode: {self.mode}")


class AnchoredPEHVI(AcquisitionFunction):
    """pEHVI contribution associated with one selected front point."""
    def __init__(self, model, ref_point, anchor_point):
        super().__init__(model=model)
        self.register_buffer("ref_point", ref_point)
        self.register_buffer("anchor_point", anchor_point)
        self.normal = Normal(0, 1)
    def forward(self, X: Tensor) -> Tensor:
        if X.dim() == 2:
            X = X.unsqueeze(0)
        posterior = self.model.posterior(X)
        mean = posterior.mean
        variance = posterior.variance
        u = mean[..., 0, :]
        s = variance[..., 0, :].clamp_min(1e-12).sqrt()
        f = self.anchor_point
        r = self.ref_point
        dominated = (f.unsqueeze(0) >= u).all(dim=-1)
        diff = f.unsqueeze(0) - u
        neg_metric = (1 + diff.clamp(min=0)).prod(dim=-1) - 1
        z1 = (u - r) / s
        Phi1 = (u - r) * self.normal.cdf(z1) + s * self.normal.log_prob(z1).exp()
        z2 = (u - f) / s
        Phi2 = (u - f) * self.normal.cdf(z2) + s * self.normal.log_prob(z2).exp()
        ehvi = Phi1.prod(dim=-1) - (Phi1 - Phi2).prod(dim=-1)
        return torch.where(dominated, -neg_metric, ehvi)

def get_layered_front_points(Y, q, ref_point):
    """Collect q valid anchor points from successive non-dominated layers."""
    remaining = Y[(Y >= ref_point).all(dim=-1)]
    layers = []
    while remaining.shape[0] > 0 and sum(layer.shape[0] for layer in layers) < q:
        mask = is_non_dominated(remaining)
        layers.append(remaining[mask])  #支配点存入当前层
        remaining = remaining[~mask]    #去掉存入的点

    if not layers:
        return None, remaining

    candidates = torch.cat(layers, dim=0)
    if candidates.shape[0] >= q:
        perm = torch.randperm(candidates.shape[0], device=candidates.device)[:q]    #随机无放回选择q个点
        return candidates[perm], candidates

    #如果不够，就有放回抽取
    extra = torch.randint(candidates.shape[0], (q - candidates.shape[0],), device=candidates.device)
    anchors = torch.cat([candidates, candidates[extra]], dim=0)
    return anchors, candidates


def optimize_pEHVI_and_get_observation(model, train_x, problem,
                                        tkwargs, NOISE_SE, NUM_RESTARTS, RAW_SAMPLES,
                                        mode="penalty_min", tau=0.1,
                                        front_source="posterior", train_obj_true=None):
    """Optimizes the pEHVI acquisition function (q=1), and returns a new candidate and observation."""
    standard_bounds = torch.zeros(2, problem.dim, **tkwargs)
    standard_bounds[1] = 1

    if front_source == "posterior":
        with torch.no_grad():
            front_Y = model.posterior(normalize(train_x, problem.bounds)).mean
    elif front_source == "true":
        if train_obj_true is None:
            raise ValueError("train_obj_true must be provided when front_source='true'")
        front_Y = train_obj_true
    else:
        raise ValueError(f"Unknown front_source: {front_source}")
    pareto_mask = is_non_dominated(front_Y)
    pareto_front = front_Y[pareto_mask]

    acq_func = PEHVI(
        model=model,
        ref_point=problem.ref_point,
        pareto_front=pareto_front,
        mode=mode,
        tau=tau,
    )

    candidates, _ = optimize_acqf(
        acq_function=acq_func,
        bounds=standard_bounds,
        q=1,
        num_restarts=NUM_RESTARTS,
        raw_samples=RAW_SAMPLES,
        options={"batch_limit": 5, "maxiter": 200},
    )

    new_x = unnormalize(candidates.detach(), bounds=problem.bounds)
    new_obj_true = problem(new_x)
    new_obj = new_obj_true + torch.randn_like(new_obj_true) * NOISE_SE
    return new_x, new_obj, new_obj_true


def optimize_qpEHVI_and_get_observation(model, train_x, problem,
                                         tkwargs, NOISE_SE, BATCH_SIZE,
                                         NUM_RESTARTS, RAW_SAMPLES):
    """Optimizes anchored pEHVI for q selected front points and returns a batch."""
    standard_bounds = torch.zeros(2, problem.dim, **tkwargs)
    standard_bounds[1] = 1

    with torch.no_grad():
        front_Y = model.posterior(normalize(train_x, problem.bounds)).mean
    anchors, _ = get_layered_front_points(front_Y, BATCH_SIZE, problem.ref_point)

    candidate_list = []
    if anchors is None:
        acq_func = PEHVI(
            model=model,
            ref_point=problem.ref_point,
            pareto_front=front_Y[:0],
        )
        acq_funcs = [acq_func for _ in range(BATCH_SIZE)]
    else:
        acq_funcs = [
            AnchoredPEHVI(
                model=model,
                ref_point=problem.ref_point,
                anchor_point=anchor,
            )
            for anchor in anchors
        ]

    for acq_func in acq_funcs:
        candidate, _ = optimize_acqf(
            acq_function=acq_func,
            bounds=standard_bounds,
            q=1,
            num_restarts=NUM_RESTARTS,
            raw_samples=RAW_SAMPLES,
            options={"batch_limit": 5, "maxiter": 200},
        )
        candidate_list.append(candidate)

    candidates = torch.cat(candidate_list, dim=0)
    new_x = unnormalize(candidates.detach(), bounds=problem.bounds)
    new_obj_true = problem(new_x)
    new_obj = new_obj_true + torch.randn_like(new_obj_true) * NOISE_SE
    return new_x, new_obj, new_obj_true


def optimize_qehvi_and_get_observation(model, train_x, problem, sampler,
                                        tkwargs, NOISE_SE, BATCH_SIZE,
                                        NUM_RESTARTS, RAW_SAMPLES):
    """Optimizes the qEHVI acquisition function, and returns a new candidate and observation."""
    standard_bounds = torch.zeros(2, problem.dim, **tkwargs)
    standard_bounds[1] = 1
    with torch.no_grad():
        pred = model.posterior(normalize(train_x, problem.bounds)).mean
    partitioning = FastNondominatedPartitioning(
        ref_point=problem.ref_point,
        Y=pred,
    )
    acq_func = qExpectedHypervolumeImprovement(
        model=model,
        ref_point=problem.ref_point,
        partitioning=partitioning,
        sampler=sampler,
    )
    candidates, _ = optimize_acqf(
        acq_function=acq_func,
        bounds=standard_bounds,
        q=BATCH_SIZE,
        num_restarts=NUM_RESTARTS,
        raw_samples=RAW_SAMPLES,
        options={"batch_limit": 5, "maxiter": 200},
        sequential=True,
    )
    new_x = unnormalize(candidates.detach(), bounds=problem.bounds)
    new_obj_true = problem(new_x)
    new_obj = new_obj_true + torch.randn_like(new_obj_true) * NOISE_SE
    return new_x, new_obj, new_obj_true


def optimize_qnehvi_and_get_observation(model, train_x, problem, sampler,
                                         tkwargs, NOISE_SE, BATCH_SIZE,
                                         NUM_RESTARTS, RAW_SAMPLES):
    """Optimizes the qNEHVI acquisition function, and returns a new candidate and observation."""
    standard_bounds = torch.zeros(2, problem.dim, **tkwargs)
    standard_bounds[1] = 1
    acq_func = qNoisyExpectedHypervolumeImprovement(
        model=model,
        ref_point=problem.ref_point.tolist(),
        X_baseline=normalize(train_x, problem.bounds),
        prune_baseline=True,
        sampler=sampler,
    )
    candidates, _ = optimize_acqf(
        acq_function=acq_func,
        bounds=standard_bounds,
        q=BATCH_SIZE,
        num_restarts=NUM_RESTARTS,
        raw_samples=RAW_SAMPLES,
        options={"batch_limit": 5, "maxiter": 200},
        sequential=True,
    )
    new_x = unnormalize(candidates.detach(), bounds=problem.bounds)
    new_obj_true = problem(new_x)
    new_obj = new_obj_true + torch.randn_like(new_obj_true) * NOISE_SE
    return new_x, new_obj, new_obj_true


def optimize_qnparego_and_get_observation(model, train_x, problem, sampler,
                                           tkwargs, NOISE_SE, BATCH_SIZE,
                                           NUM_RESTARTS, RAW_SAMPLES):
    """Optimizes the qNParEGO acquisition function, and returns a new candidate and observation."""
    standard_bounds = torch.zeros(2, problem.dim, **tkwargs)
    standard_bounds[1] = 1
    train_x_normalized = normalize(train_x, problem.bounds)
    with torch.no_grad():
        pred = model.posterior(train_x_normalized).mean
    acq_func_list = []
    for _ in range(BATCH_SIZE):
        weights = sample_simplex(problem.num_objectives, **tkwargs).squeeze()
        objective = GenericMCObjective(
            get_chebyshev_scalarization(weights=weights, Y=pred)
        )
        acq_func = qNoisyExpectedImprovement(
            model=model,
            objective=objective,
            X_baseline=train_x_normalized,
            sampler=sampler,
            prune_baseline=True,
        )
        acq_func_list.append(acq_func)
    candidates, _ = optimize_acqf_list(
        acq_function_list=acq_func_list,
        bounds=standard_bounds,
        num_restarts=NUM_RESTARTS,
        raw_samples=RAW_SAMPLES,
        options={"batch_limit": 5, "maxiter": 200},
    )
    new_x = unnormalize(candidates.detach(), bounds=problem.bounds)
    new_obj_true = problem(new_x)
    new_obj = new_obj_true + torch.randn_like(new_obj_true) * NOISE_SE
    return new_x, new_obj, new_obj_true
