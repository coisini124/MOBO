import torch
from botorch.models.gp_regression import SingleTaskGP
from botorch.models.model_list_gp_regression import ModelListGP
from gpytorch.mlls.sum_marginal_log_likelihood import SumMarginalLogLikelihood
from botorch.utils.transforms import normalize
from botorch.utils.sampling import draw_sobol_samples


def generate_initial_data(problem, n=6, NOISE_SE=None):
    # generate training data
    train_x = draw_sobol_samples(bounds=problem.bounds, n=n, q=1).squeeze(1)
    train_obj_true = problem(train_x)
    if NOISE_SE is not None:
        train_obj = train_obj_true + torch.randn_like(train_obj_true) * NOISE_SE
    else:
        train_obj = train_obj_true.clone()
    return train_x, train_obj, train_obj_true


def initialize_model(train_x, train_obj, bounds, NOISE_SE):
    # define models for objective and constraint
    train_x = normalize(train_x, bounds)
    models = []
    for i in range(train_obj.shape[-1]):
        train_y = train_obj[..., i : i + 1]
        train_yvar = torch.full_like(train_y, NOISE_SE[i] ** 2)
        models.append(
            SingleTaskGP(train_x, train_y, train_yvar)
        )
    model = ModelListGP(*models)
    mll = SumMarginalLogLikelihood(model.likelihood, model)
    return mll, model