import torch
from botorch.fit import fit_gpytorch_mll
from botorch.sampling.normal import SobolQMCNormalSampler
from botorch.utils.multi_objective.box_decompositions.dominated import (
    DominatedPartitioning,
)
from test_problems import get_problems
from models import generate_initial_data, initialize_model
from acquisition import (
    optimize_qehvi_and_get_observation,
    optimize_qnehvi_and_get_observation,
    optimize_qnparego_and_get_observation,
    optimize_qpEHVI_and_get_observation,
)
import warnings
warnings.filterwarnings("ignore")

if __name__ == '__main__':
    tkwargs = {
        "dtype": torch.double,
        "device": torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    }
    NOISE_SE = torch.tensor([15.19, 0.63], **tkwargs)

    fun_name = 'BraninCurrin'
    num_vari = 2
    num_initial = 2 * (num_vari + 1)
    max_evaluation = num_initial + 200
    BATCH_SIZE = 4
    MC_SAMPLES = 128
    NUM_RESTARTS = 10
    RAW_SAMPLES = 512

    obj_fun = get_problems(fun_name, num_vari, **tkwargs)
    bounds = obj_fun.bounds

    train_x_qparego, train_obj_qparego, train_obj_true_qparego = generate_initial_data(
        obj_fun, num_initial, NOISE_SE
    )
    train_x_qehvi = train_x_qparego.clone()
    train_obj_qehvi = train_obj_qparego.clone()
    train_obj_true_qehvi = train_obj_true_qparego.clone()
    train_x_qnehvi = train_x_qparego.clone()
    train_obj_qnehvi = train_obj_qparego.clone()
    train_obj_true_qnehvi = train_obj_true_qparego.clone()
    train_x_pehvi = train_x_qparego.clone()
    train_obj_pehvi = train_obj_qparego.clone()
    train_obj_true_pehvi = train_obj_true_qparego.clone()

    bd = DominatedPartitioning(ref_point=obj_fun.ref_point, Y=train_obj_true_qparego)
    volume = bd.compute_hypervolume().item()
    hvs_qparego = [volume]
    hvs_qehvi = [volume]
    hvs_qnehvi = [volume]
    hvs_qpehvi = [volume]

    evaluation = train_x_qparego.shape[0]
    iteration = 0
    print(f'Batch {iteration:>2}: Hypervolume (qNParEGO, qEHVI, qNEHVI, qpEHVI) = '
          f'({hvs_qparego[-1]:.4f}, {hvs_qehvi[-1]:.4f}, {hvs_qnehvi[-1]:.4f}, {hvs_qpehvi[-1]:.4f}), '
          f'evaluations: {evaluation}')

    while evaluation < max_evaluation:
        mll_qparego, model_qparego = initialize_model(
            train_x_qparego, train_obj_qparego, bounds, NOISE_SE
        )
        mll_qehvi, model_qehvi = initialize_model(
            train_x_qehvi, train_obj_qehvi, bounds, NOISE_SE
        )
        mll_qnehvi, model_qnehvi = initialize_model(
            train_x_qnehvi, train_obj_qnehvi, bounds, NOISE_SE
        )

        fit_gpytorch_mll(mll_qparego)
        fit_gpytorch_mll(mll_qehvi)
        fit_gpytorch_mll(mll_qnehvi)

        sampler_qparego = SobolQMCNormalSampler(sample_shape=torch.Size([MC_SAMPLES]))
        sampler_qehvi = SobolQMCNormalSampler(sample_shape=torch.Size([MC_SAMPLES]))
        sampler_qnehvi = SobolQMCNormalSampler(sample_shape=torch.Size([MC_SAMPLES]))

        new_x_qparego, new_obj_qparego, new_obj_true_qparego = (
            optimize_qnparego_and_get_observation(
                model_qparego, train_x_qparego, obj_fun, sampler_qparego,
                tkwargs, NOISE_SE, BATCH_SIZE, NUM_RESTARTS, RAW_SAMPLES
            )
        )
        new_x_qehvi, new_obj_qehvi, new_obj_true_qehvi = (
            optimize_qehvi_and_get_observation(
                model_qehvi, train_x_qehvi, obj_fun, sampler_qehvi,
                tkwargs, NOISE_SE, BATCH_SIZE, NUM_RESTARTS, RAW_SAMPLES
            )
        )
        new_x_qnehvi, new_obj_qnehvi, new_obj_true_qnehvi = (
            optimize_qnehvi_and_get_observation(
                model_qnehvi, train_x_qnehvi, obj_fun, sampler_qnehvi,
                tkwargs, NOISE_SE, BATCH_SIZE, NUM_RESTARTS, RAW_SAMPLES
            )
        )
        mll_pehvi, model_pehvi = initialize_model(
            train_x_pehvi, train_obj_pehvi, bounds, NOISE_SE
        )
        fit_gpytorch_mll(mll_pehvi)
        new_x_pehvi, new_obj_pehvi, new_obj_true_pehvi = (
            optimize_qpEHVI_and_get_observation(
                model_pehvi, train_x_pehvi, obj_fun,
                tkwargs, NOISE_SE, BATCH_SIZE, NUM_RESTARTS, RAW_SAMPLES
            )
        )

        train_x_qparego = torch.cat([train_x_qparego, new_x_qparego])
        train_obj_qparego = torch.cat([train_obj_qparego, new_obj_qparego])
        train_obj_true_qparego = torch.cat([train_obj_true_qparego, new_obj_true_qparego])

        train_x_qehvi = torch.cat([train_x_qehvi, new_x_qehvi])
        train_obj_qehvi = torch.cat([train_obj_qehvi, new_obj_qehvi])
        train_obj_true_qehvi = torch.cat([train_obj_true_qehvi, new_obj_true_qehvi])

        train_x_qnehvi = torch.cat([train_x_qnehvi, new_x_qnehvi])
        train_obj_qnehvi = torch.cat([train_obj_qnehvi, new_obj_qnehvi])
        train_obj_true_qnehvi = torch.cat([train_obj_true_qnehvi, new_obj_true_qnehvi])

        train_x_pehvi = torch.cat([train_x_pehvi, new_x_pehvi])
        train_obj_pehvi = torch.cat([train_obj_pehvi, new_obj_pehvi])
        train_obj_true_pehvi = torch.cat([train_obj_true_pehvi, new_obj_true_pehvi])

        for hvs_list, train_obj in zip(
            (hvs_qparego, hvs_qehvi, hvs_qnehvi, hvs_qpehvi),
            (train_obj_true_qparego, train_obj_true_qehvi, train_obj_true_qnehvi, train_obj_true_pehvi),
        ):
            bd = DominatedPartitioning(ref_point=obj_fun.ref_point, Y=train_obj)
            volume = bd.compute_hypervolume().item()
            hvs_list.append(volume)

        evaluation = train_x_qparego.shape[0]
        iteration += 1
        print(f'Batch {iteration:>2}: Hypervolume (qNParEGO, qEHVI, qNEHVI, qpEHVI) = '
              f'({hvs_qparego[-1]:.4f}, {hvs_qehvi[-1]:.4f}, {hvs_qnehvi[-1]:.4f}, {hvs_qpehvi[-1]:.4f}), '
              f'evaluations: {evaluation}')
