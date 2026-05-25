from botorch.test_functions.multi_objective import BraninCurrin, DTLZ2


def get_problems(name: str, dim: int, **tkwargs):
    if name == 'BraninCurrin':
        if dim != 2:
            raise ValueError(f"BraninCurrin is a 2D problem, got dim={dim}")
        return BraninCurrin(negate=True).to(**tkwargs)
    elif name == 'DTLZ2':
        return DTLZ2(dim=dim, negate=True).to(**tkwargs)
    else:
        raise ValueError(f"Unknown problem: {name}")

