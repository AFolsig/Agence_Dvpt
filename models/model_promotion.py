import math


def should_promote(mae, best_mae, min_improvement=0.001):
    """
    Autoriser la promotion uniquement si la MAE
    s'améliore d'au moins 0,1 % par défaut.
    """

    if mae is None or best_mae is None:
        return False

    if not math.isfinite(mae) or not math.isfinite(best_mae):
        return False

    if mae < 0 or best_mae <= 0:
        return False

    return mae <= best_mae * (1 - min_improvement)


def can_promote_model(
    mae,
    best_mae,
    r2,
    best_r2,
    comparable_datasets,
    experimental_mode
):
    if experimental_mode:
        return False

    if not comparable_datasets:
        return False

    if not should_promote(mae, best_mae):
        return False

    if r2 is None or best_r2 is None:
        return False

    if not math.isfinite(r2) or not math.isfinite(best_r2):
        return False

    return bool(r2 > best_r2)
