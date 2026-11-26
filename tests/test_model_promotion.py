from models.model_promotion import should_promote


def test_better_model_is_promoted():
   assert should_promote(1200, 1500) is True


def test_worse_model_is_not_promoted():
   assert should_promote(1600, 1500) is False


def test_equal_performance_is_not_promoted():
   assert should_promote(1500, 1500) is False


def test_missing_champion_mae():
   assert should_promote(1200, None) is False

def test_insufficient_improvement():
    assert should_promote(1499, 1500) is False

def test_missing_candidate_mae():
    assert should_promote(None, 1500) is False


def test_nan_mae():
    assert should_promote(float("nan"), 1500) is False
    assert should_promote(1200, float("nan")) is False


def test_infinite_mae():
    assert should_promote(float("inf"), 1500) is False
    assert should_promote(1200, float("inf")) is False


def test_negative_mae():
    assert should_promote(-100, 1500) is False
    assert should_promote(1200, -1500) is False


def test_zero_champion_mae():
    assert should_promote(0, 0) is False


def test_exact_minimum_improvement():
    assert should_promote(1498.5, 1500) is True


from models.model_promotion import can_promote_model


def test_complete_promotion_allowed():
    assert can_promote_model(
        1200, 1500, 0.35, 0.25, True, False
    ) is True


def test_experimental_mode_blocks_promotion():
    assert can_promote_model(
        1200, 1500, 0.35, 0.25, True, True
    ) is False


def test_non_comparable_datasets():
    assert can_promote_model(
        1200, 1500, 0.35, 0.25, False, False
    ) is False


def test_worse_mae_blocks_promotion():
    assert can_promote_model(
        1600, 1500, 0.35, 0.25, True, False
    ) is False


def test_worse_r2_blocks_promotion():
    assert can_promote_model(
        1200, 1500, 0.15, 0.25, True, False
    ) is False


def test_equal_r2_blocks_promotion():
    assert can_promote_model(
        1200, 1500, 0.25, 0.25, True, False
    ) is False


def test_missing_r2_blocks_promotion():
    assert can_promote_model(
        1200, 1500, None, 0.25, True, False
    ) is False


def test_missing_champion_r2():
    assert can_promote_model(
        1200, 1500, 0.35, None, True, False
    ) is False


def test_invalid_r2_blocks_promotion():
    assert can_promote_model(
        1200, 1500, float("nan"), 0.25, True, False
    ) is False
