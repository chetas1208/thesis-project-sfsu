import dataclasses

from skillgraphlm.improve import baseline_tuning as BT


def test_config_id_is_unique_and_stable():
    ids = {c.cid for c in BT.stage1_configs()}
    assert len(ids) == len(BT.STAGE1_LRS)
    assert BT.Config().cid == "lr5e-05_bs16_ep30_wd0.01_wu0.1_cw1"


def test_stage2_varies_one_factor_each():
    base = BT.Config(lr=3e-5)
    for c, name in zip(BT.stage2_configs(base), BT.STAGE2_VARIANTS):
        diff = {k for k, v in dataclasses.asdict(c).items() if v != getattr(base, k)}
        assert diff == set(BT.STAGE2_VARIANTS[name]), name
        assert c.lr == base.lr


def test_stage3_combines_only_clear_winners():
    base = BT.Config(lr=3e-5)
    s2 = {c.cid: 0.58 for c in BT.stage2_configs(base)}
    s2[base.cid] = 0.58
    assert BT.stage3_config(base, s2) is None
    win = {n: dataclasses.replace(base, **ov).cid for n, ov in BT.STAGE2_VARIANTS.items()}
    s2[win["bs32"]], s2[win["wd0.1"]] = 0.590, 0.585
    s3 = BT.stage3_config(base, s2)
    assert s3 is not None and s3.batch_size == 32 and s3.weight_decay == 0.1 and s3.class_weight == base.class_weight
    s2[win["wd0.1"]] = 0.581  # below min_gain: only one winner left -> no stage 3
    assert BT.stage3_config(base, s2) is None


def test_pick_best_is_deterministic_on_ties():
    assert BT.pick_best({"b": 0.5, "a": 0.5, "c": 0.4}) == "a"
