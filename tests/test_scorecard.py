"""The scorecard's normalisation: fraction of CLM's lift over chance, composite clipped to [0, 1]."""
import pytest

import scorecard as sc

CH = {"trex": {100: 60, 105: 50}, "banking77": 1.0, "bfcl": 30.0, "qa": 0.0}
CLM = {"trex": {"blocks": {100: 20, 105: 25}}, "banking77": 11.0, "bfcl": 80.0, "qa": 70.0}


def row(trex_blocks, banking77, bfcl, qa):
    return {"trex": trex_blocks and {"blocks": trex_blocks}, "banking77": banking77, "bfcl": bfcl, "qa": qa}


def test_clm_scores_one_everywhere():
    scores, comp = sc.normalise(CLM, CLM, CH)
    assert all(v == pytest.approx(1.0) for v in scores.values())
    assert comp == pytest.approx(1.0)


def test_chance_scores_zero():
    scores, comp = sc.normalise(row({100: 60, 105: 50}, 1.0, 30.0, 0.0), CLM, CH)
    assert all(v == pytest.approx(0.0) for v in scores.values())
    assert comp == pytest.approx(0.0)


def test_lift_is_linear_and_trex_counts_deaths_down():
    scores, _ = sc.normalise(row({100: 40, 105: 50}, 6.0, 55.0, 35.0), CLM, CH)
    # block 100 is halfway (40 between 60 and 20), block 105 at chance: mean 0.25
    assert scores["trex"] == pytest.approx(0.25)
    assert scores["banking77"] == pytest.approx(0.5)
    assert scores["bfcl"] == pytest.approx(0.5)
    assert scores["qa"] == pytest.approx(0.5)


def test_beating_clm_on_one_family_cannot_hide_chance_on_another():
    scores, comp = sc.normalise(row({100: 0, 105: 0}, 1.0, 30.0, 0.0), CLM, CH)
    assert scores["trex"] > 1  # raw score is kept
    assert comp == pytest.approx(0.25)  # but clipped to 1 in the composite


def test_trex_uses_only_blocks_with_a_chance_and_clm_run():
    scores, _ = sc.normalise(row({100: 40, 999: 0}, 1.0, 30.0, 0.0), CLM, CH)
    assert scores["trex"] == pytest.approx(0.5)


def test_missing_family_gives_no_composite():
    scores, comp = sc.normalise(row(None, 6.0, 55.0, 35.0), CLM, CH)
    assert scores["trex"] is None and comp is None


def test_tag_matches_game_sweep_naming():
    ck = str(sc.HERE / "../stage2g_hn_s0/epoch006.pt")
    assert sc.rel(ck) == "stage2g_hn_s0/epoch006.pt"
    assert sc.tag_of(ck) == "stage2g_hn_s0_epoch006"
    assert sc.tag_of("clm") == "clm"
