from app.viewcheck import check_view


def _run(confs, low=0.5, maker="", size=(1280, 720)):
    return check_view(maker, size, confs, [c < low for c in confs])


def test_cctv_sample_like_not_flagged():
    assert _run([0.9] * 40 + [0.4] * 2) == []


def test_real_cctv_with_many_low_conf_not_flagged():
    # about 20 of 34 low confidence, as on the team's low-mounted CCTV photo
    assert _run([0.8] * 14 + [0.35] * 20) == []


def test_drone_like_flagged():
    assert _run([0.27, 0.3, 0.25, 0.3, 0.28, 0.33]) == ["weak_detection"]


def test_few_stalls_flagged():
    assert _run([0.9, 0.9]) == ["weak_detection"]


def test_drone_maker_variants():
    assert "aerial_camera" in _run([0.9] * 10, maker="dji")
    assert "phone_camera" in _run([0.9] * 10, maker="samsung")
    assert _run([0.9] * 10, maker="canon") == []
