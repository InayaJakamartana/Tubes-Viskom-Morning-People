import numpy as np

from app.numbering import assign_spot_order


def box(cx, cy, w=40, h=80, angle_deg=0.0):
    a = np.deg2rad(angle_deg)
    r = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    half = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]])
    return half @ r.T + [cx, cy]


def ids_by_index(polys):
    order = assign_spot_order(polys)
    ids = [0] * len(polys)
    for new_id, i in enumerate(order, start=1):
        ids[i] = new_id
    return ids


def test_empty():
    assert assign_spot_order([]) == []


def test_rows_top_to_bottom_then_left_to_right():
    # two rows given in scrambled order
    polys = [box(300, 400), box(100, 100), box(200, 405), box(300, 95), box(200, 100), box(100, 398)]
    assert ids_by_index(polys) == [6, 1, 5, 3, 2, 4]


def test_jitter_within_half_median_height_stays_in_row():
    # median height 80 -> tolerance 40: y jitter of +-25 must not split the row
    polys = [box(100, 100), box(200, 125), box(300, 78), box(400, 110)]
    assert ids_by_index(polys) == [1, 2, 3, 4]


def test_rows_further_apart_than_tolerance_split():
    polys = [box(100, 100), box(50, 200)]
    assert ids_by_index(polys) == [1, 2]


def test_rotated_boxes():
    polys = [box(100 + 60 * i, 300, angle_deg=-30) for i in range(5)][::-1]
    assert ids_by_index(polys) == [5, 4, 3, 2, 1]


def test_ids_are_a_permutation():
    rng = np.random.default_rng(0)
    polys = [box(*rng.uniform(0, 1000, 2)) for _ in range(50)]
    assert sorted(assign_spot_order(polys)) == list(range(50))
