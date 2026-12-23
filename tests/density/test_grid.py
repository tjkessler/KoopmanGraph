"""Axes, cells, fields, counting, and observation."""

from __future__ import annotations

import contextlib
import math

import numpy as np
import pytest
import torch

from koopman_graph.density import DensityAxis, DensityGrid


def _grid(**options: object) -> DensityGrid:
    return DensityGrid(
        [
            DensityAxis("x", 4, 0.0, 2.0),
            DensityAxis.angle("heading", 4),
            DensityAxis.categories("kind", ["new", "old", "gone"]),
        ],
        **options,
    )


def test_axis_centers_and_width() -> None:
    axis = DensityAxis("x", 4, -1.0, 1.0)
    assert axis.width == 0.5
    assert axis.centers.tolist() == [-0.75, -0.25, 0.25, 0.75]
    angle = DensityAxis.angle("heading", 4)
    assert angle.periodic
    expected = torch.arange(4, dtype=torch.float64) * math.pi / 2
    assert torch.allclose(angle.centers, expected, atol=1e-15)


def test_locate_walls_wrapping_and_missing_values() -> None:
    axis = DensityAxis("x", 4, 0.0, 2.0)
    values = torch.tensor([0.0, 0.49, 0.5, 2.0, math.nan])
    assert axis.locate(values).tolist() == [0, 0, 1, 3, -1]
    angle = DensityAxis.angle("heading", 4)
    turns = [0.0, math.pi / 2, -math.pi / 2, 2 * math.pi, 5 * math.pi / 2, 0.7]
    assert angle.locate(torch.tensor(turns)).tolist() == [0, 1, 3, 0, 1, 0]
    kinds = DensityAxis.categories("kind", ["a", "b"])
    assert kinds.locate(torch.tensor([1, 0])).tolist() == [1, 0]


@pytest.mark.parametrize(
    ("axis", "value"),
    [
        (DensityAxis("x", 4), 1.01),
        (DensityAxis("x", 4), -0.01),
        (DensityAxis("x", 4), math.inf),
        (DensityAxis.angle("a", 4), math.inf),
        (DensityAxis.categories("k", ["a", "b"]), 2),
        (DensityAxis.categories("k", ["a", "b"]), 0.5),
    ],
)
def test_locate_rejects_values_outside(axis: DensityAxis, value: float) -> None:
    with pytest.raises(ValueError, match="1 values are outside axis"):
        axis.locate(torch.tensor([value]))


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (("not a name", 3), "valid identifier"),
        (("x", 0), "at least one cell"),
        (("x", 2.0), "must be an int"),
        (("x", 3, 1.0, 1.0), "must end above its start"),
        (("x", 3, 0.0, math.inf), "must be finite"),
        (("x", 3, 0.0, 1.0, False, ("a", "b")), "one distinct label per cell"),
        (("x", 2, 0.0, 1.0, False, ("a", "a")), "one distinct label per cell"),
    ],
)
def test_axis_rejects_invalid_settings(arguments: tuple, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        DensityAxis(*arguments)


def test_fields_broadcast_in_any_axis_order() -> None:
    table = torch.arange(12.0).reshape(3, 4)
    grid = _grid(
        fields={
            "table": (("kind", "x"), table),
            "double": lambda s: 2 * s["table"],
            "one": 1.0,
        }
    )
    values = grid.evaluate("double")
    assert values.shape == grid.shape == (4, 4, 3)
    assert values[2, 1, 0] == 2 * table[0, 2]
    assert values[3, 0, 2] == 2 * table[2, 3]
    assert bool((grid.evaluate("one") == 1).all())
    assert set(grid.states) == {"x", "heading", "kind", "table", "double", "one"}
    assert len(grid.states) == 6


def test_where_selects_categories() -> None:
    states = _grid().states
    assert states.where(kind="old").reshape(-1).tolist() == [0, 1, 0]
    assert states.where(kind=["new", "gone"]).reshape(-1).tolist() == [1, 0, 1]
    with pytest.raises(ValueError, match="no label 'lost'"):
        states.where(kind="lost")
    with pytest.raises(ValueError, match="no axis 'type'"):
        states.where(type="old")
    with pytest.raises(ValueError, match="at least one axis"):
        states.where()


def test_unknown_names_say_what_exists() -> None:
    grid = _grid()
    with pytest.raises(KeyError, match="no axis or field 'height'; the grid has: x"):
        grid.states["height"]
    with pytest.raises(ValueError, match="no axis 'y'; it has: x, heading, kind"):
        grid.axis("y")


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"fields": {"x": 1.0}}, "already in use"),
        ({"fields": {"h": torch.ones(4)}}, "pair of axis names and a tensor"),
        ({"fields": {"h": ("x", torch.ones(3))}}, r"must have shape \(4,\)"),
        ({"fields": {"h": lambda s: torch.ones(5, 1, 1)}}, "does not fit the grid"),
        ({"fields": {"h": lambda s: s["x"] / 0}}, "finite in every free cell"),
        ({"blocked": 1.0}, "all cells are blocked"),
    ],
)
def test_grid_rejects_invalid_fields(options: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _grid(**options)


def test_fields_may_be_undefined_in_blocked_cells() -> None:
    grid = DensityGrid(
        [DensityAxis("x", 3)],
        fields={"depth": ("x", torch.tensor([1.0, math.nan, 2.0]))},
        blocked=("x", torch.tensor([False, True, False])),
    )
    assert grid.free.tolist() == [True, False, True]
    assert "1 of 3 cells blocked" in repr(grid)


def test_grid_rejects_missing_and_repeated_axes() -> None:
    with pytest.raises(ValueError, match="at least one axis"):
        DensityGrid([])
    with pytest.raises(ValueError, match="must be distinct"):
        DensityGrid([DensityAxis("x", 2), DensityAxis("x", 3)])


def test_count_matches_a_loop() -> None:
    generator = torch.Generator().manual_seed(0)
    grid = _grid()
    x = 2 * torch.rand(5, 40, generator=generator, dtype=torch.float64)
    kind = torch.randint(0, 3, (5, 40), generator=generator).double()
    kind[1, 3] = math.nan
    counts = grid.count({"kind": kind, "x": x})
    expected = torch.zeros(5, 3, 4, dtype=torch.float64)
    for time in range(5):
        for one in range(40):
            if not math.isnan(kind[time, one]):
                expected[time, int(kind[time, one]), int(x[time, one] / 0.5)] += 1
    assert torch.equal(counts, expected)
    assert counts[1].sum() == 39
    assert torch.equal(grid.count({"kind": kind[0], "x": x[0]}), expected[0])


def test_count_accepts_labels() -> None:
    grid = DensityGrid(
        [DensityAxis("x", 2), DensityAxis.categories("way", ["in", "out"])]
    )
    places = {"x": [0.1, 0.9, 0.8], "way": ["out", "in", "out"]}
    assert grid.count(places).tolist() == [[0, 1], [1, 1]]
    column = np.array(["out", "in", "out"], dtype=object)  # as in a pandas table
    assert grid.count(places | {"way": column}).tolist() == [[0, 1], [1, 1]]
    for wrong in ("up", "", " in"):
        with pytest.raises(ValueError, match=f"no label '{wrong}'"):
            grid.count({"x": [0.1, 0.1], "way": ["in", wrong]})


def test_missing_labels_count_as_overlooked() -> None:
    grid = DensityGrid(
        [DensityAxis("x", 2), DensityAxis.categories("way", ["in", "out"])]
    )
    labels = ["out", None, math.nan]
    columns = [labels, np.array(labels, dtype=object), [1, math.nan, math.nan]]
    with contextlib.suppress(ImportError):
        import pandas

        columns += [
            pandas.Series(labels, dtype=dtype)
            for dtype in ("object", "string", "category")
        ]
        columns.append(pandas.Series([1, None, pandas.NA], dtype="Int64"))
    x = [0.1, 0.9, 0.8]
    for column in columns:
        assert grid.count({"x": x, "way": column}).tolist() == [[0, 1], [0, 0]]
    assert grid.count({"x": x, "way": [None] * 3}).sum() == 0


def test_count_rejects_wrong_shapes() -> None:
    grid = _grid()
    with pytest.raises(ValueError, match="at least one axis"):
        grid.count({})
    with pytest.raises(ValueError, match="must share the shape"):
        grid.count({"x": torch.ones(3), "kind": torch.ones(4)})
    with pytest.raises(ValueError, match="must share the shape"):
        grid.count({"x": torch.ones(2, 2, 2)})


def test_observe_sums_hidden_axes_and_merged_cells() -> None:
    grid = _grid()
    density = torch.rand(
        2, *grid.shape, generator=torch.Generator().manual_seed(1), dtype=torch.float64
    )
    seen = grid.observe(density, ["kind", "x"], groups={"kind": [0, 0, 1]})
    assert seen.shape == (2, 2, 4)
    assert torch.allclose(seen[1, 0], density[1, :, :, :2].sum((1, 2)))
    assert torch.allclose(seen[0, 1], density[0, :, :, 2].sum(1))
    single = grid.observe(density[0], "x")
    assert torch.allclose(single, density[0].sum((1, 2)))


@pytest.mark.parametrize(
    ("axes", "groups", "message"),
    [
        (["x", "x"], None, "must be distinct"),
        (["x"], {"kind": [0, 0, 1]}, "not observed"),
        (["x"], {"x": [0, 1]}, "must be 4 integers"),
        (["x"], {"x": [0.0, 1.0, 2.0, 3.0]}, "must be 4 integers"),
        (["x"], {"x": [0, 0, 2, 2]}, "every number from 0 up"),
        (["y"], None, "no axis 'y'"),
    ],
)
def test_observe_rejects_invalid_groups(axes: list, groups: dict, message: str) -> None:
    grid = _grid()
    with pytest.raises(ValueError, match=message):
        grid.observe(torch.ones(grid.shape), axes, groups=groups)


def test_observe_rejects_a_density_of_another_shape() -> None:
    with pytest.raises(ValueError, match="must end in the grid shape"):
        _grid().observe(torch.ones(4, 4), ["x"])


def test_count_moves_individuals_out_of_walls_on_request() -> None:
    room = DensityGrid(
        [
            DensityAxis("x", 5, 0, 5),
            DensityAxis("y", 2, 0, 2),
            DensityAxis.angle("heading", 3),
            DensityAxis.categories("kind", ["a", "b"]),
        ],
        blocked=lambda s: ((s["x"] > 1) & (s["x"] < 4)) + s.where(kind="b"),
    )
    x = torch.tensor([0.5, 1.2, 2.5, 3.9, 4.5])
    y = torch.full((5,), 1.5)
    assert room.count({"x": x, "y": y})[:, 1].tolist() == [1, 1, 1, 1, 1]
    moved = room.count({"x": x, "y": y}, nearest=True)
    assert moved[:, 0].tolist() == [0] * 5
    assert moved[:, 1].tolist() in ([3, 0, 0, 0, 2], [2, 0, 0, 0, 3])
    # Nobody of kind "b" can be anywhere, so there is no cell to move to.
    kind = torch.ones(5)
    unmoved = room.count({"x": x, "y": y, "kind": kind}, nearest=True)
    assert unmoved[:, 1, 1].tolist() == [1, 1, 1, 1, 1]


def test_nearest_free_cell_across_the_end_of_a_periodic_axis() -> None:
    ring = DensityGrid(
        [DensityAxis("x", 6, 0, 6, periodic=True)],
        blocked=("x", torch.tensor([True, False, False, False, False, True])),
    )
    counts = ring.count({"x": torch.tensor([0.5, 5.5])}, nearest=True)
    assert counts.tolist() == [0, 1, 0, 0, 1, 0]
