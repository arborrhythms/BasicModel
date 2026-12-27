"""Item 1.6, §16: the `.where` as a space of three dimensions.

The certificates G1 to G9 of §16.5 of
doc/plans/2026-11-18-item1-6-felt-math-world.md, each printing what it
measured. A place is (x, y, z); its wires are four for each axis; the grid
is one fixed parameter of one row of twelve wires for each address.
"""
import glob
import json
import math
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("BASICMODEL_DEVICE", "cpu")

import pytest
import torch

_PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DATA = os.path.join(_PROJECT, "data")
_BEFORE = os.path.join(_PROJECT, "test", "fixtures", "item16_widths_before.json")

# The greatest registry a test declares (test_coordinate_registry).
GREATEST = 512_808_192
_WIDTHS = ("nDim", "nInputDim", "nOutputDim")
_COUNTS = ("nVectors", "nInput", "nOutput")
# Sections whose declared width is an event, and so embraces the band. A
# concept is the concatenation of a percept's .what, .where and .when
# (sigma-pi §19.133), so the conceptual width embraces it too; the output
# takes a concept in and gives no band out.
_EMBRACING = ("InputSpace", "PartSpace", "ModalSpace", "ConceptualSpace", "WholeSpace")
_BANDED = ("InputSpace", "PartSpace", "ModalSpace", "WholeSpace")
# The packed byte buffer of the three BasicModel configurations, 512 wide, is
# no event: the form layout replaces the input's width, and the part space's
# input reshape divides it (144 * 8192 = 2304 * 512).
_BUFFER = {("InputSpace", "nDim", 512), ("PartSpace", "nInputDim", 512)}
# XOR_exact.xml keeps its two-place field compact (eaeb6facd7): sixteen
# percepts where it declared 256. Each entry is the count it declares now.
_RECOUNTED = {("XOR_exact.xml", "PartSpace", "nVectors"): 16}


def _before():
    with open(_BEFORE, encoding="utf-8") as fh:
        return json.load(fh)


def _declared(path):
    import xml.etree.ElementTree as ET
    root = ET.parse(path).getroot()
    out = {}
    for section in root:
        values = {}
        for key in _WIDTHS + _COUNTS:
            node = section.find(key)
            if node is not None and node.text is not None:
                values[key] = int(node.text.strip())
        if values:
            out[section.tag] = values
    return out


def _model(name):
    import Language
    import Models
    from util import init_config
    path = os.path.join(_DATA, name)
    init_config(path=path, defaults_path=os.path.join(_DATA, "model.xml"))
    Language.TheGrammar._configured = False
    # The data is one object for the process: an image corpus loaded by an
    # earlier test leaves its own input length on it, and the text range of
    # the where wires is sized from that. Build from the declared default.
    vars(Models.TheData).pop('inputLength', None)
    model, _cfg = Models.BasicModel.from_config(path)
    return model


@pytest.fixture(scope="module")
def xor_model():
    return _model("MM_xor.xml")


def _spaces(model):
    spaces = [("InputSpace", model.inputSpace), ("PartSpace", model.perceptualSpace)]
    spaces += [("ConceptualSpace[%d]" % i, s) for i, s in enumerate(model.conceptualSpaces)]
    spaces += [("WholeSpace", model.wholeSpace), ("SymbolSpace", model.symbolSpace),
               ("OutputSpace", model.outputSpace)]
    return spaces


def _one_axis(capacity):
    """The wires an address had before this round: the one-axis ladder at
    the registry's capacity (what ``WhereRegistry.code`` was)."""
    from Spaces import WhereEncoding
    return WhereEncoding(nWhere=4, nWhen=4).set_capacity(capacity)


def test_g1_the_width():
    from architecture import AXIS_WIRES, WHERE_AXES, WHERE_WIRES, canonical_shape
    from BasicPercepts import WHERE_WIRES as percept_wires
    from util import TheXMLConfig
    axes = int(TheXMLConfig.get("architecture.whereAxes"))
    print(f"G1 whereAxes={axes} AXIS_WIRES={AXIS_WIRES} WHERE_WIRES={WHERE_WIRES}")
    assert WHERE_AXES == axes == 3 and WHERE_WIRES == 2 * 4 * axes == 24 == percept_wires
    assert canonical_shape("PartSpace") == (24, 4)
    # The key is in data/model.xml alone.
    for path in glob.glob(os.path.join(_DATA, "*.xml")):
        if os.path.basename(path) != "model.xml":
            with open(path, encoding="utf-8") as fh:
                assert "whereAxes" not in fh.read(), path
    before = _before()
    configs = sorted(os.path.basename(p) for p in glob.glob(os.path.join(_DATA, "*.xml")))
    # The education curriculum's configuration (671f3c4895) and the
    # personality configurations (ee3cee7bc9 and f9a403df6e) came after item 1.6; every other was
    # there before, and is compared with it.
    added = ("MM_education.xml", "Animus.xml", "Basho.xml", "Basis.xml", "Erasmus.xml",
             "Cloud.xml", "Heraclitus.xml", "Shankar.xml", "Paradox.xml", "Plato.xml",
             # The early configuration (b6ee83f84e) and the two development
             # sizes (4d5484a6a7).
             "MM_early.xml", "BasicModel_dev4096.xml", "BasicModel_dev8192.xml")
    assert set(added) <= set(configs)
    assert sorted(before["declared"]) == sorted(set(configs) - set(added))
    grown = 0
    for name in sorted(before["declared"]):
        now, then = _declared(os.path.join(_DATA, name)), before["declared"][name]
        assert sorted(now) == sorted(then), name
        for section, values in then.items():
            assert sorted(now[section]) == sorted(values), (name, section)
            for key, old in values.items():
                embraces = key in _WIDTHS and old > 0 and (section, key, old) not in _BUFFER and (
                    section in _EMBRACING or (section == "OutputSpace" and key == "nInputDim"))
                expected = _RECOUNTED.get((name, section, key), old + (20 if embraces else 0))
                assert now[section][key] == expected, (name, section, key)
                grown += embraces
            if section in _BANDED and values.get("nDim", 0) > 0 and (section, "nDim", values["nDim"]) not in _BUFFER:
                # The .what of a banded space: its event less the band.
                assert now[section]["nDim"] - sum(canonical_shape(section)) == values["nDim"] - 8
    assert all(before["declared"][name][section][key] != count
               for (name, section, key), count in _RECOUNTED.items())
    print(f"G1 {len(configs)} configurations; {grown} declared widths grew by 20, "
          f"every .what, vector count and place count as before but {sorted(_RECOUNTED)}")


@pytest.mark.parametrize("name", ["MM_xor.xml", "MM_image.xml"])
@pytest.mark.usefixtures('property_wholes')
def test_g1_built_widths_are_as_before(name):
    """The built model's spaces against the frozen copy's, from step 0."""
    built = _before()["built"][name]
    model = _model(name)
    rows = {space: (int(s.subspace.nWhat), int(s.subspace.nWhere), int(s.outputShape[0]))
            for space, s in _spaces(model)}
    for row in built["spaces"]:
        what, band, places = rows[row["space"]]
        if row["band"][0]:
            assert what == row["what"] and band == row["band"][0] + 20, row
        else:
            # A concept embraces the percept's band: it grows by 8.
            assert what == row["what"] + (20 if row["space"].startswith("Conceptual") else 0), row
        assert places == row["places"], row
        print(f"G1 {name} {row['space']}: .what {row['what']} -> {what}, places {places}")
    # The conceptual range has an address for each place of a row's tree
    # (item 1.4: twice the vine's entries, STMChunks.nodes); it is the last
    # range, so every other is where it was.
    stm = model.conceptualSpace.stm
    expected = {k: list(v) for k, v in built["ranges"].items()}
    conceptual = expected.pop("conceptual")
    conceptual[1] += stm.nodes - stm.capacity
    # One intensity modality: the scalar's one place is the scene's, at the
    # address it had, in a model that declares no box for a scene.
    expected["scene"] = expected.pop("scalar")
    # c7eea0514e leaves the former conceptual interval and the concept rows
    # unassigned (their addresses have no place) and keeps the symbols where
    # cb2fbcbf52 put them, after the concept rows; MTM and LTM hold no
    # addresses, but the encoding's periods still count them.
    owner = model._concept_owner()
    durable = model.symbolSpace.ltm_store
    start = conceptual[1] + owner.nVectors
    expected["symbols"] = [start, start + owner.nVectors]
    # Proprioception's rows follow the symbols.
    from Proprioception import SEATS
    # As many as the order-zero Sigma reads: the carried seats and, with Summit, its heads' drive.
    assert owner.proprioceptive_rows >= SEATS
    expected["proprioception"] = [start + owner.nVectors, start + owner.nVectors + owner.proprioceptive_rows]
    registry = model.where_registry
    assert {k: list(v) for k, v in registry.slices.items()} == expected
    gap = torch.arange(conceptual[0], start)
    assert bool((registry.place(gap) == -1).all())
    assert registry.encoding.capacity == registry.capacity + owner.mtm.capacity + (
        durable.capacity if durable is not None else 0)
    model.End()


def test_g2_each_address_has_the_code_of_its_place(xor_model):
    """The grid's row for an address is the code of the address's place, on
    the three axes; for text the first axis is the one-axis ladder at the
    byte's x (its address plus text's origin) and the other two the code of
    zero (Alec, 2026-12-03: "lets make text the positive x axis")."""
    from WhereRegistry import TEXT_ORIGIN
    registry = xor_model.where_registry
    addresses = torch.arange(registry.capacity)
    grid = registry.grid.detach().cpu()
    # An address in an interval c7eea0514e left unassigned has no place,
    # and its row is zero.
    place = registry.place(addresses)
    placed = (place >= 0).all(-1)
    torch.testing.assert_close(grid[placed], registry.encoding.encode_place(place[placed]).float().cpu(),
                               rtol=0, atol=0)
    assert bool((grid[~placed] == 0).all())
    lo, hi = registry.slices["text"]
    old = _one_axis(registry.capacity)
    zero = registry.encoding.encode(torch.tensor(0)).float().cpu()
    text = torch.arange(lo, hi)
    torch.testing.assert_close(grid[lo:hi, :4], old.encode(text - lo + TEXT_ORIGIN[0]).float().cpu(), rtol=0, atol=0)
    torch.testing.assert_close(grid[lo:hi, 4:], zero.repeat(1, 2).expand(len(text), -1), rtol=0, atol=0)
    assert isinstance(registry.grid, torch.nn.Parameter) and registry.grid.requires_grad
    assert not any(p is registry.grid for p in xor_model.parameters())
    print(f"G2 {registry.capacity} addresses of MM_xor: each row is its place's code; text on x from "
          f"{TEXT_ORIGIN[0]}")


def _round_trip(registry, addresses):
    place = registry.place(addresses)
    assert (registry.address(place) == addresses).all()
    wires = registry.encoding.encode_place(place)
    assert (registry.encoding.decode_place(wires) == place).all()
    assert (registry.decode(wires) == addresses).all()
    return place


def test_g3_there_and_back(xor_model):
    from WhereRegistry import WhereRegistry
    registry = xor_model.where_registry
    # Every assigned address; the intervals c7eea0514e left unassigned
    # have no place to go to.
    addresses = torch.cat([torch.arange(lo, hi) for lo, hi in registry.slices.values()])
    _round_trip(registry, addresses)
    assert (registry.decode(registry.grid.detach()[addresses.to(registry.grid.device)])
            == addresses.to(registry.grid.device)).all()
    image = WhereRegistry((("text", 4096), ("numeric", (28, 28)), ("scalar", 1),
                           ("parts", 8), ("wholes", 64), ("conceptual", 8)))
    _round_trip(image, torch.arange(image.capacity))
    great = WhereRegistry((("text", 512_000_000), ("numeric", (28, 28)), ("parts", 808_192 - 784)))
    assert great.capacity == GREATEST
    ends = [v for lo, hi in great.slices.values() for v in (lo, hi - 1)]
    sample = torch.cat((torch.tensor(ends), torch.randint(0, GREATEST, (100_000,))))
    _round_trip(great, sample)
    print(f"G3 every address of MM_xor ({registry.capacity}) and of a registry with a 28 by 28 "
          f"box ({image.capacity}) round-trips; at {GREATEST} addresses the ends of every "
          "range and 100000 drawn addresses round-trip")


def test_g4_boxes():
    from WhereRegistry import WhereRegistry
    registry = WhereRegistry((("text", 100), ("numeric", (28, 28)), ("scalar", 1)))
    lo, hi = registry.slices["numeric"]
    origin = torch.tensor(registry.boxes["numeric"][0])
    for r, c in ((0, 0), (0, 27), (27, 0), (13, 5), (27, 27)):
        address = lo + 28 * r + c
        place = registry.place(torch.tensor(address))
        assert (place - origin).tolist() == [c, r, 0]
        assert int(registry.address(place)) == address
    assert hi - lo == 784
    with pytest.raises(ValueError):
        WhereRegistry((("a", (4, 4)), ("b", (2, 2), (3, 3, 0))))
    WhereRegistry((("a", (4, 4)), ("b", (2, 2), (4, 0, 0))))
    print(f"G4 pixel (r, c) is at origin + (c, r, 0) = {tuple(origin.tolist())} + (c, r, 0), "
          "at its row-by-row address; two boxes sharing a place are refused")


def test_g4_the_numeric_input_is_a_box():
    """install_where_registry gives an image input its box and XOR's two
    places a line."""
    image = _model("MM_image.xml")
    assert image.where_registry.boxes["numeric"][1] == (28, 28, 1)
    image.End()
    xor = _model("MM_xor.xml")
    assert xor.where_registry.boxes["numeric"][1] == (2, 1, 1)
    xor.End()


def test_g5_the_match_on_two_axes():
    from FieldReverse import where_match
    from WhereRegistry import WhereRegistry
    registry = WhereRegistry((("text", 100), ("numeric", (28, 28)), ("scalar", 1)))
    lo, hi = registry.slices["numeric"]
    grid = registry.grid.detach().cpu()[lo:hi]
    q = where_match(grid, grid, registry.axes, 1000.)
    assert (q.argmax(-1) == torch.arange(hi - lo)).all()
    distance = lambda a, b: sum((grid[a, s:e] - grid[b, s:e]).norm() for s, e in registry.axes)
    steps = []
    for r in range(1, 27):
        for c in range(1, 27):
            at = 28 * r + c
            sides = [distance(at, at + 1), distance(at, at - 1), distance(at, at + 28), distance(at, at - 28)]
            steps.append(torch.stack(sides))
            torch.testing.assert_close(torch.stack(sides), sides[0].expand(4), rtol=0, atol=1e-6)
    steps = torch.stack(steps)
    print(f"G5 every place of a 28 by 28 box matches itself best; a step in x and a step in y "
          f"are equally far: {float(steps.min()):.6f} to {float(steps.max()):.6f}")


def test_g6_the_body_text_subjectivity_and_intensities(xor_model):
    """The body is at the origin; text is the positive x axis, the model's
    own stores the positive z axis, and every intensity lies off both axes,
    so that none is felt where a letter or the model's own lies (Alec,
    2026-12-03)."""
    from WhereRegistry import TEXT_ORIGIN
    registry = xor_model.where_registry
    lo, hi = registry.slices["text"]
    place = registry.place(torch.arange(lo, hi))
    assert (place[:, 0] == torch.arange(lo, hi, device=place.device) - lo + TEXT_ORIGIN[0]).all()
    assert (place[:, 1:] == 0).all() and int(place[:, 0].min()) >= 1
    # c7eea0514e removed the conceptual range; the symbols are the model's own.
    for name in ("parts", "wholes", "symbols"):
        a, b = registry.slices[name]
        own = registry.place(torch.arange(a, b))
        assert (own[:, :2] == 0).all() and bool((own[:, 2] >= 1).all()), name
    for name in ("numeric", "scene"):
        a, b = registry.slices[name]
        felt = registry.place(torch.arange(a, b))
        assert bool((felt >= 1).all()), name
    print("G6 text on x from 1; parts, wholes and slots on z from 1; intensities at x, y, z of one or more")


def test_g7_the_gates_differ_in_declared_widths_alone():
    before = _before()["declared"]
    for name in ("MM_xor.xml",):
        now, then = _declared(os.path.join(_DATA, name)), before[name]
        changed = {(s, k) for s, v in then.items() for k in v if now[s][k] != v[k]}
        assert changed and all(k in _WIDTHS for _s, k in changed)
    with open(os.path.join(_PROJECT, "test", "test_orders_learned.py"), encoding="utf-8") as fh:
        assert "_cs(nS=128, order=3, dim=36)" in fh.read()
    print("G7 MM_xor.xml differs in declared widths alone; the item 2.5 gate's fixture "
          "(equality_fixture) is 36 wide: 8 of content and one percept band")


def test_g8_the_great_registry_is_made_without_its_grid():
    from WhereRegistry import WhereRegistry
    great = WhereRegistry((("text", GREATEST),))
    great.place(torch.tensor([0, GREATEST - 1]))
    assert great.capacity == GREATEST and "grid" not in great.__dict__
    print(f"G8 a registry of {GREATEST} addresses is made, and places read, with no grid built")


def _least(wires, pairs=True):
    neighbour = float((wires[1:] - wires[:-1]).norm(dim=-1).min())
    if not pairs:
        return neighbour, None
    least = math.inf
    for lo in range(0, len(wires), 1024):
        d = torch.cdist(wires[lo:lo + 1024], wires)
        d[torch.arange(len(d)), torch.arange(lo, lo + len(d))] = math.inf
        least = min(least, float(d.min()))
    return neighbour, least


def test_g9_four_wires_or_three(xor_model):
    """A measure: the least distance between the wires of two neighbouring
    places, and between any two places, on one axis. Four wires: the
    two-rung ladder. Three, in the forms that fit: three phases of the long
    rung alone, and three phases of the short rung alone."""
    from Spaces import _ladder_periods, unsigned_phase
    lines = []
    for capacity in (xor_model.where_registry.capacity, 1 << 16):
        enc = _one_axis(capacity)
        x = torch.arange(capacity)
        four = enc.encode(x).double()
        long, short = _ladder_periods(capacity)
        shift = x + enc.where_origin
        def phases(period):
            angle = (shift % period).double() * 2 * math.pi / period
            return unsigned_phase(torch.stack([torch.cos(angle + k * 2 * math.pi / 3) for k in range(3)], -1))
        for form, wires in (("four, two rungs", four), ("three, long rung", phases(long)),
                            ("three, short rung", phases(short))):
            n, p = _least(wires, pairs=capacity < 1 << 14)
            lines.append(f"capacity {capacity} {form}: neighbours {n:.3e}"
                         + ("" if p is None else f", any two {p:.3e}"))
    for line in lines:
        print("G9", line)


@pytest.mark.parametrize('corners', [1, 2])
def test_a_row_of_two_places_is_not_a_region(corners):
    """Places side by side keep a code each, whatever their number; the two
    corners of a region are encoded as a region."""
    from architecture import POINT_WIRES
    from Spaces import WhereEncoding
    encoding = WhereEncoding(nWhere=corners * POINT_WIRES, nWhen=4, axes=3, places=corners).set_capacity(1024)
    places = torch.tensor([[3., 1., 0.], [9., 4., 2.], [5., 0., 1.]])
    every = encoding.encode_place(places)
    assert every.shape == (3, corners * POINT_WIRES)
    for count in (1, 2):
        torch.testing.assert_close(encoding.encode_place(places[:count]), every[:count], rtol=0, atol=0)
    region = encoding.encode_region(places[:2])
    torch.testing.assert_close(region, every[:2, :POINT_WIRES].flatten(), rtol=0, atol=0)
