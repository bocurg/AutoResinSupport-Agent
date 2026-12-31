"""Keep optional fixture checks inside the project root for workspace-only pytest runs."""
from pathlib import Path
from unittest.mock import patch

import pytest


def pytest_addoption(parser):
    parser.addoption("--local-writer-fixtures", action="store_true",
                     help="Exercise the writer with a generated pair instead of external files")


def local_pair(tmp):
    """Build a real before/after pair from the bundled template and an in-tree mesh."""
    from mini_support.formats.chitubox_writer import (
        NewSupportSpec, read_model_triangles, write_chitubox_from_triangles)
    project, = Path("outputs/test_thin_v071").glob("4_*071B.chitubox")
    tri, _ = read_model_triangles(project)
    plate = -17.607
    tri[:, :, 2] += plate + 4. - tri[:, :, 2].min()
    specs = []
    for x, name in ((-1., "before.chitubox"), (1., "add_one_support_0.chitubox")):
        specs.append(NewSupportSpec((x,0.,plate+4.), .09, .28, .45,
                                    knee_xyz=(x,0.,plate+2.3), base_z=plate))
        write_chitubox_from_triangles(tmp / name, tri, project.stem, specs)
    return tmp


@pytest.hookimpl(wrapper=True)
def pytest_make_collect_report(collector):
    if isinstance(collector, pytest.Module) and collector.path.name == "test_chitubox_writer.py":
        root = Path.cwd()
        folder = root / "reports" / "optional-fixtures"
        if collector.config.getoption("--local-writer-fixtures"):
            folder = local_pair(collector.config._tmp_path_factory.mktemp("writer-pair"))
        join = Path.__truediv__
        def local_fixture(path, name):
            if path.is_absolute() and not path.is_relative_to(root) and name in (
                    "before.chitubox", "add_one_support_0.chitubox"):
                return join(folder, name)
            return join(path, name)
        with patch.object(Path, "__truediv__", local_fixture):
            return (yield)
    return (yield)
