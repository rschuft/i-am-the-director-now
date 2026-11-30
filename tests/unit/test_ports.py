"""The runtime's declared ports (post-S13 W46a, the architecture pass's F2 (a)).

Every collaborator the scene runtime uses is a ``typing.Protocol`` in ``application/runtime_ports.py`` listing every member
the runtime (and the server, through the runtime) calls; nothing probes a collaborator with ``getattr``. These tests
fail when a port's member is missing from its real implementation, from a test fake, or from the runtime the server
calls, and when a probe comes back.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import textwrap
import typing
from pathlib import Path

import pytest

from i_am_the_director_now.application import runtime_gpu, runtime_ports as ports
from i_am_the_director_now.application.runtime_core import SceneRuntime

REPO = Path(__file__).resolve().parents[2]
PACKAGE = REPO / "src" / "i_am_the_director_now"


def members(proto: type) -> set[str]:
    get = getattr(typing, "get_protocol_members", None)  # Python 3.13+
    return set(get(proto)) if get is not None else set(proto.__protocol_attrs__)  # type: ignore[attr-defined]


def defines(cls: type, name: str) -> bool:
    """Whether ``cls`` defines ``name``: a class attribute, method or property, an annotation, or an attribute its
    methods assign (``self.name = ...``) - read from the source, so no instance is built."""
    if hasattr(cls, name):
        return True
    for klass in cls.__mro__:
        if klass is object:
            continue
        if name in getattr(klass, "__annotations__", {}):
            return True
        if name in _assigned(klass):
            return True
    return False


def _assigned(cls: type) -> set[str]:
    """The attributes the methods of ``cls`` assign on ``self`` (plain, annotated or tuple targets)."""
    try:
        trees = [ast.parse(textwrap.dedent(inspect.getsource(cls)))]
    except (OSError, TypeError, SyntaxError):
        # A class of a module loaded by file path and kept out of sys.modules (the browser rigs load each other so):
        # its methods' own source, which their code objects still locate.
        trees = []
        for value in vars(cls).values():
            if inspect.isfunction(value):
                try:
                    trees.append(ast.parse(textwrap.dedent(inspect.getsource(value))))
                except (OSError, TypeError, SyntaxError):
                    continue
    names = set()
    for node in (n for tree in trees for n in ast.walk(tree)):
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        else:
            continue
        for target in targets:
            for t in target.elts if isinstance(target, ast.Tuple) else [target]:
                if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self":
                    names.add(t.attr)
    return names


def missing(cls: type, proto: type) -> list[str]:
    return sorted(name for name in members(proto) if not defines(cls, name))


def _real(path: str) -> type:
    module, name = path.rsplit(".", 1)
    return getattr(importlib.import_module(f"i_am_the_director_now.{module}"), name)


REAL = [  # each port and its real implementation
    (ports.DirectorPort, "application.runtime_ports.ServiceDirector"),
    (ports.RendererPort, "inference.client.GpuWorkerClient"),
    (ports.MediaPort, "application.runtime_ports.FFmpegMedia"),
    (ports.StillsPort, "imagegen.still.KleinStills"),
    (ports.CastPort, "cast.library.CastLibrary"),
    (ports.TrainingPort, "training.jobs.TrainingRunner"),
    (ports.StartImagesPort, "imagegen.start_jobs.StartImageRunner"),
    (ports.DownloadsPort, "models.downloads.ModelDownloads"),
    (ports.HubAccountPort, "models.hub_account.HubAccount"),
    (ports.ModelsContextPort, "application.models_in_use.ModelsContext"),
    (ports.PromptsPort, "steering.prompts.PromptCatalog"),
    (runtime_gpu.GpuHost, "application.runtime_core.SceneRuntime"),  # what the GPU owner reads of the runtime
]


@pytest.mark.parametrize(("proto", "real"), REAL, ids=[p.__name__ for p, _ in REAL])
def test_every_member_of_a_port_is_defined_by_its_real_implementation(proto: type, real: str) -> None:
    assert missing(_real(real), proto) == []


def test_the_training_host_is_the_runtime() -> None:
    from i_am_the_director_now.training.jobs import TrainingHost

    assert missing(SceneRuntime, TrainingHost) == []


CANNOT = {ports.RendererCannot: ports.RendererPort, ports.DirectorCannot: ports.DirectorPort,
          ports.MediaCannot: ports.MediaPort, ports.StillsCannot: ports.StillsPort,
          ports.CastCannot: ports.CastPort}  # fmt: skip


def _fakes() -> list[tuple[str, type, type]]:
    """Every test fake built on a port's explicit-cannot base, in every test module that uses one."""
    found: list[tuple[str, type, type]] = []
    for path in sorted((REPO / "tests").rglob("test_*.py")):
        if "Cannot" not in path.read_text(encoding="utf-8") or path.name == Path(__file__).name:
            continue
        name = ".".join(path.relative_to(REPO).with_suffix("").parts)
        module = importlib.import_module(name)
        for cls in vars(module).values():
            if not (isinstance(cls, type) and cls.__module__ == module.__name__):
                continue
            for base, proto in CANNOT.items():
                if issubclass(cls, base):
                    found.append((f"{name}.{cls.__name__}", cls, proto))
    return found


def test_every_fake_defines_every_member_of_its_port() -> None:
    fakes = _fakes()
    assert len(fakes) >= 20, [f for f, _, _ in fakes]  # the rigs' fakes were found
    gaps = {name: missing(cls, proto) for name, cls, proto in fakes}
    assert {name: gap for name, gap in gaps.items() if gap} == {}


def test_a_capability_flag_follows_the_fake_s_override() -> None:
    class Plain(ports.DirectorCannot):
        pass

    class Splitting(ports.DirectorCannot):
        def split_direction(self, text):  # noqa: ANN001, ANN201
            return text

    assert (Plain.splits_directions, Splitting.splits_directions) == (False, True)
    assert Splitting.suggests_movement is False and ports.ServiceDirector.splits_directions is True
    with pytest.raises(ports.Unsupported):
        Plain().split_direction("x")
    assert ports.or_cannot(lambda: Plain().stop_waiting(), "cannot") == "cannot"


COLLABORATORS = {"renderer", "director", "stills", "media", "cast", "training", "start_images", "downloads",
                 "hub_account", "models_context", "prompts", "store", "start_director"}  # fmt: skip


def _probes(tree: ast.AST) -> list[int]:
    """Lines of getattr / hasattr calls on the runtime or on one of its collaborators."""
    lines = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("getattr", "hasattr")
                and node.args):  # fmt: skip
            continue
        target = node.args[0]
        on_self = isinstance(target, ast.Name) and target.id in ("self", "rt", "runtime")
        on_runtime_call = isinstance(target, ast.Call) and isinstance(target.func, ast.Name) and target.func.id == "runtime"
        on_collaborator = (isinstance(target, ast.Attribute) and target.attr in COLLABORATORS
                           and isinstance(target.value, ast.Name) and target.value.id in ("self", "rt", "runtime"))
        if on_self or on_runtime_call or on_collaborator:
            lines.append(node.lineno)
    return lines


def test_no_probe_decides_what_a_collaborator_or_the_runtime_can_do() -> None:
    files = [*sorted((PACKAGE / "application").glob("runtime*.py")), *sorted((PACKAGE / "server").glob("*.py"))]
    found = {f"{f.parent.name}/{f.name}": _probes(ast.parse(f.read_text(encoding="utf-8"))) for f in files}
    assert {k: v for k, v in found.items() if v} == {}


def _runtime_names(tree: ast.AST) -> set[str]:
    """The attributes the server reads on the runtime: ``rt.x``, ``runtime().x``, ``runtime.x`` (the lifespan)."""
    names = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute):
            continue
        value = node.value
        if (isinstance(value, ast.Name) and value.id in ("rt", "runtime")) or (
                isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id == "runtime"):  # fmt: skip
            names.add(node.attr)
    return names


def test_every_runtime_member_the_server_calls_exists() -> None:
    names = set()
    for f in sorted((PACKAGE / "server").glob("*.py")):
        names |= _runtime_names(ast.parse(f.read_text(encoding="utf-8")))
    assert len(names) > 60, sorted(names)
    assert [n for n in sorted(names) if not defines(SceneRuntime, n)] == []
