"""The application layer around the pure scene core (W46b): :class:`~.runtime_core.SceneRuntime`, the single writer
that runs the coordinator's effects on its lanes, persists each step and holds and reclaims media (``runtime*``), its
declared ports (``runtime_ports``), the one owner of GPU work (``runtime_gpu``), the launch (``runtime_startup``), and
the application modules beside it (``models_in_use``, ``storage``, ``scene_model``, ``tone_hold``).

``runtime`` is the public entry: the names other packages import (``SceneRuntime``, ``start_scene_runtime``, the
ports). It may import every package; it never imports torch (``tests/unit/test_scene_runtime.py
::test_domain_never_imports_torch``). The pure core it drives is :mod:`i_am_the_director_now.domain`.
"""
