"""The scene's pure core: domain types, the single-writer coordinator and the pure rules beside it (S06; W46b).

Everything here imports only the standard library, ``domain`` itself and ``steering.scene_context`` /
``steering.typed_words`` (``tests/unit/test_scene_runtime.py::test_domain_is_pure``). The runtime that runs the
coordinator's effects against the real services lives in :mod:`i_am_the_director_now.application`.
"""
