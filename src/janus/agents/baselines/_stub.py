"""Shared base for external open-source baselines.

These baselines are established, openly available methods with their own
maintained implementations. Rather than vendoring a copy into this artifact, we
reference the upstream open-source projects: install the package and plug the
upstream agent into ``janus/registry.py``. Constructing one of these classes
raises ``NotImplementedError`` with the exact install/source pointer, since the
upstream code is not bundled here.
"""

from __future__ import annotations

from typing import Any

from janus.core.runtime import DefaultAgent


class ExternalOpenSourceBaseline(DefaultAgent):
    #: Human-readable method name.
    method_name: str = "external baseline"
    #: Install hint for the upstream open-source package (e.g. "pip install ...").
    install: str = ""
    #: Upstream source repository / homepage.
    repo: str = ""
    #: Paper citation key for reference.
    reference: str = ""

    def __init__(self, *, model: Any, env: Any, config: Any | None = None, **kwargs: Any) -> None:
        install = self.install or "the upstream package"
        where = self.repo or f"its official implementation (see {self.reference or 'the paper'})"
        raise NotImplementedError(
            f"{self.method_name} is an external open-source baseline that can be used "
            f"directly from its upstream project ({install}; {where}). "
            f"This artifact references it rather than bundling a copy; wire the upstream "
            f"agent into janus/registry.py to run it under the shared scaffold."
        )
