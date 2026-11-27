"""One registration per Extra mechanism family, with lazy implementation imports."""

from dataclasses import dataclass
from importlib import import_module

from benchmark.tasks.extra.contact import CONTACT_KINDS


@dataclass(frozen=True)
class ExtraImplementation:
    progress: str
    runtime: str | None
    path: str
    expert: str
    native_history: bool
    contacts: str | None = None

    def load(self, role):
        module, name = getattr(self, role).rsplit(".", 1)
        return getattr(import_module(f"benchmark.tasks.extra.{module}"), name)


_MECHANISM = ExtraImplementation(
    "environment.ExtraProgress", None, "interaction._mechanism_interaction_path",
    "gsmini._execute_mechanism", False,
)
_CONTACT = ExtraImplementation(
    "contact.ContactProgress", "contact_runtime.ContactRuntime",
    "interaction.contact_interaction_path", "gsmini_contact.execute_contact", True,
)
_WIPING = ExtraImplementation(
    "wiping.WipingProgress", "wiping.WipingRuntime", "wiping.interaction_path",
    "wiping.execute_wiping", False, "wiping.configure_contacts",
)

IMPLEMENTATIONS = {
    **{kind: _MECHANISM for kind in ("drawer", "door", "valve", "button", "switch", "cap", "contour", "pivot")},
    "slice": ExtraImplementation(
        "environment.ExtraProgress", None, "interaction._mechanism_interaction_path",
        "gsmini.execute_cutting", False,
    ),
    **{kind: _CONTACT for kind in CONTACT_KINDS},
    **{kind: _WIPING for kind in ("wipe_bottle", "wipe_whiteboard")},
    "ram": ExtraImplementation(
        "assembly.RamProgress", "assembly.RamRuntime", "assembly.interaction_path",
        "assembly.execute_ram", True, "assembly.configure_contacts",
    ),
    "surface_inspection": ExtraImplementation(
        "inspection.InspectionProgress", "inspection.InspectionRuntime", "inspection.interaction_path",
        "inspection.execute_inspection", True, "inspection.configure_contacts",
    ),
    "press_slide": ExtraImplementation(
        "latch.LatchProgress", "latch.LatchRuntime", "latch.interaction_path",
        "latch.execute_latch", True, "latch.configure_contacts",
    ),
    "stand": ExtraImplementation(
        "placement.StandProgress", "placement.StandRuntime", "placement.interaction_path",
        "placement.execute_stand", True,
    ),
}
