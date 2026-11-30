"""Resource-block pool management and allocation validation."""

from collections.abc import Mapping
from numbers import Integral


class ResourceBlockManager:
    """Track integer RB allocations and enforce the configured pool limit."""

    def __init__(self, total_rbs: int = 25) -> None:
        if (
            not isinstance(total_rbs, Integral)
            or isinstance(total_rbs, bool)
            or total_rbs <= 0
        ):
            raise ValueError("total_rbs must be a positive integer.")
        self.total_rbs = int(total_rbs)
        self.allocated_rbs: dict[str, int] = {}

    @property
    def available_rbs(self) -> int:
        """Return the number of unallocated RBs in the current time step."""
        return self.total_rbs - sum(self.allocated_rbs.values())

    def allocate(self, allocations: Mapping[str, int]) -> dict[str, int]:
        """Replace current allocations after validating the entire proposal."""
        if not isinstance(allocations, Mapping):
            raise ValueError("allocations must be a mapping of UAV IDs to RB counts.")

        validated: dict[str, int] = {}
        for uav_id, rb_count in allocations.items():
            if not isinstance(uav_id, str) or not uav_id.strip():
                raise ValueError("Every allocation must have a non-empty UAV ID.")
            if (
                not isinstance(rb_count, Integral)
                or isinstance(rb_count, bool)
                or rb_count < 0
            ):
                raise ValueError("RB allocations must be non-negative integers.")
            validated[uav_id] = int(rb_count)

        allocated_total = sum(validated.values())
        if allocated_total > self.total_rbs:
            raise ValueError(
                f"Allocation requests {allocated_total} RBs, exceeding the "
                f"configured total of {self.total_rbs}."
            )

        self.allocated_rbs = validated
        return dict(self.allocated_rbs)

    def clear(self) -> None:
        """Return the full RB pool before the next allocation interval."""
        self.allocated_rbs = {}
