"""Monotonic wall times for successive stages of a single frame or tick."""
from time import monotonic


class StageTimings:
    def __init__(self):
        self.start = self.last = monotonic()
        self.stages = []

    def mark(self, stage):
        end = monotonic()
        self.stages.append((stage, (end - self.last) * 1000))
        self.last = end
        return end

    def fields(self):
        stages = " ".join(f"{name}_ms={ms:.3f}" for name, ms in self.stages)
        return f"start_s={self.start:.9f} work_ms={(self.last-self.start)*1000:.3f} {stages}"
