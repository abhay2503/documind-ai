"""
Stage timings for one job, printed as ONE log line (JSON) so CloudWatch Logs Insights can read it.

    timings = Timings()
    with timings.stage("s3_download"):
        ...
    timings.set(map_calls=4)
    timings.report(job_id)

Only numbers are logged, never document text. Peak memory is this process's high-water mark (RSS);
the authoritative Lambda figure is "Max Memory Used" in the REPORT line.
"""

import json
import os
import resource
import time
import uuid
from contextlib import contextmanager

# Cold-start measurement: one id per Python process (= one Lambda execution environment).
# A warm invocation reuses the same id; a fresh container gets a new one.
ENV_ID = f"{os.getpid()}-{uuid.uuid4().hex[:8]}"


def startup_step(name, seconds):
    """One searchable line per startup step, for CloudWatch. Each step is measured on its own (no totals inside)."""
    print(f"[STARTUP_TIMING] {name}={seconds:.2f}s env={ENV_ID}")


def peak_memory_mb():
    # ru_maxrss is in kilobytes on Linux
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)


class Timings:
    def __init__(self):
        self.seconds = {}      # stage name -> total seconds (a stage that runs twice adds up)
        self.values = {}       # other numbers: map_calls, chunks, ...
        self._started = time.monotonic()

    @contextmanager
    def stage(self, name):
        started = time.monotonic()
        try:
            yield
        finally:
            self.add(name, time.monotonic() - started)

    def add(self, name, seconds):
        self.seconds[name] = self.seconds.get(name, 0.0) + seconds

    def set(self, **values):
        self.values.update(values)

    def as_dict(self):
        data = {"stages": {k: round(v, 2) for k, v in self.seconds.items()}, **self.values}
        data["total"] = round(time.monotonic() - self._started, 2)
        data["peak_rss_mb"] = peak_memory_mb()
        return data

    def report(self, job_id=None):
        print("TIMINGS " + json.dumps({"job": job_id, **self.as_dict()}, sort_keys=True))
