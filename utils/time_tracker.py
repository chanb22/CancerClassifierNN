import time


class TimeTracker:
    def __init__(self):
        self._start_time = 0
        self._end_time = 0

    def start(self):
        self._start_time = time.perf_counter()

    def end(self):
        self._end_time = time.perf_counter()

    def get_duration(self):
        duration = self._end_time - self._start_time
        return duration

    def reset(self):
        self._start_time = 0
        self._end_time = 0
