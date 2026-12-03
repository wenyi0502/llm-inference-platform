import time

from collections import deque
from threading import Lock


class RateLimiter:
    def __init__(self, limit, window_seconds):
        self.limit = limit
        self.window_seconds = window_seconds
        self.requests = deque()
        self.lock = Lock()

    def allow(self):
        with self.lock:
            now = time.monotonic()

            while self.requests and (
                now - self.requests[0]
                >= self.window_seconds
            ):
                self.requests.popleft()

            if len(self.requests) >= self.limit:
                return False

            self.requests.append(now)
            return True


login_limiter = RateLimiter(10, 60)
ai_minute_limiter = RateLimiter(5, 60)
ai_daily_limiter = RateLimiter(50, 86400)
