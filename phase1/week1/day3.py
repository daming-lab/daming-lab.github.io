import numpy as np





import time

class Timer:
    def __enter__(self):
        self.start = time.perf_counter()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.end = time.perf_counter()
        self.interval = self.end - self.start
        print(f"Time interval: {self.interval}")




matrix = np.random.rand(10000,10000).astype(np.float32)

with Timer():
    matrix.sum(axis=0)

with Timer():
    matrix.sum(axis=1)  