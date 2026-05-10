import numpy as np
import random

class NSA_Module:
    def __init__(self, r_self=0.1, n_detectors=50):
        self.r_self = r_self
        self.n_detectors = n_detectors
        self.self_set = []        
        self.detectors = []       
        self.bounds = [(0, 1), (0, 1), (0, 1)] 

    def add_to_self(self, state):
        if len(self.self_set) == 0:
            self.self_set.append(state)
        else:
            dists = np.linalg.norm(np.array(self.self_set) - state, axis=1)
            if dists.min() > (self.r_self * 0.5): 
                self.self_set.append(state)

    def mature_detectors(self, max_attempts=1000):
        if len(self.self_set) == 0: return
        self.detectors = []
        attempts = 0
        self_array = np.array(self.self_set)
        
        while len(self.detectors) < self.n_detectors and attempts < max_attempts:
            c = np.array([random.uniform(lo, hi) for lo, hi in self.bounds])
            d_min = np.linalg.norm(self_array - c, axis=1).min()
            if d_min > self.r_self:
                r = d_min - self.r_self
                self.detectors.append((c, r))
            attempts += 1

    def get_anomaly_score(self, state):
        if not self.detectors: return 1.0 
        min_margin = float('inf')
        for c, r in self.detectors:
            d = np.linalg.norm(state - c)
            margin = d - r 
            if margin < min_margin:
                min_margin = margin
        return 1.0 / (1.0 + max(min_margin, 0))