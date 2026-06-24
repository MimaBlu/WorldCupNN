import math
import numpy as np 
import random as rd


class mnn:
    def __init__(self):
        self.weights = np.random.uniform(-1, 1, size=3) # random weight initialization

    def relu(self, x):
        return np.maximum(0, x)
    
    def weight_initialization(self):
        pass

    def weight_update(self):
        pass

    def gradient(self, x):
        pass

    def forward(self, x):
        self.input = x
        return self.relu(np.dot(self.weights, x))

pn = mnn()
print(f"{pn.forward(np.array([1, 2, 3]))} and weights are {pn.weights}")
