import math
import numpy as np 
import random as rd
import pandas as pd
import os
import ast

class MathNN:
    def __init__(self):
        pass

    def relu(self, x):
        return np.maximum(0, x)
    
    def weight_initialization(self):
        self.weights = np.random.uniform(-1, 1, size=3)
        row = pd.DataFrame([{"type": "weights", "weights": self.weights.tolist()}])
        write_header = not os.path.exists("WeightNData.csv") or os.path.getsize("WeightNData.csv") == 0
        row.to_csv("WeightNData.csv", mode="a", header=write_header, index=False)
        print(f"Weights initialized: {self.weights}")

    def load_weights(self):
        df = pd.read_csv("WeightNData.csv")
        self.weights = np.array(ast.literal_eval(df[df["type"] == "weights"].iloc[-1]["weights"]))
        print(f"Weights loaded: {self.weights}")

    def weight_update(self):
        pass

    def gradient(self, x):
        pass

    def forward(self, x):
        self.input = x
        return self.relu(np.dot(self.weights, x))

mnn = MathNN()

