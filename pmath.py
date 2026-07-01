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
    
    def layer_calculate(self, x):
        w = self.load_weights()
        if w is None:
            print("new weights are being intialized")
            self.weight_initialization()
        return mnn.relu(np.dot(self.weights, x)), np.dot(self.weights, x)
        
    def weight_initialization(self):
        self.weights = np.random.uniform(-1, 1, size=3)
        row = pd.DataFrame([{"type": "weights", "weights": self.weights.tolist()}])
        write_header = not os.path.exists("WeightNData.csv") or os.path.getsize("WeightNData.csv") == 0
        row.to_csv("WeightNData.csv", mode="a", header=write_header, index=False)
        print(f"Weights initialized: {self.weights}")
        return self.weights

    def load_weights(self):
        if not os.path.exists("WeightNData.csv") or os.path.getsize("WeightNData.csv") == 0:
            return None
        df = pd.read_csv("WeightNData.csv")
        self.weights = np.array(ast.literal_eval(df[df["type"] == "weights"].iloc[-1]["weights"]))
        print(f"Weights loaded: {self.weights}")
        return self.weights
    
    def weight_update(self):
        print("Cool!")

    def forward(self, x):
        self.input = x
        return self.relu(np.dot(self.weights, x))
    
    def backpropagation(self, nn1_output, dw_gradient):
        pass

    def loss_function(self, x_predic, y_true): ## will use a MSE loss function   
        BCE = -(y_true * np.log(x_predic) + (1 - y_true) * np.log(1 - x_predic))
        return BCE
    
    def gradient(self, w, y_predic, y_true):
        dsdx = (y_predic * (1 - y_predic))
        dldx = ((y_predic - y_true) / (y_predic * (1 - y_predic)))
        gradient_weight = dsdx * dldx
        dw_gradient = (gradient_weight * w)
        return dw_gradient

mnn = MathNN()

 