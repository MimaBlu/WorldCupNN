import math
import numpy as np 
import random as rd
import pandas as pd
import os
import ast

class MathNN:
    def __init__(self, nodes=3):
        self.bias = np.full(nodes, 0.5)
        self.LR = 0.05

    def sigmoid(self, x):
        sigmoid_func = 1 / (1 + np.exp(-x))
        return sigmoid_func
    
    def relu(self, x):
        return np.maximum(0, x)
    
    def layer_calculate(self, matrix, input_nodes, hidden_nodes):
        weights = self.load_weights(hidden_nodes, input_nodes, 1)
        matrix_of_rows = [ast.literal_eval(row_str) for row_str in weights['weights']]
        w = np.array(matrix_of_rows)    
        print(f"weight is {w}")
        BefReluLayer1 = np.dot(w, matrix)
        layer1 = self.relu(BefReluLayer1 + self.bias)
        print(f"layer1 is {layer1} and its length is {len(layer1)}")
        weights_O = self.load_weights(len(layer1), len(layer1), 0)
        print(f"weights_O is {weights_O}")
        output = self.sigmoid(np.dot(weights_O, layer1))
        return output, layer1, np.array(weights_O), w, BefReluLayer1

    def weight_initialization(self, hidden_nodes, input_nodes, x):
        if x == 1:
            rows = pd.DataFrame([
                {"node": i, "weights": np.random.uniform(-1, 1, size=input_nodes).tolist()} for i in range(hidden_nodes)])
            rows.to_csv("WeightNData.csv", mode="w", header=True, index=False)
            return pd.read_csv("WeightNData.csv")
        
        if x == 0:
            new_weights = np.random.uniform(-1, 1, size=hidden_nodes)
            row = pd.DataFrame([{"Otype": x, "weightsO": new_weights.tolist()}])
            row.to_csv("WeightOutput.csv", mode="w", header=True, index=False)
            print(f"Weights initialized for output layer: {new_weights}")
            return new_weights
        
        else: 
            print("Unknown x value, weights not initialized.")
        
    def load_weights(self, hidden_nodes, input_nodes, x):
        if x == 1:
            try:
                weights = pd.read_csv("WeightNData.csv")
            except FileNotFoundError:
                weights = pd.DataFrame()
            print(f"Loaded weights DataFrame: {weights}")
            if len(weights) != hidden_nodes:
                print(f"Node count {hidden_nodes} does not match DataFrame length, renewing weights...")
                return self.weight_initialization(hidden_nodes, input_nodes, 1)
            if len(ast.literal_eval(weights['weights'].iloc[0])) != input_nodes:
                print(f"Input width changed, renewing weights...")
                return self.weight_initialization(hidden_nodes, input_nodes, 1)
            else:
                for i, row in weights.iterrows():
                    if pd.isna(row["node"]):
                        print(f"Row {i} has a missing 'node', renewing weight...")
                        new_df = self.weight_initialization(hidden_nodes, input_nodes, 1)
                        return new_df
                    else:
                        print(f"Node type '{row['node']}' found at row {i}, loading weight...")
                return weights
            
        if x == 0:
            try:
                Odf = pd.read_csv("WeightOutput.csv")
            except FileNotFoundError:
                Odf = pd.DataFrame()
            if Odf.empty:
                print("No weights found for output layer, initializing...")
                w = self.weight_initialization(hidden_nodes, input_nodes, 0)
                return w
            else:
                print(f"Weights for output layer loaded successfully.{Odf}")
                return ast.literal_eval(Odf['weightsO'].iloc[-1])

    def weight_update(self, wO, wH):
        pass

    def forward(self, x):
        self.input = x
        return self.relu(np.dot(self.weights, x))
    
    def backpropagation(self, wO, pred, hidden_nodes, y_true, layer1, BefReluLayer1, matrix):
        gH, gO = mnn.gradient(wO, pred, y_true, layer1, BefReluLayer1, matrix)
        wO = wO - (self.LR * gO)
        wH = wH - (self.LR * gH)
        try:
            mnn.weights_update(wO, wH)
            print("done!")
        


    def loss_function(self, x_predic, y_true): ## will use a MSE loss function 
        BCE = -(y_true * np.log(x_predic) + (1 - y_true) * np.log(1 - x_predic))
        return BCE
    
    def gradient(self, wO, y_predic, y_true, layer1, BefReluLayer1, matrix):
        Margin = y_predic - y_true
        gO = Margin * layer1
        blame = Margin * wO * (BefReluLayer1 > 0)
        gH = np.outer(blame, matrix)
        return gH, gO # blame might be bias grad

mnn = MathNN()