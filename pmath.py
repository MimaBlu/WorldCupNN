import math
import numpy as np 
import random as rd
import pandas as pd
import os
import ast

class MathNN:
    def __init__(self, nodes=3):
        self.bias = np.full(nodes, 0.1)

    def sigmoid(self, x):
        sigmoid_func = 1 / (1 + np.exp(-x))
        return sigmoid_func
    
    def relu(self, x):
        return np.maximum(0, x)
    
    def layer_calculate(self, matrix, nodes):
        weights = self.load_weights(nodes, 1)
        matrix_of_rows = [ast.literal_eval(row_str) for row_str in weights['weights']]
        w = np.array(matrix_of_rows)    
        print(f"weight is {w}")
        layer1 = self.relu(np.dot(w, matrix) + self.bias)
        print(f"layer1 is {layer1} and its length is {len(layer1)}")
        weights_O = mnn.load_weights((len(layer1) / nodes), 0)
        print(f"weights_O is {weights_O}")
        output = self.sigmoid(np.dot(weights_O, layer1))
        return output 

    def weight_initialization(self, nodes, x):
        if x == 0:
            df = pd.read_csv("WeightNData.csv")
            df = df.drop("weights", axis=1)
            df = df.drop('type', axis=1)
            for i in range(nodes):
                new_weights = np.random.uniform(-1, 1, size=nodes)
                row = pd.DataFrame([{"node": i, "weights": new_weights.tolist()}])
                write_header = not os.path.exists("WeightNData.csv") or os.path.getsize("WeightNData.csv") == 0
                row.to_csv("WeightNData.csv", mode="a", header=write_header, index=False)
                print(f"Weights initialized for node {i}: {new_weights}")
            return new_weights, df
        if x == 1:
            Odf = pd.read_csv("WeightOutput.csv")
            Odf = Odf.drop("weightsO", axis=1)
            Odf = Odf.drop('Otype', axis=1)
            print(f"Output layer remains removed: {Odf}")
            new_weights = np.random.uniform(-1, 1, size=nodes)
            row = pd.DataFrame([{"Otype": x, "weightsO": new_weights.tolist()}])
            write_header = not os.path.exists("WeightOutput.csv") or os.path.getsize("WeightOutput.csv") == 0
            row.to_csv("WeightOutput.csv", mode="a", header=write_header, index=False)
            print(f"Weights initialized for output layer: {new_weights}")
            return ast.literal_eval(Odf['weightsO'].iloc[-1])
        else: 
            print("Unknown x value, weights not initialized.")
        
    def load_weights(self, nodes, x):
        if x == 1:
            weights = pd.read_csv("WeightNData.csv")
            print(f"Loaded weights DataFrame: {weights}")
            if len(weights) != nodes:
                print(f"Node count {nodes} does not match DataFrame length, renewing weights...")
                self.weight_initialization(nodes, 0)
            else:
                for i, row in weights.iterrows():
                    if pd.isna(row["type"]):
                        print(f"Row {i} has a missing 'type', renewing weight...")
                        new_df =self.weight_initialization(nodes, 0)
                        return new_df
                    else:
                        print(f"Node type '{row['type']}' found at row {i}, loading weight...")
                        pass

                return weights
        if x == 0:
            Odf = pd.read_csv("WeightOutput.csv")
            if Odf.empty:
                print("No weights found for output layer, initializing...")
                self.weight_initialization(nodes, 1)
            else:
                print(f"Weights for output layer loaded successfully.{Odf}")
                return ast.literal_eval(Odf['weightsO'].iloc[-1])
            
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