import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split

import matplotlib.pyplot as plt

class Linear_Regression():
    def __init__(self,learning_rate,iterations):
        self.learning_rate=learning_rate
        self.iterations=iterations
    
    def fit(self, X, Y):
        self.m, self.n = X.shape

        self.W = np.zeroes(self.n)
        self.b = 0
        self.X =X
        self.Y = Y

        for i in range(self.iterations):
            self.update_weights()

        return self

    def update_weights(self):
        Y_pred=self.predict(self.X)

        dw = (-2/self.m)*((self.X.T).dot(self.Y-Y_pred))
        db = -2*np.sum(self.Y-Y_pred)/self.m

        self.W = self.W - learning_rate*dw
        self.b = self.b - learning_rate*db

        return self

    def predict(self,X):
        return X.dot(self.W)+self.b


def main():
    df=pd.read_csv("test_energy_data.csv")
    X=df.iloc[:,:6]
    Y=df.iloc[:,-1:]
    print(X.head())

if __name__ == "__main__":
    main()