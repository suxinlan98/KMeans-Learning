# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

np.random.seed(42)
group1 = np.random.randn(30,2) + [2,2]
# print(group1)
group2 = np.random.randn(30,2) + [8,8]
group3 = np.random.randn(30,2) + [2,8]
X = np.vstack([group1,group2,group3])
df = pd.DataFrame(X,columns=['x','y'])
df.to_csv('test_data.csv',index=False)
# print(df.head())
# import matplotlib.pyplot as plt
# plt.scatter(df['x'],df['y'])
# plt.title("original")
# plt.show()

class SimpleKMeans:
    def __init__(self,n_cluster=3,max_iter=100):
        self.k = n_cluster
        self.max_iter = max_iter
        self.centers = None
        self.labels = None
    

    def _init_centers(self,X):
        n_samples = X.shape[0] #X为二维数组，[0]->样本数量,[1]->特征数量(x,y)2
        random_idx = np.random.choice(n_samples,self.k,replace=False)
        self.centers = X[random_idx]
        print("original points:")
        print(self.centers)

    def _compute_distances(self,X):
        distances = np.zeros((X.shape[0],self.k)) #行:样本数,列:到某个中心的距离

        for i in range(self.k):
            diff = X - self.centers[i] #坐标差值
            distances[:,i] = np.sqrt(np.sum(diff**2,axis=1)) #到第i个中心的距离赋给所有行的第i列

        return distances
    
    def _assign_labels(self,distances):
        return np.argmin(distances,axis=1)
    
    def _update_centers(self,X,labels):
        new_centers = []

        for i in range(self.k):
            mask = (labels == i)
            if np.sum(mask) > 0:
                cluster_points = X[mask] 
                new_center = cluster_points.mean(axis=0)
            else:
                new_center = X[np.random.randint(X.shape[0])]

            new_centers.append(new_center)

        return np.array(new_centers)
    
    def fit(self,X):
        self._init_centers(X)

        for iter_num in range(self.max_iter):
            distances = self._compute_distances(X)
            labels = self._assign_labels(distances)
            new_centers = self._update_centers(X,labels)

            if np.allclose(self.centers,new_centers):
                break

            self.centers = new_centers

        self.labels = labels
        return self
    
    def predict(self,X):
        distances = self._compute_distances(X)
        return self._assign_labels(distances)
    
df = pd.read_csv('test_data.csv')
X = df[['x','y']].values

print("="*50)
kmeans = SimpleKMeans(n_cluster=3,max_iter=20)
kmeans.fit(X)

print("final centers:")
print(kmeans.centers)

print("every label:")
print(kmeans.labels[:10])

print(kmeans.labels.shape)


plt.figure(figsize=(8,6))
plt.scatter(X[:, 0], X[:, 1], c=kmeans.labels, cmap='viridis', alpha=0.7, s=50)
plt.scatter(kmeans.centers[:, 0], kmeans.centers[:, 1], marker='X', s=200, c='red', linewidths=2)

plt.show()

        
    
