# -*- coding: utf-8 -*-
"""
Created on Thu Mar 30 16:31:16 2023

@author: wliey
"""

import numpy as np
from PIL import Image
from tqdm import tqdm
from cyvlfeat.sift.dsift import dsift
from cyvlfeat.kmeans import kmeans
from scipy.spatial.distance import cdist
import os
import argparse
import pickle
import numpy as np
import matplotlib.pyplot as plt
from glob import glob
from sklearn.metrics import confusion_matrix

CAT = ['Kitchen', 'Store', 'Bedroom', 'LivingRoom', 'Office',
       'Industrial', 'Suburb', 'InsideCity', 'TallBuilding', 'Street',
       'Highway', 'OpenCountry', 'Coast', 'Mountain', 'Forest']

NUM_PER_CAT=100
def get_img_paths_and_labels(data_path): 

    train_img_paths, test_img_paths = [], []
    train_labels, test_labels = [], []

    for cat in CAT:
        cat_train_img_paths = glob(os.path.join(data_path, 'train', cat, '*.jpg'))
        cat_test_img_paths = glob(os.path.join(data_path, 'test', cat, '*.jpg'))
        for i in range(NUM_PER_CAT):
            train_img_paths.append(cat_train_img_paths[i])
            test_img_paths.append(cat_test_img_paths[i])
            train_labels.append(cat)
            test_labels.append(cat)
            
    return train_img_paths, test_img_paths, train_labels, test_labels # (1500), (1500), (1500), (1500)

train_img_paths, test_img_paths, train_labels, test_labels = get_img_paths_and_labels('../hw2_data/p1_data/')

#teat=plt.imread(train_img_paths[1])

with open('vocab.pkl', 'rb') as f:
    vocab = pickle.load(f)

img_feats = []
for i in tqdm(range(len(train_img_paths))):
    image=Image.open(train_img_paths[i])#讀取圖片
    image=np.array(image)#轉成numpy形式
    grid, descriptors = dsift(image, step=[5,5], fast=True)
    distances = cdist(descriptors , vocab )#例如將一個(2484,128)的矩陣與(400,128)的矩陣找距離，也就是每個點分別與400個點算完去離後
                                           #將這400個距離值放入一個list，有2484個點，所以得出的結果為(2484,400)
    min_id=np.argmin(distances, axis=1)#沿著X軸(400)找出最小值得位置，也就是會返回list中最小值的id(第幾個，從零開始)
    hist, bin_edges = np.histogram(min_id, bins=len(vocab))#normalize the histogram by number of features, since each image may be different 
    sum_hist=sum(hist) 
    hist_normalize=[]
    for i in hist:
        buff=i/sum_hist
        hist_normalize.append(buff)
    img_feats.append(hist_normalize)
img_feats=np.array(img_feats)
print(img_feats)
    
    

