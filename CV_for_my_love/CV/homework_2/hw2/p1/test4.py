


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
with open('train_image_feats.pkl', 'rb') as f:
    train_img_feats = pickle.load(f)
with open('test_image_feats.pkl', 'rb') as f:
    test_img_feats = pickle.load(f)
    
    
CAT = ['Kitchen', 'Store', 'Bedroom', 'LivingRoom', 'Office',
       'Industrial', 'Suburb', 'InsideCity', 'TallBuilding', 'Street',
       'Highway', 'OpenCountry', 'Coast', 'Mountain', 'Forest']

CAT2ID = {v: k for k, v in enumerate(CAT)}
ID2CAT = {v: k for k, v in CAT2ID.items()}

k=7
dist=cdist(test_img_feats,train_img_feats,metric='euclidean')#(1500,1500),test的圖片與training的圖片的相似程度,越小越像
test_predicts = []
for i in range(len(dist)):
    from_small_to_large_id=np.argsort(dist[i])
    knn=[]
    for time in range(k):
        Convert2Lable=train_labels[from_small_to_large_id[time]]
        CAT_TO_ID=CAT2ID[Convert2Lable]
        knn.append(CAT_TO_ID)
    bine=np.bincount(knn)
    #print(bine)
    predict=np.argmax(bine)
    #print(predict)
    predict=ID2CAT[predict]
    print(predict)
    test_predicts.append(predict)
print(test_predicts)
test_predicts=np.array(test_predicts)
print(test_predicts.shape)




