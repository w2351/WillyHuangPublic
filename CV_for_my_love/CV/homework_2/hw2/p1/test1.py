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

tiny_img_feats=[]
print(len(train_img_paths))

for i in tqdm(range(len(train_img_paths))):
    img=Image.open(train_img_paths[i])#讀取圖片
    
    # img = np.array(img)#將圖片轉為np環境
    # if i ==657:
    #     print(img)
    #     plt.plot(img)
    #     plt.show()
    img = img.resize((16, 16))
    
    img = (img - np.mean(img))/np.std(img)
    img=img.ravel()
    tiny_img_feats.append(img)
tiny_img_feats=np.array(tiny_img_feats)
print(tiny_img_feats.shape)


