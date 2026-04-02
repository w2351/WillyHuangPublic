# -*- coding: utf-8 -*-
"""
Created on Wed Apr  5 18:18:37 2023

@author: wliey
"""

import os
import json

import torch
import torchvision.transforms as transforms
from torch.utils.data.dataset import Dataset
from torch.utils.data import DataLoader
from PIL import Image

def get_dataloader(dataset_dir, batch_size=1, split='train'):
    ###############################
    # TODO:                       #
    # Define your own transforms. #
    ###############################
    if split == 'train':
        transform = transforms.Compose([
            transforms.Resize((32,32)),
            ##### TODO: Data Augmentation Begin #####
            transforms.RandomCrop(32, padding=4,padding_mode='reflect'),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            
            ##### TODO: Data Augmentation End #####
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else: # 'val' or 'test'
        transform = transforms.Compose([
            transforms.Resize((32,32)),
            # we usually don't apply data augmentation on test or val data
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    dataset = CIFAR10Dataset(dataset_dir, split=split, transform=transform)
  
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=(split=='train'), num_workers=0, pin_memory=True, drop_last=(split=='train'))
    # for batch in dataloader:
    #     print(batch)
    
    return dataloader

class CIFAR10Dataset(Dataset):
    def __init__(self, dataset_dir, split='test', transform=None):
        super(CIFAR10Dataset).__init__()
        self.dataset_dir = dataset_dir
        self.split = split
        self.transform = transform

        with open(os.path.join(self.dataset_dir, 'annotations.json'), 'r') as f:
            json_data = json.load(f)
        
        self.image_names = json_data['filenames']
        if self.split != 'test':
            self.labels = json_data['labels']

        print(f'Number of {self.split} images is {len(self.image_names)}')
        # print(self.image_names)
    def __len__(self):
        
        return len(self.image_names)
    
    def __getitem__(self, index):

        ########################################################
        # TODO:                                                #
        # Define the CIFAR10Dataset class:                     #
        #   1. use Image.open() to load image according to the # 
        #      self.image_names                                #
        #   2. apply transform on image                        #
        #   3. if not test set, return image and label with    #
        #      type "long tensor"                              #
        #   4. else return image only                          #
        #                                                      #
        # NOTE:                                                #
        # You will not have labels if it's test set            #
        ########################################################
        if self.split!='test':
            img_path = os.path.join(self.dataset_dir,self.image_names[index])
            img = Image.open(img_path)
            label = self.labels[index]
            label = torch.tensor(label, dtype=torch.long)
            if self.transform:
                img = self.transform(img)
            
            # pass
            
            return {
                'images': img, 
                'labels': label
                    }   
        else:
            img_path = os.path.join(self.dataset_dir,self.image_names[index])
            img = Image.open(img_path)
            if self.transform:
                img = self.transform(img)
            return {
                'images': img
                    }   

# test=get_dataloader('../hw2_data/p2_data/train', batch_size=5, split='train')
# train_loader = get_dataloader('../hw2_data/p2_data/train', batch_size=5, split='train')

# i=0

# for batch, data in enumerate(train_loader):
    
#     print("")
#     if i <5:
#         print(data['labels'])
#         i=i+1
#     else:
#         break
