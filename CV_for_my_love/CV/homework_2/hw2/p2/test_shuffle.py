# -*- coding: utf-8 -*-
"""
Created on Sat Apr  8 17:01:39 2023

@author: wliey
"""
import argparse
from dataset import get_dataloader
from model import MyNet, ResNet18
import os
import torch
import config as cfg

parser = argparse.ArgumentParser()
parser.add_argument('--test_datadir', help='test dataset directory', type=str, default='../hw2_data/p2_data/val/')
parser.add_argument('--model_type', help='mynet or resnet18', type=str, default='mynet')
parser.add_argument('--output_path', help='output csv file path', type=str, default='./output/pred.csv')
args = parser.parse_args()


parser = argparse.ArgumentParser()
parser.add_argument('--dataset_dir', help='dataset directory', type=str, default='../hw2_data/p2_data/')
args = parser.parse_args()

dataset_dir = args.dataset_dir
train_loader = get_dataloader(os.path.join(dataset_dir, 'train'), batch_size=cfg.batch_size, split='train')
val_loader   = get_dataloader(os.path.join(dataset_dir, 'val'), batch_size=cfg.batch_size, split='val')
i=1

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

for batch, data in enumerate(train_loader):
    images, labels = data['images'].to(device), data['labels'].to(device) # (batch_size, 3, 32, 32), (batch_size)
    if i <=5:
        i=i+1
        print(labels)