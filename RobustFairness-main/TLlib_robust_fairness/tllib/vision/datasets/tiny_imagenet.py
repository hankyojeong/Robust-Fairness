import os
import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision.datasets.utils import download_and_extract_archive, check_integrity
import numpy as np

class TinyImageNet(Dataset):
    """Tiny ImageNet dataset.
    
    Args:
        root (string): Root directory of dataset where directory
            ``tiny-imagenet-200`` exists or will be saved to if download is set to True.
        split (string, optional): The dataset split, supports 'train', 'val', or 'test'.
        transform (callable, optional): A function/transform that takes in a PIL image
            and returns a transformed version.
        download (bool, optional): If true, downloads the dataset from the internet and
            puts it in root directory. If dataset is already downloaded, it is not
            downloaded again.
    """
    url = 'http://cs231n.stanford.edu/tiny-imagenet-200.zip'
    filename = 'tiny-imagenet-200.zip'
    md5 = '90528d7ca1a48142e341f4ef8d21d0de'
    
    def __init__(self, root, split='train', transform=None, download=False):
        self.root = os.path.expanduser(root)
        self.transform = transform
        self.split = split
        
        if download:
            self.download()
            
        if not self._check_integrity():
            raise RuntimeError('Dataset not found or corrupted. You can use download=True to download it')
            
        self.data_dir = os.path.join(self.root, 'tiny-imagenet-200')
        self._load_data()
        
    def _load_data(self):
        """Load the Tiny ImageNet dataset."""
        if self.split == 'train':
            self.classes = sorted(os.listdir(os.path.join(self.data_dir, 'train')))
            self.class_to_idx = {cls: i for i, cls in enumerate(self.classes)}
            
            self.samples = []
            for class_name in self.classes:
                class_dir = os.path.join(self.data_dir, 'train', class_name, 'images')
                for img_name in os.listdir(class_dir):
                    if img_name.endswith('.JPEG'):
                        self.samples.append((
                            os.path.join(class_dir, img_name),
                            self.class_to_idx[class_name]
                        ))
        else:  # val or test
            self.classes = []
            with open(os.path.join(self.data_dir, 'wnids.txt'), 'r') as f:
                self.classes = [line.strip() for line in f.readlines()]
            self.class_to_idx = {cls: i for i, cls in enumerate(self.classes)}
            
            self.samples = []
            val_img_dir = os.path.join(self.data_dir, 'val', 'images')
            with open(os.path.join(self.data_dir, 'val', 'val_annotations.txt'), 'r') as f:
                for line in f:
                    parts = line.strip().split('\t')
                    img_name = parts[0]
                    class_name = parts[1]
                    self.samples.append((
                        os.path.join(val_img_dir, img_name),
                        self.class_to_idx[class_name]
                    ))
    
    def __getitem__(self, index):
        """
        Args:
            index (int): Index
            
        Returns:
            tuple: (image, target) where target is index of the target class.
        """
        img_path, target = self.samples[index]
        img = Image.open(img_path).convert('RGB')
        
        if self.transform is not None:
            img = self.transform(img)
            
        return img, target
    
    def __len__(self):
        return len(self.samples)
    
    def _check_integrity(self):
        """Check if the dataset is downloaded and extracted correctly."""
        root = self.root
        return os.path.isdir(os.path.join(root, 'tiny-imagenet-200'))
    
    def download(self):
        """Download and extract the Tiny ImageNet dataset."""
        if self._check_integrity():
            print('Files already downloaded and verified')
            return
            
        os.makedirs(self.root, exist_ok=True)
        download_and_extract_archive(
            self.url,
            self.root,
            filename=self.filename,
            md5=self.md5
        )
        print('Download complete!')
