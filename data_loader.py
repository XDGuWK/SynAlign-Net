import os
import numpy as np
import torch
from torch.utils.data import DataLoader, ConcatDataset, TensorDataset, Subset

from models import EEGAugmentor

class SubjectAwareDataset(TensorDataset):
    def __init__(self, root_path, subject_list, is_train=True):
        self.data_list = []
        self.labels_list = []
        self.subjects_list = []

        for subj_name in subject_list:
            subj_path = os.path.join(root_path, subj_name)
            data_type = 'train' if is_train else 'test'
            
            X = np.load(os.path.join(subj_path, f"{data_type}.npy"))
            y = np.load(os.path.join(subj_path, f"{data_type}_label.npy"))
            
            # Per-subject normalization
            mean = X.mean(axis=(0, 2), keepdims=True)
            std = X.std(axis=(0, 2), keepdims=True)
            X = (X - mean) / (std + 1e-8)
            
            self.data_list.append(X.astype(np.float32))
            self.labels_list.append(y.astype(np.int64))
            
            subj_id = int(subj_name[1:])
            self.subjects_list.append(np.full(len(X), subj_id, dtype=np.int64))

        all_data = torch.from_numpy(np.concatenate(self.data_list, axis=0))
        all_labels = torch.from_numpy(np.concatenate(self.labels_list, axis=0))
        all_subjects = torch.from_numpy(np.concatenate(self.subjects_list, axis=0))
        
        super().__init__(all_data, all_labels, all_subjects)

def collate_with_aug(batch):
    data, labels, subjects = zip(*batch)
    data = torch.stack(data)
    labels = torch.stack(labels)
    subjects = torch.stack(subjects)
    
    augmentor = EEGAugmentor(p=0.7)
    return augmentor(data), labels, subjects

def create_loaders(root_path, target_subject, batch_size=64, is_domain_adapt_target=False):
    all_subjects_names = [f"S{i:02d}" for i in range(1, 65)]
    source_subs_names = [s for s in all_subjects_names if s != f"S{target_subject:02d}"]
    target_sub_name = f"S{target_subject:02d}"

    if is_domain_adapt_target:
        target_train_dataset = SubjectAwareDataset(root_path, [target_sub_name], is_train=True)
        target_loader = DataLoader(target_train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
        return target_loader, None 

    source_train_dataset = SubjectAwareDataset(root_path, source_subs_names, is_train=True)
    target_test_dataset = SubjectAwareDataset(root_path, [target_sub_name], is_train=False)

    train_loader = DataLoader(source_train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_with_aug, num_workers=0, pin_memory=True)
    test_loader = DataLoader(target_test_dataset, batch_size=batch_size*2, shuffle=False, num_workers=0, pin_memory=True)

    return train_loader, test_loader

def create_target_finetune_loader(root_path, target_id, ratio=0.1, batch_size=32):
    target_sub_name = f"S{target_id:02d}"
    full_target_train_dataset = SubjectAwareDataset(root_path, [target_sub_name], is_train=True)
    
    num_samples = int(len(full_target_train_dataset) * ratio)
    indices = torch.randperm(len(full_target_train_dataset))[:num_samples]
    subset_dataset = Subset(full_target_train_dataset, indices)
    
    # Use augmentation for finetuning as well
    finetune_loader = DataLoader(subset_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_with_aug, num_workers=0, pin_memory=True)
    return finetune_loader

from torch.utils.data import random_split

def create_within_subject_loaders(root_path, subject_id, test_split_ratio=0.2, batch_size=64):
    """
    Creates training and testing DataLoaders for a single subject.

    Args:
        root_path (str): Path to the NumpyData directory.
        subject_id (int): The ID of the subject to load data for.
        test_split_ratio (float): The proportion of the data to use for testing.
        batch_size (int): The batch size for the DataLoaders.

    Returns:
        (DataLoader, DataLoader): A tuple containing the training and testing dataloaders.
    """
    subj_name = f"S{subject_id:02d}"
    subj_path = os.path.join(root_path, subj_name)

    X_train_part = np.load(os.path.join(subj_path, "train.npy"))
    y_train_part = np.load(os.path.join(subj_path, "train_label.npy"))
    
    X_test_part = np.load(os.path.join(subj_path, "test.npy"))
    y_test_part = np.load(os.path.join(subj_path, "test_label.npy"))
    
    X_all = np.concatenate((X_train_part, X_test_part), axis=0).astype(np.float32)
    y_all = np.concatenate((y_train_part, y_test_part), axis=0).astype(np.int64)

    mean = X_all.mean(axis=(0, 2), keepdims=True)
    std = X_all.std(axis=(0, 2), keepdims=True)
    X_all = (X_all - mean) / (std + 1e-8)
    
    full_dataset = TensorDataset(
        torch.from_numpy(X_all), 
        torch.from_numpy(y_all),
        torch.full((len(X_all),), subject_id) 
    )
    
    test_size = int(len(full_dataset) * test_split_ratio)
    train_size = len(full_dataset) - test_size
    
    train_dataset, test_dataset = random_split(full_dataset, [train_size, test_size])
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        collate_fn=collate_with_aug, 
        num_workers=0, 
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset, 
        batch_size=batch_size * 2, 
        shuffle=False, 
        num_workers=0, 
        pin_memory=True
    )
    
    return train_loader, test_loader