import os
import pandas as pd
import torch
import numpy as np
from models import EEGDualNetDA
from trainer import DomainAwareTrainer
from data_loader import create_loaders, create_target_finetune_loader

def main():
    ROOT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'THU', 'NumpyData')
    DEVICE = 'cuda:4'
    results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
    plots_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'plots')
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)
    
    NUM_SUBJECTS = 64 
    START_SUBJECT = 1 
    NUM_ROUNDS = 5    

    for time in range(NUM_ROUNDS):
        print(f"\n{'='*20} EXPERIMENT ROUND {time+1}/{NUM_ROUNDS} {'='*20}")
        
        for target_id in range(START_SUBJECT, NUM_SUBJECTS + START_SUBJECT):
            print(f"\n--- Training for Target Subject: {target_id} ---")

            model = EEGDualNetDA()
            trainer = DomainAwareTrainer(model, device=DEVICE)

            source_train_loader, target_test_loader = create_loaders(ROOT_PATH, target_id)
            unlabeled_target_loader, _ = create_loaders(ROOT_PATH, target_id, is_domain_adapt_target=True)
            finetune_target_loader = create_target_finetune_loader(ROOT_PATH, target_id, ratio=0.1)
            trainer.train(source_train_loader, target_test_loader, num_epochs=70, phase='pretrain', target_subject_id=target_id)

            # stage2
            trainer.train(source_train_loader, target_test_loader, num_epochs=60, phase='domain_adapt', 
                          target_subject_id=target_id, target_train_loader=unlabeled_target_loader)

            # stage3
            trainer.train(finetune_target_loader, target_test_loader, num_epochs=40, phase='finetune', 
                          target_subject_id=target_id)

            trainer.plot_training_history(target_subject_id=target_id, save_dir=plots_dir)
            trainer.save_subject_performance(target_id, round_num=time+1)
            
            del model
            del trainer
            torch.cuda.empty_cache()

if __name__ == "__main__":
    seed = 42
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    main()