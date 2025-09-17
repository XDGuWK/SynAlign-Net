import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, accuracy_score, confusion_matrix, f1_score, cohen_kappa_score
import pandas as pd
from datetime import datetime
from tqdm import tqdm
import os
import matplotlib.pyplot as plt
import numpy as np

from utils import Accumulator, accuracy
from models import EEGAugmentor

class DomainAwareTrainer:
    def __init__(self, net, device='cuda:0', total_epochs_for_alpha=100):
        self.net = net
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.net.to(self.device)
        self.total_epochs_for_alpha = total_epochs_for_alpha

        optimizer_params = [
            {'params': self.net.encoder.parameters(), 'lr': 1e-4},
            {'params': self.net.decoder.parameters(), 'lr': 1e-3},
            {'params': self.net.domain_clf.parameters(), 'lr': 1e-3},
            {'params': self.net.classifier.parameters(), 'lr': 1e-3},
            {'params': self.net.attention_pool.parameters(), 'lr': 1e-3},
            {'params': self.net.domain_attention_head.parameters(), 'lr': 1e-3} # 添加新模块的参数
        ]
        self.optimizer = torch.optim.AdamW(optimizer_params, weight_decay=1e-4)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=self.total_epochs_for_alpha)

        self.results = []
        self.history = self._reset_history()
        self.global_epoch_counter = 0
        self.phase_info = []
        self.early_stopping_patience = 50
        self.model_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'saved_models')
        os.makedirs(self.model_dir, exist_ok=True)

        self.best_auc_domain_adapt = 0.0
        self.best_ba_domain_adapt = 0.0
        self.best_f1_domain_adapt = 0.0
        self.best_auc_finetune = 0.0
        self.best_ba_finetune = 0.0
        self.best_f1_finetune = 0.0

    def _reset_history(self):
        return {
            'train_loss': [], 'train_acc': [], 'train_auc': [], 'train_tpr': [], 'train_fpr': [],
            'train_ba': [], 'train_f1': [], 'train_kappa': [], 'val_acc': [], 'val_auc': [],
            'val_tpr': [], 'val_fpr': [], 'val_ba': [], 'val_f1': [], 'val_kappa': [],
            'epochs': [], 'phase_markers': []
        }
        
    def train(self, train_loader, test_loader, num_epochs, phase='pretrain', target_subject_id=None, target_train_loader=None, lambda_mmd=0.1, lambda_att=0.05):
        current_subject_str = f"S{target_subject_id}" if target_subject_id is not None else "General"
        if not hasattr(self, '_current_training_subject') or self._current_training_subject != current_subject_str:
            if phase == 'pretrain':
                print(f"\n=== New training run for {current_subject_str}. Resetting history. ===")
                self._current_training_subject = current_subject_str
                self.history = self._reset_history()
                self.global_epoch_counter = 0
                self.phase_info = []
                self.best_auc_domain_adapt = 0.0
                self.best_ba_domain_adapt = 0.0
                self.best_f1_domain_adapt = 0.0
                self.best_auc_finetune = 0.0
                self.best_ba_finetune = 0.0
                self.best_f1_finetune = 0.0
        
        print(f"\n--- Starting Phase: {phase.upper()} for Subject {target_subject_id} ---")
        if phase == 'domain_adapt' and target_train_loader:
            target_train_iter = iter(target_train_loader)

        phase_start_epoch = self.global_epoch_counter + 1
        self.phase_info.append({'phase': phase, 'start': phase_start_epoch, 'epochs': num_epochs})
        if not self.history['phase_markers'] or self.history['phase_markers'][-1][1] != phase:
            self.history['phase_markers'].append((phase_start_epoch, phase))

        best_val_auc_phase = 0.0
        best_val_ba_phase = 0.0
        best_val_f1_phase = 0.0
        patience_counter_phase = 0

        for epoch_in_phase in tqdm(range(num_epochs), desc=f"Phase {phase}", unit="epoch"):
            current_global_epoch = self.global_epoch_counter + epoch_in_phase + 1
            self.net.train()
            metric = Accumulator(3)

            for X, y, _ in train_loader:
                X, y = X.to(self.device), y.to(self.device)
                self.optimizer.zero_grad()

                if phase == 'pretrain':
                    recon = self.net(x_source=X, mode='pretrain', epoch=current_global_epoch)
                    loss = F.mse_loss(recon, X)
                
                elif phase == 'domain_adapt':
                    try:
                        x_target, _, _ = next(target_train_iter)
                    except StopIteration:
                        target_train_iter = iter(target_train_loader)
                        x_target, _, _ = next(target_train_iter)
                    x_target = x_target.to(self.device)

                    min_bs = min(X.size(0), x_target.size(0))
                    if min_bs == 0: continue
                    X, y, x_target = X[:min_bs], y[:min_bs], x_target[:min_bs]

                    logits, domain_pred, mmd_loss, domain_att_src, domain_att_tgt = self.net(
                        x_source=X, mode='domain_adapt', epoch=current_global_epoch, x_target_unlabeled=x_target
                    )
                    
                    task_loss = F.cross_entropy(logits, y)
                    source_labels = torch.zeros(min_bs, 1, device=self.device)
                    target_labels = torch.ones(min_bs, 1, device=self.device)
                    domain_labels = torch.cat((source_labels, target_labels), dim=0)
                    adv_loss = F.binary_cross_entropy_with_logits(domain_pred, domain_labels)
                    domain_weights = (domain_att_src + domain_att_tgt) / 2.0
                    weighted_mmd_loss = mmd_loss * domain_weights.mean()
                    att_consistency_loss = F.l1_loss(domain_att_src, domain_att_tgt)
                    p = (epoch_in_phase + 1) / num_epochs
                    lambda_adv = 2. / (1. + np.exp(-10. * p)) - 1.
                    loss = task_loss + lambda_adv * (adv_loss + lambda_mmd * weighted_mmd_loss + lambda_att * att_consistency_loss)

                else: # finetune
                    logits = self.net(x_source=X, mode='finetune', epoch=current_global_epoch)
                    loss = F.cross_entropy(logits, y)
                
                loss.backward()
                self.optimizer.step()
                
                with torch.no_grad():
                    correct = accuracy(logits, y) if phase != 'pretrain' else 0
                    metric.add(loss.item() * X.shape[0], correct, X.shape[0])

            self.scheduler.step()
            train_loss = metric[0] / metric[2]
            self.history['train_loss'].append(train_loss)
            self.history['epochs'].append(current_global_epoch)
            
            if phase != 'pretrain':
                val_ba, val_auc, val_metrics = self.evaluate(test_loader, self.device, use_tta=True, current_global_epoch_for_model=current_global_epoch)
                print(f"Epoch {current_global_epoch} [{phase.upper()}] | Loss: {train_loss:.4f} | Val BA: {val_ba:.3f} | Val AUC: {val_auc:.3f}")

                for key, value in val_metrics.items(): self.history[f'val_{key}'].append(value)
                for key in ['acc', 'auc', 'tpr', 'fpr', 'ba', 'f1', 'kappa']: self.history[f'train_{key}'].append(0)

                if val_metrics['ba'] > best_val_ba_phase:
                    best_val_ba_phase = val_metrics['ba']
                if val_metrics['f1'] > best_val_f1_phase:
                    best_val_f1_phase = val_metrics['f1']
                    
                if val_auc > best_val_auc_phase:
                    best_val_auc_phase = val_auc
                    patience_counter_phase = 0
                    model_path = os.path.join(self.model_dir, f"S{target_subject_id}_{phase}_best.pth")
                    torch.save(self.net.state_dict(), model_path)
                    print(f"Saved best model for {phase} (AUC: {val_auc:.4f}) to {model_path}")
                else:
                    patience_counter_phase += 1
                
                if patience_counter_phase >= self.early_stopping_patience:
                    print(f"Early stopping triggered for phase {phase}.")
                    self.global_epoch_counter += (epoch_in_phase + 1)
                    break
            else:
                print(f"Epoch {current_global_epoch} [{phase.upper()}] | Recon Loss: {train_loss:.4f}")
                for key in self.history:
                    if key not in ['train_loss', 'epochs', 'phase_markers']: self.history[key].append(0)
            
            if epoch_in_phase == num_epochs - 1:
                self.global_epoch_counter += num_epochs
        
        print(f"--- Phase {phase.upper()} finished. Best Val AUC: {best_val_auc_phase:.4f} | Best Val BA: {best_val_ba_phase:.4f} | Best Val F1: {best_val_f1_phase:.4f} ---")
        if phase == 'domain_adapt':
            self.best_auc_domain_adapt = best_val_auc_phase
            self.best_ba_domain_adapt = best_val_ba_phase
            self.best_f1_domain_adapt = best_val_f1_phase
        elif phase == 'finetune':
            self.best_auc_finetune = best_val_auc_phase
            self.best_ba_finetune = best_val_ba_phase
            self.best_f1_finetune = best_val_f1_phase


    def evaluate(self, data_loader, device, use_tta=False, current_global_epoch_for_model=None, num_tta_samples=5):
        self.net.eval()
        all_labels, all_probs = [], []
        augmentor = EEGAugmentor(p=1.0) if use_tta else None
        with torch.no_grad():
            for X, y, _ in data_loader:
                X, y = X.to(device), y.to(device)
                if use_tta:
                    tta_probs = []
                    logits_orig = self.net(X, mode='test_time_augment', epoch=current_global_epoch_for_model)
                    tta_probs.append(F.softmax(logits_orig, dim=1))
                    for _ in range(num_tta_samples - 1):
                        logits_aug = self.net(augmentor(X.clone()), mode='test_time_augment', epoch=current_global_epoch_for_model)
                        tta_probs.append(F.softmax(logits_aug, dim=1))
                    probs = torch.stack(tta_probs).mean(dim=0)
                else:
                    logits = self.net(X, mode='test_time_augment', epoch=current_global_epoch_for_model)
                    probs = F.softmax(logits, dim=1)
                all_labels.append(y.cpu())
                all_probs.append(probs.cpu())
        
        if not all_labels: return 0.0, 0.0, {k: 0 for k in ['acc', 'auc', 'f1', 'kappa', 'tpr', 'fpr', 'ba']}
        
        labels_np, probs_np = torch.cat(all_labels).numpy(), torch.cat(all_probs).numpy()
        preds_np = np.argmax(probs_np, axis=1)
        
        metrics = {}
        metrics['acc'] = accuracy_score(labels_np, preds_np)
        metrics['ba'] = balanced_accuracy_score(labels_np, preds_np)
        metrics['f1'] = f1_score(labels_np, preds_np, average='binary', zero_division=0)
        metrics['kappa'] = cohen_kappa_score(labels_np, preds_np)
        
        try:
            metrics['auc'] = roc_auc_score(labels_np, probs_np[:, 1])
        except ValueError:
            metrics['auc'] = 0.5
        
        if len(np.unique(labels_np)) > 1:
            tn, fp, fn, tp = confusion_matrix(labels_np, preds_np).ravel()
        else:
            tn, fp, fn, tp = 0, 0, 0, 0
            if np.unique(labels_np)[0] == 0:
                tn = len(labels_np)
            else:
                tp = len(labels_np)

        metrics['tpr'] = tp / (tp + fn) if (tp + fn) > 0 else 0.
        metrics['fpr'] = fp / (fp + tn) if (fp + tn) > 0 else 0.
        
        return metrics['ba'], metrics['auc'], metrics

    def plot_training_history(self, target_subject_id=None, save_dir="plots"):
        os.makedirs(save_dir, exist_ok=True)
        if not self.history['epochs'] or not any(v != 0 for v in self.history['val_auc']):
            print(f"No validation data to plot for subject {target_subject_id}.")
            return
        
        fig, axs = plt.subplots(2, 3, figsize=(24, 14))
        epochs = self.history['epochs']
        
        def plot_metric(ax, metric_name, title):
            val_metric = self.history[f'val_{metric_name}']
        
            metric_epochs = [e for e, v in zip(epochs, val_metric) if v != 0 or f'val_{metric_name}' not in self.history]
            val_metric_filtered = [v for v in val_metric if v != 0 or f'val_{metric_name}' not in self.history]
            
            if val_metric_filtered: 
                ax.plot(metric_epochs, val_metric_filtered, label=f'Validation {title}', marker='.')
            
            ax.set_title(title)
            ax.set_xlabel("Global Epochs")
            ax.set_ylabel("Score")
            ax.grid(True, linestyle='--', alpha=0.6)
            ax.legend()
            for epoch, phase in self.history['phase_markers']:
                ax.axvline(x=epoch, color='grey', linestyle=':', linewidth=1.5)
                # Position text slightly to the right of the line
                ax.text(epoch + 0.5, ax.get_ylim()[0] + 0.02 * (ax.get_ylim()[1] - ax.get_ylim()[0]), phase, rotation=90, color='dimgray', verticalalignment='bottom')

        axs[0, 0].plot(epochs, self.history['train_loss'], label='Train Loss', color='orange')
        axs[0, 0].set_title('Training Loss Over Time')
        axs[0, 0].set_xlabel("Global Epochs")
        axs[0, 0].set_ylabel("Loss")
        axs[0, 0].grid(True, linestyle='--', alpha=0.6)
        axs[0, 0].legend()
        for epoch, phase in self.history['phase_markers']:
            axs[0, 0].axvline(x=epoch, color='grey', linestyle=':', linewidth=1.5)
            axs[0, 0].text(epoch + 0.5, axs[0, 0].get_ylim()[0] + 0.02 * (axs[0, 0].get_ylim()[1] - axs[0, 0].get_ylim()[0]), phase, rotation=90, color='dimgray', verticalalignment='bottom')

        plot_metric(axs[0, 1], 'auc', 'Area Under Curve (AUC)')
        plot_metric(axs[0, 2], 'kappa', "Cohen's Kappa")
        plot_metric(axs[1, 0], 'ba', 'Balanced Accuracy (BA)')
        plot_metric(axs[1, 1], 'f1', 'F1-Score')

        ax_rates = axs[1, 2]
        
        valid_epoch_mask = [v != 0 for v in self.history['val_auc']]

        metric_epochs = [e for e, mask in zip(epochs, valid_epoch_mask) if mask]
        val_tpr_filtered = [v for v, mask in zip(self.history['val_tpr'], valid_epoch_mask) if mask]
        val_fpr_filtered = [v for v, mask in zip(self.history['val_fpr'], valid_epoch_mask) if mask]

        if val_tpr_filtered: ax_rates.plot(metric_epochs, val_tpr_filtered, label='Validation TPR', marker='.')
        if val_fpr_filtered: ax_rates.plot(metric_epochs, val_fpr_filtered, label='Validation FPR', marker='.')
        ax_rates.set_title('True/False Positive Rate')
        ax_rates.set_xlabel("Global Epochs")
        ax_rates.set_ylabel("Rate")
        ax_rates.grid(True, linestyle='--', alpha=0.6)
        ax_rates.legend()
        for epoch, phase in self.history['phase_markers']:
            ax_rates.axvline(x=epoch, color='grey', linestyle=':', linewidth=1.5)
            ax_rates.text(epoch + 0.5, ax_rates.get_ylim()[0] + 0.02 * (ax_rates.get_ylim()[1] - ax_rates.get_ylim()[0]), phase, rotation=90, color='dimgray', verticalalignment='bottom')

        plt.suptitle(f"Training History for Subject {target_subject_id}", fontsize=16)
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        filename = os.path.join(save_dir, f"history_S{target_subject_id}.png")
        plt.savefig(filename)
        plt.close(fig)
        print(f"Saved training plot to {filename}")

    def save_subject_performance(self, subject_id, round_num=1):
        val_epochs = [e for e, v in zip(self.history['epochs'], self.history['val_auc']) if v != 0]
        val_auc = [v for v in self.history['val_auc'] if v != 0]
        
        if not val_auc:
            print(f"No validation results to save for subject {subject_id}, round {round_num}.")
            return
            
        val_ba = [v for v in self.history['val_ba'] if v != 0]
        val_f1 = [v for v in self.history['val_f1'] if v != 0]
        val_kappa = [v for v in self.history['val_kappa'] if v != 0]
        val_tpr = [v for v in self.history['val_tpr'] if v != 0]
        val_fpr = [v for v in self.history['val_fpr'] if v != 0]

        best_auc_idx = np.argmax(val_auc)
        best_ba_idx = np.argmax(val_ba)
        best_f1_idx = np.argmax(val_f1)
        best_kappa_idx = np.argmax(val_kappa)
        
        performance_data = {
            'subject_id': subject_id, 
            'round': round_num, 
            
            'best_auc_overall': val_auc[best_auc_idx],
            'epoch_for_best_auc': val_epochs[best_auc_idx],
            'tpr_at_best_auc': val_tpr[best_auc_idx],
            'fpr_at_best_auc': val_fpr[best_auc_idx],

            'best_ba_overall': val_ba[best_ba_idx],
            'epoch_for_best_ba': val_epochs[best_ba_idx],

            'best_f1_overall': val_f1[best_f1_idx],
            'epoch_for_best_f1': val_epochs[best_f1_idx],
            
            'best_kappa_overall': val_kappa[best_kappa_idx],
            'epoch_for_best_kappa': val_epochs[best_kappa_idx],
            
            'best_auc_domain_adapt': self.best_auc_domain_adapt,
            'best_ba_domain_adapt': self.best_ba_domain_adapt,
            'best_f1_domain_adapt': self.best_f1_domain_adapt,
            
            'best_auc_finetune': self.best_auc_finetune,
            'best_ba_finetune': self.best_ba_finetune,
            'best_f1_finetune': self.best_f1_finetune,
        }
        
        df = pd.DataFrame([performance_data])
        filepath = os.path.join("results", 'subject_performance.csv')
        os.makedirs("results", exist_ok=True)
        
        if os.path.exists(filepath):
            try:
                existing_df = pd.read_csv(filepath)
                existing_df = existing_df[~((existing_df['subject_id'] == subject_id) & (existing_df['round'] == round_num))]
                pd.concat([existing_df, df]).to_csv(filepath, index=False)
            except pd.errors.EmptyDataError:
                df.to_csv(filepath, index=False)
        else:
            df.to_csv(filepath, index=False)
            
        print(f"Saved performance for S{subject_id} Round {round_num} to {filepath}")