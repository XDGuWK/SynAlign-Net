import os
import re
import torch
import numpy as np
from models import EEGDualNetDA
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, confusion_matrix

def load_model(model_path):
    model = EEGDualNetDA()
    checkpoint = torch.load(model_path, map_location=torch.device('cpu'))
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Successfully loaded model weights from {os.path.basename(model_path)}")
        metadata = {k: v for k, v in checkpoint.items() if k != 'model_state_dict'}
        print(f"Model metadata: AUC={metadata.get('auc', 'N/A')}, Balanced Accuracy={metadata.get('balanced_accuracy', 'N/A')}")
        model.eval()
        return model
    else:
        print(f"Error: No 'model_state_dict' key in model file")
        return None

def evaluate_model(model, data, labels, batch_size=32):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    data = torch.from_numpy(data).float()
    labels = torch.from_numpy(labels).long()
    all_probs = []
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for i in range(0, len(data), batch_size):
            batch_data = data[i:i+batch_size].to(device)
            batch_labels = labels[i:i+batch_size].to(device)
            outputs = model(batch_data, mode='test_time_augment')
            probabilities = torch.softmax(outputs, dim=1)
            predictions = torch.argmax(probabilities, dim=1)
            all_probs.append(probabilities.cpu().numpy())
            all_preds.append(predictions.cpu().numpy())
            all_labels.append(batch_labels.cpu().numpy())
    all_probs = np.vstack(all_probs)
    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    accuracy = np.mean(all_preds == all_labels)
    balanced_acc = balanced_accuracy_score(all_labels, all_preds)
    if len(np.unique(all_labels)) == 2:
        auc = roc_auc_score(all_labels, all_probs[:, 1])
    else:
        auc = 0.0
    cm = confusion_matrix(all_labels, all_preds)
    return {
        'accuracy': accuracy,
        'balanced_accuracy': balanced_acc,
        'auc': auc,
        'confusion_matrix': cm,
        'predictions': all_preds,
        'probabilities': all_probs,
        'labels': all_labels
    }

def load_and_evaluate_subject(subject_id, model_path, data_root):
    model = load_model(model_path)
    if model is None:
        return None
    eval_data_path = os.path.join(data_root, subject_id, 'evaluate.npy')
    eval_label_path = os.path.join(data_root, subject_id, 'evaluate_label.npy')
    if not os.path.exists(eval_data_path) or not os.path.exists(eval_label_path):
        print(f"Error: Evaluation data files do not exist: {eval_data_path} or {eval_label_path}")
        return None
    try:
        eval_data = np.load(eval_data_path)
        eval_labels = np.load(eval_label_path)
        print(f"Successfully loaded evaluation data: shape={eval_data.shape}, label shape={eval_labels.shape}")
    except Exception as e:
        print(f"Error loading evaluation data: {str(e)}")
        return None
    results = evaluate_model(model, eval_data, eval_labels)
    return results

def print_evaluation_results(results):
    if results is None:
        print("No evaluation results available")
        return
    print("\n===== Evaluation Results =====")
    print(f"Accuracy: {results['accuracy']:.4f}")
    print(f"Balanced Accuracy: {results['balanced_accuracy']:.4f}")
    print(f"AUC: {results['auc']:.4f}")
    print(f"Confusion Matrix:\n{results['confusion_matrix']}")
    cm = results['confusion_matrix']
    class_acc = cm.diagonal() / cm.sum(axis=1)
    for i, acc in enumerate(class_acc):
        print(f"Class {i} Accuracy: {acc:.4f}")

if __name__ == "__main__":
    subject_id = 'S01'
    model_path = "saved_models/domain_adapt_subject_S01_best_model_epoch84_auc0.9312.pth"
    data_root = "THU/NumpyData_evaluate"
    results = load_and_evaluate_subject(subject_id, model_path, data_root)
    print_evaluation_results(results)