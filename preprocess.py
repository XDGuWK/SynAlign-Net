import os
import gc
import numpy as np
from tqdm import trange
import scipy.io as matReader

def process(raw_path, tar_path_for_model, tar_path_for_evaluate):
    source_data_dir = os.path.join(raw_path, "MatData")

    seq_l = "sub"
    seq_r = ".mat"

    for sub_id in trange(1, 65):
        nameA = seq_l + f"{sub_id}A" + seq_r
        nameB = seq_l + f"{sub_id}B" + seq_r
        
        data_A_path = os.path.join(source_data_dir, nameA)
        data_B_path = os.path.join(source_data_dir, nameB)

        matDataA = matReader.loadmat(data_A_path)
        EEGdata_1, EEGdata_2, class_labels_A, trigger_pos_A = matDataA['EEGdata1'], matDataA['EEGdata2'], matDataA['class_labels'], matDataA['trigger_positions']

        matDataB = matReader.loadmat(data_B_path)
        EEGdata_3, EEGdata_4, class_labels_B, trigger_pos_B = matDataB['EEGdata1'], matDataB['EEGdata2'], matDataB['class_labels'], matDataB['trigger_positions']

        for data in [EEGdata_1, EEGdata_2, EEGdata_3, EEGdata_4]:
            data[32, :] = 0
            data[42, :] = 0

        class_labels_1, class_labels_2 = class_labels_A[0], class_labels_A[1]
        class_labels_3, class_labels_4 = class_labels_B[0], class_labels_B[1]
        
        trigger_pos_1, trigger_pos_2 = trigger_pos_A[0], trigger_pos_A[1]
        trigger_pos_3, trigger_pos_4 = trigger_pos_B[0], trigger_pos_B[1]


        def extract_blocks(eeg_data, triggers):
            blocks = []
            for pos in triggers.flatten():
                if pos + 256 <= eeg_data.shape[1]:
                    blocks.append(eeg_data[:, pos:pos+256])
            return np.array(blocks)

        block_data_1 = extract_blocks(EEGdata_1, trigger_pos_1).squeeze()
        block_data_2 = extract_blocks(EEGdata_2, trigger_pos_2).squeeze()
        block_data_3 = extract_blocks(EEGdata_3, trigger_pos_3).squeeze()
        block_data_4 = extract_blocks(EEGdata_4, trigger_pos_4).squeeze()

        del EEGdata_1, EEGdata_2, EEGdata_3, EEGdata_4, matDataA, matDataB
        gc.collect()

        trainData = np.concatenate((block_data_1, block_data_2), axis=0)
        trainLabel = np.concatenate((class_labels_1.flatten(), class_labels_2.flatten())) - 1

        testData = block_data_3
        testLabel = class_labels_3.flatten() - 1

        evaluateData = block_data_4
        evaluateLabel = class_labels_4.flatten() - 1

        del block_data_1, block_data_2, block_data_3, block_data_4
        gc.collect()

        idx_0 = np.where(trainLabel == 0)[0]
        idx_1 = np.where(trainLabel == 1)[0]

        if len(idx_0) < len(idx_1):
            tar_idx = idx_0  
            notar_idx = idx_1 
            tar_label_val = 0
        else:
            tar_idx = idx_1  
            notar_idx = idx_0 
            tar_label_val = 1

        rand_indices = np.random.permutation(len(notar_idx))
        notar_idx_balanced = notar_idx[rand_indices[: len(tar_idx)]]

        x_train = np.concatenate((trainData[tar_idx], trainData[notar_idx_balanced]), axis=0)
        y_train = np.array([1] * len(tar_idx) + [0] * len(notar_idx_balanced))

        shuffle_idx = np.random.permutation(len(y_train))
        x_train = x_train[shuffle_idx]
        y_train = y_train[shuffle_idx]

        del trainData, trainLabel
        gc.collect()

        save_dir_for_model = os.path.join(tar_path_for_model, f'S{sub_id:>02d}')
        if not os.path.exists(save_dir_for_model):
            os.makedirs(save_dir_for_model)

        save_dir_for_evaluate = os.path.join(tar_path_for_evaluate, f'S{sub_id:>02d}')
        if not os.path.exists(save_dir_for_evaluate):
            os.makedirs(save_dir_for_evaluate)

        # Train
        np.save(os.path.join(save_dir_for_model, 'train.npy'), x_train)
        np.save(os.path.join(save_dir_for_model, 'train_label.npy'), y_train)
        
        # Test
        np.save(os.path.join(save_dir_for_model, 'test.npy'), testData)
        np.save(os.path.join(save_dir_for_model, 'test_label.npy'), testLabel)

        # Evaluate 
        np.save(os.path.join(save_dir_for_evaluate, 'evaluate.npy'), evaluateData)
        np.save(os.path.join(save_dir_for_evaluate, 'evaluate_label.npy'), evaluateLabel)

        del x_train, y_train, testData, testLabel, evaluateData, evaluateLabel
        gc.collect() 

if __name__ == "__main__":
    raw_path = os.path.join(os.getcwd(), "THU")
    tar_path_for_model = os.path.join(raw_path, "NumpyData")
    tar_path_for_evaluate = os.path.join(raw_path, "NumpyData_evaluate")

    process(raw_path, tar_path_for_model, tar_path_for_evaluate)
