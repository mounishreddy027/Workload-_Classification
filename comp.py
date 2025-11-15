import os
import numpy as np
import pandas as pd
from scipy.signal import welch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier  # <-- We've added the Deep Learning model
from sklearn.metrics import accuracy_score, classification_report
import warnings
from sklearn.exceptions import ConvergenceWarning

# --- 1. Define Feature Extraction (PSD) ---
SAMPLING_FREQ = 128 
FREQ_BANDS = {
    'delta': (1, 4),
    'theta': (4, 7),
    'alpha': (8, 15),
    'beta': (16, 31)
}

def extract_features_psd(eeg_data_frame):
    all_channel_features = []
    for channel in eeg_data_frame.columns:
        eeg_signal = eeg_data_frame[channel].values
        freqs, psd = welch(eeg_signal, fs=SAMPLING_FREQ, nperseg=SAMPLING_FREQ)
        
        band_features = []
        for band in FREQ_BANDS:
            low, high = FREQ_BANDS[band]
            band_indices = np.where((freqs >= low) & (freqs <= high))[0]
            avg_power = np.mean(psd[band_indices]) if len(band_indices) > 0 else 0
            band_features.append(avg_power)
        
        all_channel_features.extend(band_features)
    return np.array(all_channel_features)

# --- 2. Load, Process, and Label All Files ---
DATA_FOLDER = 'data'
features = []
labels = []

print(f"--- Loading data from '{DATA_FOLDER}' folder ---")

try:
    all_files = os.listdir(DATA_FOLDER)
    for filename in all_files:
        if filename.startswith('sub'):
            file_path = os.path.join(DATA_FOLDER, filename)
            
            if '_hi.txt' in filename: label = 1
            elif '_lo.txt' in filename: label = 0
            else: continue
            
            try:
                eeg_data = pd.read_csv(file_path, sep=r'\s+', header=None)
                eeg_data = eeg_data.dropna(axis=1, how='all').iloc[:, :14]
                if eeg_data.empty or eeg_data.shape[1] < 14: continue
                    
                file_features = extract_features_psd(eeg_data)
                features.append(file_features)
                labels.append(label)
            except Exception:
                pass # Skip files that fail to process

    print(f"\nSuccessfully loaded and processed {len(features)} data files.")
    print(f"Detected {features[0].shape[0]} features per file.")

    X = np.array(features)
    y = np.array(labels)

    # --- 3. Scale Data and Split ---
    # Scaling is CRITICAL for Neural Networks
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.25, random_state=42)
    print(f"Total samples: {len(y)} (Training: {len(y_train)}, Testing: {len(y_test)})")

    # --- 4. Run All Models for Comparison ---
    
    # This will hide warnings about the model not "converging" (not finishing training)
    warnings.filterwarnings('ignore', category=ConvergenceWarning)

    # --- MODEL 1: SVM with RBF (non-linear) Kernel ---
    print("\n--- 🚀 MODEL 1: SVM (RBF Kernel) 🚀 ---")
    model_svm = SVC(kernel='rbf', random_state=42)
    model_svm.fit(X_train, y_train)
    y_pred_svm = model_svm.predict(X_test)
    accuracy_svm = accuracy_score(y_test, y_pred_svm)
    print(f"Model Accuracy: {accuracy_svm * 100:.2f}%")
    print(classification_report(y_test, y_pred_svm, target_names=['Low Workload', 'High Workload'], zero_division=0))

    # --- MODEL 2: Random Forest (Ensemble) ---
    print("\n--- 🚀 MODEL 2: Random Forest (RF) 🚀 ---")
    model_rf = RandomForestClassifier(n_estimators=100, random_state=42)
    model_rf.fit(X_train, y_train) 
    y_pred_rf = model_rf.predict(X_test)
    accuracy_rf = accuracy_score(y_test, y_pred_rf)
    print(f"Model Accuracy: {accuracy_rf * 100:.2f}%")
    print(classification_report(y_test, y_pred_rf, target_names=['Low Workload', 'High Workload'], zero_division=0))
    
    # --- MODEL 3: Deep Learning - MLP (Deep ANN) ---
    print("\n--- 🚀 MODEL 3: Deep Learning (MLP) 🚀 ---")
    # This is a "deep" network with 2 hidden layers (56 neurons, then 28)
    model_mlp = MLPClassifier(hidden_layer_sizes=(56, 28), 
                              max_iter=1000,     # Give it 1000 "epochs" to learn
                              random_state=42,
                              solver='adam',     # The standard DL optimizer
                              alpha=0.001)       # A bit of regularization
    
    model_mlp.fit(X_train, y_train)
    
    y_pred_mlp = model_mlp.predict(X_test)
    accuracy_mlp = accuracy_score(y_test, y_pred_mlp)
    print(f"Model Accuracy: {accuracy_mlp * 100:.2f}%")
    print(classification_report(y_test, y_pred_mlp, target_names=['Low Workload', 'High Workload'], zero_division=0))

except Exception as e:
    print(f"\nAn unexpected error occurred: {e}")