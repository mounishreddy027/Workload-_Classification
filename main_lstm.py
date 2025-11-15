import os
import numpy as np
import pandas as pd
from scipy.signal import welch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from sklearn.ensemble import RandomForestClassifier # For comparison

# --- NEW Imports for Deep Learning (LSTM) ---
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input, Bidirectional
from tensorflow.keras.utils import set_random_seed

# --- Set a random seed for reproducible results ---
set_random_seed(42)
np.random.seed(42)
tf.random.set_seed(42)
# -------------------------------------------------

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
                pass 

    print(f"\nSuccessfully loaded and processed {len(features)} data files.")

    X = np.array(features)
    y = np.array(labels)

    # --- 3. Scale Data and Split ---
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.25, random_state=42)
    print(f"Total samples: {len(y)} (Training: {len(y_train)}, Testing: {len(y_test)})")
    
    # --- 4. Reshape Data for LSTM ---
    # Shape: (samples, timesteps, features)
    # We treat the 14 channels as our "timesteps" (a sequence)
    # We treat the 4 band powers as the "features" at each timestep
    
    n_channels = 14 # This will be our "timesteps"
    n_bands = 4     # This will be our "features"
    X_train_lstm = X_train.reshape((X_train.shape[0], n_channels, n_bands))
    X_test_lstm = X_test.reshape((X_test.shape[0], n_channels, n_bands))

    print(f"Reshaped data for LSTM to: {X_train_lstm.shape}")

    # --- 5. Build and Train Models ---

    # --- MODEL 1: Random Forest (Our Benchmark) ---
    print("\n--- 🚀 MODEL 1: Random Forest (Benchmark) 🚀 ---")
    # We train RF on the "flat" 56-feature data
    model_rf = RandomForestClassifier(n_estimators=100, random_state=42)
    model_rf.fit(X_train, y_train) 
    y_pred_rf = model_rf.predict(X_test)
    accuracy_rf = accuracy_score(y_test, y_pred_rf)
    print(f"Model Accuracy: {accuracy_rf * 100:.2f}%")
    print(classification_report(y_test, y_pred_rf, target_names=['Low Workload', 'High Workload'], zero_division=0))

    # --- MODEL 2: Deep Learning - LSTM ---
    print("\n--- 🚀 MODEL 2: Deep Learning (LSTM) 🚀 ---")
    
    model = Sequential()
    # Input layer: 14 timesteps (channels), 4 features (bands)
    model.add(Input(shape=(n_channels, n_bands)))
    
    # LSTM layer with 32 "memory units"
    # We use Bidirectional, which is mentioned in the paper and is more powerful
    model.add(Bidirectional(LSTM(32)))
    
    # Dropout layer: Prevents "overfitting" on our small dataset
    model.add(Dropout(0.5))
    
    # A "Dense" (regular) layer to classify
    model.add(Dense(32, activation='relu'))
    
    # Output layer: 1 neuron (0 for low, 1 for high)
    model.add(Dense(1, activation='sigmoid'))

    # Compile the model
    model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
    
    print("\n--- Training LSTM Model... ---")
    # This time you will see the training happen!
    history = model.fit(X_train_lstm, y_train, 
                        epochs=50,  # Run through the data 50 times
                        batch_size=8, 
                        validation_data=(X_test_lstm, y_test),
                        verbose=1) # Set to 1 to see the training log

    print("\n--- Evaluating LSTM Model ---")
    
    # Predict probabilities (0.0 to 1.0)
    y_pred_probs = model.predict(X_test_lstm)
    # Convert probabilities to classes (0 or 1)
    y_pred = (y_pred_probs > 0.5).astype(int)

    accuracy_lstm = accuracy_score(y_test, y_pred)
    print(f"Model Accuracy: {accuracy_lstm * 100:.2f}%")
    print(classification_report(y_test, y_pred, target_names=['Low Workload', 'High Workload'], zero_division=0))


except Exception as e:
    print(f"\nAn unexpected error occurred: {e}")