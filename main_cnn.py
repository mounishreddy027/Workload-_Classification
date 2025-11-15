import os
import numpy as np
import pandas as pd
from scipy.signal import welch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report

# --- NEW Imports for Deep Learning (CNN) ---
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout, Input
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
    # Iterate over each column (channel) in the data
    for channel in eeg_data_frame.columns:
        eeg_signal = eeg_data_frame[channel].values
        freqs, psd = welch(eeg_signal, fs=SAMPLING_FREQ, nperseg=SAMPLING_FREQ)
        
        band_features = []
        # Calculate average power for each of our bands
        for band in FREQ_BANDS:
            low, high = FREQ_BANDS[band]
            band_indices = np.where((freqs >= low) & (freqs <= high))[0]
            avg_power = np.mean(psd[band_indices]) if len(band_indices) > 0 else 0
            band_features.append(avg_power)
        
        # Add the 4 band powers for this channel to our list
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

    # --- 4. *** CRITICAL: RESHAPE DATA FOR CNN *** ---
    # A CNN needs a 3D input: (samples, timesteps, features)
    # We will treat each CHANNEL as a "timestep" and the 4 BANDS as the "features"
    # Our original shape was (72, 56) for training
    # Our new shape will be (72, 14, 4) -> (samples, 14 channels, 4 band powers)
    
    n_channels = 14
    n_bands = 4
    X_train_cnn = X_train.reshape((X_train.shape[0], n_channels, n_bands))
    X_test_cnn = X_test.reshape((X_test.shape[0], n_channels, n_bands))

    print(f"Reshaped data for CNN to: {X_train_cnn.shape}")

    # --- 5. Build and Train the 1D-CNN Model ---
    print("\n--- 🚀 MODEL: Deep Learning 1D-CNN 🚀 ---")
    
    model = Sequential()
    # Input layer: 14 channels, 4 features per channel
    model.add(Input(shape=(n_channels, n_bands)))
    
    # Convolutional layer: 32 "filters" that look at 3 channels at a time
    model.add(Conv1D(filters=32, kernel_size=3, activation='relu'))
    
    # Max pooling layer: reduces the size
    model.add(MaxPooling1D(pool_size=2))
    
    # Flatten the 3D data into a 1D vector
    model.add(Flatten())
    
    # A "Dense" (regular) layer to classify
    model.add(Dense(64, activation='relu'))
    
    # Dropout layer: Prevents "overfitting" on our small dataset
    model.add(Dropout(0.5))
    
    # Output layer: 1 neuron (0 for low, 1 for high)
    model.add(Dense(1, activation='sigmoid'))

    # Compile the model
    model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
    
    print("\n--- Training CNN Model... ---")
    # This time you will see the training happen!
    history = model.fit(X_train_cnn, y_train, 
                        epochs=50,  # Run through the data 50 times
                        batch_size=8, 
                        validation_data=(X_test_cnn, y_test),
                        verbose=1) # Set to 0 to make it silent

    print("\n--- Evaluating CNN Model ---")
    
    # Predict probabilities (0.0 to 1.0)
    y_pred_probs = model.predict(X_test_cnn)
    # Convert probabilities to classes (0 or 1)
    y_pred = (y_pred_probs > 0.5).astype(int)

    accuracy_cnn = accuracy_score(y_test, y_pred)
    print(f"Model Accuracy: {accuracy_cnn * 100:.2f}%")
    print(classification_report(y_test, y_pred, target_names=['Low Workload', 'High Workload'], zero_division=0))

except Exception as e:
    print(f"\nAn unexpected error occurred: {e}")