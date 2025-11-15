import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# --- 1. Data Simulation ---
# We simulate two types of EEG signals based on the PDF's concepts [cite: 160]
# 'Low Workload' (Relaxed) = Strong Alpha waves (8-15 Hz)
# 'High Workload' (Focused) = Weaker Alpha, Stronger Beta waves (16-31 Hz)

def generate_eeg_signal(signal_type, length=1000, noise_level=0.5):
    """Generates a simulated EEG signal."""
    t = np.linspace(0, 1, length, endpoint=False)
    noise = np.random.normal(0, noise_level, length)

    if signal_type == 'low_workload':
        # Strong Alpha wave (10 Hz)
        alpha_wave = 1.5 * np.sin(2 * np.pi * 10 * t)
        beta_wave = 0.5 * np.sin(2 * np.pi * 20 * t)
        return alpha_wave + beta_wave + noise

    elif signal_type == 'high_workload':
        # Weak Alpha wave (10 Hz), Strong Beta wave (20 Hz)
        alpha_wave = 0.5 * np.sin(2 * np.pi * 10 * t)
        beta_wave = 1.5 * np.sin(2 * np.pi * 20 * t)
        return alpha_wave + beta_wave + noise

# --- 2. Feature Extraction ---
# Real projects use complex features like PSD (Power Spectral Density) 
# For simplicity, we'll use a very simple feature: Standard Deviation (as a proxy for signal 'power')

def extract_features(signal):
    """Extracts a simple feature from the signal."""
    # Using standard deviation as a simple proxy for signal power/activity
    return [np.std(signal)]

# --- 3. Create Dataset and Train Model ---
print("Generating simulated EEG dataset...")
num_samples = 200
features = []
labels = []

for _ in range(num_samples // 2):
    low_signal = generate_eeg_signal('low_workload')
    features.append(extract_features(low_signal))
    labels.append(0) # 0 = Low Workload

for _ in range(num_samples // 2):
    high_signal = generate_eeg_signal('high_workload')
    features.append(extract_features(high_signal))
    labels.append(1) # 1 = High Workload

X = np.array(features)
y = np.array(labels)

# Scale features (good practice for SVM)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# --- 4. Classification ---
# We use Support Vector Machine (SVM), a popular ML model from the review 
print("Training Support Vector Machine (SVM) classifier...")
model = SVC(kernel='linear') # Using a simple linear kernel
model.fit(X_train, y_train)

# --- 5. Evaluate ---
print("Evaluating model...")
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("\n--- Project Results ---")
print(f"Dataset size: {num_samples} samples")
print(f"Model Accuracy: {accuracy * 100:.2f}%")
print("\nModel successfully trained to classify 'low' vs 'high' workload!")

# Example of a new prediction
print("\n--- New Prediction Example ---")
new_signal_low = generate_eeg_signal('low_workload')
new_features_low = extract_features(new_signal_low)
scaled_features_low = scaler.transform([new_features_low])
prediction_low = model.predict(scaled_features_low)
print(f"Prediction for a new 'low workload' signal: {'High Workload' if prediction_low[0] else 'Low Workload'}")

new_signal_high = generate_eeg_signal('high_workload')
new_features_high = extract_features(new_signal_high)
scaled_features_high = scaler.transform([new_features_high])
prediction_high = model.predict(scaled_features_high)
print(f"Prediction for a new 'high workload' signal: {'High Workload' if prediction_high[0] else 'Low Workload'}")