import tkinter as tk
from tkinter import messagebox
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from tensorflow import keras
from tensorflow.keras import layers

df = pd.read_csv("sales_data.csv", encoding="ISO-8859-1")
df.dropna(inplace=True)
label_encoder = LabelEncoder()
df['DEALSIZE'] = label_encoder.fit_transform(df['DEALSIZE'])

feature_names = ['ORDERNUMBER', 'QUANTITYORDERED', 'PRICEEACH', 'ORDERLINENUMBER', 'SALES']
X = df[feature_names].values.astype("float32")
y = df['DEALSIZE'].values.astype("int32")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train).astype("float32")
X_test = scaler.transform(X_test).astype("float32")

X_train_cnn = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
X_test_cnn = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))

num_features = X_train_cnn.shape[1]
num_classes = len(np.unique(y))

model = keras.Sequential([
    layers.Conv1D(
        filters=32,
        kernel_size=2,
        activation='relu',
        input_shape=(num_features, 1)
    ),
    layers.MaxPooling1D(pool_size=2),
    layers.Flatten(),
    layers.Dense(16, activation='relu'),
    layers.Dense(num_classes, activation='softmax')
])

# Build CNN model without the warning
model = keras.Sequential([
    keras.Input(shape=(num_features, 1)),          # <-- define input here
    layers.Conv1D(
        filters=32,
        kernel_size=2,
        activation='relu'
    ),
    layers.MaxPooling1D(pool_size=2),
    layers.Flatten(),
    layers.Dense(16, activation='relu'),
    layers.Dense(num_classes, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("Training CNN model...")
model.fit(
    X_train_cnn,
    y_train,
    epochs=50,
    batch_size=10,
    verbose=1
)

test_loss, test_acc = model.evaluate(X_test_cnn, y_test, verbose=0)
print(f"Test accuracy: {test_acc:.4f}")

root = tk.Tk()
root.title("CNN Sales Forecaster")
root.geometry("400x400")
root.configure(bg="lightblue")

tk.Label(
    root,
    text="Enter Sales Factors",
    font=("Arial", 14, "bold"),
    bg="lightblue"
).pack(pady=10)

entries = {}

def validate_input(P):
    # Allow empty, integers, and floats (positive)
    return P == "" or P.isdigit() or P.replace(".", "", 1).isdigit()

validate_cmd = root.register(validate_input)

for feature in feature_names:
    frame = tk.Frame(root, bg="lightblue")
    frame.pack(pady=5, fill="x", padx=20)

    tk.Label(
        frame,
        text=feature + ":",
        font=("Arial", 12),
        bg="lightblue"
    ).pack(side=tk.LEFT)

    entry = tk.Entry(
        frame,
        validate="key",
        validatecommand=(validate_cmd, "%P")
    )
    entry.pack(side=tk.RIGHT, padx=10)
    entries[feature] = entry

def on_predict():
    try:
        # Get user inputs
        input_values = [float(entries[feature].get()) for feature in feature_names]

        # Convert to array
        inputs = np.array([input_values], dtype="float32")

        # Scale using the same scaler as training
        inputs_scaled = scaler.transform(inputs).astype("float32")

        # Reshape for Conv1D
        inputs_reshaped = inputs_scaled.reshape(
            (inputs_scaled.shape[0], inputs_scaled.shape[1], 1)
        )

        # Predict
        prediction = model.predict(inputs_reshaped, verbose=0)
        predicted_class_idx = np.argmax(prediction, axis=1)[0]

        # Convert back to original label
        deal_size_label = label_encoder.inverse_transform([predicted_class_idx])[0]

        messagebox.showinfo("Prediction", f"Predicted Deal Size: {deal_size_label}")

    except ValueError:
        messagebox.showerror("Error", "Please enter valid numeric values for all fields.")

tk.Button(
    root,
    text="Predict Deal Size Using CNN",
    font=("Arial", 12, "bold"),
    bg="green",
    fg="white",
    command=on_predict
).pack(pady=20)

root.mainloop()