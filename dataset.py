import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split


def load_data(path="data.csv"):
    data = pd.read_csv(path)

    x = data[["study_hours", "attendance", "previous_marks", "assignments"]]
    y = data["performance"]

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)

    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)

    return train_test_split(x_scaled, y_encoded, test_size=0.2, random_state=42), scaler, encoder