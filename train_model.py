"""Train the deployment model exactly as in the notebook: tuned Random Forest
(n_estimators=300, max_depth=None, max_features='sqrt', min_samples_leaf=1,
random_state=42) on the cleaned train.csv, all features (no SelectKBest).
Run:  python train_model.py   ->  creates model.pkl
"""
import csv
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

COLUMNS = ["User_ID", "Age", "Gender", "Platform", "Daily_Usage_Time (minutes)",
           "Posts_Per_Day", "Likes_Received_Per_Day", "Comments_Received_Per_Day",
           "Messages_Sent_Per_Day", "Dominant_Emotion"]
GENDERS = {"Female", "Male", "Non-binary"}
EMOTIONS = ["Anger", "Anxiety", "Boredom", "Happiness", "Neutral", "Sadness"]
NUMERIC = ["User_ID", "Age", "Daily_Usage_Time (minutes)", "Posts_Per_Day",
           "Likes_Received_Per_Day", "Comments_Received_Per_Day", "Messages_Sent_Per_Day"]
NUM_FEATURES = ["Age", "Daily_Usage_Minutes", "Posts_Per_Day", "Likes_Received_Per_Day",
                "Comments_Received_Per_Day", "Messages_Sent_Per_Day",
                "Total_Engagement", "Engagement_Per_Minute", "Likes_Per_Post",
                "Comments_Per_Post", "Messages_Per_Minute", "Posts_Per_Hour"]
CAT_FEATURES = ["Gender", "Platform"]
FEATURES = NUM_FEATURES + CAT_FEATURES


def load_and_clean(path):
    """Same cleaning as the notebook (blank lines, swapped Age/Gender, repairs)."""
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            if not row or all(not c.strip() for c in row):
                continue
            row = [c.strip() for c in row]
            if len(row) == 11 and row[-2] == "":
                row = row[:-2] + [row[-1]]
            elif len(row) == 11 and row[1] in GENDERS and row[3] in GENDERS:
                row = [row[0], row[2], row[3]] + row[4:]
            elif len(row) == 9 and row[1] in GENDERS:
                row = [""] + row
            elif len(row) != 10:
                continue
            if row[1] in GENDERS and row[2].replace(".", "", 1).isdigit():
                row[1], row[2] = row[2], row[1]
            rows.append(row)
    df = pd.DataFrame(rows, columns=COLUMNS)
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df.loc[~df["Gender"].isin(GENDERS), "Gender"] = np.nan
    df = df[df["Dominant_Emotion"].isin(EMOTIONS)].reset_index(drop=True)
    df.loc[(df["Age"] < 10) | (df["Age"] > 100), "Age"] = np.nan
    for c in NUMERIC[2:]:
        df.loc[df[c] < 0, c] = np.nan
    df = df.rename(columns={"Daily_Usage_Time (minutes)": "Daily_Usage_Minutes"})
    return df


def add_features(df):
    df = df.copy()
    df["Total_Engagement"] = (df["Posts_Per_Day"] + df["Likes_Received_Per_Day"]
                              + df["Comments_Received_Per_Day"] + df["Messages_Sent_Per_Day"])
    df["Engagement_Per_Minute"] = df["Total_Engagement"] / df["Daily_Usage_Minutes"].clip(lower=1)
    df["Likes_Per_Post"] = df["Likes_Received_Per_Day"] / (df["Posts_Per_Day"] + 1)
    df["Comments_Per_Post"] = df["Comments_Received_Per_Day"] / (df["Posts_Per_Day"] + 1)
    df["Messages_Per_Minute"] = df["Messages_Sent_Per_Day"] / df["Daily_Usage_Minutes"].clip(lower=1)
    df["Posts_Per_Hour"] = df["Posts_Per_Day"] / (df["Daily_Usage_Minutes"].clip(lower=1) / 60)
    return df


def main():
    train = add_features(load_and_clean("train.csv"))
    preprocessor = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler", StandardScaler())]), NUM_FEATURES),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CAT_FEATURES),
    ])
    model = Pipeline([("preprocessor", preprocessor),
                      ("model", RandomForestClassifier(
                          n_estimators=300, max_depth=None, max_features="sqrt",
                          min_samples_leaf=1, random_state=42, n_jobs=-1))])
    model.fit(train[FEATURES], train["Dominant_Emotion"])
    joblib.dump(model, "model.pkl", compress=3)
    print(f"Trained on {len(train)} cleaned train rows. Saved model.pkl")
    print("Classes:", list(model.classes_))


if __name__ == "__main__":
    main()
