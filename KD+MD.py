import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_selection import SelectKBest, f_classif, RFE
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_classif



# LOAD DATA

def load_data(path):
    df = pd.read_csv(path)
    print("Data loaded:", df.shape)
    return df



# PREPROCESS

def preprocess_data(df, target_col="Student"):
    X = df.drop(columns=[target_col])
    y = df[target_col]

    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.fillna(0)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X = pd.DataFrame(X_scaled, columns=X.columns)

    print("Preprocessing done")
    print("X shape:", X.shape)
    print("y shape:", y.shape)

    return X, y




# FILTER METHOD

# def filter_selection(X, y, k=10):
#     selector = SelectKBest(score_func=f_classif, k=k)
#     X_new = selector.fit_transform(X, y)

#     selected_cols = X.columns[selector.get_support()]
#     scores = selector.scores_

#     print("Filter selected top features:")
#     print(list(selected_cols))

#     return X_new, selected_cols, scores

def filter_selection(X, y, k=10):
    
    selector = SelectKBest(score_func=mutual_info_classif, k=k)
    X_new = selector.fit_transform(X, y)

    cols = X.columns[selector.get_support()]
    scores = selector.scores_

    print("Filter (Mutual Info) features:", list(cols))

    return X_new, cols, scores



# WRAPPER METHOD

# def wrapper_selection(X, y, k=10):
#     model = LogisticRegression(max_iter=1000)
#     selector = RFE(model, n_features_to_select=k)

#     X_new = selector.fit_transform(X, y)

#     selected_cols = X.columns[selector.support_]
#     ranking = selector.ranking_

#     print("Wrapper selected top features:")
#     print(list(selected_cols))

#     return X_new, selected_cols, ranking

def wrapper_selection(X, y, k=10):
    
    model = RandomForestClassifier(random_state=42)
    selector = RFE(model, n_features_to_select=k)

    X_new = selector.fit_transform(X, y)

    selected_cols = X.columns[selector.support_]
    ranking = selector.ranking_

    print("Wrapper features:", list(selected_cols))

    return X_new, selected_cols, ranking

# SVM TRAINING (80-20 split)

def train_svm(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = SVC()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    print("SVM 80-20 Accuracy:", acc)
    print("SVM Confusion Matrix:")
    print(cm)

    return model, X_train, X_test, y_train, y_test, y_pred, acc, cm



# SVM 10-CV

def svm_cv(X, y):
    model = SVC()
    scores = cross_val_score(model, X, y, cv=10)

    print("SVM 10-CV Scores:", scores)
    print("SVM 10-CV Mean:", scores.mean())

    return scores



# RANDOM FOREST (VERIFY)

def train_rf(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    print("RF 80-20 Accuracy:", acc)
    print("RF Confusion Matrix:")
    print(cm)

    return model, X_train, X_test, y_train, y_test, y_pred, acc, cm



# RF 10-CV

def rf_cv(X, y):
    model = RandomForestClassifier(random_state=42)
    scores = cross_val_score(model, X, y, cv=10)

    print("RF 10-CV Scores:", scores)
    print("RF 10-CV Mean:", scores.mean())

    return scores