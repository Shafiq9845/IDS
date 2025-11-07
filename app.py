import os
import joblib
import numpy as np
import pandas as pd
from flask import Flask, request, render_template, redirect, url_for, flash
from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import matplotlib
matplotlib.use("Agg")  # Use non-GUI backend for server environments
import matplotlib.pyplot as plt
import seaborn as sns
import uuid
from datetime import datetime
from train import train_models
import glob
import threading
import io
import os


training_thread = None
stop_training_flag = threading.Event()

app = Flask(__name__)
app.secret_key = "your_secret_key"
os.makedirs("static", exist_ok=True)
# ==== Preprocessing Helper ====
def preprocess_input(file_path, scaler, selector, all_feature_names):
    import pandas as pd
    import numpy as np

    df = pd.read_csv(file_path)

    # Normalize column names
    df.columns = [col.strip().lower().replace('_', ' ').replace('-', ' ') for col in df.columns]

    # Ensure all training features are present
    for col in all_feature_names:
        if col not in df.columns:
            df[col] = 0  # fill missing

    # Keep only training features in correct order
    df = df[all_feature_names]

    # Handle missing values and infinities
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(0, inplace=True)

    # Apply scaler + selector
    X_scaled = scaler.transform(df)
    X_selected = selector.transform(X_scaled)

    return X_selected


def save_bar_plot(counts, title, filename):
        plt.figure(figsize=(8,4))
        labels = list(counts.keys())
        values = list(counts.values())
        sns.barplot(x=labels, y=values, palette="viridis")
        plt.title(title)
        plt.ylabel("Count")
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(filename)
        plt.close()

def save_confusion_matrix(y_true, y_pred, labels, title, filename):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=label_encoder.classes_, yticklabels=label_encoder.classes_)
    plt.title(title)
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()

def save_f1_bar_plot(report, model_name, filename):
    import matplotlib.pyplot as plt
    import seaborn as sns
    f1_scores = []
    classes = []
    short_labels = []
    for idx, cls in enumerate(report):
        if cls not in ['accuracy', 'macro avg', 'weighted avg']:
            f1_scores.append(report[cls]['f1-score'])
            classes.append(cls)
            # Use short form: number or first 4 letters
            short_labels.append(str(idx+1))  # or: cls[:4]
    plt.figure(figsize=(7,4))
    sns.barplot(x=short_labels, y=f1_scores, palette="cool")
    plt.title(f"{model_name} F1-score per Class")
    plt.ylabel("F1-score")
    plt.xlabel("Class")
    plt.ylim(0, 1)
    # Show legend mapping numbers to class names
    plt.xticks(ticks=range(len(classes)), labels=short_labels)
    for i, label in enumerate(classes):
        plt.text(i, 0.02, label, rotation=90, ha='center', va='bottom', fontsize=8, color='gray')
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()


# Load models and preprocessing objects
scaler = joblib.load("models/scaler/scaler.pkl")
selector = joblib.load("models/selector/selector.pkl")
rf_model = joblib.load("models/RF/random_forest.pkl")
xgb_model = joblib.load("models/XGB/xgboost.pkl")
dnn_model = load_model("models/DNN/dnn_model.keras")
label_encoder = joblib.load("models/label_encoder.pkl")
all_feature_names = list(scaler.feature_names_in_)

@app.route("/", methods=["GET", "POST"])
def index():
    # Render the new index.html (with just the anchor to test.html)
    return render_template("index.html")

@app.route("/test", methods=["GET", "POST"])
def test():
    # List available models
    rf_models = sorted(glob.glob("models/RF/*.pkl"))
    xgb_models = sorted(glob.glob("models/XGB/*.pkl"))
    dnn_models = sorted(glob.glob("models/DNN/*.keras"))
    scaler_models = sorted(glob.glob("models/scaler/*.pkl"))
    selector_models = sorted(glob.glob("models/selector/*.pkl"))

    return render_template(
        "test.html",
        feature_names=all_feature_names,
        rf_models=rf_models,
        xgb_models=xgb_models,
        dnn_models=dnn_models,
        scaler_models=scaler_models,
        selector_models=selector_models
    )

@app.route("/train", methods=["GET", "POST"])
def train():
    global training_thread, stop_training_flag
    if request.method == "POST":
        train_files = request.files.getlist("train_csv")
        if not train_files or len(train_files) < 1:
            flash("Please upload at least one CSV file.")
            return redirect(url_for("train"))

        # Read files into memory
        train_file_data = train_files[0].read()
        train_file_buffer = io.BytesIO(train_file_data)
        train_file_buffer.seek(0)
        if len(train_files) > 1:
            test_file_data = train_files[1].read()
            test_file_buffer = io.BytesIO(test_file_data)
            test_file_buffer.seek(0)
        else:
            test_file_buffer = io.BytesIO(train_file_data)
            test_file_buffer.seek(0)

        model_type = request.form.get("model_type", "all")
        epochs = request.form.get("epochs", 20)
        try:
            epochs = int(epochs)
        except Exception:
            epochs = 20

        try:
            stop_training_flag.clear()
            def background_train(*args, **kwargs):
                train_models(*args, stop_flag=stop_training_flag, **kwargs)
            training_thread = threading.Thread(
                target=background_train,
                args=(train_file_buffer, test_file_buffer, model_type, epochs)
            )
            training_thread.start()
            flash("Training started in the background. You can stop it using the button.", "info")
            return render_template("train.html", feature_names=all_feature_names)
        except Exception as e:
            import traceback
            print("Training failed:", e)
            traceback.print_exc()
            flash(f"Training failed: {e}", "danger")
            return redirect(url_for("train"))

    return render_template("train.html", feature_names=all_feature_names)

@app.route("/stop_training", methods=["POST"])
def stop_training():
    global stop_training_flag
    stop_training_flag.set()
    return "Training stopped", 200


def predict_rf(X_selected):
    rf_preds = rf_model.predict(X_selected)
    rf_labels = label_encoder.inverse_transform(rf_preds)
    return rf_labels, rf_preds

def predict_xgb(X_selected):
    xgb_preds = xgb_model.predict(X_selected)
    xgb_labels = label_encoder.inverse_transform(xgb_preds)
    return xgb_labels, xgb_preds

def predict_dnn(X_selected):
    dnn_probs = dnn_model.predict(X_selected)
    dnn_preds = np.argmax(dnn_probs, axis=1)
    dnn_labels = label_encoder.inverse_transform(dnn_preds)
    return dnn_labels, dnn_preds

# ==== Hybrid Layered Prediction ====
def hybrid_predict(X):
    # Step 1: RF
    rf_pred = rf_model.predict(X)[0]
    if rf_pred != label_encoder.transform(["BENIGN"])[0]:
        return "Attack detected at Random Forest layer", label_encoder.inverse_transform([rf_pred])[0]

    # Step 2: XGB
    xgb_pred = xgb_model.predict(X)[0]
    if xgb_pred != label_encoder.transform(["BENIGN"])[0]:
        return "Attack detected at XGBoost layer", label_encoder.inverse_transform([xgb_pred])[0]

    # Step 3: DNN
    dnn_probs = dnn_model.predict(X)
    dnn_pred = np.argmax(dnn_probs, axis=1)[0]
    if dnn_pred != label_encoder.transform(["BENIGN"])[0]:
        return "Attack detected at DNN layer", label_encoder.inverse_transform([dnn_pred])[0]

    return "BENIGN", "BENIGN"


@app.route("/predict_csv", methods=["POST"])
def predict_csv():
    # Get selected model paths from form
    rf_model_path = request.form.get("rf_model")
    xgb_model_path = request.form.get("xgb_model")
    dnn_model_path = request.form.get("dnn_model")
    scaler_path = request.form.get("scaler_model")
    selector_path = request.form.get("selector_model")

    if not scaler_path or not selector_path:
        flash("Please select a scaler and selector.")
        return redirect(url_for("test"))

    # Load the selected scaler and selector
    scaler = joblib.load(scaler_path)
    selector = joblib.load(selector_path)
    all_feature_names = list(scaler.feature_names_in_)

    if "csv_file" not in request.files:
        flash("No file part")
        return redirect(url_for("index"))
    file = request.files["csv_file"]
    if file.filename == "":
        flash("No selected file")
        return redirect(url_for("index"))
    df = pd.read_csv(file)
    df.columns = [col.strip().lower().replace('_', ' ').replace('-', ' ').replace('.', '.').replace('/', '/').replace('  ', ' ') for col in df.columns]
    df.columns = [col.replace('  ', ' ') for col in df.columns]
    for col in all_feature_names:
        if col not in df.columns:
            df[col] = 0

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(0, inplace=True)
    missing_cols = [col for col in all_feature_names if col not in df.columns]
    if missing_cols:
        flash(f"Missing columns in uploaded file: {missing_cols}")
        return redirect(url_for("index"))
    X = df[all_feature_names]
    X_scaled = scaler.transform(X)
    X_selected = selector.transform(X_scaled)

    # Load the selected models as needed
    if rf_model_path:
        rf_model = joblib.load(rf_model_path)
    if xgb_model_path:
        xgb_model = joblib.load(xgb_model_path)
    if dnn_model_path:
        dnn_model = load_model(dnn_model_path)

    model_option = request.form.get("model_option", "all")
    results = {}

    # Initialize variables to None
    rf_labels = xgb_labels = dnn_labels = None
    rf_preds = xgb_preds = dnn_preds = None

    is_all = model_option == "all"

    if model_option in ["random_forest", "all"]:
        rf_labels, rf_preds = predict_rf(X_selected)
        df["RandomForest_Pred"] = rf_labels

    if model_option in ["xgboost", "all"]:
        xgb_labels, xgb_preds = predict_xgb(X_selected)
        df["XGBoost_Pred"] = xgb_labels

    if model_option in ["dnn", "all"]:
        dnn_labels, dnn_preds = predict_dnn(X_selected)
        df["DNN_Pred"] = dnn_labels

    # If ground truth is present, calculate metrics
    metrics = {}
    if "label" in df.columns:
        y_true = label_encoder.transform(df["label"])
        labels = np.arange(len(label_encoder.classes_))
        if rf_preds is not None:
            metrics["rf_accuracy"] = accuracy_score(y_true, rf_preds)
            metrics["rf_report"] = classification_report(
                y_true, rf_preds, labels=labels, target_names=label_encoder.classes_, output_dict=True, zero_division=0
            )
        if xgb_preds is not None:
            metrics["xgb_accuracy"] = accuracy_score(y_true, xgb_preds)
            metrics["xgb_report"] = classification_report(
                y_true, xgb_preds, labels=labels, target_names=label_encoder.classes_, output_dict=True, zero_division=0
            )
        if dnn_preds is not None:
            metrics["dnn_accuracy"] = accuracy_score(y_true, dnn_preds)
            metrics["dnn_report"] = classification_report(
                y_true, dnn_preds, labels=labels, target_names=label_encoder.classes_, output_dict=True, zero_division=0
            )

    # For counts, check if columns exist
    actual_counts = df['label'].value_counts().to_dict() if 'label' in df.columns else {}
    rf_counts = df['RandomForest_Pred'].value_counts().to_dict() if 'RandomForest_Pred' in df.columns else {}
    xgb_counts = df['XGBoost_Pred'].value_counts().to_dict() if 'XGBoost_Pred' in df.columns else {}
    dnn_counts = df['DNN_Pred'].value_counts().to_dict() if 'DNN_Pred' in df.columns else {}

    all_labels = sorted(set(list(actual_counts.keys()) + list(rf_counts.keys()) + list(xgb_counts.keys()) + list(dnn_counts.keys())))

    

    # After predictions and metrics
    plot_paths = {}
    
    if rf_preds is not None:
        rf_bar_path = f"static/rf_bar_{uuid.uuid4().hex}.png"
        save_bar_plot(rf_counts, "Random Forest Prediction Counts", rf_bar_path)
        plot_paths["rf_bar"] = rf_bar_path
        if "label" in df.columns:
            rf_cm_path = f"static/rf_cm_{uuid.uuid4().hex}.png"
            save_confusion_matrix(y_true, rf_preds, labels, "Random Forest Confusion Matrix", rf_cm_path)
            plot_paths["rf_cm"] = rf_cm_path
            rf_f1_path = f"static/rf_f1_{uuid.uuid4().hex}.png"
            save_f1_bar_plot(metrics["rf_report"], "Random Forest", rf_f1_path)
            plot_paths["rf_f1"] = rf_f1_path

    if xgb_preds is not None:
        xgb_bar_path = f"static/xgb_bar_{uuid.uuid4().hex}.png"
        save_bar_plot(xgb_counts, "XGBoost Prediction Counts", xgb_bar_path)
        plot_paths["xgb_bar"] = xgb_bar_path
        if "label" in df.columns:
            xgb_cm_path = f"static/xgb_cm_{uuid.uuid4().hex}.png"
            save_confusion_matrix(y_true, xgb_preds, labels, "XGBoost Confusion Matrix", xgb_cm_path)
            plot_paths["xgb_cm"] = xgb_cm_path
            xgb_f1_path = f"static/xgb_f1_{uuid.uuid4().hex}.png"
            save_f1_bar_plot(metrics["xgb_report"], "XGBoost", xgb_f1_path)
            plot_paths["xgb_f1"] = xgb_f1_path

    if dnn_preds is not None:
        dnn_bar_path = f"static/dnn_bar_{uuid.uuid4().hex}.png"
        save_bar_plot(dnn_counts, "DNN Prediction Counts", dnn_bar_path)
        plot_paths["dnn_bar"] = dnn_bar_path
        if "label" in df.columns:
            dnn_cm_path = f"static/dnn_cm_{uuid.uuid4().hex}.png"
            save_confusion_matrix(y_true, dnn_preds, labels, "DNN Confusion Matrix", dnn_cm_path)
            plot_paths["dnn_cm"] = dnn_cm_path
            dnn_f1_path = f"static/dnn_f1_{uuid.uuid4().hex}.png"
            save_f1_bar_plot(metrics["dnn_report"], "DNN", dnn_f1_path)
            plot_paths["dnn_f1"] = dnn_f1_path

    # Pass plot_paths to template
    return render_template(
        "results.html",
        tables=[df.to_html(classes='data')],
        titles=df.columns.values,
        metrics=metrics,
        df=df,
        actual_counts=actual_counts,
        rf_counts=rf_counts,
        xgb_counts=xgb_counts,
        dnn_counts=dnn_counts,
        all_labels=all_labels,
        plot_paths=plot_paths,
        is_all=is_all
    )

def predict_hybrid(X_selected):
    """
    Hybrid prediction using majority voting of RF, XGB, and DNN.
    """
    # Get predictions from all 3 models
    rf_labels, rf_preds = predict_rf(X_selected)
    xgb_labels, xgb_preds = predict_xgb(X_selected)
    dnn_labels, dnn_preds = predict_dnn(X_selected)

    # Convert to numpy arrays
    rf_preds = np.array(rf_preds)
    xgb_preds = np.array(xgb_preds)
    dnn_preds = np.array(dnn_preds)

    # Majority vote: take most common prediction among 3
    combined_preds = []
    for i in range(len(rf_preds)):
        votes = [rf_preds[i], xgb_preds[i], dnn_preds[i]]
        final = max(set(votes), key=votes.count)
        combined_preds.append(final)

    combined_preds = np.array(combined_preds)
    combined_labels = label_encoder.inverse_transform(combined_preds)

    return combined_labels, combined_preds


@app.route("/hybrid", methods=["GET", "POST"])
def hybrid():
    if request.method == "POST":
        if "csv_file" not in request.files:
            flash("No file uploaded")
            return redirect(url_for("hybrid"))

        file = request.files["csv_file"]
        if file.filename == "":
            flash("No selected file")
            return redirect(url_for("hybrid"))

        # Load and preprocess
        df = pd.read_csv(file)
        df.columns = [col.strip().lower().replace('_', ' ').replace('-', ' ') for col in df.columns]

        for col in all_feature_names:
            if col not in df.columns:
                df[col] = 0
        df = df[all_feature_names]
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df.fillna(0, inplace=True)

        X_scaled = scaler.transform(df)
        X_selected = selector.transform(X_scaled)

        # Hybrid prediction logic
        flow_path = []
        result = None

        # Step 1: Random Forest
        rf_pred = rf_model.predict(X_selected)[0]
        rf_label = label_encoder.inverse_transform([rf_pred])[0]
        flow_path.append(("Random Forest", rf_label))
        if rf_label != "BENIGN":
            result = f"Attack detected at Random Forest → {rf_label}"
            return render_template("hybrid.html", flow_path=flow_path, result=result)

        # Step 2: DNN
        dnn_probs = dnn_model.predict(X_selected)
        dnn_pred = np.argmax(dnn_probs, axis=1)[0]
        dnn_label = label_encoder.inverse_transform([dnn_pred])[0]
        flow_path.append(("DNN", dnn_label))
        if dnn_label != "BENIGN":
            result = f"Attack detected at DNN → {dnn_label}"
            return render_template("hybrid.html", flow_path=flow_path, result=result)

        # Step 3: XGBoost
        xgb_pred = xgb_model.predict(X_selected)[0]
        xgb_label = label_encoder.inverse_transform([xgb_pred])[0]
        flow_path.append(("XGBoost", xgb_label))
        if xgb_label != "BENIGN":
            result = f"Attack detected at XGBoost → {xgb_label}"
        else:
            result = "✅ BENIGN (Safe Traffic)"

        return render_template("hybrid.html", flow_path=flow_path, result=result)

    return render_template("hybrid.html")


if __name__ == "__main__":
    app.run(debug=True)