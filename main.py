import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image


## Disclaimer!
## Normally I would have all of my thoughts and breakdown of everything here in comments however, I felt like it made the overall file cluttered
## and difficult to read, so I included a coding/data handling portion in my report explaining a lot of the new things that I utilized in this file
## hopefully it makes the overall file a bit more readable and understandbale.  It is still broken up into sections for where specific items happen 
## but is simply less verbose. 

## Thank you for the great semester, this class has been very enjoyable. 


######################################
#          Load Our Dataset
######################################

imgs_path = os.path.join(os.path.dirname(__file__), "raw-img")

# This just confirms the file_path, wanted to make sure it was grabbing the right place

#print(imgs_path)
#print(os.path.exists(imgs_path))
#print(os.listdir(imgs_path))

# Original names in itallian so 
animal_names_eng = {
    "cane": "Dog",
    "cavallo": "Horse",
    "elefante": "Elephant",
    "farfalla": "Butterfly",
    "gallina": "Chicken",
    "gatto": "Cat",
    "mucca": "Cow",
    "pecora": "Sheep",
    "ragno": "Spider",
    "scoiattolo": "Squirrel"
}

images = []
labels = []


IMAGE_SIZE = (64,64)

for folder in os.listdir(imgs_path):

    folder_path = os.path.join(imgs_path, folder)

    if not os.path.isdir(folder_path) or folder not in animal_names_eng:
        continue

    # Iterate through each image in the directory
    for file in os.listdir(folder_path):

        image_path = os.path.join(folder_path, file)

        try:
            with Image.open(image_path) as image:
                image = image.convert("RGB")
                image = image.resize(IMAGE_SIZE)
                image = np.array(image)

                images.append(image)
                labels.append(animal_names_eng[folder])

        except (OSError, ValueError):
            print(f"Unable to load: {image_path}")

# Convert lists into NumPy arrays
images = np.array(images)
labels = np.array(labels)

######################################
#          HOG it up
######################################

from skimage.feature import hog
from skimage.color import rgb2gray


features = []

for i, image in enumerate(images):
    gray_image = rgb2gray(image)

    hog_features = hog(
        gray_image,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        visualize=False,
        feature_vector=True,
        channel_axis=None
    )

    features.append(hog_features)

features = np.array(features, dtype=np.float32)

######################################
#       Training and Testing Split
######################################

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X = features
y = labels

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

######################################
#       Standardize the Things!
######################################

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

######################################
#       Model Time
######################################

from sklearn.neural_network import MLPClassifier

from sklearn.metrics import (
    accuracy_score,
    recall_score,
    f1_score,
    log_loss,
    confusion_matrix
)

models = {
    "Model 1": MLPClassifier(
        hidden_layer_sizes=(32,),
        activation="relu",
        learning_rate_init=0.001,
        max_iter=200,
        random_state=42
    ),

    "Model 2": MLPClassifier(
        hidden_layer_sizes=(64,),
        activation="relu",
        learning_rate_init=0.001,
        max_iter=200,
        random_state=42
    ),

    "Model 3": MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        learning_rate_init=0.001,
        max_iter=200,
        random_state=42
    ),

    "Model 4": MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="tanh",
        learning_rate_init=0.001,
        max_iter=200,
        random_state=42
    ),

    "Model 5": MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        learning_rate_init=0.01,
        max_iter=200,
        random_state=42
    )
}


######################################
#          Train Our Models
######################################

for name, model in models.items():
    model.fit(X_train, y_train)

    



######################################
#       Calculate Specificity
######################################

def specificity_score(y_true, y_pred):

    cm = confusion_matrix(y_true, y_pred)

    specificity = []

    for i in range(len(cm)):

        TP = cm[i, i]
        FP = np.sum(cm[:, i]) - TP
        FN = np.sum(cm[i, :]) - TP
        TN = np.sum(cm) - TP - FP - FN

        specificity.append(TN / (TN + FP))

    return np.mean(specificity)


######################################
#       Evaluate Our Models
######################################

training_results = []
testing_results = []

for name, model in models.items():

    # Training predictions
    y_train_pred = model.predict(X_train)
    y_train_prob = model.predict_proba(X_train)

    # Testing predictions
    y_test_pred = model.predict(X_test)
    y_test_prob = model.predict_proba(X_test)

    # Training metrics
    training_results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_train, y_train_pred),
        "Sensitivity": recall_score(
            y_train, y_train_pred, average="macro"
        ),
        "Specificity": specificity_score(
            y_train, y_train_pred
        ),
        "F1 Score": f1_score(
            y_train, y_train_pred, average="macro"
        ),
        "Log Loss": log_loss(
            y_train, y_train_prob, labels=model.classes_
        )
    })

    # Testing metrics
    testing_results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_test_pred),
        "Sensitivity": recall_score(
            y_test, y_test_pred, average="macro"
        ),
        "Specificity": specificity_score(
            y_test, y_test_pred
        ),
        "F1 Score": f1_score(
            y_test, y_test_pred, average="macro"
        ),
        "Log Loss": log_loss(
            y_test, y_test_prob, labels=model.classes_
        )
    })



######################################
#          Display Results
######################################

training_df = pd.DataFrame(training_results)
testing_df = pd.DataFrame(testing_results)

print("\nTraining Results")
print("--------------------------------")
print(training_df.round(4).to_string(index=False))

print("\nTesting Results")
print("--------------------------------")
print(testing_df.round(4).to_string(index=False))