"""Four image classifiers with explicit splits and an offline pipeline check."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

ARCHITECTURES = ("baseline", "batchnorm", "augmented", "vgg16")


def validate(images, labels):
    if images.shape != (len(labels),64,64,3) or images.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB samples with shape (n,64,64,3)")
    if labels.ndim != 1 or set(np.unique(labels)) != {0,1}:
        raise ValueError("Expected both classes as integer indices 0 and 1")


def metrics(labels, predictions):
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="binary", zero_division=0)
    return dict(accuracy=float(accuracy_score(labels,predictions)),
                precision=float(precision), recall=float(recall), f1=float(f1),
                confusion_matrix=confusion_matrix(labels,predictions,labels=[0,1]).tolist())


def build(name, pretrained=True):
    import tensorflow as tf
    keras, layers = tf.keras, tf.keras.layers
    if name not in ARCHITECTURES:
        raise ValueError("Unknown architecture")
    inputs = keras.Input((64,64,3))
    if name == "vgg16":
        base = keras.applications.VGG16(include_top=False, input_shape=(64,64,3),
                                        weights="imagenet" if pretrained else None)
        base.trainable = not pretrained
        x = layers.Lambda(keras.applications.vgg16.preprocess_input)(inputs)
        x = base(x)
        x = layers.GlobalAveragePooling2D()(x)
    else:
        x = layers.Rescaling(1/255)(inputs)
        if name == "augmented":
            x = layers.RandomFlip("horizontal_and_vertical")(x)
            x = layers.RandomRotation(0.08)(x)
        for filters in (32,64,128):
            x = layers.Conv2D(filters,3,padding="same")(x)
            if name != "baseline":
                x = layers.BatchNormalization()(x)
            x = layers.Activation("relu")(x)
            x = layers.MaxPool2D()(x)
        x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(64, activation="relu")(x)
    outputs = layers.Dense(2,activation="softmax")(layers.Dropout(.3)(x))
    model = keras.Model(inputs,outputs)
    model.compile(optimizer="adam",loss="sparse_categorical_crossentropy",metrics=["accuracy"])
    return model


def synthetic():
    rng = np.random.default_rng(17)
    y = np.arange(120) % 2
    x = rng.integers(0,100,size=(120,64,64,3),dtype=np.uint8)
    x[y==1,12:20,12:20,0] = 230
    return x[:100], y[:100], x[100:], y[100:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--model",choices=ARCHITECTURES,default="baseline")
    parser.add_argument("--epochs",type=int,default=10)
    parser.add_argument("--smoke",action="store_true")
    args = parser.parse_args()
    if args.smoke == bool(args.data) or args.epochs < 1:
        parser.error("Choose either --smoke or --data and use positive epochs")
    if args.smoke:
        from sklearn.linear_model import LogisticRegression
        x,y,xt,yt = synthetic()
        validate(x,y)
        validate(xt,yt)
        # An artificial red square tests the label path without any microscopy data.
        def features(a):
            return a[:,12:20,12:20,0].mean(axis=(1,2))[:,None]
        predicted = LogisticRegression().fit(features(x),y).predict(features(xt))
    else:
        import tensorflow as tf
        tf.keras.utils.set_random_seed(17)
        with np.load(args.data,allow_pickle=False) as data:
            x,y,xt,yt = (data[k] for k in ("x_train","y_train","x_test","y_test"))
        validate(x,y)
        validate(xt,yt)
        if min(np.unique(y,return_counts=True)[1]) < 5:
            raise ValueError("Need at least five training examples per class")
        train,val = train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=17)
        model = build(args.model)
        monitor = tf.keras.callbacks.EarlyStopping(patience=3,restore_best_weights=True)
        model.fit(x[train],y[train],validation_data=(x[val],y[val]),epochs=args.epochs,
                  batch_size=32,callbacks=[monitor],verbose=0)
        predicted = model.predict(xt,verbose=0).argmax(axis=1)
    result = {"experiment": "synthetic pipeline check" if args.smoke else args.model,
              "n":len(yt), **metrics(yt,predicted)}
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
