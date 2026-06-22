from pathlib import Path
import json
import pandas as pd
import numpy as np
import tensorflow as tf


IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42
AUTOTUNE = tf.data.AUTOTUNE


BINARY_LABEL_MAP = {
    "benign": 0,
    "malignant": 1
}

BINARY_CLASS_NAMES = [
    "benign",
    "malignant"
]


DIRECT8_LABEL_MAP = {
    "A": 0,
    "FA": 1,
    "PT": 2,
    "TA": 3,
    "DC": 4,
    "LC": 5,
    "MC": 6,
    "PC": 7
}

DIRECT8_CLASS_NAMES = [
    "adenosis",
    "fibroadenoma",
    "phyllodes_tumor",
    "tubular_adenoma",
    "ductal_carcinoma",
    "lobular_carcinoma",
    "mucinous_carcinoma",
    "papillary_carcinoma"
]


BENIGN_BRANCH_LABEL_MAP = {
    "A": 0,
    "FA": 1,
    "PT": 2,
    "TA": 3
}

BENIGN_BRANCH_CLASS_NAMES = [
    "adenosis",
    "fibroadenoma",
    "phyllodes_tumor",
    "tubular_adenoma"
]


MALIGNANT_BRANCH_LABEL_MAP = {
    "DC": 0,
    "LC": 1,
    "MC": 2,
    "PC": 3
}

MALIGNANT_BRANCH_CLASS_NAMES = [
    "ductal_carcinoma",
    "lobular_carcinoma",
    "mucinous_carcinoma",
    "papillary_carcinoma"
]

def replace_image_root(df, old_root, new_root):
    """
    Replace local Windows image root with Colab/Linux image root.
    This keeps the same metadata files usable in both local machine and Colab.
    """
    df = df.copy()

    old_root = str(old_root).replace("\\", "/")
    new_root = str(new_root).replace("\\", "/")

    paths = df["image_path"].astype(str).str.replace("\\", "/", regex=False)
    paths = paths.str.replace(old_root, new_root, regex=False)

    df["image_path"] = paths

    return df

def load_split_metadata(project_root, old_image_root=None, new_image_root=None):
    """
    Load official patient-level split metadata files.
    Optionally replace Windows image paths with Colab/Linux paths.
    """
    project_root = Path(project_root)

    train_df = pd.read_csv(project_root / "data" / "splits" / "train_metadata.csv")
    val_df = pd.read_csv(project_root / "data" / "splits" / "val_metadata.csv")
    test_df = pd.read_csv(project_root / "data" / "splits" / "test_metadata.csv")

    if old_image_root is not None and new_image_root is not None:
        train_df = replace_image_root(train_df, old_image_root, new_image_root)
        val_df = replace_image_root(val_df, old_image_root, new_image_root)
        test_df = replace_image_root(test_df, old_image_root, new_image_root)

    return train_df, val_df, test_df


def get_task_config(task):
    """
    Return label map and class names for each classification task.
    """
    if task == "binary":
        return BINARY_LABEL_MAP, BINARY_CLASS_NAMES

    if task == "direct8":
        return DIRECT8_LABEL_MAP, DIRECT8_CLASS_NAMES

    if task == "benign_branch":
        return BENIGN_BRANCH_LABEL_MAP, BENIGN_BRANCH_CLASS_NAMES

    if task == "malignant_branch":
        return MALIGNANT_BRANCH_LABEL_MAP, MALIGNANT_BRANCH_CLASS_NAMES

    raise ValueError(
        "Invalid task. Choose from: binary, direct8, benign_branch, malignant_branch"
    )


def prepare_task_dataframe(df, task):
    """
    Filter metadata and create numeric label column for the selected task.
    """
    df = df.copy()

    if task == "binary":
        label_map, _ = get_task_config(task)
        df["label"] = df["binary_label"].map(label_map)

    elif task == "direct8":
        label_map, _ = get_task_config(task)
        df["label"] = df["subtype_code"].map(label_map)

    elif task == "benign_branch":
        label_map, _ = get_task_config(task)
        df = df[df["binary_label"] == "benign"].copy()
        df["label"] = df["subtype_code"].map(label_map)

    elif task == "malignant_branch":
        label_map, _ = get_task_config(task)
        df = df[df["binary_label"] == "malignant"].copy()
        df["label"] = df["subtype_code"].map(label_map)

    else:
        raise ValueError(
            "Invalid task. Choose from: binary, direct8, benign_branch, malignant_branch"
        )

    if df["label"].isna().sum() > 0:
        bad_rows = df[df["label"].isna()][
            ["filename", "binary_label", "subtype_code", "subtype_label"]
        ]
        raise ValueError(f"Some labels could not be mapped:\n{bad_rows.head()}")

    df["label"] = df["label"].astype(int)

    return df


def build_augmentation_layer():
    """
    Mild augmentation suitable for histopathology pilot experiments.
    Keep this simple during pre-research.
    """
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal_and_vertical"),
            tf.keras.layers.RandomRotation(0.10),
            tf.keras.layers.RandomZoom(0.10),
        ],
        name="augmentation"
    )


def load_and_preprocess_image(
    image_path,
    label,
    image_size=IMAGE_SIZE,
    augment=False,
    augmentation_layer=None,
    preprocess_mode="mobilenet_v2"
):
    """
    Load image, resize, optionally augment, and normalize.

    preprocess_mode options:
    - "mobilenet_v2": scales image for MobileNetV2, range approximately [-1, 1]
    - "rescale": scales image to [0, 1]
    """
    image = tf.io.read_file(image_path)
    image = tf.image.decode_png(image, channels=3)

    # Convert to float32 in [0, 1] BEFORE resizing
    image = tf.image.convert_image_dtype(image, tf.float32)

    # Resize keeps values in [0, 1]
    image = tf.image.resize(image, image_size)

    if augment and augmentation_layer is not None:
        image = augmentation_layer(image, training=True)

    if preprocess_mode == "mobilenet_v2":
        # MobileNetV2 preprocess_input expects values in [0, 255]
        image = image * 255.0
        image = tf.keras.applications.mobilenet_v2.preprocess_input(image)

    elif preprocess_mode == "rescale":
        # Keep image in [0, 1]
        pass

    else:
        raise ValueError("preprocess_mode must be 'mobilenet_v2' or 'rescale'")

    return image, label

def make_tf_dataset(
    df,
    batch_size=BATCH_SIZE,
    image_size=IMAGE_SIZE,
    shuffle=False,
    augment=False,
    seed=SEED,
    preprocess_mode="mobilenet_v2"
):
    """
    Convert metadata dataframe into tf.data.Dataset.
    """
    image_paths = df["image_path"].astype(str).values
    labels = df["label"].astype(np.int32).values

    dataset = tf.data.Dataset.from_tensor_slices((image_paths, labels))

    if shuffle:
        dataset = dataset.shuffle(
            buffer_size=len(df),
            seed=seed,
            reshuffle_each_iteration=True
        )

    augmentation_layer = build_augmentation_layer() if augment else None

    dataset = dataset.map(
        lambda path, label: load_and_preprocess_image(
            path,
            label,
            image_size=image_size,
            augment=augment,
            augmentation_layer=augmentation_layer,
            preprocess_mode=preprocess_mode
        ),
        num_parallel_calls=AUTOTUNE
    )

    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(AUTOTUNE)

    return dataset


def get_datasets(
    project_root,
    task,
    batch_size=BATCH_SIZE,
    image_size=IMAGE_SIZE,
    seed=SEED,
    preprocess_mode="mobilenet_v2",
    return_metadata=False,
    old_image_root=None,
    new_image_root=None
):
    """
    Main function to create train, validation, and test datasets for a task.
    """
    train_df, val_df, test_df = load_split_metadata(
    project_root,
    old_image_root=old_image_root,
    new_image_root=new_image_root
)

    train_task_df = prepare_task_dataframe(train_df, task)
    val_task_df = prepare_task_dataframe(val_df, task)
    test_task_df = prepare_task_dataframe(test_df, task)

    _, class_names = get_task_config(task)

    train_ds = make_tf_dataset(
        train_task_df,
        batch_size=batch_size,
        image_size=image_size,
        shuffle=True,
        augment=True,
        seed=seed,
        preprocess_mode=preprocess_mode
    )

    val_ds = make_tf_dataset(
        val_task_df,
        batch_size=batch_size,
        image_size=image_size,
        shuffle=False,
        augment=False,
        seed=seed,
        preprocess_mode=preprocess_mode
    )

    test_ds = make_tf_dataset(
        test_task_df,
        batch_size=batch_size,
        image_size=image_size,
        shuffle=False,
        augment=False,
        seed=seed,
        preprocess_mode=preprocess_mode
    )

    if return_metadata:
        return train_ds, val_ds, test_ds, class_names, train_task_df, val_task_df, test_task_df

    return train_ds, val_ds, test_ds, class_names


def compute_class_weights(df):
    """
    Compute class weights for imbalanced classification.
    Formula:
    total samples / (number of classes * samples in class)
    """
    labels = df["label"].values
    classes = np.sort(np.unique(labels))

    total_samples = len(labels)
    num_classes = len(classes)

    class_weights = {}

    for cls in classes:
        cls_count = np.sum(labels == cls)
        class_weights[int(cls)] = float(total_samples / (num_classes * cls_count))

    return class_weights


def save_label_mappings(project_root):
    """
    Save label mappings for reproducibility.
    """
    project_root = Path(project_root)

    mappings = {
        "binary": {
            "label_map": BINARY_LABEL_MAP,
            "class_names": BINARY_CLASS_NAMES
        },
        "direct8": {
            "label_map": DIRECT8_LABEL_MAP,
            "class_names": DIRECT8_CLASS_NAMES
        },
        "benign_branch": {
            "label_map": BENIGN_BRANCH_LABEL_MAP,
            "class_names": BENIGN_BRANCH_CLASS_NAMES
        },
        "malignant_branch": {
            "label_map": MALIGNANT_BRANCH_LABEL_MAP,
            "class_names": MALIGNANT_BRANCH_CLASS_NAMES
        }
    }

    output_path = project_root / "data" / "processed" / "label_mappings.json"

    with open(output_path, "w") as f:
        json.dump(mappings, f, indent=4)

    return output_path