"""Wspólne funkcje dla lab A i lab B (Oxford-IIIT Pet).

Podział danych, wczytywanie obrazów i trimap, metryki, zapis masek
i postprocessing. Oba notebooki importują ten plik, żeby wszystko
było liczone tak samo.
"""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
IMAGES = DATA / "images"
ANNOTATIONS = DATA / "annotations"
TRIMAPS = ANNOTATIONS / "trimaps"
SPLITS = ROOT / "splits"
PREDS = ROOT / "preds"

SEED = 42
VAL_SIZE = 0.2


# ---------- podział danych ----------

def read_list(path):
    """Wczytuje trainval.txt / test.txt: nazwa, rasa (1-37), gatunek (1 kot, 2 pies)."""
    rows = []
    for line in Path(path).read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        name, breed, species, _ = line.split()
        rows.append((name, int(breed), int(species)))
    return pd.DataFrame(rows, columns=["image", "breed", "species"])


def make_splits(force=False):
    """Tworzy splits/train.csv, val.csv, test.csv według polecenia.

    Z posortowanego trainval 20% na val, stratyfikacja po rasie,
    random_state=42. Test to cały oficjalny test.txt.
    """
    SPLITS.mkdir(exist_ok=True)
    if not force and all((SPLITS / f"{s}.csv").exists() for s in ["train", "val", "test"]):
        print("Listy już istnieją, nic nie zmieniam.")
        return

    trainval = read_list(ANNOTATIONS / "trainval.txt")
    trainval = trainval.sort_values("image").reset_index(drop=True)
    test = read_list(ANNOTATIONS / "test.txt")

    train, val = train_test_split(
        trainval, test_size=VAL_SIZE, random_state=SEED, stratify=trainval["breed"]
    )

    for split, df in [("train", train), ("val", val), ("test", test)]:
        df.sort_values("image").to_csv(SPLITS / f"{split}.csv", index=False)
    print(f"Zapisano: train {len(train)}, val {len(val)}, test {len(test)}")


def load_split(split):
    """Zwraca DataFrame z kolumnami image, breed, species dla train / val / test."""
    return pd.read_csv(SPLITS / f"{split}.csv")


# ---------- wczytywanie ----------

def load_image(name):
    """Obraz RGB uint8 (H, W, 3). Część zdjęć jest w skali szarości lub ma 4 kanały."""
    image = cv2.imread(str(IMAGES / f"{name}.jpg"), cv2.IMREAD_COLOR)
    if image is None:
        # kilka plików .jpg ma w środku inny format, wtedy wczytujemy przez PIL
        return np.array(Image.open(IMAGES / f"{name}.jpg").convert("RGB"))
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def load_trimap(name):
    """Trimapa (H, W) z wartościami 1 = zwierzę, 2 = tło, 3 = obszar niejednoznaczny."""
    return cv2.imread(str(TRIMAPS / f"{name}.png"), cv2.IMREAD_UNCHANGED)


def trimap_to_target(trimap):
    """Zwraca maskę pet (0/1) i maskę pikseli branych do oceny (trimap != 3)."""
    target = (trimap == 1).astype(np.uint8)
    valid = trimap != 3
    return target, valid


# ---------- metryki ----------

def iou_dice(pred, trimap):
    """IoU i Dice dla klasy pet na jednym obrazie, bez pikseli trimap = 3.

    pred: maska (H, W) w oryginalnym rozmiarze, pet > 0.
    Gdy ani predykcja, ani referencja nie mają pikseli pet, zwracamy 1.0.
    """
    if pred.shape != trimap.shape:
        raise ValueError(f"Zły rozmiar maski: {pred.shape}, oczekiwano {trimap.shape}")
    valid = trimap != 3
    p = pred[valid] > 0
    g = trimap[valid] == 1
    inter = np.logical_and(p, g).sum()
    union = np.logical_or(p, g).sum()
    if union == 0:
        return 1.0, 1.0
    iou = inter / union
    dice = 2 * inter / (p.sum() + g.sum())
    return float(iou), float(dice)


def evaluate(names, get_mask):
    """Liczy IoU i Dice dla listy obrazów.

    get_mask(name) zwraca maskę predykcji dla obrazu.
    Wynik: DataFrame z kolumnami image, iou, dice (średnia: df[["iou", "dice"]].mean()).
    """
    rows = []
    for name in names:
        iou, dice = iou_dice(get_mask(name), load_trimap(name))
        rows.append((name, iou, dice))
    return pd.DataFrame(rows, columns=["image", "iou", "dice"])


# ---------- zapis i odczyt masek ----------

def save_mask(mask, variant, name):
    """Zapisuje maskę do preds/<variant>/<name>.png jako 0/255 (widoczna w podglądzie)."""
    folder = PREDS / variant
    folder.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(folder / f"{name}.png"), (mask > 0).astype(np.uint8) * 255)


def load_mask(variant, name):
    """Wczytuje maskę z preds/<variant>/<name>.png jako 0/1."""
    mask = cv2.imread(str(PREDS / variant / f"{name}.png"), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(PREDS / variant / f"{name}.png")
    return (mask > 127).astype(np.uint8)


def resize_mask(mask, shape):
    """Przywraca maskę do rozmiaru (H, W) obrazu, interpolacja nearest."""
    h, w = shape[:2]
    return cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)


# ---------- postprocessing (wspólny dla ulepszenia w A i hybrydy w B) ----------

def postprocess(mask, open_size=0, close_size=0, fill_holes=False, largest_only=False):
    """Klasyczna poprawa maski binarnej.

    open_size / close_size: średnica elementu strukturalnego (0 = pomiń),
    fill_holes: wypełnia dziury wewnątrz obiektu,
    largest_only: zostawia tylko największą składową spójną.
    """
    mask = (mask > 0).astype(np.uint8)

    if open_size > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_size, open_size))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    if close_size > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_size, close_size))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    if largest_only:
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if n > 1:
            biggest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
            mask = (labels == biggest).astype(np.uint8)

    if fill_holes:
        # zalewamy tło od krawędzi, to czego nie da się zalać to dziury
        h, w = mask.shape
        padded = np.zeros((h + 2, w + 2), np.uint8)
        padded[1:-1, 1:-1] = mask
        flood = padded.copy()
        cv2.floodFill(flood, np.zeros((h + 4, w + 4), np.uint8), (0, 0), 1)
        holes = flood[1:-1, 1:-1] == 0
        mask = mask | holes.astype(np.uint8)

    return mask


# ---------- wizualizacja ----------

def overlay(image, mask, color=(255, 0, 0), alpha=0.45):
    """Nakłada maskę na obraz RGB w podanym kolorze."""
    out = image.copy()
    m = mask > 0
    out[m] = ((1 - alpha) * out[m] + alpha * np.array(color)).astype(np.uint8)
    return out


def trimap_overlay(image, trimap, alpha=0.45):
    """Referencja na obrazie: zielony = pet, żółty = obszar niejednoznaczny (trimap = 3)."""
    out = overlay(image, trimap == 1, (0, 200, 0), alpha)
    return overlay(out, trimap == 3, (255, 220, 0), alpha)


if __name__ == "__main__":
    make_splits()
    sizes = {s: len(load_split(s)) for s in ["train", "val", "test"]}
    print(sizes)
    expected = {"train": 2944, "val": 736, "test": 3669}
    if sizes != expected:
        print(f"UWAGA: oczekiwano {expected}")
