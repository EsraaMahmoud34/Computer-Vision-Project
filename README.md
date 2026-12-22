# Computer Vision Fall '26 — Fine-Grained Animal Recognition

Identify the animal (**Bird**, **Cat**, or **Dog**), then recognize its exact **species or breed**.

> **Dataset:** [esraamahmoud123/computer-vision-project (Kaggle)](https://www.kaggle.com/datasets/esraamahmoud123/computer-vision-project)

| Class | Subclasses | Images | Folders |
| :--- | :---: | :---: | :--- |
| **Birds** | 195 | 11,431 | `images/`, `masks/`, `bboxes/` |
| **Cats** | 9 | 1,714 | `images/`, `masks/` |
| **Dogs** | 21 | 4,119 | `images/`, `masks/` |

---

## Project Flow

```mermaid
flowchart TD
    A["Input Image"] --> B["Stage 1: Bird / Cat / Dog"]

    B -->|"Bird"| C["Bird Detection (Crop)"]
    B -->|"Bird"| D["Segmentation (Black BG)"]
    B -->|"Cat or Dog"| E["Segmentation (Black BG)"]

    C --> F["Bird Few-Shot"]
    D --> G["Bird Few-Shot"]
    E --> H["Cat / Dog Recognition"]

    F --> I[".txt + BBox Image"]
    G --> J[".txt + Mask Image"]
    H --> K[".txt + Mask Image"]
```

> **Individual Bird Test:** `Anchor Image + N Unseen Bird Images` → `Best Match` or **`"no match"`**

---

## Team Models & Weights

> Drop your model score and weights link in your section below!

### Member 1 — Stage 1 Classification (`Bird / Cat / Dog`)
Notebooks: [`EfficientNet.ipynb`](EfficientNet.ipynb) · [`convnext_tiny.ipynb`](convnext_tiny.ipynb)

| Model | Score | Weights |
| :--- | :---: | :--- |
| `EfficientNet-B0` | `99.94%` | `[Add link]` |
| `ConvNeXt-Tiny` | `[Score]` | `[Add link]` |

### Member 2 — Multiclass Segmentation (`bird / cat / dog / background`)

| Model | Score | Weights |
| :--- | :---: | :--- |
| `[Model]` | `[Score]` | `[Add link]` |

### Member 3 — Bird Object Detection
Folder: [`bird_detection/`](bird_detection/) · Interface: [`detect_bird_interface.py`](bird_detection/detect_bird_interface.py)

| Model | Score | Weights |
| :--- | :---: | :--- |
| `YOLO11m` | `[Score]` | [`best.pt`](bird_detection/weights/yolov11/best.pt) |
| `YOLOv8n` | `[Score]` | [`best.pt`](bird_detection/weights/yolov8/best.pt) |

### Member 4 — Bird Few-Shot (Detected Crop)

| Model | Score | Weights |
| :--- | :---: | :--- |
| `[Model]` | `[Score]` | `[Add link]` |

### Member 5 — Bird Few-Shot (Segmented Bird)

| Model | Score | Weights |
| :--- | :---: | :--- |
| `[Model]` | `[Score]` | `[Add link]` |

### Member 6 — Cat & Dog Recognition + Integration
Folder: [`cat_dog_recognition/`](cat_dog_recognition/) · Details: [`README.md`](cat_dog_recognition/README.md)

| Model | Score | Weights |
| :--- | :---: | :--- |
| `ConvNeXt V2-Base` — Cats (Original) | `98.55%` | [Kaggle](https://www.kaggle.com/datasets/sam0samir/convnextv2-base-cats-original-97-97) |
| `ConvNeXt V2-Base` — Cats (Segmented) | `97.97%` | [Kaggle](https://www.kaggle.com/datasets/sam0samir/convnextv2-base-cats-segmented-98-55) |
| `ConvNeXt V2-Base` — Dogs (Original) | `98.56%` | [Kaggle](https://www.kaggle.com/datasets/sam0samir/convnextv2-base-dogs-original-98-09) |
| `ConvNeXt V2-Base` — Dogs (Segmented) | `98.33%` | [Kaggle](https://www.kaggle.com/datasets/sam0samir/convnextv2-base-dogs-segmented-98-44) |
| `EVA-02 Large` — Cats (Original) | `97.97%` | [Kaggle](https://www.kaggle.com/datasets/sam0samir/eva02-large-cats-original-97-97) |
| `EVA-02 Large` — Cats (Segmented) | `98.26%` | [Kaggle](https://www.kaggle.com/datasets/sam0samir/eva02-large-cats-segmented-98-26) |
| `EVA-02 Large` — Dogs (Original) | `97.73%` | [Kaggle](https://www.kaggle.com/datasets/sam0samir/eva02-large-dogs-original-97-73v) |
| `EVA-02 Large` — Dogs (Segmented) | `98.68%` | [Kaggle](https://www.kaggle.com/datasets/sam0samir/eva02-large-dogs-segmented-98-68) |

---

## Deliverables Checklist
- [ ] Full code for all stages
- [ ] Saved notebook training logs (or IDE screenshots)
- [ ] Integrated Test Pipeline (`.txt` line 1 parent, line 2 subclass + bbox/mask images)
- [ ] Individual Unseen-Bird Test Script (Anchor vs. `N` images or `"no match"`)
- [ ] Report (data prep, models, **train/test times**, splits, metrics, screenshots)
