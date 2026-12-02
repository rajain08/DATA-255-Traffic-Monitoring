# Traffic Monitoring

This project explores vehicle detection and traffic monitoring on the UA-DETRAC dataset. It prepares the dataset for model training, compares object detectors, and evaluates detector-fusion approaches for vehicle counting across different scene conditions.

The experiments include baseline YOLOv10, YOLOv10 with a P2 detection head, Faster R-CNN, and static, condition-aware, and fast detector fusion. The reporting scripts also produce traffic summaries with vehicle counts, density labels, and uncertainty estimates.

## Dataset

The project data is stored in this [Google Drive folder](https://drive.google.com/drive/folders/1bo0ITDfSqcaoFTjJXtJVrUDLpPS9E0SS).

Download the UA-DETRAC images and train/test XML annotation archives from the folder. Before running preprocessing, place the archives in `data/zip/` with these filenames:

- `DETRAC-images.zip`
- `DETRAC-Train-Annotations-XML.zip`
- `DETRAC-Test-Annotations-XML.zip`

The preprocessing notebook extracts the archives, matches image sequences to annotations, splits by video sequence, and converts bounding boxes to YOLO format. Raw archives, processed images, labels, and model weights are large and are not intended to be committed to this repository.

## Setup

Use Python with `pip`. From the repository root, install the project dependencies:

```bash
python -m pip install -r requirements.txt
```

Open and run the notebooks using any compatible environment preferred, such as JupyterLab, Google Colab, or VS Code's notebook support. Install a notebook environment separately only if you do not already have one.

## Workflow

Run the notebooks in `notebooks/` in this general order:

1. `UA_DETRAC_Data_Preprocessing.ipynb` - prepare the dataset as described above.
2. `yolov10_baseline.ipynb` - train and evaluate the baseline detector.
3. `yolov10_p2.ipynb` - train and evaluate YOLOv10 with the P2 detection head.
4. `faster_rcnn.ipynb` - train and evaluate the Faster R-CNN comparison model.
5. `compare_detectors.ipynb` - compare detector outputs and evaluation metrics.

The training and evaluation notebooks expect the preprocessed dataset and may generate large local artifacts, including model weights and prediction files. Ensure those assets are available before running downstream comparisons.

## Scripts

The scripts in `scripts/` provide additional experiment and reporting utilities:

- `detector_fusion.py` - evaluates and generates outputs for detector-fusion configurations.
- `fusion_evaluation.py` - runs the detector comparison notebook with fused predictions included.
- `traffic_reporting.py` - creates structured traffic-count reports from detector outputs.
- `final_demo.py` - generates final evaluation summaries and demonstration artifacts.
- `motivation_evidence.py` - creates figures from baseline evaluation data.

These utilities rely on artifacts produced by the notebooks and save generated results under `outputs/`. For example, after the required prediction files are available, run a script from the repository root:

```bash
python scripts/detector_fusion.py
```

Then run the comparison or reporting scripts as needed:

```bash
python scripts/fusion_evaluation.py
python scripts/traffic_reporting.py
python scripts/final_demo.py
```

## Repository layout

```text
comparison/    Comparison tables and evaluation summaries
data/          Dataset files (download separately)
models/        Model configuration files
notebooks/     Preprocessing, training, and evaluation notebooks
outputs/       Generated predictions, reports, and figures
scripts/       Fusion, reporting, and analysis utilities
```

## Team Members
- Andrew Chau
- Rish Jain
- Raniel Quesada
- Keon Sadeghi