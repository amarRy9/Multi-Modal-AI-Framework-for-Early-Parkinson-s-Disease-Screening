# NeuroScreen backend (CSM-B13)

FastAPI service + training scripts for the multi-modal Parkinson's screening project.
Screening estimate only. Not a diagnosis.

## Run
```
pip install -r requirements.txt
uvicorn app.main:app --reload        # open http://localhost:8000  (front end is served from static/)
python tests_smoke.py /path/to/extracted/data   # optional check
```
Trained models are already in `models/`. API docs: http://localhost:8000/docs

## Retrain
Extract the datasets into one folder (`Voice_Dataset/`, `spiral/`, `wave/`, `*_HandPD.csv`, `gait-in-parkinsons-disease-1.0.0/`, `ALAMEDA_PD_tremor_dataset.csv`), then:
```
python training/train.py all --data DATA_DIR --faces facial.zip
```

### Train the voice module separately
From `pd-backend/`, run:
```
python training/train_voice.py
```
By default this uses `../Datasets/voice dataset/Voice_Dataset/` and saves a separate `models/voice_m2.joblib` artifact, leaving the API's `models/voice.joblib` unchanged. To use another dataset location:
```
python training/train_voice.py --data PATH_TO_FOLDER_CONTAINING_Voice_Dataset
```

## M3: AST and wav2vec2 voice comparison
Install the optional deep-learning dependencies:
```
python -m pip install -r requirements-advanced.txt
```
Run from `pd-backend/`:
```
python training/train_audio_transformers.py --model ast
python training/train_audio_transformers.py --model wav2vec2
```
Use `--model both` to run both experiments. The first run downloads pretrained checkpoints and requires internet access. Results and fine-tuned checkpoints are written under `runs/m3/`.

**Evaluation limitation:** the local WAV filenames do not provide speaker IDs. The script uses blocks of consecutive recordings for grouped folds and labels its results as clip/block-level, not subject-wise. Subject-level aggregation and cross-cohort testing require identified speakers and an additional authorized dataset.

## M4: transfer-learning handwriting CNN and Grad-CAM
The existing HOG baseline is unchanged. To train transfer-learning ResNet18 models on the local spiral and wave images:
```
python training/train_handwriting_cnn.py --kind both
```
The script groups images by the `V##` participant prefix across the existing `training/` and `testing/` folders, because those prefixes occur in both folders. It writes out-of-fold metrics, final model checkpoints, and Grad-CAM overlays for held-out-fold images under `runs/m4/`. Pretrained weights may download the first time.

**Dataset limitation:** the local image set contains 102 spiral and 102 wave images from 16 filename groups. Treat this as a small demonstration dataset, not the full HandPD/NewHandPD study cohort named in the project plan.

## Endpoints
| Endpoint | Input | Notes |
|---|---|---|
| POST /api/predict/voice | WAV, sustained "aaah" | MFCC, pitch, jitter, shimmer, HNR |
| POST /api/predict/handwriting | PNG/JPG spiral (+`kind`=spiral/wave) | HOG features |
| POST /api/predict/handwriting-features | JSON HandPD features | tabular model |
| POST /api/predict/gait | 19-column PhysioNet gait file | stride, asymmetry, support features |
| POST /api/predict/tremor | CSV in ALAMEDA feature format | experimental, not in ensemble |
| POST /api/predict/face | photo (+`expected` emotion) | expressivity proxy, not in ensemble |
| POST /api/ensemble | `{"probabilities": {"voice":0.7,...}}` | weighted late fusion |
| GET/POST /api/history | JSON | SQLite |
| GET /api/models | | cross-validated metrics + ensemble weights |

## Existing classical-model cross-validation results
| Module | AUC | Accuracy | Sens. | Spec. | Samples |
|---|---|---|---|---|---|
| Voice | 0.91 | 0.80 | 0.80 | 0.80 | 1134 clips |
| Spiral drawing | 0.87 | 0.79 | 0.73 | 0.86 | 102 images |
| Gait | 0.79 | 0.77 | 0.80 | 0.71 | 306 walks |
| Wave drawing | 0.66 | 0.62 | | | 102 images |
| HandPD spiral / meander | 0.72 / 0.80 | | | | 368 each |
| Tremor | 0.48 | 0.49 | | | 4151 windows, 11 subjects |
| Face (emotion only) | n/a | 0.35 (7-class) | | | |

## Limits to state in your report
- **Voice:** no speaker IDs in the dataset, so folds use blocks of consecutive clips. A reduced model (loudness + one MFCC) still gets AUC ~0.79, so part of the signal may be recording conditions rather than disease. Validate on recordings from a different source.
- **Handwriting:** only 102 images from 16 patients; the browser canvas differs from scanned paper.
- **Tremor:** no model generalised to unseen subjects (AUC ~0.5), so weight is 0.
- **Face:** `facial.zip` is an emotion dataset (7 emotions, no Parkinson's labels). The face score is an unvalidated proxy and weight is 0.
- **Ensemble:** the datasets come from different people, so a trained stacking model is not possible. Fusion weights come from each module's CV AUC above 0.6.
- Your abstract names a transformer (base paper). This version uses classical models for speed; a transformer on voice is the natural next step.
