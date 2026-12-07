# AI Rehabilitation Assistant

Senior Design research project at Wentworth Institute of Technology. This repository contains a local research prototype for structured symptom and goal intake, exercise recognition, and experimental exercise-quality estimation. It is not a medical device and must not be used for diagnosis, treatment decisions, or exercise prescription.

## Abstract

The project explores separate text and video prototypes for rehabilitation research. A rule-based extractor turns selected symptom and goal phrases into structured observations for review. A HOG/SVM model recognizes wrist extension or hip flexion, and a separate experimental model estimates exercise-quality scores. In the project holdout, text extraction reached exact-fact F1 0.763 on 50 messages; exercise classification was correct on 95 of 95 videos from four held-out participants. The final presentation reports EAAQ MAE 8.95 and R-squared 0.192, below the project target. These results support further study with human review, not clinical use.

## Repository layout

- `data/` contains small samples, dataset notes, and the exercise catalog. Large source datasets are excluded from Git; see the dataset notes for download links.
- `codes/` contains the prototype, research scripts, and the two small inference models used by the webcam demo.
- `picture/` contains the final poster, extracted charts, and presentation result slides.
- `Final_Report.docx` and `Final_Report.pdf` are the final report files.

## Run the desktop prototype

Python 3.10 or newer is recommended. From the repository root, create an environment and install the prototype requirements:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r codes/prototype/requirements.txt
python codes/prototype/app.py
```

The intake and webcam demos can also be opened separately:

```powershell
python codes/prototype/goal_intake.py
python codes/prototype/live_exercise_score.py --camera 0
```

The webcam demo needs a working camera. It classifies wrist extension or hip flexion and displays an experimental EAAQ score estimate. The estimate has not met the project R² target and is not reliable movement feedback. The intake extractor produces draft phrases for human review; its holdout was small. See the report and `codes/prototype/README.md` for limitations.

## Data and reproduction

Large datasets are documented rather than committed to Git. See:

- [MedDialog](data/MedDialogs/README.md): source link and a small development sample; complete train and validation files are excluded.
- [MobiPhysio](data/MobiPhysio/README.md): source link and expected inputs for the saved exercise and EAAQ experiments.
- [REHAB24-6](data/REHAB24-6/README.md): academic research source and one small joint-array example.
- [MIMIC-III](data/MIMIC-III/README.md): credentialed source and an empty schema example. The original clinical files are excluded.

The reported model metrics are from the final project evaluation materials. The presentation reports EAAQ MAE 8.95 and R-squared 0.192; the bundled nested-search JSON records an earlier 8.97 and 0.189 result. The report notes this small version difference. Re-running the full training and evaluation requires the source datasets, annotations, and feature files described in the dataset notes. Download and use each source only under its own access terms.

## License and use

This repository does not assign a project-wide code license. Third-party datasets have their own access terms and licenses; see the individual dataset notes before downloading or redistributing data. This prototype is not clinically validated.
