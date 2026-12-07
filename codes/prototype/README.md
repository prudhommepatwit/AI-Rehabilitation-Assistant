# Rehabilitation Assistant prototype

Run from the repository root with `python codes/prototype/app.py`. The desktop demo opens a text intake window or a webcam movement window.

Install dependencies with `python -m pip install -r codes/prototype/requirements.txt`. OpenCV 4 is required for the HOG/SVM path. The movement demo uses `codes/models/exercise_hog_svm.xml` and `codes/models/eaaq_model_search.joblib`; camera access is required.

The intake component imports the rule-based fact extractor from `codes/analysis/fact_extraction.py`. It extracts phrase-level observations and explicit goals for review. It does not generate medical advice.

In the final presentation, exercise recognition was correct on 95/95 held-out videos from four participants (95% Wilson interval 96.1%-100%). The final presentation reports EAAQ MAE 8.95 and R-squared 0.192, below the project R-squared target of 0.50. The archived `codes/models/eaaq_model_search.json` records the earlier nested-search result (MAE 8.97, R-squared 0.189). Treat the small difference as a reporting-version discrepancy; the estimate remains experimental. The NLP extractor scored exact-fact F1 0.763 on 50 messages, with activity-limit recall 2/5. These results do not establish clinical readiness or real-world webcam performance.

Do not use the prototype for diagnosis, treatment selection, or exercise guidance. Review every extracted phrase; do not rely on the numeric score as movement feedback.
