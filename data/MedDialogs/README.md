# MedDialog

The project used MedDialog English dialogue data for NLP development. The source dataset is available from [OpenMed MedDialog](https://huggingface.co/datasets/OpenMed/MedDialog); the original paper describes the larger English and Chinese collections ([Zeng et al., 2020](https://aclanthology.org/2020.emnlp-main.743/)). The repository includes a small development sample and summary files. Full `train.json` and `validation.json` are large and are ignored by Git.

Place downloaded full splits in this folder as `train.json` and `validation.json` before running corpus-wide analysis. The report's 50-message labeled holdout is a project evaluation sample, not a population estimate. Text from this corpus is not clinical advice.
