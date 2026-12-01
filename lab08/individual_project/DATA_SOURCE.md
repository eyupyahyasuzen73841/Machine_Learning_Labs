# Dataset Source and Documentation

## Project Information

- Project: AI-Based Traditional Turkish Food Recognition
- Application: Anatolia AI
- Student: Eyüp Yahya Süzen
- Student ID: 73841

## Dataset Information

- Dataset name: TurkishFoods-25 (TürkSofrası-25)
- Platform: Hugging Face
- Repository: yunusserhat/TurkishFoods-25
- Task: Image Classification
- Original images: 11,461
- Food categories: 25
- Declared license: Apache 2.0
- Access date: December 2, 2026

## Dataset Source

https://huggingface.co/datasets/yunusserhat/TurkishFoods-25

## Original Research Citation

Kayıkçı, Ş., Başol, Y., and Dörter, E. (2019).
Classification of Turkish Cuisine with Deep Learning
on Mobile Platform.

2019 4th International Conference on Computer
Science and Engineering (UBMK), IEEE, pp. 1–5.

## Dataset Splits

| Split | Original | Cleaned |
|---|---:|---:|
| Training | 9,168 | 9,078 |
| Validation | 1,146 | 1,143 |
| Test | 1,147 | 1,144 |
| Total | 11,461 | 11,365 |

## Dataset Preparation

The dataset was downloaded using the Hugging
Face datasets library.

The validation process identified:

- 0 invalid images
- 90 exact duplicate groups
- 23 cross-split duplicate groups
- 5 conflicting label groups

A total of 96 images were removed.

All 25 food categories were preserved.

The original dataset remains unchanged.
A separate cleaned dataset was created.

## Local Storage

The original dataset is stored in:

`data/turkishfoods25/`

The cleaned dataset is stored in:

`data/turkishfoods25_clean/`

Both directories are excluded from Git
using the project-specific .gitignore file.

## Dataset Reproduction

Run the following commands from the
individual_project directory:

```bash
python download_dataset.py
python validate_dataset.py
python clean_dataset.py
python data_pipeline.py
```

## License and Attribution

The Hugging Face dataset repository declares
the Apache 2.0 license.

The original authors are acknowledged according
to the citation provided by the dataset card.

Individual image copyright and redistribution
rights have not been independently verified.

The dataset is used for academic machine
learning experiments.

Original and cleaned image files are not
redistributed through this GitHub repository.

## Limitations

- Unequal class distributions
- Limited to 25 Turkish food categories
- Possible remaining near-duplicate images
- Potential label inconsistencies
- Generalization to external images remains
  to be evaluated

## Generated Documentation

- results/dataset_info.json
- results/data_validation.json
- results/duplicate_details.json
- results/cleaning_report.json
- results/removed_indices.json
- results/class_distribution.csv
- results/clean_class_distribution.csv
- results/preprocessing_config.json