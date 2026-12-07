from enum import IntEnum

class Species(IntEnum):
    Adelie      = 0
    Chinstrap   = 1
    Gentoo      = 2

CATEGORICAL = ['island', 'sex']
NUMERICAL   = ['bill_length_mm', 'bill_depth_mm', 'flipper_length_mm', 'body_mass_g']
MODELS_DIR  = 'models'
MODEL_NAMES = ['lr', 'svm', 'dt', 'knn']