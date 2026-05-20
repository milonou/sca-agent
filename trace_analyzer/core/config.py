import logging
import sys

# Configuration constants
PATHS = {
    'DEFAULT_PATHS': {
        'DATASETS': 'io/inputs/datasets',
        'MODELS': 'io/inputs/models',
        'FEATURES': 'io/inputs/features',
        'REPORTS': 'io/outputs/reports',
        'ATTACKS': 'io/inputs/attacks'
    },
    'DEFAULT_CONFIG_JSON': 'attack_config.json',
    'TEMPLATE_JSON': 'template.json',
    'H5_SCHEMA_TEMPLATE': 'utils/converters/h5_templates/sca_universal_format_v1.json'
}

# UI Configuration
UI = {
    'BUTTON_WIDTH': '100px',
    'LAYOUT_WIDTH': '50%',
    'LOAD_VARS_BUTTON_WIDTH': '150px',
    'BUTTON_STYLES': {
        'BACK': 'warning',
        'NEXT': 'primary',
        'LOAD_VARS': 'info'
    },
    'CONFIG_METHOD': {
        'OPTIONS': ['Default Configuration', 'Custom Configuration'],
        'DEFAULT': 'Default Configuration'
    }
}

FIXED_LABEL = 0
RANDOM_LABEL = 1

# Default Values
DEFAULTS = {
    'ASSESSED_SYSTEM': {
        'HW_PLATFORM': 'Xilinx Kintex-7',
        'SW_VERSION': '1.0',
        'OS': 'Linux',
        'ALGORITHM': 'ECC Binary Edwards',
        'PERFORMED_FUNCTIONAL_VERIFICATION': False
    },
    'PROJECT_INFO': {
        'PROJECT_ID': '684293a532c9a4250ace9518',
        'COMPONENT_ID': '15',
        'TOOL_ID': 'SE-1',
        'LAYER': 'DEVICE'
    },
    'LAYER_OPTIONS': ['DEVICE', 'NETWORK', 'COGNITIVE', 'APPLICATION'],
    'MITIGATIONS': {
        'TYPE': 'None',
        'DESCRIPTION': 'No mitigations applied.'
    }
}

# SECOPERA Configuration
SECOPERA = {
    'BASE_URL': 'https://secopera.itml.space/api/tools/results'
}

# Attack Configuration
ATTACKS = {
    'ML_ATTACK_CODES': [
        'SCA-ML-RF',
        'SCA-ML-SVM',
        'SCA-ML-CNN',
        'SCA-ML-MLP'
    ],
    'AUTO_OPTIMIZED_ML_ATTACK_CODES': [
        'SCA-ML-RF-AUTO',
        'SCA-ML-SVM-AUTO',
        'SCA-ML-CNN-AUTO',
        'SCA-ML-MLP-AUTO'
    ],
    'TVLA_CODE': 'SCA-STAT-TVLA',
    'SETTINGS': {
        'SCA-STAT-TVLA': {
            'threshold': 4.5,
            "alpha": 0.05,
            "use_bonferroni": True,
        },
        'SCA-ML-CNN': {
            'layers': 3,
            'filters': [32, 64, 128],
            'kernel_size': 3,
            'epochs': 50,
            'batch_size': 32,
            'learning_rate': 0.001,
            'retrain': False
        },
        'SCA-POWER-DPA': {
            'difference_threshold': 0.5,
            'num_traces': 1000
        },
        'SCA-POWER-SPA': {
            'std_dev_threshold': 3.0
        },
        'SCA-POWER-CPA': {
            'correlation_threshold': 0.4,
            'num_traces': 5000
        },
        'SCA-ML-RF': {
            'n_estimators': 100,
            'max_depth': 10,
            'random_state': 0, 
            'retrain': False,
            # Cross-validation sweep defaults for Random Forest (used in training)
            'cv_trees_start': 10,
            'cv_trees_stop': 110,  # exclusive, i.e., 10..100
            'cv_trees_step': 10
        },
        'SCA-STAT-CPA': {
            "num_traces": 5000,
            "hypothesis": "hamming_weight"
        },
        'SCA-ML-SVM': {
            "kernel": "rbf",
            "C": 1.0,
            "gamma": "scale",
            'retrain': False
        },
        'SCA-ML-MLP': {
            "hidden_layers": [
                64,
                64
            ],
            "activation": "relu",
            "solver": "adam",
            "max_iter": 200,
            "learning_rate": "constant",
            "learning_rate_init": 0.001,
            "alpha": 0.0001,
            # Convergence defaults
            "early_stopping": True,
            "n_iter_no_change": 10,
            "tol": 0.0001,
            "validation_fraction": 0.1,
            "random_state": 42,
            'retrain': False
        },
        'SCA-ML-RF-AUTO': {
            'optimization_method': 'random_search',
            'cv_folds': 5,
            'scoring_metric': 'accuracy',
            'max_iter': 100,
            'random_state': 42,
            'retrain': True
        },
        'SCA-ML-SVM-AUTO': {
            'optimization_method': 'random_search',
            'cv_folds': 5,
            'scoring_metric': 'accuracy',
            'max_iter': 80,
            'random_state': 42,
            'retrain': True
        },
        'SCA-ML-CNN-AUTO': {
            'optimization_method': 'random_search',
            'cv_folds': 3,
            'scoring_metric': 'accuracy',
            'max_iter': 30,
            'random_state': 42,
            'retrain': True
        },
        'SCA-ML-MLP-AUTO': {
            'optimization_method': 'random_search',
            'cv_folds': 5,
            'scoring_metric': 'accuracy',
            'max_iter': 60,
            'random_state': 42,
            'retrain': True
        },
    },
    'AUTO_PRESETS': {
        'SCA-ML-RF-AUTO': {
            'PRESETS': {
                'Quick': {
                    'n_estimators': [50, 100],
                    'max_depth': [5, 10, None],
                    'min_samples_split': [2, 5],
                    'min_samples_leaf': [1, 2],
                    'max_features': ['sqrt', 'log2'],
                    'bootstrap': [True],
                    'cv_folds': 3,
                    'max_iter': 20,
                    'optimization_method': 'random_search',
                },
                'Thorough': {
                    'n_estimators': [50, 100, 200, 300],
                    'max_depth': [5, 10, 15, 20, None],
                    'min_samples_split': [2, 5, 10],
                    'min_samples_leaf': [1, 2, 4],
                    'max_features': ['sqrt', 'log2', None],
                    'bootstrap': [True, False],
                    'cv_folds': 5,
                    'max_iter': 60,
                    'optimization_method': 'grid_search',
                },
                'Default': {
                    'n_estimators': [50, 100, 200],
                    'max_depth': [5, 10, 15, None],
                    'min_samples_split': [2, 5, 10],
                    'min_samples_leaf': [1, 2, 4],
                    'max_features': ['sqrt', 'log2'],
                    'bootstrap': [True, False],
                    'cv_folds': 5,
                    'max_iter': 40,
                    'optimization_method': 'random_search',
                },
            },
            'DEFAULT_GRID': {
                'n_estimators': [100],
                'max_depth': [None],
                'min_samples_split': [2],
                'min_samples_leaf': [1],
                'max_features': ['sqrt'],
                'bootstrap': [True],
                'random_state': 42,
            },
        },
        'SCA-ML-SVM-AUTO': {
            'PRESETS': {
                'Quick': {
                    'kernel_options': ['rbf', 'linear'],
                    'C_range': [0.1, 1.0],
                    'gamma_options': ['scale', 0.01],
                    'degree_range': [2, 3],
                    'class_weight_options': [None],
                    'cv_folds': 3,
                    'max_iter': 20,
                    'optimization_method': 'random_search',
                },
                'Thorough': {
                    'kernel_options': ['rbf', 'linear', 'poly', 'sigmoid'],
                    'C_range': [0.01, 0.1, 1.0, 10.0, 100.0],
                    'gamma_options': ['scale', 'auto', 0.001, 0.01, 0.1, 1.0],
                    'degree_range': [2, 3, 4, 5],
                    'class_weight_options': [None, 'balanced'],
                    'cv_folds': 5,
                    'max_iter': 60,
                    'optimization_method': 'grid_search',
                },
                'Default': {
                    'kernel_options': ['rbf', 'linear'],
                    'C_range': [0.1, 1.0, 10.0],
                    'gamma_options': ['scale', 0.01, 0.1],
                    'degree_range': [2, 3, 4],
                    'class_weight_options': [None, 'balanced'],
                    'cv_folds': 5,
                    'max_iter': 40,
                    'optimization_method': 'random_search',
                },
            },
            'DEFAULT_GRID': {
                'kernel_options': ['rbf'],
                'C_range': [1.0],
                'gamma_options': ['scale'],
                'degree_range': [3],
                'class_weight_options': [None],
                'random_state': 42,
            },
        },
        'SCA-ML-MLP-AUTO': {
            'PRESETS': {
                'Quick': {
                    'hidden_layers_options': [[50], [100]],
                    'activation_options': ['relu'],
                    'solver_options': ['adam'],
                    'alpha_range': [0.0001],
                    'learning_rate_options': ['constant'],
                    'learning_rate_init_range': [0.001],
                    'max_iter_options': [300, 500],
                    'cv_folds': 3,
                    'max_iter': 20,
                    'optimization_method': 'random_search',
                },
                'Thorough': {
                    'hidden_layers_options': [[64, 64], [128, 64], [256, 128, 64]],
                    'activation_options': ['relu', 'tanh', 'logistic'],
                    'solver_options': ['adam', 'sgd'],
                    'alpha_range': [1e-5, 1e-4, 1e-3, 1e-2],
                    'learning_rate_options': ['constant', 'invscaling', 'adaptive'],
                    'learning_rate_init_range': [0.0001, 0.001, 0.01],
                    'max_iter_options': [500, 1000],
                    'cv_folds': 5,
                    'max_iter': 60,
                    'optimization_method': 'grid_search',
                },
                'Default': {
                    'hidden_layers_options': [[50], [100], [64, 64], [128, 64]],
                    'activation_options': ['relu', 'tanh'],
                    'solver_options': ['adam'],
                    'alpha_range': [0.0001, 0.001],
                    'learning_rate_options': ['constant', 'adaptive'],
                    'learning_rate_init_range': [0.0001, 0.001],
                    'max_iter_options': [500, 1000],
                    'cv_folds': 5,
                    'max_iter': 40,
                    'optimization_method': 'random_search',
                },
            },
            'DEFAULT_GRID': {
                'hidden_layers_options': [[100]],
                'activation_options': ['relu'],
                'solver_options': ['adam'],
                'alpha_range': [0.0001],
                'learning_rate_options': ['constant'],
                'learning_rate_init_range': [0.001],
                'max_iter_options': [500],
                'random_state': 42,
            },
        },
    },
    'UI_PRESETS': {
        'SCA-ML-RF-AUTO': {
            'options': [
                ('Quick (fast, lower accuracy)', 'Quick'), 
                ('Default (balanced)', 'Default'), 
                ('Thorough (slow, higher accuracy)', 'Thorough')
            ],
            'default': 'Default'
        },
        'SCA-ML-SVM-AUTO': {
            'options': [
                ('Quick (fast)', 'Quick'), 
                ('Balanced', 'Balanced'), 
                ('Thorough (slow)', 'Thorough')
            ],
            'default': 'Balanced'
        },
        'SCA-ML-MLP-AUTO': {
            'options': [
                ('Quick (fast)', 'Quick'), 
                ('Balanced', 'Balanced'), 
                ('Thorough (slow)', 'Thorough')
            ],
            'default': 'Balanced'
        },
        'SCA-ML-CNN-AUTO': {
            'options': [
                ('Quick (few trials)', 'Quick'), 
                ('Balanced', 'Balanced'), 
                ('Thorough (more trials)', 'Thorough')
            ],
            'default': 'Balanced'
        }
    }
}

# Logging Configuration
LOGGING = {
    'VERSION': 1,
    'FORMAT': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    'LEVEL': logging.INFO,
    'HANDLERS': {
        'console': {
            'class': 'logging.StreamHandler',
            'stream': sys.stderr,
            'formatter': 'standard'
        }
    },
    'FORMATTERS': {
        'standard': {
            'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        }
    }
} 