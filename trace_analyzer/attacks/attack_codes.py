from enum import Enum


class AttackCode(str, Enum):
    # ML
    ML_RF = 'SCA-ML-RF'
    ML_SVM = 'SCA-ML-SVM'
    ML_CNN = 'SCA-ML-CNN'
    ML_MLP = 'SCA-ML-MLP'

    # Auto-optimized ML
    ML_RF_AUTO = 'SCA-ML-RF-AUTO'
    ML_SVM_AUTO = 'SCA-ML-SVM-AUTO'
    ML_CNN_AUTO = 'SCA-ML-CNN-AUTO'
    ML_MLP_AUTO = 'SCA-ML-MLP-AUTO'

    # Statistical
    STAT_TVLA = 'SCA-STAT-TVLA'

    # Power
    POWER_SPA = 'SCA-POWER-SPA'
    POWER_CPA = 'SCA-POWER-CPA'
    POWER_DPA = 'SCA-POWER-DPA'

    # Remote
    REM_SCA = 'SCA-REM-SCA' 