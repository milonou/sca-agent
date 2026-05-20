from typing import Dict, Type

from trace_analyzer.attacks.attack_codes import AttackCode
from trace_analyzer.attacks.ml_attacks import RandomForestAttack, SVMAttack, CNNAttack, MLPAttack
from trace_analyzer.attacks.auto_ml_attacks import AutoRandomForestAttack, AutoSVMAttack, AutoMLPAttack, AutoCNNAttack
from trace_analyzer.attacks.stat_attacks import TVLAAttack
from trace_analyzer.attacks.power_attacks import SPAAttack, CPAAttack, DPAAttack
from trace_analyzer.attacks.remote_attacks import RemoteAttack


ATTACK_CLASS_REGISTRY: Dict[str, Type] = {
    AttackCode.ML_RF.value: RandomForestAttack,
    AttackCode.ML_SVM.value: SVMAttack,
    AttackCode.ML_CNN.value: CNNAttack,
    AttackCode.ML_MLP.value: MLPAttack,

    AttackCode.ML_RF_AUTO.value: AutoRandomForestAttack,
    AttackCode.ML_SVM_AUTO.value: AutoSVMAttack,
    AttackCode.ML_MLP_AUTO.value: AutoMLPAttack,
    AttackCode.ML_CNN_AUTO.value: AutoCNNAttack,

    AttackCode.STAT_TVLA.value: TVLAAttack,

    AttackCode.POWER_DPA.value: DPAAttack,
    AttackCode.POWER_CPA.value: CPAAttack,
    AttackCode.POWER_SPA.value: SPAAttack,

    AttackCode.REM_SCA.value: RemoteAttack,
} 