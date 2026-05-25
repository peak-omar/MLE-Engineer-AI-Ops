from datetime import datetime
from typing import List, Tuple, Union

import numpy as np
import pandas as pd
import xgboost as xgb


TOP_10_FEATURES = [
    "OPERA_Latin American Wings",
    "MES_7",
    "MES_10",
    "OPERA_Grupo LATAM",
    "MES_12",
    "TIPOVUELO_I",
    "MES_4",
    "MES_11",
    "OPERA_Sky Airline",
    "OPERA_Copa Air",
]

THRESHOLD_IN_MINUTES = 15


def _get_min_diff(row):
    fecha_o = datetime.strptime(row["Fecha-O"], "%Y-%m-%d %H:%M:%S")
    fecha_i = datetime.strptime(row["Fecha-I"], "%Y-%m-%d %H:%M:%S")
    return (fecha_o - fecha_i).total_seconds() / 60


class DelayModel:

    def __init__(self):
        self._model = None

    def preprocess(
        self,
        data: pd.DataFrame,
        target_column: str = None,
    ) -> Union[Tuple[pd.DataFrame, pd.DataFrame], pd.DataFrame]:
        features = pd.concat([
            pd.get_dummies(data["OPERA"], prefix="OPERA"),
            pd.get_dummies(data["TIPOVUELO"], prefix="TIPOVUELO"),
            pd.get_dummies(data["MES"], prefix="MES"),
        ], axis=1)

        features = features.reindex(columns=TOP_10_FEATURES, fill_value=0).astype("uint8")

        if target_column is None:
            return features

        if target_column not in data.columns:
            min_diff = data.apply(_get_min_diff, axis=1)
            target = pd.DataFrame(
                {target_column: np.where(min_diff > THRESHOLD_IN_MINUTES, 1, 0)},
                index=data.index,
            )
        else:
            target = data[[target_column]].copy()

        return features, target

    def fit(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        y = target.iloc[:, 0].astype(int)
        n_y0 = (y == 0).sum()
        n_y1 = (y == 1).sum()
        scale = n_y0 / n_y1 if n_y1 else 1

        self._model = xgb.XGBClassifier(
            random_state=1,
            learning_rate=0.01,
            scale_pos_weight=scale,
        )
        self._model.fit(features, y)

    def predict(self, features: pd.DataFrame) -> List[int]:
        if self._model is None:
            return [0] * len(features)
        return [int(p) for p in self._model.predict(features)]
