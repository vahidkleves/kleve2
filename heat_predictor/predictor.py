import warnings
from dataclasses import dataclass
from typing import List, Dict, Any, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")


CSV_COLUMNS = [
    "file_name",
    "Inner Surface Temperature",
    "Ambient Temperature",
    "Air Speed",
    "Area",
    "R conv",
    "R cond",
    "Layer abb",
    "Layer index",
    "Layer1 Name",
    "Layer1 Thickness",
    "Layer1 k calculated",
    "Layer2 Name",
    "Layer2 Thickness",
    "Layer2 k calculated",
    "Layer3 Name",
    "Layer3 Thickness",
    "Layer3 k calculated",
    "Layer4 Name",
    "Layer4 Thickness",
    "Layer4 k calculated",
    "Layer5 Name",
    "Layer5 Thickness",
    "Layer5 k calculated",
    "Ins. Surface Temp. C",
    "Energy Loss (W)",
    "Efficiency (%)",
]


LAYER_COUNT = 5


@dataclass
class LayerFeature:
    name: str
    thickness_mm: float
    k_w_mk: float


class MultiLayerHeatTransferPredictor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.ml_model: Optional[MLPRegressor] = None
        self.rf_model: Optional[RandomForestRegressor] = None
        self.training_history: Optional[Dict[str, Any]] = None

    # -----------------------------
    # Data loading and features
    # -----------------------------
    def _parse_row_layers(self, row: pd.Series) -> List[LayerFeature]:
        layers: List[LayerFeature] = []
        for i in range(1, LAYER_COUNT + 1):
            name = row.get(f"Layer{i} Name", "")
            thickness_raw = row.get(f"Layer{i} Thickness", "")
            k_raw = row.get(f"Layer{i} k calculated", "")

            if pd.isna(name) or str(name).strip() == "":
                continue

            try:
                # Attempt to extract numeric thickness in mm
                # thickness may come like "25" or "25 mm"
                thickness_str = str(thickness_raw).strip()
                thickness_val = float(
                    ''.join(ch for ch in thickness_str if ch in "0123456789.-")
                ) if thickness_str else 0.0
            except Exception:
                thickness_val = 0.0

            try:
                k_val = float(k_raw)
            except Exception:
                # if "N/A" or non-numeric, set 0
                k_val = 0.0

            layers.append(LayerFeature(name=str(name), thickness_mm=thickness_val, k_w_mk=k_val))
        return layers

    def _build_features_from_row(self, row: pd.Series) -> (List[float], float):
        # Base parameters
        inner_temp = self._to_float(row.get("Inner Surface Temperature", 0.0))
        ambient_temp = self._to_float(row.get("Ambient Temperature", 0.0))
        air_speed = self._to_float(row.get("Air Speed", 0.0))
        area = self._to_float(row.get("Area", 0.0))

        # Target: Insulation Surface Temperature (outer surface)
        target_temp = self._to_float(row.get("Ins. Surface Temp. C", np.nan))

        # Parse layers
        layers = self._parse_row_layers(row)

        # Build features
        features: List[float] = []
        # Normalize fundamentals with reasonable scales derived from domain bounds
        features.extend([
            inner_temp / 1000.0,   # up to ~1000 C
            ambient_temp / 100.0,  # up to ~100 C
            air_speed / 50.0,      # up to ~50 m/s
            area / 200.0,          # scale area
            len(layers) / LAYER_COUNT,
        ])

        # For each layer: encode name as categorical via hashing, include thickness and k
        for i in range(LAYER_COUNT):
            if i < len(layers):
                lf = layers[i]
                # Simple, stable hashing to [0,1]
                name_hash = (abs(hash(lf.name)) % 1000) / 1000.0
                features.extend([
                    lf.thickness_mm / 500.0,  # normalize up to 500 mm
                    lf.k_w_mk / 1.0,          # k typically in 0-1 W/mK
                    name_hash,
                ])
            else:
                features.extend([0.0, 0.0, 0.0])

        return features, target_temp

    @staticmethod
    def _to_float(value: Any) -> float:
        try:
            if pd.isna(value):
                return float('nan')
            if isinstance(value, (int, float, np.floating)):
                return float(value)
            s = str(value)
            # Remove non-numeric except . -
            cleaned = ''.join(ch for ch in s if ch in "0123456789.-")
            return float(cleaned) if cleaned not in ("", ".", "-", "-.", ".-") else float('nan')
        except Exception:
            return float('nan')

    def load_dataset(self, csv_path: str) -> pd.DataFrame:
        df = pd.read_csv(csv_path)
        # Keep only required columns if present; otherwise raise
        missing = [c for c in CSV_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"CSV missing required columns: {missing}")
        return df

    def dataframe_to_Xy(self, df: pd.DataFrame) -> (np.ndarray, np.ndarray):
        features: List[List[float]] = []
        targets: List[float] = []
        for _, row in df.iterrows():
            x, y = self._build_features_from_row(row)
            if np.isnan(y):
                # skip rows without target
                continue
            # also skip rows with any nan in features
            if any(np.isnan(v) for v in x):
                continue
            features.append(x)
            targets.append(y)

        if not features:
            raise ValueError("No valid rows found in CSV to build dataset.")

        X = np.asarray(features, dtype=float)
        y = np.asarray(targets, dtype=float)
        # Normalize target to similar scale as original code (divide by 800)
        y_norm = y / 1000.0  # scale to ~0-1; adjust to 1000C bound
        return X, y_norm

    # -----------------------------
    # Training
    # -----------------------------
    def train_models(self, csv_path: str, test_size: float = 0.2, random_state: int = 42) -> Dict[str, Any]:
        df = self.load_dataset(csv_path)
        X, y = self.dataframe_to_Xy(df)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )

        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        self.ml_model = MLPRegressor(
            hidden_layer_sizes=(128, 64, 32),
            activation='relu',
            solver='adam',
            alpha=0.001,
            batch_size=32,
            learning_rate_init=0.001,
            max_iter=600,
            random_state=random_state,
        )
        self.ml_model.fit(X_train_scaled, y_train)

        self.rf_model = RandomForestRegressor(
            n_estimators=200,
            max_depth=24,
            min_samples_split=4,
            min_samples_leaf=2,
            random_state=random_state,
            n_jobs=-1,
        )
        self.rf_model.fit(X_train_scaled, y_train)

        nn_pred = self.ml_model.predict(X_test_scaled)
        rf_pred = self.rf_model.predict(X_test_scaled)

        nn_mse = mean_squared_error(y_test, nn_pred)
        rf_mse = mean_squared_error(y_test, rf_pred)
        nn_r2 = r2_score(y_test, nn_pred)
        rf_r2 = r2_score(y_test, rf_pred)

        self.training_history = {
            'nn_mse': float(nn_mse),
            'rf_mse': float(rf_mse),
            'nn_r2': float(nn_r2),
            'rf_r2': float(rf_r2),
            'num_samples': int(X.shape[0])
        }
        return self.training_history

    # -----------------------------
    # Inference
    # -----------------------------
    def predict_surface_temperature(self, *, inner_temp: float, ambient_temp: float,
                                    air_speed: float, area: float,
                                    layers: List[Dict[str, Any]]) -> Dict[str, Any]:
        if self.ml_model is None or self.rf_model is None:
            raise ValueError("Models not trained. Call train_models(csv_path) first.")

        # Build a synthetic row-like dict to reuse feature builder
        row_dict: Dict[str, Any] = {
            "Inner Surface Temperature": inner_temp,
            "Ambient Temperature": ambient_temp,
            "Air Speed": air_speed,
            "Area": area,
            "Ins. Surface Temp. C": np.nan,  # unknown at inference time
        }

        for i in range(LAYER_COUNT):
            key_base = f"Layer{i+1}"
            if i < len(layers):
                li = layers[i]
                row_dict[f"{key_base} Name"] = li.get("name", f"Layer{i+1}")
                row_dict[f"{key_base} Thickness"] = li.get("thickness_mm", 0.0)
                row_dict[f"{key_base} k calculated"] = li.get("k_w_mk", 0.0)
            else:
                row_dict[f"{key_base} Name"] = ""
                row_dict[f"{key_base} Thickness"] = ""
                row_dict[f"{key_base} k calculated"] = ""

        features, _ = self._build_features_from_row(pd.Series(row_dict))
        features_scaled = self.scaler.transform([features])

        nn_prediction = float(self.ml_model.predict(features_scaled)[0] * 1000.0)
        rf_prediction = float(self.rf_model.predict(features_scaled)[0] * 1000.0)
        ensemble_prediction = (nn_prediction + rf_prediction) / 2.0

        return {
            'neural_network_prediction': nn_prediction,
            'random_forest_prediction': rf_prediction,
            'ensemble_prediction': ensemble_prediction,
        }