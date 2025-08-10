import argparse
from typing import List, Dict, Any

from predictor import MultiLayerHeatTransferPredictor


def main():
    parser = argparse.ArgumentParser(description="Train heat transfer predictor on CSV and demo predict")
    parser.add_argument("csv", help="Path to insulation_data.csv exported from HTML extractor")
    parser.add_argument("--demo", action="store_true", help="Run a demo prediction after training")
    args = parser.parse_args()

    predictor = MultiLayerHeatTransferPredictor()
    history = predictor.train_models(args.csv)

    print(f"Neural Network - MSE: {history['nn_mse']:.6f}, R2: {history['nn_r2']:.4f}")
    print(f"Random Forest - MSE: {history['rf_mse']:.6f}, R2: {history['rf_r2']:.4f}")

    if args.demo:
        demo_layers: List[Dict[str, Any]] = [
            {"name": "Cerablanket", "thickness_mm": 25, "k_w_mk": 0.1},
            {"name": "Silika Needled Mat", "thickness_mm": 12, "k_w_mk": 0.12},
        ]
        pred = predictor.predict_surface_temperature(
            inner_temp=400,
            ambient_temp=25,
            air_speed=2.0,
            area=10.0,
            layers=demo_layers,
        )
        print("Demo predictions (surface temperature in C):")
        print(pred)


if __name__ == "__main__":
    main()