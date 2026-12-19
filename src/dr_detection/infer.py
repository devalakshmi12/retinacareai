from __future__ import annotations

import argparse
import json
from pathlib import Path

from dr_detection.config import load_config
from dr_detection.models import create_model
from dr_detection.quality import QualityThresholds, analyze_fundus_quality, crop_to_retina, load_rgb_image
from dr_detection.transforms import build_transforms


CLASS_NAMES = {
    0: "No DR",
    1: "Mild",
    2: "Moderate",
    3: "Severe",
    4: "Proliferative DR",
}


def predict_image(config_path: str | Path, checkpoint_path: str | Path, image_path: str | Path) -> dict:
    import torch
    from PIL import Image

    cfg = load_config(config_path)
    thresholds = QualityThresholds(**cfg.quality.__dict__)
    quality = analyze_fundus_quality(image_path, thresholds)
    if not quality.accepted:
        return {"accepted": False, "quality": quality.as_dict(), "prediction": None}

    rgb = crop_to_retina(load_rgb_image(image_path))
    image = Image.fromarray(rgb)
    transform = build_transforms(cfg.train.image_size, train=False)
    tensor = transform(image).unsqueeze(0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint["model_state"] if isinstance(checkpoint, dict) and "model_state" in checkpoint else checkpoint

    if any(k.startswith("features.") for k in state_dict.keys()):
        import torch.nn as nn
        from torchvision import models as tv_models
        if "b3" in cfg.model.name.lower():
            model = tv_models.efficientnet_b3(weights=None)
        else:
            model = tv_models.efficientnet_b0(weights=None)
        in_features = model.classifier[-1].in_features
        model.classifier = nn.Sequential(nn.Dropout(0.25), nn.Linear(in_features, cfg.data.num_classes))
    else:
        model = create_model(cfg.model.name, cfg.data.num_classes, pretrained=False, drop_rate=cfg.model.drop_rate)

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    with torch.no_grad():
        probs = torch.softmax(model(tensor.to(device)), dim=1).cpu().numpy()[0]
    pred = int(probs.argmax())
    return {
        "accepted": True,
        "quality": quality.as_dict(),
        "prediction": {
            "class_id": pred,
            "class_name": CLASS_NAMES.get(pred, str(pred)),
            "probabilities": {CLASS_NAMES.get(i, str(i)): float(p) for i, p in enumerate(probs)},
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/efficientnet_b0.json")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
    args = parser.parse_args()
    print(json.dumps(predict_image(args.config, args.checkpoint, args.image), indent=2))


if __name__ == "__main__":
    main()
