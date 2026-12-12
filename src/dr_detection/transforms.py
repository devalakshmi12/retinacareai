from __future__ import annotations

from dr_detection.preprocessing import RetinaPreprocessConfig, RetinaPreprocessor


def build_transforms(image_size: int, train: bool, preprocess: bool = True):
    try:
        from torchvision import transforms
    except ImportError as exc:
        raise ImportError("Install torchvision before building training transforms.") from exc

    steps = []
    if preprocess:
        steps.append(RetinaPreprocessor(RetinaPreprocessConfig()))

    if train:
        aug_steps = [
            transforms.RandomResizedCrop(image_size, scale=(0.82, 1.0), ratio=(0.92, 1.08)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.16, contrast=0.16, saturation=0.10),
        ]
        if hasattr(transforms, "RandAugment"):
            aug_steps.append(transforms.RandAugment(num_ops=2, magnitude=7))
        aug_steps.extend(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                transforms.RandomErasing(p=0.18, scale=(0.015, 0.08), ratio=(0.4, 2.5)),
            ]
        )
        return transforms.Compose(steps + aug_steps)

    return transforms.Compose(
        steps
        +
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
