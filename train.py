import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, models, transforms


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    weights = models.MobileNet_V2_Weights.DEFAULT

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.6, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=(0.2, 1.3), contrast=0.3),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    train_data = datasets.ImageFolder("data", transform=train_transform)
    test_data = datasets.ImageFolder("data", transform=weights.transforms())
    classes = train_data.classes
    print(classes, len(train_data))

    train_size = int(len(train_data) * 0.8)
    test_size = len(train_data) - train_size
    sizes = [train_size, test_size]
    train_set, _ = random_split(train_data, sizes, generator=torch.Generator().manual_seed(42))
    _, test_set = random_split(test_data, sizes, generator=torch.Generator().manual_seed(42))

    train_loader = DataLoader(train_set, batch_size=32, shuffle=True, num_workers=4, persistent_workers=True)
    test_loader = DataLoader(test_set, batch_size=32, num_workers=2, persistent_workers=True)

    model = models.mobilenet_v2(weights=weights)
    for p in model.features.parameters():
        p.requires_grad = False
    for p in model.features[14:].parameters():
        p.requires_grad = True
    model.classifier[1] = nn.Linear(1280, len(classes))
    model = model.to(device)

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam([
        {"params": model.classifier.parameters(), "lr": 0.001},
        {"params": model.features[14:].parameters(), "lr": 0.0001},
    ])

    for epoch in range(10):
        model.train()
        model.features.eval()
        for photos, labels in train_loader:
            photos, labels = photos.to(device), labels.to(device)
            loss = loss_fn(model(photos), labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        model.eval()
        matrix = torch.zeros(len(classes), len(classes), dtype=torch.int)
        with torch.no_grad():
            for photos, labels in test_loader:
                preds = model(photos.to(device)).argmax(1).cpu()
                for label, pred in zip(labels, preds):
                    matrix[label, pred] += 1
        print(f"Tur {epoch + 1}: %{100 * matrix.trace().item() / test_size:.1f}")

    for i, name in enumerate(classes):
        print(f"{name}: %{100 * matrix[i, i].item() / matrix[i].sum().item():.1f}")

    print("Confusion matrix (satır: gerçek, sütun: tahmin)")
    print(" " * 10 + "".join(f"{name:>10}" for name in classes))
    for name, row in zip(classes, matrix.tolist()):
        print(f"{name:>10}" + "".join(f"{n:>10}" for n in row))

    torch.save({"model": model.state_dict(), "classes": classes}, "model.pt")


if __name__ == "__main__":
    main()
