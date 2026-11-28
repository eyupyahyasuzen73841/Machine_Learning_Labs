import torch
import torch.nn as nn


class TeacherCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU()
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 7 * 7, 144),
            nn.ReLU(),
            nn.Linear(144, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


class StudentCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 60),
            nn.ReLU(),
            nn.Linear(60, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    teacher = TeacherCNN()
    student = StudentCNN()

    dummy_input = torch.randn(1, 1, 28, 28)

    print("Teacher parameters:", count_parameters(teacher))
    print("Student parameters:", count_parameters(student))

    print("Teacher output shape:", teacher(dummy_input).shape)
    print("Student output shape:", student(dummy_input).shape)

    print("Model validation completed successfully.")