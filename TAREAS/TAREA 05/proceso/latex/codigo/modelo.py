class SimpleCNN(ImageClassificationBase):
    """Arquitectura de la plantilla: dos convoluciones y dos capas densas."""
    def __init__(self, num_classes=3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(32 * 16 * 16, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        if x.shape[1:] != (3, 64, 64):
            raise ValueError(f"Se esperaba (N,3,64,64); recibido {tuple(x.shape)}")
        return self.classifier(torch.flatten(self.features(x), 1))
