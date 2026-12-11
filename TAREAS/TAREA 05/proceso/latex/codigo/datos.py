class Letterbox:
    """Reduce sin deformar ni recortar; rellena con gris 128."""
    def __init__(self, size=64):
        self.size = size

    def __call__(self, image):
        image = ImageOps.exif_transpose(image).convert("RGB")
        return ImageOps.pad(
            image, (self.size, self.size), method=Image.Resampling.BILINEAR,
            color=(128, 128, 128), centering=(0.5, 0.5),
        )

class ImageLoader(datasets.ImageFolder):
    """ImageFolder compatible con ImageLoader(path=...) de la plantilla."""
    def __init__(self, path, image_size=64, transform=None):
        if transform is None:
            transform = transforms.Compose([Letterbox(image_size), transforms.ToTensor()])
        super().__init__(str(path), transform=transform)
        if self.classes != CLASSES:
            raise ValueError(f"Clases inesperadas: {self.classes}; se esperaba {CLASSES}")
