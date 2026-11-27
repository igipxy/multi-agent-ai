"""Create the original Ultralocal icon; Pillow is only a build-time tool."""

from pathlib import Path
from PIL import Image, ImageDraw


def main() -> None:
    target = Path(__file__).resolve().parent / "assets"
    target.mkdir(parents=True, exist_ok=True)
    size = 512
    image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((12, 12, 500, 500), radius=116, fill="#14202b")
    draw.rounded_rectangle((27, 27, 485, 485), radius=100, outline="#355a5d", width=5)
    draw.polygon([(256, 78), (430, 256), (256, 434), (82, 256)], fill="#4ed5ae")
    draw.polygon([(256, 139), (370, 256), (256, 373), (142, 256)], fill="#14202b")
    draw.ellipse((218, 218, 294, 294), fill="#4ed5ae")
    image.save(target / "ultralocal.png")
    image.save(target / "ultralocal.ico", sizes=[(16, 16), (32, 32), (48, 48),
                                                 (64, 64), (128, 128), (256, 256)])


if __name__ == "__main__":
    main()
