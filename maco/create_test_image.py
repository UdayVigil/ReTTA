"""
Generate simple test images for ImageNet classes.
Usage: python3 create_test_image.py
Saves images to maco/test_images/
"""
from PIL import Image, ImageFilter, ImageDraw
import os

SAVE_DIR = os.path.join(os.path.dirname(__file__), "test_images")
os.makedirs(SAVE_DIR, exist_ok=True)


def blur(img, r=2):
    return img.filter(ImageFilter.GaussianBlur(radius=r))


def save(img, name):
    path = os.path.join(SAVE_DIR, f"{name}.png")
    blur(img).save(path)
    print(f"  Saved: {path}")
    return path


def make_golden_retriever():
    img = Image.new("RGB", (224, 224), (210, 180, 140))
    d = ImageDraw.Draw(img)
    d.ellipse([50, 90, 180, 190], fill=(200, 140, 50))   # body
    d.ellipse([75, 40, 155, 110], fill=(220, 160, 60))   # head
    d.ellipse([58, 38, 93, 92],   fill=(180, 110, 35))   # left ear
    d.ellipse([132, 38, 167, 92], fill=(180, 110, 35))   # right ear
    d.ellipse([90, 62, 106, 76],  fill=(30, 20, 10))     # left eye
    d.ellipse([119, 62, 135, 76], fill=(30, 20, 10))     # right eye
    d.ellipse([105, 83, 120, 93], fill=(50, 25, 15))     # nose
    d.rectangle([65, 178, 85, 218],  fill=(190, 130, 45))  # legs
    d.rectangle([100, 178, 120, 218], fill=(190, 130, 45))
    d.rectangle([130, 178, 150, 218], fill=(190, 130, 45))
    d.rectangle([160, 178, 180, 218], fill=(190, 130, 45))
    d.ellipse([168, 98, 212, 132], fill=(200, 140, 50))  # tail
    return save(img, "golden_retriever_207")


def make_tiger_cat():
    img = Image.new("RGB", (224, 224), (230, 220, 200))
    d = ImageDraw.Draw(img)
    d.ellipse([55, 85, 175, 185], fill=(200, 140, 60))   # body
    # stripes on body
    for x in range(70, 175, 18):
        d.rectangle([x, 90, x+6, 180], fill=(100, 60, 20))
    d.ellipse([78, 38, 152, 108], fill=(210, 150, 65))   # head
    d.polygon([(85,55),(75,25),(100,50)], fill=(210, 150, 65))  # left ear
    d.polygon([(140,55),(150,25),(125,50)], fill=(210, 150, 65)) # right ear
    d.ellipse([93, 60, 108, 74],  fill=(40, 25, 10))     # left eye
    d.ellipse([117, 60, 132, 74], fill=(40, 25, 10))     # right eye
    d.ellipse([107, 80, 118, 89], fill=(60, 30, 20))     # nose
    d.rectangle([70, 178, 88, 218],  fill=(190, 130, 50))
    d.rectangle([98, 178, 116, 218], fill=(190, 130, 50))
    d.rectangle([125, 178, 143, 218], fill=(190, 130, 50))
    d.rectangle([153, 178, 171, 218], fill=(190, 130, 50))
    return save(img, "tiger_cat_282")


def make_zebra():
    img = Image.new("RGB", (224, 224), (240, 240, 240))
    d = ImageDraw.Draw(img)
    d.ellipse([40, 80, 190, 185], fill=(240, 240, 240))  # body
    # black stripes
    for x in range(45, 190, 18):
        d.rectangle([x, 85, x+8, 180], fill=(20, 20, 20))
    d.ellipse([130, 30, 195, 100], fill=(240, 240, 240)) # head
    # head stripes
    for x in range(135, 190, 14):
        d.rectangle([x, 35, x+6, 95], fill=(20, 20, 20))
    d.ellipse([140, 38, 155, 52], fill=(20, 20, 20))     # eye
    d.rectangle([45, 178, 65, 222],  fill=(230, 230, 230))
    d.rectangle([80, 178, 100, 222], fill=(230, 230, 230))
    d.rectangle([115, 178, 135, 222], fill=(230, 230, 230))
    d.rectangle([150, 178, 170, 222], fill=(230, 230, 230))
    return save(img, "zebra_340")


def make_giant_panda():
    img = Image.new("RGB", (224, 224), (245, 245, 245))
    d = ImageDraw.Draw(img)
    d.ellipse([45, 85, 185, 195], fill=(245, 245, 245))  # body (white)
    d.ellipse([72, 35, 158, 115], fill=(245, 245, 245))  # head (white)
    d.ellipse([58, 42, 98, 82],   fill=(20, 20, 20))     # left eye patch
    d.ellipse([127, 42, 167, 82], fill=(20, 20, 20))     # right eye patch
    d.ellipse([88, 58, 103, 72],  fill=(245, 245, 245))  # left eye white
    d.ellipse([122, 58, 137, 72], fill=(245, 245, 245))  # right eye white
    d.ellipse([95, 64, 106, 73],  fill=(20, 20, 20))     # left pupil
    d.ellipse([119, 64, 130, 73], fill=(20, 20, 20))     # right pupil
    d.ellipse([55, 30, 85, 65],   fill=(20, 20, 20))     # left ear
    d.ellipse([140, 30, 170, 65], fill=(20, 20, 20))     # right ear
    d.ellipse([106, 82, 119, 93], fill=(30, 20, 20))     # nose
    d.rectangle([65, 183, 88, 222],  fill=(20, 20, 20))  # legs (black)
    d.rectangle([100, 183, 123, 222], fill=(20, 20, 20))
    d.rectangle([128, 183, 151, 222], fill=(20, 20, 20))
    d.rectangle([160, 183, 183, 222], fill=(20, 20, 20))
    return save(img, "giant_panda_388")


def make_toucan():
    img = Image.new("RGB", (224, 224), (100, 160, 200))  # sky blue bg
    d = ImageDraw.Draw(img)
    d.ellipse([70, 70, 160, 165], fill=(20, 20, 20))     # body (black)
    d.ellipse([80, 55, 150, 115], fill=(20, 20, 20))     # head
    d.ellipse([100, 65, 118, 82], fill=(245, 245, 245))  # eye white
    d.ellipse([105, 68, 115, 78], fill=(20, 20, 20))     # pupil
    # big colorful bill
    d.polygon([(140,70),(210,90),(210,105),(140,100)], fill=(255, 180, 0))  # yellow
    d.polygon([(140,85),(210,90),(210,98),(140,90)],   fill=(255, 80, 0))   # orange stripe
    d.ellipse([68, 120, 165, 175], fill=(255, 200, 50)) # chest (yellow)
    d.rectangle([90, 165, 108, 210],  fill=(20, 20, 20))
    d.rectangle([118, 165, 136, 210], fill=(20, 20, 20))
    return save(img, "toucan_96")


if __name__ == "__main__":
    print("Generating test images for all classes...\n")
    make_golden_retriever()
    make_tiger_cat()
    make_zebra()
    make_giant_panda()
    make_toucan()
    print(f"\nAll images saved in: {SAVE_DIR}")
    print("\nRun visualization:")
    print("  CUDA_VISIBLE_DEVICES=2 python visualize.py --input_image test_images/golden_retriever_207.png")
    print("  CUDA_VISIBLE_DEVICES=2 python visualize.py --input_image test_images/zebra_340.png")
