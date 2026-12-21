import os
import shutil
import requests
from PIL import Image, ImageFilter

TEST_DIR = r"D:\Nivedha\temp\testpics"

if not os.path.exists(TEST_DIR):
    os.makedirs(TEST_DIR)

# Public high-res sample image URLs
SAMPLE_URLS = {
    "cat_original.jpg": "https://images.unsplash.com/photo-1514888286974-6c03e2ca1dba?w=800",
    "mountain_original.jpg": "https://images.unsplash.com/photo-1464822759023-fed622ff2c3b?w=800",
    "city_original.jpg": "https://images.unsplash.com/photo-1477959858617-67f30ac4fe78?w=800"
}

print("Downloading real test photos...")

# 1. Download base images
for filename, url in SAMPLE_URLS.items():
    path = os.path.join(TEST_DIR, filename)
    img_data = requests.get(url).content
    with open(path, 'wb') as handler:
        handler.write(img_data)
    print(f"Downloaded: {filename}")

# 2. Exact Duplicate (Cat)
shutil.copy2(
    os.path.join(TEST_DIR, "cat_original.jpg"), 
    os.path.join(TEST_DIR, "cat_duplicate.jpg")
)
print("Created: cat_duplicate.jpg")

# 3. Similar / Resized (Mountain)
mountain_path = os.path.join(TEST_DIR, "mountain_original.jpg")
img_m = Image.open(mountain_path)
img_m.resize((400, 250)).save(os.path.join(TEST_DIR, "mountain_resized_similar.jpg"))
print("Created: mountain_resized_similar.jpg")

# 4. Blurry Image (City)
city_path = os.path.join(TEST_DIR, "city_original.jpg")
img_c = Image.open(city_path)
img_c.filter(ImageFilter.GaussianBlur(radius=8)).save(os.path.join(TEST_DIR, "city_blurry.jpg"))
print("Created: city_blurry.jpg")

# 5. Non-Image file
with open(os.path.join(TEST_DIR, "notes.txt"), "w") as f:
    f.write("Skip me!")

print("\nDone! Check your folder now—you'll see actual photos!")