import os
from PIL import Image

def main():
    # Source and destination directories
    source_dir = r"D:\Thermal_Project\dataset\data\Desert"
    dest_dir = r"D:\Thermal_Project\dataset\data\Grey Scale Desert"

    # Create destination directory if it doesn't exist
    if not os.path.exists(dest_dir):
        os.makedirs(dest_dir)
        print(f"Created directory: {dest_dir}")

    # Ensure source directory exists
    if not os.path.exists(source_dir):
        print(f"Error: Source directory {source_dir} does not exist.")
        return

    # Get all image files in the source directory
    files = os.listdir(source_dir)
    image_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff')
    image_files = [f for f in files if f.lower().endswith(image_extensions)]

    print(f"Found {len(image_files)} images to convert in {source_dir}")

    count = 0
    for filename in image_files:
        source_path = os.path.join(source_dir, filename)
        dest_path = os.path.join(dest_dir, filename)
        
        try:
            # Open image, convert to grayscale ('L' mode), and save
            with Image.open(source_path) as img:
                gray_img = img.convert('L')
                gray_img.save(dest_path)
                count += 1
                
                # Print progress every 50 images
                if count % 50 == 0:
                    print(f"Converted {count}/{len(image_files)} images...")
                    
        except Exception as e:
            print(f"Error converting {filename}: {e}")

    print(f"Done! Successfully converted {count} images and saved them to {dest_dir}")

if __name__ == "__main__":
    main()
