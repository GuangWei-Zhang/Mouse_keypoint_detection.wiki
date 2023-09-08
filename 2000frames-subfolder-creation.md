Too much images in a single folder would dramatically slow down the labelme. Here is the code to copy every 2000 images into a subfolder for speedy check of the annotation. 

```python
import os
import shutil

def batch_move_files(source_folder):
    png_files = [f for f in os.listdir(source_folder) if f.endswith('.png')]
    counter = 1
    folder_count = 1

    # If you want the subfolders to have a specific prefix, you can adjust here.
    subfolder_prefix = 'batch_'

    for png_file in png_files:
        # Create new folder for every 2000 files
        if counter % 2000 == 1:
            current_subfolder = os.path.join(source_folder, f"{subfolder_prefix}{folder_count}")
            if not os.path.exists(current_subfolder):
                os.mkdir(current_subfolder)
            folder_count += 1

        json_file = png_file.replace('.png', '.json')
        shutil.copy(os.path.join(source_folder, png_file), os.path.join(current_subfolder, png_file))
        shutil.copy(os.path.join(source_folder, json_file), os.path.join(current_subfolder, json_file))
        
        counter += 1

if __name__ == "__main__":
    source_folder = r"F:\Frames" # Replace with your folder path
    batch_move_files(source_folder)
```