import subprocess
import os

def extract_frames(video_path, output_folder):
    # Create the output folder if it doesn't exist
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # Extract the video name (without extension) to include in saved frame name
    video_name = os.path.splitext(os.path.basename(video_path))[0]

    # FFmpeg command to extract frames every 10 seconds
    cmd = [
        'ffmpeg', 
        '-i', video_path, 
        '-vf', 'fps=1/5', 
        os.path.join(output_folder, f'{video_name}_frame_at_%03ds.png')
    ]
    
    # Call the FFmpeg command using subprocess
    subprocess.call(cmd)

def process_all_videos_in_folder(folder_path, output_folder):
    # Walk through all subdirectories and files in the given folder
    for dirpath, dirnames, files in os.walk(folder_path):
        for file in files:
            # Check if the file is a video (by checking file extension, you can add more if needed)
            if file.endswith(('.mp4', '.avi', '.mkv', '.flv', '.mov')):
                video_path = os.path.join(dirpath, file)
                extract_frames(video_path, output_folder)

# Example usage
folder_path = r'G:\My Drive\XXXXXXXXXXX'
output_folder = r'F:\XXXXXXXXXX'
process_all_videos_in_folder(folder_path, output_folder)

