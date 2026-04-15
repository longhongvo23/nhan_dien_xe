import os
import cv2
import tkinter as tk
from tkinter import filedialog, ttk
from ultralytics import YOLO
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction
import numpy as np
from PIL import Image, ImageTk
import threading
import torch

class VideoProcessorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Video Processing App")
        self.root.geometry("2000x1200")
        self.root.resizable(False, False)
        
        # Create main container
        self.main_container = ttk.Frame(root, padding="10")
        self.main_container.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        self.main_container.columnconfigure(1, weight=0)
        self.main_container.rowconfigure(0, weight=0)
        
        # Left panel for controls
        self.left_panel = ttk.LabelFrame(self.main_container, text="Controls", padding="10")
        self.left_panel.grid(row=0, column=0, sticky=(tk.N), padx=(0, 10))
        
        # Video selection
        self.select_btn = ttk.Button(self.left_panel, text="Select Video", command=self.select_video, width=20)
        self.select_btn.grid(row=0, column=0, pady=5, sticky=tk.W)
        
        self.video_path_label = ttk.Label(self.left_panel, text="No video selected", wraplength=200)
        self.video_path_label.grid(row=1, column=0, pady=5, sticky=tk.W)
        
        # Process button
        self.process_btn = ttk.Button(self.left_panel, text="Process Video", command=self.start_processing, width=20)
        self.process_btn.grid(row=2, column=0, pady=5, sticky=tk.W)
        
        # Play result button
        self.play_btn = ttk.Button(self.left_panel, text="Play Result", command=self.play_result, width=20)
        self.play_btn.grid(row=3, column=0, pady=5, sticky=tk.W)
        self.play_btn.state(['disabled'])
        
        # Right panel for video display (fixed size 1920x1080)
        self.right_panel = ttk.LabelFrame(self.main_container, text="Video Display", padding="10")
        self.right_panel.grid(row=0, column=1, sticky=(tk.N))
        self.right_panel.config(width=1920+20, height=1080+20)
        self.right_panel.grid_propagate(False)
        
        # Video display (fixed size)
        self.video_label = ttk.Label(self.right_panel)
        self.video_label.place(x=0, y=0, width=1920, height=1080)
        
        # Bottom panel for progress and status
        self.bottom_panel = ttk.Frame(self.main_container, padding="10")
        self.bottom_panel.grid(row=1, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(10, 0))
        
        # Progress frame
        self.progress_frame = ttk.LabelFrame(self.bottom_panel, text="Processing Progress", padding="5")
        self.progress_frame.grid(row=0, column=0, sticky=(tk.W, tk.E))
        
        # Progress bar
        self.progress = ttk.Progressbar(self.progress_frame, length=600, mode='determinate')
        self.progress.grid(row=0, column=0, padx=5, pady=5)
        
        # Progress percentage label
        self.progress_label = ttk.Label(self.progress_frame, text="0%")
        self.progress_label.grid(row=0, column=1, padx=5)
        
        # Status label
        self.status_label = ttk.Label(self.bottom_panel, text="")
        self.status_label.grid(row=1, column=0, pady=5)
        
        # Initialize variables
        self.video_path = None
        self.output_path = None
        self.cap = None
        self.is_playing = False
        self.total_frames = 0
        self.processed_frames = 0

    def select_video(self):
        self.video_path = filedialog.askopenfilename(
            title="Select video file",
            filetypes=[("Video files", "*.mp4 *.avi *.mov")]
        )
        if self.video_path:
            self.video_path_label.config(text=os.path.basename(self.video_path))
            self.process_btn.state(['!disabled'])
            self.play_btn.state(['disabled'])
            # Reset progress
            self.progress['value'] = 0
            self.progress_label.config(text="0%")
            self.status_label.config(text="")

    def start_processing(self):
        if not self.video_path:
            return
            
        self.process_btn.state(['disabled'])
        self.select_btn.state(['disabled'])
        self.status_label.config(text="Processing video...")
        
        # Create output directory if it doesn't exist
        os.makedirs("output", exist_ok=True)
        self.output_path = os.path.join("output", f"processed_{os.path.basename(self.video_path)}")
        
        # Get total frames for progress calculation
        cap = cv2.VideoCapture(self.video_path)
        self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        self.processed_frames = 0
        
        # Start processing in a separate thread
        thread = threading.Thread(target=self.process_video)
        thread.start()

    def update_progress(self):
        if self.total_frames > 0:
            progress = (self.processed_frames / self.total_frames) * 100
            self.progress['value'] = progress
            self.progress_label.config(text=f"{int(progress)}%")

    def process_video(self):
        try:
            # Load YOLO model
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            model = YOLO("runs/detect/train2/weights/best.pt")
            model.to(device)
            
            # Create SAHI detection model
            detection_model = AutoDetectionModel.from_pretrained(
                model_type='ultralytics',
                model_path="runs/detect/train2/weights/best.pt",
                confidence_threshold=0.35,
                device="cuda:0" if model.device.type == "cuda" else "cpu"
            )

            # Open video
            cap = cv2.VideoCapture(self.video_path)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = int(cap.get(cv2.CAP_PROP_FPS))
            
            # Create video writer
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(self.output_path, fourcc, fps, (width, height))

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                # Get predictions using SAHI
                result = get_sliced_prediction(
                    image=frame,
                    detection_model=detection_model,
                    slice_height=408,
                    slice_width=408,
                    overlap_height_ratio=0.2,
                    overlap_width_ratio=0.2
                )

                # Draw predictions on frame
                for pred in result.object_prediction_list:
                    box = pred.bbox.to_xyxy()
                    x1, y1, x2, y2 = map(int, box)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, f"{pred.category.name} {pred.score.value:.2f}",
                               (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                # Write frame to output video
                out.write(frame)
                
                # Update progress
                self.processed_frames += 1
                self.root.after(0, self.update_progress)

            cap.release()
            out.release()
            
            # Update UI after processing
            self.root.after(0, self.processing_complete)
            
        except Exception as e:
            self.root.after(0, lambda: self.processing_error(str(e)))

    def processing_complete(self):
        self.progress['value'] = 100
        self.progress_label.config(text="100%")
        self.status_label.config(text="Processing complete!")
        self.process_btn.state(['!disabled'])
        self.select_btn.state(['!disabled'])
        self.play_btn.state(['!disabled'])

    def processing_error(self, error_msg):
        self.progress['value'] = 0
        self.progress_label.config(text="0%")
        self.status_label.config(text=f"Error: {error_msg}")
        self.process_btn.state(['!disabled'])
        self.select_btn.state(['!disabled'])

    def play_result(self):
        if not self.output_path or not os.path.exists(self.output_path):
            return
            
        if not self.is_playing:
            self.cap = cv2.VideoCapture(self.output_path)
            self.is_playing = True
            self.play_btn.config(text="Stop")
            self.update_frame()
        else:
            self.is_playing = False
            if self.cap:
                self.cap.release()
            self.play_btn.config(text="Play Result")
            self.video_label.config(image='')

    def update_frame(self):
        if self.is_playing and self.cap:
            ret, frame = self.cap.read()
            if ret:
                # Convert frame to RGB
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                # Resize frame to fit 1920x1080
                frame_rgb = cv2.resize(frame_rgb, (1920, 1080))
                
                # Convert to PhotoImage
                image = Image.fromarray(frame_rgb)
                photo = ImageTk.PhotoImage(image=image)
                
                # Update label
                self.video_label.config(image=photo)
                self.video_label.image = photo
                
                # Schedule next frame
                self.root.after(30, self.update_frame)
            else:
                self.is_playing = False
                self.cap.release()
                self.play_btn.config(text="Play Result")

def main():
    root = tk.Tk()
    app = VideoProcessorApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()
