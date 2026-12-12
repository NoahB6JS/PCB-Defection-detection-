
import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
from ultralytics import YOLO




model = YOLO("1_pcb_trained_model.pt")
image_path = None

def upload():
    global image_path
    image_path = filedialog.askopenfilename()
    if image_path:
        show(Image.open(image_path))
        result_label.config(text="Image loaded")



def detect():
    result = model.predict(image_path, conf=0.25)[0]
    show(Image.fromarray(result.plot()[:, :, ::-1]))
    result_label.config(text= " defects found" + (str(len(result.boxes))) )



def show(img):
    img.thumbnail((1000, 600))
    photo = ImageTk.PhotoImage(img)
    image_label.config(image=photo)
    image_label.image = photo



root = tk.Tk()
root.title("PCB detects")

tk.Button(root, text="Upload PCB", command=upload).pack(pady=5)
tk.Button(root, text="Detect defects", command=detect).pack(pady=5)
image_label = tk.Label(root)
image_label.pack()
result_label = tk.Label(root)
result_label.pack(pady=5)

root.mainloop()