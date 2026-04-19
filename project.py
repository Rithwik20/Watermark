import cv2
import numpy as np
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog
from tkinter import ttk
import os
from pathlib import Path

def xor_encrypt_decrypt(data, key):
    key_bytes = np.frombuffer(key.encode(), dtype=np.uint8)
    key_repeated = np.resize(key_bytes, data.shape)
    return np.bitwise_xor(data, key_repeated)

def embed_watermark(img, watermark):
    is_color = len(img.shape) == 3

    if is_color:
        b, g, r = cv2.split(img)
        target_channel = b.copy()
    else:
        target_channel = img.copy()

    flat_img = target_channel.flatten()
    watermark_flat = watermark.flatten()

    if len(watermark_flat) > len(flat_img):
        raise ValueError("Watermark is too large for the image!")

    flat_img[:len(watermark_flat)] &= 0xFE
    flat_img[:len(watermark_flat)] |= (watermark_flat & 1)

    target_channel = flat_img.reshape(target_channel.shape)

    if is_color:
        watermarked_img = cv2.merge((target_channel, g, r))
    else:
        watermarked_img = target_channel

    return watermarked_img

def extract_watermark(img, watermark_shape):
    is_color = len(img.shape) == 3

    if is_color:
        b, _, _ = cv2.split(img)
        target_channel = b
    else:
        target_channel = img

    flat_img = target_channel.flatten()
    watermark_bits = flat_img[:np.prod(watermark_shape)] & 1
    watermark = watermark_bits.reshape(watermark_shape)

    return watermark * 255  # scale back to image

def embed_visible_watermark(img, watermark, alpha=0.3):
    watermark_resized = cv2.resize(watermark, (img.shape[1], img.shape[0]))

    if len(img.shape) == 3 and len(watermark_resized.shape) == 2:
        watermark_resized = cv2.cvtColor(watermark_resized, cv2.COLOR_GRAY2BGR)
    elif len(img.shape) == 2 and len(watermark_resized.shape) == 3:
        watermark_resized = cv2.cvtColor(watermark_resized, cv2.COLOR_BGR2GRAY)

    watermarked = cv2.addWeighted(img, 1 - alpha, watermark_resized, alpha, 0)
    return watermarked

def create_text_watermark(text, img_shape, position="Center", color=(255, 255, 255)):
    watermark = np.zeros(img_shape[:2], dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 2
    thickness = 5
    (w_width, w_height), _ = cv2.getTextSize(text, font, font_scale, thickness)

    if position == "Left Top":
        position = (10, 10 + w_height)
    elif position == "Right Top":
        position = (img_shape[1] - w_width - 10, 10 + w_height)
    elif position == "Left Bottom":
        position = (10, img_shape[0] - 10)
    elif position == "Right Bottom":
        position = (img_shape[1] - w_width - 10, img_shape[0] - 10)
    else:  # Center
        position = ((img_shape[1] - w_width) // 2, (img_shape[0] + w_height) // 2)

    if len(img_shape) == 2:
        cv2.putText(watermark, text, position, font, font_scale, color[0], thickness, cv2.LINE_AA)
    else:
        bgr_color = (color[2], color[1], color[0])
        watermark = np.zeros((img_shape[0], img_shape[1], 3), dtype=np.uint8)
        cv2.putText(watermark, text, position, font, font_scale, bgr_color, thickness, cv2.LINE_AA)

    return watermark

def capture_from_camera():
    cap = cv2.VideoCapture(0)
    ret, frame = cap.read()
    cap.release()
    if ret:
        return frame
    else:
        return None

def get_desktop_path():
    return str(Path.home() / "Desktop")

def run_gui():
    def process_images():
        method = watermarking_method.get()
        desktop_path = get_desktop_path()

        if use_camera.get():
            image = capture_from_camera()
            if image is None:
                messagebox.showerror("Error", "Failed to capture image from camera.")
                return
        else:
            main_image_path = select_file("Select the Main Image")
            if not main_image_path:
                messagebox.showerror("Error", "You must select a main image!")
                return
            image = cv2.imread(main_image_path, cv2.IMREAD_GRAYSCALE)

        if method == "Text Visible":
            text = simpledialog.askstring("Text Watermark", "Enter text to use as watermark:")
            position = position_dropdown.get()
            color_name = color_dropdown.get()
            color_dict = {"Black": (0, 0, 0), "White": (255, 255, 255), "Red": (0, 0, 255), "Green": (0, 255, 0), "Blue": (255, 0, 0)}
            color = color_dict.get(color_name, (255, 255, 255))
            watermark = create_text_watermark(text, image.shape, position=position, color=color)
        else:
            watermark_image_path = select_file("Select the Watermark Image")
            if not watermark_image_path:
                messagebox.showerror("Error", "You must select a watermark image!")
                return
            watermark = cv2.imread(watermark_image_path, cv2.IMREAD_GRAYSCALE)

        if image is None or watermark is None:
            messagebox.showerror("Error", "Could not load image or watermark.")
            return

        watermark_resized = cv2.resize(watermark, (image.shape[1], image.shape[0]))

        if method == "Invisible":
            try:
                embedded = embed_watermark(image, watermark_resized)
                extracted = extract_watermark(embedded, watermark_resized.shape)
                embedded = cv2.cvtColor(embedded, cv2.COLOR_GRAY2BGR)

                embedded_path = os.path.join(desktop_path, 'invisible_watermarked.png')
                extracted_path = os.path.join(desktop_path, 'extracted_watermark.png')
                cv2.imwrite(embedded_path, embedded)
                cv2.imwrite(extracted_path, extracted)

                plt.figure(figsize=(12, 6))
                plt.subplot(1, 3, 1)
                plt.imshow(image, cmap='gray')
                plt.title('Original Image')
                plt.axis('off')

                plt.subplot(1, 3, 2)
                plt.imshow(embedded)
                plt.title('Watermarked Image')
                plt.axis('off')

                plt.subplot(1, 3, 3)
                plt.imshow(extracted, cmap='gray')
                plt.title('Extracted Watermark')
                plt.axis('off')

                plt.show()
                messagebox.showinfo("Success", f"Invisible watermarking complete!\nSaved to: {desktop_path}")
            except Exception as e:
                messagebox.showerror("Error", f"Invisible watermarking failed: {e}")

        elif method in ["Visible", "Text Visible"]:
            alpha = transparency_scale.get()
            try:
                watermarked = embed_visible_watermark(image, watermark_resized, alpha=alpha)

                output_path = os.path.join(desktop_path, 'visible_watermarked.png')
                cv2.imwrite(output_path, watermarked)

                plt.figure(figsize=(10, 5))
                plt.subplot(1, 2, 1)
                plt.imshow(image, cmap='gray')
                plt.title('Original Image')
                plt.axis('off')

                plt.subplot(1, 2, 2)
                plt.imshow(watermarked, cmap='gray')
                plt.title('Visible Watermarked')
                plt.axis('off')

                plt.show()
                messagebox.showinfo("Success", f"Visible watermarking complete!\nSaved to: {output_path}")
            except Exception as e:
                messagebox.showerror("Error", f"Visible watermarking failed: {e}")

    def update_transparency_visibility():
        if watermarking_method.get() in ["Visible", "Text Visible"]:
            transparency_label.pack()
            transparency_scale.pack()
            if watermarking_method.get() == "Text Visible":
                position_label.pack()
                position_dropdown.pack()
                color_label.pack()
                color_dropdown.pack()
            else:
                position_label.pack_forget()
                position_dropdown.pack_forget()
                color_label.pack_forget()
                color_dropdown.pack_forget()
        else:
            transparency_label.pack_forget()
            transparency_scale.pack_forget()
            position_label.pack_forget()
            position_dropdown.pack_forget()
            color_label.pack_forget()
            color_dropdown.pack_forget()

    def select_file(title):
        return filedialog.askopenfilename(title=title, filetypes=[("Image Files", ".png;.jpg;.jpeg;.bmp")])

    root = tk.Tk()
    root.title("Watermarking Tool")

    tk.Label(root, text="Watermarking Method:", font=("Arial", 12)).pack(pady=10)

    watermarking_method = tk.StringVar(value="Invisible")
    tk.Radiobutton(root, text="Invisible", variable=watermarking_method, value="Invisible",
                   command=update_transparency_visibility).pack()
    tk.Radiobutton(root, text="Visible", variable=watermarking_method, value="Visible",
                   command=update_transparency_visibility).pack()
    tk.Radiobutton(root, text="Text Visible", variable=watermarking_method, value="Text Visible",
                   command=update_transparency_visibility).pack()

    use_camera = tk.BooleanVar(value=False)
    tk.Checkbutton(root, text="Use Webcam Image", variable=use_camera).pack()

    transparency_label = tk.Label(root, text="Transparency (for visible watermark):", font=("Arial", 10))
    transparency_scale = tk.Scale(root, from_=0.1, to=1.0, resolution=0.1, orient="horizontal")
    transparency_label.pack_forget()
    transparency_scale.pack_forget()

    position_label = tk.Label(root, text="Text Position:")
    position_dropdown = ttk.Combobox(root, values=["Left Top", "Right Top", "Left Bottom", "Right Bottom", "Center"], state="readonly")
    position_dropdown.set("Center")

    color_label = tk.Label(root, text="Text Color:")
    color_dropdown = ttk.Combobox(root, values=["Black", "White", "Red", "Green", "Blue"], state="readonly")
    color_dropdown.set("White")

    position_label.pack_forget()
    position_dropdown.pack_forget()
    color_label.pack_forget()
    color_dropdown.pack_forget()

    tk.Button(root, text="Process", command=process_images, font=("Arial", 12)).pack(pady=20)

    root.mainloop()

if __name__ == "__main__":
    run_gui()