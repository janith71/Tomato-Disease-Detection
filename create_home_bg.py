from PIL import Image, ImageDraw, ImageFilter
import numpy as np
import random

def create_tomato_background(width, height, output_path):
    """
    Creates a background optimized for Tkinter/CustomTkinter by avoiding alpha channels 
    entirely and manually blending effects into a pure RGB image. This prevents 
    'white box' or 'transparency box' issues common in some Tkinter builds.
    """
    # ===== 1. Base Gradient (Pure RGB) =====
    image = Image.new("RGB", (width, height))
    draw = ImageDraw.Draw(image)

    for y in range(height):
        ratio = y / height
        # Light organic green gradient
        r = int(225 * (1 - ratio) + 50 * ratio)
        g = int(245 * (1 - ratio) + 135 * ratio)
        b = int(230 * (1 - ratio) + 60 * ratio)
        draw.line([(0, y), (width, y)], fill=(r, g, b))

    # ===== 2. Soft Texture (Pure RGB) =====
    img_np = np.array(image, dtype=np.int16)
    noise = np.random.normal(0, 4, img_np.shape)
    img_np = np.clip(img_np + noise, 0, 255).astype("uint8")
    image = Image.fromarray(img_np).filter(ImageFilter.GaussianBlur(0.6))

    # ===== 3. Subtle Light Particles (Manual RGB Blending) =====
    # We avoid RGBA mode entirely to prevent rendering glitches in Tkinter
    overlay = image.copy()
    o_draw = ImageDraw.Draw(overlay)
    
    for _ in range(40):
        x = random.randint(0, width)
        y = random.randint(0, height)
        size = random.randint(3, 6)
        # Draw white circles
        o_draw.ellipse((x, y, x + size, y + size), fill=(255, 255, 255))

    # Blur the overlay slightly to simulate soft glow
    overlay = overlay.filter(ImageFilter.GaussianBlur(0.4))
    
    # Simple RGB blend (0.15 alpha) to merge particles without an alpha channel
    image = Image.blend(image, overlay, alpha=0.15)

    # ===== 4. Smooth Vignette (Direct Pixel Multiplier) =====
    # This is the most stable way to do a vignette in Tkinter
    vignette_mask = Image.new("L", (width, height), 255)
    v_draw = ImageDraw.Draw(vignette_mask)
    
    # Central clear area
    margin = int(min(width, height) * 0.12)
    v_draw.rectangle([margin, margin, width - margin, height - margin], fill=255)
    
    # Large Gaussian blur creates the smooth falloff
    vignette_mask = vignette_mask.filter(ImageFilter.GaussianBlur(100))

    # Multiply RGB values by the mask values (normalized 0.0 - 1.0)
    img_array = np.array(image).astype(float)
    mask_array = np.array(vignette_mask).astype(float) / 255.0
    
    # Apply mask across R, G, and B channels
    for i in range(3):
        img_array[:, :, i] *= mask_array

    # Convert back to uint8 RGB
    image = Image.fromarray(np.clip(img_array, 0, 255).astype(np.uint8))

    # ===== 5. Final Save (Forced RGB, No Transparency) =====
    image = image.convert("RGB")
    image.save(output_path, "PNG", quality=98)
    print(f"✅ Tkinter-safe RGB background saved: {output_path}")

if __name__ == "__main__":
    # Save as 'background.png' which is the filename expected by tomato_app.py
    create_tomato_background(1100, 750, "background.png")
