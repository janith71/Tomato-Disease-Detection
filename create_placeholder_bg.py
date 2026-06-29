from PIL import Image, ImageDraw
import numpy as np

def create_gradient_background(width, height, output_path):
    # Create a vertical gradient from dark green to black-green
    image = Image.new("RGB", (width, height))
    draw = ImageDraw.Draw(image)

    for y in range(height):
        # Calculate color interpolation
        ratio = y / height
        # Start color: Dark Green (#1A4D2E) -> RGB(26, 77, 46)
        # End color: Very Dark (#051000) -> RGB(5, 16, 0)
        
        r = int(26 * (1 - ratio) + 5 * ratio)
        g = int(77 * (1 - ratio) + 16 * ratio)
        b = int(46 * (1 - ratio) + 0 * ratio)
        
        draw.line([(0, y), (width, y)], fill=(r, g, b))

    # Add some noise for texture (optional)
    img_array = np.array(image)
    noise = np.random.randint(-10, 10, img_array.shape)
    img_array = np.clip(img_array + noise, 0, 255).astype('uint8')
    final_image = Image.fromarray(img_array)
    
    final_image.save(output_path)
    print(f"Background saved to {output_path}")

if __name__ == "__main__":
    create_gradient_background(1100, 700, "tomato_garden_background.png")
