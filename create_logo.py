from PIL import Image, ImageDraw, ImageFont
import os

def create_logo_placeholder(output_path):
    """Create a simple logo placeholder until the actual logo is placed"""
    # Create a 400x400 image
    img = Image.new('RGBA', (400, 400), (255, 255, 255, 0))
    draw = ImageDraw.Draw(img)
    
    # Draw a simple tomato-themed logo
    # Red circle for tomato
    draw.ellipse([100, 150, 300, 350], fill=(220, 50, 50, 255))
    
    # Green stem
    draw.rectangle([190, 120, 210, 160], fill=(50, 150, 50, 255))
    
    # Leaf
    draw.ellipse([160, 100, 220, 140], fill=(50, 180, 50, 255))
    
    img.save(output_path, 'PNG')
    print(f"Logo placeholder saved to {output_path}")
    print("Please replace 'logo.png' with your actual logo file")

if __name__ == "__main__":
    create_logo_placeholder("logo.png")
