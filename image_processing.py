import cv2
import numpy as np
import matplotlib.pyplot as plt

# 1. Define standard EIA Resistor Color Codes and roughly estimated HSV ranges
# Note: In OpenCV, Hue is 0-179, Saturation is 0-255, Value is 0-255
COLOR_CODES = {
    'black':  {'digit': 0, 'multiplier': 1},
    'brown':  {'digit': 1, 'multiplier': 10},
    'red':    {'digit': 2, 'multiplier': 100},
    'orange': {'digit': 3, 'multiplier': 1000},
    'yellow': {'digit': 4, 'multiplier': 10000},
    'green':  {'digit': 5, 'multiplier': 100000},
    'blue':   {'digit': 6, 'multiplier': 1000000},
    'violet': {'digit': 7, 'multiplier': 10000000},
    'gray':   {'digit': 8, 'multiplier': 100000000},
    'white':  {'digit': 9, 'multiplier': 1000000000},
    'gold':   {'tolerance': 5},
    'silver': {'tolerance': 10}
}

HSV_RANGES = {
    'black':  [(0, 0, 0), (180, 255, 50)],
    'brown':  [(0, 50, 50), (20, 255, 150)],
    'red':    [(0, 70, 50), (10, 255, 255)], # Red wraps around in HSV
    'orange': [(11, 100, 100), (25, 255, 255)],
    'yellow': [(26, 100, 100), (35, 255, 255)],
    'green':  [(36, 50, 50), (85, 255, 255)],
    'blue':   [(86, 50, 50), (130, 255, 255)],
    'violet': [(131, 50, 50), (160, 255, 255)],
    'gray':   [(0, 0, 50), (180, 50, 150)],
    'white':  [(0, 0, 200), (180, 30, 255)],
    'gold':   [(20, 100, 100), (30, 255, 255)], # Very tricky, overlaps with yellow/orange
}

def isolate_resistor(image_path):
    """Finds the resistor, calculates its bounding box, and crops it."""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError("Image not found.")
    
    # Step 1: Grayscale & Blur
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)
    
    # Step 2: Canny Edge Detection
    edges = cv2.Canny(blurred, 50, 150)
    
    # Step 3: Contours & Bounding Box
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return img, None
        
    # Find the largest contour (assuming the resistor is the main subject)
    largest_contour = max(contours, key=cv2.contourArea)
    
    # Get the bounding box
    x, y, w, h = cv2.boundingRect(largest_contour)
    
    # Add slight padding to the crop
    pad = 10
    y1 = max(0, y - pad)
    y2 = min(img.shape[0], y + h + pad)
    x1 = max(0, x - pad)
    x2 = min(img.shape[1], x + w + pad)
    
    cropped = img[y1:y2, x1:x2]
    return img, cropped

def extract_colors(cropped_img):
    """Converts to HSV, scans horizontally, and identifies color bands."""
    # Step 4: Convert to HSV
    hsv_img = cv2.cvtColor(cropped_img, cv2.COLOR_BGR2HSV)
    
    detected_colors = []
    
    # Step 5: Color Masking
    # We scan a horizontal slice through the middle of the resistor
    mid_y = hsv_img.shape[0] // 2
    # Take a 10-pixel high slice to average out noise
    slice_hsv = hsv_img[mid_y-5 : mid_y+5, :]
    
    # Iterate across the horizontal width of the slice
    width = slice_hsv.shape[1]
    step = max(1, width // 50) # Sample at ~50 points across the resistor
    
    last_color = None
    for x in range(0, width, step):
        # Get the average HSV pixel value at this vertical column chunk
        avg_pixel = np.mean(slice_hsv[:, x:x+step], axis=(0, 1))
        
        # Check this pixel against our HSV dictionaries
        current_color = None
        for color_name, (lower, upper) in HSV_RANGES.items():
            lower_np = np.array(lower)
            upper_np = np.array(upper)
            
            # If the pixel falls within the range
            if (lower_np[0] <= avg_pixel[0] <= upper_np[0] and
                lower_np[1] <= avg_pixel[1] <= upper_np[1] and
                lower_np[2] <= avg_pixel[2] <= upper_np[2]):
                current_color = color_name
                break
        
        # Debounce: Only add color if it's different from the immediately preceding one
        if current_color and current_color != last_color:
            # Filter out background noise that might mimic a color
            if current_color != 'white' and current_color != 'gray': # Often background colors
                detected_colors.append(current_color)
            last_color = current_color

    return detected_colors

def calculate_resistance(colors):
    """Step 6: Mathematical Decoding"""
    if len(colors) < 3:
        return "Error: Could not detect enough bands."
        
    try:
        digit_1 = COLOR_CODES[colors[0]]['digit']
        digit_2 = COLOR_CODES[colors[1]]['digit']
        multiplier = COLOR_CODES[colors[2]]['multiplier']
        
        resistance = ((digit_1 * 10) + digit_2) * multiplier
        
        # Format the output nicely
        if resistance >= 1000000:
            formatted = f"{resistance / 1000000:.1f}M"
        elif resistance >= 1000:
            formatted = f"{resistance / 1000:.1f}k"
        else:
            formatted = str(resistance)
            
        return f"{formatted} Ohms"
    except KeyError:
        return "Error: Invalid color sequence detected."

# --- Main Execution Block ---
if __name__ == "__main__":
    # To test this, place a photo named 'test_resistor.jpg' in the same folder
    image_path = './images/1k.jpg' 
    
    try:
        original, cropped = isolate_resistor(image_path)
        
        if cropped is not None:
            detected_bands = extract_colors(cropped)
            print(f"Detected Bands: {detected_bands}")
            
            result = calculate_resistance(detected_bands)
            print(f"Calculated Value: {result}")
            
            # Show the cropped result using OpenCV
            cv2.imshow("Cropped Resistor", cropped)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        else:
            print("Could not isolate a resistor from the background.")
            
    except Exception as e:
        print(f"System Error: {e}")