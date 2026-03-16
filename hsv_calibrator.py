import cv2
import numpy as np
import os

def empty(a):
    """Empty callback function required by OpenCV trackbars."""
    pass

def main():
    # 1. Load the image
    image_path = os.path.join('images', '1k.jpg')
    img = cv2.imread(image_path)
    
    if img is None:
        print(f"Error: Could not find image at {image_path}")
        print("Make sure the 'images' folder exists in the same directory as this script, and contains '1k.jpg'.")
        return

    # 2. Resize image if it's too large (easier to see on screen)
    height, width = img.shape[:2]
    max_width = 600
    if width > max_width:
        scaling_factor = max_width / float(width)
        img = cv2.resize(img, None, fx=scaling_factor, fy=scaling_factor, interpolation=cv2.INTER_AREA)

    # 3. Create a window for the Trackbars
    cv2.namedWindow("HSV Calibrator")
    cv2.resizeWindow("HSV Calibrator", 640, 300)

    # 4. Create Trackbars (Hue: 0-179, Sat: 0-255, Val: 0-255)
    # Defaulting to open ranges
    cv2.createTrackbar("Hue Min", "HSV Calibrator", 0, 179, empty)
    cv2.createTrackbar("Hue Max", "HSV Calibrator", 179, 179, empty)
    cv2.createTrackbar("Sat Min", "HSV Calibrator", 0, 255, empty)
    cv2.createTrackbar("Sat Max", "HSV Calibrator", 255, 255, empty)
    cv2.createTrackbar("Val Min", "HSV Calibrator", 0, 255, empty)
    cv2.createTrackbar("Val Max", "HSV Calibrator", 255, 255, empty)

    print("===================================================")
    print("HSV Calibration Tool Started.")
    print("1. Drag the sliders to isolate a specific color band.")
    print("2. The 'Mask' window will show white for the isolated color, black for everything else.")
    print("3. Press the 'q' key on your keyboard to quit and print the final values.")
    print("===================================================")

    while True:
        # Convert the image to HSV
        img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

        # Read the current positions of all trackbars
        h_min = cv2.getTrackbarPos("Hue Min", "HSV Calibrator")
        h_max = cv2.getTrackbarPos("Hue Max", "HSV Calibrator")
        s_min = cv2.getTrackbarPos("Sat Min", "HSV Calibrator")
        s_max = cv2.getTrackbarPos("Sat Max", "HSV Calibrator")
        v_min = cv2.getTrackbarPos("Val Min", "HSV Calibrator")
        v_max = cv2.getTrackbarPos("Val Max", "HSV Calibrator")

        # Create numpy arrays for the lower and upper bounds
        lower = np.array([h_min, s_min, v_min])
        upper = np.array([h_max, s_max, v_max])

        # Create the Mask (pixels within the range become white, others black)
        mask = cv2.inRange(img_hsv, lower, upper)

        # Apply the mask to the original image to show the actual colored pixels
        result = cv2.bitwise_and(img, img, mask=mask)

        # Stack the original, mask, and result horizontally for easy viewing
        # Convert mask to BGR so it has 3 channels for stacking
        mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        stacked_images = np.hstack((img, mask_bgr, result))

        # Show the stacked images
        cv2.imshow("Original | Mask | Result", stacked_images)

        # Wait for 1 millisecond, check if 'q' is pressed to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("\n--- Final Calibration Values ---")
            print(f"Lower Bound: [{h_min}, {s_min}, {v_min}]")
            print(f"Upper Bound: [{h_max}, {s_max}, {v_max}]")
            print("Copy these arrays into your HSV_RANGES dictionary in the main code.")
            break

    # Clean up windows
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()