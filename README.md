A full pipeline for license plate recognition:
Detect plates using yolo, then read the characters using a custom crnn ocr model.  
Supports persian letters and numbers.

plate detection model is based on **ultralytics yolo** 
ocr model is a crnn (cnn + lstm) network trained to read persian plate text
