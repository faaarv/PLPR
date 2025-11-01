A full pipeline for license plate recognition:
A deep learning pipeline for detecting and recognizing vehicle license plates using YOLO and a CNN+LSTM-based OCR model.

## Features
- Data sourced from Hugging Face license plate dataset
- YOLOv8 model for plate detection
- Custom CNN+LSTM model for character sequence recognition (OCR)
- Modular architecture, with ongoing work on an interactive UI


## Pipeline
1. **Detection**: YOLOv8 detects license plates in input images.
2. **Recognition**: CNN+LSTM extracts characters from detected regions to generate plate characters.

## Results
![plate recognition example](example/1111_result.jpg)
![plate recognition example](example/4_result.jpg)


OCR model outputs reads on challenging images

