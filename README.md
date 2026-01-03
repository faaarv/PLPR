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

---
The trained model is used as the core component of a parking management system. Cameras at the entrance and exit gates stream video continuously. The operator captures an image, triggering automatic vehicle detection and OCR.
Then operator confirm entry and the car id = plate license , data, time and gate(entrance/exit) is stored into database.
At the exit gate, with initiating the exit process, the parking fee must first be paid before the exit can be confirmed. The parking fee is calculated based on a predefined cost per minute and the total parking duration.

The parking capacity is displayed in real time and is updated after each vehicle entry or exit.
Application screenshots:
![mainpage](screenshots/mainpage.png)
![entrance](screenshots/entrance.png)
![exit](screenshots/exit.png)