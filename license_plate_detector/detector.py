
import os
import glob
import random
import shutil
import xml.etree.ElementTree as ET
from ultralytics import YOLO

SOURCE_DATA_DIR = "raw_data"
DATASET_DIR = "dataset"

CLASS_MAPPING = {
    "car": "license_plate"
}
CLASSES = list(set(CLASS_MAPPING.values()))

VAL_SPLIT_RATIO = 0.2

def convert_voc_to_yolo(xml_file, img_width, img_height, class_id_map):
    tree = ET.parse(xml_file)
    root = tree.getroot()
    yolo_labels = []
    for obj in root.findall('object'):
        class_name_from_xml = obj.find('name').text
        correct_class_name = CLASS_MAPPING.get(class_name_from_xml)

        if correct_class_name is None:
            print(f"Warning: Class '{class_name_from_xml}' in {os.path.basename(xml_file)} is not in CLASS_MAPPING. Skipping.")
            continue
        
        class_id = class_id_map[correct_class_name]

        bndbox = obj.find('bndbox')
        xmin = float(bndbox.find('xmin').text)
        ymin = float(bndbox.find('ymin').text)
        xmax = float(bndbox.find('xmax').text)
        ymax = float(bndbox.find('ymax').text)

        # Normalize coordinates
        x_center = ((xmin + xmax) / 2) / img_width
        y_center = ((ymin + ymax) / 2) / img_height
        width = (xmax - xmin) / img_width
        height = (ymax - ymin) / img_height

        yolo_labels.append(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")

    return "\n".join(yolo_labels)

def main():    
    train_img_dir = os.path.join(DATASET_DIR, 'train', 'images')
    train_lbl_dir = os.path.join(DATASET_DIR, 'train', 'labels')
    val_img_dir = os.path.join(DATASET_DIR, 'val', 'images')
    val_lbl_dir = os.path.join(DATASET_DIR, 'val', 'labels')

    if os.path.exists(DATASET_DIR):
        shutil.rmtree(DATASET_DIR)
    os.makedirs(train_img_dir, exist_ok=True)
    os.makedirs(train_lbl_dir, exist_ok=True)
    os.makedirs(val_img_dir, exist_ok=True)
    os.makedirs(val_lbl_dir, exist_ok=True)
    
    final_class_id_map = {name: i for i, name in enumerate(CLASSES)}
    
    xml_files = glob.glob(os.path.join(SOURCE_DATA_DIR, '*.xml'))
    random.shuffle(xml_files)

    split_index = int(len(xml_files) * (1 - VAL_SPLIT_RATIO))
    train_files = xml_files[:split_index]
    val_files = xml_files[split_index:]

    print(f"Found {len(xml_files)} total annotations.")
    print(f"Splitting into {len(train_files)} training and {len(val_files)} validation files.")

    for i, xml_file in enumerate(xml_files):
        is_train = i < split_index
        base_filename = os.path.splitext(os.path.basename(xml_file))[0]
        img_file = os.path.join(SOURCE_DATA_DIR, base_filename + '.jpg')
        
        if not os.path.exists(img_file):
            print(f"Error: Missing image file for {base_filename}. Skipping annotation and split.")
            continue
            
        tree = ET.parse(xml_file)
        size = tree.getroot().find('size')
        img_width = int(size.find('width').text)
        img_height = int(size.find('height').text)
        
        yolo_data = convert_voc_to_yolo(xml_file, img_width, img_height, final_class_id_map)
        
        if is_train:
            dest_img_path = os.path.join(train_img_dir, base_filename + '.jpg')
            dest_lbl_path = os.path.join(train_lbl_dir, base_filename + '.txt')
        else:
            dest_img_path = os.path.join(val_img_dir, base_filename + '.jpg')
            dest_lbl_path = os.path.join(val_lbl_dir, base_filename + '.txt')

        shutil.copy(img_file, dest_img_path)
        with open(dest_lbl_path, 'w') as f:
            f.write(yolo_data)
    
    yaml_content = f"""
path: {os.path.abspath(DATASET_DIR)}
train: train/images
val: val/images

names:
"""
    for i, name in enumerate(CLASSES):
        yaml_content += f"  {i}: {name}\n"

    with open('data.yaml', 'w') as f:
        f.write(yaml_content)
        
    print("data.yaml created successfully.")
    
  #Starting Model Training
    
    model = YOLO('yolov8n.pt')

    results = model.train(
        data='data.yaml',
        epochs=50,
        imgsz=640,
        project='license_plate_detector',
        device=0,
        name='run1'
    )
    print("\n--- Training Finished! ---")
  
if __name__ == '__main__':
    main()
