import os,shutil,glob, random
from ultralytics import YOLO
import xml.etree.ElementTree as ET

data_path = 'raw_data'
validation_split = 0.2
dataset_path ='ds_yolo'
class_id = 0                      # single class: license_plate
class_names = ['license_plate']
def convert_xml_to_yolo(xml_file , img_width, img_height):
    yolo_labels = []
    file = ET.parse(xml_file)
    root = file.getroot()
    for obj in root.findall('object'):
        bndbox= obj.find('bndbox')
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
    #first step to split data in train/val
    train_img_dir = os.path.join(dataset_path,'train','images')
    train_label_dir = os.path.join(dataset_path,'train','labels')
    val_img_dir = os.path.join(dataset_path,'val','images')
    val_label_dir = os.path.join(dataset_path,'val','labels')

    if os.path.exists(dataset_path):
        shutil.rmtree(dataset_path)


    os.makedirs(train_img_dir, exist_ok=True)
    os.makedirs(train_label_dir , exist_ok=True)
    os.makedirs(val_img_dir ,exist_ok=True)
    os.makedirs(val_label_dir, exist_ok=True)

    #spliting and labeling
    xml_files = glob.glob(os.path.join(data_path,'*.xml')) 
    name_idx_mapping = {name : i for i,name in enumerate(xml_files)}
    random.shuffle(xml_files)
    total_xml_files = len(xml_files)
    print(f'There are {total_xml_files} in the path you provided')
    split_index = int((1-validation_split)*(total_xml_files))

    train = xml_files[:split_index]
    val = xml_files[split_index:]
    print (f'{len(train)} for train , {len(val)}: for validation')

    for i,xml_file in enumerate(xml_files):
        file = ET.parse(xml_file) #or we can call it tree
        img_filename = file.find('filename').text
        # print(img_filename)
        basename_img = os.path.splitext(img_filename)[0]
        # print(basename_img)
        img_path =os.path.join(data_path,img_filename)

        if not os.path.exists(img_path):
            print(f'where is the image of this {basename_img} xml file!')
            continue

        size = file.getroot().find('size')
        img_width = int(size.find('width').text)
        img_height = int(size.find('height').text)
        
        yolo_data = convert_xml_to_yolo(xml_file, img_width , img_height)


        if  i < split_index:
            #train
            ds_img_path = os.path.join(train_img_dir,img_filename)
            label_path = os.path.join(train_label_dir,basename_img+'.txt')
        else:
            #val
            ds_img_path = os.path.join(val_img_dir,img_filename)
            label_path = os.path.join(val_label_dir,basename_img +'.txt')

        shutil.copy(img_path,ds_img_path)
        with open(label_path,'w') as f:
            f.write(yolo_data)

        #dataset is ready and splitting is done

    yaml_content = (
        f"path: {os.path.abspath(dataset_path)}\n"
        f"train: train/images\n"
        f"val: val/images\n"
        f"names: {class_names}\n"
    )

    with open('data.yaml', 'w') as f:
            f.write(yaml_content)
    print("data.yaml created successfully.")

    model = YOLO('yolov8n.pt')
    results = model.train(
            data = 'data.yaml',
            epochs = 50,
            device = 'cuda',
            project='plate_detector',
            name='run1'
        )
    print("\n--- Training Finished! ---")
    print(f"Your trained model is saved in the '{results.save_dir}' directory.")


if __name__ == "__main__":
    main()
