from datasets import load_dataset , Image as HFImage
from PIL import Image
import torch
import io
from torchvision import transforms
from torch.utils.data import Dataset , DataLoader
from torch import nn

SPECIALS = set(["#", "$", "&", ")", "+"])


#importing data
file_path = {
    "train" : "train.parquet",
    "test" : "test.parquet" ,
    "validation" : "val.parquet"
}

dataset = load_dataset("parquet", data_files = file_path)
dataset = dataset.cast_column("image_path", HFImage(decode=True))
def keep_oks(example):
    label = example["label"].strip()
    return (len(label)==8) and (not any(ch in SPECIALS for ch in label ) )

clean_dataset = dataset.filter(keep_oks)
train_data = clean_dataset["train"]
test_data = clean_dataset["test"]
validation_data = clean_dataset["validation"]

all_labels = list(train_data["label"]) + list( test_data["label"]) + list(validation_data["label"])
unique_characters = sorted(list(set( chars for label in all_labels for chars in label)))
char_to_idx = {c:i for i,c in enumerate(unique_characters)}
idx_to_chars = {i:c for i,c in enumerate(unique_characters)}
print(f'Finding the characters is now completed! the length of vocanulary is({len(unique_characters)}) and are :{unique_characters}')

################ sanity check
all_labels_length = sorted(list(set(len(label) for label in all_labels)))
print(all_labels_length)
count7= 0
count8 = 0
count9=0
for label in all_labels:
    if (len(label) == 7):
        count7 += 1
        print(label)

    elif (len(label) == 8):
        count8 +=1
    else:
        count9+=1
print (count7 , count8, count9)
has_special = [any(ch in SPECIALS for ch in lab) for lab in all_labels]
print("Total samples:", len(all_labels))
print("Samples with any special char (#,$,&,),+):", sum(has_special))


print("Columns:", dataset["train"].column_names)
print(dataset["train"].features)                  # shows the inferred schema

sample = dataset["train"][0]["image_path"]
print("Type of a sample cell:", type(sample))
print("Keys if dict:", list(sample.keys()) if isinstance(sample, dict) else None)

sample = dataset["train"][0]["image_path"]
print('hello!')
print(type(sample), getattr(sample, "size", None), getattr(sample, "mode", None))

###########################################

vocab_size = len(unique_characters)
Device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"The training will use {Device}")
# Defining the training parameters
Learning_Rate = 0.0005
Batch = 32
Epochs = 100

transform_img = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((55,250)),
    transforms.ToTensor(),
    transforms.Normalize([0.5] , [0.5])
])

# train_dataset_img = train_data['image_path'].convert("RGB").transform_images()

class BuildingDataset(Dataset) :
    def __init__(self, hfDataset, charMapping, transformFunction ):
        self.hfDataset = hfDataset
        self.charMapping = charMapping
        self.transformFunction = transformFunction

    def __len__(self):
        return(len(self.hfDataset))

    def __getitem__(self, idx):
        record = self.hfDataset[idx]
        img = record['image_path']
        label_text  = record['label']

        if self.transformFunction :
            img = self.transformFunction(img)

        label_encoded = [self.charMapping[char] for char in label_text if char in self.charMapping ]
        label_tensor = torch.tensor(label_encoded, dtype =torch.long)

        return img , label_tensor


train_dataset = BuildingDataset(train_data , char_to_idx , transform_img)
test_dataset = BuildingDataset(test_data, char_to_idx , transform_img)
validation_dataset = BuildingDataset(validation_data, char_to_idx , transform_img)

train_loader = DataLoader(train_dataset, batch_size=Batch , shuffle=True ,num_workers=2, pin_memory=True, persistent_workers=True )
test_loader = DataLoader(test_dataset, batch_size=Batch , shuffle=False , num_workers=2, pin_memory=True, persistent_workers=True)
validation_loader = DataLoader(validation_dataset, batch_size= Batch , shuffle= False, num_workers=2, pin_memory=True, persistent_workers=True)

#Building the Model
class CRNN(nn.Module):
    def __init__(self , vocab_len):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            nn.Conv2d(256, 256, kernel_size=(3, 1), padding=0),
            nn.ReLU(True),
            nn.AdaptiveAvgPool2d((1, 8))
        )
        self.rnn = nn.LSTM( 256 , 128 , num_layers= 2 , dropout=0.3, bidirectional=True , batch_first=True )
        self.output_layer = nn.Linear(128 * 2 , vocab_len)

    def forward(self,x):
        features = self.cnn(x)
        features = features.squeeze(2)
        features = features.permute(0, 2, 1)
        rnn_output, _ = self.rnn(features)
        output = self.output_layer(rnn_output)
        return output


#training
model = CRNN(vocab_size).to(Device)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(params=model.parameters(),lr=Learning_Rate)

def train_per_epoch(model, ds , loss_fn , optimizer):
    model.train()
    total_loss=0
    for img,label_text in ds:
        img = img.to(Device)
        label_text = label_text.to(Device)
        # print(label_text.shape)
        optimizer.zero_grad()
        prediction = model(img).permute(0, 2, 1)
        # print(prediction.shape)
        loss = loss_fn(prediction , label_text)
        loss.backward()
        optimizer.step()
        total_loss += loss
    return total_loss / len(ds)

def validate_per_epoch(model, ds , loss_fn):
    model.eval()
    total_loss = 0
    with torch.no_grad():
        for img , label_text in ds:
            img = img.to(Device)
            label_text = label_text.to(Device)
            prediction = model(img).permute(0, 2, 1)
            loss = loss_fn(prediction , label_text )
            total_loss += loss

    return total_loss / len(ds)

print("\n STARTING TRAINING LOOP :)")

patience:int = 10
best_val = float("inf")
bad = 0
train_hist, val_hist = [], []

for epo in range (1, Epochs+1):
    print(epo)
    train_loss = train_per_epoch(model, train_loader , loss_fn , optimizer)
    validation_loss = validate_per_epoch(model, validation_loader, loss_fn)
    print(f'Epoch : {epo} of {Epochs} : the training loss is = {train_loss:.4f} | the validation loss is = {validation_loss:.4f}')
    train_hist.append(train_loss)
    val_hist.append(validation_loss)

    if validation_loss + 1e-6 < best_val:
        best_val = validation_loss
        bad = 0
        torch.save(model.state_dict(), "best_model.pt")
    else:
        bad += 1
        if bad >= patience:
            print("Early stopping.")
            break


print("--- TRAINING FINISHED ---")
print("\nModel saved !")