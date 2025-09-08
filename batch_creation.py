import os

base_url = "./transcript"
file_names = os.listdir(base_url)

for fn in file_names:
    with open(os.path.join(base_url, fn), "r") as f:
        lines = f.read()
        os.system(f"python synthesize.py --text \"{lines}\" --restore_step 900000 --mode single -p config/LJSpeech/preprocess.yaml -m config/LJSpeech/model.yaml -t config/LJSpeech/train.yaml")

print("Done!")