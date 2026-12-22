# HusAero · RGB4
Drone detection and video tracking by **Hussain Alrashidi (27kwt)**. The models recognize drones, birds, airplanes and helicopters in visible-light images.

[Browse the dataset](dataset/) · [Download models](models/rgb4/) · [Try sample images](samples/images/) · [Credits](NOTICE.md)

## Browse the images
| Split | Photos | YOLO labels |
| --- | ---: | --- |
| Training | [13,954](dataset/images/train/) | [Training labels](dataset/labels/train/) |
| Validation | [3,423](dataset/images/val/) | [Validation labels](dataset/labels/val/) |
| Test | [2,159](dataset/images/test/) | [Test labels](dataset/labels/test/) |

Open the [visual index](dataset/README.md) for examples paired with annotations. GitHub may shorten large folder listings. Download the ZIP for every file.

## Run on Windows
1. Choose **Code → Download ZIP** and extract it.
2. Install 64-bit Python 3.11 with the Python launcher.
3. Double-click **START.cmd**. First use downloads CPU dependencies. The demo runs HusAero-8n on 16 sample photos and opens the output folder.
4. Drag an image, folder or video onto START.cmd to use your own input.

## Command line
Use Python 3.11 in a fresh environment. On Windows after setup, activate it with .venv\Scripts\activate.bat in Command Prompt. For a manual CPU installation run the first two commands below.

~~~sh
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python verify_release.py
python demo.py --model both
python demo.py --model HusAero-8n --source "clip.mp4" --track
~~~

Replace clip.mp4 with your video. Tracking uses ByteTrack on the drone class. Outputs go to a new directory under runs/. To check all images and labels run python verify_release.py --full. For a new training run see python finetune.py --help.

The [code license](LICENSE) and [image terms](dataset/provenance/LICENSE_DATA.md) apply separately. VisioDECT material includes noncommercial and share-alike conditions.
