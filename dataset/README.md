# HusAero RGB4 dataset
19,536 RGB images and 19,536 paired YOLO text files. Click a preview for the image or select its annotation below.
[Class order](data.yaml) · [Sources and preparation](provenance/DATA_CARD.md) · [Credits and licenses](provenance/LICENSE_DATA.md) · [File manifest](provenance/manifest.jsonl)

## train · 13,954 images

[Open photos](images/train/) · [Open labels](labels/train/)

| Drone | Bird | Airplane | Helicopter |
|---|---|---|---|
| [![drone](images/train/visiodect_001bf6cc6ed8d9079878e9f4.jpg)](images/train/visiodect_001bf6cc6ed8d9079878e9f4.jpg) | [![bird](images/train/mbaod_0012a299016fae7d477e9a26.jpg)](images/train/mbaod_0012a299016fae7d477e9a26.jpg) | [![airplane](images/train/mbaod_00255aabd503d89bb48d579a.jpg)](images/train/mbaod_00255aabd503d89bb48d579a.jpg) | [![helicopter](images/train/mbaod_000b334d314df6dbbc9aca65.jpg)](images/train/mbaod_000b334d314df6dbbc9aca65.jpg) |
| [Label 0](labels/train/visiodect_001bf6cc6ed8d9079878e9f4.txt) | [Label 1](labels/train/mbaod_0012a299016fae7d477e9a26.txt) | [Label 2](labels/train/mbaod_00255aabd503d89bb48d579a.txt) | [Label 3](labels/train/mbaod_000b334d314df6dbbc9aca65.txt) |


## val · 3,423 images

[Open photos](images/val/) · [Open labels](labels/val/)

| Drone | Bird | Airplane | Helicopter |
|---|---|---|---|
| [![drone](images/val/fixedwing_nyahmet_113de975ef55a7e7be35a4cd.jpg)](images/val/fixedwing_nyahmet_113de975ef55a7e7be35a4cd.jpg) | [![bird](images/val/mbaod_005b49ac3ea3ef06505f6aa5.jpg)](images/val/mbaod_005b49ac3ea3ef06505f6aa5.jpg) | [![airplane](images/val/mbaod_000083e86a6c1c17682d63c1.jpg)](images/val/mbaod_000083e86a6c1c17682d63c1.jpg) | [![helicopter](images/val/mbaod_00392ead9cc58fe09b5dc914.jpg)](images/val/mbaod_00392ead9cc58fe09b5dc914.jpg) |
| [Label 0](labels/val/fixedwing_nyahmet_113de975ef55a7e7be35a4cd.txt) | [Label 1](labels/val/mbaod_005b49ac3ea3ef06505f6aa5.txt) | [Label 2](labels/val/mbaod_000083e86a6c1c17682d63c1.txt) | [Label 3](labels/val/mbaod_00392ead9cc58fe09b5dc914.txt) |


## test · 2,159 images

[Open photos](images/test/) · [Open labels](labels/test/)

| Drone | Bird | Airplane | Helicopter |
|---|---|---|---|
| [![drone](images/test/fixedwing_nyahmet_02249396051c03d4343c953a.jpg)](images/test/fixedwing_nyahmet_02249396051c03d4343c953a.jpg) | [![bird](images/test/mbaod_0072df96d7aef79671818ad9.jpg)](images/test/mbaod_0072df96d7aef79671818ad9.jpg) | [![airplane](images/test/mbaod_00a8496d49bff52e1cab4eee.jpg)](images/test/mbaod_00a8496d49bff52e1cab4eee.jpg) | [![helicopter](images/test/mbaod_00429e5772ee2620f51faff8.jpg)](images/test/mbaod_00429e5772ee2620f51faff8.jpg) |
| [Label 0](labels/test/fixedwing_nyahmet_02249396051c03d4343c953a.txt) | [Label 1](labels/test/mbaod_0072df96d7aef79671818ad9.txt) | [Label 2](labels/test/mbaod_00a8496d49bff52e1cab4eee.txt) | [Label 3](labels/test/mbaod_00429e5772ee2620f51faff8.txt) |

Each line in a label file contains class ID, center x, center y, width and height, normalized to the image. Class IDs follow the table from 0 to 3. Both drone shapes share ID 0. For a complete local check run python verify_release.py --full from the project root.
