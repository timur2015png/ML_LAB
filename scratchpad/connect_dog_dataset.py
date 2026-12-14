from pathlib import Path
import ast
import hashlib

import nbformat
import yaml

root = Path(__file__).resolve().parent.parent
dataset_dir = root.parent / 'dog-detection.v1i.yolov8'
yaml_path = dataset_dir / 'data.yaml'
config = yaml.safe_load(yaml_path.read_text(encoding='utf-8'))
# Use explicit paths instead of ambiguous ../ paths from the exported archive.
config.update(path=dataset_dir.as_posix(), train='train/images',
              val='valid/images', test='test/images')
yaml_path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding='utf-8')

seen = set()
for split in ['train', 'valid', 'test']:
    for image in (dataset_dir / split / 'images').iterdir():
        if not image.is_file():
            continue
        digest = hashlib.sha256(image.read_bytes()).hexdigest()
        assert digest not in seen
        seen.add(digest)
        label = dataset_dir / split / 'labels' / (image.stem + '.txt')
        assert label.exists()
        for line in label.read_text().splitlines():
            values = line.split()
            assert len(values) == 5
            assert int(values[0]) == 0
            x, y, w, h = map(float, values[1:])
            assert 0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1

path = root / 'lab_09.ipynb'
nb = nbformat.read(path, as_version=4)
# Replace only the seminar's remote dataset download, preserving other cells and outputs.
for cell in nb.cells:
    if cell.cell_type == 'code' and 'hse_sem15_animals' in cell.source:
        cell.source = '''from pathlib import Path

dog_data_dir = Path('../dog-detection.v1i.yolov8').resolve()
data_yaml = str(dog_data_dir / 'data.yaml')
print('Датасет для дообучения:', dog_data_dir)'''
        cell.outputs = []
        cell.execution_count = None

assert not any('## 1.7.' in c.source for c in nb.cells), 'Training section already present'
nb.cells.extend([
    nbformat.v4.new_markdown_cell('''## 1.7. Дообучение YOLO на размеченных собаках

Используем собственную разметку из Roboflow: 9 изображений train, 2 validation и 2 test. На validation выбираются лучшие веса; test используется после обучения. Формат экспорта YOLOv8 содержит координаты прямоугольных рамок.'''),
    nbformat.v4.new_code_cell('''from ultralytics import YOLO

dog_model = YOLO('yolov8n.pt')

dog_training = dog_model.train(
    data=data_yaml,
    epochs=50,
    imgsz=640,
    batch=4,
    patience=10,
    workers=0,
    device='cpu',
    seed=42,
    project='runs/dog_detection',
    name='finetune'
)'''),
    nbformat.v4.new_markdown_cell('''## 1.8. Проверка дообученной модели

Загружаем лучшие веса и проверяем их на test. Затем показываем предсказания исходной и дообученной YOLO на одних и тех же тестовых фотографиях. Тест содержит только две фотографии, поэтому результаты характеризуют эти примеры.'''),
    nbformat.v4.new_code_cell('''best_dog_model = YOLO(str(dog_training.save_dir / 'weights' / 'best.pt'))

dog_test_metrics = best_dog_model.val(
    data=data_yaml,
    split='test',
    imgsz=640,
    batch=2,
    workers=0,
    device='cpu'
)

print(f'mAP50: {dog_test_metrics.box.map50:.4f}')
print(f'mAP50-95: {dog_test_metrics.box.map:.4f}')'''),
    nbformat.v4.new_code_cell('''import matplotlib.pyplot as plt

original_dog_model = YOLO('yolov8n.pt')
test_images = sorted((dog_data_dir / 'test' / 'images').glob('*.jpg'))

for image_path in test_images:
    before = original_dog_model.predict(str(image_path), conf=0.25, verbose=False)[0]
    after = best_dog_model.predict(str(image_path), conf=0.25, verbose=False)[0]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, result, title in zip(axes, [before, after], ['До обучения', 'После обучения']):
        ax.imshow(result.plot()[..., ::-1])
        ax.set_title(title)
        ax.axis('off')
    fig.suptitle(image_path.name)
    plt.tight_layout()
    plt.show()''')
])
for cell in nb.cells[-5:]:
    if cell.cell_type == 'code':
        ast.parse(cell.source)
nbformat.validate(nb)
nbformat.write(nb, path)
print('Connected local dataset; added training and test cells without executing them.')
print('Verified 13 image-label pairs, normalized boxes, unique image bytes and Python syntax.')
