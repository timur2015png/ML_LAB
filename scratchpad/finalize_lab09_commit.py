from pathlib import Path
import shutil
import re
import ast

import nbformat
import yaml

root = Path(__file__).resolve().parent.parent
source = root.parent / 'dog-detection.v1i.yolov8'
target = root / 'lab_09_data' / 'dog_detection'
for split in ['train', 'valid', 'test']:
    for subdir in ['images', 'labels']:
        dest = target / split / subdir
        dest.mkdir(parents=True, exist_ok=True)
        for file in (source / split / subdir).iterdir():
            if file.suffix.lower() not in {'.jpg', '.jpeg', '.png', '.txt'}:
                continue
            shutil.copy2(file, dest / file.name)
            assert file.read_bytes() == (dest / file.name).read_bytes()

config = yaml.safe_load((source / 'data.yaml').read_text(encoding='utf-8'))
config.pop('path', None)
config.update(train='train/images', val='valid/images', test='test/images')
(target / 'data.yaml').write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding='utf-8')
for name in ['README.dataset.txt', 'README.roboflow.txt']:
    if (source / name).exists():
        shutil.copy2(source / name, target / name)

p = root / 'lab_09.ipynb'
nb = nbformat.read(p, as_version=4)
for cell in nb.cells:
    if cell.cell_type == 'code':
        cell.source = cell.source.replace("Path('../dog-detection.v1i.yolov8')", "Path('lab_09_data/dog_detection')")

nb.cells.append(nbformat.v4.new_markdown_cell('''## Выводы

Для классификации кошек и собак подготовлены 200 изображений: 140 для обучения, по 30 для валидации и тестирования. Собственная CNN получила test accuracy 0,6333, VGG16 с предобученной основой — 0,9333. На этой выборке VGG16 распознаёт классы лучше: у неё 2 ошибки из 30, у CNN — 11.

При проверке исходной YOLO11 найдены 13 фотографий, на которых она не обнаружила собаку при пороге confidence 0,25. Собаки на этих фотографиях размечены прямоугольными рамками в Roboflow. Для дообучения YOLOv8 набор разделён на 9 изображений train, 2 validation и 2 test. Это отобранные сложные случаи, поэтому результаты относятся именно к такому набору.

Дообучение YOLOv8 остановилось после 11 эпох; лучшей по валидации стала первая эпоха. На тестовых изображениях получены mAP50 = 0,8283 и mAP50–95 = 0,5132.

В сравнении на одних и тех же тестовых кадрах исходная YOLOv8 определяла собаку на `dog-908` как корову, а дообученная модель нашла объект класса Dog. На `dog-193` исходная модель выдавала рамки person, а дообученная при confidence 0,25 не выдала рамку собаки. Ошибка на этом изображении осталась.

Дообучение помогло на одном из двух показанных примеров. Двух тестовых фотографий недостаточно, чтобы сделать вывод об улучшении на произвольных изображениях собак. Для дальнейшей проверки нужен более крупный независимый набор; результаты классификации CNN/VGG и метрики детектора YOLO напрямую не сравниваются.'''))
nbformat.validate(nb)
assert all(o.output_type != 'error' for c in nb.cells if c.cell_type == 'code' for o in c.outputs)
for cell in nb.cells:
    if cell.cell_type == 'code' and 'data_config = yaml.safe_load' in cell.source:
        ast.parse(cell.source)

# Check credentials without displaying their values.
serialized = nbformat.writes(nb)
patterns = [r'api_key\s*=\s*[\"\'][^\"\']+[\"\']', r'gh[pousr]_[A-Za-z0-9]{20,}',
            r'github_pat_[A-Za-z0-9_]{20,}']
assert not any(re.search(pattern, serialized) for pattern in patterns), 'Credential-like value found; inspect before staging'
nbformat.write(nb, p)
print('Conclusion added; local dataset copied and checked; notebook format and credential scan passed.')
