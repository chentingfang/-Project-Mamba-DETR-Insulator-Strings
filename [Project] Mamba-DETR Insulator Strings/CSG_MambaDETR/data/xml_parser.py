"""
CPLID Dataset Parser - Read PASCAL VOC XML annotations
"""
import os
import xml.etree.ElementTree as ET
from typing import List, Dict, Tuple


def parse_voc_xml(xml_path: str) -> Dict:
    """Parse a single PASCAL VOC XML annotation file.

    Returns:
        dict with keys: filename, size (W,H), objects [{name, bbox [x1,y1,x2,y2]}]
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    filename = root.find('filename').text
    size = root.find('size')
    width = int(size.find('width').text)
    height = int(size.find('height').text)

    objects = []
    for obj in root.findall('object'):
        name = obj.find('name').text
        bndbox = obj.find('bndbox')
        x1 = int(float(bndbox.find('xmin').text))
        y1 = int(float(bndbox.find('ymin').text))
        x2 = int(float(bndbox.find('xmax').text))
        y2 = int(float(bndbox.find('ymax').text))
        objects.append({'name': name, 'bbox': [x1, y1, x2, y2]})

    return {
        'filename': filename,
        'width': width,
        'height': height,
        'objects': objects,
    }


def collect_dataset_info(data_root: str,
                          normal_dir: str = 'Normal_Insulators',
                          defective_dir: str = 'Defective_Insulators') -> List[Dict]:
    """Collect all image-annotation pairs from CPLID dataset.

    Returns list of dicts: {image_path, xml_path, subset ('normal'|'defective')}
    """
    samples = []

    # Normal insulators
    normal_img_dir = os.path.join(data_root, normal_dir, 'images')
    normal_xml_dir = os.path.join(data_root, normal_dir, 'labels')
    if os.path.exists(normal_img_dir):
        for fname in sorted(os.listdir(normal_img_dir)):
            if fname.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                base = os.path.splitext(fname)[0]
                xml_path = os.path.join(normal_xml_dir, f'{base}.xml')
                if os.path.exists(xml_path):
                    samples.append({
                        'image_path': os.path.join(normal_img_dir, fname),
                        'xml_path': xml_path,
                        'subset': 'normal',
                    })

    # Defective insulators
    defective_img_dir = os.path.join(data_root, defective_dir, 'images')
    defective_xml_dir = os.path.join(data_root, defective_dir, 'labels', 'defect')
    if os.path.exists(defective_img_dir):
        for fname in sorted(os.listdir(defective_img_dir)):
            if fname.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                base = os.path.splitext(fname)[0]
                xml_path = os.path.join(defective_xml_dir, f'{base}.xml')
                if os.path.exists(xml_path):
                    samples.append({
                        'image_path': os.path.join(defective_img_dir, fname),
                        'xml_path': xml_path,
                        'subset': 'defective',
                    })

    return samples


def get_category_mapping() -> Dict[str, int]:
    """Category name -> id mapping."""
    return {'insulator': 1, 'defect': 2}


def get_id_to_category() -> Dict[int, str]:
    """Category id -> name mapping."""
    return {1: 'insulator', 2: 'defect'}
