"""Find diverse CPLID images for Figure 7 visualization."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data.xml_parser import collect_dataset_info, parse_voc_xml
import numpy as np

data_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'CPLID')
samples = collect_dataset_info(data_root)
defective = [s for s in samples if s['subset'] == 'defective']
normal = [s for s in samples if s['subset'] == 'normal']

# Check one XML to see actual object names
ann = parse_voc_xml(defective[0]['xml_path'])
print("Sample XML object names:", [o['name'] for o in ann['objects']])

# Find defective images with BOTH insulator and defect boxes
has_both = []
for s in defective:
    ann = parse_voc_xml(s['xml_path'])
    names = [o['name'] for o in ann['objects']]
    if 'insulator' in names and 'defect' in names:
        has_both.append((ann['filename'], ann['width'], ann['height'], names))

print(f"\nDefective images with BOTH insulator+defect: {len(has_both)}")
for fname, w, h, names in has_both[:20]:
    n_ins = names.count('insulator')
    n_def = names.count('defect')
    print(f"  {fname}: {w}x{h}, ins={n_ins}, def={n_def}")

# Find diverse images: different sizes, multi-target, etc.
print("\n=== Image size distribution ===")
size_counts = {}
for s in samples:
    ann = parse_voc_xml(s['xml_path'])
    key = f"{ann['width']}x{ann['height']}"
    size_counts[key] = size_counts.get(key, 0) + 1
for k, v in sorted(size_counts.items(), key=lambda x: -x[1]):
    print(f"  {k}: {v} images")

# Find images with multiple insulators
print("\n=== Normal images with 3+ insulators ===")
for s in normal:
    ann = parse_voc_xml(s['xml_path'])
    n_ins = sum(1 for o in ann['objects'] if o['name'] == 'insulator')
    if n_ins >= 3:
        print(f"  {ann['filename']}: {ann['width']}x{ann['height']}, ins={n_ins}")
        if len([x for x in globals().get('_count', [])]) < 10:
            break
