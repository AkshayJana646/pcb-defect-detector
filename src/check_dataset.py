from pathlib import Path

dataset = Path("dataset")

splits = ["train", "valid"]
for split in splits:
    imgs = list((dataset / split / "images").glob("*"))
    lbls = list((dataset / split / "labels").glob("*"))
    print(f"{split:<8} images: {len(imgs):>4}   labels: {len(lbls):>4}   match: {len(imgs)==len(lbls)}")

class_names = ['missing_hole', 'mouse_bite', 'open_circuit', 'short', 'spur', 'spurious_copper']

class_counts = {}
for name in class_names:
    class_counts[name] = 0

for label_file in (dataset / "train" / "labels").glob("*.txt"):
    with open(label_file) as f:
        for line in f:
            parts = line.strip().split()
            if parts:
                class_id = int(parts[0])
                if class_id < len(class_names):
                    class_counts[class_names[class_id]] += 1

print("\nDefect distribution:")
for name, count in class_counts.items():
    bar = "#" * (count // 50)
    print(f"  {name:<20} {count:>5}  {bar}")