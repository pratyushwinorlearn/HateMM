import json
import pandas as pd
from pathlib import Path

dataset_path = Path('C:/Users/praty/Downloads/archive/mmhs150k-dataset')
gt_path = dataset_path / 'MMHS150K_GT.json'
img_dir = dataset_path / 'img_resized'
txt_dir = dataset_path / 'img_txt'

print('Loading ground truth...')
with open(gt_path, 'r') as f:
    gt = json.load(f)

rows = []
skipped = 0
for tweet_id, data in gt.items():
    img_path = img_dir / f'{tweet_id}.jpg'
    txt_path = txt_dir / f'{tweet_id}.json'

    if not img_path.exists():
        skipped += 1
        continue

    tweet_text = data.get('tweet_text', '')

    # Use pre-extracted OCR from img_txt folder — no live OCR needed
    ocr_text = ''
    if txt_path.exists():
        try:
            with open(txt_path, 'r', encoding='utf-8') as f:
                txt_data = json.load(f)
                ocr_text = txt_data.get('img_text', '')
        except Exception as e:
            ocr_text = ''

    labels = data.get('labels', [0, 0, 0])
    hate_votes = sum(1 for l in labels if l > 0)
    label = 1 if hate_votes >= 2 else 0

    rows.append({
        'image_path': str(img_path),
        'text': tweet_text,
        'ocr_text': ocr_text,
        'label': label
    })

df = pd.DataFrame(rows)
print(f'Total samples: {len(df)}')
print(f'Skipped (no image): {skipped}')
print(f'Hate: {df["label"].sum()} | Not hate: {(df["label"]==0).sum()}')
print(f'OCR text available: {(df["ocr_text"] != "").sum()}')

df.to_csv('data/dataset.csv', index=False)
print('Saved to data/dataset.csv')