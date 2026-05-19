import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import sys
import numpy as np
import torch
import faiss
from PIL import Image
from tqdm import tqdm
import pandas as pd


sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
import config

MODEL_HF = 'hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224'

def load_model(device):
    from open_clip import create_model_from_pretrained
    print('Loading BiomedCLIP...')
    model, preprocess = create_model_from_pretrained(MODEL_HF)
    model = model.to(device).eval()
    print(f'BiomedCLIP loaded OK on {device}')
    return model, preprocess

def embed_image(image_path, model, preprocess, device):
    img = Image.open(image_path).convert('RGB')
    tensor = preprocess(img).unsqueeze(0).to(device)
    with torch.no_grad():
        emb = model.encode_image(tensor)
    return emb.cpu().numpy().astype('float32').squeeze()

def main():
    idx_exists = (os.path.exists(config.IMG_INDEX_PATH) and
                  os.path.getsize(config.IMG_INDEX_PATH) > 1000)
    if idx_exists:
        ans = input('Index exists. Rebuild? [y/n]: ').strip().lower()
        if ans != 'y':
            print('Skipping rebuild.')
            return

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Device: {device}')
    model, preprocess = load_model(device)

    df = pd.read_csv(config.INDEX_CSV)
    image_ids = df['image_id'].tolist()
    print(f'Images to index: {len(image_ids)}')

    embeddings  = []
    image_paths = []
    skipped     = 0

    for i, image_id in enumerate(tqdm(image_ids, desc='Indexing')):
        path = os.path.join(config.IMAGES_DIR, image_id + '.png')
        if not os.path.exists(path):
            skipped += 1
            continue
        try:
            emb = embed_image(path, model, preprocess, device)
            embeddings.append(emb)
            image_paths.append(path)
        except Exception as e:
            print(f'  Skipped {image_id}: {e}')
            skipped += 1

    print(f'Indexed: {len(embeddings)}, Skipped: {skipped}')

    all_embs = np.vstack(embeddings).astype('float32')
    faiss.normalize_L2(all_embs)
    index = faiss.IndexFlatIP(all_embs.shape[1])
    index.add(all_embs)

    os.makedirs(os.path.dirname(config.IMG_INDEX_PATH), exist_ok=True)
    faiss.write_index(index, config.IMG_INDEX_PATH)
    np.save(config.IMG_PATHS_NPY, np.array(image_paths))

    idx_size = os.path.getsize(config.IMG_INDEX_PATH)
    npy_size = os.path.getsize(config.IMG_PATHS_NPY)
    assert idx_size > 1000, 'ERROR: Index file empty'
    assert npy_size > 100,  'ERROR: Paths file empty'
    print(f'Index size : {idx_size // 1024 // 1024} MB')
    print(f'Paths size : {npy_size // 1024} KB')
    print(f'Embedding dim: {all_embs.shape[1]}')

    test_emb = embed_image(image_paths[0], model, preprocess, device)
    q = np.array([test_emb]).astype('float32')
    faiss.normalize_L2(q)
    _, ids = index.search(q, 1)
    assert ids[0][0] == 0, f'Sanity fail: got {ids[0][0]}'
    print('Sanity check: PASS')

if __name__ == '__main__':
    main()