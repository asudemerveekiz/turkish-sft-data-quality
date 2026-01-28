import os
import re
import pandas as pd
from datasets import load_from_disk, Dataset, DatasetDict
from tqdm import tqdm

SOURCE_PATH = "/PATH/turkish_alpaca"
SAVE_PATH = "/PATH/turkish_alpaca_scored"
NUM_PROC = os.cpu_count() 

def calculate_quality_score(example):
    instruction = str(example.get("instruction", "")).lower()
    output = str(example.get("output", "")).lower()
    
    score = 0.0
    
    # 1. Verbosity (Uzunluk)
    out_len = len(output)
    if 200 < out_len < 1200:
        score += 2.5
    elif out_len >= 1200:
        score += 1.5
    else:
        score += (out_len / 200)

    # 2. Instruction Complexity
    complexity_keywords = [
        "açıkla", "neden", "nasıl", "analiz", "değerlendir", 
        "tartış", "yeniden yaz", "çözüm", "öner", "fark", 
        "karşılaştır", "düzenle", "hesapla", "dönüştür"
    ]
    for kw in complexity_keywords:
        if kw in instruction:
            score += 0.7

    # 3. Repetition Penalty
    words = re.findall(r'\w+', output)
    if words:
        diversity = len(set(words)) / len(words)
        if diversity < 0.35:
            score *= 0.1
        else:
            score *= (0.4 + diversity)

    # 4. Overlap Penalty
    inst_words = set(re.findall(r'\w+', instruction))
    if inst_words and words:
        common_words = inst_words.intersection(set(words))
        overlap_ratio = len(common_words) / len(inst_words)
        if overlap_ratio > 0.75:
            score *= 0.2

    return {"quality_score": round(score, 3)}

def main():
    print(f"--- DatasetDict yükleniyor: {SOURCE_PATH} ---")
    raw_dataset_dict = load_from_disk(SOURCE_PATH)
    
    train_ds = raw_dataset_dict["train"]
    
    print(f"--- {NUM_PROC} çekirdek ile puanlama başlıyor... ---")
    scored_train = train_ds.map(calculate_quality_score, num_proc=NUM_PROC)
    
    print("--- Puanlara göre sıralanıyor (En iyi -> En kötü) ---")
    df = scored_train.to_pandas()
    df = df.sort_values(by="quality_score", ascending=False).reset_index(drop=True)
    sorted_train_ds = Dataset.from_pandas(df)

    final_dataset_dict = DatasetDict({"train": sorted_train_ds})
    
    print(f"--- Kaydediliyor (Aynı Yapı): {SAVE_PATH} ---")

    final_dataset_dict.save_to_disk(SAVE_PATH)
    
    print("\n İşlem başarıyla tamamlandı.")
    print(f"En yüksek puan: {df['quality_score'].max()}")
    print(f"En düşük puan: {df['quality_score'].min()}")

if __name__ == "__main__":
    main()