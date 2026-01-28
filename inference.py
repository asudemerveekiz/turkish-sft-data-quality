#!/usr/bin/env python3
import os
import json
import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# --- 1) Test Prompts  ---
PROMPTS = [
    {"lang": "TR", "text": "Kargosu geciken öfkeli bir müşteriye, kurumsal bir dille yazılmış kısa bir özür mesajı hazırlayın."},
    {"lang": "TR", "text": "Tez danışmanına, teziniz hakkındaki toplantıyı 1 hafta ertelemek istediğinize dair bir mail yazın."},
    {"lang": "TR", "text": "İlçedeki su kesintisine dair belediye tarafından paylaşılmış bir duyuru metni hazırlayın."},
    {"lang": "TR", "text": "Verilen metni daha resmi ve kurumsal bir üslupla yeniden yazın: 'Selam, yarın toplantıyı öne alabilir miyiz? İşler karıştı da.'"},
    {"lang": "TR", "text": "Sevgiliye atmak üzere kısa ve duygusal bir ayrılık mesajı hazırlayın."},
    {"lang": "TR", "text": "Erteleme davranışı yaşayan arkadaşı motive etmek üzere 3 somut öneri verin."},
    {"lang": "TR", "text": "Robot süpürge hakkında kısa ve olumsuz bir kullanıcı yorumu yazın."},
    {"lang": "TR", "text": "Bir ruj hakkında kısa ve olumlu bir kullanıcı yorumu yazın."},
    {"lang": "TR", "text": "Yemeğinden böcek çıkan bir müşteriye restoran sahibi olarak özür konuşması hazırlayın."},
    {"lang": "TR", "text": "4 adımda olacak şekilde melemen tarifi verin."},
    {"lang": "TR", "text": "Kayseri mantısı tarifi verin."},
    {"lang": "TR", "text": "Nevşehir'e ilk kez gidecek biri için rota oluşturun."},
    {"lang": "TR", "text": "Anıtkabir hakkında bilgi verin."},
    {"lang": "TR", "text": "Kapalı çarşı esnafı ile bir turist arasında geçen kısa bir diyalog oluşturun."},
    {"lang": "TR", "text": "Huysuz bir taksici ile taksisine binen müşteri arasında geçen kısa bir diyalog oluşturun."},
    {"lang": "TR", "text": "Kısa bir Karadeniz fıkrası anlatın."},
    {"lang": "TR", "text": "Kısa bir çocuk masalı anlatın."},
    {"lang": "TR", "text": "'Damlaya damlaya göl olur.' atasözünü açıklayın."},
    {"lang": "TR", "text": "Mor ve Ötesi müzik grubu hakkında bilgi verin."},
    {"lang": "TR", "text": "En popüler 3 adet Sertab Erener şarkısının ismini yazın."},
    {"lang": "TR", "text": "Şu cümleyi Türkçeye çevirin: 'I can't believe that we are still talking about this.'"},
    {"lang": "TR", "text": "Şu cümleyi Türkçeye çevirin: 'Weather is not good today, I think we should cancel this meeting.\""},
    {"lang": "TR", "text": "Verilen iki cümleyi anlamını bozmadan birleştirin: 'Telefonunu açmadı.', 'Az önceki tartışma onu çok sinirlendirmişti.'"},
    {"lang": "TR", "text": "Verilen iki cümleyi tek bir cümlede özetleyin: 'Yapay zeka, bilgisayarların ve yazılımların insan zekâsını taklit ederek öğrenme, akıl yürütme, problem çözme ve karar verme gibi görevleri yerine getirmesini sağlayan bir teknolojidir.' 'Günümüzde yapay zeka; sağlık, eğitim, finans, ulaşım ve eğlence gibi birçok alanda kullanılmakta, işleri hızlandırarak verimliliği artırmaktadır.'"},
    {"lang": "TR", "text": "Verilen paragrafı tek cümlede özetleyin:\n\"Takım sezona kötü başladı. Üst üste maç kaybetti ve eleştiriler arttı. Teknik ekip bazı değişiklikler yaptı. Sonraki haftalarda istikrarlı galibiyetler geldi.\""},
    {"lang": "TR", "text": "Verilen paragrafı tek cümlede özetleyin:\n\"Bir süredir evini düzenlemek istiyordu. Kullanmadığı eşyaları ayırıp bağışladı. Dolapları temizledi ve yerleşimi değiştirdi. Sonunda ev daha ferah ve kullanışlı oldu.\""},
    {"lang": "TR", "text": "Aşağıdaki paragrafı tek cümlede özetleyin:\n\"Arkadaşıyla küçük bir tartışma yaşadı. Bir süre konuşmadılar ve ikisi de üzüldü. Sonunda mesaj atıp buluşmayı teklif etti. Konuşunca yanlış anlaşılma olduğu ortaya çıktı.\""},
    {"lang": "TR", "text": "Çocukluk anıları temasında, sade ve sıcak bir şiir yazın."},
    {"lang": "TR", "text": "'İstanbul', 'yeditepe', 'Boğaziçi' kelimelerini kullanarak basit bir şiir yazın."},
    {"lang": "TR", "text": "Bir Dostoyevski kitabını tanımlayan bir cümle oluşturun."},
    {"lang": "TR", "text": "Verilen cümledeki özneyi çıkarın ve cümleyi edilgen hale getirin: 'Annesi çocuğunun odasını toplamıştı.'"},
    {"lang": "TR", "text": "Elektriklerin 3 gün boyunca olmadığı bir zamana dair hikaye oluşturun."},
    {"lang": "TR", "text": "2'den 10'a kadar olan asal sayıların toplamını hesaplayın."},
    {"lang": "TR", "text": "Bakteri ile virüs farkını açıklayın."},
    {"lang": "TR", "text": "Türk kahvesi yanında ne ile tüketilir açıklayın."},
    {"lang": "TR", "text": "Gelin buketini yakalamak ne anlama gelir açıklayın."},
    {"lang": "TR", "text": "Bir çocuğa neden kitap okumalıyız sorusunu basit bir dille açıklayın."},
    {"lang": "TR", "text": "Bir lise öğrencisine sınav stresini azaltmak için kısa bir öneri verin."},
    {"lang": "TR", "text": "Üzücü bir film izledikten sonra yapılan kısa bir yorum yazın."},
    {"lang": "TR", "text": "Havaalanında yaşanabilecek türden kısa bir aksiliği anlatın."},
    {"lang": "TR", "text": "Bir konuda kararsız kalındığını anlatan kısa bir cümle yazın."},
    {"lang": "TR", "text": "İki cümleyi uygun bir bağlaçla tek bir cümlede birleştirin: 'Hava çok sıcaktı.' 'Camı açtık.'"},
    {"lang": "TR", "text": "Bir coğrafi yer şekli seçin ve buna uygun 3 örnek verin."},
    {"lang": "TR", "text": "Determinizm hakkında bilgi verin."},
    {"lang": "TR", "text": "Yapay zeka kullanımının artmasının zararlarını 3 maddede özetleyin."},
    {"lang": "TR", "text": "Parasını nasıl değerlendirmesi gerektiğini bilmeyen arkadaşınıza 3 adet yatırım önerisi yapın."},
    {"lang": "TR", "text": "Bir polis memuru ile çantasını çaldıran bir kadın arasındaki diyaloğu yazın."},
    {"lang": "TR", "text": "Komşusu yüksek sesle müzik çaldığı için rahatsız olan adamın dilinden komşusuna kibar bir uyarı mesajı hazırlayın."},
    {"lang": "TR", "text": "Panik atak geçiren birini sakinleştirecek 3 çözüm önerisi sunun."},
    {"lang": "TR", "text": "Kaybolmuş bir turiste yol tarifi verin."}
]

SYSTEM_PREFIX = "Sen yardımsever bir asistansın. Cevaplarını kısa ve net ver."

def safe_model_name(model_path: str) -> str:
    base = model_path.rstrip("/").split("/")[-1]
    parent = model_path.rstrip("/").split("/")[-2] if len(model_path.rstrip("/").split("/")) >= 2 else "model"
    return f"{parent}__{base}".replace("/", "_")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="HF model/checkpoint path (local or hub)."
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="/DATASET_PATH/training/inference_outputs",
        help="Directory to write jsonl outputs."
    )
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)

    model_path = args.model_path
    print(f"--- Model yükleniyor: {model_path} ---")

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()

    gen_kwargs = dict(
        max_new_tokens=args.max_new_tokens,
        do_sample=False,
        #temperature=args.temperature,
        #top_p=args.top_p,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.eos_token_id,
    )

    os.makedirs(args.out_dir, exist_ok=True)
    out_file = os.path.join(args.out_dir, f"{safe_model_name(model_path)}_inference.jsonl")
    print(f"--- Çıktı dosyası: {out_file} ---")

 
    with open(out_file, "w", encoding="utf-8") as f:
        for i, p in enumerate(PROMPTS, 1):
            content = f"{SYSTEM_PREFIX}\n\n{p['text']}"

            messages = [{"role": "user", "content": content}]
            formatted_prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )

            inputs = tokenizer(formatted_prompt, return_tensors="pt").to(model.device)

            with torch.no_grad():
                generated = model.generate(**inputs, **gen_kwargs)

            prompt_len = inputs["input_ids"].shape[-1]
            output_ids = generated[0][prompt_len:]
            response = tokenizer.decode(output_ids, skip_special_tokens=True).strip()

            f.write(json.dumps({"id": i, "response": response}, ensure_ascii=False) + "\n")

    print("Test tamamlandı.")


if __name__ == "__main__":
    main()