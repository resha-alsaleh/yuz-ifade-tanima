import os
import cv2

for bolum in ["train", "test"]:
    DATA_DIR = os.path.join("data", bolum)
    print(f"\n--- {bolum.upper()} KLASÖRÜ ---")

    if not os.path.exists(DATA_DIR):
        print(f"Hata: '{DATA_DIR}' bulunamadı!")
        continue

    siniflar = sorted(os.listdir(DATA_DIR))
    toplam = 0

    for sinif in siniflar:
        sinif_yolu = os.path.join(DATA_DIR, sinif)
        if os.path.isdir(sinif_yolu):
            dosyalar = [
                f for f in os.listdir(sinif_yolu)
                if f.lower().endswith((".png", ".jpg", ".jpeg"))
            ]
            adet = len(dosyalar)
            toplam += adet
            print(f"  {sinif:10s}: {adet} görüntü")

            if bolum == "train" and adet > 0:
                ornek = cv2.imread(os.path.join(sinif_yolu, dosyalar[0]), cv2.IMREAD_UNCHANGED)
                if ornek is not None:
                    print(f"    -> Örnek boyut: {ornek.shape}")

    print(f"Toplam {bolum} görüntüsü: {toplam}")