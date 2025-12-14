import pandas as pd
import numpy as np
from datetime import timedelta
from mlxtend.frequent_patterns import apriori, association_rules
#pandas: csv dosyalarını okumak ve veri çerçeveleriyla çalışmak için
#numpy: sayısal işlemler için
#timedelta: zaman penceresi açmak için
#mlxtend: apriori algoritması ve birliktelik kuralları için gereken paket

# 1. AYARLAR


#klasör yolu:
BASE_PATH = r"C:\synthea_csv"

# Lab ölçümleri için zaman pencereleri (gün cinsinden)
BASELINE_WINDOW_DAYS = 30     # ilaçtan önceki 30 gün
FOLLOWUP_WINDOW_DAYS = 30     # ilaçtan sonraki 30 gün

# İlaca göre grup ismi için basit bir temizleyici
def simplify_drug_name(desc: str) -> str:
    if pd.isna(desc):
        return "UNKNOWN_DRUG"  #açıklama boşsa bilinmeyen olarak işaretle
    name = desc.upper() #büyük harfe çevir
    name = name.split("(")[0] #parantezden sonraki kısımları kaldır
    name = name.split(",")[0] #virgülden sonrasını kaldır
    words = name.split()
    if len(words) == 0:
        return "UNKNOWN_DRUG"
    return words[0]  # genelde ilk kelime ilacın etkin maddesidir

#yaş grubu hesaplama
def age_group(age):
    if age < 40:
        return "<40"
    elif age < 65:
        return "40_64"
    else:
        return "65plus"
    
#cinsiyet normalize etme
def normalize_gender(gender_value):
    """Cinsiyet değerini Türkçe'ye çevirir"""
    if pd.isna(gender_value):
        return "Bilinmeyen"
    
    gender_str = str(gender_value).upper().strip()
    
    if gender_str in ['F', 'FEMALE', 'KADIN']:
        return "Kadın"
    elif gender_str in ['M', 'MALE', 'ERKEK']:
        return "Erkek"
    else:
        return "Bilinmeyen"


# 2. VERİYİ YÜKLE

#3 ana tablo okunur
patients = pd.read_csv(f"{BASE_PATH}/patients.csv")
meds      = pd.read_csv(f"{BASE_PATH}/medications.csv")
obs       = pd.read_csv(f"{BASE_PATH}/observations.csv")

#boyutları ekrana basar
print("Veri yüklendi:")
print("patients:", patients.shape)
print("medications:", meds.shape)
print("observations:", obs.shape)

# Sütun isimlerini kontrol
print("\npatients columns:", patients.columns.tolist())
print("medications columns:", meds.columns.tolist())
print("observations columns:", obs.columns.tolist())

# Kolon isimlerini uyumlu hale getiriyorz (büyük harf varsayıyoruz)
patients.columns = [c.upper() for c in patients.columns]
meds.columns     = [c.upper() for c in meds.columns]
obs.columns      = [c.upper() for c in obs.columns]

# Tarih kolonları
for col in ["START", "STOP"]:
    if col in meds.columns:
        meds[col] = pd.to_datetime(meds[col])

if "DATE" in obs.columns:
    obs["DATE"] = pd.to_datetime(obs["DATE"])

if "BIRTHDATE" in patients.columns:
    patients["BIRTHDATE"] = pd.to_datetime(patients["BIRTHDATE"], errors="coerce")

# --- TZ(zaman bölgesi/timezone) Uyumsuzluğu için çözüm ---
if "START" in meds.columns:
    meds["START"] = meds["START"].dt.tz_localize(None)

if "STOP" in meds.columns:
    meds["STOP"] = meds["STOP"].dt.tz_localize(None)

if "DATE" in obs.columns:
    obs["DATE"] = obs["DATE"].dt.tz_localize(None)

if "BIRTHDATE" in patients.columns:
    patients["BIRTHDATE"] = patients["BIRTHDATE"].dt.tz_localize(None)



# 3. İLGİLİ LAB DEĞERLERİNİ SEÇ


print("\nÖrnek 20 observation DESCRIPTION değeri:")
print(obs["DESCRIPTION"].dropna().unique()[:20])

#hedef lab testkerini seçiyoruz, bu projede sadece 5 lab kullandık
TARGET_LABS = {
    "Alanine aminotransferase": "ALT",
    "Aspartate aminotransferase": "AST",
    "Creatinine": "CREATININE",
    "Potassium": "K",
    "Hemoglobin": "HB",
}

#lab açıklamasını kısa koda çeviriyoruz
#örn: Description iççinde "creatinine" geçşyorsa "CREATININE"
def map_lab(desc):
    if pd.isna(desc):
        return None
    for key, short in TARGET_LABS.items():
        if key.lower() in str(desc).lower():
            return short
    return None

obs["LAB_CODE"] = obs["DESCRIPTION"].apply(map_lab)
#lab tablosunda sadece seçilen testler kalır
lab_obs = obs[obs["LAB_CODE"].notna()].copy()
#nümerik değere dönüştürme
lab_obs["VALUE_NUM"] = pd.to_numeric(lab_obs["VALUE"], errors="coerce")
lab_obs = lab_obs[lab_obs["VALUE_NUM"].notna()]

print("\nSeçilen lab gözlemleri:", lab_obs.shape)
print("Kullanılan lab kodları:", lab_obs["LAB_CODE"].unique())


# 4. İLAÇ EPİZODLARI


# Hasta ID kolonlarını hizala
if "PATIENT" in meds.columns:
    meds = meds.rename(columns={"PATIENT": "PATIENT_ID"})
if "PATIENT" in lab_obs.columns:
    lab_obs = lab_obs.rename(columns={"PATIENT": "PATIENT_ID"})
if "ID" in patients.columns:
    patients = patients.rename(columns={"ID": "PATIENT_ID"})

meds["drug_group"] = meds["DESCRIPTION"].apply(simplify_drug_name)

# En sık 10 ilaç grubu ile sınırlayalım 
top_drugs = (
    meds["drug_group"]
    .value_counts()
    .head(10)
    .index
    .tolist()
)

meds_subset = meds[meds["drug_group"].isin(top_drugs)].copy()
print("\nEn sık 10 ilaç grubu:", top_drugs)
print("Seçilen medication satır sayısı:", meds_subset.shape[0])

# Demografi
demo_cols = ["PATIENT_ID"]
if "BIRTHDATE" in patients.columns:
    demo_cols.append("BIRTHDATE")
if "GENDER" in patients.columns:
    demo_cols.append("GENDER")
demo = patients[demo_cols].copy()

def compute_age_years(birthdate, ref_date):
    if pd.isna(birthdate) or pd.isna(ref_date):
        return np.nan
    return (ref_date - birthdate).days / 365.25

episodes = []
#her ilaç için epizod oluşturma
#her ilaç başlangıcı için:
for idx, row in meds_subset.iterrows():
    pid = row["PATIENT_ID"]
    start = row["START"]
    stop = row["STOP"]  #ilaç başlama tarihi
    drug_grp = row["drug_group"]

    if pd.isna(start):
        continue
    #bu noktadan önceki 30 güm
    baseline_start = start - timedelta(days=BASELINE_WINDOW_DAYS)
    #bu noktadan sonraki 30 gün:
    followup_end   = start + timedelta(days=FOLLOWUP_WINDOW_DAYS)

    labs_patient = lab_obs[lab_obs["PATIENT_ID"] == pid]
    #bu pencereler içindeki lab değerlerini al
    baseline_labs = labs_patient[
        (labs_patient["DATE"] >= baseline_start) &
        (labs_patient["DATE"] <  start)
    ]

    followup_labs = labs_patient[
        (labs_patient["DATE"] >= start) &
        (labs_patient["DATE"] <= followup_end)
    ]

    if baseline_labs.empty or followup_labs.empty:
        continue

    pinfo = demo[demo["PATIENT_ID"] == pid]
    if not pinfo.empty:
        pinfo = pinfo.iloc[0]
        if "BIRTHDATE" in pinfo:
            age = compute_age_years(pinfo["BIRTHDATE"], start)
            age_grp = age_group(age) if not np.isnan(age) else "NA"
        else:
            age_grp = "NA"
        # Cinsiyet değerini Türkçe'ye çevir
        cinsiyet = normalize_gender(pinfo.get("GENDER", None))
    else:
        age_grp = "NA"
        cinsiyet = "Bilinmeyen"

    ep = {
        "PATIENT_ID": pid,
        "drug_group": drug_grp,
        "age_group": age_grp,
        "cinsiyet": cinsiyet,
    }

    for lab_code in TARGET_LABS.values():
        base_vals = baseline_labs[baseline_labs["LAB_CODE"] == lab_code]["VALUE_NUM"]
        foll_vals = followup_labs[followup_labs["LAB_CODE"] == lab_code]["VALUE_NUM"]

        if base_vals.empty or foll_vals.empty:
            continue

        baseline_mean = base_vals.mean()
        followup_max  = foll_vals.max()
        change_abs = followup_max - baseline_mean
        change_pct = (change_abs / baseline_mean) * 100 if baseline_mean != 0 else np.nan

        ep[f"{lab_code}_baseline"]      = baseline_mean
        ep[f"{lab_code}_max_followup"]  = followup_max
        ep[f"{lab_code}_delta_pct"]     = change_pct
    #bir epizod oluştur
    episodes.append(ep)

episodes_df = pd.DataFrame(episodes)
print("\nOluşturulan epizod sayısı:", episodes_df.shape[0])
print(episodes_df.head())


# 5. SÜREKLİ LAB → KATEGORİK ITEM
#Apriori algoritması kategorik veri ister
#Bu nedenle her epizod bir market sepeti gibi düşünülür

def lab_flags_for_row(row):
    items = []
    items.append(f"DRUG_{row['drug_group']}")
    items.append(f"AGE_{row['age_group']}")
    items.append(f"CİNSİYET_{row['cinsiyet']}")

    for lab_code in TARGET_LABS.values():
        pct_col = f"{lab_code}_delta_pct"
        max_col = f"{lab_code}_max_followup"

        if pct_col not in row or pd.isna(row[pct_col]):
            continue

        pct = row[pct_col]

        if pct > 50:
            items.append(f"{lab_code}_RISE_50P")
        elif pct > 30:
            items.append(f"{lab_code}_RISE_30P")
        elif pct < -20:
            items.append(f"{lab_code}_DROP_20P")

        if max_col in row and not pd.isna(row[max_col]):
            val = row[max_col]
            if lab_code == "CREATININE" and val > 1.5:
                items.append("CREATININE_HIGH")
            if lab_code == "K" and val > 5.5:
                items.append("K_HIGH")
            if lab_code == "ALT" and val > 80:
                items.append("ALT_HIGH")
            if lab_code == "AST" and val > 80:
                items.append("AST_HIGH")
            if lab_code == "HB" and val < 10:
                items.append("HB_LOW")

    return items

episodes_df["items"] = episodes_df.apply(lab_flags_for_row, axis=1)

print("\nÖrnek item listeleri:")
print(episodes_df["items"].head())


# 6. ONE-HOT ENCODING
#Apriori için gerekli format: item -> 0/1

all_items = sorted({item for sublist in episodes_df["items"] for item in sublist})
print("\nToplam item sayısı:", len(all_items))

def items_to_row(item_list, all_items):
    row = {}
    for it in all_items:
        row[it] = 1 if it in item_list else 0
    return row


transactions_series = episodes_df["items"].apply(lambda x: items_to_row(x, all_items))
transactions_df = pd.DataFrame(list(transactions_series))

print(transactions_df.head())
print(transactions_df.sum())
print(transactions_df.dtypes)

print("Transaction matrix shape:", transactions_df.shape)

# 7. APRIORI + KURALLAR
#en az %1 destek max 4 elemanlı itemset

freq_itemsets = apriori(
    transactions_df,
    min_support=0.01,   
    use_colnames=True,
    max_len=4
)

print("\nSık itemset sayısı:", freq_itemsets.shape[0])

#birliktelik kuralları
rules = association_rules(
    freq_itemsets,
    metric="lift",
    min_threshold=1.2
)

def has_drug(ants):
    return any(str(it).startswith("DRUG_") for it in ants)
#sadece ilaç içeren kuralları filtrele
rules_drug = rules[rules["antecedents"].apply(has_drug)].copy()
rules_drug = rules_drug.sort_values("lift", ascending=False)

display_cols = ["antecedents", "consequents", "support", "confidence", "lift"]
#sonuçları yazdır
print("\nİlaç içeren en güçlü 20 kural:\n")
print(rules_drug[display_cols].head(20).to_string(index=False))

#özetle: 
# 1) Synthea veri setinden ilaç + lab değerlini aldık
# 2) Her ilaç başlangıcı için bir epizod oluşturduk.
# 3) Lab değişimlerini hesapladık
# 4) Bunları Apriori için katgeorik itemlere dönüştürdük
# 5) Apriori algoritması için ilaç -> laboratuvar değişimi ilişkilerini bulduk.
