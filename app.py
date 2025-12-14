# -*- coding: utf-8 -*-
import streamlit as st
import pandas as pd
import numpy as np
from datetime import timedelta
from mlxtend.frequent_patterns import apriori, association_rules


# 0. STREAMLIT AYARLARI


st.set_page_config(
    page_title="İlaç - Kan Değeri Apriori Analizi",
    layout="wide"
)

st.title("💊 İlaç – Kan Değeri Apriori Analizi Dashboard")
st.markdown(
    """
Bu arayüz, **ilaç kullanımı + laboratuvar değerleri** üzerinden oluşturduğunuz 
**epizodlar** ve **Apriori birliktelik kurallarını** etkileşimli olarak incelemenizi sağlar.
"""
)


# 1. FONKSİYONLAR

TARGET_LABS = {
    "Alanine aminotransferase": "ALT",
    "Aspartate aminotransferase": "AST",
    "Creatinine": "CREATININE",
    "Potassium": "K",
    "Hemoglobin": "HB",
}

def simplify_drug_name(desc: str) -> str:
    if pd.isna(desc):
        return "UNKNOWN_DRUG"
    name = str(desc).upper().split("(")[0].split(",")[0]
    words = name.split()
    return words[0] if words else "UNKNOWN_DRUG"

def age_group(age):
    if age < 40: return "<40"
    elif age < 65: return "40_64"
    else: return "65plus"

def normalize_gender(gender_value):
    if pd.isna(gender_value): return "Bilinmeyen"
    g = str(gender_value).upper().strip()
    if g in ["F", "FEMALE", "KADIN"]: return "Kadın"
    if g in ["M", "MALE", "ERKEK"]: return "Erkek"
    return "Bilinmeyen"

def map_lab(desc):
    if pd.isna(desc): return None
    for key, short in TARGET_LABS.items():
        if key.lower() in str(desc).lower():
            return short
    return None

def compute_age_years(birthdate, ref_date):
    if pd.isna(birthdate) or pd.isna(ref_date): return np.nan
    return (ref_date - birthdate).days / 365.25

def lab_flags_for_row(row):
    items = []
    items.append(f"DRUG_{row['drug_group']}")
    items.append(f"AGE_{row['age_group']}")
    items.append(f"CİNSİYET_{row['cinsiyet']}")

    for lab_code in TARGET_LABS.values():
        pct_col = f"{lab_code}_delta_pct"
        max_col = f"{lab_code}_max_followup"

        if pct_col not in row or pd.isna(row.get(pct_col)): continue
        pct = row[pct_col]

        if pct > 50: items.append(f"{lab_code}_RISE_50P")
        elif pct > 30: items.append(f"{lab_code}_RISE_30P")
        elif pct < -20: items.append(f"{lab_code}_DROP_20P")

        if max_col in row and not pd.isna(row[max_col]):
            val = row[max_col]
            if lab_code == "CREATININE" and val > 1.5: items.append("CREATININE_HIGH")
            if lab_code == "K" and val > 5.5: items.append("K_HIGH")
            if lab_code == "ALT" and val > 80: items.append("ALT_HIGH")
            if lab_code == "AST" and val > 80: items.append("AST_HIGH")
            if lab_code == "HB" and val < 10: items.append("HB_LOW")

    return items

def items_to_row(item_list, all_items):
    return {it: 1 if it in item_list else 0 for it in all_items}

def itemset_to_str(itemset):
    return ", ".join(sorted(list(itemset)))

def has_drug(ants):
    return any(str(it).startswith("DRUG_") for it in ants)


# TÜRKÇE ÇEVİRİ


def translate_item(item):
    if item.startswith("DRUG_"):
        return f"Bu ilacı kullanan kişiler: {item.replace('DRUG_', '')}"

    if item.startswith("AGE_"):
        age = item.replace("AGE_", "")
        if age == "<40": return "40 yaşından küçük bireylerde"
        if age == "40_64": return "40–64 yaş arasındaki bireylerde"
        if age == "65plus": return "65 yaş ve üzeri bireylerde"
        return f"{age} yaş grubunda"

    if item.startswith("CİNSİYET_"):
        return f"{item.replace('CİNSİYET_', '')} bireylerde"

    if item.endswith("_RISE_50P"): return f"{item.replace('_RISE_50P','')} değerinde %50’den fazla artış"
    if item.endswith("_RISE_30P"): return f"{item.replace('_RISE_30P','')} değerinde %30’dan fazla artış"
    if item.endswith("_DROP_20P"): return f"{item.replace('_DROP_20P','')} değerinde %20’den fazla düşüş"

    if item == "CREATININE_HIGH": return "Kreatinin yüksek seyretmiştir (>1.5)"
    if item == "K_HIGH": return "Potasyum yüksek seyretmiştir (>5.5)"
    if item == "ALT_HIGH": return "ALT seviyesi yüksek bulunmuştur (>80)"
    if item == "AST_HIGH": return "AST seviyesi yüksek bulunmuştur (>80)"
    if item == "HB_LOW": return "Hemoglobin düşük bulunmuştur (<10)"

    return item

def translate_itemset(itemset):
    return ", ".join(translate_item(it) for it in itemset)

# VERİ HAZIRLIK


@st.cache_data(show_spinner=False)
def prepare_data(base_path, baseline_window_days=30, followup_window_days=30):

    patients = pd.read_csv(f"{base_path}/patients.csv")
    meds = pd.read_csv(f"{base_path}/medications.csv")
    obs = pd.read_csv(f"{base_path}/observations.csv")

    patients.columns = [c.upper() for c in patients.columns]
    meds.columns = [c.upper() for c in meds.columns]
    obs.columns = [c.upper() for c in obs.columns]

    for col in ["START", "STOP"]:
        if col in meds.columns:
            meds[col] = pd.to_datetime(meds[col]).dt.tz_localize(None)

    if "DATE" in obs.columns:
        obs["DATE"] = pd.to_datetime(obs["DATE"]).dt.tz_localize(None)

    if "BIRTHDATE" in patients.columns:
        patients["BIRTHDATE"] = pd.to_datetime(patients["BIRTHDATE"], errors="coerce").dt.tz_localize(None)

    obs["LAB_CODE"] = obs["DESCRIPTION"].apply(map_lab)
    lab_obs = obs[obs["LAB_CODE"].notna()].copy()
    lab_obs["VALUE_NUM"] = pd.to_numeric(lab_obs["VALUE"], errors="coerce")
    lab_obs = lab_obs[lab_obs["VALUE_NUM"].notna()]

    if "PATIENT" in meds.columns:
        meds = meds.rename(columns={"PATIENT": "PATIENT_ID"})
    if "PATIENT" in lab_obs.columns:
        lab_obs = lab_obs.rename(columns={"PATIENT": "PATIENT_ID"})
    if "ID" in patients.columns:
        patients = patients.rename(columns={"ID": "PATIENT_ID"})

    meds["drug_group"] = meds["DESCRIPTION"].apply(simplify_drug_name)

    top_drugs = meds["drug_group"].value_counts().head(10).index.tolist()
    meds_subset = meds[meds["drug_group"].isin(top_drugs)].copy()

    demo = patients[["PATIENT_ID", "BIRTHDATE", "GENDER"]].copy()

    episodes = []

    for idx, row in meds_subset.iterrows():
        pid = row["PATIENT_ID"]
        start = row["START"]
        drug_grp = row["drug_group"]

        if pd.isna(start): continue

        baseline_start = start - timedelta(days=baseline_window_days)
        followup_end = start + timedelta(days=followup_window_days)

        labs_patient = lab_obs[lab_obs["PATIENT_ID"] == pid]

        baseline_labs = labs_patient[(labs_patient["DATE"] >= baseline_start) & (labs_patient["DATE"] < start)]
        followup_labs = labs_patient[(labs_patient["DATE"] >= start) & (labs_patient["DATE"] <= followup_end)]

        if baseline_labs.empty or followup_labs.empty: continue

        pinfo = demo[demo["PATIENT_ID"] == pid]
        if not pinfo.empty:
            pinfo = pinfo.iloc[0]
            age = compute_age_years(pinfo["BIRTHDATE"], start)
            age_grp = age_group(age) if not np.isnan(age) else "NA"
            cinsiyet = normalize_gender(pinfo["GENDER"])
        else:
            age_grp, cinsiyet = "NA", "Bilinmeyen"

        ep = {
            "PATIENT_ID": pid,
            "drug_group": drug_grp,
            "age_group": age_grp,
            "cinsiyet": cinsiyet,
        }

        for lab_code in TARGET_LABS.values():
            base_vals = baseline_labs[baseline_labs["LAB_CODE"] == lab_code]["VALUE_NUM"]
            foll_vals = followup_labs[followup_labs["LAB_CODE"] == lab_code]["VALUE_NUM"]

            if base_vals.empty or foll_vals.empty: continue

            baseline_mean = base_vals.mean()
            followup_max = foll_vals.max()
            change_pct = ((followup_max - baseline_mean) / baseline_mean) * 100 if baseline_mean != 0 else np.nan

            ep[f"{lab_code}_baseline"] = baseline_mean
            ep[f"{lab_code}_max_followup"] = followup_max
            ep[f"{lab_code}_delta_pct"] = change_pct

        episodes.append(ep)

    episodes_df = pd.DataFrame(episodes)

    episodes_df["items"] = episodes_df.apply(lab_flags_for_row, axis=1)

    all_items = sorted({item for sublist in episodes_df["items"] for item in sublist})
    transactions_df = pd.DataFrame([items_to_row(x, all_items) for x in episodes_df["items"]])

    return episodes_df, transactions_df, all_items


# APRIORI ÇALIŞTIRMA


@st.cache_data(show_spinner=False)
def run_apriori(transactions_df, min_support=0.01, min_lift=1.2, min_conf=0.0, max_len=4):

    freq_itemsets = apriori(
        transactions_df,
        min_support=min_support,
        use_colnames=True,
        max_len=max_len
    )

    if freq_itemsets.empty: return pd.DataFrame()

    rules = association_rules(freq_itemsets, metric="lift", min_threshold=min_lift)
    if rules.empty: return pd.DataFrame()

    rules = rules[rules["confidence"] >= min_conf]
    rules = rules[rules["antecedents"].apply(has_drug)]
    if rules.empty: return pd.DataFrame()

    rules["antecedents_str"] = rules["antecedents"].apply(itemset_to_str)
    rules["consequents_str"] = rules["consequents"].apply(itemset_to_str)

    return rules.sort_values("lift", ascending=False)



# 3. SIDEBAR AYARLARI


st.sidebar.header("⚙ Ayarlar")

base_path = st.sidebar.text_input("Synthea CSV klasör yolu", value=r"C:\synthea_csv")

baseline_days = st.sidebar.slider("Bazal pencere (gün)", 7, 90, 30)
followup_days = st.sidebar.slider("Takip penceresi (gün)", 7, 90, 30)

st.sidebar.markdown("---")
st.sidebar.subheader("Apriori Parametreleri")

min_support = st.sidebar.slider("Min support", 0.005, 0.3, 0.01, 0.005)
min_conf = st.sidebar.slider("Min confidence", 0.1, 1.0, 0.3, 0.05)
min_lift = st.sidebar.slider("Min lift", 1.0, 5.0, 1.2, 0.1)
max_len = st.sidebar.slider("Max itemset length", 2, 5, 4)
top_n = st.sidebar.slider("Gösterilecek kural sayısı", 5, 100, 20)

run_button = st.sidebar.button("🔍 Analizi Çalıştır")


# 4. ANA AKIŞ


if not run_button:

    st.info("Soldan ayarları yapıp **'Analizi Çalıştır'** butonuna basabilirsin.")

else:
    try:
        with st.spinner("Veri hazırlanıyor..."):
            episodes_df, transactions_df, all_items = prepare_data(
                base_path, baseline_days, followup_days
            )

        st.success(f"Epizod sayısı: {episodes_df.shape[0]}")

        st.subheader("📂 Epizod Örnekleri")
        st.dataframe(episodes_df.head(10))

        with st.spinner("Apriori kuralları çıkarılıyor..."):
            rules_df = run_apriori(
                transactions_df, min_support, min_lift, min_conf, max_len
            )

        if rules_df.empty:
            st.warning("Hiç kural bulunamadı. Parametreleri düşürmeyi deneyin.")
        else:

            # İlaç filtresi
            drug_names = sorted(
                {
                    it.split("_", 1)[1]
                    for ants in rules_df["antecedents"]
                    for it in ants
                    if it.startswith("DRUG_")
                }
            )

            selected_drug = st.selectbox("İlaç filtresi:", ["Hepsi"] + drug_names)

            if selected_drug != "Hepsi":
                rules_df = rules_df[
                    rules_df["antecedents_str"].str.contains(f"DRUG_{selected_drug}")
                ]

            rules_df = rules_df.reset_index(drop=True)
            top_rules = rules_df.head(top_n)

            st.subheader("📊 Kurallar")
            st.dataframe(top_rules[[
                "antecedents_str","consequents_str","support","confidence","lift"
            ]])

            st.subheader("📝 Kuralların Türkçe Açıklamaları")

            for _, row in top_rules.iterrows():
                ant_tr = translate_itemset(row["antecedents"])
                cons_tr = translate_itemset(row["consequents"])

                st.markdown(
                    f"**• {ant_tr}**, sonuç olarak **{cons_tr}** gözlemlenmiştir. "
                    f"(destek={row['support']:.3f}, güven={row['confidence']:.2f}, lift={row['lift']:.2f})"
                )

    except Exception as e:
        st.error(f"Hata oluştu: {e}")
