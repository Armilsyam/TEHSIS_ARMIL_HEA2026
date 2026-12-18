import numpy as np
import pandas as pd

ELEMENTS = ["Fe", "Cr", "Ni", "Mo", "Al"]
ELEMENT_PCT_COLS = [f"{el}_(%)" for el in ELEMENTS]
R_GAS = 8.314

ATOMIC_RADIUS_PM = np.array([124.1, 124.9, 124.6, 136.3, 143.2], dtype=float)
MELTING_TEMP_K   = np.array([1811.0, 2180.0, 1728.0, 2896.0, 933.5], dtype=float)
VEC_ELEM         = np.array([8.0, 6.0, 10.0, 6.0, 3.0], dtype=float)
COST_USD_KG      = np.array([1.5, 10.0, 18.0, 45.0, 2.5], dtype=float)

H_MIX_MATRIX = np.array([
    [  0.0,  -1.0,  -2.0,  -2.0, -11.0],
    [ -1.0,   0.0,  -7.0,   0.0, -10.0],
    [ -2.0,  -7.0,   0.0,  -7.0, -22.0],
    [ -2.0,   0.0,  -7.0,   0.0,  -5.0],
    [-11.0, -10.0, -22.0,  -5.0,   0.0],
], dtype=float)

def hitung_fisika(fracs: np.ndarray, conservative_factor: float = 0.53) -> pd.DataFrame:
    x = np.atleast_2d(np.clip(fracs, 1e-8, 1.0))
    x = x / np.sum(x, axis=1, keepdims=True)
    n = x.shape[0]
    dh = np.zeros(n)
    for i in range(5):
        for j in range(i + 1, 5):
            dh += 4.0 * H_MIX_MATRIX[i, j] * x[:, i] * x[:, j]
    ds = -R_GAS * np.sum(x * np.log(x + 1e-12), axis=1)
    tm = np.sum(x * MELTING_TEMP_K, axis=1)
    omega_eksak = (tm * ds) / (np.abs(dh) * 1000.0 + 1e-9)
    omega_rep = omega_eksak * conservative_factor
    r_bar = np.sum(x * ATOMIC_RADIUS_PM, axis=1, keepdims=True)
    delta = np.sqrt(np.sum(x * ((1.0 - ATOMIC_RADIUS_PM / r_bar) ** 2), axis=1)) * 100.0
    vec = np.sum(x * VEC_ELEM, axis=1)
    fasa = np.where(vec < 6.87, "BCC", np.where(vec < 8.0, "BCC+FCC", "FCC"))
    bcc_bonus = np.where(vec < 6.87, 185.0, np.where(vec < 8.0, 80.0, -40.0))
    yield_est = (
        420.0 * x[:, 0] + 550.0 * x[:, 1] + 380.0 * x[:, 2]
        + 3100.0 * x[:, 3] + 2650.0 * x[:, 4] + 65.0 * delta + bcc_bonus
    )
    cost_usd = np.sum(x * COST_USD_KG, axis=1)
    pelanggaran = (dh < -15.0) | (dh > 5.0) | (ds < 1.5 * R_GAS) | (omega_rep < 1.10) | (delta > 6.60)
    valid_fisika = ~pelanggaran

    rad_score   = np.clip((ds / R_GAS) * 45.0 + (7.5 - np.abs(vec - 6.2)) * 4.0, 0, 100)
    creep_score = np.clip((tm / 2200.0) * 75.0 + x[:, 3] * 120.0, 0, 100)
    corr_score  = np.clip(x[:, 1] * 280.0 + x[:, 4] * 150.0 + x[:, 3] * 90.0, 0, 100)
    mech_score  = np.clip((yield_est / 1500.0) * 100.0, 0, 100)
    nfi_score   = np.round((rad_score + creep_score + corr_score + mech_score) / 4.0, 1)

    return pd.DataFrame({
        "Fe_(%)": np.round(x[:, 0] * 100, 2),
        "Cr_(%)": np.round(x[:, 1] * 100, 2),
        "Ni_(%)": np.round(x[:, 2] * 100, 2),
        "Mo_(%)": np.round(x[:, 3] * 100, 2),
        "Al_(%)": np.round(x[:, 4] * 100, 2),
        "Tm_(K)": np.round(tm, 1),
        "dH_mix": np.round(dh, 2),
        "dS_mix": np.round(ds, 2),
        "Omega_Rep": np.round(omega_rep, 2),
        "Omega_Eksak": np.round(omega_eksak, 2),
        "Delta_(%)": np.round(delta, 2),
        "VEC": np.round(vec, 2),
        "Fasa": fasa,
        "Yield_MPa": np.round(yield_est, 1),
        "Biaya_USD_kg": np.round(cost_usd, 2),
        "NFI_Score": nfi_score,
        "Valid_Fisika": valid_fisika
    })

def bangkitkan_data_primer_sintetis(n_samples: int = 10000, seed: int = 42, spread: float = 1.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    z = rng.normal(0, 1, size=(n_samples, 5))
    center = np.array([1.45, 0.72, 0.05, -0.85, 0.35])
    scale  = np.array([0.28, 0.25, 0.32, 0.45, 0.42]) * spread
    logits = center + z * scale
    exp_l  = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    fracs  = exp_l / np.sum(exp_l, axis=1, keepdims=True)

    df_p = hitung_fisika(fracs)
    df_p["Yield_MPa"] = np.round(df_p["Yield_MPa"] + rng.normal(0, 7.5, size=n_samples), 1)
    df_p.insert(0, "Record_ID", [f"HEA-SYN-{i+1:05d}" for i in range(n_samples)])
    df_p["Jenis_Data"] = "Sintetis_Softmax_GAN"
    df_p["Sumber_Data"] = "Internal_Generator_v6.1"
    return df_p

# Jalankan & simpan
df_10k = bangkitkan_data_primer_sintetis(n_samples=10000, seed=42, spread=1.0)
df_10k.to_csv("Data_Baru_HEA_10000.csv", index=False)
