
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title="MG‑OS Hybrid Demo — Real‑time Tracker + Semantic Map", layout="wide")

st.title("Meaning-Generation OS (MG‑OS) — Hybrid Demo")
st.caption("Real‑time structural indices (GDI / GCI / ESC) + 2D semantic map with jump g and coherence point s*. "
           "This is a **concept mock** using lightweight embeddings and energy; plug in your real models later.")

def seed_for(text):
    return abs(hash(text)) % (2**32 - 1)

def embed(text, dim=2):
    rng = np.random.default_rng(seed_for(text))
    return rng.normal(0, 1, size=(dim,)).astype(float)

def softmax(x, beta=1.0):
    z = x * beta
    z = z - np.max(z)
    e = np.exp(z)
    return e / np.sum(e)

def kl(p, q, eps=1e-9):
    p = np.clip(p, eps, 1.0); q = np.clip(q, eps, 1.0)
    return float(np.sum(p * (np.log(p) - np.log(q))))

def phi_bimodal(s, mu1, mu2, alpha=0.5):
    d1 = np.linalg.norm(s - mu1)**2
    d2 = np.linalg.norm(s - mu2)**2
    return -np.log(alpha * np.exp(-d1) + (1 - alpha) * np.exp(-d2))

def line_minimizer(mu1, mu2, alpha=0.5, num=401):
    d = mu2 - mu1
    L = np.linalg.norm(d)
    if L < 1e-9:
        return mu1.copy(), 0.0
    g = d / L
    ts = np.linspace(0.0, L, num)
    vals = [phi_bimodal(mu1 + t * g, mu1, mu2, alpha) for t in ts]
    i = int(np.argmin(vals))
    return mu1 + ts[i] * g, ts[i]

with st.sidebar:
    st.header("Controls")
    seed = st.slider("Random seed", 0, 9999, 42, 1)
    n_cores = st.slider("Number of semantic cores (K)", 3, 12, 6, 1)
    alpha = st.slider("α (mixture weight for μ₁)", 0.1, 0.9, 0.5, 0.05)
    beta = st.slider("β (sharpness for responsibilities)", 0.1, 8.0, 2.0, 0.1)
    noise = st.slider("Noise (toy embedding jitter)", 0.0, 1.0, 0.15, 0.05)
    x_range = st.slider("x-range", -8.0, 8.0, (-5.0, 5.0), 0.1)
    y_range = st.slider("y-range", -8.0, 8.0, (-5.0, 5.0), 0.1)

rng = np.random.default_rng(seed)
cores = rng.uniform(low=[x_range[0], y_range[0]], high=[x_range[1], y_range[1]], size=(n_cores, 2))

if "history" not in st.session_state:
    st.session_state.history = []

text = st.text_input("Enter text (or any token to simulate an event):", value="hello MG‑OS")
ingest = st.button("Ingest / Update")

base_emb = embed(text, dim=2)
jitter = np.random.default_rng(seed_for(text) ^ seed).normal(0, noise, size=2)
s = base_emb + jitter

dist2 = np.sum((cores - s)**2, axis=1)
sim = -dist2
r = softmax(sim, beta=beta)
centroid = np.sum(cores * r[:, None], axis=0)

top2 = np.argsort(r)[-2:][::-1]
mu1, mu2 = cores[top2[0]], cores[top2[1]]
s_star, t_star = line_minimizer(mu1, mu2, alpha=alpha)

if len(st.session_state.history) == 0:
    prev_s = s
    prev_r = r
    prev_centroid = centroid
else:
    prev = st.session_state.history[-1]
    prev_s = np.array(prev["s"])
    prev_r = np.array(prev["r"])
    prev_centroid = np.array(prev["centroid"])

embedding_drift = float(np.linalg.norm(s - prev_s))
logit_kl = kl(r, prev_r)
attention_shift = float(np.linalg.norm(centroid - prev_centroid))

def squash(x, scale=1.0):
    return float(1.0 - np.exp(-x/scale))

GDI = 0.5 * squash(embedding_drift, 1.5) + 0.3 * squash(logit_kl, 0.3) + 0.2 * squash(attention_shift, 1.0)
GCI = float(np.max(r) * (1.0 - np.sqrt(np.mean((r - 1.0/len(r))**2))))

def esc_score(s, refs):
    betas = [1.0, 1.5, 0.7]
    vals = []
    for i, b in enumerate(betas):
        vals.append(np.exp(-b * np.linalg.norm(s - refs[i])**2))
    prod = np.prod(vals)
    return float(prod ** (1.0/len(betas)))

refs = [centroid,
        0.5 * centroid + 0.5 * mu1,
        0.5 * centroid + 0.5 * mu2]
ESC = esc_score(s_star, refs)

if ingest:
    st.session_state.history.append({
        "s": s.tolist(), "r": r.tolist(),
        "GDI": GDI, "GCI": GCI, "ESC": ESC,
        "centroid": centroid.tolist()
    })

colL, colR = st.columns([1.1, 0.9])

with colL:
    fig = plt.figure(figsize=(6.5, 6.3))
    sizes = 200 * (0.2 + r)
    plt.scatter(cores[:,0], cores[:,1], s=sizes, marker='o', label="cores (K)")
    plt.scatter([s[0]],[s[1]], marker='x', s=120, label="current s")
    plt.scatter([centroid[0]],[centroid[1]], marker='^', s=140, label="attention centroid")
    plt.scatter([mu1[0]],[mu1[1]], marker='o', s=220, label="μ₁")
    plt.scatter([mu2[0]],[mu2[1]], marker='s', s=220, label="μ₂")
    plt.scatter([s_star[0]],[s_star[1]], marker='*', s=200, label="s* (coherence)")
    d = mu2 - mu1
    L = np.linalg.norm(d)
    if L > 1e-9:
        g = d / L
        mid = mu1 + 0.5 * d
        plt.arrow(mid[0]-0.6*g[0], mid[1]-0.6*g[1], 1.2*g[0], 1.2*g[1],
                  length_includes_head=True, head_width=0.12)
    plt.xlim(x_range); plt.ylim(y_range)
    plt.gca().set_aspect('equal', adjustable='box')
    plt.xlabel("x"); plt.ylabel("y")
    plt.title("2D Semantic Map — cores, s, centroid, jump g, and s*")
    plt.legend(loc="best", fontsize=8)
    plt.tight_layout()
    st.pyplot(fig)

with colR:
    st.subheader("Real‑time Indices")
    m1, m2, m3 = st.columns(3)
    m1.metric("GDI", f"{GDI:.3f}")
    m2.metric("GCI", f"{GCI:.3f}")
    m3.metric("ESC", f"{ESC:.3f}")
    st.caption("GDI: structure change | GCI: contribution/peak‑responsibility | ESC: multi‑agent resonance at s*")

    if len(st.session_state.history) > 0:
        hist = st.session_state.history
        xs = np.arange(1, len(hist)+1)
        gdi = [h['GDI'] for h in hist]
        gci = [h['GCI'] for h in hist]
        esc = [h['ESC'] for h in hist]

        fig_gdi = plt.figure(figsize=(5.2, 2.3))
        plt.plot(xs, gdi, marker='o')
        plt.title("GDI over events")
        plt.xlabel("event"); plt.ylabel("GDI")
        plt.tight_layout()
        st.pyplot(fig_gdi)

        fig_gci = plt.figure(figsize=(5.2, 2.3))
        plt.plot(xs, gci, marker='o')
        plt.title("GCI over events")
        plt.xlabel("event"); plt.ylabel("GCI")
        plt.tight_layout()
        st.pyplot(fig_gci)

        fig_esc = plt.figure(figsize=(5.2, 2.3))
        plt.plot(xs, esc, marker='o')
        plt.title("ESC over events")
        plt.xlabel("event"); plt.ylabel("ESC")
        plt.tight_layout()
        st.pyplot(fig_esc)

st.markdown("---")
st.markdown("**How to interpret**: Type a piece of text and press **Ingest** to log a new event. "
            "Watch the left map (cores, current point, jump, s*) and the right‑hand indices update. "
            "This mock uses toy embeddings; swap `embed()` and the energy functions with your real models to go production.")
