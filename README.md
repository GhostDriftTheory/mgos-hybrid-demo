# MG-OS Hybrid Demo — Real-time Tracker + Semantic Map

This is an interactive demo of the **Meaning-Generation OS (MG-OS)**.  
It displays structural indices in real time — **GDI** (Ghost Drift Index), **GCI** (Contribution Index), and **ESC** (Existential Coherence Score) — while visualizing the semantic space, jump direction **g**, and coherence point **s\***.

![demo_screenshot](docs/demo_screenshot.png)

---

## 🚀 Features
- **Real-time indices**: GDI / GCI / ESC updated with each event
- **Semantic map**: plots cores, current point s, centroid, jump g, and coherence point s\*
- **Browser-ready**: runs without installation (Streamlit Cloud ready)
- **Customizable**: replace `embed()` and energy functions for production use

---

## 📖 Background
MG-OS is an operating system for meaning generation, built on the Ghost Drift Theory.

- **GDI**: structural change metric based on embedding drift, attention distribution change, and centroid shift
- **GCI**: strength of contribution to semantic cores
- **ESC**: resonance score from multiple agent perspectives

For more details on the theory:
- [Ghost Drift Theory Preprint](link_to_preprint)
- [Related Patents](link_to_patent)

---

## 🖥️ Run Locally
```bash
git clone https://github.com/yourname/mgos-hybrid-demo.git
cd mgos-hybrid-demo
pip install -r requirements.txt
streamlit run mgos_hybrid_demo.py
```

---

## ☁️ Try on Streamlit Cloud
[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](YOUR_STREAMLIT_APP_URL)

---

## 📂 Project Structure
```
mgos_hybrid_demo.py   # Main demo app
requirements.txt      # Dependencies
docs/
  └─ demo_screenshot.png  # Screenshot of the demo
```

---

## 📜 License
MIT License
