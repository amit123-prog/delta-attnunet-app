# DELTA-AttnUNet — Interactive Segmentation Web App

A simple, fast, interactive **Streamlit** website showcasing **DELTA-AttnUNet** (*Attention-Gated DenseNet-121 Segmentation inside DELTA-SHIELD*).

## Files
- `app.py` — Main Streamlit web application
- `requirements.txt` — Lightweight Python dependencies for Streamlit Community Cloud
- `README.md` — Deployment guide

## 1. Run Locally (Optional)
```bash
pip install -r requirements.txt
streamlit run app.py
```

## 2. Host Free on Streamlit.io (`share.streamlit.io`)
1. Create a new public GitHub repository under your account (e.g., `delta-attnunet-app`).
2. Upload `app.py`, `requirements.txt`, and `README.md` to the root of that repository.
3. Go to **https://share.streamlit.io** and sign in with GitHub.
4. Click **New app**, select your repository, branch (`main`), and main file path (`app.py`), then click **Deploy**.

Your public website link will be live in about 1–2 minutes.
