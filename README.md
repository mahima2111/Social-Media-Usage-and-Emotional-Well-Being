# Social Media Usage and Emotional Well-Being — Streamlit App

Predicts a user's dominant emotion from social-media usage (tuned Random Forest).
Capstone project by Mahima J. Patel. train.csv, val.csv, test.csv (datasets), notebook and MDD report word are in this folder.

## Files in this folder
- `app.py` — the Streamlit web app (this is what gets deployed)
- `model.pkl` — ready-trained model, the app works immediately
- `train_model.py` — retrains `model.pkl` from the dataset (same method as the notebook)
- `requirements.txt` — Python libraries needed
- Notebook (.ipynb) and MDD report (.docx) for submission/viva

## Run on your laptop (VS Code, Windows)
1. Install **Python** (python.org, tick "Add Python to PATH") and **VS Code** (code.visualstudio.com) if not already installed.
2. In VS Code: **File → Open Folder…** and select THIS folder.
3. Open the terminal: **Terminal → New Terminal** (or press Ctrl + `).
4. Install libraries (only the first time):
   ```
   pip install -r requirements.txt
   ```
5. Start the app:
   ```
   streamlit run app.py
   ```
6. Your browser opens automatically at http://localhost:8501 — use the app there.
7. To stop the app, go back to the terminal and press **Ctrl + C**.

## Deploy free on Streamlit Community Cloud
You need your own free **GitHub** account and **Streamlit Community Cloud** account
(sign in at https://share.streamlit.io with GitHub). Nobody can create these for you.

Simplest setup (recommended): ONE GitHub repository containing all 3 project
folders, then create 3 apps from it.
1. Create a new **public** repository on GitHub, e.g. `capstone-streamlit-apps`.
2. Upload the 3 project folders to it (GitHub website: **Add file → Upload files**,
   drag the folders in, then **Commit changes**). Do NOT upload any file bigger
   than 100 MB (the fraud dataset is already excluded).
3. Go to https://share.streamlit.io → **Create app** → **Deploy a public app from GitHub**.
4. Select your repository and branch `main`.
5. **Main file path**: `1_Social_Media_Emotional_Wellbeing/app.py`
6. Click **Deploy**. After 2-5 minutes you get a public link like
   `https://your-app-name.streamlit.app` — this link is what you submit.
7. Repeat steps 3-6 for the other two folders, changing only the main file path.

## Common errors
- **`streamlit` is not recognized** → libraries not installed, or Python not on PATH.
  Run `pip install -r requirements.txt` again in the VS Code terminal, or use
  `python -m streamlit run app.py`.
- **ModuleNotFoundError** → run `pip install -r requirements.txt` in THIS folder's terminal.
- **model.pkl not found** → you opened the wrong folder in VS Code. Open the folder
  that contains `app.py` and `model.pkl` together.
- **Port 8501 already in use** → an old app is still running; press Ctrl + C in its
  terminal, or run `streamlit run app.py --server.port 8502`.
