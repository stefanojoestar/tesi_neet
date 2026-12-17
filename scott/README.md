# SCOTT – integrazione definitiva

App originale invariata byte per byte. Input da Qwen_Master_Validato.zip e Forecast_Master_Validato.zip; contesti confrontati con explain.zip ed EIRI con EIRI_Master_Validato.zip.

Estrarre in una nuova cartella. Da PowerShell nella cartella estratta:

```powershell
py -m pip install -r requirements.txt
ollama pull qwen2.5:3b
py -m streamlit run app/scott_app_v6_18_assist_final.py
```

Ollama deve essere in esecuzione. Le dashboard Tableau richiedono internet. Il file audio opzionale non è incluso: se si dispone dei diritti, copiare il proprio scott_theme.mp3 nella cartella app. Nessuna cronologia pregressa inclusa.

Controlli effettuati: sintassi Python, import backend, 460 contesti, identità byte dei JSON e dell'EIRI, 560 righe Outlook per 28 paesi, UK escluso dall'Outlook e conservato nei contesti storici. Streamlit e Ollama non verificati end-to-end in questo ambiente.
