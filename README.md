# MamanBébé Santé – Moteur de recherche documentaire (ISITCOM – 3ème Licence)

## Installation
```bash
python -m venv venv
venv\Scripts\activate        # Windows   (Linux/Mac : source venv/bin/activate)
pip install -r requirements.txt
```

## Lancement
```bash
streamlit run app.py
```
L'application s'ouvre sur http://localhost:8501

## Structure
```
moteur_recherche/
├── app.py            # Interface web Streamlit
├── moteur.py         # Prétraitement, index inversé, modèles (Booléen, TF-IDF, BM25)
├── corpus/           # 12 fiches santé maman & bébé .txt (1ère ligne = titre)
├── requirements.txt
├── README.md
└── RAPPORT.md        # Rapport (à compléter avec vos captures d'écran)
```

## Ajouter un document
Déposer un fichier `.txt` dans `corpus/` (titre sur la 1ère ligne, contenu ensuite) puis relancer l'application.
