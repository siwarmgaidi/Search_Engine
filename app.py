
import os
import streamlit as st
from moteur import MoteurRecherche, load_corpus

CORPUS_DIR = os.path.join(os.path.dirname(__file__), "corpus")

st.set_page_config(page_title="MamanBébé Santé", page_icon="🍼", layout="wide")

# ------------------------------------------------------------------ Style (thème doux)
st.markdown("""
<style>
.hero {background: linear-gradient(135deg,#ffe3ec 0%,#e3f2fd 100%);
       padding: 28px 32px; border-radius: 18px; margin-bottom: 18px;}
.hero h1 {color:#c2185b; margin:0 0 6px 0;}
.hero p {color:#37474f; margin:0; font-size:1.05rem;}
.card-info {background:#fff8e1; border-left:6px solid #ffb300; padding:12px 16px;
            border-radius:8px; color:#4e342e;}
.score {display:inline-block; background:#fce4ec; color:#ad1457; padding:2px 12px;
        border-radius:12px; font-weight:600;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def charger_moteur(stemming):
    return MoteurRecherche(load_corpus(CORPUS_DIR), use_stemming=stemming)


# ---------------------------------------------------------------- Barre latérale
with st.sidebar:
    st.header("⚙️ Réglages")
    modele = st.radio("Mode de recherche", ["TF-IDF", "BM25", "Booléen"],
                      help="TF-IDF : similarité cosinus. BM25 : modèle probabiliste. "
                           "Booléen : opérateurs AND / OR / NOT.")
    top_k = st.slider("Nombre de résultats", 1, 12, 5)
    stemming = st.checkbox("Reconnaître les variantes d'un mot (stemming)", value=True,
                           help="« allaiter », « allaitement » → même racine")
    moteur = charger_moteur(stemming)
    st.divider()
    st.subheader("📊 Notre index")
    s = moteur.stats()
    st.metric("Fiches santé", s["documents"])
    st.metric("Termes uniques", s["termes_uniques"])
    st.metric("Longueur moyenne (termes)", s["longueur_moyenne"])

# ------------------------------------------------------------------ En-tête
st.markdown("""
<div class="hero">
  <h1>🍼 MamanBébé Santé</h1>
  <p>Le moteur de recherche qui répond aux questions des jeunes mamans :
  allaitement, sommeil, fièvre, vaccins, récupération après l'accouchement…</p>
</div>
""", unsafe_allow_html=True)

tab_search, tab_home, tab_corpus, tab_index = st.tabs(
    ["🔍 Recherche", "🏠 Accueil", "📚 Fiches santé", "🗂️ Index inversé"])

# ------------------------------------------------------------------ Accueil
with tab_home:
    st.subheader("Bienvenue 👋")
    st.write("""
Devenir maman, c'est beaucoup de joie… et beaucoup de questions. Ce moteur de recherche
rassemble **12 fiches d'information santé** sur les soins du bébé et sur la santé de la maman.
Tapez quelques mots-clés et il vous renvoie les fiches les plus utiles, classées par pertinence.

**Comment ça marche ?**
1. **Prétraitement** : minuscules, découpage en mots, suppression des mots vides (« le », « de »…), racines des mots.
2. **Index inversé** : pour chaque mot, la liste des fiches où il apparaît.
3. **Trois modes de recherche** : Booléen, TF-IDF (similarité cosinus) et BM25.
4. **Classement** : les fiches sont triées par score décroissant.
    """)
    st.markdown("**Essayez par exemple :**")
    c1, c2, c3 = st.columns(3)
    c1.info("`allaiter bébé lait`\n\n`fièvre bébé`")
    c2.info("`tristesse maman fatigue`\n\n`sommeil bébé dos`")
    c3.info("Booléen :\n\n`fièvre AND bébé`\n\n`allaitement OR biberon`")
    st.markdown("""
<div class="card-info">⚠️ <b>Important :</b> ce site est un projet pédagogique. Les informations sont
générales et ne remplacent pas l'avis d'un médecin, d'une sage-femme ou d'un pédiatre.
En cas d'urgence ou d'inquiétude, appelez les secours ou votre médecin.</div>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------ Corpus
with tab_corpus:
    st.subheader(f"Nos {len(moteur.docs)} fiches santé")
    for d in moteur.docs:
        with st.expander(f"📄 {d['title']}"):
            st.write(d["content"])
            st.caption(f"Fichier : {d['file']}")

# ------------------------------------------------------------------ Index inversé
with tab_index:
    st.subheader("Visualisation de l'index inversé")
    st.caption("Chaque mot (sa racine) pointe vers les fiches qui le contiennent. "
               "df = nombre de fiches ; tf = nombre d'occurrences dans la fiche.")
    filtre = st.text_input("Filtrer les termes (début du mot)", "")
    lignes = [{"Terme (racine)": t, "df": len(p), "idf": round(moteur.idf[t], 3),
               "Postings (fiche : tf)": ", ".join(f"{d + 1}:{tf}" for d, tf in sorted(p.items()))}
              for t, p in sorted(moteur.index.items()) if t.startswith(filtre.lower())]
    st.dataframe(lignes, width="stretch", height=400)

# ------------------------------------------------------------------ Recherche
with tab_search:
    with st.form("recherche"):
        col1, col2 = st.columns([5, 1])
        requete = col1.text_input("Requête", placeholder="Ex. : fièvre bébé, allaiter, baby blues…",
                                  label_visibility="collapsed")
        col2.form_submit_button("Rechercher", width="stretch")

    if modele == "Booléen":
        st.caption("Opérateurs : `AND`, `OR`, `NOT` (ex. `fièvre AND bébé NOT vaccin`)")

    if requete.strip():
        resultats = moteur.search(requete, modele)
        st.write(f"**{len(resultats)} fiche(s) trouvée(s)** — modèle : *{modele}*")
        if not resultats:
            st.warning("Aucune fiche ne correspond. Essayez d'autres mots-clés.")
        for rang, (doc_id, score) in enumerate(resultats[:top_k], start=1):
            d = moteur.docs[doc_id]
            with st.container(border=True):
                st.markdown(f"### {rang}. {d['title']}")
                st.markdown(moteur.snippet(doc_id, requete))
                if score is not None:
                    label = "Score de similarité (cosinus)" if modele == "TF-IDF" else "Score BM25"
                    st.markdown(f"{label} : <span class='score'>{score:.4f}</span>",
                                unsafe_allow_html=True)
                    if modele == "TF-IDF":
                        st.progress(min(float(score), 1.0))
                with st.expander("Lire la fiche complète"):
                    st.write(d["content"])
    else:
        st.caption("Saisissez une requête ci-dessus pour lancer la recherche.")
