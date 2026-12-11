
import math
import os
import re
import unicodedata
from collections import defaultdict

try:                                    # Stemmer français (aucun téléchargement requis)
    from nltk.stem.snowball import FrenchStemmer
    _STEMMER = FrenchStemmer()
except Exception:                       # nltk absent : on continue sans stemming
    _STEMMER = None

# ---------------------------------------------------------------- Mots vides
STOPWORDS = set("""
a à au aux avec ce ces cet cette ceux chaque ci comme comment dans de des du donc dont elle elles en
entre est et été étaient était étant être eu fait faire fut il ils je la le les leur leurs lors lui ma
mais me même mes moi mon ne ni nos notre nous on ou où par parmi pas peu peut pour pourquoi qu que quel
quelle quels quelles qui quoi sa sans se ses si son sont sous sur ta te tes toi ton tous tout toute
toutes très tu un une unes uns vers votre vos vous y d l j m n s t c qu aussi ainsi alors après avant
bien car cela celle celui depuis encore était étaient ont plus puis sera seront soit tandis tel
""".split())


# ------------------------------------------------------------ Prétraitement
def tokenize(text):
    """Minuscules + découpage en mots (gère l'apostrophe : l'IA -> l, ia)."""
    text = text.lower().replace("’", "'")
    return re.findall(r"[^\W_]+", text, flags=re.UNICODE)


def stem(word):
    return _STEMMER.stem(word) if _STEMMER else word


def preprocess(text, use_stemming=True):
    """Retourne la liste des termes normalisés (sans mots vides)."""
    tokens = [t for t in tokenize(text) if t not in STOPWORDS and len(t) > 1]
    return [stem(t) if use_stemming else t for t in tokens]


# ------------------------------------------------------------------ Corpus
def load_corpus(folder):
    """Chaque fichier .txt : 1ère ligne = titre, le reste = contenu."""
    docs = []
    for i, name in enumerate(sorted(os.listdir(folder))):
        if not name.endswith(".txt"):
            continue
        with open(os.path.join(folder, name), encoding="utf-8") as f:
            lines = f.read().strip().split("\n", 1)
        docs.append({"id": len(docs), "file": name,
                     "title": lines[0].strip(),
                     "content": lines[1].strip() if len(lines) > 1 else ""})
    return docs


# ------------------------------------------------------------------ Moteur
class MoteurRecherche:
    def __init__(self, docs, use_stemming=True, k1=1.5, b=0.75):
        self.docs = docs
        self.N = len(docs)
        self.use_stemming = use_stemming
        self.k1, self.b = k1, b
        self._build_index()

    # --- Index inversé : terme -> {id_doc: fréquence du terme (tf)}
    def _build_index(self):
        self.index = defaultdict(dict)
        self.doc_len = {}
        for d in self.docs:
            terms = preprocess(d["title"] + " " + d["content"], self.use_stemming)
            self.doc_len[d["id"]] = len(terms)
            for t in terms:
                self.index[t][d["id"]] = self.index[t].get(d["id"], 0) + 1
        self.avgdl = sum(self.doc_len.values()) / max(self.N, 1)

        # idf lissé : log((N+1)/(df+1)) + 1  (toujours > 0)
        self.idf = {t: math.log((self.N + 1) / (len(p) + 1)) + 1
                    for t, p in self.index.items()}

        # poids TF-IDF des documents : (1 + log tf) * idf, et normes pour le cosinus
        self.norm = defaultdict(float)
        for t, postings in self.index.items():
            for d, tf in postings.items():
                self.norm[d] += ((1 + math.log(tf)) * self.idf[t]) ** 2
        self.norm = {d: math.sqrt(v) for d, v in self.norm.items()}

    def query_terms(self, query):
        return preprocess(query, self.use_stemming)

    # --- Modèle vectoriel TF-IDF + similarité cosinus
    def search_tfidf(self, query):
        q_terms = self.query_terms(query)
        q_tf = defaultdict(int)
        for t in q_terms:
            q_tf[t] += 1
        wq = {t: (1 + math.log(tf)) * self.idf[t] for t, tf in q_tf.items() if t in self.idf}
        q_norm = math.sqrt(sum(w * w for w in wq.values()))
        if q_norm == 0:
            return []
        scores = defaultdict(float)
        for t, w in wq.items():
            for d, tf in self.index[t].items():
                scores[d] += w * (1 + math.log(tf)) * self.idf[t]
        res = [(d, s / (q_norm * self.norm[d])) for d, s in scores.items()]
        return sorted(res, key=lambda x: x[1], reverse=True)

    # --- Modèle probabiliste BM25
    def search_bm25(self, query):
        scores = defaultdict(float)
        for t in set(self.query_terms(query)):
            if t not in self.index:
                continue
            df = len(self.index[t])
            idf = math.log(1 + (self.N - df + 0.5) / (df + 0.5))
            for d, tf in self.index[t].items():
                denom = tf + self.k1 * (1 - self.b + self.b * self.doc_len[d] / self.avgdl)
                scores[d] += idf * tf * (self.k1 + 1) / denom
        return sorted(scores.items(), key=lambda x: x[1], reverse=True)

    # --- Modèle booléen : opérateurs AND, OR, NOT (priorité NOT > AND > OR)
    def search_booleen(self, query):
        all_docs = set(range(self.N))
        tokens = query.split()
        groups, current = [], []
        for tok in tokens:                       # OR sépare les groupes
            if tok.upper() == "OR":
                groups.append(current); current = []
            else:
                current.append(tok)
        groups.append(current)

        result = set()
        for g in groups:
            positive, negative, neg_next = None, set(), False
            for tok in g:
                if tok.upper() == "AND":
                    continue
                if tok.upper() == "NOT":
                    neg_next = True
                    continue
                terms = self.query_terms(tok)
                if not terms:
                    neg_next = False
                    continue
                docs_t = set(self.index.get(terms[0], {}).keys())
                if neg_next:
                    negative |= docs_t
                elif positive is None:
                    positive = docs_t
                else:
                    positive &= docs_t
                neg_next = False
            if positive is None:
                positive = all_docs if negative else set()
            result |= positive - negative
        return [(d, None) for d in sorted(result)]

    def search(self, query, model="TF-IDF"):
        if model == "TF-IDF":
            return self.search_tfidf(query)
        if model == "BM25":
            return self.search_bm25(query)
        return self.search_booleen(query)

    # --- Extrait (snippet) avec mots de la requête en gras
    def snippet(self, doc_id, query, window=28):
        words = self.docs[doc_id]["content"].split()
        q_stems = set(self.query_terms(query))
        def hit(w):
            toks = [t for t in tokenize(w) if t not in STOPWORDS]
            return any((stem(t) if self.use_stemming else t) in q_stems for t in toks)
        pos = next((i for i, w in enumerate(words) if hit(w)), 0)
        start = max(0, pos - window // 3)
        part = words[start:start + window]
        text = " ".join(f"**{w}**" if hit(w) else w for w in part)
        return ("… " if start > 0 else "") + text + (" …" if start + window < len(words) else "")

    # --- Statistiques (pour l'interface)
    def stats(self):
        return {"documents": self.N, "termes_uniques": len(self.index),
                "longueur_moyenne": round(self.avgdl, 1)}
