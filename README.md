# 🤗 HuggingFace Transformers — Pipelines, Tokenizers & PyTorch

Exploration des fonctionnalités clés de la librairie **Hugging Face Transformers** : de l'interface haut niveau `pipeline` jusqu'à l'inférence manuelle avec PyTorch, en passant par la tokenisation détaillée et la comparaison entre architectures.

---

## 📋 Table des matières

- [Aperçu du projet](#aperçu-du-projet)
- [Structure du notebook](#structure-du-notebook)
- [Prérequis](#prérequis)
- [Installation](#installation)
- [Utilisation](#utilisation)
- [Concepts clés](#concepts-clés)
- [Modèles utilisés](#modèles-utilisés)
- [Stack technique](#stack-technique)

---

## Aperçu du projet

Ce notebook adopte une approche progressive : on commence par utiliser `pipeline` comme une boîte noire, puis on ouvre cette boîte pour comprendre chaque étape — tokenisation, conversion en IDs, tokens spéciaux, tenseurs PyTorch et logits.

La comparaison **BERT vs XLNet** illustre concrètement que chaque modèle a sa propre stratégie de tokenisation, ses propres tokens spéciaux et son propre vocabulaire — ce qui explique pourquoi `AutoTokenizer.from_pretrained(model)` prend le nom du modèle en argument.

---

## Structure du notebook

```
HuggingFace_Transformers.ipynb
│
├── 1. Pipelines HuggingFace
│      ├── 1.1 Analyse de sentiment   — distilbert-base-uncased-finetuned-sst-2-english
│      ├── 1.2 NER                    — dslim/bert-base-NER
│      └── 1.3 Zero-Shot Classification — facebook/bart-large-mnli
│
├── 2. Tokenizers pré-entraînés
│      ├── 2.1 Tokenizer BERT         — bert-base-uncased (WordPiece)
│      ├── 2.2 Décomposition étape par étape
│      │        tokenize() → convert_tokens_to_ids() → decode()
│      └── 2.3 Comparaison XLNet      — xlnet-base-cased (SentencePiece)
│
├── 3. Tokens spéciaux
│      [CLS], [SEP], [MASK], [PAD] — rôles et différences entre modèles
│
├── 4. Intégration PyTorch
│      return_tensors="pt" · torch.no_grad() · logits · argmax · id2label
│
└── 5. Sauvegarde & chargement
       save_pretrained() · from_pretrained() depuis un dossier local
```

---

## Prérequis

- Python **3.11**
- Conda (recommandé)
- Connexion internet pour le premier téléchargement des modèles (~268 Mo pour DistilBERT)

---

## Installation

### 1. Créer et activer l'environnement Conda

```bash
conda create --name llms_course_env python=3.11
conda activate llms_course_env
```

### 2. Installer les dépendances

```bash
pip install transformers torch
```

### 3. Installer Jupyter et enregistrer le kernel

```bash
pip install ipykernel jupyterlab notebook
python -m ipykernel install --user --name=llms_course_env
```

### 4. Lancer Jupyter

```bash
jupyter notebook
```

> 💡 Les modèles sont téléchargés automatiquement depuis le HuggingFace Hub lors du premier appel à `pipeline()` ou `from_pretrained()`. Ils sont mis en cache localement dans `~/.cache/huggingface/`.

---

## Utilisation

Ouvrez le notebook dans Jupyter, sélectionnez le kernel `llms_course_env` et exécutez les cellules dans l'ordre. Chaque section est autonome et commentée.

---

## Concepts clés

### Pipeline HuggingFace

Interface haut niveau qui abstrait la tokenisation, l'inférence et le post-traitement en une seule ligne. Un modèle par défaut est associé à chaque tâche, mais un modèle spécifique peut être spécifié via l'argument `model=`.

```python
from transformers import pipeline

# Modèle par défaut
sentiment_classifier = pipeline("sentiment-analysis")

# Modèle spécifique
ner = pipeline("ner", model="dslim/bert-base-NER")
```

### Pipeline de tokenisation (étape par étape)

```
Texte brut
    │
    ▼  tokenizer.tokenize()
Tokens (sous-mots)         →  ['i', "'", 'm', 'so', 'excited', ...]
    │
    ▼  convert_tokens_to_ids()
IDs numériques             →  [1045, 1005, 1049, 2061, 7568, ...]
    │
    ▼  Ajout tokens spéciaux
input_ids complets         →  [101, 1045, ..., 102]   ← [CLS] ... [SEP]
    │
    ▼
input_ids · attention_mask · token_type_ids  →  entrée du modèle
```

### BERT vs XLNet — Différences de tokenisation

| Critère | BERT (`bert-base-uncased`) | XLNet (`xlnet-base-cased`) |
|---------|---------------------------|---------------------------|
| Stratégie | WordPiece | SentencePiece |
| Casse | Non (tout en minuscules) | Oui (préserve la casse) |
| Marqueur de mot | — | `▁` en début de mot |
| Position `[CLS]` | **Début** de séquence | **Fin** de séquence |
| Position `[SEP]` | **Fin** de séquence | **Fin** de séquence |

### Tokens spéciaux

| Token | Rôle |
|-------|------|
| `[CLS]` / `<cls>` | Représentation globale de la séquence — utilisée pour la classification |
| `[SEP]` / `<sep>` | Séparateur entre deux phrases ou marqueur de fin de séquence |
| `[MASK]` | Token masqué à prédire — utilisé pendant le pré-entraînement (MLM) |
| `[PAD]` | Rembourrage pour uniformiser la longueur des séquences dans un batch |

### Inférence manuelle avec PyTorch

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased-finetuned-sst-2-english")
model     = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased-finetuned-sst-2-english")

# return_tensors="pt" : retourne des tenseurs PyTorch (et non des listes Python)
inputs = tokenizer(sentence, return_tensors="pt")

# torch.no_grad() : désactive le gradient — inutile en inférence, économise la mémoire
with torch.no_grad():
    logits = model(**inputs).logits

# argmax → ID de la classe prédite → label lisible
predicted_class_id = logits.argmax().item()
model.config.id2label[predicted_class_id]   # → 'POSITIVE'
```

### Sauvegarde et rechargement local

```python
model_directory = "my_saved_models"

# Sauvegarde
tokenizer.save_pretrained(model_directory)
model.save_pretrained(model_directory)

# Rechargement (fonctionne hors ligne)
my_tokenizer = AutoTokenizer.from_pretrained(model_directory)
my_model     = AutoModelForSequenceClassification.from_pretrained(model_directory)
```

---

## Modèles utilisés

| Modèle | Tâche | Architecture |
|--------|-------|--------------|
| `distilbert-base-uncased-finetuned-sst-2-english` | Analyse de sentiment | DistilBERT fine-tuné sur SST-2 |
| `dslim/bert-base-NER` | Reconnaissance d'entités nommées | BERT fine-tuné sur CoNLL-2003 |
| `facebook/bart-large-mnli` | Classification zero-shot | BART fine-tuné sur NLI |
| `bert-base-uncased` | Tokenisation (démonstration) | BERT — WordPiece |
| `xlnet-base-cased` | Tokenisation (comparaison) | XLNet — SentencePiece |

---

## Stack technique

| Composant | Technologie |
|-----------|-------------|
| Librairie NLP | HuggingFace Transformers |
| Framework deep learning | PyTorch |
| Tokenisation | AutoTokenizer (WordPiece / SentencePiece) |
| Inférence | pipeline() + inférence manuelle |
| Environnement | Python 3.11 · Conda · Jupyter |
