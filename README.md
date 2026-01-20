# Dashboard Northwind – TP Data Visualisation (Dash + Docker)

Ce projet implémente le TP Northwind décrit dans `TP_Data_Visualisation.pdf` en utilisant **Python / Dash**.  
Il permet de suivre l’activité commerciale (CA, commandes, clients, produits, pays, clustering clients, etc.) à partir des CSV Northwind.

## 1. Prérequis

- Python 3.11+ (ou l’image Docker fournie)
- `pip`
- (Optionnel) Docker Desktop si tu veux lancer via conteneur

## 2. Lancement en local (sans Docker)

```bash
cd "C:\Users\amine\Documents\Power BI - Abdel"

pip install -r requirements.txt
python app.py
```

Puis ouvrir dans le navigateur :

- `http://127.0.0.1:8050`

Le serveur utilise par défaut le port **8050**.

## 3. Lancement avec Docker

Assure-toi d’être à la racine du projet (là où se trouvent `Dockerfile`, `app.py`, `requirements.txt`, le dossier `csv/`, etc.).

### 3.1. Construire l’image

```bash
docker build -t northwind-dashboard .
```

### 3.2. Démarrer le conteneur

```bash
docker run --rm -p 8050:8050 northwind-dashboard
```

Puis ouvre :

- `http://localhost:8050`

Le conteneur :
- expose le port **8050**,
- lance `python app.py` avec `host=0.0.0.0` (accessible depuis la machine hôte).

## 4. Structure principale du projet

- `app.py` : application Dash + préparation des données (pandas) + calcul des KPIs + clustering clients.
- `csv/` : fichiers CSV Northwind (orders, order_details, products, customers, etc.).
- `assets/style.css` : thème visuel du dashboard.
- `requirements.txt` : dépendances Python (Dash, pandas, plotly, scikit-learn…).
- `Dockerfile` : recette de construction de l’image Docker.
- `TP_Data_Visualisation.pdf` : énoncé du TP d’origine.

## 5. Notes pour la soutenance

- KPIs obligatoires + bonus implémentés (voir PDF du TP).
- Filtres globaux : période, pays, catégorie.
- Visualisations : CA / mois, commandes / mois, top produits/clients, CA par pays/catégorie/employé, délai moyen de livraison, taux de remise, produits non vendus, carte monde.
- Clustering (clients) : segmentation automatique par k-means avec choix de **k** par indice de silhouette.


