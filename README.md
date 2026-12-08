# Classification d’images Food-101

Projet de classification de plats à partir d’images avec **PyTorch** et **EfficientNet-B0**. Le notebook compare trois approches : extraction de caractéristiques avec un backbone ImageNet gelé, fine-tuning des derniers blocs du modèle, et entraînement du même réseau depuis des poids aléatoires.

## Contenu

- `food101_transfer_learning.ipynb` — préparation des données, entraînement, évaluation et démonstration de prédiction.
- `food101_classes.json` — noms des 101 classes, enregistrés avec le modèle.
- `food101_efficientnet_b0_finetuned.pth` — poids du modèle fine-tuné (généré à la fin de l’expérience).
- `food101_resultats.csv` et `food101_rapport_classification.csv` — tableaux de résultats générés par le notebook.
- `cheesecake.jpg`, `tacos.jpg`, `stake.jpg` — images utilisées dans les cellules de démonstration.
- `data/` — données Food-101 téléchargées par `torchvision` ; ce dossier n’est pas nécessaire dans Git.

## Installation

Python 3.10 ou plus récent est recommandé. Créez et activez un environnement virtuel, puis installez les dépendances :

```bash
python -m venv .venv
```

Sous Windows :

```powershell
.venv\Scripts\Activate.ps1
```

Sous macOS/Linux :

```bash
source .venv/bin/activate
```

Installez PyTorch et torchvision selon votre plateforme et votre version de CUDA, en suivant les instructions sur [pytorch.org](https://pytorch.org/get-started/locally/). Installez ensuite les autres bibliothèques :

```bash
python -m pip install numpy pandas matplotlib seaborn scikit-learn tqdm pillow jupyter
```

## Exécution

Lancez Jupyter depuis la racine du projet et ouvrez le notebook :

```bash
jupyter notebook food101_transfer_learning.ipynb
```

Exécutez les cellules dans l’ordre. `torchvision.datasets.Food101` télécharge automatiquement le jeu de données dans `data/` lors de la première exécution (environ 5 Go). Une connexion Internet et suffisamment d’espace disque sont nécessaires. Les poids ImageNet d’EfficientNet-B0 sont également téléchargés si nécessaire.

L’entraînement complet est coûteux et fonctionne mieux avec un GPU CUDA. Le notebook utilise les paramètres de calcul définis dans sa cellule **Hyperparamètres** ; réduisez `DEBUG_FRACTION` et le nombre d’époques pour une exécution exploratoire. Le jeu de test officiel reste réservé à l’évaluation finale.

À la fin, le notebook écrit le checkpoint fine-tuné, la liste des classes et les fichiers CSV de résultats dans le répertoire courant. Il propose aussi `predict_image(path)` pour afficher les cinq prédictions les plus probables d’une image.

## Données

Food-101 contient 101 catégories et 101 000 images. Le notebook utilise le découpage officiel train/test, puis réserve une partie stratifiée du train à la validation. Consultez la licence fournie avec les données dans `data/food-101/license_agreement.txt` et les informations du jeu de données dans `data/food-101/README.txt`.
