# Mettre le pricer en ligne (Streamlit Community Cloud)

Objectif : une adresse publique du type `https://structured-products-pricer.streamlit.app`.
Le dépôt est prêt (étape 12) ; **le déploiement se fait par toi**, avec ton compte GitHub.

## Ce qui est déjà prêt dans le dépôt

- `requirements.txt` : toutes les dépendances, versions figées (un test vérifie qu'aucun import n'y manque).
- `.streamlit/config.toml` : barre d'outils réduite (les visiteurs ne voient pas « Deploy »), pas de statistiques d'usage.
- `.gitignore` : `.streamlit/secrets.toml` et `.env` ne seront jamais publiés (pour une future clé d'API).
- Si Yahoo Finance bloque le serveur (« Too Many Requests »), l'app affiche un message clair et laisse saisir spot, vol et dividende à la main. Le cache d'une heure limite les appels.
- Mémoire : le pire cas actuel (autocall 10 ans à barrière quotidienne, 50 000 trajectoires) culmine vers 175 Mo, loin de la limite d'environ 1 Go.

## Étapes (une seule fois)

1. Vérifier que tout est poussé sur GitHub (`git push`), branche `main`.
2. Aller sur **share.streamlit.io** et se connecter avec le compte GitHub `comedidier`. Autoriser Streamlit à lire le dépôt si c'est demandé.
3. Cliquer sur **Create app**, puis « Deploy a public app from GitHub ».
4. Renseigner :
   - Repository : `comedidier/structured-products-pricer`
   - Branch : `main`
   - Main file path : `app.py`
   - App URL : `structured-products-pricer` (si le nom est libre)
5. Ouvrir **Advanced settings** et choisir **Python 3.13** (la version utilisée en local). Pas de secret à saisir.
6. Cliquer sur **Deploy**. La première installation prend quelques minutes.

Ensuite, **chaque `git push` sur `main` met l'app en ligne à jour automatiquement**.

## À vérifier une fois en ligne

- Rechercher « accor » : les données Yahoo se chargent. Si un message « Too Many Requests » s'affiche, attendre quelques minutes, ou saisir les données à la main.
- Le taux EUR vient de la BCE (encadré « Sources des données ») ; avec Apple, le taux USD vient du Trésor américain.
- Pricer un autocall avec la protection « Quotidienne » : le calcul doit aboutir sans erreur de mémoire.
- Après quelques jours sans visite, l'app se met en veille : le premier visiteur clique sur le bouton pour la réveiller (environ une minute).

Si l'adresse finale est différente de `structured-products-pricer.streamlit.app`, il faut corriger le lien en haut du README.
