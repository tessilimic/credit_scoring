"""Déploie l'API sur le Space Hugging Face (SDK Docker) par git push, avec Git LFS.

1. Clone le dépôt git du Space.
2. Remplace son contenu par ce qui sert à construire l'image (Dockerfile, requirements.txt,
   app/, models/) et par la carte du Space (deploy/huggingface/README.md -> README.md).
3. Suit les fichiers binaires (*.joblib) avec Git LFS : le Hub refuse les binaires en git classique.
4. Commit + push : Hugging Face reconstruit alors l'image à partir du Dockerfile.
5. Copie dans les secrets du Space les secrets d'accès de l'API présents dans l'environnement
   (API_KEY, UI_USERNAME, UI_PASSWORD) : l'image refuse de démarrer sans eux.
6. Avec --wait : attend que le Space ait redémarré, et écrit son URL dans $GITHUB_OUTPUT.

Prérequis : git et git-lfs installés, jeton Hugging Face avec droit d'écriture dans HF_TOKEN.

    export HF_TOKEN=hf_xxx
    python scripts/deploy_hf_space.py --wait
    python scripts/deploy_hf_space.py --dry-run      # prépare le commit sans pousser
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
SPACE_PAR_DEFAUT = "tessilimic/credit_scoring"
A_ENVOYER = ["Dockerfile", ".dockerignore", "requirements.txt", "app", "models"]
CARTE_SPACE = RACINE / "deploy" / "huggingface" / "README.md"
SUIVIS_PAR_LFS = ["*.joblib"]
SECRETS_DU_SPACE = {
    "API_KEY": "Clé d'API exigée dans l'en-tête X-API-Key",
    "UI_USERNAME": "Identifiant de l'interface web et de Swagger",
    "UI_PASSWORD": "Mot de passe de l'interface web et de Swagger",
}

ETAPES_EN_COURS = {"BUILDING", "APP_STARTING", "RUNNING_BUILDING", "RUNNING_APP_STARTING"}
ETAPES_EN_ERREUR = {"BUILD_ERROR", "RUNTIME_ERROR", "CONFIG_ERROR", "NO_APP_FILE"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--space-id", default=os.getenv("HF_SPACE_ID", SPACE_PAR_DEFAUT),
                        help=f"Space cible (défaut : $HF_SPACE_ID ou {SPACE_PAR_DEFAUT})")
    parser.add_argument("--remote-url", help="URL git du Space (défaut : https://huggingface.co/spaces/<space-id>)")
    parser.add_argument("--dry-run", action="store_true", help="Préparer le commit sans le pousser")
    parser.add_argument("--wait", action="store_true", help="Attendre que le Space ait redémarré")
    parser.add_argument("--timeout", type=int, default=1200, help="Attente maximale en secondes (défaut : 1200)")
    return parser.parse_args()


def git(*args: str, cwd: Path, secret: str | None = None, **kwargs) -> subprocess.CompletedProcess:
    """Lance une commande git ; le jeton n'apparaît jamais dans les messages d'erreur."""
    resultat = subprocess.run(["git", *args], cwd=cwd, text=True, capture_output=True, **kwargs)
    if resultat.returncode != 0:
        message = f"git {' '.join(args)}\n{resultat.stdout}{resultat.stderr}"
        sys.exit("Échec : " + (message.replace(secret, "***") if secret else message))
    return resultat


def url_avec_jeton(url: str, jeton: str | None) -> str:
    if not jeton or not url.startswith("https://"):
        return url
    return url.replace("https://", f"https://{os.getenv('HF_USERNAME', 'user')}:{jeton}@", 1)


def synchroniser(depot: Path) -> None:
    """Remplace le contenu du dépôt du Space (sauf .git et .gitattributes) par les fichiers à déployer."""
    for element in depot.iterdir():
        if element.name not in {".git", ".gitattributes"}:
            shutil.rmtree(element) if element.is_dir() else element.unlink()
    for nom in A_ENVOYER:
        source = RACINE / nom
        if source.is_dir():
            shutil.copytree(source, depot / nom, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        else:
            shutil.copy2(source, depot / nom)
    shutil.copy2(CARTE_SPACE, depot / "README.md")


def synchroniser_secrets(space_id: str) -> list[str]:
    """Copie les secrets d'accès de l'API (présents dans l'environnement, ex. secrets GitHub) dans les
    secrets du Space : une seule source de vérité, GitHub. Ils ne sont jamais affichés."""
    from huggingface_hub import HfApi

    api = HfApi()  # jeton lu dans HF_TOKEN
    copies = []
    for nom, description in SECRETS_DU_SPACE.items():
        if valeur := os.getenv(nom):
            api.add_space_secret(space_id, nom, valeur, description=description)
            copies.append(nom)
    return copies


def attendre_demarrage(space_id: str, timeout: int) -> None:
    """Attend la fin de la reconstruction du Space.

    Juste après le push, le Space peut encore être RUNNING (ancienne version) le temps que la
    reconstruction démarre : RUNNING n'est accepté qu'après avoir vu une étape de build, ou au
    bout de 90 s (cas où aucune reconstruction n'est lancée).
    """
    from huggingface_hub import HfApi

    api = HfApi()  # jeton lu dans HF_TOKEN
    debut, build_vu, derniere = time.monotonic(), False, None
    while (ecoule := time.monotonic() - debut) < timeout:
        etape = str(api.get_space_runtime(space_id).stage)
        if etape != derniere:
            print(f"[{ecoule:5.0f} s] Space : {etape}", flush=True)
            derniere = etape
        if etape in ETAPES_EN_ERREUR:
            sys.exit(f"Échec du Space ({etape}) : voir les logs sur https://huggingface.co/spaces/{space_id}")
        build_vu |= etape in ETAPES_EN_COURS
        if etape == "RUNNING" and (build_vu or ecoule > 90):
            return
        time.sleep(10)
    sys.exit(f"Le Space n'a pas démarré en {timeout} s")


def main() -> None:
    args = parse_args()
    jeton = os.getenv("HF_TOKEN")
    if not args.dry_run and not jeton and not args.remote_url:
        sys.exit("HF_TOKEN n'est pas défini (jeton Hugging Face avec droit d'écriture).")

    remote = args.remote_url or f"https://huggingface.co/spaces/{args.space_id}"
    travail = Path(tempfile.mkdtemp(prefix="hf-space-"))
    depot = travail / "space"

    # Inutile de télécharger les anciens fichiers LFS : ils vont être remplacés
    env_clone = {**os.environ, "GIT_LFS_SKIP_SMUDGE": "1"}
    print(f"Clone de {remote}")
    git("clone", "--depth", "1", url_avec_jeton(remote, jeton), str(depot), cwd=travail, secret=jeton, env=env_clone)
    git("lfs", "install", "--local", cwd=depot)

    synchroniser(depot)
    for motif in SUIVIS_PAR_LFS:
        git("lfs", "track", motif, cwd=depot)
    git("add", "--all", cwd=depot)

    print(git("status", "--short", cwd=depot).stdout or "Aucun changement")
    print("Fichiers suivis par LFS :\n" + git("lfs", "ls-files", cwd=depot).stdout)

    if not args.dry_run and jeton:
        # Avant le push : la nouvelle version démarre directement avec les bons secrets
        copies = synchroniser_secrets(args.space_id)
        print(f"Secrets du Space mis à jour : {', '.join(copies) or 'aucun (non fournis)'}")

    rien_a_pousser = subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=depot).returncode == 0
    if rien_a_pousser:
        print("Le Space est déjà à jour : rien à pousser.")
    elif args.dry_run:
        print(f"--dry-run : commit préparé dans {depot}, non poussé.")
        return
    else:
        commit = os.getenv("GITHUB_SHA", "local")[:7]
        git("-c", "user.name=github-actions", "-c", "user.email=github-actions@users.noreply.github.com",
            "commit", "-m", f"Déploiement depuis GitHub ({commit})", cwd=depot)
        git("push", "origin", "HEAD", cwd=depot, secret=jeton)
        print(f"Poussé sur {remote}")

    if not args.dry_run:
        shutil.rmtree(travail, ignore_errors=True)  # le clone contient le jeton dans sa config git

    if args.wait:
        attendre_demarrage(args.space_id, args.timeout)

    url = f"https://{args.space_id.replace('/', '-').replace('_', '-').lower()}.hf.space"
    print(f"API : {url}")
    if sortie := os.getenv("GITHUB_OUTPUT"):
        with open(sortie, "a", encoding="utf-8") as f:
            f.write(f"url={url}\n")


if __name__ == "__main__":
    main()
