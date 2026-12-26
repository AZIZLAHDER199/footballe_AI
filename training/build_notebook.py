"""Build a self-contained Colab notebook from the same audited source as the local CLI."""
import json
from pathlib import Path


def module(file):
    return Path(file).read_text(encoding="utf-8-sig").split('if __name__')[0].rstrip()


def make(path="training/FootballAI_Colab.ipynb"):
    cells=[]
    def add(text,typ="code"):
        cell=dict(cell_type=typ,id=f"footballai-{len(cells):02}",metadata={},source=text.splitlines(True))
        if typ=="code":
            compile(text,cell["id"],"exec")
            cell.update(execution_count=None,outputs=[])
        cells.append(cell)

    add("""# Onze · Football AI 11 contre 11
Transfert YOLO11n pour quatre classes sur le jeu [Roboflow](https://huggingface.co/datasets/martinjolif/football-player-detection) sous CC BY 4.0. Code de base par Abdullah Tarek, adapté par Abdelaziz Lahder avec autorisation.

Sélectionnez un GPU gratuit puis exécutez les cellules dans l'ordre. Autorisez Drive si nécessaire. Le répertoire de travail local est temporaire. Le dossier `MyDrive/Football_AI/football11n-v1` contient le meilleur modèle, l'état de reprise et les mesures. Une exécution interrompue reprend à la dernière époque enregistrée. Si le modèle est terminé, aucun nouvel entraînement ne démarre. Les données privées restent sur votre ordinateur.""","markdown")
    add("""import sys, os, subprocess, torch
from pathlib import Path
from google.colab import drive
assert torch.cuda.is_available(), 'Sélectionnez un GPU sans frais.'
if not Path('/content/drive/MyDrive').is_dir():
    drive.mount('/content/drive')
fa_root=Path('/content/drive/MyDrive/Football_AI')
fa_work=Path('/content/Football_AI')
fa_root.mkdir(parents=True,exist_ok=True)
fa_work.mkdir(parents=True,exist_ok=True)
os.chdir(fa_work)
print(fa_root,torch.cuda.get_device_name(0))
subprocess.check_call([sys.executable,'-m','pip','install','-q','ultralytics==8.3.241','onnx==1.20.0'])""")
    add(module("app/fetch_data.py")+"\n\nfetch_public = main")
    add(module("app/prepare_data.py")+"\n\n"+module("app/audit.py"))
    add(module("training/train_gpu.py"))
    add("""run = fa_root / 'football11n-v1'
if (run/'complete.json').exists() and (run/'best.pt').is_file():
    fa_best = run / 'best.pt'
    print('Entraînement déjà terminé', (run/'complete.json').read_text())
else:
    fetch_public()
    fa_data=prepare()
    fa_check=audit()
    assert not fa_check['errors'] and fa_check['sha256']=='3689e4c7bf4579dba3c48e5a4a2b25a9cc856c3211f54e56b50c29168ca15db4'
    (fa_root/'data-audit.json').write_text(json.dumps(fa_check,indent=2))
    fa_best=fine_tune(fa_data,fa_root,fa_check['sha256'])""")
    add("""from google.colab import files
fa_bundle=fa_best.parent/'football11n.zip'
if not fa_bundle.exists() or not zipfile.is_zipfile(fa_bundle):
    fa_bundle=export_bundle(fa_best)
print('Archive',fa_bundle,hashlib.sha256(fa_bundle.read_bytes()).hexdigest())
files.download(str(fa_bundle))""")
    add("""Après le téléchargement, importez l'archive localement avec `python -m app.install_model chemin/football11n.zip`. Les données de test du groupe 08fd33 restent hors entraînement. Évaluez le modèle sur le PC pour mesurer le débit réel.""","markdown")
    nb=dict(nbformat=4,nbformat_minor=5,metadata=dict(accelerator="GPU",kernelspec=dict(
        name='python3',display_name='Python 3',language='python')),cells=cells)
    Path(path).write_text(json.dumps(nb,indent=1,ensure_ascii=False),encoding="utf8")


if __name__=="__main__":
    make()
