ls
pwd
gh repo clone Swastik3/loopyInterp
ls ~/.ssh
ssh-keygen -t ed25519 -C "wongryan1110@gmail.com"
cat ~/.ssh/id_ed25519.pub
ssh -T git@github.com
git clone https://github.com/Swastik3/loopyInterp.git
ls
git clone https://github.com/Swastik3/loopyInterp.git
git clone git@github.com:Swastik3/loopyInterp.git
ls
cd loopyInterp/
conda create --name venv python=3.10
module avail conda
python3 -m venv venv
ls
source venv/bin/activate
pip install -r manifolds/requirements.txt 
pip -V
python -V
ls
cd loopyInterp/
git branches
git branch
git checkout manifold
git pull
git checkout manifold 
ls
source venv/bin/activate
pip install -r manifolds/requirements.txt 
srun --partition=class --account=class --qos=default --gres=gpu:1 --pty --time=00-02:00:00 --mem=10g jupyter notebook --no-browser --port=8889 --ip=0.0.0.0
jupyter -V
python -m jupyter --help
pip install jupyter
nano jupyter.sh
ls
srun --partition=class --account=class --qos=default --gres=gpu:1 --pty --time=00-02:00:00 --mem=10g bash jupyter.sh
ls
rm -rf venv
ls
python3.10 -m venv .venv
python -V
module load python3.10
module load Python3/3.10.10
module load Python3
which python3
ls /opt/local/stow/
$PATH = /opt/local/stow/Python3-3.10.14/bin/python3
export PATH = /opt/local/stow/Python3-3.10.14/bin/python3
export PATH="/opt/local/stow/Python3-3.10.14/bin/python3"
which python3
ls /opt/local/stow/Python3-3.10.14/
ls
module list
module load Python3/3.10.14
which python3
python3 -m venv .venv
srun --partition=class --account=class --qos=default --gres=gpu:1 --pty --time=00-04:00:00 --mem=10g bash jupyter.sh
git pull
ls
bash manifolds/run_word_wrap.sh 
hf download Salesforce/wikitext     wikitext-2-raw-v1/train-00000-of-00001.parquet     --repo-type dataset     --local-dir manifolds/data/wikitext
bash manifolds/run_word_wrap.sh huginn
cd loopyInterp/
srun --partition=class --account=class --qos=default --gres=gpu:1 --pty --time=00-04:00:00 --mem=10g bash jupyter.sh
ls
nano jupyter.sh 
srun --partition=class --account=class --qos=default --gres=gpu:1 --pty --time=00-04:00:00 --mem=10g bash jupyter.sh
cat jupyter.sh 
ls
ls -a
source .venv/bin/activate
pip install jupyter
pip install -r manifolds/requirements.txt 
pip list
bash download_models.sh 
srun --partition=class --account=class --qos=default --gres=gpu:1 --pty --time=00-04:00:00 --mem=10g bash jupyter.sh
ls
rm -rf manifolds/data/wikitext/
git pull
pip install pyarrow
bash manifolds/setup_wikitext.sh 
cd loopyInterp/
srun --partition=class --account=class --qos=default --gres=gpu:1 --pty --time=00-03:00:00 --mem=10g bash jupyter.sh
ls
rm -rf results/
git pull
git checkout manifold2
git branch
git pull
git checkout manifold2
git stash
git checkout manifold2
ls
srun --partition=class --account=class --qos=default --gres=gpu:1 --pty --time=00-03:00:00 --mem=10g bash jupyter.sh
cd loopyInterp/
git diff
git restore .
git diff
git pull
git diff
git add .
git diff
git add .
git status
git add manifolds/manifold.py 
git commit "file path"
git commit -m "file path"
git push
git pull
ls
rm -rf manifolds/results/ouro/cyclic2
rm -rf models/
ls /
ls /scratch0
bash download_models.sh /scratch0/rwong124/models
$USER
ls /scratch0/$USER
python manifolds/manifold.py   --model ouro   --loops 4   --manifold age pointer_chase relation_chain cyclic grid   --hops 0 1 2 4 8   --samples-per-hop 100 --model-dir /scratch/$USER/models/ouro-2.6b
python manifolds/manifold.py   --model ouro   --loops 4   --manifold age pointer_chase relation_chain cyclic grid   --hops 0 1 2 4 8   --samples-per-hop 100 --model-dir /scratch0/$USER/models/ouro-2.6b
python manifolds/manifold.py   --model ouro   --loops 4   --manifold cyclic grid   --hops 0 1 2 4 8   --samples-per-hop 100 --model-dir /scratch0/$USER/models/ouro-2.6b
python manifolds/manifold.py   --model ouro   --loops 4   --manifold cyclic cyclic2   --hops 0 1 2 4 8   --samples-per-hop 100 --model-dir /scratch0/$USER/models/ouro-2.6b
rm -rf manifolds/results/
python manifolds/manifold.py   --model ouro   --loops 4   --manifold cyclic cyclic2   --hops 0 1 2 4 8   --samples-per-hop 100 --model-dir /scratccd loopyInterp/
srun --partition=class --account=class --qos=default --gres=gpu:1 --pty --time=00-05:00:00 --mem=10g bash jupyter.sh
cd loopyInterp/
git pull
nvidia-smi
models="/scratch0/$USER/models"
ls models
ls $models
ls /scratch0
bash download_models.sh "$models"
nvidia-smi
python manifolds/manifold.py --model ouro   --model-dir "$models/ouro-2.6b" --loops 4   --manifold "${tasks[@]}" --match-blocks 36
echo $models
models="/scratch0/$USER/models"
echo $models
tasks=(weekdays mod7 age2)
python manifolds/manifold.py --model ouro   --model-dir "$models/ouro-2.6b" --loops 4   --manifold "${tasks[@]}" --match-blocks 36
python manifolds/manifold.py --model huginn   --model-dir "$models/huginn" --loops 32   --manifold "${tasks[@]}" --match-blocks 36
python manifolds/manifold.py --model ouro   --model-dir "$models/ouro-2.6b" --loops 4   --manifold "${tasks[@]}" --chat-template --match-blocks 36 --output "$output"
output="manifolds/results_chat"
python manifolds/manifold.py --model ouro   --model-dir "$models/ouro-2.6b" --loops 4   --manifold "${tasks[@]}" --chat-template --match-blocks 36 --output "$output"
cd loopyInterp/
srun --partition=class --account=class --qos=default --gres=gpu:1 --pty --time=00-02:00:00 --mem=10g bash jupyter.sh
srun --partition=class --account=class --qos=default --gres=gpu:2 --pty --time=00-02:00:00 --mem=10g bash jupyter.sh
srun --partition=class --account=class --qos=default --gres=gpu:1 --pty --time=00-02:00:00 --mem=10g bash jupyter.sh
cd loopyInterp/
git pull
cd loopyInterp/
cd loopyInterp/
srun --partition=class --account=class --qos=default --gres=gpu:1 --pty --time=00-05:00:00 --mem=10g bash jupyter.sh
cd loopyInterp/
ssh -N -L localhost:8888:tron35:8889 rwong124@nexusclass.umiacs.umd.edu
srun --partition=class --account=class --qos=default --gres=gpu:1 --pty --time=00-02:00:00 --mem=10g bash jupyter.sh
srun --partition=class --account=class --qos=default --gres=gpu:1 --pty --time=00-05:00:00 --mem=10g bash jupyter.sh
cd loopyInterp/
git pull
cd /fs/classhomes/rwong124/loopyInterp/manifolds
python3 - <<'PY'
import os
import tarfile
from pathlib import Path

tasks = ("weekdays", "mod7", "age2")
archive = Path("/scratch0") / os.environ["USER"] / "loopyInterp_with_answer.tar.gz"

with tarfile.open(archive, "w:gz") as tar:
    for task in tasks:
        for model in ("ouro", "huginn", "standard"):
            path = Path(f"results_answer/{model}/{task}/view_{task}.html")
            if path.is_file():
                tar.add(path, arcname=f"{model}_{task}.html")
            else:
                print(f"Missing {path}")

        for plot in ("relative_depth", "executed_blocks", "block_transitions"):
            path = Path(f"results/comparisons/{task}/with_answer/{plot}.png")
            if path.is_file():
                tar.add(path, arcname=f"{task}_{plot}.png")
            else:
                print(f"Missing {path}")

print(archive)
PY

cd loopyInterp/
srun --partition=class --account=class --qos=default --gres=gpu:1 --pty --time=00-05:00:00 --mem=10g bash jupyter.sh
