import modal

from cs336_basics.train.trainer import training
from cs336_basics.inference import decoding
from cs336_basics.bpe.tokenizer import BPETokenizer

app = modal.App("cs336_assignment1-basics")

volume = modal.Volume.from_name(
    "cs336",
    create_if_missing=True,
    version=2,
)

image = (
    modal.Image.debian_slim(python_version="3.13")
    .uv_sync(
        uv_project_dir = ".",
    ).add_local_python_source("cs336_basics")
    .add_local_file("configs/training_config.yaml", "/configs/training_config.yaml")
)

@app.function(
    image=image,
    volumes = {"/cs336": volume},
    #gpus = "A10G",
    #timeout=600,
)
def train_model(config_path: str):
    return training(config_path=config_path)

@app.local_entrypoint()
def main():
    model, optimizer, scheduler, last_iteration = train_model.remote(config_path="/configs/training_config.yaml")