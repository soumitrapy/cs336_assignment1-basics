import modal

from cs336_basics.utils.config_utils import load_config
from cs336_basics.config import InferenceConfig
from cs336_basics.inference.inference import Inferencer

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
    .add_local_file("configs/inference_config.yaml", "/configs/inference_config.yaml")
)

@app.function(
    image=image,
    volumes = {"/cs336": volume},
    #gpus = "A10G",
    #timeout=600,
)
def inference_model(prompt: str, config_path: str):
    config = load_config(config_path)
    config = InferenceConfig(**config)
    inferencer = Inferencer(config)
    output = inferencer.generate(prompt=prompt)
    return output

    

@app.local_entrypoint()
def main():
    text = "Once upon a time there was a king named "
    output = inference_model.remote(prompt=text, config_path="/configs/inference_config.yaml")
    print(f"Output: {output}")
